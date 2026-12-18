"""
maskedcc_stitch.py — Pure-Python alternative to IMOD ``blendmont`` for the
blend step.

Ported (in numpy only, no scikit-image / networkx dependency) from the
approach used by StitchTomo (https://github.com/HamishGBrown/StitchTomo,
``processing_scripts/stitch.py``):

1. **Beam masks.** Each tile gets a boolean mask of its illuminated area
   (threshold on a smoothed, binned copy relative to the tile median, then
   eroded by ``fringe_px`` to drop Fresnel fringes at the aperture edge).
2. **Pairwise masked cross-correlation.** For every pair of tiles whose
   nominal footprints overlap by more than ``min_overlap_frac`` of a tile's
   illuminated area, the overlap strip of each is cut out and registered by
   masked normalized cross-correlation (Padfield, *IEEE TIP* 21(5), 2012 —
   the same algorithm as ``skimage.registration.phase_cross_correlation``
   with masks). This is done on a binned copy first, then optionally refined
   at full resolution in a small window around the binned answer.
3. **Global consensus by IRLS.** The pairwise displacements over-determine
   the tile positions (two unknowns per tile, two equations per overlapping
   pair). They are reconciled by iteratively reweighted least squares with a
   Tukey (default) or Huber loss, so a pair that correlated on noise is
   down-weighted (Tukey: removed) instead of being smeared over the montage.
   The tolerance is fixed for the whole iteration and derived from the
   spread of the measured corrections. Tile groups left with no trusted link
   to the rest are tied in by their nominal (mdoc) offset; the tile nearest
   the montage centre is pinned to its nominal position.
4. **Compositing.** Tiles are placed at their refined integer positions on a
   canvas whose frame is fixed by the *nominal* positions (so every tilt in
   a series shares the same frame), and either each pixel is taken from the
   tile whose illuminated centre is nearest (``composite='nearest'``, the
   StitchTomo behaviour) or tiles are cross-faded over ``feather_px``
   (``composite='feather'``). Pixels no tile covers are left at 0 by
   default (``uncovered_fill='zero'``), or set to the mean of the covered
   ones (``'mean'``).

Conventions used throughout this module
---------------------------------------
* Positions are ``(n, 2)`` float arrays in **pixels**, ordered **(x, y)**,
  giving the canvas coordinate of each tile's pixel ``[0, 0]`` (row 0,
  column 0 of the array returned by ``mrcfile``); y is the numpy row index,
  as in IMOD. Tiles may differ in size: ``blend_tiles`` treats
  ``PixelShiftFromCenter`` as each tile's *centre* and passes
  ``shift - (w/2, h/2)`` here.
* A measured displacement ``d`` for edge ``(i, j)`` is
  ``position[j] - position[i]``, also ordered (x, y).
* Images are numpy arrays indexed ``[row (y), column (x)]``.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Small numpy helpers
# ─────────────────────────────────────────────────────────────────────────────

def _next_fast_len(n: int) -> int:
    """Smallest integer >= n whose only prime factors are 2, 3 and 5."""
    n = max(int(n), 1)
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def bin_image(img: np.ndarray, factor: int) -> np.ndarray:
    """Mean-bin a 2-D image by an integer factor (trailing remainder dropped)."""
    factor = int(factor)
    if factor <= 1:
        return np.asarray(img, dtype=np.float32)
    h, w = img.shape
    hb, wb = h // factor, w // factor
    v = np.asarray(img[:hb * factor, :wb * factor], dtype=np.float32)
    return v.reshape(hb, factor, wb, factor).mean(axis=(1, 3))


def bin_mask(mask: np.ndarray, factor: int) -> np.ndarray:
    """Bin a boolean mask: a binned pixel is True only if all its sources are."""
    factor = int(factor)
    if factor <= 1:
        return np.asarray(mask, dtype=bool)
    h, w = mask.shape
    hb, wb = h // factor, w // factor
    v = np.asarray(mask[:hb * factor, :wb * factor], dtype=bool)
    return v.reshape(hb, factor, wb, factor).all(axis=(1, 3))


def _box_filter(img: np.ndarray, k: int) -> np.ndarray:
    """k×k mean filter (k odd) with edge padding, via cumulative sums."""
    if k <= 1:
        return img
    r = k // 2
    p = np.pad(img, r, mode='edge').astype(np.float64)
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return (s / (k * k)).astype(np.float32)


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary erosion by a (2r+1)² square; pixels outside the image count as False."""
    if radius <= 0:
        return mask
    from numpy.lib.stride_tricks import sliding_window_view
    k = 2 * radius + 1
    p = np.pad(mask, radius, mode='constant', constant_values=False)
    p = sliding_window_view(p, k, axis=0).all(axis=-1)
    p = sliding_window_view(p, k, axis=1).all(axis=-1)
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Beam mask
# ─────────────────────────────────────────────────────────────────────────────

def make_beam_mask(img: np.ndarray, threshold: float = 0.4, fringe_px: int = 20,
                   mask_binning: int = 8) -> np.ndarray:
    """Boolean mask of a tile's illuminated area.

    A pixel is illuminated when its (binned, 3×3-smoothed) value exceeds
    ``threshold × median``. The mask is then eroded by ``fringe_px`` (in
    full-resolution pixels) so that Fresnel fringes at the aperture edge are
    excluded from cross-correlation. Pixels outside the image count as dark
    for the erosion, so a mask never reaches the very edge of the tile.

    If the tile median is not positive (e.g. data already normalised to zero
    mean), intensity thresholding is meaningless and only the edge erosion is
    applied.
    """
    h, w = img.shape
    b = max(int(mask_binning), 1)
    small = bin_image(img, b)
    med = float(np.median(small))
    if med > 0:
        lit = _box_filter(small, 3) > threshold * med
    else:
        lit = np.ones_like(small, dtype=bool)
    lit = _erode(lit, int(np.ceil(fringe_px / b)))
    full = np.repeat(np.repeat(lit, b, axis=0), b, axis=1)
    out = np.zeros((h, w), dtype=bool)
    out[:full.shape[0], :full.shape[1]] = full
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Masked normalized cross-correlation (Padfield 2012)
# ─────────────────────────────────────────────────────────────────────────────

def cross_correlate_masked(fixed, moving, fixed_mask, moving_mask, overlap_ratio=0.3):
    """Masked normalized cross-correlation in 'full' mode.

    Numpy port of ``skimage.registration.cross_correlate_masked`` for the
    2-D case. Output has shape ``fixed.shape + moving.shape - 1``. Entries
    where the masks overlap by fewer than ``overlap_ratio`` of the maximum
    possible overlap are set to zero so that tiny-overlap shifts (which can
    correlate perfectly on a handful of pixels) cannot win.
    """
    fixed = np.array(fixed, dtype=np.float64)
    moving = np.array(moving, dtype=np.float64)
    fixed_mask = np.asarray(fixed_mask, dtype=bool)
    moving_mask = np.asarray(moving_mask, dtype=bool)
    eps = np.finfo(np.float64).eps

    final_shape = tuple(f + m - 1 for f, m in zip(fixed.shape, moving.shape))
    fast_shape = tuple(_next_fast_len(s) for s in final_shape)
    final_slice = tuple(slice(0, s) for s in final_shape)

    def fft(x):
        return np.fft.rfftn(x, s=fast_shape, axes=(0, 1))

    def ifft(x):
        return np.fft.irfftn(x, s=fast_shape, axes=(0, 1))

    fixed[~fixed_mask] = 0.0
    moving[~moving_mask] = 0.0

    rot_moving = moving[::-1, ::-1]
    rot_moving_mask = moving_mask[::-1, ::-1].astype(np.float64)

    fixed_fft = fft(fixed)
    rot_moving_fft = fft(rot_moving)
    fixed_mask_fft = fft(fixed_mask.astype(np.float64))
    rot_moving_mask_fft = fft(rot_moving_mask)

    n_overlap = np.fmax(np.round(ifft(rot_moving_mask_fft * fixed_mask_fft)), eps)
    masked_corr_fixed = ifft(rot_moving_mask_fft * fixed_fft)
    masked_corr_moving = ifft(fixed_mask_fft * rot_moving_fft)

    numerator = ifft(rot_moving_fft * fixed_fft)
    numerator -= masked_corr_fixed * masked_corr_moving / n_overlap

    fixed_denom = ifft(rot_moving_mask_fft * fft(np.square(fixed)))
    fixed_denom -= np.square(masked_corr_fixed) / n_overlap
    np.fmax(fixed_denom, 0.0, out=fixed_denom)

    moving_denom = ifft(fixed_mask_fft * fft(np.square(rot_moving)))
    moving_denom -= np.square(masked_corr_moving) / n_overlap
    np.fmax(moving_denom, 0.0, out=moving_denom)

    denom = np.sqrt(fixed_denom * moving_denom)

    numerator = numerator[final_slice]
    denom = denom[final_slice]
    n_overlap = n_overlap[final_slice]

    tol = 1e3 * eps * np.max(np.abs(denom))
    out = np.zeros_like(denom)
    nz = denom > tol
    out[nz] = numerator[nz] / denom[nz]
    np.clip(out, -1.0, 1.0, out=out)
    out[n_overlap < overlap_ratio * np.max(n_overlap)] = 0.0
    return out


def masked_register(reference, moving, reference_mask, moving_mask=None,
                    max_shift=None, overlap_ratio=0.3, center=(0.0, 0.0)):
    """Shift ``(dy, dx)`` that registers ``moving`` onto ``reference``.

    Same sign convention as ``skimage.registration.phase_cross_correlation``:
    if ``moving[r, c] == reference[r + dy, c + dx]`` the result is
    ``(dy, dx)``. The images may differ in size; each has its own mask
    (``moving_mask`` defaults to ``reference_mask``, which then requires equal
    shapes).

    ``max_shift`` (pixels, Chebyshev distance from ``center``) restricts the
    peak search, so a strong spurious peak far from the expected shift cannot
    win. Returns ``(shift, peak_value)``; ``shift`` is ``None`` if no valid
    peak exists (e.g. the masks do not overlap enough).
    """
    if moving_mask is None:
        moving_mask = reference_mask
    xc = cross_correlate_masked(reference, moving, reference_mask, moving_mask,
                                overlap_ratio)
    # With (reference, moving) as (fixed, moving), index k along an axis of
    # the 'full' output corresponds to shift k - (n_moving - 1). (skimage
    # passes the arguments the other way round and negates.)
    my, mx = np.array(moving.shape) - 1
    if max_shift is not None:
        cy, cx = center
        ms = float(max_shift)
        sy = np.arange(xc.shape[0]) - my
        sx = np.arange(xc.shape[1]) - mx
        oky = np.abs(sy - cy) <= ms
        okx = np.abs(sx - cx) <= ms
        xc = np.where(oky[:, None] & okx[None, :], xc, 0.0)
    peak = float(xc.max())
    if peak <= 0.0:
        return None, peak
    maxima = np.argwhere(xc == peak)
    ky, kx = maxima.mean(axis=0)
    return np.array([ky - my, kx - mx]), peak


# ─────────────────────────────────────────────────────────────────────────────
# Overlaps and pairwise measurements
# ─────────────────────────────────────────────────────────────────────────────

def _overlap_slices(d: int, n_i: int, n_j: int = None):
    """Slices of tile i (length ``n_i``) and tile j (length ``n_j``, default
    ``n_i``) that overlap along one axis when j starts ``d`` px after i.
    Empty slices when they do not overlap."""
    if n_j is None:
        n_j = n_i
    lo, hi = max(0, d), min(n_i, d + n_j)
    hi = max(hi, lo)
    return slice(lo, hi), slice(lo - d, hi - d)


def find_overlaps(positions, masks, min_overlap_frac=0.01):
    """Pairs ``(i, j)``, ``i < j``, whose masked footprints overlap enough.

    Tiles may differ in size; each tile's shape is taken from its mask. The
    threshold is ``min_overlap_frac`` × the mean illuminated tile area. With
    the default 1 % and a ~4 % edge overlap, side neighbours qualify and
    diagonal neighbours (corner overlap ≈ 0.2 %) do not.
    """
    pos = np.round(np.asarray(positions, dtype=float)).astype(int)
    criterion = min_overlap_frac * np.mean([m.sum() for m in masks])
    pairs = []
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            dx, dy = pos[j] - pos[i]
            (hi, wi), (hj, wj) = masks[i].shape, masks[j].shape
            ri, rj = _overlap_slices(dy, hi, hj)
            ci, cj = _overlap_slices(dx, wi, wj)
            if ri.stop <= ri.start or ci.stop <= ci.start:
                continue
            area = np.count_nonzero(masks[i][ri, ci] & masks[j][rj, cj])
            if area >= criterion:
                pairs.append((i, j))
    return pairs


def _padded(sl: slice, pad: int, n: int) -> slice:
    """``sl`` widened by ``pad`` on both sides, clipped to ``[0, n)``."""
    return slice(max(sl.start - pad, 0), min(sl.stop + pad, n))


def measure_pair(tile_i, tile_j, mask_i, mask_j, nominal_d, cc_binning=4,
                 max_shift=150, refine=True, overlap_ratio=0.3):
    """Measure ``position[j] - position[i]`` (x, y) for one overlapping pair.

    The overlap strip of tile j implied by ``nominal_d`` is registered
    against the same strip of tile i *widened by* ``max_shift`` on every side,
    each with its own beam mask, by masked normalized cross-correlation.
    (StitchTomo cuts both strips to the nominal overlap and uses the AND of
    the masks; that caps the measurable correction at the overlap width
    minus the two fringes, ~118 px for a 158 px overlap with 20 px fringes.)
    The search is done first on ``cc_binning``-binned strips within
    ``max_shift`` full-resolution pixels of the nominal offset, then (if
    ``refine``) at full resolution within ±``2 × cc_binning`` px of the binned
    answer. Returns ``(d_xy, peak)``, with ``d_xy`` ``None`` on failure.
    """
    h, w = tile_i.shape
    ndx, ndy = (int(round(v)) for v in nominal_d)
    ri, rj = _overlap_slices(ndy, h, tile_j.shape[0])
    ci, cj = _overlap_slices(ndx, w, tile_j.shape[1])
    if ri.stop <= ri.start or ci.stop <= ci.start:
        return None, 0.0
    pad = int(np.ceil(max_shift)) if max_shift is not None else max(h, w)
    ri, ci = _padded(ri, pad, h), _padded(ci, pad, w)

    ref, ref_m = tile_i[ri, ci], mask_i[ri, ci]
    mov, mov_m = tile_j[rj, cj], mask_j[rj, cj]
    if not ref_m.any() or not mov_m.any():
        return None, 0.0

    # moving[r, c] == reference[r + sy, c + sx]  ⇔  d = window offset + s,
    # where the window offset is (ref start in tile i) - (mov start in tile j).
    off_y, off_x = ri.start - rj.start, ci.start - cj.start
    nominal_s = (ndy - off_y, ndx - off_x)

    b = max(int(cc_binning), 1)
    if b > 1 and min(mov.shape) // b >= 4:
        s_b, peak = masked_register(
            bin_image(ref, b), bin_image(mov, b), bin_mask(ref_m, b), bin_mask(mov_m, b),
            max_shift=None if max_shift is None else max_shift / b,
            overlap_ratio=overlap_ratio,
            center=(nominal_s[0] / b, nominal_s[1] / b),
        )
        if s_b is None:
            return None, peak
        s = s_b * b
        if refine:
            s_f, peak_f = masked_register(
                ref, mov, ref_m, mov_m, max_shift=2 * b,
                overlap_ratio=overlap_ratio, center=tuple(s),
            )
            if s_f is not None:
                s, peak = s_f, peak_f
    else:
        s, peak = masked_register(ref, mov, ref_m, mov_m, max_shift=max_shift,
                                  overlap_ratio=overlap_ratio, center=nominal_s)
        if s is None:
            return None, peak

    return np.array([off_x + s[1], off_y + s[0]], dtype=float), peak


# ─────────────────────────────────────────────────────────────────────────────
# Global consensus: weighted least squares and IRLS
# ─────────────────────────────────────────────────────────────────────────────

def _connected_components(n, edges):
    """Connected components (lists of node indices) of an undirected graph."""
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    seen = [False] * n
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        comps.append(comp)
    return comps


def _bridge_components(nominal, edges):
    """Nominal-offset edges joining every smaller component to the largest.

    Where the trusted measurements leave a group of tiles with no link to the
    rest of the montage, the mdoc shifts are the only information about where
    that group sits, so its tile closest to the largest component is tied to
    its nearest neighbour there at their nominal offset.
    """
    comps = sorted(_connected_components(len(nominal), edges), key=len)
    if len(comps) < 2:
        return []
    largest = comps.pop()
    big = nominal[largest]
    bridges = []
    for comp in comps:
        best = None
        for i in comp:
            dist = np.linalg.norm(big - nominal[i], axis=1)
            k = int(np.argmin(dist))
            if best is None or dist[k] < best[0]:
                best = (dist[k], i, largest[k])
        _, i, j = best
        bridges.append((i, j, nominal[j] - nominal[i]))
    return bridges


def least_squares_positions(nominal, edge_ij, edge_d, weights=None,
                            prior_ij=None, prior_d=None, prior_w=None):
    """Weighted least-squares tile positions from pairwise displacements.

    Edges with zero weight are dropped. ``prior_*`` are extra difference
    constraints with fixed weights (one row pair per edge of the series-level
    prior); they link the graph like measurements, so nominal-offset
    bridging is only needed where neither a measurement nor a prior connects
    a group of tiles. The gauge (global translation) is fixed by removing
    the two unknowns of the tile nearest the nominal centroid and pinning it
    to its nominal position — removing them *before* the solve keeps the
    system well-conditioned, which matters for IRLS convergence (see the
    comment in StitchTomo's ``_least_squares_positions``).

    Returns ``(positions, n_bridges)``.
    """
    nominal = np.asarray(nominal, dtype=float)
    n = len(nominal)
    edge_ij = np.asarray(edge_ij, dtype=int).reshape(-1, 2)
    edge_d = np.asarray(edge_d, dtype=float).reshape(-1, 2)
    weights = np.ones(len(edge_ij)) if weights is None else np.asarray(weights, float)
    used = np.flatnonzero(weights > 0)
    if prior_ij is None:
        prior_ij, prior_d, prior_w = np.zeros((0, 2), int), np.zeros((0, 2)), np.zeros(0)
    prior_ij = np.asarray(prior_ij, dtype=int).reshape(-1, 2)
    prior_d = np.asarray(prior_d, dtype=float).reshape(-1, 2)
    prior_w = np.broadcast_to(np.asarray(prior_w, dtype=float), (len(prior_ij),))
    prior_used = np.flatnonzero(prior_w > 0)
    links = edge_ij[used].tolist() + prior_ij[prior_used].tolist()
    bridges = _bridge_components(nominal, links)

    rows = [(edge_ij[e], edge_d[e], weights[e]) for e in used]
    rows += [(prior_ij[e], prior_d[e], prior_w[e]) for e in prior_used]
    rows += [((i, j), d, 1.0) for i, j, d in bridges]
    A = np.zeros((2 * len(rows), 2 * n))
    b = np.zeros(2 * len(rows))
    for r, ((i, j), d, wgt) in enumerate(rows):
        s = np.sqrt(wgt)
        for c in range(2):
            A[2 * r + c, 2 * j + c] = s
            A[2 * r + c, 2 * i + c] = -s
            b[2 * r + c] = s * d[c]

    gauge = int(np.argmin(np.linalg.norm(nominal - nominal.mean(axis=0), axis=1)))
    free = np.ones(2 * n, dtype=bool)
    free[2 * gauge:2 * gauge + 2] = False
    x = np.zeros(2 * n)
    if rows:
        x[free] = np.linalg.lstsq(A[:, free], b, rcond=None)[0]
    pos = x.reshape(n, 2)
    return pos - pos[gauge] + nominal[gauge], len(bridges)


def edge_residuals(positions, edge_ij, edge_d):
    """Disagreement (pixels) between each measurement and a set of positions."""
    edge_ij = np.asarray(edge_ij, dtype=int).reshape(-1, 2)
    pred = positions[edge_ij[:, 1]] - positions[edge_ij[:, 0]]
    return np.linalg.norm(pred - np.asarray(edge_d, float).reshape(-1, 2), axis=1)


def auto_threshold(residuals, k=3.0, floor=0.0):
    """``median + k × 1.4826 × MAD`` of the residuals, never below ``floor``."""
    residuals = np.asarray(residuals, float)
    if residuals.size == 0:
        return max(floor, 1e-12)
    med = np.median(residuals)
    mad = 1.4826 * np.median(np.abs(residuals - med))
    return max(med + k * mad, floor, 1e-12)


def irls_positions(nominal, edge_ij, edge_d, loss='tukey', threshold=None,
                   floor=2.0, n_iterations=25, tol=1e-3, max_threshold=None,
                   init_positions=None, prior_ij=None, prior_d=None, prior_w=None):
    """Iteratively reweighted least-squares consensus of tile positions.

    Starts from ``init_positions`` (default: the nominal positions; Tukey is
    not convex and needs a sensible start), re-weights every measurement by
    its residual against the current fit, re-solves, and repeats until no
    tile moves by more than ``tol`` px. Prior rows (``prior_*``) keep their
    fixed weights throughout. ``threshold`` (pixels) is fixed for the whole
    iteration; ``None`` derives it from the residuals at the starting
    positions and caps it at ``max_threshold`` when that is given.

    Returns a dict with ``positions``, ``weights``, ``inliers``,
    ``threshold``, ``n_bridges``, ``converged`` and ``iterations``.
    """
    if loss not in ('tukey', 'huber'):
        raise ValueError(f"unknown IRLS loss {loss!r}; expected 'tukey' or 'huber'")
    nominal = np.asarray(nominal, dtype=float)
    edge_ij = np.asarray(edge_ij, dtype=int).reshape(-1, 2)
    edge_d = np.asarray(edge_d, dtype=float).reshape(-1, 2)
    positions = (nominal if init_positions is None
                 else np.asarray(init_positions, dtype=float)).copy()

    if threshold is None:
        threshold = auto_threshold(edge_residuals(positions, edge_ij, edge_d), floor=floor)
        if max_threshold is not None:
            threshold = min(threshold, max(float(max_threshold), floor))
    threshold = float(max(threshold, 1e-12))

    def weight_fn(u):
        if loss == 'tukey':
            return np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        return np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))

    prior = dict(prior_ij=prior_ij, prior_d=prior_d, prior_w=prior_w)
    weights = np.ones(len(edge_ij))
    n_bridges = 0
    converged = False
    it = 0
    for it in range(1, int(n_iterations) + 1):
        weights = weight_fn(edge_residuals(positions, edge_ij, edge_d) / threshold)
        new, n_bridges = least_squares_positions(nominal, edge_ij, edge_d, weights, **prior)
        moved = np.max(np.linalg.norm(new - positions, axis=1)) if len(new) else 0.0
        positions = new
        if moved < tol:
            converged = True
            break
    if not converged:
        logger.warning("IRLS did not converge in %d iterations", n_iterations)

    return {
        'positions': positions,
        'weights': weights,
        'inliers': edge_residuals(positions, edge_ij, edge_d) <= threshold,
        'threshold': threshold,
        'n_bridges': n_bridges,
        'converged': converged,
        'iterations': it,
    }


def measure_edges(tiles, nominal, masks, cc_binning=4, max_shift=150,
                  refine_full_res=True, overlap_ratio=0.3, min_overlap_frac=0.01,
                  expected_d=None, search_px=None):
    """Measure every overlapping pair of one tilt (``position[j] - position[i]``).

    Pairs come from :func:`find_overlaps` at the nominal positions. By default
    each pair is searched within ``max_shift`` of its nominal offset. With
    ``expected_d`` (a ``{(i, j): d_xy}`` dict in corner coordinates, e.g. the
    series prior) a pair listed there is instead searched within
    ``search_px`` of that expected offset.

    Returns a dict with ``pairs``, ``edge_ij`` (n, 2), ``edge_d`` (n, 2),
    ``peaks``, ``near_expected`` (bool per edge) and ``failed`` (pairs with no
    valid peak).
    """
    nominal = np.asarray(nominal, dtype=float)
    pairs = find_overlaps(nominal, masks, min_overlap_frac)
    expected_d = expected_d or {}
    edge_ij, edge_d, peaks, near, failed = [], [], [], [], []
    for i, j in pairs:
        if (i, j) in expected_d:
            start, ms, is_near = np.asarray(expected_d[(i, j)], float), search_px, True
        else:
            start, ms, is_near = nominal[j] - nominal[i], max_shift, False
        d, peak = measure_pair(tiles[i], tiles[j], masks[i], masks[j], start,
                               cc_binning=cc_binning, max_shift=ms,
                               refine=refine_full_res, overlap_ratio=overlap_ratio)
        if d is None:
            failed.append((int(i), int(j)))
            continue
        edge_ij.append((i, j))
        edge_d.append(d)
        peaks.append(peak)
        near.append(is_near)
    return {
        'pairs': [(int(i), int(j)) for i, j in pairs],
        'edge_ij': np.asarray(edge_ij, dtype=int).reshape(-1, 2),
        'edge_d': np.asarray(edge_d, dtype=float).reshape(-1, 2),
        'peaks': [float(p) for p in peaks],
        'near_expected': near,
        'failed': failed,
    }


def _correlation_floor(refine_full_res, cc_binning):
    """Smallest meaningful tolerance: peaks are integer at the search binning."""
    return 2.0 if refine_full_res else 2.0 * max(int(cc_binning), 1)


def _fit_report(nominal, m, fit, extra_edge_fields=None):
    """JSON-serialisable report of one tilt's measurements and fit."""
    positions = fit['positions']
    edge_ij, edge_d = m['edge_ij'], m['edge_d']
    residuals = edge_residuals(positions, edge_ij, edge_d)
    edges = []
    for k, ((i, j), d) in enumerate(zip(edge_ij, edge_d)):
        e = {
            'i': int(i), 'j': int(j),
            'nominal_d_xy': (nominal[j] - nominal[i]).tolist(),
            'measured_d_xy': d.tolist(),
            'peak_ncc': m['peaks'][k],
            'weight': float(fit['weights'][k]),
            'residual_px': float(residuals[k]),
            'inlier': bool(fit['inliers'][k]),
        }
        if extra_edge_fields:
            e.update(extra_edge_fields[k])
        edges.append(e)
    return {
        'nominal_positions_xy': nominal.tolist(),
        'pairs_considered': [list(p) for p in m['pairs']],
        'pairs_failed': [list(p) for p in m['failed']],
        'refined_positions_xy': positions.tolist(),
        'correction_xy': (positions - nominal).tolist(),
        'threshold_px': fit['threshold'],
        'n_bridges': fit['n_bridges'],
        'converged': fit['converged'],
        'iterations': fit['iterations'],
        'n_edges': int(len(edge_ij)),
        'n_inliers': int(np.sum(fit['inliers'])),
        'edges': edges,
    }


def refine_positions(tiles, nominal, masks, cc_binning=4, max_shift=150,
                     refine_full_res=True, overlap_ratio=0.3,
                     min_overlap_frac=0.01, irls_loss='tukey',
                     consensus_threshold=None, max_threshold=None):
    """Measure every overlapping pair of one tilt and solve for its positions.

    The per-tilt fit: IRLS from the nominal (mdoc) positions with a threshold
    derived from the residuals there, optionally capped at ``max_threshold``.

    Returns ``(positions, report)`` where ``report`` is a JSON-serialisable
    dict of the edges, measurements, weights and fit statistics.
    """
    nominal = np.asarray(nominal, dtype=float)
    m = measure_edges(tiles, nominal, masks, cc_binning=cc_binning,
                      max_shift=max_shift, refine_full_res=refine_full_res,
                      overlap_ratio=overlap_ratio, min_overlap_frac=min_overlap_frac)
    if not len(m['edge_ij']):
        logger.warning("maskedcc: no usable overlap measurements; using nominal positions")
        report = {'nominal_positions_xy': nominal.tolist(),
                  'pairs_considered': [list(p) for p in m['pairs']],
                  'pairs_failed': [list(p) for p in m['failed']],
                  'refined_positions_xy': nominal.tolist(), 'edges': [],
                  'threshold_px': None, 'n_bridges': 0, 'converged': True}
        return nominal.copy(), report
    fit = irls_positions(nominal, m['edge_ij'], m['edge_d'], loss=irls_loss,
                         threshold=consensus_threshold,
                         floor=_correlation_floor(refine_full_res, cc_binning),
                         max_threshold=max_threshold)
    return fit['positions'], _fit_report(nominal, m, fit)


# ─────────────────────────────────────────────────────────────────────────────
# Series-level prior
# ─────────────────────────────────────────────────────────────────────────────

def corner_to_center_d(d_xy, center_i, center_j):
    """Corner-to-corner displacement → centre-to-centre (``d + c_j - c_i``)."""
    return np.asarray(d_xy, float) + np.asarray(center_j, float) - np.asarray(center_i, float)


def center_to_corner_d(d_xy, center_i, center_j):
    """Centre-to-centre displacement → corner-to-corner (``d - c_j + c_i``)."""
    return np.asarray(d_xy, float) - np.asarray(center_j, float) + np.asarray(center_i, float)


def edge_prior(tilt_angles, tilt_edges, window=None, min_tilts=3):
    """Typical centre-to-centre displacement of every tile pair, per tilt.

    ``tilt_edges[t]`` is a ``{(i, j): d_center_xy}`` dict of the pairs
    measured in tilt ``t``. With ``window=None`` the prior of a pair is the
    per-axis median of its measurements over the whole series; with
    ``window=N`` it is the median over the N tilts nearest in angle to each
    tilt (for series whose displacements drift with tilt). A pair measured in
    fewer than ``min_tilts`` of the tilts considered gets no prior.

    Returns a list (one per tilt) of ``{(i, j): prior_center_xy}`` dicts. A
    tilt gets a prior for a pair even if that pair failed in that tilt.
    """
    angles = np.asarray(tilt_angles, dtype=float)
    n = len(angles)
    keys = sorted({k for edges in tilt_edges for k in edges})
    out = [{} for _ in range(n)]
    if window is None:
        for key in keys:
            vals = [edges[key] for edges in tilt_edges if key in edges]
            if len(vals) >= min_tilts:
                med = np.median(np.asarray(vals, float), axis=0)
                for t in range(n):
                    out[t][key] = med
        return out
    window = max(int(window), 1)
    for t in range(n):
        near = np.argsort(np.abs(angles - angles[t]), kind='stable')[:window]
        for key in keys:
            vals = [tilt_edges[u][key] for u in near if key in tilt_edges[u]]
            if len(vals) >= min_tilts:
                out[t][key] = np.median(np.asarray(vals, float), axis=0)
    return out


def solve_with_prior(nominal, edge_ij, edge_d, prior_d, prior_gate_px=15.0,
                     prior_weight=0.1, loss='tukey', threshold=None,
                     max_threshold=None, floor=2.0):
    """Graph-level core of :func:`refine_positions_with_prior` (no images).

    Gates measurements farther than ``prior_gate_px`` from their prior, adds
    a fixed-weight row per prior, starts IRLS from the least-squares solution
    of priors + kept measurements, and derives the tolerance from
    ``|measured − prior|`` (capped at ``max_threshold``) unless ``threshold``
    is given. Returns a dict with ``fit`` (from :func:`irls_positions`, over
    the kept edges), ``gated`` and ``deviation`` (per input edge; NaN where
    there is no prior), ``prior_keys`` and ``prior_d``.
    """
    nominal = np.asarray(nominal, dtype=float)
    edge_ij = np.asarray(edge_ij, dtype=int).reshape(-1, 2)
    edge_d = np.asarray(edge_d, dtype=float).reshape(-1, 2)
    prior_d = {tuple(int(v) for v in k): np.asarray(d, float) for k, d in prior_d.items()}

    dev = np.array([np.linalg.norm(d - prior_d[(int(i), int(j))])
                    if (int(i), int(j)) in prior_d else np.nan
                    for (i, j), d in zip(edge_ij, edge_d)], dtype=float)
    gated = np.nan_to_num(dev, nan=0.0) > prior_gate_px
    keep = ~gated

    p_keys = sorted(prior_d)
    p_ij = np.asarray(p_keys, dtype=int).reshape(-1, 2)
    p_d = np.asarray([prior_d[k] for k in p_keys], float).reshape(-1, 2)
    prior = dict(prior_ij=p_ij, prior_d=p_d, prior_w=float(prior_weight))

    kept_ij, kept_d = edge_ij[keep], edge_d[keep]
    init, _ = least_squares_positions(nominal, kept_ij, kept_d, None, **prior)
    if threshold is None:
        kept_dev = dev[keep][~np.isnan(dev[keep])]
        res = kept_dev if kept_dev.size else edge_residuals(init, kept_ij, kept_d)
        threshold = auto_threshold(res, floor=floor)
        if max_threshold is not None:
            threshold = min(threshold, max(float(max_threshold), floor))
    fit = irls_positions(nominal, kept_ij, kept_d, loss=loss, threshold=threshold,
                         floor=floor, init_positions=init, **prior)
    return {'fit': fit, 'gated': gated, 'deviation': dev,
            'prior_keys': p_keys, 'prior_d': p_d}


def refine_positions_with_prior(tiles, nominal, masks, prior_d, cc_binning=4,
                                max_shift=150, refine_full_res=True,
                                overlap_ratio=0.3, min_overlap_frac=0.01,
                                irls_loss='tukey', consensus_threshold=None,
                                max_threshold=None, prior_gate_px=15.0,
                                prior_weight=0.1, remeasure_near_prior=True):
    """Solve one tilt's positions with a series-level prior on every edge.

    ``prior_d`` is ``{(i, j): d_xy}`` in *corner* coordinates for this tilt.

    1. Each pair with a prior is (re-)measured within ``prior_gate_px`` of it
       (``remeasure_near_prior``); pairs without one use the wide search.
    2. Measurements farther than ``prior_gate_px`` from their prior are
       gated out (they stay in the report with ``gated: true``).
    3. Every prior also enters the fit as a fixed-weight (``prior_weight``)
       row, so the graph stays connected without mdoc-offset bridging.
    4. IRLS starts from the least-squares solution of priors + gated
       measurements, not from the mdoc positions, with a threshold derived
       from ``|measured − prior|`` (capped at ``max_threshold``).

    Returns ``(positions, report)``.
    """
    nominal = np.asarray(nominal, dtype=float)
    prior_d = {k: np.asarray(v, float) for k, v in (prior_d or {}).items()}
    m = measure_edges(tiles, nominal, masks, cc_binning=cc_binning,
                      max_shift=max_shift, refine_full_res=refine_full_res,
                      overlap_ratio=overlap_ratio, min_overlap_frac=min_overlap_frac,
                      expected_d=prior_d if remeasure_near_prior else None,
                      search_px=prior_gate_px)

    sol = solve_with_prior(nominal, m['edge_ij'], m['edge_d'], prior_d,
                           prior_gate_px=prior_gate_px, prior_weight=prior_weight,
                           loss=irls_loss, threshold=consensus_threshold,
                           max_threshold=max_threshold,
                           floor=_correlation_floor(refine_full_res, cc_binning))
    fit, gated, dev, keep = sol['fit'], sol['gated'], sol['deviation'], ~sol['gated']
    p_keys, p_d = sol['prior_keys'], sol['prior_d']

    # Report every measurement, gated ones with zero weight.
    n_all = len(m['edge_ij'])
    weights = np.zeros(n_all)
    weights[keep] = fit['weights']
    inliers = np.zeros(n_all, dtype=bool)
    inliers[keep] = fit['inliers']
    full_fit = dict(fit, weights=weights, inliers=inliers)
    extra = []
    for k, (i, j) in enumerate(map(tuple, m['edge_ij'])):
        pd_ = prior_d.get((int(i), int(j)))
        extra.append({
            'prior_d_xy': None if pd_ is None else pd_.tolist(),
            'deviation_from_prior_px': None if np.isnan(dev[k]) else float(dev[k]),
            'searched_near_prior': bool(m['near_expected'][k]),
            'gated': bool(gated[k]),
        })
    report = _fit_report(nominal, m, full_fit, extra)
    report.update(
        prior_edges=[{'i': int(i), 'j': int(j), 'prior_d_xy': d.tolist()}
                     for (i, j), d in zip(p_keys, p_d)],
        n_gated=int(gated.sum()),
        prior_gate_px=float(prior_gate_px),
        prior_weight=float(prior_weight),
    )
    return fit['positions'], report


# ─────────────────────────────────────────────────────────────────────────────
# Compositing
# ─────────────────────────────────────────────────────────────────────────────

def canvas_frame(nominal, tile_shapes):
    """``(origin_xy, (height, width))`` of the canvas spanned by the nominal tiles.

    ``tile_shapes`` is one ``(h, w)`` shared by every tile, or a list with one
    per tile. The frame depends only on the nominal positions and tile sizes,
    so every tilt of a series — whatever its refined positions — lands on the
    same canvas as long as those do not change.
    """
    nominal = np.round(np.asarray(nominal, dtype=float)).astype(int)
    shapes = np.asarray(tile_shapes, dtype=int)
    if shapes.ndim == 1:
        shapes = np.broadcast_to(shapes, (len(nominal), 2))
    origin = nominal.min(axis=0)
    far = (nominal + shapes[:, ::-1]).max(axis=0)     # shapes are (h, w); positions (x, y)
    return origin, (int(far[1] - origin[1]), int(far[0] - origin[0]))


def _place(offset_xy, tile_shape, canvas_shape):
    """Canvas and tile slices for a tile placed at integer ``offset_xy``."""
    h, w = tile_shape
    ch, cw = canvas_shape
    x0, y0 = int(offset_xy[0]), int(offset_xy[1])
    cy0, cx0 = max(y0, 0), max(x0, 0)
    cy1, cx1 = min(y0 + h, ch), min(x0 + w, cw)
    if cy1 <= cy0 or cx1 <= cx0:
        return None
    return ((slice(cy0, cy1), slice(cx0, cx1)),
            (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0)))


def _edge_ramp(tile_shape, feather_px):
    """Weight rising linearly from ~0 at the tile border to 1 at ``feather_px`` in."""
    h, w = tile_shape
    f = max(int(feather_px), 1)
    ry = np.minimum(np.arange(h) + 1, np.arange(h)[::-1] + 1) / f
    rx = np.minimum(np.arange(w) + 1, np.arange(w)[::-1] + 1) / f
    return np.minimum(np.minimum(ry, 1.0)[:, None], np.minimum(rx, 1.0)[None, :]).astype(np.float32)


def compute_blend_weights(positions, origin, canvas_shape, masks,
                          composite='nearest', feather_px=100):
    """Per-tile weight arrays describing how tiles combine on the canvas.

    Returns a list with one ``(canvas_slices, tile_slices, weight)`` entry per
    tile that lands on the canvas, where ``weight`` has the shape of the
    tile's on-canvas footprint. Tiles may differ in size (each tile's shape
    is taken from its mask). Weights depend only on geometry and masks, so
    they are computed once per tilt and reused for the average and for every
    frame. Wherever at least one tile covers a pixel the weights there sum to
    one.

    composite='nearest' : each pixel comes from the single tile whose
        illuminated centroid is closest (StitchTomo's mask clipping).
    composite='feather' : tiles are cross-faded with a linear ramp of
        ``feather_px`` from each tile's border, then normalised.
    """
    offsets = np.round(np.asarray(positions, float) - origin).astype(int)
    placements = [_place(o, m.shape, canvas_shape) for o, m in zip(offsets, masks)]

    if composite == 'nearest':
        best = np.full(canvas_shape, np.inf, dtype=np.float32)
        owner = np.full(canvas_shape, -1, dtype=np.int16)
        for i, (pl, m) in enumerate(zip(placements, masks)):
            if pl is None or not m.any():
                continue
            cs, ts = pl
            yy = np.arange(m.shape[0], dtype=np.float32)[:, None]
            xx = np.arange(m.shape[1], dtype=np.float32)[None, :]
            ys, xs = np.nonzero(m)
            d = (yy - ys.mean()) ** 2 + (xx - xs.mean()) ** 2
            d = np.where(m, d, np.inf)[ts]
            win = d < best[cs]
            best[cs][win] = d[win]
            owner[cs][win] = i
        del best
        out = []
        for i, pl in enumerate(placements):
            if pl is None:
                continue
            cs, ts = pl
            out.append((cs, ts, (owner[cs] == i).astype(np.float32)))
        return out

    if composite == 'feather':
        total = np.zeros(canvas_shape, dtype=np.float32)
        raw = []
        for pl, m in zip(placements, masks):
            if pl is None:
                raw.append(None)
                continue
            cs, ts = pl
            wgt = (_edge_ramp(m.shape, feather_px) * m)[ts]
            total[cs] += wgt
            raw.append(wgt)
        out = []
        for pl, wgt in zip(placements, raw):
            if pl is None:
                continue
            cs, ts = pl
            tot = total[cs]
            out.append((cs, ts, np.divide(wgt, tot, out=np.zeros_like(wgt),
                                          where=tot > 0)))
        return out

    raise ValueError(f"unknown composite mode {composite!r}; expected 'nearest' or 'feather'")


def composite_tiles(tiles, weights, canvas_shape, fill='zero'):
    """Weighted sum of tiles on the canvas.

    Pixels no tile covers are left at 0 (``fill='zero'``, the default: they
    are simply not written) or set to the mean of the covered pixels
    (``fill='mean'``).
    """
    if fill not in ('zero', 'mean'):
        raise ValueError(f"unknown fill {fill!r}; expected 'zero' or 'mean'")
    canvas = np.zeros(canvas_shape, dtype=np.float32)
    cover = np.zeros(canvas_shape, dtype=bool) if fill == 'mean' else None
    for tile, (cs, ts, wgt) in zip(tiles, weights):
        canvas[cs] += wgt * np.asarray(tile[ts], dtype=np.float32)
        if cover is not None:
            cover[cs] |= wgt > 0
    if cover is not None and cover.any() and not cover.all():
        canvas[~cover] = float(canvas[cover].mean())
    return canvas


def resize_center(img, out_h, out_w, fill=None, center=None):
    """Crop and/or pad to ``out_h × out_w`` around a centre point.

    With ``center=None`` this is a centred crop/pad like IMOD ``clip
    resize``. ``center=(cy, cx)`` (image pixels) puts that point at the
    middle of the output instead — used to keep the montage centre fixed when
    the canvas extent changes from tilt to tilt. Padding uses ``fill``,
    defaulting to the image mean.
    """
    h, w = img.shape
    if fill is None:
        fill = float(img.mean())
    if center is None:
        y0 = (h - out_h) // 2 if h >= out_h else -((out_h - h) // 2)
        x0 = (w - out_w) // 2 if w >= out_w else -((out_w - w) // 2)
    else:
        y0 = int(np.floor(center[0] - out_h / 2))
        x0 = int(np.floor(center[1] - out_w / 2))
    out = np.full((out_h, out_w), fill, dtype=img.dtype)
    sy0, sy1 = max(y0, 0), min(y0 + out_h, h)
    sx0, sx1 = max(x0, 0), min(x0 + out_w, w)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def cast_like(arr, dtype):
    """Cast a float canvas back to the tiles' dtype, rounding and clipping ints."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(arr), info.min, info.max).astype(dtype)
    return arr.astype(dtype, copy=False)
