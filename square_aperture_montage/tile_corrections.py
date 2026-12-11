"""Per-tile corrections before stitching: Fresnel-fringe masking and a 2-D flat-field.

Adapted from Peck et al., "Montage electron tomography of vitrified specimens"
(J. Struct. Biol. 2022; PMC10081539, §3.3; reference code
``apeck12/montage/process/fresnel_gain.py``), which works on round-beam tiles.
Our tiles come from a square aperture, so:

* **Fringes** — the paper band-passes each tile (difference of Gaussians, 2 and
  6 nm), fits a circle to the bright ring the fringes leave, and masks
  everything outside the ring's inner shoulder. Here each of the four
  aperture edges is handled separately: the band-passed tile is averaged along
  the edge into a profile ``p(d)`` of distance ``d`` inward from the edge, and
  the cut is the first ``d`` past the profile's strongest excursion beyond
  which it stays below ``fraction`` of it (the paper's 20 % shoulder rule,
  applied to the envelope since fringes oscillate). The width thus follows
  defocus and specimen, rather than a fixed ``fringe_px`` trim.
* **Flat-field** — the paper fits one *radial* intensity profile per tilt and
  divides it out. Behind a square aperture the illumination falls off with
  square contours instead, so the profile here is a function of the square
  (Chebyshev) distance ``d = max(|x − cx|, |y − cy|)`` from each tile's
  illumination centre: at each tilt the tiles' profiles are normalised to 1
  near the centre, merged (pixel-weighted median), median-filtered, and the
  resulting 2-D gain map ``g(d(x, y))`` is divided out. Whether the contours
  really are square is reported as an *anisotropy*: the largest deviation of
  the profile along any of 8 directions (edge midpoints and diagonals) from
  ``g`` — rounder corners than a square's show up on the diagonals.

Also, after the tiles are positioned:

* **Overlap intensity** — a port of IMOD blendmont's ``-intensity 1|2``
  (``FixIntensityFromEdges``; ``flib/blend/solvescaling.f90``). Each overlap
  is sampled in boxes; the per-edge mean relative difference ``2(B − A)/(A + B)``
  (or the log of the mean ratio ``B/A`` when some edge differs by more than
  20 %) is solved by least squares for one scale per tile. With mode 2, a
  planar gradient shared by every tile is first taken from the summed X-edge
  and Y-edge differences over the summed piece offsets, then re-estimated
  once with the scales applied. Pixels become
  ``(I − base) · s / (1 + gx·(x − cx) + gy·(y − cy)) + base``.

Only numpy is used.
"""

import numpy as np

EDGES = ('left', 'right', 'top', 'bottom')


# ─────────────────────────────────────────────────────────────────────────────
# Band-pass
# ─────────────────────────────────────────────────────────────────────────────

def dog_filter(img, low_px, high_px):
    """Difference of Gaussians, ``G(low) * img − G(high) * img`` (sigmas in px).

    Computed in Fourier space on a reflect-padded copy, so the tile border
    does not wrap around into a false edge.
    """
    img = np.asarray(img, dtype=np.float32)
    pad = int(np.ceil(4 * max(low_px, high_px)))
    p = np.pad(img, pad, mode='reflect') if pad > 0 else img
    ky = np.fft.fftfreq(p.shape[0])[:, None]
    kx = np.fft.rfftfreq(p.shape[1])[None, :]
    k2 = kx * kx + ky * ky
    band = (np.exp(-2 * np.pi ** 2 * low_px ** 2 * k2)
            - np.exp(-2 * np.pi ** 2 * high_px ** 2 * k2))
    out = np.fft.irfft2(np.fft.rfft2(p) * band, s=p.shape)
    if pad > 0:
        out = out[pad:-pad, pad:-pad]
    return out.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Fresnel fringes
# ─────────────────────────────────────────────────────────────────────────────

def _views(a):
    """``a`` reoriented so each edge in :data:`EDGES` becomes the left edge."""
    return {'left': a, 'right': a[:, ::-1], 'top': a.T, 'bottom': a.T[:, ::-1]}


def _central(lo, hi, frac=0.8):
    """Central ``frac`` of the index range ``[lo, hi)``."""
    n = hi - lo
    m = int(round(n * (1 - frac) / 2))
    return lo + m, max(hi - m, lo + m + 1)


def detect_fringe_insets(tile, lit_mask, pixel_size_A, dog_nm=(2.0, 6.0),
                         fraction=0.2, max_px=400, fallback_px=20,
                         threshold=0.4, peak_mads=5.0):
    """Width of the Fresnel-fringe band at each edge of one tile.

    Parameters
    ----------
    tile : 2-D array
        The (uncorrected) tile.
    lit_mask : 2-D bool array
        Its thresholded beam mask *without* fringe erosion; its bounding box
        bounds the profiles along each edge.
    pixel_size_A : float
        Å per pixel, to turn ``dog_nm`` into pixels.
    dog_nm : (low, high)
        Band-pass sigmas in nm (paper: 2 and 6 nm).
    fraction : float
        Cut at the first distance past the band-passed profile's strongest
        excursion beyond which ``|p − floor|`` stays below this fraction of
        that excursion (``floor`` = median of the inner half of the strip).
    max_px : int
        Search depth inward from the aperture edge.
    fallback_px : int
        Inset used where no clear fringe is found (the fixed ``fringe_px``).
    threshold : float
        A column (row) is lit when its mean exceeds ``threshold × median`` of
        the lit pixels; the first lit one is the aperture edge.
    peak_mads : float
        The fringe peak must exceed the profile's median by this many MADs.

    Returns
    -------
    dict
        ``{edge: {'aperture_edge_px', 'fringe_px', 'inset_px', 'status'}}``
        for each edge in :data:`EDGES`. ``inset_px`` is the distance from the
        tile border to the cut; ``status`` is ``'detected'`` or
        ``'fallback'``; ``aperture_edge_px`` is 0 when the beam reaches the
        tile border (the crop is inside the aperture on that side).
    """
    tile = np.asarray(tile, dtype=np.float32)
    lit_mask = np.asarray(lit_mask, dtype=bool)
    low = float(dog_nm[0]) * 10.0 / float(pixel_size_A)
    high = float(dog_nm[1]) * 10.0 / float(pixel_size_A)
    lit_vals = tile[lit_mask] if lit_mask.any() else tile.ravel()
    med_lit = float(np.median(lit_vals))
    level = float(threshold) * med_lit
    # Fill the dark area outside the aperture with the lit level before
    # band-passing, so the dark-to-lit step adds no lobe of its own and the
    # band-passed profile shows the fringes alone.
    from .maskedcc_stitch import _box_filter
    dark = _box_filter(tile, 5) <= level
    band = dog_filter(np.where(dark, med_lit, tile), low, high)

    rows = np.where(lit_mask.any(axis=1))[0]
    cols = np.where(lit_mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        rows = np.arange(tile.shape[0])
        cols = np.arange(tile.shape[1])
    # Extent of the lit region along each edge (the axis the profile averages).
    along = {'left': (rows[0], rows[-1] + 1), 'right': (rows[0], rows[-1] + 1),
             'top': (cols[0], cols[-1] + 1), 'bottom': (cols[0], cols[-1] + 1)}

    tv, bv = _views(tile), _views(band)
    out = {}
    for edge in EDGES:
        t, b = tv[edge], bv[edge]
        a0, a1 = _central(*along[edge])
        raw = t[a0:a1].mean(axis=0)
        lit_cols = np.where(raw > level)[0]
        e = int(lit_cols[0]) if lit_cols.size else 0
        # Never past the middle of the lit region (the opposite edge's fringes).
        across = along['top'] if edge in ('left', 'right') else along['left']
        depth = int(min(max_px, (across[1] - across[0]) // 2, t.shape[1] - e))
        p = b[a0:a1, e:e + depth].mean(axis=0).astype(np.float64)
        status, d_cut = 'fallback', None
        if p.size >= 8:
            # Floor: the deep inside of the strip, well past any fringe.
            floor = float(np.median(p[p.size // 2:]))
            mad = float(np.median(np.abs(p[p.size // 2:] - floor))) or 1e-12
            dev = np.abs(p - floor)
            # Strongest fringe excursion, bright or dark (which one dominates
            # depends on defocus and on where the aperture edge falls).
            d_peak = int(np.argmax(dev))
            if dev[d_peak] > peak_mads * 1.4826 * mad:
                # Fringes oscillate, so use the envelope: the cut is the first
                # d past the peak beyond which |p − floor| never again exceeds
                # `fraction` of the peak height.
                norm = dev[d_peak:] / float(dev[d_peak])
                env = np.maximum.accumulate(norm[::-1])[::-1]
                below = np.where(env <= fraction)[0]
                if below.size and d_peak + int(below[0]) < p.size // 2:
                    d_cut = d_peak + int(below[0])
                    status = 'detected'
        if d_cut is None:
            # As make_beam_mask: the lit edge eroded by fringe_px.
            d_cut = int(fallback_px)
        out[edge] = {'aperture_edge_px': e, 'fringe_px': int(d_cut),
                     'inset_px': int(e + d_cut), 'status': status}
    return out


def fringe_mask(lit_mask, insets):
    """``lit_mask`` restricted to the rectangle inside the fringe cuts."""
    m = np.asarray(lit_mask, dtype=bool).copy()
    h, w = m.shape
    l, r = insets['left']['inset_px'], insets['right']['inset_px']
    t, b = insets['top']['inset_px'], insets['bottom']['inset_px']
    rect = np.zeros_like(m)
    rect[t:max(h - b, t), l:max(w - r, l)] = True
    return m & rect


# ─────────────────────────────────────────────────────────────────────────────
# 2-D flat-field with square contours
# ─────────────────────────────────────────────────────────────────────────────

def _square_distance(xx, yy, center):
    """Chebyshev distance ``max(|x − cx|, |y − cy|)``."""
    return np.maximum(np.abs(xx - float(center[0])), np.abs(yy - float(center[1])))


def _bin_image(img, bin_px):
    b = max(int(bin_px), 1)
    h, w = img.shape
    hb, wb = h // b, w // b
    return np.asarray(img[:hb * b, :wb * b], np.float64).reshape(hb, b, wb, b).mean(axis=(1, 3))


def square_profile(img, mask, center, bin_px=4, n_bins=None, sectors=0):
    """Sum and pixel count per square-distance bin (width ``bin_px``) over ``mask``.

    Computed on a ``bin_px``-binned copy. ``sectors > 0`` also splits each bin
    into that many angular sectors centred on 0°, 360°/sectors, … (with 8:
    the four edge midpoints and the four diagonals); the returned arrays then
    have shape ``(sectors, n_bins)``.

    Returns ``(sums, counts)``; counts are in full-resolution pixels.
    """
    b = max(int(bin_px), 1)
    h, w = img.shape
    hb, wb = h // b, w // b
    mb = np.asarray(mask[:hb * b, :wb * b], bool).reshape(hb, b, wb, b).all(axis=(1, 3))
    yy = (np.arange(hb) + 0.5)[:, None] * b
    xx = (np.arange(wb) + 0.5)[None, :] * b
    dist = _square_distance(xx, yy, center)
    v = _bin_image(img, b)[mb]
    di = (dist[mb] / b).astype(int)
    if n_bins is None:
        n_bins = int(di.max()) + 1 if di.size else 1
    keep = di < n_bins
    v, di = v[keep], di[keep]
    if sectors:
        phi = np.arctan2(yy - float(center[1]), xx - float(center[0]))
        phi = np.broadcast_to(phi, mb.shape)[mb][keep]
        si = np.round(phi / (2 * np.pi / sectors)).astype(int) % sectors
        idx = si * n_bins + di
        sums = np.bincount(idx, v, minlength=sectors * n_bins).reshape(sectors, n_bins)
        counts = np.bincount(idx, minlength=sectors * n_bins).reshape(sectors, n_bins)
    else:
        sums = np.bincount(di, v, minlength=n_bins)
        counts = np.bincount(di, minlength=n_bins)
    return sums, counts * b * b


def _weighted_median(values, weights):
    """Weighted median of each column of ``values`` (NaN entries ignored)."""
    out = np.full(values.shape[1], np.nan)
    for j in range(values.shape[1]):
        v, w = values[:, j], weights[:, j]
        ok = np.isfinite(v) & (w > 0)
        if not ok.any():
            continue
        v, w = v[ok], w[ok]
        o = np.argsort(v)
        c = np.cumsum(w[o])
        out[j] = v[o][np.searchsorted(c, 0.5 * c[-1])]
    return out


def _median_filter_1d(x, k):
    k = max(int(k), 1) | 1
    if k <= 1 or x.size < 2:
        return x
    from numpy.lib.stride_tricks import sliding_window_view
    p = np.pad(x, k // 2, mode='edge')
    return np.median(sliding_window_view(p, k), axis=-1)


def _fill_profile(g):
    """Interpolate interior NaNs and hold the ends constant."""
    ok = np.isfinite(g)
    if not ok.any():
        return np.ones_like(g)
    i = np.arange(g.size)
    return np.interp(i, i[ok], g[ok])


def _mask_extent(mask, center):
    """Square distance from ``center`` to the nearest and the farthest edge of
    a mask's bounding box: square contours are complete up to the first."""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0:
        return 0.0, 0.0
    x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    cx, cy = float(center[0]), float(center[1])
    near = max(min(cx - x0, x1 - cx, cy - y0, y1 - cy), 0.0)
    far = max(cx - x0, x1 - cx, cy - y0, y1 - cy)
    return float(near), float(far)


def fit_square_flatfield(tiles, masks, centers, norm_frac=0.1, medfilt_px=None,
                         max_correction=1.5, min_coverage=0.05, bin_px=4,
                         n_sectors=8):
    """One square-contour flat-field profile for a set of tiles (one tilt).

    Each tile's mean intensity against the square distance ``d`` (over its
    mask, about its centre) is taken, dropping bins that hold less than
    ``min_coverage`` of a full square contour. Each tile's scale is first its
    mean inside ``norm_frac × d_in`` (``d_in``: the median over tiles of the
    distance to the nearest mask edge, up to which square contours are
    complete), then refined against the merged profile over every distance,
    so specimen at one tile's centre does not set its scale. The scaled
    profiles are merged by a pixel-count-weighted median per ``d``,
    median-filtered (``medfilt_px``; ``None`` = ``d_in / 10``), held constant
    past the last bin with data, normalised to 1 inside ``norm_frac × d_in``,
    and clipped to ``[1/max_correction, max_correction]``.

    Returns a dict: ``d`` (px, bin centres), ``g`` (the gain, ≈1 at the
    centre), ``d_in``, ``d_max``, ``g_at_d_in``, ``g_at_d_max``,
    ``anisotropy`` (max |sector profile / g − 1| over the 8 directions, where
    ``g`` is measured), ``sector_angles_deg``, ``sector_max_deviation`` and
    ``n_tiles``.
    """
    b = max(int(bin_px), 1)
    ext = [_mask_extent(m, c) for m, c in zip(masks, centers)]
    d_in = float(np.median([e[0] for e in ext]))
    d_max = float(max(e[1] for e in ext))
    n_bins = int(np.ceil(d_max / b)) + 1
    d = (np.arange(n_bins) + 0.5) * b
    contour = 8 * d * b                      # pixels in a full square contour bin
    d_norm = max(norm_frac * d_in, 2 * b)
    k = (medfilt_px if medfilt_px else d_in / 10.0) / b

    raw, wts, sraw, swts = [], [], [], []
    for img, m, c in zip(tiles, masks, centers):
        s, n = square_profile(img, m, c, b, n_bins)
        ss, sn = square_profile(img, m, c, b, n_bins, sectors=n_sectors)
        with np.errstate(invalid='ignore', divide='ignore'):
            pk, spk = s / n, ss / sn
        pk[(n == 0) | (n / contour < min_coverage)] = np.nan
        spk[(sn == 0) | (sn < min_coverage * contour / n_sectors)] = np.nan
        inner = (d <= d_norm) & np.isfinite(pk)
        if not inner.any() or not np.nansum(pk[inner]) > 0:
            continue
        raw.append(pk)
        wts.append(n.astype(float))
        sraw.append(spk)
        swts.append(sn.astype(float))

    d_data = 0.0          # largest d where g is measured, not held
    g = np.ones(n_bins)
    anis, sect_dev = 0.0, []
    if raw:
        P, W = np.array(raw), np.array(wts)
        # Each tile's scale: first from its centre, then refined against the
        # merged profile over every distance it covers, so one tile's
        # specimen at the centre does not set its whole profile.
        inner = d <= d_norm
        scale = np.array([np.nansum(p[inner] * w[inner]) / np.sum(w[inner & np.isfinite(p)])
                          for p, w in zip(P, W)])
        for _ in range(3):
            gm = _weighted_median(P / scale[:, None], W)
            with np.errstate(invalid='ignore', divide='ignore'):
                ratio = P / gm[None, :]
            for t in range(len(P)):
                ok = np.isfinite(ratio[t])
                if ok.any():
                    scale[t] = _weighted_median(ratio[t][ok][None, :].T, W[t][ok][None, :].T)[0]
        gm = _weighted_median(P / scale[:, None], W)
        last = np.where(np.isfinite(gm))[0]
        if last.size:
            g = _fill_profile(gm)
            g[:last[-1] + 1] = _median_filter_1d(g[:last[-1] + 1], k)
            g[last[-1] + 1:] = g[last[-1]]
            d_data = float(d[last[-1]])
            g = g / np.mean(g[inner]) if inner.any() else g / g[0]

        # Are the contours square? Each direction's profile (the same tiles,
        # same scales, merged the same way) against g, where g is measured.
        SP, SW = np.array(sraw), np.array(swts)
        g0 = np.mean(_fill_profile(gm)[inner]) if inner.any() else 1.0
        for si in range(n_sectors):
            sg = _weighted_median(SP[:, si] / scale[:, None], SW[:, si]) / g0
            ok = np.isfinite(sg) & (d > d_norm) & (d <= d_data)
            if ok.sum() < 3:
                sect_dev.append(None)
                continue
            dev = _median_filter_1d(sg[ok], k) / g[ok] - 1.0
            dv = float(np.max(np.abs(dev)))
            sect_dev.append(dv)
            anis = max(anis, dv)
    g = np.clip(g, 1.0 / max_correction, max_correction)

    return {
        'd': d, 'g': g, 'd_in': d_in, 'd_max': d_max, 'd_norm': float(d_norm),
        'g_at_d_in': float(np.interp(d_in, d, g)),
        'g_at_d_max': float(np.interp(d_max, d, g)),
        'anisotropy': float(anis),
        'sector_angles_deg': [360.0 * i / n_sectors for i in range(n_sectors)],
        'sector_max_deviation': sect_dev,
        'n_tiles': len(raw),
    }


def flatfield_map(shape, center, d, g):
    """The 2-D gain image ``g(max(|x − cx|, |y − cy|))`` for a tile of ``shape``."""
    h, w = (int(v) for v in shape[-2:])
    yy = np.arange(h, dtype=np.float32)[:, None] + 0.5
    xx = np.arange(w, dtype=np.float32)[None, :] + 0.5
    dist = _square_distance(xx, yy, center)
    return np.interp(dist.ravel(), np.asarray(d, np.float64),
                     np.asarray(g, np.float64)).reshape(h, w).astype(np.float32)


def apply_flatfield(img, center, d, g):
    """``img`` divided by the square-contour flat-field about ``center``."""
    img = np.asarray(img, dtype=np.float32)
    return img / flatfield_map(img.shape, center, d, g)


def flatfield_summary(ff, n_sub=64):
    """JSON-friendly copy of :func:`fit_square_flatfield`'s result (``d``/``g``
    subsampled to about ``n_sub`` points for the report)."""
    d, g = np.asarray(ff['d']), np.asarray(ff['g'])
    step = max(len(d) // n_sub, 1)
    out = {k: v for k, v in ff.items() if k not in ('d', 'g')}
    out['d_sub'] = d[::step].round(1).tolist()
    out['g_sub'] = g[::step].round(4).tolist()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Overlap intensity (port of blendmont -intensity 1|2)
# ─────────────────────────────────────────────────────────────────────────────

def _overlap_edges(tiles, masks, positions, centers, min_overlap_frac=0.01,
                   box_px=None, n_target=2000, min_per_edge=10):
    """Box-sampled overlap zones of every overlapping pair at ``positions``.

    Each edge is labelled X (``axis`` 0) or Y (1) by its larger offset and
    ordered so tile ``A`` is the lower (left / top) one, as in blendmont;
    diagonal neighbours are skipped.
    A box counts only if it lies wholly inside both tiles' masks. Box means
    are ``va`` (tile A) and ``vb`` (tile B); ``xa, ya`` / ``xb, yb`` are the
    box centres in each tile's coordinates relative to its centre.

    Box size (``box_px`` None): about ``n_target`` boxes over all edges, at
    least ``min_per_edge`` per edge (blendmont's defaults).
    """
    from .maskedcc_stitch import find_overlaps, _overlap_slices
    pos = np.round(np.asarray(positions, float)).astype(int)
    centers = np.asarray(centers, float)
    raw = []
    for i, j in find_overlaps(pos, masks, min_overlap_frac):
        d = pos[j] - pos[i]
        axis = 0 if abs(d[0]) >= abs(d[1]) else 1
        a, b = (i, j) if d[axis] > 0 else (j, i)
        dx, dy = pos[b] - pos[a]
        (ha, wa), (hb, wb) = masks[a].shape, masks[b].shape
        ra, rb = _overlap_slices(int(dy), ha, hb)
        ca, cb = _overlap_slices(int(dx), wa, wb)
        # Side neighbours only, as blendmont's X / Y edges: the overlap must run
        # along at least half the shorter tile side (a diagonal neighbour's
        # corner overlap does not).
        along = (ra.stop - ra.start) if axis == 0 else (ca.stop - ca.start)
        if along < 0.5 * min(ha, wa, hb, wb):
            continue
        common = masks[a][ra, ca] & masks[b][rb, cb]
        raw.append((a, b, axis, int(dx), int(dy), ra, ca, rb, cb, common))
    if not raw:
        return []
    if box_px is None:
        total = sum(int(r[-1].sum()) for r in raw)
        box_px = max(int(np.sqrt(total / n_target)), 1)
    edges = []
    for a, b, axis, dx, dy, ra, ca, rb, cb, common in raw:
        bx = max(1, min(int(box_px), int(np.sqrt(max(common.sum(), 1) / min_per_edge))))
        ny, nx = common.shape[0] // bx, common.shape[1] // bx
        e = {'A': a, 'B': b, 'axis': axis, 'box_px': bx, 'n_boxes': 0}
        if ny and nx:
            def blocks(x):
                return x[:ny * bx, :nx * bx].reshape(ny, bx, nx, bx)
            full = blocks(common).all(axis=(1, 3))
            if full.any():
                va = blocks(np.asarray(tiles[a][ra, ca], np.float64)).mean(axis=(1, 3))[full]
                vb = blocks(np.asarray(tiles[b][rb, cb], np.float64)).mean(axis=(1, 3))[full]
                iy, ix = np.nonzero(full)
                ya = ra.start + (iy + 0.5) * bx      # box centres, tile-A pixel-edge coords
                xa = ca.start + (ix + 0.5) * bx
                e.update(n_boxes=int(full.sum()), va=va, vb=vb,
                         xa=xa - centers[a][0], ya=ya - centers[a][1],
                         xb=xa - dx - centers[b][0], yb=ya - dy - centers[b][1])
        edges.append(e)
    return edges


def _overlap_diffs(edges, scales, g, zero_base, do_piece, do_grad):
    """blendmont ``getAverageDiffs``: per-edge mean relative difference and
    mean ratio (B vs A) after optional piece scaling and gradient correction,
    and the gradient implied by them (sum of X-edge differences over the sum
    of X-edge offsets; Y likewise)."""
    diff = np.zeros(len(edges))
    ratio = np.ones(len(edges))
    e_sum, o_sum, n_sum = np.zeros(2), np.zeros(2), np.zeros(2)
    for k, e in enumerate(edges):
        A = e['va'] - zero_base
        B = e['vb'] - zero_base
        if do_piece:
            A = A * scales[e['A']]
            B = B * scales[e['B']]
        if do_grad:
            A = A / (1.0 + g[0] * e['xa'] + g[1] * e['ya'])
            B = B / (1.0 + g[0] * e['xb'] + g[1] * e['yb'])
        diff[k] = np.mean(2.0 * (B - A) / (A + B))
        ratio[k] = np.mean(B / A)
        ax = e['axis']
        e_sum[ax] += diff[k]
        o_sum[ax] += np.mean(e['xb'] - e['xa']) if ax == 0 else np.mean(e['yb'] - e['ya'])
        n_sum[ax] += 1
    grad = np.where((n_sum > 0) & (o_sum != 0), e_sum / np.where(o_sum != 0, o_sum, 1), 0.0)
    return diff, ratio, grad


def _solve_scalings(edges, n_tiles, diff, ratio, crit_for_logs=0.2):
    """blendmont ``findBestScalings``: least-squares piece scalings from edge
    differences, solutions summing to zero (per connected group; tiles with no
    edge get 1). Logs of the ratios are used when every ratio > 0.001 and some
    edge differs by more than ``crit_for_logs``."""
    use_logs = bool(ratio.min() > 0.001 and np.abs(diff).max() > crit_for_logs)
    rhs = np.log(np.maximum(ratio, 1e-6)) if use_logs else diff
    M = np.zeros((len(edges), n_tiles))
    for k, e in enumerate(edges):
        M[k, e['B']] += 1.0
        M[k, e['A']] -= 1.0
    # sol_B - sol_A = -rhs; the minimum-norm solution sums to zero over each
    # connected group and leaves unconnected tiles at zero.
    sol = np.linalg.lstsq(M, -rhs, rcond=None)[0]
    scales = np.exp(sol) if use_logs else 1.0 / (1.0 - sol)
    return scales, use_logs


def _components(edges, n_tiles):
    parent = list(range(n_tiles))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in edges:
        parent[find(e['A'])] = find(e['B'])
    linked = {e['A'] for e in edges} | {e['B'] for e in edges}
    return len({find(t) for t in linked}), sorted(set(range(n_tiles)) - linked)


def fit_overlap_intensity(tiles, masks, positions, centers, mode=2,
                          min_overlap_frac=0.01, max_correction=1.5, box_px=None,
                          base=0.0):
    """Per-tile intensity scales (and, ``mode`` 2, a shared planar gradient)
    from the tiles' overlaps at ``positions`` — blendmont's ``-intensity``.

    ``centers`` are the tiles' centres (x, y) in pixel-edge coordinates (pixel
    ``i`` spans ``[i, i + 1)``); the gradient is measured about them.
    ``base`` is blendmont's ``-base``: lowered, if needed, to 2 % of the
    sampled range below the lowest sampled intensity.

    Returns a JSON-friendly dict; apply it with :func:`apply_overlap_intensity_fit`.
    """
    if mode not in (1, 2):
        raise ValueError(f"overlap intensity mode must be 1 or 2; got {mode!r}")
    n = len(tiles)
    all_edges = _overlap_edges(tiles, masks, positions, centers,
                               min_overlap_frac=min_overlap_frac, box_px=box_px)
    edges = [e for e in all_edges if e['n_boxes'] > 0]
    sizes = np.array([t.shape for t in tiles], float)
    out = {'mode': int(mode), 'scales': [1.0] * n, 'gradient_xy': [0.0, 0.0],
           'gradient_pct_xy': [0.0, 0.0], 'base': float(base), 'use_logs': False,
           'n_edges': len(edges), 'n_edges_unsampled': len(all_edges) - len(edges),
           'edges': [], 'diff_mean_before': 0.0, 'diff_max_before': 0.0,
           'diff_mean_after': 0.0, 'diff_max_after': 0.0,
           'n_groups': 0, 'unconstrained_tiles': list(range(n)),
           'max_correction': float(max_correction), 'clipped': False}
    if not edges:
        return out

    vals = np.concatenate([np.concatenate([e['va'], e['vb']]) for e in edges])
    zb = float(min(base, vals.min() - 0.02 * (vals.max() - vals.min())))

    g = np.zeros(2)
    if mode > 1:
        _, _, g = _overlap_diffs(edges, None, g, zb, False, False)
        diff, ratio, _ = _overlap_diffs(edges, None, g, zb, False, True)
    else:
        diff, ratio, _ = _overlap_diffs(edges, None, g, zb, False, False)
    scales, use_logs = _solve_scalings(edges, n, diff, ratio)
    if mode > 1:
        _, _, g_inc = _overlap_diffs(edges, scales, g, zb, True, True)
        g = g + g_inc
        diff, ratio, _ = _overlap_diffs(edges, None, g, zb, False, True)
        scales, use_logs = _solve_scalings(edges, n, diff, ratio)

    before, _, _ = _overlap_diffs(edges, None, np.zeros(2), zb, False, False)
    after, _, _ = _overlap_diffs(edges, scales, g, zb, True, mode > 1)

    # Clip check: the correction factor s / (1 + g·r) at each tile's corners.
    clipped = False
    for k in range(n):
        h, w = sizes[k]
        cx, cy = np.asarray(centers[k], float)
        for x, y in ((0, 0), (w, 0), (0, h), (w, h)):
            f = scales[k] / max(1.0 + g[0] * (x - cx) + g[1] * (y - cy), 1e-3)
            if not (1.0 / max_correction <= f <= max_correction):
                clipped = True
    n_groups, lonely = _components(edges, n)
    out.update(
        scales=[float(v) for v in scales],
        gradient_xy=[float(v) for v in g],
        gradient_pct_xy=[float(g[0] * np.median(sizes[:, 1]) * 100),
                         float(g[1] * np.median(sizes[:, 0]) * 100)],
        base=zb, use_logs=use_logs,
        edges=[{'A': e['A'], 'B': e['B'], 'axis': 'xy'[e['axis']],
                'box_px': e['box_px'], 'n_boxes': e['n_boxes'],
                'diff_before': float(db), 'diff_after': float(da)}
               for e, db, da in zip(edges, before, after)],
        diff_mean_before=float(np.mean(np.abs(before))),
        diff_max_before=float(np.max(np.abs(before))),
        diff_mean_after=float(np.mean(np.abs(after))),
        diff_max_after=float(np.max(np.abs(after))),
        n_groups=int(n_groups), unconstrained_tiles=lonely, clipped=bool(clipped))
    return out


def apply_overlap_intensity(img, center, scale, gradient_xy, base=0.0,
                            max_correction=1.5):
    """``(img − base) · f + base`` with ``f = scale / (1 + gx·(x − cx) + gy·(y − cy))``
    (blendmont's ``scaleOneCachedPiece``), ``f`` clipped to ``[1/x, x]``."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[-2:]
    cx, cy = float(center[0]), float(center[1])
    gx, gy = (float(v) for v in gradient_xy)
    yy = np.arange(h, dtype=np.float64)[:, None] + 0.5 - cy
    xx = np.arange(w, dtype=np.float64)[None, :] + 0.5 - cx
    den = np.maximum(1.0 + gx * xx + gy * yy, 1e-3)
    f = np.clip(float(scale) / den, 1.0 / max_correction, max_correction).astype(np.float32)
    return (img - np.float32(base)) * f + np.float32(base)


def apply_overlap_intensity_fit(tiles, centers, fit):
    """Apply :func:`fit_overlap_intensity`'s result to every tile."""
    return [apply_overlap_intensity(t, c, s, fit['gradient_xy'], fit['base'],
                                    fit['max_correction'])
            for t, c, s in zip(tiles, centers, fit['scales'])]
