"""Per-tile corrections before stitching: Fresnel-fringe masking and radial gain.

Adapted from Peck et al., "Montage electron tomography of vitrified specimens"
(J. Struct. Biol. 2022; PMC10081539, §3.3; reference code
``apeck12/montage/process/fresnel_gain.py``), which works on round-beam tiles.
Our tiles come from a square aperture, so:

* **Fringes** — the paper band-passes each tile (difference of Gaussians, 2 and
  6 nm), fits a circle to the bright ring the fringes leave, and masks
  everything outside the ring's inner shoulder. Here each of the four
  aperture edges is handled separately: the band-passed tile is averaged along
  the edge into a profile ``p(d)`` of distance ``d`` inward from the edge, and
  the cut is the first ``d`` past the profile's peak where it has fallen to
  ``fraction`` of the peak (the paper's 20 % shoulder rule). The width thus
  follows defocus and specimen, rather than a fixed ``fringe_px`` trim.
* **Radial gain** — as in the paper: at each tilt the tiles' radial intensity
  profiles (about each tile's illumination centre) are normalised to 1 near
  the centre, merged, median-filtered and divided out with linear
  interpolation. On a square tile only annuli up to the inscribed radius are
  complete; past it only the corner arcs exist, so bins are weighted by the
  pixels they actually hold and dropped below a minimum coverage. Whether the
  falloff really is radial (and not, say, following the square) is reported
  as an *anisotropy*: the largest deviation of any of 8 angular sectors'
  profiles from the radial model.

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
# Radial gain
# ─────────────────────────────────────────────────────────────────────────────

def _binned_geometry(shape, mask, center, bin_px):
    """Binned mask, and each binned pixel's radius and angle about ``center``."""
    b = max(int(bin_px), 1)
    h, w = shape
    hb, wb = h // b, w // b
    mb = np.asarray(mask[:hb * b, :wb * b], bool).reshape(hb, b, wb, b).all(axis=(1, 3))
    yy = (np.arange(hb) + 0.5) * b
    xx = (np.arange(wb) + 0.5) * b
    dx = xx[None, :] - float(center[0])
    dy = yy[:, None] - float(center[1])
    return mb, np.hypot(dx, dy), np.arctan2(dy, dx)


def _bin_image(img, bin_px):
    b = max(int(bin_px), 1)
    h, w = img.shape
    hb, wb = h // b, w // b
    return np.asarray(img[:hb * b, :wb * b], np.float64).reshape(hb, b, wb, b).mean(axis=(1, 3))


def radial_profile(img, mask, center, bin_px=4, n_bins=None, sectors=0):
    """Sum, pixel count, per radius bin (width ``bin_px``) over ``mask``.

    Computed on a ``bin_px``-binned copy. ``sectors > 0`` also splits each bin
    into that many angular sectors centred on 0°, 360°/sectors, …; then the
    returned arrays have shape ``(sectors, n_bins)``.

    Returns ``(sums, counts)``; counts are in full-resolution pixels.
    """
    b = max(int(bin_px), 1)
    mb, rho, phi = _binned_geometry(img.shape, mask, center, b)
    v = _bin_image(img, b)[mb]
    ri = (rho[mb] / b).astype(int)
    if n_bins is None:
        n_bins = int(ri.max()) + 1 if ri.size else 1
    keep = ri < n_bins
    v, ri = v[keep], ri[keep]
    if sectors:
        width = 2 * np.pi / sectors
        si = (np.round(phi[mb][keep] / width).astype(int)) % sectors
        idx = si * n_bins + ri
        sums = np.bincount(idx, v, minlength=sectors * n_bins).reshape(sectors, n_bins)
        counts = np.bincount(idx, minlength=sectors * n_bins).reshape(sectors, n_bins)
    else:
        sums = np.bincount(ri, v, minlength=n_bins)
        counts = np.bincount(ri, minlength=n_bins)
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


def _mask_radii(mask, center):
    """Inscribed and corner radius of a mask's bounding box about ``center``."""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0:
        return 0.0, 0.0
    x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    cx, cy = float(center[0]), float(center[1])
    r_in = max(min(cx - x0, x1 - cx, cy - y0, y1 - cy), 0.0)
    r_corner = max(np.hypot(x - cx, y - cy) for x in (x0, x1) for y in (y0, y1))
    return float(r_in), float(r_corner)


def fit_radial_gain(tiles, masks, centers, norm_frac=0.1, medfilt_px=None,
                    max_correction=1.5, min_coverage=0.05, bin_px=4,
                    n_sectors=8):
    """One radial gain profile for a set of tiles (one tilt).

    Each tile's radial mean (over its mask, about its centre) is divided by
    its mean inside ``norm_frac × R_in``, ``R_in`` being the median inscribed
    radius of the tiles' masks. Bins that hold less than ``min_coverage`` of a
    full annulus are dropped (on a square tile, the far corner arcs). The
    tiles are merged by a pixel-count-weighted median per radius,
    median-filtered (``medfilt_px``; ``None`` = ``R_in / 10``), held constant
    past the last bin with data, and clipped to
    ``[1/max_correction, max_correction]``.

    Returns a dict: ``r`` (px, bin centres), ``g`` (the gain, ≈1 at the
    centre), ``r_in``, ``r_corner``, ``g_at_r_in``, ``g_at_r_corner``,
    ``anisotropy`` (max |sector profile / g − 1| over the 8 sectors at the
    edge midpoints and diagonals, where ``g`` is measured) and
    ``sector_angles_deg``.
    """
    b = max(int(bin_px), 1)
    radii = [_mask_radii(m, c) for m, c in zip(masks, centers)]
    r_in = float(np.median([r[0] for r in radii]))
    r_corner = float(max(r[1] for r in radii))
    n_bins = int(np.ceil(r_corner / b)) + 1
    r = (np.arange(n_bins) + 0.5) * b
    annulus = 2 * np.pi * r * b
    r_norm = max(norm_frac * r_in, 2 * b)

    prof, wts, sect_sum, sect_cnt = [], [], 0.0, 0.0
    for img, m, c in zip(tiles, masks, centers):
        s, n = radial_profile(img, m, c, b, n_bins)
        ss, sn = radial_profile(img, m, c, b, n_bins, sectors=n_sectors)
        inner = (r <= r_norm) & (n > 0)
        if not inner.any() or s[inner].sum() == 0:
            continue
        ref = s[inner].sum() / n[inner].sum()
        with np.errstate(invalid='ignore', divide='ignore'):
            pk = s / n / ref
        cov = n / annulus
        pk[(n == 0) | (cov < min_coverage)] = np.nan
        prof.append(pk)
        wts.append(n.astype(float))
        sect_sum = sect_sum + ss / ref
        sect_cnt = sect_cnt + sn
    r_data = 0.0          # largest radius where g is measured, not held
    if not prof:
        g = np.ones(n_bins)
    else:
        g = _weighted_median(np.array(prof), np.array(wts))
        last = np.where(np.isfinite(g))[0]
        k = (medfilt_px if medfilt_px else r_in / 10.0) / b
        if last.size:
            g = _fill_profile(g)
            g[:last[-1] + 1] = _median_filter_1d(g[:last[-1] + 1], k)
            g[last[-1] + 1:] = g[last[-1]]
            r_data = float(r[last[-1]])
        else:
            g = np.ones(n_bins)
    g = np.clip(g, 1.0 / max_correction, max_correction)

    # Is the falloff radial? Compare each sector's (smoothed) profile with g
    # where that sector holds enough of its share of the annulus.
    anis, sect_dev = 0.0, []
    if prof:
        k = (medfilt_px if medfilt_px else r_in / 10.0) / b
        with np.errstate(invalid='ignore', divide='ignore'):
            sp = sect_sum / sect_cnt
        for si in range(n_sectors):
            ok = ((sect_cnt[si] >= min_coverage * annulus / n_sectors)
                  & (r > r_norm) & (r <= r_data))
            if ok.sum() < 3:
                sect_dev.append(None)
                continue
            dev = _median_filter_1d(sp[si][ok], k) / g[ok] - 1.0
            d = float(np.max(np.abs(dev)))
            sect_dev.append(d)
            anis = max(anis, d)

    return {
        'r': r, 'g': g, 'r_in': r_in, 'r_corner': r_corner, 'r_norm': float(r_norm),
        'g_at_r_in': float(np.interp(r_in, r, g)),
        'g_at_r_corner': float(np.interp(r_corner, r, g)),
        'anisotropy': float(anis),
        'sector_angles_deg': [360.0 * i / n_sectors for i in range(n_sectors)],
        'sector_max_deviation': sect_dev,
        'n_tiles': len(prof),
    }


def apply_radial_gain(img, center, r, g):
    """``img`` divided by the gain profile ``g(r)`` about ``center``."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape
    yy = np.arange(h, dtype=np.float32)[:, None] + 0.5 - np.float32(center[1])
    xx = np.arange(w, dtype=np.float32)[None, :] + 0.5 - np.float32(center[0])
    rho = np.sqrt(xx * xx + yy * yy)
    gain = np.interp(rho.ravel(), np.asarray(r, np.float64),
                     np.asarray(g, np.float64)).reshape(h, w).astype(np.float32)
    return img / gain


def gain_summary(gain, n_sub=64):
    """JSON-friendly copy of :func:`fit_radial_gain`'s result (``r``/``g``
    subsampled to about ``n_sub`` points for the report)."""
    r, g = np.asarray(gain['r']), np.asarray(gain['g'])
    step = max(len(r) // n_sub, 1)
    out = {k: v for k, v in gain.items() if k not in ('r', 'g')}
    out['r_sub'] = r[::step].round(1).tolist()
    out['g_sub'] = g[::step].round(4).tolist()
    return out
