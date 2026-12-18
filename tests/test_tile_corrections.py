"""Tests for the tile corrections (Fresnel-fringe masking, square flat-field).

Synthetic square-aperture tiles only: a dark surround, decaying fringes along
each aperture edge with a known envelope, and an illumination falloff with
square (or, as a negative control, circular) contours about an off-centre beam.
"""

import numpy as np
import pytest

from square_aperture_montage import maskedcc_stitch as mcc
from square_aperture_montage import tile_corrections as tc

from test_maskedcc import (BASE, TILE, _run_series, _truth_and_nominal, _world,
                           _write_series)

PX_A = 2.65     # Å/px (Peck et al.)


def _aperture_tile(size=768, box=(50, 740, 0, 720), tau=15.0, lam=30.0, amp=0.4,
                   falloff=0.15, center=None, noise=3.0, square_falloff=False, seed=0):
    """Square-aperture tile. ``box`` = (x0, x1, y0, y1) of the aperture (y0=0:
    the beam reaches the top border). Fringes: ``amp·exp(-d/tau)·cos(2πd/lam)``
    with ``d`` the distance inside the nearest aperture edge."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    x0, x1, y0, y1 = box
    d = np.minimum.reduce([xx - x0, x1 - xx, yy - y0, y1 - yy])
    inside = d > 0
    dd = np.clip(d, 0, None)
    fringe = amp * np.exp(-dd / tau) * np.cos(2 * np.pi * dd / lam) if tau else 0 * dd
    cx, cy = center if center else ((x0 + x1) / 2, (y0 + y1) / 2)
    R = min(x1 - x0, y1 - y0) / 2
    if square_falloff:
        rr = np.maximum(np.abs(xx - cx), np.abs(yy - cy))
    else:
        rr = np.hypot(xx - cx, yy - cy)
    illum = 1 - falloff * (rr / R) ** 2
    img = np.where(inside, 100 * illum * (1 + fringe), 0.0)
    return (img + rng.normal(0, noise, img.shape)).astype(np.float32), (cx, cy), illum


def _detect(img, **kw):
    lit = mcc.make_beam_mask(img, 0.4, 0)
    return tc.detect_fringe_insets(img, lit, PX_A, **kw), lit


# ─────────────────────────────────────────────────────────────────────────────
# Band-pass
# ─────────────────────────────────────────────────────────────────────────────

def test_dog_filter_frequency_response():
    n, lam, lo, hi = 256, 16.0, 2.0, 6.0
    x = np.arange(n)
    img = np.tile(np.cos(2 * np.pi * x / lam), (n, 1)).astype(np.float32)
    out = tc.dog_filter(img, lo, hi)
    k2 = 1 / lam ** 2
    expect = np.exp(-2 * np.pi ** 2 * lo ** 2 * k2) - np.exp(-2 * np.pi ** 2 * hi ** 2 * k2)
    centre = out[64:192, 64:192]
    amp = (centre.max() - centre.min()) / 2
    assert amp == pytest.approx(expect, rel=0.02)
    # A constant has no band-pass response (reflect padding: no false edges).
    assert np.abs(tc.dog_filter(np.full((64, 64), 7.0), lo, hi)).max() < 1e-3


# ─────────────────────────────────────────────────────────────────────────────
# Fresnel fringes
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('tau', [10.0, 25.0])
def test_fringe_cut_follows_fringe_width(tau):
    img, _, _ = _aperture_tile(tau=tau)
    ins, _ = _detect(img)
    edge0 = {'left': 50, 'right': 768 - 740, 'top': 0, 'bottom': 768 - 720}
    for e, v in ins.items():
        assert v['status'] == 'detected', (e, v)
        assert abs(v['aperture_edge_px'] - edge0[e]) <= 2, (e, v)
        # Past the cut the fringe envelope is below the 20 % rule's level
        # (relative to the edge amplitude), and the cut is not wasteful.
        # The 20 % rule applies to the band-passed profile, whose fringe lobes
        # it cuts between, so the cut lands in the fringe zone, not on a
        # fixed point of the true envelope (≈ tau·ln 5 from the edge).
        assert 0.8 * tau * np.log(5) <= v['fringe_px'] <= tau * np.log(5) + 2.5 * tau, (e, v)
    assert ins['top']['aperture_edge_px'] == 0    # the beam reaches that border


def test_fringe_cut_grows_with_fringe_width():
    narrow, _ = _detect(_aperture_tile(tau=10.0)[0])
    wide, _ = _detect(_aperture_tile(tau=25.0)[0])
    for e in tc.EDGES:
        assert wide[e]['fringe_px'] > narrow[e]['fringe_px'] + 5
    mean = lambda ins: np.mean([v['fringe_px'] for v in ins.values()])
    assert mean(wide) > mean(narrow) + 12


def test_no_fringe_falls_back_to_fringe_px():
    # Crop inside the aperture, no fringes: nothing to detect.
    img, _, _ = _aperture_tile(box=(0, 768, 0, 768), tau=0, falloff=0.0)
    ins, lit = _detect(img, fallback_px=20)
    for v in ins.values():
        assert v['status'] == 'fallback'
        assert v['inset_px'] == 20
    m = tc.fringe_mask(lit, ins)
    assert m[20:-20, 20:-20].all() and not m[:20].any() and not m[:, -20:].any()


def test_fringe_mask_is_inside_the_cut():
    img, _, _ = _aperture_tile(tau=15.0)
    ins, lit = _detect(img)
    m = tc.fringe_mask(lit, ins)
    rows, cols = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
    assert cols[0] >= ins['left']['inset_px'] and rows[0] >= ins['top']['inset_px']
    assert 768 - cols[-1] - 1 >= ins['right']['inset_px']
    assert 768 - rows[-1] - 1 >= ins['bottom']['inset_px']


# ─────────────────────────────────────────────────────────────────────────────
# 2-D flat-field with square contours
# ─────────────────────────────────────────────────────────────────────────────

def _ff_tiles(square_falloff=True, falloff=0.15, n=4):
    tiles, masks, centres, illums = [], [], [], []
    for k in range(n):
        # Off-centre beams, and fringes cut away by the mask.
        c = (384 + 25 * (k - 1.5), 384 - 15 * (k - 1.5))
        img, cen, illum = _aperture_tile(box=(0, 768, 0, 768), tau=0, falloff=falloff,
                                         center=c, square_falloff=square_falloff, seed=k)
        tiles.append(img)
        m = np.zeros(img.shape, bool)
        m[30:-30, 30:-30] = True
        masks.append(m)
        centres.append(cen)
        illums.append(illum)
    return tiles, masks, centres, illums


def test_flatfield_flattens_square_falloff_along_edges_and_diagonals():
    tiles, masks, centres, _ = _ff_tiles()
    ff = tc.fit_square_flatfield(tiles, masks, centres)
    assert ff['n_tiles'] == 4
    yy, xx = np.mgrid[0:768, 0:768] + 0.5
    for img, m, c in zip(tiles, masks, centres):
        corr = tc.apply_flatfield(img, c, ff['d'], ff['g'])
        dx, dy = np.abs(xx - c[0]), np.abs(yy - c[1])
        dist = np.maximum(dx, dy)
        diag = np.abs(dx - dy) < 0.2 * dist          # near the diagonals
        edge = np.minimum(dx, dy) < 0.2 * dist       # near the edge midpoints
        for lo, hi in [(0, 100), (150, 250), (250, ff['d_in'])]:
            for sel in (diag, edge):
                s_ = m & sel & (dist >= lo) & (dist < hi)
                assert corr[s_].mean() == pytest.approx(100, rel=0.02), (lo, hi)
    # Truth: 1 − 0.15·(d / 384)².
    assert ff['g_at_d_in'] == pytest.approx(1 - 0.15 * (ff['d_in'] / 384) ** 2, abs=0.02)
    assert ff['anisotropy'] < 0.015


def test_circular_falloff_is_flagged_anisotropic():
    tiles, masks, centres, _ = _ff_tiles(square_falloff=False)
    ff = tc.fit_square_flatfield(tiles, masks, centres)
    assert ff['anisotropy'] > 0.03


def test_flatfield_is_clipped():
    tiles, masks, centres, _ = _ff_tiles(falloff=0.6)
    ff = tc.fit_square_flatfield(tiles, masks, centres, max_correction=1.5)
    assert ff['g'].min() == pytest.approx(1 / 1.5)
    assert ff['g'].max() <= 1.5


def test_flatfield_map_has_square_contours():
    d = np.arange(0, 300, 4.0) + 2
    g = 1 - 0.2 * (d / 300) ** 2
    m = tc.flatfield_map((200, 240), (120.0, 100.0), d, g)
    assert m[99, 119] == pytest.approx(g[0], abs=1e-3)
    # Points at square distance 60: an edge midpoint and a corner of the square.
    assert m[99, 179] == pytest.approx(m[159, 179], abs=1e-4)
    assert m[99, 179] == pytest.approx(np.interp(60, d, g), abs=1e-3)


def test_illumination_centre_sources(tmp_path):
    from square_aperture_montage.tile_geometry import illumination_center, write_crop_record
    from test_maskedcc import _write_mrc
    p = tmp_path / 't.mrc'
    _write_mrc(p, np.zeros((100, 120)))
    m = np.zeros((100, 120), bool)
    m[10:50, 20:60] = True
    assert illumination_center(str(p), (100, 120)) == ((60.0, 50.0), 'estimated')
    assert illumination_center(str(p), (100, 120), m) == ((40.0, 30.0), 'mask_centroid')
    write_crop_record(str(p), 'cam.mrc', (140, 160), 20, 140, 10, 110,
                      illumination_center_xy=(85.0, 62.0))
    assert illumination_center(str(p), (100, 120), m) == ((65.0, 52.0), 'crop_record')


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end through process_tilt_series
# ─────────────────────────────────────────────────────────────────────────────

def _blend(tmp_path, opts):
    """3×3 series cut from the world with a 15 % square-contour falloff (at
    the tile edge) and fringes along every tile edge; mdoc shifts exact."""
    import mrcfile
    world = _world()
    _, nominal = _truth_and_nominal()
    yy, xx = np.mgrid[0:TILE, 0:TILE] + 0.5
    d = np.minimum.reduce([xx, TILE - xx, yy, TILE - yy])
    rr = np.maximum(np.abs(xx - TILE / 2), np.abs(yy - TILE / 2))
    illum = 1 - 0.15 * (rr / (TILE / 2)) ** 2
    fringe = 0.4 * np.exp(-d / 3.0) * np.cos(2 * np.pi * d / 8.0)
    rng = np.random.default_rng(3)

    def cut(k, z):
        x0, y0 = BASE + int(nominal[k, 0]), BASE + int(nominal[k, 1])
        tile = world[y0:y0 + TILE, x0:x0 + TILE] * illum * (1 + fringe)
        return (tile + rng.normal(0, 2, tile.shape)).astype(np.float32), None

    avg_dir, mdoc_dir = _write_series(tmp_path, 'tc_ts', [0.0], cut, nominal)
    # PixelSpacing in the mdoc (here, not in _write_series) feeds fringe_dog_nm.
    for p in mdoc_dir.glob('*.mdoc'):
        p.write_text("PixelSpacing = 2.0\n\n" + p.read_text())
    rep = next(iter(_run_series(tmp_path, 'tc_ts', avg_dir, mdoc_dir, opts).values()))
    with mrcfile.open(tmp_path / 'out' / 'tc_ts_0.0_blended.mrc') as m:
        got = m.data.copy()
    ox, oy = rep['canvas_origin_xy']
    h, w = got.shape
    expect = world[BASE + oy + TILE // 2:BASE + oy + TILE // 2 + h,
                   BASE + ox + TILE // 2:BASE + ox + TILE // 2 + w]
    cov = got != 0
    return rep, float(np.sqrt(np.mean((got[cov] - expect[cov]) ** 2)))


def test_process_tilt_series_with_tile_corrections(tmp_path):
    base = {'cc_binning': 2, 'max_shift': 40, 'fringe_px': 8}
    (tmp_path / 'off').mkdir()
    (tmp_path / 'on').mkdir()
    rep_off, rms_off = _blend(tmp_path / 'off', base)
    rep_on, rms_on = _blend(tmp_path / 'on', dict(base, fringe_detect=True,
                                                  fringe_dog_nm=[0.2, 0.6],
                                                  flatfield=True))
    assert rep_off['tile_corrections'] is None
    tcr = rep_on['tile_corrections']
    assert rep_on['options']['pixel_size_A'] is None or rep_on['options']['pixel_size_A'] == 2.0
    statuses = [v['status'] for t in tcr['fringe_insets'] for v in t.values()]
    assert statuses.count('detected') >= 0.9 * len(statuses)
    ffr = tcr['flatfield']
    # One tilt of 9 small tiles over a high-contrast specimen: the specimen
    # leaks into the profile by a few %, hence the tolerance (with a flat
    # specimen the fit is within 0.01; see the unit tests).
    assert ffr['g_at_d_in'] == pytest.approx(1 - 0.15 * (ffr['d_in'] / (TILE / 2)) ** 2,
                                             abs=0.06)
    import mrcfile
    with mrcfile.open(tcr['flatfield_map']) as m:       # QC map, binned 4×
        qc = m.data.copy()
    assert qc.shape == (TILE // 4, TILE // 4)
    assert qc[TILE // 8, TILE // 8] == pytest.approx(1.0, abs=0.02)
    assert qc.min() < 0.9
    assert np.abs(np.asarray(rep_on['correction_xy'])).max() <= 1.5
    assert rms_on < 0.6 * rms_off, (rms_on, rms_off)


def test_fringe_dog_nm_is_validated(tmp_path):
    from square_aperture_montage.blend_tiles import process_tilt_series
    with pytest.raises(ValueError, match='fringe_dog_nm'):
        process_tilt_series(
            ts='x', mdoc_dir=str(tmp_path), cropped_averages_dir='', cropped_frames_dir='',
            processing_averages_dir=str(tmp_path), processing_frames_dir=str(tmp_path),
            output_averages_dir='', output_frames_dir='', output_averages_mdoc_dir='',
            output_frames_mdoc_dir='', blend_size=10, blend_frames=False, num_frames=1,
            blend_method='maskedcc', maskedcc_opts={'fringe_dog_nm': [6, 2]},
        )


def test_mdoc_pixel_size():
    from square_aperture_montage.blend_tiles import _mdoc_pixel_size
    assert _mdoc_pixel_size({'header': {'PixelSpacing': 2.65}, 'z_sections': {}}) == 2.65
    assert _mdoc_pixel_size({'header': {}, 'z_sections': {0: {'PixelSpacing': 1.5}}}) == 1.5
    assert _mdoc_pixel_size({'header': {}, 'z_sections': {0: {}}}) is None


# ── overlap intensity (blendmont -intensity port) ────────────────────────────

# Per-tile scales with no planar trend across the 3×3 grid (a trend is
# indistinguishable from a gradient; mode 2 assigns it to the gradient).
OI_SCALES = np.array([1.0, 0.92, 1.08, 1.06, 1.0, 0.94, 0.94, 1.08, 0.98])


def _oi_montage(scales=OI_SCALES, g=(0.05, -0.03), nx=3, ny=3, T=240, step=200):
    """Tiles cut from a textured specimen, divided by ``scales`` and multiplied
    by a planar gradient ``g`` (fraction per tile width), with a dark border."""
    rng = np.random.default_rng(0)
    H, W = step * (ny - 1) + T, step * (nx - 1) + T
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(W), np.fft.fftfreq(H)))
    noise = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(H, W))) * np.exp(-(k / 0.03) ** 2)))
    spec = np.clip(100 * (1 + 0.3 * noise / noise.std()), 20, None)
    yy = np.arange(T)[:, None] + 0.5 - T / 2
    xx = np.arange(T)[None, :] + 0.5 - T / 2
    ramp = 1 + g[0] / T * xx + g[1] / T * yy
    tiles, masks, pos = [], [], []
    for r in range(ny):
        for c in range(nx):
            x0, y0 = c * step, r * step
            t = spec[y0:y0 + T, x0:x0 + T] * ramp / scales[r * nx + c]
            m = np.zeros((T, T), bool)
            m[8:-8, 8:-8] = True
            t[~m] = 1.0
            tiles.append(t.astype(np.float32))
            masks.append(m)
            pos.append((x0, y0))
    return tiles, masks, np.array(pos, float), [(T / 2, T / 2)] * len(tiles)


def _norm(s):
    s = np.asarray(s, float)
    return s / np.exp(np.log(s).mean())


def test_overlap_intensity_mode2_recovers_scales_and_gradient():
    tiles, masks, pos, cen = _oi_montage()
    fit = tc.fit_overlap_intensity(tiles, masks, pos, cen, mode=2)
    assert fit['n_edges'] == 12                         # side neighbours only
    # The fitted scale multiplies the tile back: s ∝ the scale it was divided by.
    np.testing.assert_allclose(_norm(fit['scales']), _norm(OI_SCALES), rtol=0.005)
    np.testing.assert_allclose(fit['gradient_pct_xy'], [5.0, -3.0], rtol=0.1)
    assert fit['diff_mean_before'] > 0.03 and fit['diff_mean_after'] < 0.005
    fixed = tc.apply_overlap_intensity_fit(tiles, cen, fit)
    after = tc.fit_overlap_intensity(fixed, masks, pos, cen, mode=2)
    assert after['diff_max_before'] < 0.01


def test_overlap_intensity_mode1_folds_the_gradient_into_the_scales():
    tiles, masks, pos, cen = _oi_montage()
    fit = tc.fit_overlap_intensity(tiles, masks, pos, cen, mode=1)
    assert fit['gradient_xy'] == [0.0, 0.0]
    assert fit['diff_mean_after'] < 0.005                # seams still match on average…
    assert np.abs(_norm(fit['scales']) / _norm(OI_SCALES) - 1).max() > 0.02  # …via a trend


def test_overlap_intensity_pure_gradient_gives_unit_scales():
    tiles, masks, pos, cen = _oi_montage(scales=np.ones(9))
    fit = tc.fit_overlap_intensity(tiles, masks, pos, cen, mode=2)
    np.testing.assert_allclose(fit['scales'], 1.0, atol=0.005)
    np.testing.assert_allclose(fit['gradient_pct_xy'], [5.0, -3.0], rtol=0.1)


def test_overlap_intensity_one_row_has_no_y_gradient():
    tiles, masks, pos, cen = _oi_montage(scales=np.array([1.0, 0.9, 1.0]), nx=3, ny=1)
    fit = tc.fit_overlap_intensity(tiles, masks, pos, cen, mode=2)
    assert fit['n_edges'] == 2 and all(e['axis'] == 'x' for e in fit['edges'])
    assert fit['gradient_xy'][1] == 0.0
    assert fit['diff_mean_after'] < 0.005


def test_overlap_diffs_follow_blendmont_formulas():
    # One X edge, two boxes: A = 100, 100; B = 110, 90 at x offsets −200.
    e = {'A': 0, 'B': 1, 'axis': 0, 'va': np.array([100.0, 100.0]),
         'vb': np.array([110.0, 90.0]), 'xa': np.array([90.0, 90.0]),
         'ya': np.array([-10.0, 10.0]), 'xb': np.array([-110.0, -110.0]),
         'yb': np.array([-10.0, 10.0])}
    diff, ratio, grad = tc._overlap_diffs([e], None, np.zeros(2), 0.0, False, False)
    want = np.mean([2 * 10 / 210, 2 * -10 / 190])
    assert diff[0] == pytest.approx(want)
    assert ratio[0] == pytest.approx(1.0)
    assert grad[0] == pytest.approx(want / -200) and grad[1] == 0.0
    # Pieces scaled, then a gradient divided out at each box's own coordinates.
    diff, _, _ = tc._overlap_diffs([e], [1.0, 2.0], np.array([1e-3, 0.0]), 0.0, True, True)
    A, B = 100 / 1.09, np.array([220, 180]) / 0.89
    assert diff[0] == pytest.approx(np.mean(2 * (B - A) / (A + B)))
    # Differences above 20 % switch the solve to logs of the mean ratios.
    big = dict(e, vb=np.array([150.0, 150.0]))
    d, r, _ = tc._overlap_diffs([big], None, np.zeros(2), 0.0, False, False)
    scales, logs = tc._solve_scalings([big], 2, d, r)
    assert logs and scales[1] / scales[0] == pytest.approx(1 / 1.5)
    scales, logs = tc._solve_scalings([e], 2, *tc._overlap_diffs([e], None, np.zeros(2),
                                                                 0.0, False, False)[:2])
    assert not logs and np.log(scales).sum() == pytest.approx(0.0, abs=1e-3)


def test_overlap_intensity_is_clipped():
    img = np.full((10, 10), 100.0, np.float32)
    out = tc.apply_overlap_intensity(img, (5, 5), 3.0, (0.0, 0.0), max_correction=1.5)
    assert np.allclose(out, 150.0)
    tiles, masks, pos, cen = _oi_montage(scales=np.array([1.0, 0.5, 1.0]), nx=3, ny=1)
    fit = tc.fit_overlap_intensity(tiles, masks, pos, cen, mode=1, max_correction=1.5)
    assert fit['clipped']


def _blend_oi(tmp_path, opts):
    """3×3 series with per-tile scales and a planar gradient; mdoc shifts exact.
    Returns the report and the composite's rms error against the specimen."""
    import mrcfile
    world = _world()
    _, nominal = _truth_and_nominal()
    yy, xx = np.mgrid[0:TILE, 0:TILE] + 0.5 - TILE / 2
    ramp = 1 + 0.06 * xx / TILE - 0.04 * yy / TILE
    rng = np.random.default_rng(3)

    def cut(k, z):
        x0, y0 = BASE + int(nominal[k, 0]), BASE + int(nominal[k, 1])
        tile = world[y0:y0 + TILE, x0:x0 + TILE] * ramp / OI_SCALES[k]
        return (tile + rng.normal(0, 2, tile.shape)).astype(np.float32), None

    avg_dir, mdoc_dir = _write_series(tmp_path, 'oi_ts', [0.0], cut, nominal)
    rep = next(iter(_run_series(tmp_path, 'oi_ts', avg_dir, mdoc_dir, opts).values()))
    with mrcfile.open(tmp_path / 'out' / 'oi_ts_0.0_blended.mrc') as m:
        got = m.data.copy()
    ox, oy = rep['canvas_origin_xy']
    h, w = got.shape
    expect = world[BASE + oy + TILE // 2:BASE + oy + TILE // 2 + h,
                   BASE + ox + TILE // 2:BASE + ox + TILE // 2 + w]
    cov = got != 0
    # Compare up to the overall level (mean scale = 1 is blendmont's choice).
    got_c = got[cov] * (expect[cov].mean() / got[cov].mean())
    return rep, float(np.sqrt(np.mean((got_c - expect[cov]) ** 2)))


def test_process_tilt_series_with_overlap_intensity(tmp_path):
    base = {'cc_binning': 2, 'max_shift': 40, 'fringe_px': 8}
    (tmp_path / 'off').mkdir()
    (tmp_path / 'on').mkdir()
    rep_off, rms_off = _blend_oi(tmp_path / 'off', base)
    rep_on, rms_on = _blend_oi(tmp_path / 'on', dict(base, overlap_intensity=2))
    assert rep_off['tile_corrections'] is None
    oi = rep_on['tile_corrections']['overlap_intensity']
    assert oi['n_edges'] == 12
    # The report lists tiles in mdoc-name order; match them to k by their shifts.
    _, nominal = _truth_and_nominal()
    order = [int(np.argmin(np.abs(nominal[:, :2] - sh).sum(axis=1)))
             for sh in np.asarray(rep_on['mdoc_shifts_xy'])[:, :2]]
    np.testing.assert_allclose(_norm(oi['scales']), _norm(OI_SCALES[order]), rtol=0.02)
    np.testing.assert_allclose(oi['gradient_pct_xy'], [6.0, -4.0], atol=1.0)
    assert rms_on < 0.5 * rms_off, (rms_on, rms_off)


def test_overlap_intensity_is_validated(tmp_path):
    from square_aperture_montage.blend_tiles import process_tilt_series
    with pytest.raises(ValueError, match='overlap_intensity'):
        process_tilt_series(
            ts='x', mdoc_dir=str(tmp_path), cropped_averages_dir='', cropped_frames_dir='',
            processing_averages_dir=str(tmp_path), processing_frames_dir=str(tmp_path),
            output_averages_dir='', output_frames_dir='', output_averages_mdoc_dir='',
            output_frames_mdoc_dir='', blend_size=10, blend_frames=False, num_frames=1,
            blend_method='maskedcc', maskedcc_opts={'overlap_intensity': 3},
        )
