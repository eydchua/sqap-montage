"""Tests for the maskedcc blend method (masked cross-correlation + IRLS).

Synthetic data only — a smooth random "specimen" is cut into a 3×3 grid of
overlapping tiles at known true positions, the nominal (mdoc) positions are
perturbed, and the stitcher must recover the truth. No IMOD, no real data.
"""

import numpy as np
import pytest

from square_aperture_montage import maskedcc_stitch as mcc

TILE = 400
STEP = 370          # ~7.5 % overlap, similar to the real 3840 / 3682 geometry
BASE = 600          # where the grid centre tile sits in the world image


def _world(size=1800, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(size, size))
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    w = np.fft.irfft2(np.fft.rfft2(w) * np.exp(-(fy ** 2 + fx ** 2) * size * 2), s=w.shape)
    return ((w - w.mean()) / w.std() * 20 + 100).astype(np.float32)


def _grid():
    return np.array([[x, y] for y in (-STEP, 0, STEP) for x in (-STEP, 0, STEP)], float)


def _cut(world, positions, noise=5.0, seed=1):
    rng = np.random.default_rng(seed)
    return [
        world[BASE + int(p[1]):BASE + int(p[1]) + TILE,
              BASE + int(p[0]):BASE + int(p[0]) + TILE]
        + rng.normal(scale=noise, size=(TILE, TILE)).astype(np.float32)
        for p in positions
    ]


def _truth_and_nominal(seed=2, err=12):
    rng = np.random.default_rng(seed)
    nominal = _grid()
    true = nominal + rng.integers(-err, err + 1, size=nominal.shape)
    true[4] = nominal[4]   # gauge: the centre tile is pinned to nominal
    return true, nominal


# ─────────────────────────────────────────────────────────────────────────────

def test_masked_register_sign_convention():
    world = _world()
    ref = world[100:300, 100:400]
    mov = world[107:307, 95:395]          # mov[r, c] == ref[r + 7, c - 5]
    shift, peak = mcc.masked_register(ref, mov, np.ones(ref.shape, bool), max_shift=30)
    np.testing.assert_allclose(shift, [7, -5])
    assert peak > 0.99


def test_masked_register_ignores_masked_region():
    world = _world()
    ref = world[100:300, 100:400].copy()
    mov = world[104:304, 103:403].copy()
    mask = np.ones(ref.shape, bool)
    mask[:, :60] = False                  # garbage in the masked strip only
    ref[:, :60] = 1e4
    mov[:, :60] = -1e4
    shift, _ = mcc.masked_register(ref, mov, mask, max_shift=30)
    np.testing.assert_allclose(shift, [4, 3])


def test_irls_rejects_a_gross_outlier():
    true, nominal = _truth_and_nominal()
    pairs = [(i, j) for i in range(9) for j in range(i + 1, 9)
             if np.abs(nominal[j] - nominal[i]).sum() == STEP]
    edge_ij = np.array(pairs)
    edge_d = np.array([true[j] - true[i] for i, j in pairs], float)
    edge_d[0] += [60, -45]                # one pair correlated on garbage
    fit = mcc.irls_positions(nominal, edge_ij, edge_d, loss='tukey')
    assert fit['converged']
    assert not fit['inliers'][0]
    assert fit['inliers'][1:].all()
    np.testing.assert_allclose(fit['positions'], true, atol=1e-6)


def test_least_squares_bridges_disconnected_tile():
    nominal = _grid()
    # Only edges among tiles 0..7: tile 8 has no measurement at all.
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)
             if np.abs(nominal[j] - nominal[i]).sum() == STEP]
    d = [nominal[j] - nominal[i] for i, j in pairs]
    pos, n_bridges = mcc.least_squares_positions(nominal, pairs, d)
    assert n_bridges == 1
    np.testing.assert_allclose(pos, nominal, atol=1e-9)


def test_refine_positions_recovers_truth():
    true, nominal = _truth_and_nominal()
    tiles = _cut(_world(), true)
    masks = [mcc.make_beam_mask(t, fringe_px=8) for t in tiles]
    pos, report = mcc.refine_positions(tiles, nominal, masks, cc_binning=2, max_shift=40)
    assert report['n_edges'] == 12        # side neighbours only, no diagonals
    assert np.abs(pos - true).max() <= 1.5
    assert np.abs(nominal - true).max() >= 8


@pytest.mark.parametrize('composite', ['nearest', 'feather'])
def test_composite_reproduces_world(composite):
    world = _world()
    true, nominal = _truth_and_nominal()
    tiles = _cut(world, true, noise=0.0)
    masks = [np.ones((TILE, TILE), bool) for _ in tiles]
    origin, shape = mcc.canvas_frame(nominal, (TILE, TILE))
    w = mcc.compute_blend_weights(true, origin, shape, masks, composite=composite,
                                  feather_px=30)
    canvas = mcc.composite_tiles(tiles, w, shape)
    expect = world[BASE + origin[1]:BASE + origin[1] + shape[0],
                   BASE + origin[0]:BASE + origin[0] + shape[1]]
    inner = (slice(20, -20), slice(20, -20))
    np.testing.assert_allclose(canvas[inner], expect[inner], atol=1e-3)


def test_resize_center_matches_clip_semantics():
    img = np.arange(36, dtype=np.float32).reshape(6, 6)
    np.testing.assert_array_equal(mcc.resize_center(img, 2, 2), img[2:4, 2:4])
    padded = mcc.resize_center(img, 8, 8, fill=-1)
    np.testing.assert_array_equal(padded[1:7, 1:7], img)
    assert padded[0, 0] == -1


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end through process_tilt_series
# ─────────────────────────────────────────────────────────────────────────────

def _write_mrc(path, data):
    import mrcfile
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.asarray(data, dtype=np.float32))
        m.voxel_size = 2.0


def test_process_tilt_series_maskedcc(tmp_path):
    import mrcfile
    from square_aperture_montage.blend_tiles import process_tilt_series

    world = _world()
    true, nominal = _truth_and_nominal()
    ts, n_frames, tilts = 'demo_ts_001', 2, [0.0, 3.0]
    avg_dir, frm_dir, mdoc_dir = (tmp_path / d for d in ('avg', 'frm', 'mdocs'))
    for d in (avg_dir, frm_dir, mdoc_dir):
        d.mkdir()

    names = [(a, b) for b in (-1, 0, 1) for a in (-1, 0, 1)]   # same order as _grid()
    for k, (a, b) in enumerate(names):
        lines = []
        for z, angle in enumerate(tilts):
            stem = f"{ts}_{a}_{b}_{angle}"
            tile = _cut(world, true[k:k + 1], seed=10 * k + z)[0]
            _write_mrc(avg_dir / f"{stem}.mrc", tile)
            _write_mrc(frm_dir / f"{stem}.mrc", np.stack([tile + f for f in range(n_frames)]))
            lines += [f"[ZValue = {z}]", f"TiltAngle = {angle}",
                      f"PixelShiftFromCenter = {int(nominal[k, 0])} {int(nominal[k, 1])}",
                      f"SubFramePath = X:\\frames\\{stem}.tif", ""]
        (mdoc_dir / f"{ts}_{a}_{b}.mrc.mdoc").write_text("PixelSpacing = 2.0\n\n" + "\n".join(lines))

    out = {k: tmp_path / k for k in ('oa', 'of', 'oam', 'ofm', 'pa', 'pf')}
    for d in out.values():
        d.mkdir()
    blend_size = 1000
    process_tilt_series(
        ts=ts, mdoc_dir=str(mdoc_dir),
        cropped_averages_dir=str(avg_dir), cropped_frames_dir=str(frm_dir),
        processing_averages_dir=str(out['pa']), processing_frames_dir=str(out['pf']),
        output_averages_dir=str(out['oa']), output_frames_dir=str(out['of']),
        output_averages_mdoc_dir=str(out['oam']), output_frames_mdoc_dir=str(out['ofm']),
        blend_size=blend_size, blend_frames=True, num_frames=n_frames,
        show_progress=False, run_clip=True,
        blend_method='maskedcc', maskedcc_opts={'cc_binning': 2, 'max_shift': 40,
                                                'fringe_px': 8},
    )

    for angle in tilts:
        with mrcfile.open(out['oa'] / f"{ts}_{angle}_blended.mrc") as m:
            avg = m.data.copy()
            assert float(m.voxel_size.x) == pytest.approx(2.0)
        assert avg.shape == (blend_size, blend_size)
        with mrcfile.open(out['of'] / f"{ts}_{angle}_blended_frames.mrc") as m:
            frames = m.data.copy()
        assert frames.shape == (n_frames, blend_size, blend_size)
        # frame f was built as tile + f, so same positions ⇒ exact offset on
        # covered pixels; uncovered ones (eroded edge band) stay 0 in every frame.
        covered = avg != 0
        assert 0 < covered.mean() < 1
        np.testing.assert_allclose((frames[1] - frames[0])[covered], 1.0, atol=1e-3)
        assert (frames[:, ~covered] == 0).all()
        np.testing.assert_allclose(frames[0], avg, atol=1e-3)
        assert (out['pa'] / f"{ts}_{angle}_maskedcc.json").exists()

    # The canvas (1110 px) is centre-cropped to 1000: compare against the world.
    origin, shape = mcc.canvas_frame(nominal, (TILE, TILE))
    oy, ox = (shape[0] - blend_size) // 2, (shape[1] - blend_size) // 2
    expect = world[BASE + origin[1] + oy:BASE + origin[1] + oy + blend_size,
                   BASE + origin[0] + ox:BASE + origin[0] + ox + blend_size]
    with mrcfile.open(out['oa'] / f"{ts}_0.0_blended.mrc") as m:
        got = m.data.copy()
    inner = (slice(30, -30), slice(30, -30))
    rms = float(np.sqrt(np.mean((got[inner] - expect[inner]) ** 2)))
    assert rms < 8.0      # ≈ the 5-px noise added to each tile, not misplacement (~28)

    assert (out['oam'] / f"{ts}_blended.mrc.mdoc").exists()


def test_unknown_maskedcc_option_is_rejected(tmp_path):
    from square_aperture_montage.blend_tiles import process_tilt_series
    with pytest.raises(ValueError, match='unknown maskedcc option'):
        process_tilt_series(
            ts='x', mdoc_dir=str(tmp_path), cropped_averages_dir='', cropped_frames_dir='',
            processing_averages_dir=str(tmp_path), processing_frames_dir=str(tmp_path),
            output_averages_dir='', output_frames_dir='', output_averages_mdoc_dir='',
            output_frames_mdoc_dir='', blend_size=10, blend_frames=False, num_frames=1,
            blend_method='maskedcc', maskedcc_opts={'cc_binnning': 2},
        )


def test_process_tilt_series_maskedcc_unequal_tile_sizes(tmp_path):
    """Tiles cropped individually to different sizes, each centred on its own
    tile centre, with PixelShiftFromCenter giving the (nominal) centre."""
    import mrcfile
    from square_aperture_montage.blend_tiles import process_tilt_series

    world = _world()
    true_c, nominal_c = _truth_and_nominal()          # tile centres
    rng = np.random.default_rng(7)
    sizes = TILE + 2 * rng.integers(-15, 16, size=(9, 2))   # (h, w), even
    assert len({tuple(s) for s in sizes}) > 1
    ts, angle = 'demo_ts_002', 0.0
    avg_dir, mdoc_dir = tmp_path / 'avg', tmp_path / 'mdocs'
    avg_dir.mkdir(), mdoc_dir.mkdir()
    noise = np.random.default_rng(3)
    names = [(a, b) for b in (-1, 0, 1) for a in (-1, 0, 1)]
    for k, (a, b) in enumerate(names):
        h, w = sizes[k]
        x0 = BASE + int(true_c[k, 0]) - w // 2
        y0 = BASE + int(true_c[k, 1]) - h // 2
        tile = world[y0:y0 + h, x0:x0 + w] + noise.normal(scale=5, size=(h, w))
        stem = f"{ts}_{a}_{b}_{angle}"
        _write_mrc(avg_dir / f"{stem}.mrc", tile)
        (mdoc_dir / f"{ts}_{a}_{b}.mrc.mdoc").write_text(
            "[ZValue = 0]\nTiltAngle = 0.0\n"
            f"PixelShiftFromCenter = {int(nominal_c[k, 0])} {int(nominal_c[k, 1])}\n"
            f"SubFramePath = X:\\frames\\{stem}.tif\n")

    out = {k: tmp_path / k for k in ('oa', 'oam', 'pa')}
    for d in out.values():
        d.mkdir()
    process_tilt_series(
        ts=ts, mdoc_dir=str(mdoc_dir),
        cropped_averages_dir=str(avg_dir), cropped_frames_dir='',
        processing_averages_dir=str(out['pa']), processing_frames_dir=str(out['pa']),
        output_averages_dir=str(out['oa']), output_frames_dir='',
        output_averages_mdoc_dir=str(out['oam']), output_frames_mdoc_dir='',
        blend_size=0, blend_frames=False, num_frames=1, show_progress=False,
        run_clip=False, blend_method='maskedcc',
        maskedcc_opts={'cc_binning': 2, 'max_shift': 40, 'fringe_px': 8},
    )

    corners = nominal_c - sizes[:, ::-1] / 2
    origin, shape = mcc.canvas_frame(corners, [tuple(s) for s in sizes])
    with mrcfile.open(out['oa'] / f"{ts}_{angle}_blended.mrc") as m:
        got = m.data.copy()
    assert got.shape == shape
    expect = world[BASE + origin[1]:BASE + origin[1] + shape[0],
                   BASE + origin[0]:BASE + origin[0] + shape[1]]
    inner = (slice(40, -40), slice(40, -40))
    rms = float(np.sqrt(np.mean((got[inner] - expect[inner]) ** 2)))
    assert rms < 8.0      # ≈ the added noise, i.e. every tile landed in place


def test_resize_center_around_point():
    img = np.arange(100, dtype=np.float32).reshape(10, 10)
    out = mcc.resize_center(img, 4, 4, center=(3, 6), fill=-1)
    np.testing.assert_array_equal(out, img[1:5, 4:8])
    edge = mcc.resize_center(img, 4, 4, center=(0, 0), fill=-1)   # pads top-left
    np.testing.assert_array_equal(edge[2:, 2:], img[:2, :2])
    assert (edge[:2] == -1).all()


@pytest.mark.parametrize('fill', ['zero', 'mean'])
def test_uncovered_pixels_fill(fill):
    tile = np.full((10, 10), 50.0, dtype=np.float32)
    mask = np.ones((10, 10), bool)
    mask[:, :3] = False                           # left 3 columns not illuminated
    w = mcc.compute_blend_weights(np.array([[0.0, 0.0]]), np.array([0, 0]),
                                  (10, 10), [mask])
    canvas = mcc.composite_tiles([tile], w, (10, 10), fill=fill)
    np.testing.assert_array_equal(canvas[:, 3:], 50.0)
    np.testing.assert_array_equal(canvas[:, :3], 0.0 if fill == 'zero' else 50.0)


def test_config_templates_list_every_maskedcc_option():
    import yaml
    import sqap_montage
    from square_aperture_montage.blend_tiles import MASKEDCC_DEFAULTS
    for cfg in (yaml.safe_load(sqap_montage.TEMPLATE_CONFIG),
                yaml.safe_load(open('pipeline.yaml'))):
        section = cfg['blend']['maskedcc']
        assert set(section) == set(MASKEDCC_DEFAULTS)
        for k, v in section.items():
            assert v == MASKEDCC_DEFAULTS[k], k


# ─────────────────────────────────────────────────────────────────────────────
# Recorded tile centres (crop records) and the series-level prior
# ─────────────────────────────────────────────────────────────────────────────

def _write_series(tmp_path, ts, tilts, cut_tile, nominal_c, with_records=False):
    """Averages + one mdoc per tile; ``cut_tile(k, z)`` returns (tile, record_args)."""
    from square_aperture_montage.tile_geometry import write_crop_record
    avg_dir, mdoc_dir = tmp_path / 'avg', tmp_path / 'mdocs'
    avg_dir.mkdir(exist_ok=True), mdoc_dir.mkdir(exist_ok=True)
    names = [(a, b) for b in (-1, 0, 1) for a in (-1, 0, 1)]
    for k, (a, b) in enumerate(names):
        lines = []
        for z, angle in enumerate(tilts):
            stem = f"{ts}_{a}_{b}_{angle}"
            tile, rec = cut_tile(k, z)
            _write_mrc(avg_dir / f"{stem}.mrc", tile)
            if with_records:
                write_crop_record(str(avg_dir / f"{stem}.mrc"), 'camera.mrc', *rec)
            lines += [f"[ZValue = {z}]", f"TiltAngle = {angle}",
                      f"PixelShiftFromCenter = {int(nominal_c[k, 0])} {int(nominal_c[k, 1])}",
                      f"SubFramePath = X:\\frames\\{stem}.tif", ""]
        (mdoc_dir / f"{ts}_{a}_{b}.mrc.mdoc").write_text("\n".join(lines))
    return avg_dir, mdoc_dir


def _run_series(tmp_path, ts, avg_dir, mdoc_dir, opts):
    import json
    from square_aperture_montage.blend_tiles import process_tilt_series
    out = tmp_path / 'out'
    out.mkdir(exist_ok=True)
    process_tilt_series(
        ts=ts, mdoc_dir=str(mdoc_dir),
        cropped_averages_dir=str(avg_dir), cropped_frames_dir='',
        processing_averages_dir=str(out), processing_frames_dir=str(out),
        output_averages_dir=str(out), output_frames_dir='',
        output_averages_mdoc_dir=str(out), output_frames_mdoc_dir='',
        blend_size=0, blend_frames=False, num_frames=1, show_progress=False,
        run_clip=False, blend_method='maskedcc', maskedcc_opts=opts)
    return {p.name: json.loads(p.read_text()) for p in out.glob(f"{ts}_*_maskedcc.json")}


@pytest.mark.parametrize('with_records', [True, False])
def test_recorded_centres_place_offset_crops_exactly(tmp_path, with_records):
    """Crop windows offset from the camera centre by up to 30 px: with crop
    records the mdoc shifts place every tile exactly; without them the
    stitcher has to find ~30 px corrections by cross-correlation."""
    world = _world()
    _, nominal_c = _truth_and_nominal()
    true_c = nominal_c                          # mdoc shifts are exact here
    cam, crop = 440, 400                        # camera frame and crop sizes
    offs = np.random.default_rng(5).integers(-20, 21, size=(9, 2))   # (x, y)

    def cut(k, z):
        cam_x0 = BASE + int(true_c[k, 0]) - cam // 2
        cam_y0 = BASE + int(true_c[k, 1]) - cam // 2
        xs, ys = (cam - crop) // 2 + offs[k, 0], (cam - crop) // 2 + offs[k, 1]
        tile = world[cam_y0 + ys:cam_y0 + ys + crop, cam_x0 + xs:cam_x0 + xs + crop]
        return tile, ((cam, cam), xs, xs + crop, ys, ys + crop)

    avg_dir, mdoc_dir = _write_series(tmp_path, 'rec_ts', [0.0], cut, nominal_c,
                                      with_records=with_records)
    rep = next(iter(_run_series(tmp_path, 'rec_ts', avg_dir, mdoc_dir,
                                {'cc_binning': 2, 'max_shift': 60, 'fringe_px': 8}).values()))
    corr = np.abs(np.asarray(rep['correction_xy'])).max()
    if with_records:
        assert set(rep['tile_center_source']) == {'crop_record'}
        assert corr <= 1.5
    else:
        assert set(rep['tile_center_source']) == {'estimated'}
        assert corr >= 10                       # the offsets had to be measured


def test_edge_prior_uses_centre_coordinates():
    # Same centre-to-centre displacement in every tilt, but tile sizes (and so
    # corner-to-corner displacements) differ from tilt to tilt.
    true_c = np.array([370.0, 4.0])
    sizes = [(400, 400), (410, 390), (396, 420), (404, 408)]
    edges = []
    for h, w in sizes:
        ci, cj = np.array([200.0, 200.0]), np.array([w / 2, h / 2])
        corner = mcc.center_to_corner_d(true_c, ci, cj)
        edges.append({(0, 1): mcc.corner_to_center_d(corner, ci, cj)})
    prior = mcc.edge_prior([0, 3, -3, 6], edges, min_tilts=3)
    for p in prior:
        np.testing.assert_allclose(p[(0, 1)], true_c)
    assert mcc.edge_prior([0, 3], edges[:2], min_tilts=3) == [{}, {}]


def _grid_edges(positions):
    nominal = _grid()
    pairs = [(i, j) for i in range(9) for j in range(i + 1, 9)
             if np.abs(nominal[j] - nominal[i]).sum() == STEP]
    return np.array(pairs), np.array([positions[j] - positions[i] for i, j in pairs], float)


def test_threshold_cap_needs_the_prior_start():
    rng = np.random.default_rng(11)
    nominal = _grid()
    true = nominal + rng.uniform(-60, 60, size=nominal.shape)
    true[4] = nominal[4]
    edge_ij, edge_d = _grid_edges(true)
    # Cap alone, starting from the mdoc positions: stuck near them.
    stuck = mcc.irls_positions(nominal, edge_ij, edge_d, max_threshold=20)
    assert np.abs(stuck['positions'] - true).max() > 20
    # Same cap with a prior (here: the typical displacements, slightly off).
    prior = {tuple(k): d + rng.normal(scale=2, size=2) for k, d in zip(edge_ij.tolist(), edge_d)}
    sol = mcc.solve_with_prior(nominal, edge_ij, edge_d, prior, max_threshold=20)
    np.testing.assert_allclose(sol['fit']['positions'], true, atol=1.0)


def test_series_prior_beats_per_tilt_fit_with_corrupt_edges():
    rng = np.random.default_rng(3)
    nominal = _grid()
    true = nominal + rng.uniform(-25, 25, size=nominal.shape)   # same in every tilt
    true[4] = nominal[4]
    edge_ij, clean = _grid_edges(true)
    n_tilts, tilt_edges, tilt_d = 15, [], []
    for t in range(n_tilts):
        d = clean + rng.normal(scale=1.0, size=clean.shape)
        bad = rng.choice(len(d), size=4, replace=False)          # ~35 % corrupted
        d[bad] += rng.uniform(40, 120, size=(4, 2)) * rng.choice([-1, 1], size=(4, 2))
        tilt_d.append(d)
        tilt_edges.append({tuple(k): v for k, v in zip(edge_ij.tolist(), d)})
    priors = mcc.edge_prior(np.linspace(-42, 42, n_tilts), tilt_edges)
    err_tilt, err_prior = [], []
    for t in range(n_tilts):
        per_tilt = mcc.irls_positions(nominal, edge_ij, tilt_d[t])['positions']
        with_prior = mcc.solve_with_prior(nominal, edge_ij, tilt_d[t], priors[t],
                                          max_threshold=20)['fit']['positions']
        err_tilt.append(np.abs(per_tilt - true).max())
        err_prior.append(np.abs(with_prior - true).max())
    assert max(err_prior) < 3.0
    assert max(err_tilt) > 10.0


def test_remeasure_near_prior_ignores_stronger_false_peak():
    rng = np.random.default_rng(2)
    world = _world()
    T, dx_true = 300, 260
    tile_i = world[100:100 + T, 100:100 + T].copy()
    tile_j = world[100:100 + T, 100 + dx_true:100 + dx_true + T] \
        + rng.normal(scale=10, size=(T, T)).astype(np.float32)
    # An exact copy of tile j's overlap strip planted 50 px away in tile i:
    # a perfect but false match, inside the wide search, outside the gate.
    tile_i[:, 210:250] = tile_j[:, 0:40]
    ones = np.ones((T, T), bool)
    wide, _ = mcc.measure_pair(tile_i, tile_j, ones, ones, (dx_true, 0),
                               cc_binning=1, max_shift=80)
    near, _ = mcc.measure_pair(tile_i, tile_j, ones, ones, (dx_true + 3, 0),
                               cc_binning=1, max_shift=15)
    np.testing.assert_allclose(wide, [210, 0])
    np.testing.assert_allclose(near, [dx_true, 0])


def test_process_tilt_series_with_series_prior(tmp_path):
    world = _world()
    true_c, nominal_c = _truth_and_nominal(err=20)
    tilts = [-6.0, -3.0, 0.0, 3.0, 6.0]

    def cut(k, z):
        tile = _cut(world, true_c[k:k + 1], seed=100 * k + z)[0]
        return tile, None

    avg_dir, mdoc_dir = _write_series(tmp_path, 'prior_ts', tilts, cut, nominal_c)
    # _cut places tile corners at true_c, i.e. corner = centre - size/2 + size/2.
    reports = _run_series(tmp_path, 'prior_ts', avg_dir, mdoc_dir,
                          {'cc_binning': 2, 'max_shift': 40, 'fringe_px': 8,
                           'prior': 'series_median', 'max_threshold_px': 20})
    assert len(reports) == len(tilts)
    assert (tmp_path / 'out' / 'prior_ts_maskedcc_prior.json').exists()
    # process_tilt_series orders tiles by sorted mdoc filename.
    names = [f"prior_ts_{a}_{b}.mrc.mdoc" for b in (-1, 0, 1) for a in (-1, 0, 1)]
    order = sorted(range(9), key=lambda k: names[k])
    corners_true = (true_c - TILE / 2)[order]
    for rep in reports.values():
        assert rep['series_prior'] is True
        assert rep['converged']
        assert len(rep['prior_edges']) == 12
        refined = np.asarray(rep['refined_positions_xy'])
        # This grid's overlaps are only 30 px, narrowed to ~10 px by the 20 px
        # mdoc errors, so a few edges are mis-measured by 3-6 px identically
        # in every tilt; a series median cannot remove an error every tilt
        # shares. (The per-tilt fit reaches 4.4-5.0 px here; accuracy proper
        # is covered by the graph-level tests above.)
        assert np.abs(refined - corners_true).max() <= 4.2


def test_unknown_prior_mode_is_rejected(tmp_path):
    from square_aperture_montage.blend_tiles import process_tilt_series
    with pytest.raises(ValueError, match='unknown maskedcc prior'):
        process_tilt_series(
            ts='x', mdoc_dir=str(tmp_path), cropped_averages_dir='', cropped_frames_dir='',
            processing_averages_dir=str(tmp_path), processing_frames_dir=str(tmp_path),
            output_averages_dir='', output_frames_dir='', output_averages_mdoc_dir='',
            output_frames_mdoc_dir='', blend_size=10, blend_frames=False, num_frames=1,
            blend_method='maskedcc', maskedcc_opts={'prior': 'median'})
