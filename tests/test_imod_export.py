"""Tests for the maskedcc → IMOD (Midas / blendmont) export and the ``ecd``
blend method. No IMOD needed: blendmont, clip and newstack are stubbed."""

import json
import os
import stat
import sys

import numpy as np
import pytest

from square_aperture_montage import imod_export as ie

from test_maskedcc import BASE, TILE, _truth_and_nominal, _world, _write_mrc


def _reference_edge_list(nx, ny):
    """Edge order of the (separately verified) compare_json_to_midas.py."""
    return ([("X", ix, iy) for iy in range(ny) for ix in range(nx - 1)] +
            [("Y", ix, iy) for ix in range(nx) for iy in range(ny - 1)])


def _pl_grid(step_x=370, step_y=360):
    return np.array([[x, y] for y in (-step_y, 0, step_y) for x in (-step_x, 0, step_x)])


# ── pure helpers ────────────────────────────────────────────────────────────

def test_edge_order_matches_verified_layout():
    for nx, ny in ((3, 3), (4, 2), (2, 5)):
        ours = [(d, lo[0], lo[1]) for d, lo, _ in ie.grid_edges(nx, ny)]
        assert ours == _reference_edge_list(nx, ny)
        assert sum(d == 'X' for d, _, _ in ours) == (nx - 1) * ny


def test_ecd_write_read_round_trip(tmp_path):
    vals = np.random.default_rng(0).normal(scale=50, size=(12, 2))
    p = tmp_path / 'a.ecd'
    ie.write_ecd(p, vals, 6, 6)
    header, got = ie.read_ecd(p)
    assert header == [6, 6]
    np.testing.assert_allclose(got, vals, atol=5e-4)
    first = p.read_text().splitlines()[0]
    assert first == "      6      6"          # blendmont's own header layout
    with pytest.raises(ValueError):
        ie.write_ecd(p, vals[:5], 6, 6)


def test_ecd_is_zero_when_pieces_sit_on_the_piece_list():
    pl = _pl_grid()
    vals, n_x, n_y, _ = ie.positions_to_ecd(pl - 7.0, np.full((9, 2), 7.0), pl)
    assert (n_x, n_y) == (6, 6)
    np.testing.assert_allclose(vals, 0, atol=1e-9)


def test_common_size_windows_crop_and_pad():
    shapes = [(400, 410), (390, 420), (404, 400)]
    centers = [(205, 200), (230, 195), (200, 202)]   # tile 1 off-centre by 20 px in x
    (H, W), offs = ie.common_size_windows(shapes, centers, 'crop')
    assert (H, W) == (390, 400)
    for (h, w), (x0, y0) in zip(shapes, offs):
        assert 0 <= x0 <= w - W and 0 <= y0 <= h - H
    assert offs[1] == (20, 0)                        # pushed back inside: 230-200=30 > 20
    (H, W), offs = ie.common_size_windows(shapes, centers, 'pad')
    assert (H, W) == (404, 420)
    assert offs[2] == (-10, 0)

    img = np.arange(12, dtype=np.float32).reshape(3, 4)
    out = ie.extract_window(img, -1, 1, 3, 3, fill=-5)
    np.testing.assert_array_equal(out, [[-5, 4, 5], [-5, 8, 9], [-5, -5, -5]])


def test_ecd_carries_centre_vectors_for_unequal_tiles():
    """Midas reads (centre vector) = (piece-list spacing) + ecd. That must hold
    for the original tile centres whatever size the tiles were, including a
    window that had to be pushed inside its tile."""
    rng = np.random.default_rng(1)
    pl = _pl_grid()
    sizes = 400 + 2 * rng.integers(-15, 16, size=(9, 2))      # (h, w)
    centers = sizes[:, ::-1] / 2.0
    centers[3] += (40, 0)                                      # crop far off-centre
    true_c = pl + rng.normal(scale=20, size=pl.shape)          # true tile centres
    positions = true_c - centers                               # tile pixel [0, 0]
    (H, W), offs = ie.common_size_windows([tuple(s) for s in sizes], centers, 'crop')
    assert offs[3][0] == sizes[3][1] - W                       # clamped at the right edge
    vals, *_ = ie.positions_to_ecd(positions, offs, pl)
    grid, nx, ny = ie.tile_grid(pl)
    at = {g: k for k, g in enumerate(grid)}
    for v, (_, lo, up) in zip(vals, ie.grid_edges(nx, ny)):
        i, j = at[lo], at[up]
        piece_c = positions + np.asarray(offs) + (W / 2, H / 2)
        np.testing.assert_allclose(pl[j] - pl[i] + v, piece_c[j] - piece_c[i], atol=1e-9)
        if 3 not in (i, j):          # unclamped windows are centred on the tile centre
            np.testing.assert_allclose(pl[j] - pl[i] + v, true_c[j] - true_c[i], atol=1.0)
    back = ie.ecd_to_positions(vals, pl, ref=4)
    piece = positions + np.asarray(offs)
    np.testing.assert_allclose(back - back[4], piece - piece[4], atol=1e-6)


# ── end to end ──────────────────────────────────────────────────────────────

def _make_series(tmp_path, ts='imod_ts', tilts=(0.0,), n_frames=2):
    """Unequal-size tiles (each centred on its tile centre) with frames."""
    world = _world()
    true_c, nominal_c = _truth_and_nominal()
    # 410–430 px: cut to the smallest, pieces still overlap by ~40 px
    sizes = TILE + 20 + 2 * np.random.default_rng(7).integers(-5, 6, size=(9, 2))
    avg_dir, frm_dir, mdoc_dir = (tmp_path / d for d in ('avg', 'frm', 'mdocs'))
    for d in (avg_dir, frm_dir, mdoc_dir):
        d.mkdir()
    noise = np.random.default_rng(3)
    names = [(a, b) for b in (-1, 0, 1) for a in (-1, 0, 1)]
    for k, (a, b) in enumerate(names):
        h, w = sizes[k]
        lines = []
        for z, angle in enumerate(tilts):
            x0 = BASE + int(true_c[k, 0]) - w // 2
            y0 = BASE + int(true_c[k, 1]) - h // 2
            tile = (world[y0:y0 + h, x0:x0 + w]
                    + noise.normal(scale=5, size=(h, w))).astype(np.float32)
            stem = f"{ts}_{a}_{b}_{angle}"
            _write_mrc(avg_dir / f"{stem}.mrc", tile)
            _write_mrc(frm_dir / f"{stem}.mrc", np.stack([tile + f for f in range(n_frames)]))
            lines += [f"[ZValue = {z}]", f"TiltAngle = {angle}",
                      f"PixelShiftFromCenter = {int(nominal_c[k, 0])} {int(nominal_c[k, 1])}",
                      f"SubFramePath = X:\\frames\\{stem}.tif", ""]
        (mdoc_dir / f"{ts}_{a}_{b}.mrc.mdoc").write_text("\n".join(lines))
    out = {k: tmp_path / k for k in ('oa', 'of', 'oam', 'ofm', 'pa', 'pf', 'sh')}
    for d in out.values():
        d.mkdir()
    return ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out


def _run(ts, avg_dir, frm_dir, mdoc_dir, out, method, opts, n_frames, blend_frames=True):
    from square_aperture_montage.blend_tiles import process_tilt_series
    process_tilt_series(
        ts=ts, mdoc_dir=str(mdoc_dir),
        cropped_averages_dir=str(avg_dir), cropped_frames_dir=str(frm_dir),
        processing_averages_dir=str(out['pa']), processing_frames_dir=str(out['pf']),
        output_averages_dir=str(out['oa']), output_frames_dir=str(out['of']),
        output_averages_mdoc_dir=str(out['oam']), output_frames_mdoc_dir=str(out['ofm']),
        blend_size=900, blend_frames=blend_frames, num_frames=n_frames,
        show_progress=False, run_clip=True, sh_files_dir=str(out['sh']),
        blend_method=method, maskedcc_opts=opts)


MCC = {'cc_binning': 2, 'max_shift': 40, 'fringe_px': 8, 'export_imod': True}


def _overlap_rms(stack, piece_xy):
    """RMS difference of every overlapping piece pair placed at ``piece_xy``
    (rounded): small when the geometry is right, large when it is not."""
    H, W = stack.shape[1:]
    p = np.round(piece_xy).astype(int)
    diffs = []
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            dx, dy = p[j] - p[i]
            if abs(dx) >= W - 30 or abs(dy) >= H - 30:
                continue
            a = stack[i][max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)]
            b = stack[j][max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
            m = (slice(5, -5), slice(5, -5))
            diffs.append(((a[m] - b[m]) ** 2).mean())
    return float(np.sqrt(np.mean(diffs)))


def test_maskedcc_export_writes_a_consistent_imod_montage(tmp_path):
    import mrcfile
    ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out = _make_series(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', MCC, n_frames)

    angle = tilts[0]
    root = out['pa'] / f"{ts}_{angle}_blended"
    rep = json.loads((out['pa'] / f"{ts}_{angle}_maskedcc.json").read_text())
    ex = rep['imod_export']
    for key in ('stack', 'piece_list', 'ecd', 'ecd_maskedcc'):
        assert os.path.exists(ex[key])
    assert ex['ecd'] == str(root) + '.ecd'
    with mrcfile.open(ex['stack']) as m:
        stack = m.data.copy()
    H, W = ex['piece_shape_hw']
    assert stack.shape == (9, H, W)
    assert (H, W) == tuple(np.min(rep['tile_shapes_hw'], axis=0))

    header, vals = ie.read_ecd(ex['ecd'])
    assert header == [6, 6]
    pl = np.loadtxt(ex['piece_list'])[:, :2]
    piece = np.asarray(rep['refined_positions_xy']) + np.asarray(ex['window_offsets_xy'])
    back = ie.ecd_to_positions(vals, pl, ref=4)
    np.testing.assert_allclose(back - back[4], piece - piece[4], atol=0.01)

    # The montage IMOD will see lines up (≈ tile noise √2·5 ≈ 7), whereas the
    # bare piece list (all ecd = 0) does not.
    assert _overlap_rms(stack, back) < 9
    assert _overlap_rms(stack, pl) > 2 * _overlap_rms(stack, back)

    midas = (out['sh'] / f"{ts}_midas.sh").read_text()
    assert f"midas -p {root}.pl {root}_pieces.st {root}.ecd" in midas


def test_reexport_keeps_a_midas_edited_ecd(tmp_path):
    ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out = _make_series(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', MCC, n_frames, blend_frames=False)
    ecd = out['pa'] / f"{ts}_{tilts[0]}_blended.ecd"
    # Re-running untouched replaces silently.
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', MCC, n_frames, blend_frames=False)
    assert not list(out['pa'].glob('*.ecd.edited.*'))
    _, vals = ie.read_ecd(ecd)
    ie.write_ecd(ecd, vals + 3, 6, 6)                    # "edited in Midas"
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', MCC, n_frames, blend_frames=False)
    kept = list(out['pa'].glob('*.ecd.edited.*'))
    assert len(kept) == 1
    np.testing.assert_allclose(ie.read_ecd(kept[0])[1], vals + 3, atol=1e-3)


STUB = r'''#!PYTHON
import os, shutil, sys
args = sys.argv[1:]
with open(os.environ['IMOD_STUB_LOG'], 'a') as f:
    f.write(os.path.basename(sys.argv[0]) + ' ' + ' '.join(args) + '\n')
def opt(name):
    return args[args.index(name) + 1]
tool = os.path.basename(sys.argv[0])
if tool == 'blendmont':
    shutil.copy(opt('-imin'), opt('-imout'))
    if '-oldedge' not in args:          # -oldedge reuses existing edge functions
        for ext in ('.xef', '.yef'):
            open(opt('-roo') + ext, 'w').write(opt('-roo'))
elif tool == 'clip':
    shutil.copy(args[-2], args[-1])
elif tool == 'newstack':
    open(opt('-output'), 'w').write('stub')
'''


@pytest.fixture
def imod_stubs(tmp_path, monkeypatch):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    for tool in ('blendmont', 'clip', 'newstack'):
        p = bindir / tool
        p.write_text(STUB.replace('PYTHON', sys.executable))
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / 'imod_calls.log'
    monkeypatch.setenv('PATH', f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv('IMOD_STUB_LOG', str(log))
    return log


def test_ecd_method_blends_averages_and_frames_from_the_ecd(tmp_path, imod_stubs):
    import mrcfile
    ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out = _make_series(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', MCC, n_frames)
    angle = tilts[0]
    root = out['pa'] / f"{ts}_{angle}_blended"
    _, vals = ie.read_ecd(f"{root}.ecd")
    ie.write_ecd(f"{root}.ecd", vals + 2, 6, 6)          # a Midas edit

    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'ecd', {}, n_frames)

    calls = imod_stubs.read_text().splitlines()
    bm = [c for c in calls if c.startswith('blendmont')]
    assert len(bm) == 1 + n_frames
    avg_call = bm[0]
    assert f"-imin {root}_pieces.st" in avg_call and f"-plin {root}.pl" in avg_call
    assert f"-roo {root} " in avg_call
    assert '-readxcorr' in avg_call and '-xcorr' in avg_call
    assert '-oldedge' not in avg_call and '-sl' not in avg_call.split()
    for c in bm[1:]:
        assert '-readxcorr' in c and '-oldedge' in c
    assert sum(c.startswith('clip') for c in calls) == 1 + n_frames

    with mrcfile.open(f"{root}_pieces.st") as m:
        avg_stack = m.data.copy()
    for f in range(n_frames):
        froot = out['pf'] / f"{ts}_{angle}_frame{f}_blended"
        # the (edited) .ecd and the average's edge functions were handed over
        np.testing.assert_allclose(ie.read_ecd(f"{froot}.ecd")[1], vals + 2, atol=1e-3)
        assert open(f"{froot}.xef").read() == str(root)
        with mrcfile.open(out['pf'] / f"{ts}_{angle}_frame{f}_pieces.st") as m:
            fstack = m.data.copy()
        # frames were built as tile + f: the same windows ⇒ exactly avg + f
        np.testing.assert_allclose(fstack, avg_stack + f, atol=1e-3)

    assert (out['oa'] / f"{ts}_{angle}_blended.mrc").exists()
    mdoc = (out['oam'] / f"{ts}_blended.mrc.mdoc").read_text()
    assert f"{ts}_{angle}_blended.mrc" in mdoc
    assert 'readxcorr' in (out['sh'] / f"{ts}.sh").read_text()


def test_ecd_method_skips_tilts_without_an_export(tmp_path, imod_stubs, capsys):
    ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out = _make_series(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'ecd', {}, n_frames)
    assert 'skipped' in capsys.readouterr().out
    assert not imod_stubs.exists()


def test_unknown_imod_tile_size_is_rejected(tmp_path):
    from square_aperture_montage.blend_tiles import process_tilt_series
    with pytest.raises(ValueError, match='imod_tile_size'):
        process_tilt_series(
            ts='x', mdoc_dir=str(tmp_path), cropped_averages_dir='', cropped_frames_dir='',
            processing_averages_dir=str(tmp_path), processing_frames_dir=str(tmp_path),
            output_averages_dir='', output_frames_dir='', output_averages_mdoc_dir='',
            output_frames_mdoc_dir='', blend_size=10, blend_frames=False, num_frames=1,
            blend_method='maskedcc', maskedcc_opts={'imod_tile_size': 'stretch'},
        )


# ── ecd_assembler: maskedcc ─────────────────────────────────────────────────

def _read(path):
    import mrcfile
    with mrcfile.open(path) as m:
        return m.data.copy()


def _export_then_keep(tmp_path):
    """maskedcc run with export; returns the series and its outputs' copies."""
    ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out = _make_series(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', MCC, n_frames)
    angle = tilts[0]
    avg = _read(out['oa'] / f"{ts}_{angle}_blended.mrc")
    frames = _read(out['of'] / f"{ts}_{angle}_blended_frames.mrc")
    return ts, angle, n_frames, avg_dir, frm_dir, mdoc_dir, out, avg, frames


ECD_MCC = {**MCC, 'ecd_assembler': 'maskedcc'}


def test_ecd_maskedcc_assembler_reproduces_unedited_maskedcc(tmp_path, imod_stubs):
    ts, angle, n_frames, avg_dir, frm_dir, mdoc_dir, out, avg, frames = \
        _export_then_keep(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'ecd', ECD_MCC, n_frames)

    assert not imod_stubs.exists()                    # no IMOD tool was run
    np.testing.assert_allclose(_read(out['oa'] / f"{ts}_{angle}_blended.mrc"), avg, atol=1e-3)
    np.testing.assert_allclose(_read(out['of'] / f"{ts}_{angle}_blended_frames.mrc"),
                               frames, atol=1e-3)
    rep = json.loads((out['pa'] / f"{ts}_{angle}_ecd_composite.json").read_text())
    assert rep['max_change_px'] < 0.01
    assert rep['max_loop_residual_px'] < 0.01
    assert 'ecd_composite.json' in (out['sh'] / f"{ts}.sh").read_text()
    # the maskedcc report (and its export block) is left alone
    assert 'imod_export' in json.loads((out['pa'] / f"{ts}_{angle}_maskedcc.json").read_text())


def test_ecd_maskedcc_assembler_applies_midas_edits(tmp_path, imod_stubs):
    ts, angle, n_frames, avg_dir, frm_dir, mdoc_dir, out, avg, _ = _export_then_keep(tmp_path)
    ecd = out['pa'] / f"{ts}_{angle}_blended.ecd"
    _, vals = ie.read_ecd(ecd)
    # X edges are ordered iy-major, ix 0→1 then 1→2: move the right column +6 px in x
    edited = vals.copy()
    edited[[1, 3, 5], 0] += 6
    ie.write_ecd(ecd, edited, 6, 6)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'ecd', ECD_MCC, n_frames)

    rep = json.loads((out['pa'] / f"{ts}_{angle}_ecd_composite.json").read_text())
    pl = np.asarray(json.loads((out['pa'] / f"{ts}_{angle}_maskedcc.json").read_text())
                    ['imod_export']['piece_list_xy'])
    moved = np.asarray(rep['change_from_maskedcc_xy'])
    right = pl[:, 0] == pl[:, 0].max()
    np.testing.assert_allclose(moved[right], [[6, 0]] * 3, atol=0.01)
    np.testing.assert_allclose(moved[~right], 0, atol=0.01)
    assert rep['max_loop_residual_px'] < 0.01          # a consistent edit

    # inside the middle-right tile the image moved 6 px right, unchanged elsewhere
    new = _read(out['oa'] / f"{ts}_{angle}_blended.mrc")
    np.testing.assert_allclose(new[400:500, 720:850], avg[400:500, 714:844], atol=1e-3)
    np.testing.assert_allclose(new[400:500, 300:500], avg[400:500, 300:500], atol=1e-3)


def test_ecd_maskedcc_assembler_reports_unclosed_loops(tmp_path, imod_stubs):
    ts, angle, n_frames, avg_dir, frm_dir, mdoc_dir, out, _, _ = _export_then_keep(tmp_path)
    ecd = out['pa'] / f"{ts}_{angle}_blended.ecd"
    _, vals = ie.read_ecd(ecd)
    vals[0, 0] += 8                                     # one edge only: loops no longer close
    ie.write_ecd(ecd, vals, 6, 6)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'ecd', ECD_MCC, n_frames)
    rep = json.loads((out['pa'] / f"{ts}_{angle}_ecd_composite.json").read_text())
    assert 1 < rep['max_loop_residual_px'] < 8
    assert (out['oa'] / f"{ts}_{angle}_blended.mrc").exists()


def test_unknown_ecd_assembler_is_rejected(tmp_path):
    from square_aperture_montage.blend_tiles import process_tilt_series
    with pytest.raises(ValueError, match='ecd_assembler'):
        process_tilt_series(
            ts='x', mdoc_dir=str(tmp_path), cropped_averages_dir='', cropped_frames_dir='',
            processing_averages_dir=str(tmp_path), processing_frames_dir=str(tmp_path),
            output_averages_dir='', output_frames_dir='', output_averages_mdoc_dir='',
            output_frames_mdoc_dir='', blend_size=10, blend_frames=False, num_frames=1,
            blend_method='ecd', maskedcc_opts={'ecd_assembler': 'gimp'},
        )


# ── tile corrections through the IMOD round trip ────────────────────────────

TC = {'flatfield': True, 'fringe_detect': True, 'overlap_intensity': 2}


def test_ecd_blendmont_frames_get_the_exported_corrections(tmp_path, imod_stubs):
    from square_aperture_montage import tile_corrections as tc
    ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out = _make_series(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', {**MCC, **TC}, n_frames)
    angle = tilts[0]
    root = out['pa'] / f"{ts}_{angle}_blended"
    corr = json.loads(open(f"{root}_tile_corrections.json").read())
    rep = json.loads((out['pa'] / f"{ts}_{angle}_maskedcc.json").read_text())
    assert rep['tile_corrections']['flatfield']['n_tiles'] == 9
    assert corr['version'] == 2 and corr['flatfield']['model'] == 'square'
    oi = corr['overlap_intensity']
    assert len(oi['scales']) == 9 and rep['tile_corrections']['overlap_intensity']['n_edges'] == 12
    # Fringe detection fell back to the MRC voxel size (no PixelSpacing here).
    assert len(rep['tile_corrections']['fringe_insets']) == 9

    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'ecd', TC, n_frames)
    avg_stack = _read(f"{root}_pieces.st")
    H, W = rep['imod_export']['piece_shape_hw']
    for f in range(1, n_frames):
        fstack = _read(out['pf'] / f"{ts}_{angle}_frame{f}_pieces.st")
        # frames were built as tile + f, and frames and average get the same
        # (affine) corrections: flat-field, then overlap intensity, so
        # frame − average = C(f) − C(0) over each piece's window.
        ff = corr['flatfield']
        for k, ((x0, y0), shp) in enumerate(zip(rep['imod_export']['window_offsets_xy'],
                                                rep['tile_shapes_hw'])):
            def C(v):
                img = tc.apply_flatfield(np.full(shp, v, np.float32),
                                         ff['illumination_centers_xy'][k], ff['d'], ff['g'])
                return tc.apply_overlap_intensity(img, oi['centers_xy'][k], oi['scales'][k],
                                                  oi['gradient_xy'], oi['base'],
                                                  oi['max_correction'])
            expect = ie.extract_window(C(f) - C(0), x0, y0, W, H)
            np.testing.assert_allclose(fstack[k] - avg_stack[k], expect, atol=1e-3)


def test_ecd_maskedcc_assembler_reproduces_corrected_maskedcc(tmp_path, imod_stubs):
    ts, tilts, n_frames, avg_dir, frm_dir, mdoc_dir, out = _make_series(tmp_path)
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'maskedcc', {**MCC, **TC}, n_frames)
    angle = tilts[0]
    avg = _read(out['oa'] / f"{ts}_{angle}_blended.mrc")
    frames = _read(out['of'] / f"{ts}_{angle}_blended_frames.mrc")
    _run(ts, avg_dir, frm_dir, mdoc_dir, out, 'ecd', {**ECD_MCC, **TC}, n_frames)
    np.testing.assert_allclose(_read(out['oa'] / f"{ts}_{angle}_blended.mrc"), avg, atol=1e-3)
    np.testing.assert_allclose(_read(out['of'] / f"{ts}_{angle}_blended_frames.mrc"),
                               frames, atol=1e-3)
    rep = json.loads((out['pa'] / f"{ts}_{angle}_ecd_composite.json").read_text())
    assert rep['tile_corrections']['flatfield']['n_tiles'] == 9
    assert rep['tile_corrections']['overlap_intensity']['n_edges'] == 12
    assert rep['options']['overlap_intensity'] == 2
