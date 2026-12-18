#!/usr/bin/env python3
"""
blend_tiles.py — Blend 3×3 (or N×M) tilt-series montage tiles into a single tilt-series.

For each tilt-series discovered in the mdoc directory this script:
  1. Stacks the cropped average images for each tilt angle using IMOD newstack
  2. Blends the stack using IMOD blendmont (pixel shifts read from the mdoc)
  3. Resizes the blended result with IMOD clip
  4. Optionally repeats steps 1-3 frame-by-frame for per-frame stacks
  5. Writes an output .mdoc file pointing at the blended images

With ``blend_method='maskedcc'`` steps 1-4 are replaced by a pure-Python
stitcher (see :mod:`.maskedcc_stitch`): tile positions are refined by masked
cross-correlation of every overlapping pair, reconciled by iteratively
reweighted least squares, and the tiles composited directly. The positions
are measured once on the averages and reused for every frame.

With the maskedcc option ``export_imod`` the refined positions are also
written as an IMOD montage (piece stack, piece list and ``.ecd`` edge
displacements; see :mod:`.imod_export`) for review in Midas, and
``blend_method='ecd'`` then blends that montage with blendmont from the
(possibly Midas-edited) ``.ecd``, averages and frames alike.

Typical usage
-------------
  sam-blend

  sam-blend --mdoc-dir Mdoc --averages-dir cropped/averages --blend-size 11664

Run ``sam-blend --help`` for all options.
"""

import concurrent.futures
import glob
import os
import sys
from pathlib import Path, PureWindowsPath
import subprocess

import click
import tqdm

from .mdoc_reader import parse_mdoc_file, write_mdoc_file


def _normalize_tiles_to_center(image_list, shifts_list, processing_dir, prefix,
                               frame_idx=None):
    """Linearly rescale off-center tile images to match the center tile's histogram.

    The center tile is identified as the entry whose pixel shift is closest to
    [0, 0].  Each off-center tile is rescaled so that its mean and standard
    deviation match those of the center tile.

    Parameters
    ----------
    image_list : list[str]
        Paths to the tile MRC files.  For averages these are 2-D single-slice
        MRCs; for frame stacks they are 3-D MRCs.
    shifts_list : list[[int, int, int]]
        Pixel shifts for each tile, same order as *image_list*.
    processing_dir : str
        Directory where normalised temp MRC files are written.
    prefix : str
        Filename stem used when creating temp files.
    frame_idx : int or None
        When not None, extract and normalise only the z-slice at this index
        from each 3-D MRC, writing single-slice temp files.  The caller must
        then pass ``frame_num=0`` to :func:`imod_newstack`.
        When None, treat each MRC as a 2-D image (average blending).

    Returns
    -------
    list[str]
        New image list.  Off-center tiles are replaced by normalised temp
        file paths.  When *frame_idx* is given, **all** tiles are replaced by
        single-slice temp files so the caller can uniformly use ``frame_num=0``.
    """
    import mrcfile
    import numpy as np

    # Identify centre tile: minimum L1 norm of (row, col) pixel shift
    dists = [abs(s[0]) + abs(s[1]) for s in shifts_list]
    center_idx = int(np.argmin(dists))

    # Read centre tile data and compute reference statistics
    try:
        with mrcfile.open(image_list[center_idx], mode='r', permissive=True) as mrc:
            raw_center = mrc.data.astype(np.float32)
        ref_slice = raw_center[frame_idx] if frame_idx is not None else raw_center
        ref_mean  = float(np.mean(ref_slice))
        ref_std   = float(np.std(ref_slice))
    except Exception as exc:
        print(f"  [WARNING] normalize_to_center: cannot read centre tile "
              f"{image_list[center_idx]}: {exc}")
        return image_list  # fall back to originals

    new_image_list = list(image_list)

    # When frame_idx is given we must write a single-slice file for every tile
    # (including the centre) so the caller can pass frame_num=0 uniformly.
    indices_to_write = (
        range(len(image_list))
        if frame_idx is not None
        else [i for i in range(len(image_list)) if i != center_idx]
    )

    for i in indices_to_write:
        out_path = os.path.join(processing_dir, f"{prefix}_tile{i}.mrc")
        try:
            with mrcfile.open(image_list[i], mode='r', permissive=True) as mrc:
                raw_i      = mrc.data.astype(np.float32)
                voxel_sz_i = mrc.voxel_size
            src_slice = raw_i[frame_idx] if frame_idx is not None else raw_i

            if i == center_idx:
                # Centre tile: write the slice unchanged (needed for frame mode
                # so all outputs are single-slice MRCs)
                normed = src_slice
            else:
                src_mean = float(np.mean(src_slice))
                src_std  = float(np.std(src_slice))
                if src_std > 0:
                    normed = (src_slice - src_mean) / src_std * ref_std + ref_mean
                else:
                    # Flat image — shift to reference mean only
                    normed = src_slice - src_mean + ref_mean

            with mrcfile.new(out_path, overwrite=True) as mrc_out:
                mrc_out.set_data(normed)
                mrc_out.voxel_size = voxel_sz_i

            new_image_list[i] = out_path

        except Exception as exc:
            print(f"  [WARNING] normalize_to_center: failed for tile {i} "
                  f"({image_list[i]}): {exc}")
            # Keep original path as fallback

    return new_image_list


def _snap_shifts_to_uniform(shifts_list):
    """Snap each ``[x, y, z]`` shift to the nearest integer multiple of the
    smallest non-zero step per axis.

    SerialEM mdocs sometimes report ``PixelShiftFromCenter`` values that
    are 1–2 px off from a uniform grid (e.g. ``3682`` and ``7365`` instead
    of ``3682`` and ``7364``). IMOD's ``blendmont`` requires uniformly-
    spaced shifts, so each shift is snapped to ``round(s / step) * step``
    per axis. The step is taken as the smallest non-zero absolute shift in
    that axis, which corresponds to the 1-step-from-center tiles in a
    regular montage. Axes with all-zero shifts (1-D montage) are passed
    through unchanged.

    Returns a new list — the input is not modified.
    """
    if not shifts_list:
        return shifts_list

    abs_x = [abs(s[0]) for s in shifts_list if s[0]]
    abs_y = [abs(s[1]) for s in shifts_list if s[1]]
    step_x = min(abs_x) if abs_x else 0
    step_y = min(abs_y) if abs_y else 0

    snapped = []
    for s in shifts_list:
        nx = int(round(s[0] / step_x)) * step_x if step_x else int(s[0])
        ny = int(round(s[1] / step_y)) * step_y if step_y else int(s[1])
        z  = s[2] if len(s) > 2 else 0
        snapped.append([nx, ny, z])
    return snapped


def _write_command_log(log_path, cmd, result):
    """Write one IMOD command's cmd string, return code, stdout, and stderr
    to ``log_path``.

    Called once per IMOD invocation when a log directory is configured.
    Silently no-ops if ``log_path`` is None so callers don't need to guard.
    """
    if log_path is None:
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    stdout = result.stdout.decode(errors='replace') if result.stdout else ''
    stderr = result.stderr.decode(errors='replace') if result.stderr else ''
    with open(log_path, 'w') as f:
        f.write(f"# Command:\n{cmd}\n\n")
        f.write(f"# Return code: {result.returncode}\n\n")
        f.write("# ── stdout ──────────────────────────────────────────────────\n")
        f.write(stdout)
        if stdout and not stdout.endswith('\n'):
            f.write('\n')
        f.write("\n# ── stderr ──────────────────────────────────────────────────\n")
        f.write(stderr)
        if stderr and not stderr.endswith('\n'):
            f.write('\n')


def write_plin(shifts_list, output_file):
    """Write pixel-shift list to a .plin file for blendmont."""
    with open(output_file, 'w') as f:
        for shift in shifts_list:
            f.write(f"{shift[0]} {shift[1]} 0\n")


def write_fileinlist(image_list, frame_num, output_file):
    """Write an IMOD newstack filein list (alternating path / z-index)."""
    with open(output_file, 'w') as f:
        f.write(f"{len(image_list)}\n")
        for image in image_list:
            f.write(f"{image}\n")
            f.write(f"{frame_num}\n")


def imod_newstack(image_list, frame_num, stack_out, processing_dir, log_path=None):
    """Stack images with IMOD newstack.

    Parameters
    ----------
    log_path : str or None
        If given, write the executed command, return code, stdout, and stderr
        to this file.

    Returns
    -------
    tuple of (CompletedProcess, str)
        The subprocess result and the exact shell command that was run, so
        the caller can record it for the per-tilt-series sh_files log.
    """
    stem = Path(stack_out).stem
    filein = os.path.join(processing_dir, f"{stem}_{frame_num}.filein")
    write_fileinlist(image_list, frame_num, filein)
    cmd = f"newstack -filein {filein} -output {stack_out}"
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True,
    )
    _write_command_log(log_path, cmd, result)
    if result.returncode != 0:
        print(f"  [WARNING] newstack failed for {stack_out}:\n"
              f"  {result.stderr.decode().strip()}")
    return result, cmd


#: Accepted values of ``blend_method``.
BLEND_METHODS = ('blendmont', 'maskedcc', 'ecd')

#: blendmont flags of the default (blendmont) blend method.
BLENDMONT_FLAGS = "-adj -shift -sl -intensity 2"


def imod_blendmont(stk_file, plin_file, plout_file, blend_size,
                   blended_output, processing_dir,
                   blend_log_path=None, clip_log_path=None,
                   run_clip=True, flags=BLENDMONT_FLAGS):
    """Blend a montage stack and optionally resize with IMOD blendmont + clip.

    Parameters
    ----------
    blend_log_path : str or None
        If given, write the blendmont command, return code, stdout, and stderr
        to this file.
    clip_log_path : str or None
        Same as ``blend_log_path`` but for the clip resize step.
    run_clip : bool
        When True (default), run ``clip resize`` after blendmont to crop the
        output to ``blend_size × blend_size``. When False, blendmont writes
        directly to ``blended_output`` and the clip step is skipped.
    flags : str
        Flags after ``-imin/-plin/-imout/-roo/-al`` (default
        :data:`BLENDMONT_FLAGS`).

    Returns
    -------
    tuple of (CompletedProcess, CompletedProcess or None, list[str])
        The blendmont result, the clip result (None if run_clip is False),
        and the two shell command strings (blendmont then clip) for the
        caller to record in the per-tilt-series sh_files log.
    """
    rootname = Path(blended_output).stem

    if run_clip:
        imout = os.path.join(processing_dir, f"{rootname}_raw.mrc")
    else:
        imout = blended_output

    blend_cmd = (
        f"blendmont -imin {stk_file} -plin {plin_file} "
        f"-imout {imout} "
        f"-roo {os.path.join(processing_dir, rootname)} "
        f"-al {plout_file} {flags}"
    )
    result_blend = subprocess.run(
        blend_cmd,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True,
    )
    _write_command_log(blend_log_path, blend_cmd, result_blend)
    if result_blend.returncode != 0:
        print(f"  [WARNING] blendmont failed:\n  {result_blend.stderr.decode().strip()}")

    if run_clip:
        clip_cmd = f"clip resize -ox {blend_size} -oy {blend_size} {imout} {blended_output}"
        result_clip = subprocess.run(
            clip_cmd,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True,
        )
        _write_command_log(clip_log_path, clip_cmd, result_clip)
        if result_clip.returncode != 0:
            print(f"  [WARNING] clip failed:\n  {result_clip.stderr.decode().strip()}")
    else:
        result_clip = None
        clip_cmd = "clip step is disabled"

    return result_blend, result_clip, [blend_cmd, clip_cmd]


#: Defaults for the ``maskedcc`` blend method. Any key may be overridden by
#: the ``blend.maskedcc`` section of the pipeline config.
MASKEDCC_DEFAULTS = {
    'cc_binning':          4,      # bin factor for the first (coarse) cross-correlation
    'refine_full_res':     True,   # then refine at bin 1 within ±2·cc_binning px
    'max_shift':           150,    # px; max correction to the mdoc shift searched
    'overlap_ratio':       0.3,    # min mask overlap (fraction of max) for a CC peak
    'min_overlap_frac':    0.01,   # min overlap area (fraction of tile) to pair tiles
    'irls_loss':           'tukey',  # 'tukey' (rejects outliers) or 'huber'
    'consensus_threshold': None,   # px; None = derived from the data
    'mask_threshold':      0.4,    # illuminated if > this × tile median
    'fringe_px':           20,     # px eroded from the beam mask edge
    'composite':           'nearest',  # 'nearest' (StitchTomo) or 'feather'
    'feather_px':          100,    # ramp width for composite='feather'
    'uncovered_fill':      'zero',  # pixels no tile covers: 'zero' (left at 0) or 'mean'
    # Cap on the auto-derived IRLS tolerance (px). None = no cap. Best used
    # with the prior: without it the fit starts at the mdoc positions, and a
    # tight cap can leave it stuck there.
    'max_threshold_px':    None,
    # Series-level prior (opt-in): 'none' = independent per-tilt fit;
    # 'series_median' = measure all tilts first, take each tile pair's typical
    # centre-to-centre displacement, and use it to re-measure, gate and
    # regularise every tilt's fit.
    'prior':               'none',
    'prior_window':        None,   # None = whole series; N = median of N nearest tilts
    'prior_min_tilts':     3,      # min tilts measuring a pair for it to get a prior
    'prior_gate_px':       15,     # px; search window and gate around the prior
    'prior_weight':        0.1,    # fixed weight of each prior row (measurements: ≤ 1)
    'remeasure_near_prior': True,  # re-run the CC search centred on the prior
    # IMOD export (opt-in): also write each tilt as a Midas/blendmont montage
    # (piece stack, piece list, .ecd from the refined positions); blend it
    # afterwards with blend_method='ecd'.
    'export_imod':         False,
    'imod_tile_size':      'crop',  # unequal tiles → one piece size: 'crop' (smallest) or 'pad'
    # blendmont flags for blend_method='ecd' (-readxcorr, and -oldedge for
    # frames, are added). -xcorr shifts pieces by the .ecd displacements only.
    'imod_blend_flags':    '-adj -shift -xcorr -intensity 2',
    # What rebuilds the montage for blend_method='ecd': 'blendmont' (IMOD,
    # flags above) or 'maskedcc' (positions solved from the .ecd, composited
    # like method maskedcc, from the full-size tiles).
    'ecd_assembler':       'blendmont',
    # Tile corrections before stitching (opt-in), adapted from Peck et al.
    # 2022 (PMC10081539) for square-aperture tiles; see tile_corrections.py.
    # Per-edge Fresnel-fringe detection: band-pass each tile, find the fringe
    # band along each aperture edge and mask it, replacing the fixed fringe_px
    # (which stays the fallback where no clear fringe is found).
    'fringe_detect':       False,
    'fringe_dog_nm':       [2.0, 6.0],  # band-pass (difference of Gaussians) sigmas, nm
    'fringe_fraction':     0.2,    # cut where the fringe envelope falls to this × its peak
    'fringe_max_px':       400,    # px searched inward from each aperture edge
    'pixel_size_A':        None,   # Å/px for fringe_dog_nm; None = mdoc PixelSpacing, else MRC header
    # 2-D flat-field with square contours: per tilt, the tiles' intensity
    # profiles against the square distance max(|dx|, |dy|) from each tile's
    # illumination centre are normalised, merged, median-filtered and divided
    # out, for averages and frames alike.
    'flatfield':                False,
    'flatfield_norm_frac':      0.1,   # profiles = 1 inside this fraction of the nearest-edge distance
    'flatfield_medfilt_px':     None,  # median-filter width, px; None = nearest-edge distance / 10
    'flatfield_max_correction': 1.5,   # gain clipped to [1/x, x]
    'flatfield_min_coverage':   0.05,  # drop distance bins holding < this of a full square contour
    'flatfield_anisotropy_warn': 0.03, # warn when edge vs diagonal profiles differ by more
    # Overlap intensity matching (port of blendmont -intensity), after the
    # positions are refined: 0 off; 1 one scale per tile from the overlap
    # intensity differences; 2 also a planar gradient shared by all tiles.
    # Replaces normalize_*_to_center when on.
    'overlap_intensity':   0,
    'overlap_intensity_max_correction': 1.5,  # correction clipped to [1/x, x]
}


def _read_mrc_2d(path, frame_idx=None):
    """Read one 2-D image (or one z-slice of a stack) as float32, plus voxel size."""
    import mrcfile
    import numpy as np
    with mrcfile.mmap(path, mode='r', permissive=True) as mrc:
        data = mrc.data
        if frame_idx is not None:
            img = np.array(data[frame_idx], dtype=np.float32)
        elif data.ndim == 3:
            img = np.array(data[0], dtype=np.float32)
        else:
            img = np.array(data, dtype=np.float32)
        return img, mrc.voxel_size.copy(), data.dtype


def _match_to_center(imgs, center_idx):
    """In-memory version of :func:`_normalize_tiles_to_center`."""
    import numpy as np
    ref = imgs[center_idx]
    ref_mean, ref_std = float(np.mean(ref)), float(np.std(ref))
    out = []
    for k, im in enumerate(imgs):
        if k == center_idx:
            out.append(im)
            continue
        m, s = float(np.mean(im)), float(np.std(im))
        out.append((im - m) / s * ref_std + ref_mean if s > 0 else im - m + ref_mean)
    return out


def _maskedcc_paths(tilt_i, tile_sections, cropped_averages_abs, cropped_frames_abs):
    """``(tilt_angle, shifts_list, image_list, frame_image_list)`` for one tilt."""
    tilt_angle = tilt_i
    shifts_list, image_list, frame_image_list = [], [], []
    for section in tile_sections:
        tilt_angle = section.get('TiltAngle', tilt_i)
        shifts = section.get('PixelShiftFromCenter', [0, 0])
        shifts_list.append([int(shifts[0]), int(shifts[1]), 0])
        name = PureWindowsPath(section.get('SubFramePath', '')).name.replace('.tif', '.mrc')
        image_list.append(os.path.join(cropped_averages_abs, name))
        frame_image_list.append(os.path.join(cropped_frames_abs, name))
    return tilt_angle, shifts_list, image_list, frame_image_list


def _maskedcc_load_tilt(image_list, shifts_list, o, normalize_averages_to_center):
    """Load one tilt's averages and derive everything the stitcher needs.

    Each tile's centre (where its camera frame's centre — the reference of
    ``PixelShiftFromCenter`` — lies in the cropped image) comes from the
    ``.crop.json`` sidecar written by the crop step, falling back to
    ``size / 2`` for tiles cropped elsewhere. The nominal position of a
    tile's pixel [0, 0] is then ``shift - centre``.

    Tile corrections, in order: beam masks from the uncorrected tiles (with
    ``fringe_detect``, cut at each edge's detected fringe band), then the
    square-contour flat-field (``flatfield``), then matching to the centre
    tile (skipped with ``overlap_intensity``, which :func:`_apply_overlap_intensity`
    does once the positions are known).
    """
    import numpy as np
    from . import maskedcc_stitch as mcc
    from . import tile_corrections as tcorr
    from .tile_geometry import tile_center, illumination_center

    shifts = np.array([[s[0], s[1]] for s in shifts_list], dtype=float)
    center_idx = int(np.argmin(np.abs(shifts).sum(axis=1)))
    loaded = [_read_mrc_2d(p) for p in image_list]
    tiles = [t[0] for t in loaded]
    tile_shapes = [t.shape for t in tiles]
    found = [tile_center(p, shp) for p, shp in zip(image_list, tile_shapes)]
    centers = np.array([c for c, _ in found], dtype=float)

    insets, masks = None, None
    if o['fringe_detect']:
        px = _pixel_size_A(o, loaded[center_idx][1], image_list[center_idx])
        lits = [mcc.make_beam_mask(t, threshold=o['mask_threshold'], fringe_px=0)
                for t in tiles]
        insets = [tcorr.detect_fringe_insets(
                      t, lit, px, dog_nm=o['fringe_dog_nm'],
                      fraction=o['fringe_fraction'], max_px=o['fringe_max_px'],
                      fallback_px=o['fringe_px'], threshold=o['mask_threshold'])
                  for t, lit in zip(tiles, lits)]
        masks = [tcorr.fringe_mask(lit, ins) for lit, ins in zip(lits, insets)]
    elif o['flatfield']:
        # The flat-field is fitted over the beam; mask the uncorrected tiles,
        # since the correction itself would move the median-relative threshold.
        masks = [mcc.make_beam_mask(t, threshold=o['mask_threshold'],
                                    fringe_px=o['fringe_px']) for t in tiles]

    ff, illum = None, None
    if o['flatfield']:
        found_i = [illumination_center(p, shp, m)
                   for p, shp, m in zip(image_list, tile_shapes, masks)]
        illum = np.array([c for c, _ in found_i], dtype=float)
        ff = tcorr.fit_square_flatfield(
            tiles, masks, illum, norm_frac=o['flatfield_norm_frac'],
            medfilt_px=o['flatfield_medfilt_px'],
            max_correction=o['flatfield_max_correction'],
            min_coverage=o['flatfield_min_coverage'])
        ff['illumination_center_source'] = [src for _, src in found_i]
        tiles = [tcorr.apply_flatfield(t, c, ff['d'], ff['g'])
                 for t, c in zip(tiles, illum)]

    if normalize_averages_to_center and not o['overlap_intensity']:
        tiles = _match_to_center(tiles, center_idx)
    if masks is None:
        # No corrections: as before, mask the (normalised) tiles.
        masks = [mcc.make_beam_mask(t, threshold=o['mask_threshold'],
                                    fringe_px=o['fringe_px']) for t in tiles]
    return {
        'tiles': tiles, 'masks': masks, 'shifts': shifts,
        'nominal': shifts - centers, 'centers': centers,
        'center_source': [src for _, src in found],
        'tile_shapes': tile_shapes, 'center_idx': center_idx,
        'voxel_size': loaded[center_idx][1], 'out_dtype': loaded[center_idx][2],
        'fringe_insets': insets, 'flatfield': ff, 'illumination_centers': illum,
        'overlap_intensity': None,
    }


def _apply_overlap_intensity(L, positions, o):
    """``overlap_intensity``: fit per-tile scales (and a planar gradient) from
    the overlaps at ``positions`` and apply them to ``L['tiles']``; the fit is
    kept in ``L['overlap_intensity']`` for the frames."""
    from . import tile_corrections as tcorr
    if not o['overlap_intensity']:
        return
    fit = tcorr.fit_overlap_intensity(
        L['tiles'], L['masks'], positions, L['centers'], mode=int(o['overlap_intensity']),
        min_overlap_frac=o['min_overlap_frac'],
        max_correction=o['overlap_intensity_max_correction'])
    L['tiles'] = tcorr.apply_overlap_intensity_fit(L['tiles'], L['centers'], fit)
    L['overlap_intensity'] = fit


def _pixel_size_A(o, voxel_size, path):
    """Å/px for the fringe band-pass: ``pixel_size_A`` (filled from the mdoc's
    PixelSpacing by :func:`process_tilt_series`), else the MRC header."""
    if o.get('pixel_size_A'):
        return float(o['pixel_size_A'])
    vx = float(voxel_size.x) if hasattr(voxel_size, 'x') else float(voxel_size)
    if vx > 0:
        return vx
    raise ValueError(f"fringe_detect needs the pixel size: set maskedcc.pixel_size_A, "
                     f"or give PixelSpacing in the mdoc ({path} has no voxel size)")


def _tile_corrections_record(L):
    """The per-tilt report's ``tile_corrections`` block (None if none ran)."""
    from . import tile_corrections as tcorr
    if (L.get('fringe_insets') is None and L.get('flatfield') is None
            and L.get('overlap_intensity') is None):
        return None
    rec = {}
    if L.get('fringe_insets') is not None:
        rec['fringe_insets'] = L['fringe_insets']
    if L.get('flatfield') is not None:
        rec['flatfield'] = tcorr.flatfield_summary(L['flatfield'])
        rec['illumination_centers_xy'] = L['illumination_centers'].round(2).tolist()
    if L.get('overlap_intensity') is not None:
        rec['overlap_intensity'] = L['overlap_intensity']
    return rec


def _write_flatfield_map(ts, tilt_angle, L, processing_averages_dir, binning=4):
    """QC: ``{ts}_{tilt}_flatfield.mrc``, the centre tile's 2-D flat-field
    (the gain each pixel was divided by), binned ``binning``×. Returns its path."""
    import mrcfile
    import numpy as np
    from . import maskedcc_stitch as mcc
    from . import tile_corrections as tcorr
    c = L['center_idx']
    ff = L['flatfield']
    gmap = tcorr.flatfield_map(L['tile_shapes'][c], L['illumination_centers'][c],
                               ff['d'], ff['g'])
    path = os.path.join(processing_averages_dir, f"{ts}_{tilt_angle}_flatfield.mrc")
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(mcc.bin_image(gmap, binning).astype(np.float32))
        vs = L['voxel_size']
        try:
            mrc.voxel_size = tuple(float(v) * binning for v in (vs.x, vs.y, vs.z))
        except AttributeError:
            pass
    return os.path.abspath(path)


def _tile_corrections_summary(ts, tilt_angle, L, o):
    """One printable line summarising a tilt's tile corrections, and a
    warning if the contours do not look square."""
    import numpy as np
    from . import tile_corrections as tcorr
    parts = []
    ins = L.get('fringe_insets')
    if ins is not None:
        med = {e: int(np.median([t[e]['fringe_px'] for t in ins])) for e in tcorr.EDGES}
        n_fb = sum(t[e]['status'] == 'fallback' for t in ins for e in tcorr.EDGES)
        parts.append("fringe px (median) " + " ".join(f"{e[0].upper()}{v}" for e, v in med.items())
                     + f", {n_fb}/{4 * len(ins)} edges fell back to fringe_px")
    g = L.get('flatfield')
    if g is not None:
        parts.append(f"flat-field {g['g_at_d_in']:.3f} at d={g['d_in']:.0f} px (nearest edge), "
                     f"{g['g_at_d_max']:.3f} at d={g['d_max']:.0f} px, "
                     f"anisotropy {g['anisotropy']:.3f}")
        if g['anisotropy'] > o['flatfield_anisotropy_warn']:
            print(f"  [WARNING] {ts} {tilt_angle}: illumination departs from square "
                  f"contours by up to {100 * g['anisotropy']:.1f}% in some direction "
                  f"(> flatfield_anisotropy_warn); see the flat-field map and the "
                  f"sector deviations in the report.")
    oi = L.get('overlap_intensity')
    if oi is not None:
        sc = oi['scales']
        part = (f"overlap intensity (mode {oi['mode']}): scales {min(sc):.3f}–{max(sc):.3f}")
        if oi['mode'] > 1:
            gx, gy = oi['gradient_pct_xy']
            part += f", gradient X {gx:+.2f}% / Y {gy:+.2f}% across a tile"
        part += (f", edge differences mean {100 * oi['diff_mean_before']:.2f}% → "
                 f"{100 * oi['diff_mean_after']:.2f}% (max {100 * oi['diff_max_before']:.2f}% → "
                 f"{100 * oi['diff_max_after']:.2f}%), {oi['n_edges']} edges")
        parts.append(part)
        if oi['clipped']:
            print(f"  [WARNING] {ts} {tilt_angle}: overlap intensity correction reaches "
                  f"overlap_intensity_max_correction ({oi['max_correction']}) and was clipped.")
        if oi['unconstrained_tiles'] or oi['n_groups'] > 1:
            print(f"  [WARNING] {ts} {tilt_angle}: overlap intensity: tiles "
                  f"{oi['unconstrained_tiles']} share no usable edge and were left unscaled"
                  if oi['unconstrained_tiles'] else
                  f"  [WARNING] {ts} {tilt_angle}: overlap intensity: the tiles form "
                  f"{oi['n_groups']} unconnected groups, each scaled to mean 1 on its own")
    return "; ".join(parts)


def _maskedcc_measure_tilt(args):
    """Pass A of the series prior: measure one tilt's edges (wide search).

    ``args`` = ``(tilt_i, tile_sections, cropped_averages_abs,
    cropped_frames_abs, normalize_averages_to_center, maskedcc_opts)``.
    Returns ``(tilt_i, tilt_angle, {(i, j): centre-to-centre d_xy})``.
    """
    from . import maskedcc_stitch as mcc
    (tilt_i, tile_sections, cropped_averages_abs, cropped_frames_abs,
     normalize_averages_to_center, opts) = args
    o = dict(MASKEDCC_DEFAULTS)
    o.update(opts or {})
    tilt_angle, shifts_list, image_list, _ = _maskedcc_paths(
        tilt_i, tile_sections, cropped_averages_abs, cropped_frames_abs)
    L = _maskedcc_load_tilt(image_list, shifts_list, o, normalize_averages_to_center)
    m = mcc.measure_edges(L['tiles'], L['nominal'], L['masks'],
                          cc_binning=o['cc_binning'], max_shift=o['max_shift'],
                          refine_full_res=o['refine_full_res'],
                          overlap_ratio=o['overlap_ratio'],
                          min_overlap_frac=o['min_overlap_frac'])
    c = L['centers']
    d_center = {(int(i), int(j)): mcc.corner_to_center_d(d, c[i], c[j])
                for (i, j), d in zip(m['edge_ij'], m['edge_d'])}
    return tilt_i, tilt_angle, d_center


def _maskedcc_composite_and_write(ts, tilt_angle, L, positions, frame_image_list,
                                  output_averages_dir, output_frames_dir,
                                  blend_size, run_clip, blend_frames, num_frames,
                                  normalize_frames_to_center, o):
    """Composite one tilt at ``positions`` and write the average (and frames).

    ``L`` is :func:`_maskedcc_load_tilt`'s result; its ``tiles`` are released
    once the average is written. Frames use the same blend weights, i.e. the
    same positions and seams, as the average.

    Returns ``(blended_avg_path, blended_frames_path_or_None, origin,
    canvas_shape)``.
    """
    import mrcfile
    import numpy as np
    from . import maskedcc_stitch as mcc
    from . import tile_corrections as tcorr
    from .tile_geometry import tile_center

    masks, nominal, centers = L['masks'], L['nominal'], L['centers']
    tile_shapes, center_idx = L['tile_shapes'], L['center_idx']
    voxel_size, out_dtype = L['voxel_size'], L['out_dtype']

    origin, canvas_shape = mcc.canvas_frame(nominal, tile_shapes)
    weights = mcc.compute_blend_weights(positions, origin, canvas_shape, masks,
                                        composite=o['composite'],
                                        feather_px=o['feather_px'])

    # Montage centre (PixelShiftFromCenter = 0, i.e. the middle of the centre
    # tile) in canvas pixels. The clipped output is centred here rather than
    # on the canvas, whose extent can change slightly from tilt to tilt when
    # tile sizes differ; that keeps every tilt of the series in one frame.
    montage_center = (-float(origin[1]), -float(origin[0]))

    # Uncovered pixels and the padding out to blend_size get the same value,
    # so the whole border is uniform: 0, or (uncovered_fill='mean') the mean
    # of the covered pixels.
    fill_mode = o['uncovered_fill']

    def finish(canvas):
        if run_clip:
            canvas = mcc.resize_center(canvas, int(blend_size), int(blend_size),
                                       center=montage_center,
                                       fill=0.0 if fill_mode == 'zero' else None)
        return mcc.cast_like(canvas, out_dtype)

    blended_out = os.path.join(output_averages_dir, f"{ts}_{tilt_angle}_blended.mrc")
    avg = finish(mcc.composite_tiles(L['tiles'], weights, canvas_shape, fill=fill_mode))
    with mrcfile.new(blended_out, overwrite=True) as mrc:
        mrc.set_data(avg)
        mrc.voxel_size = voxel_size
    L['tiles'] = None

    frame_stack_out = None
    if blend_frames:
        frame_stack_out = os.path.join(output_frames_dir,
                                       f"{ts}_{tilt_angle}_blended_frames.mrc")
        out = mrcfile.new_mmap(frame_stack_out, shape=(num_frames, *avg.shape),
                               mrc_mode=mrcfile.utils.mode_from_dtype(avg.dtype),
                               overwrite=True)
        try:
            for frame_i in range(num_frames):
                ftiles = [_read_mrc_2d(p, frame_i)[0] for p in frame_image_list]
                for k, (p, ft, shp) in enumerate(zip(frame_image_list, ftiles, tile_shapes)):
                    if ft.shape != shp:
                        raise ValueError(
                            f"{ts} {tilt_angle}: frame stack {os.path.basename(p)} "
                            f"is {ft.shape[::-1]} (x, y) but its average is "
                            f"{shp[::-1]}; frames must be cropped like their average")
                    if frame_i == 0 and L['center_source'][k] == 'crop_record':
                        fc, fsrc = tile_center(p, ft.shape)
                        if fsrc == 'crop_record' and not np.allclose(fc, centers[k]):
                            raise ValueError(
                                f"{ts} {tilt_angle}: frame stack {os.path.basename(p)} "
                                f"records tile centre {fc} but its average records "
                                f"{tuple(centers[k])}; the frames would be misplaced")
                if L.get('flatfield') is not None:
                    ff = L['flatfield']
                    ftiles = [tcorr.apply_flatfield(ft, c, ff['d'], ff['g'])
                              for ft, c in zip(ftiles, L['illumination_centers'])]
                if L.get('overlap_intensity') is not None:
                    ftiles = tcorr.apply_overlap_intensity_fit(ftiles, centers,
                                                               L['overlap_intensity'])
                elif normalize_frames_to_center:
                    ftiles = _match_to_center(ftiles, center_idx)
                out.data[frame_i] = finish(mcc.composite_tiles(ftiles, weights,
                                                               canvas_shape,
                                                               fill=fill_mode))
            out.voxel_size = voxel_size
            out.update_header_stats()
        finally:
            out.close()
    return blended_out, frame_stack_out, origin, canvas_shape


def _blend_tilt_maskedcc(ts, tilt_angle, image_list, frame_image_list, shifts_list,
                         output_averages_dir, output_frames_dir, processing_averages_dir,
                         blend_size, run_clip, blend_frames, num_frames,
                         normalize_averages_to_center, normalize_frames_to_center,
                         opts, prior_center=None):
    """Stitch one tilt with masked cross-correlation + IRLS (no IMOD).

    ``prior_center`` is this tilt's series prior, ``{(i, j): centre-to-centre
    d_xy}`` (see :func:`maskedcc_stitch.edge_prior`); ``None`` runs the
    independent per-tilt fit.

    Writes ``{ts}_{tilt}_blended.mrc`` (and, with ``blend_frames``,
    ``{ts}_{tilt}_blended_frames.mrc``) and a JSON report
    ``{ts}_{tilt}_maskedcc.json`` with every pairwise measurement, its IRLS
    weight, and the nominal vs refined tile positions.

    Returns ``(blended_avg_path, blended_frames_path_or_None, commands)``;
    ``commands`` holds comment lines for the per-tilt-series .sh log, since
    nothing here is an IMOD command.
    """
    import json
    import numpy as np
    from . import maskedcc_stitch as mcc

    o = dict(MASKEDCC_DEFAULTS)
    o.update(opts or {})

    # PixelShiftFromCenter is the shift of each tile's camera-frame centre,
    # so a tile's nominal position (its pixel [0, 0]) is shift - centre, with
    # the centre recorded at crop time or estimated as size/2. Any remaining
    # offset is measured by the cross-correlation.
    L = _maskedcc_load_tilt(image_list, shifts_list, o, normalize_averages_to_center)
    tiles, masks, nominal = L['tiles'], L['masks'], L['nominal']
    shifts, centers, tile_shapes = L['shifts'], L['centers'], L['tile_shapes']
    voxel_size = L['voxel_size']

    common = dict(
        cc_binning=o['cc_binning'], max_shift=o['max_shift'],
        refine_full_res=o['refine_full_res'], overlap_ratio=o['overlap_ratio'],
        min_overlap_frac=o['min_overlap_frac'], irls_loss=o['irls_loss'],
        consensus_threshold=o['consensus_threshold'],
        max_threshold=o['max_threshold_px'],
    )
    if prior_center:
        prior_corner = {k: mcc.center_to_corner_d(v, centers[k[0]], centers[k[1]])
                        for k, v in prior_center.items()}
        positions, report = mcc.refine_positions_with_prior(
            tiles, nominal, masks, prior_corner,
            prior_gate_px=o['prior_gate_px'], prior_weight=o['prior_weight'],
            remeasure_near_prior=o['remeasure_near_prior'], **common)
    else:
        positions, report = mcc.refine_positions(tiles, nominal, masks, **common)

    # Intensity matching needs the refined overlaps (the masked NCC does not
    # depend on intensity, so the positions do not depend on it either).
    _apply_overlap_intensity(L, positions, o)
    tiles = L['tiles']

    imod_export = None
    if o['export_imod']:
        imod_export = _export_imod_tilt(
            ts, tilt_angle, tiles, positions, centers, tile_shapes, shifts_list,
            processing_averages_dir, voxel_size, o['imod_tile_size'], L=L)
    del tiles

    blended_out, frame_stack_out, origin, canvas_shape = _maskedcc_composite_and_write(
        ts, tilt_angle, L, positions, frame_image_list,
        output_averages_dir, output_frames_dir, blend_size, run_clip,
        blend_frames, num_frames, normalize_frames_to_center, o)

    report.update(
        ts=ts, tilt_angle=tilt_angle, images=list(image_list),
        tile_shapes_hw=[list(s) for s in tile_shapes],
        mdoc_shifts_xy=shifts.tolist(),
        tile_centers_xy=centers.tolist(),
        tile_center_source=L['center_source'],
        series_prior=bool(prior_center),
        imod_export=imod_export,
        tile_corrections=_tile_corrections_record(L),
        canvas_origin_xy=[int(v) for v in origin],
        canvas_shape_hw=list(canvas_shape),
        options={k: o[k] for k in MASKEDCC_DEFAULTS},
    )
    report_path = os.path.join(processing_averages_dir, f"{ts}_{tilt_angle}_maskedcc.json")
    if L.get('flatfield') is not None:
        report['tile_corrections']['flatfield_map'] = _write_flatfield_map(
            ts, tilt_angle, L, processing_averages_dir)
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=1)

    corr = np.asarray(report.get('correction_xy', [[0, 0]]))
    commands = ([f"# IMOD montage for Midas: midas -p {imod_export['piece_list']} "
                 f"{imod_export['stack']} {imod_export['ecd']}"] if imod_export else [])
    commands += [
        f"# maskedcc (Python, no IMOD): {report.get('n_inliers', 0)}/"
        f"{report.get('n_edges', 0)} overlap measurements kept, "
        f"tolerance {report.get('threshold_px') or 0:.1f} px, "
        f"max correction {np.abs(corr).max():.1f} px"
        + (f", series prior: {report.get('n_gated', 0)} gated" if prior_center else ""),
        f"# report: {report_path}",
    ]
    corr_line = _tile_corrections_summary(ts, tilt_angle, L, o)
    if corr_line:
        commands.append(f"# tile corrections: {corr_line}")
    return (os.path.abspath(blended_out),
            os.path.abspath(frame_stack_out) if frame_stack_out else None,
            commands)


def _imod_root(ts, tilt_angle):
    """Root shared by every IMOD file of one tilt (blendmont's ``-roo``)."""
    return f"{ts}_{tilt_angle}_blended"


def _export_imod_tilt(ts, tilt_angle, tiles, positions, centers, tile_shapes,
                      shifts_list, processing_averages_dir, voxel_size, tile_size_mode,
                      L=None):
    """Write one tilt's maskedcc result as an IMOD montage for Midas.

    Files, in ``processing_averages_dir`` under root ``{ts}_{tilt}_blended``
    (the root blendmont uses for the same tilt):

    * ``<root>_pieces.st`` — the tiles (as stitched, i.e. after any
      normalisation) cut or padded to one piece size around their centres;
    * ``<root>.pl`` — snapped mdoc shifts, the blendmont path's piece list;
    * ``<root>.ecd`` — edge displacements reproducing the refined positions,
      and ``<root>.ecd.maskedcc``, an untouched copy (Midas edits the
      ``.ecd`` in place);
    * ``<root>_tile_corrections.json`` — with ``flatfield`` and/or
      ``overlap_intensity``, the flat-field profile and illumination centres
      and the per-tile scales and gradient, so ``blend_method='ecd'`` applies
      the same corrections to the frames (the piece stack already carries them).

    An existing ``.ecd`` that differs from the previous ``.ecd.maskedcc``
    (i.e. one edited in Midas) is kept as ``<root>.ecd.edited.<timestamp>``
    before being replaced.

    Returns the ``imod_export`` block of the per-tilt JSON report.
    """
    import shutil
    import time
    import mrcfile
    import numpy as np
    from . import imod_export as ie

    root = os.path.join(processing_averages_dir, _imod_root(ts, tilt_angle))
    (H, W), offsets = ie.common_size_windows(tile_shapes, centers, mode=tile_size_mode)
    stack = np.stack([ie.extract_window(np.asarray(t, np.float32), x0, y0, W, H)
                      for t, (x0, y0) in zip(tiles, offsets)]).astype(np.float32)
    stack_path = f"{root}_pieces.st"
    with mrcfile.new(stack_path, overwrite=True) as mrc:
        mrc.set_data(stack)
        mrc.voxel_size = voxel_size

    pl = _snap_shifts_to_uniform(shifts_list)
    pl_path = f"{root}.pl"
    write_plin(pl, pl_path)

    values, n_x, n_y, _ = ie.positions_to_ecd(positions, offsets, pl)
    ecd_path, ecd_copy = f"{root}.ecd", f"{root}.ecd.maskedcc"
    if os.path.exists(ecd_path):
        _, old = ie.read_ecd(ecd_path)
        prev = ie.read_ecd(ecd_copy)[1] if os.path.exists(ecd_copy) else None
        if prev is None or old.shape != prev.shape or not np.allclose(old, prev, atol=1e-3):
            kept = f"{ecd_path}.edited.{time.strftime('%Y%m%d-%H%M%S')}"
            shutil.copy2(ecd_path, kept)
            print(f"  [WARNING] {ts} {tilt_angle}: {os.path.basename(ecd_path)} differed "
                  f"from the last maskedcc export (edited in Midas?); kept as {kept}")
    ie.write_ecd(ecd_path, values, n_x, n_y)
    shutil.copy2(ecd_path, ecd_copy)

    corr_path = f"{root}_tile_corrections.json"
    ff = L.get('flatfield') if L is not None else None
    oi = L.get('overlap_intensity') if L is not None else None
    if ff is not None or oi is not None:
        import json
        with open(corr_path, 'w') as f:
            json.dump({
                'version': 2,
                'flatfield': None if ff is None else {
                    'model': 'square',
                    'd': np.asarray(ff['d']).tolist(),
                    'g': np.asarray(ff['g']).tolist(),
                    'illumination_centers_xy': L['illumination_centers'].tolist()},
                'overlap_intensity': None if oi is None else {
                    'scales': oi['scales'], 'gradient_xy': oi['gradient_xy'],
                    'base': oi['base'], 'max_correction': oi['max_correction'],
                    'centers_xy': np.asarray(centers).tolist()},
                'tile_shapes_hw': [list(s) for s in tile_shapes]}, f)
    elif os.path.exists(corr_path):
        os.remove(corr_path)

    return {
        'stack': os.path.abspath(stack_path),
        'piece_list': os.path.abspath(pl_path),
        'ecd': os.path.abspath(ecd_path),
        'ecd_maskedcc': os.path.abspath(ecd_copy),
        'tile_size_mode': tile_size_mode,
        'piece_shape_hw': [int(H), int(W)],
        'window_offsets_xy': [[int(x), int(y)] for x, y in offsets],
        'piece_list_xy': [[int(p[0]), int(p[1])] for p in pl],
        'ecd_xy': values.round(3).tolist(),
        'n_edges_xy': [int(n_x), int(n_y)],
    }


def _blend_tilt_from_ecd(ts, tilt_angle, frame_image_list,
                         processing_averages_dir, processing_frames_dir,
                         output_averages_dir, output_frames_dir,
                         blend_size, run_clip, blend_frames, num_frames,
                         normalize_averages_to_center, normalize_frames_to_center,
                         log, opts):
    """Rebuild one tilt from an exported (and maybe Midas-edited) ``.ecd``
    (``blend_method='ecd'``), with blendmont or, for ``ecd_assembler:
    maskedcc``, :func:`_assemble_tilt_from_ecd_maskedcc`.

    Needs the maskedcc run with ``export_imod`` before it: the tilt's
    ``{ts}_{tilt}_maskedcc.json`` names the piece stack, piece list and the
    windows that cut tiles to one piece size.

    The average is blended with ``-readxcorr``, so the displacements come
    from the ``.ecd`` (edge functions are recomputed, as Midas asks after
    edits). Each frame is cut with the same windows, and blended with the
    average's ``.ecd`` and edge functions (``-readxcorr -oldedge``), so every
    frame gets the same geometry.

    Returns ``(blended_avg_path, blended_frames_path_or_None, commands)``.
    """
    import json
    import shutil
    import mrcfile
    import numpy as np
    from . import imod_export as ie

    o = dict(MASKEDCC_DEFAULTS)
    o.update(opts or {})
    root_name = _imod_root(ts, tilt_angle)
    blended_out = os.path.join(output_averages_dir, f"{root_name}.mrc")
    frame_stack_out = (os.path.join(output_frames_dir, f"{ts}_{tilt_angle}_blended_frames.mrc")
                       if blend_frames else None)
    report_path = os.path.join(processing_averages_dir, f"{ts}_{tilt_angle}_maskedcc.json")
    root = os.path.join(processing_averages_dir, root_name)
    ex = None
    if os.path.exists(report_path):
        with open(report_path) as f:
            report = json.load(f)
        ex = report.get('imod_export')
    missing = [p for p in ((ex or {}).get('stack'), (ex or {}).get('piece_list'),
                           f"{root}.ecd") if not p or not os.path.exists(p)]
    if ex is None or missing:
        why = ("no IMOD export in " + report_path) if ex is None else \
              ("missing " + ", ".join(missing))
        print(f"  [WARNING] {ts} {tilt_angle}: skipped ({why}); run blend with "
              f"method maskedcc and maskedcc.export_imod: true first.")
        return (os.path.abspath(blended_out),
                os.path.abspath(frame_stack_out) if frame_stack_out else None,
                [f"# SKIPPED {ts} {tilt_angle}: {why}"])

    if o['ecd_assembler'] == 'maskedcc':
        return _assemble_tilt_from_ecd_maskedcc(
            ts, tilt_angle, report, f"{root}.ecd", frame_image_list,
            processing_averages_dir, output_averages_dir, output_frames_dir,
            blend_size, run_clip, blend_frames, num_frames,
            normalize_averages_to_center, normalize_frames_to_center, o)

    flags = f"{o['imod_blend_flags']} -readxcorr"
    commands = []
    plout = f"{root}_ecd.plout"
    _, _, bm_cmds = imod_blendmont(ex['stack'], ex['piece_list'], plout, blend_size,
                                   blended_out, processing_averages_dir,
                                   blend_log_path=log('blendmont'),
                                   clip_log_path=log('clip'),
                                   run_clip=run_clip, flags=flags)
    commands.extend(bm_cmds)

    if blend_frames:
        H, W = ex['piece_shape_hw']
        offsets = ex['window_offsets_xy']
        shapes = [tuple(s) for s in report['tile_shapes_hw']]
        shifts = np.asarray(report['mdoc_shifts_xy'], float)
        center_idx = int(np.argmin(np.abs(shifts).sum(axis=1)))
        edge_files = [f"{root}{ext}" for ext in ('.xef', '.yef')]
        have_edges = all(os.path.exists(p) for p in edge_files)
        if not have_edges:
            print(f"  [WARNING] {ts} {tilt_angle}: the average's edge functions "
                  f"(.xef/.yef) are missing; frames recompute their own.")
        ff, oi = None, None
        corr_path = f"{root}_tile_corrections.json"
        if os.path.exists(corr_path):
            from . import tile_corrections as tcorr
            with open(corr_path) as f:
                corr = json.load(f)
            if corr.get('version') == 2:
                ff, oi = corr.get('flatfield'), corr.get('overlap_intensity')
            elif corr.get('model') == 'square':      # flat-field-only export
                ff = corr
            else:
                raise ValueError(f"{corr_path} is from an older export (no square "
                                 f"flat-field); rerun method maskedcc with export_imod")
        frame_outputs = []
        for frame_i in range(num_frames):
            ftiles = [_read_mrc_2d(p, frame_i)[0] for p in frame_image_list]
            for p, ft, shp in zip(frame_image_list, ftiles, shapes):
                if ft.shape != shp:
                    raise ValueError(
                        f"{ts} {tilt_angle}: frame stack {os.path.basename(p)} is "
                        f"{ft.shape[::-1]} (x, y) but its average is {shp[::-1]}; "
                        f"frames must be cropped like their average")
            if ff is not None:
                ftiles = [tcorr.apply_flatfield(ft, c, ff['d'], ff['g'])
                          for ft, c in zip(ftiles, ff['illumination_centers_xy'])]
            if oi is not None:
                ftiles = [tcorr.apply_overlap_intensity(ft, c, s, oi['gradient_xy'],
                                                        oi['base'], oi['max_correction'])
                          for ft, c, s in zip(ftiles, oi['centers_xy'], oi['scales'])]
            elif normalize_frames_to_center:
                ftiles = _match_to_center(ftiles, center_idx)
            stack = np.stack([ie.extract_window(ft, x0, y0, W, H)
                              for ft, (x0, y0) in zip(ftiles, offsets)]).astype(np.float32)
            froot_name = f"{ts}_{tilt_angle}_frame{frame_i}_blended"
            froot = os.path.join(processing_frames_dir, froot_name)
            fstack = os.path.join(processing_frames_dir, f"{ts}_{tilt_angle}_frame{frame_i}_pieces.st")
            with mrcfile.new(fstack, overwrite=True) as mrc:
                mrc.set_data(stack)
            shutil.copy2(f"{root}.ecd", f"{froot}.ecd")
            fflags = flags
            if have_edges:
                for src in edge_files:
                    shutil.copy2(src, froot + os.path.splitext(src)[1])
                fflags += " -oldedge"
            fblended = f"{froot}.mrc"
            _, _, bm_cmds = imod_blendmont(fstack, ex['piece_list'], f"{froot}_ecd.plout",
                                           blend_size, fblended, processing_frames_dir,
                                           blend_log_path=log(f'frame{frame_i}_blendmont'),
                                           clip_log_path=log(f'frame{frame_i}_clip'),
                                           run_clip=run_clip, flags=fflags)
            commands.extend(bm_cmds)
            frame_outputs.append(os.path.abspath(fblended))
        _, ns_cmd = imod_newstack(frame_outputs, 0, frame_stack_out, processing_frames_dir,
                                  log_path=log('frames_newstack'))
        commands.append(ns_cmd)

    return (os.path.abspath(blended_out),
            os.path.abspath(frame_stack_out) if frame_stack_out else None,
            commands)


def _assemble_tilt_from_ecd_maskedcc(ts, tilt_angle, report, ecd_path, frame_image_list,
                                     processing_averages_dir, output_averages_dir,
                                     output_frames_dir, blend_size, run_clip,
                                     blend_frames, num_frames,
                                     normalize_averages_to_center,
                                     normalize_frames_to_center, o):
    """``ecd_assembler: maskedcc``: composite one tilt at the positions an
    (edited) ``.ecd`` describes, with no IMOD.

    The piece positions are the least-squares solution of the ``.ecd``
    displacements (exact when every loop closes, as for an unedited export);
    removing each tile's export window gives tile positions, which are moved
    so the centre tile sits where the maskedcc fit put it, keeping the
    montage centre (and so the series' common frame). Tiles are composited
    at full size, as by method maskedcc.

    Writes ``{ts}_{tilt}_ecd_composite.json`` with the positions used, each
    tile's change from the maskedcc fit, and the loop-closure residuals of
    the ``.ecd`` (displacement read − displacement fitted).
    """
    import hashlib
    import json
    import numpy as np
    from . import imod_export as ie

    ex = report['imod_export']
    image_list = report['images']
    shifts_list = [[s[0], s[1], 0] for s in report['mdoc_shifts_xy']]
    L = _maskedcc_load_tilt(image_list, shifts_list, o, normalize_averages_to_center)
    if [list(s) for s in L['tile_shapes']] != [list(s) for s in report['tile_shapes_hw']]:
        raise ValueError(f"{ts} {tilt_angle}: the tiles' sizes changed since the IMOD "
                         f"export; rerun method maskedcc with export_imod")

    header, ecd = ie.read_ecd(ecd_path)
    pl = np.asarray(ex['piece_list_xy'], float)
    offsets = np.asarray(ex['window_offsets_xy'], float)
    c = L['center_idx']
    piece = ie.ecd_to_positions(ecd, pl, ref=c)
    refined = np.asarray(report['refined_positions_xy'], float)
    positions = piece - offsets
    positions += refined[c] - positions[c]
    fitted, *_ = ie.positions_to_ecd(positions, offsets, pl)
    residual = ecd - fitted
    # Overlap intensity: reuse the maskedcc fit while no tile has moved (the
    # .ecd rounds positions to 0.001 px, which can flip a half-pixel rounding
    # and so the sampled boxes); refit at the edited positions otherwise.
    prev = (report.get('tile_corrections') or {}).get('overlap_intensity')
    if (o['overlap_intensity'] and prev is not None and prev['mode'] == int(o['overlap_intensity'])
            and np.abs(positions - refined).max() < 0.05):
        from . import tile_corrections as tcorr
        prev = dict(prev, max_correction=o['overlap_intensity_max_correction'])
        L['tiles'] = tcorr.apply_overlap_intensity_fit(L['tiles'], L['centers'], prev)
        L['overlap_intensity'] = prev
    else:
        _apply_overlap_intensity(L, positions, o)

    blended_out, frame_stack_out, origin, canvas_shape = _maskedcc_composite_and_write(
        ts, tilt_angle, L, positions, frame_image_list,
        output_averages_dir, output_frames_dir, blend_size, run_clip,
        blend_frames, num_frames, normalize_frames_to_center, o)

    moved = positions - refined
    out = {
        'ts': ts, 'tilt_angle': tilt_angle, 'ecd': os.path.abspath(ecd_path),
        'ecd_sha256': hashlib.sha256(open(ecd_path, 'rb').read()).hexdigest()[:16],
        'ecd_header': header,
        'positions_xy': positions.round(3).tolist(),
        'change_from_maskedcc_xy': moved.round(3).tolist(),
        'max_change_px': float(np.hypot(*moved.T).max()),
        'loop_residual_xy': residual.round(3).tolist(),
        'max_loop_residual_px': float(np.hypot(*residual.T).max()),
        'canvas_origin_xy': [int(v) for v in origin],
        'canvas_shape_hw': list(canvas_shape),
        'options': {k: o[k] for k in ('composite', 'feather_px', 'uncovered_fill',
                                      'mask_threshold', 'fringe_px', 'fringe_detect',
                                      'fringe_dog_nm', 'fringe_fraction', 'fringe_max_px',
                                      'pixel_size_A', 'flatfield', 'flatfield_norm_frac',
                                      'flatfield_medfilt_px', 'flatfield_max_correction',
                                      'flatfield_min_coverage', 'overlap_intensity',
                                      'overlap_intensity_max_correction')},
        'tile_corrections': _tile_corrections_record(L),
    }
    path = os.path.join(processing_averages_dir, f"{ts}_{tilt_angle}_ecd_composite.json")
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    commands = [
        f"# ecd → maskedcc composite (Python, no IMOD) from {ecd_path}: tiles moved "
        f"up to {out['max_change_px']:.1f} px from the maskedcc fit, "
        f"max loop residual {out['max_loop_residual_px']:.1f} px",
        f"# report: {path}",
    ]
    return (os.path.abspath(blended_out),
            os.path.abspath(frame_stack_out) if frame_stack_out else None,
            commands)


def discover_tilt_series(mdoc_dir):
    """Return sorted list of unique tilt-series base names from mdoc_dir."""
    corner_mdocs = glob.glob(os.path.join(mdoc_dir, "*ts*_0_0*.mrc.mdoc"))
    if not corner_mdocs:
        return []
    ts_set = {os.path.basename(f).split('_0_0')[0] for f in corner_mdocs}
    return sorted(ts_set)


# ---------------------------------------------------------------------------
# Per-tilt parallel worker — must be at module level to be picklable
# ---------------------------------------------------------------------------

def _blend_tilt_worker(args):
    """Blend one tilt angle (newstack → blendmont → clip) for all tiles.

    ``args`` is a tuple:
    (tilt_i, tile_sections,
     ts, cropped_averages_abs, cropped_frames_abs,
     processing_averages_dir, processing_frames_dir,
     output_averages_dir, output_frames_dir,
     blend_size, blend_frames, num_frames,
     normalize_averages_to_center, normalize_frames_to_center,
     log_dir, snap_shifts_to_grid, run_clip,
     blend_method, maskedcc_opts, prior_center)

    ``prior_center`` is this tilt's series prior for maskedcc (or None).

    ``blend_method`` is ``'blendmont'`` (IMOD), ``'maskedcc'`` (masked
    cross-correlation + IRLS, see :func:`_blend_tilt_maskedcc`) or ``'ecd'``
    (blendmont from a maskedcc IMOD export, see :func:`_blend_tilt_from_ecd`);
    ``maskedcc_opts`` is a dict overriding :data:`MASKEDCC_DEFAULTS`.

    ``log_dir`` is the directory where one log file per IMOD command is
    written, named ``{ts}_{tilt}_{command}.log``. Pass None to disable.

    ``snap_shifts_to_grid`` (bool) controls whether the per-tile pixel
    shifts read from the mdocs are snapped to a uniform grid before being
    written to the .plin file. blendmont requires uniform spacing, but
    SerialEM mdocs can be 1–2 px off; default True.

    Returns
    -------
    tuple of (tilt_i, tilt_angle, blended_avg_path,
              blended_frames_path_or_None, commands)
        ``commands`` is a list of the shell command strings that were issued
        for this tilt, in the order they ran. The caller writes them to the
        per-tilt-series sh_files log.
    """
    (tilt_i, tile_sections,
     ts, cropped_averages_abs, cropped_frames_abs,
     processing_averages_dir, processing_frames_dir,
     output_averages_dir, output_frames_dir,
     blend_size, blend_frames, num_frames,
     normalize_averages_to_center, normalize_frames_to_center,
     log_dir, snap_shifts_to_grid, run_clip,
     blend_method, maskedcc_opts, prior_center) = args

    shifts_list = []
    image_list  = []
    tilt_angle  = tilt_i   # fallback
    commands    = []       # IMOD commands issued for this tilt, in order

    for section in tile_sections:
        tilt_angle = section.get('TiltAngle', tilt_i)
        shifts     = section.get('PixelShiftFromCenter', [0, 0])
        shifts_list.append([int(shifts[0]), int(shifts[1]), 0])
        subframe   = PureWindowsPath(section.get('SubFramePath', ''))
        image_list.append(
            os.path.join(cropped_averages_abs, subframe.name.replace('.tif', '.mrc'))
        )

    if blend_method == 'maskedcc':
        # Raw mdoc shifts (no grid snapping — that exists only because
        # blendmont requires uniform spacing) are the starting guess; the
        # positions are then measured from the data.
        frame_image_list = [
            os.path.join(cropped_frames_abs,
                         PureWindowsPath(s.get('SubFramePath', '')).name.replace('.tif', '.mrc'))
            for s in tile_sections
        ]
        avg_path, frm_path, commands = _blend_tilt_maskedcc(
            ts, tilt_angle, image_list, frame_image_list, shifts_list,
            output_averages_dir, output_frames_dir, processing_averages_dir,
            blend_size, run_clip, blend_frames, num_frames,
            normalize_averages_to_center, normalize_frames_to_center,
            maskedcc_opts, prior_center=prior_center,
        )
        return tilt_i, tilt_angle, avg_path, frm_path, commands
    if blend_method == 'ecd':
        frame_image_list = [
            os.path.join(cropped_frames_abs,
                         PureWindowsPath(s.get('SubFramePath', '')).name.replace('.tif', '.mrc'))
            for s in tile_sections
        ]

        def _ecd_log(name):
            return (None if log_dir is None
                    else os.path.join(log_dir, f"{ts}_{tilt_angle}_{name}.log"))
        avg_path, frm_path, commands = _blend_tilt_from_ecd(
            ts, tilt_angle, frame_image_list,
            processing_averages_dir, processing_frames_dir,
            output_averages_dir, output_frames_dir,
            blend_size, run_clip, blend_frames, num_frames,
            normalize_averages_to_center, normalize_frames_to_center,
            _ecd_log, maskedcc_opts,
        )
        return tilt_i, tilt_angle, avg_path, frm_path, commands
    if blend_method != 'blendmont':
        raise ValueError(f"unknown blend_method {blend_method!r}; "
                         "expected 'blendmont', 'maskedcc' or 'ecd'")

    # SerialEM occasionally writes PixelShiftFromCenter values that are
    # 1–2 px off the regular grid (e.g. 3682 and 7365 instead of 3682 and
    # 7364). blendmont rejects non-uniform spacings, so snap each tile's
    # shift to the nearest multiple of the per-axis step.
    if snap_shifts_to_grid:
        shifts_list = _snap_shifts_to_uniform(shifts_list)

    # Helper closure: produce {ts}_{tilt}_{command}.log path under log_dir,
    # or None when logging is disabled.
    def _log(name):
        if log_dir is None:
            return None
        return os.path.join(log_dir, f"{ts}_{tilt_angle}_{name}.log")

    # Optionally normalise off-center averages to match the centre tile histogram
    if normalize_averages_to_center:
        image_list = _normalize_tiles_to_center(
            image_list, shifts_list,
            processing_averages_dir,
            f"{ts}_{tilt_angle}_norm",
        )

    plin_file   = os.path.join(processing_averages_dir, f"{ts}_{tilt_angle}.plin")
    plout_file  = os.path.join(processing_averages_dir, f"{ts}_{tilt_angle}.plout")
    stack_file  = os.path.join(processing_averages_dir, f"{ts}_{tilt_angle}.mrc")
    blended_out = os.path.join(output_averages_dir,     f"{ts}_{tilt_angle}_blended.mrc")

    write_plin(shifts_list, plin_file)
    _, ns_cmd = imod_newstack(image_list, 0, stack_file, processing_averages_dir,
                              log_path=_log('newstack'))
    commands.append(ns_cmd)
    _, _, bm_cmds = imod_blendmont(stack_file, plin_file, plout_file, blend_size,
                                   blended_out, processing_averages_dir,
                                   blend_log_path=_log('blendmont'),
                                   clip_log_path=_log('clip'),
                                   run_clip=run_clip)
    commands.extend(bm_cmds)

    frame_stack_out = None
    if blend_frames:
        frame_output_list = []
        for frame_i in range(num_frames):
            # Per-frame shifts are identical to the averages shifts (already
            # snapped above), so we only need to (re)build the frame file
            # paths here.
            frame_image_list = []
            for section in tile_sections:
                subframe = PureWindowsPath(section.get('SubFramePath', ''))
                frame_image_list.append(
                    os.path.join(cropped_frames_abs, subframe.name.replace('.tif', '.mrc'))
                )

            frame_stack   = os.path.join(processing_frames_dir, f"{ts}_{tilt_angle}_frame{frame_i}.mrc")
            frame_plin    = os.path.join(processing_frames_dir, f"{ts}_{tilt_angle}_frame{frame_i}.plin")
            frame_plout   = os.path.join(processing_frames_dir, f"{ts}_{tilt_angle}_frame{frame_i}.plout")
            frame_blended = os.path.join(processing_frames_dir, f"{ts}_{tilt_angle}_frame{frame_i}_blended.mrc")

            # Optionally normalise each frame: extract frame_i slice, match to
            # centre tile's same slice, write single-slice temp files
            if normalize_frames_to_center:
                frame_image_list = _normalize_tiles_to_center(
                    frame_image_list, shifts_list,
                    processing_frames_dir,
                    f"{ts}_{tilt_angle}_frame{frame_i}_norm",
                    frame_idx=frame_i,
                )
                frame_num_for_stack = 0   # temp files are single-slice
            else:
                frame_num_for_stack = frame_i

            write_plin(shifts_list, frame_plin)
            _, ns_cmd = imod_newstack(frame_image_list, frame_num_for_stack,
                                      frame_stack, processing_frames_dir,
                                      log_path=_log(f'frame{frame_i}_newstack'))
            commands.append(ns_cmd)
            _, _, bm_cmds = imod_blendmont(frame_stack, frame_plin, frame_plout, blend_size,
                                           frame_blended, processing_frames_dir,
                                           blend_log_path=_log(f'frame{frame_i}_blendmont'),
                                           clip_log_path=_log(f'frame{frame_i}_clip'),
                                           run_clip=run_clip)
            commands.extend(bm_cmds)
            frame_output_list.append(os.path.abspath(frame_blended))

        frame_stack_out = os.path.join(output_frames_dir, f"{ts}_{tilt_angle}_blended_frames.mrc")
        _, ns_cmd = imod_newstack(frame_output_list, 0, frame_stack_out, processing_frames_dir,
                                  log_path=_log('frames_newstack'))
        commands.append(ns_cmd)

    return (tilt_i, tilt_angle,
            os.path.abspath(blended_out),
            os.path.abspath(frame_stack_out) if frame_stack_out else None,
            commands)


# ---------------------------------------------------------------------------
# maskedcc series-level helpers
# ---------------------------------------------------------------------------

def _warn_estimated_centers(ts, tile_mdocs, num_tilts, cropped_averages_abs):
    """One warning per tilt-series if any tile has no crop-time centre record."""
    from .tile_geometry import crop_record_path
    missing = total = 0
    for tilt_i in range(num_tilts):
        _, _, image_list, _ = _maskedcc_paths(
            tilt_i, [tm['z_sections'][tilt_i] for tm in tile_mdocs],
            cropped_averages_abs, '')
        total += len(image_list)
        missing += sum(not os.path.exists(crop_record_path(p)) for p in image_list)
    if missing:
        print(f"  [WARNING] {ts}: {missing}/{total} tile images have no .crop.json "
              f"record (not cropped by this program); their centres are estimated "
              f"as size/2.")


def _mdoc_pixel_size(parsed_mdoc):
    """PixelSpacing (Å) from a parsed mdoc: first z-section, else header; None if absent."""
    secs = parsed_mdoc.get('z_sections') or {}
    for src in ([secs[min(secs)]] if secs else []) + [parsed_mdoc.get('header', {})]:
        v = src.get('PixelSpacing')
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        try:
            if v is not None and float(v) > 0:
                return float(v)
        except (TypeError, ValueError):
            pass
    return None


def _maskedcc_series_prior(ts, tile_mdocs, num_tilts, cropped_averages_abs,
                           cropped_frames_abs, normalize_averages_to_center,
                           maskedcc_opts, o, processing_averages_dir,
                           num_workers, show_progress, tqdm_position):
    """Pass A: measure every tilt, then build each tilt's series prior.

    Writes ``{ts}_maskedcc_prior.json`` (every tilt's centre-to-centre
    measurements and the resulting prior) and returns a list with one
    ``{(i, j): prior_center_xy}`` dict, or None, per tilt.
    """
    import json
    import numpy as np
    from . import maskedcc_stitch as mcc

    if num_tilts < int(o['prior_min_tilts']):
        print(f"  [WARNING] {ts}: {num_tilts} tilt(s) < prior_min_tilts="
              f"{o['prior_min_tilts']}; fitting each tilt without a series prior.")
        return [None] * num_tilts

    args = [(tilt_i, [tm['z_sections'][tilt_i] for tm in tile_mdocs],
             cropped_averages_abs, cropped_frames_abs,
             normalize_averages_to_center, maskedcc_opts)
            for tilt_i in range(num_tilts)]
    pbar = (tqdm.tqdm(total=num_tilts, desc=f"  {ts} measure", position=tqdm_position,
                      leave=True) if show_progress else None)
    measured = {}
    if num_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as ex:
            for fut in concurrent.futures.as_completed(
                    [ex.submit(_maskedcc_measure_tilt, a) for a in args]):
                tilt_i, angle, d_center = fut.result()
                measured[tilt_i] = (angle, d_center)
                if pbar is not None:
                    pbar.update(1)
    else:
        for a in args:
            tilt_i, angle, d_center = _maskedcc_measure_tilt(a)
            measured[tilt_i] = (angle, d_center)
            if pbar is not None:
                pbar.update(1)
    if pbar is not None:
        pbar.close()

    angles = [float(measured[t][0]) for t in range(num_tilts)]
    edges = [measured[t][1] for t in range(num_tilts)]
    priors = mcc.edge_prior(angles, edges, window=o['prior_window'],
                            min_tilts=int(o['prior_min_tilts']))

    def _as_list(dct):
        return [{'i': i, 'j': j, 'd_center_xy': np.asarray(v, float).tolist()}
                for (i, j), v in sorted(dct.items())]

    path = os.path.join(processing_averages_dir, f"{ts}_maskedcc_prior.json")
    with open(path, 'w') as f:
        json.dump({
            'ts': ts,
            'prior_window': o['prior_window'],
            'prior_min_tilts': o['prior_min_tilts'],
            'tilts': [{'tilt_index': t, 'tilt_angle': angles[t],
                       'measured': _as_list(edges[t]), 'prior': _as_list(priors[t])}
                      for t in range(num_tilts)],
        }, f, indent=1)
    n_with = sum(1 for p in priors if p)
    print(f"  {ts}: series prior on {len(priors[0]) if priors else 0} tile pair(s) "
          f"({n_with}/{num_tilts} tilts) → {path}")
    return [p or None for p in priors]


def _write_midas_script(ts, results, processing_averages_dir, sh_files_dir):
    """``{ts}_midas.sh``: one Midas command per tilt, to review/fix edges."""
    path = os.path.join(sh_files_dir, f"{ts}_midas.sh")
    with open(path, 'w') as f:
        f.write("#!/usr/bin/env bash\n")
        f.write(f"# Midas review of the maskedcc tile positions for {ts}.\n")
        f.write("# Each line opens one tilt; fix edges, save (Midas rewrites the\n")
        f.write("# .ecd in place; the maskedcc original is kept as .ecd.maskedcc),\n")
        f.write("# then blend with method: ecd. Comment out tilts you don't need.\n\n")
        for tilt_i in sorted(results):
            tilt_angle = results[tilt_i][0]
            root = os.path.abspath(os.path.join(processing_averages_dir,
                                                _imod_root(ts, tilt_angle)))
            f.write(f"midas -p {root}.pl {root}_pieces.st {root}.ecd\n")
    try:
        os.chmod(path, 0o755)
    except OSError:
        pass
    print(f"  {ts}: Midas review script → {path}")


# ---------------------------------------------------------------------------
# Main tilt-series processing function
# ---------------------------------------------------------------------------

def process_tilt_series(ts, mdoc_dir, cropped_averages_dir, cropped_frames_dir,
                        processing_averages_dir, processing_frames_dir,
                        output_averages_dir, output_frames_dir,
                        output_averages_mdoc_dir, output_frames_mdoc_dir,
                        blend_size, blend_frames, num_frames,
                        normalize_averages_to_center=False,
                        normalize_frames_to_center=False,
                        num_workers=1, show_progress=True, tqdm_position=0,
                        sh_files_dir=None, log_dir=None,
                        snap_shifts_to_grid=True, run_clip=True,
                        blend_method='blendmont', maskedcc_opts=None):
    """Blend all tiles for one tilt-series.

    Parameters
    ----------
    normalize_averages_to_center : bool
        When True, linearly rescale each off-center average tile image so that
        its mean and standard deviation match those of the center tile (_0_0)
        before blending.
    normalize_frames_to_center : bool
        When True, apply the same per-frame histogram normalisation to the
        per-frame stacks (only relevant when blend_frames is True).
    num_workers : int
        Number of parallel workers for per-tilt blending.
        1 = sequential (default). >1 = parallel via ProcessPoolExecutor.
    show_progress : bool
        Show a per-tilt tqdm progress bar.
    tqdm_position : int
        tqdm ``position`` for the inner bar (use 1 when an outer bar is at 0).
    sh_files_dir : str or None
        Directory where a per-tilt-series ``{ts}.sh`` script is written
        containing every IMOD command (newstack / blendmont / clip) issued
        for that tilt-series, ordered by tilt index. When None (default),
        a sibling ``sh_files/`` of ``processing_averages_dir`` is used so
        the file ends up at ``processing/sh_files/{ts}.sh``.
    log_dir : str or None
        Directory where one log file per IMOD command is written, named
        ``{ts}_{tilt}_{command}.log``. Each log contains the executed
        command, return code, and full stdout + stderr. When None (default),
        a sibling ``log/`` of ``processing_averages_dir`` is used so files
        end up at ``processing/log/``.
    snap_shifts_to_grid : bool
        When True (default), snap each tile's ``PixelShiftFromCenter`` to
        the nearest integer multiple of the per-axis step before writing
        the .plin file. SerialEM can write shifts that are 1–2 px off the
        regular grid (e.g. 3682 and 7365 instead of 3682 and 7364), and
        blendmont refuses to run on non-uniform spacings. Ignored by
        ``blend_method='maskedcc'``, which starts from the raw shifts.
    run_clip : bool
        Centre-crop/pad the blended image to ``blend_size`` (IMOD ``clip
        resize`` for blendmont; done in numpy for maskedcc).
    blend_method : str
        ``'blendmont'`` (default, IMOD), ``'maskedcc'`` (masked
        cross-correlation + IRLS, no IMOD; see :mod:`.maskedcc_stitch`), or
        ``'ecd'`` (blendmont from the IMOD montage a maskedcc run wrote with
        ``export_imod``, using its possibly Midas-edited ``.ecd``).
    maskedcc_opts : dict or None
        Overrides for :data:`MASKEDCC_DEFAULTS`.
    """
    if blend_method not in BLEND_METHODS:
        raise ValueError(f"unknown blend_method {blend_method!r}; "
                         f"expected one of {BLEND_METHODS}")
    if maskedcc_opts:
        unknown = set(maskedcc_opts) - set(MASKEDCC_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown maskedcc option(s): {sorted(unknown)}")
    mcc_o = dict(MASKEDCC_DEFAULTS)
    mcc_o.update(maskedcc_opts or {})
    if mcc_o['prior'] not in ('none', 'series_median'):
        raise ValueError(f"unknown maskedcc prior {mcc_o['prior']!r}; "
                         "expected 'none' or 'series_median'")
    if mcc_o['ecd_assembler'] not in ('blendmont', 'maskedcc'):
        raise ValueError(f"unknown maskedcc ecd_assembler {mcc_o['ecd_assembler']!r}; "
                         "expected 'blendmont' or 'maskedcc'")
    dog = mcc_o['fringe_dog_nm']
    if not (isinstance(dog, (list, tuple)) and len(dog) == 2 and 0 < dog[0] < dog[1]):
        raise ValueError(f"maskedcc fringe_dog_nm must be [low, high] nm with "
                         f"0 < low < high; got {dog!r}")
    if mcc_o['overlap_intensity'] not in (0, 1, 2) or isinstance(mcc_o['overlap_intensity'], bool):
        raise ValueError(f"maskedcc overlap_intensity must be 0, 1 or 2; "
                         f"got {mcc_o['overlap_intensity']!r}")
    if (mcc_o['overlap_intensity'] and blend_method in ('maskedcc', 'ecd')
            and (normalize_averages_to_center or normalize_frames_to_center)):
        print(f"  [NOTE] {ts}: maskedcc overlap_intensity is on, so "
              f"normalize_*_to_center is ignored (the overlap solve replaces it).")
    if mcc_o['imod_tile_size'] not in ('crop', 'pad'):
        raise ValueError(f"unknown maskedcc imod_tile_size {mcc_o['imod_tile_size']!r}; "
                         "expected 'crop' or 'pad'")
    if sh_files_dir is None:
        sh_files_dir = os.path.join(
            os.path.dirname(os.path.abspath(processing_averages_dir)),
            'sh_files',
        )
    os.makedirs(sh_files_dir, exist_ok=True)

    if log_dir is None:
        log_dir = os.path.join(
            os.path.dirname(os.path.abspath(processing_averages_dir)),
            'log',
        )
    os.makedirs(log_dir, exist_ok=True)

    tile_mdoc_paths = sorted(glob.glob(os.path.join(mdoc_dir, f"{ts}_*_*.mrc.mdoc")))
    if not tile_mdoc_paths:
        print(f"  [WARNING] No tile MDOCs found for {ts}, skipping.")
        return

    tile_mdocs = []
    output_mdoc = None
    output_frame_mdoc = None

    for tile_path in tile_mdoc_paths:
        parsed = parse_mdoc_file(tile_path)
        tile_mdocs.append(parsed)
        if "_0_0" in os.path.basename(tile_path):
            output_mdoc = parse_mdoc_file(tile_path)
            if blend_frames:
                output_frame_mdoc = parse_mdoc_file(tile_path)

    if output_mdoc is None:
        print(f"  [WARNING] Corner tile (_0_0) MDOC not found for {ts}, skipping.")
        return

    num_tilts = len(tile_mdocs[0]['z_sections'])
    num_tiles = len(tile_mdocs)

    if mcc_o['fringe_detect'] and not mcc_o['pixel_size_A']:
        # The fringe band-pass is given in nm; take Å/px from the mdoc (the
        # cropped MRCs may carry no voxel size).
        px = _mdoc_pixel_size(tile_mdocs[0])
        if px:
            maskedcc_opts = dict(maskedcc_opts or {}, pixel_size_A=px)
            mcc_o['pixel_size_A'] = px
    print(f"  {ts}: {num_tiles} tiles × {num_tilts} tilts  (workers={num_workers})")

    cropped_averages_abs = os.path.abspath(cropped_averages_dir)
    cropped_frames_abs   = os.path.abspath(cropped_frames_dir)

    priors = [None] * num_tilts
    if blend_method == 'maskedcc':
        _warn_estimated_centers(ts, tile_mdocs, num_tilts, cropped_averages_abs)
        if mcc_o['prior'] == 'series_median':
            priors = _maskedcc_series_prior(
                ts, tile_mdocs, num_tilts, cropped_averages_abs, cropped_frames_abs,
                normalize_averages_to_center, maskedcc_opts, mcc_o,
                processing_averages_dir, num_workers, show_progress, tqdm_position)

    # Build one args-tuple per tilt angle
    task_args = [
        (tilt_i,
         [tm['z_sections'][tilt_i] for tm in tile_mdocs],
         ts, cropped_averages_abs, cropped_frames_abs,
         processing_averages_dir, processing_frames_dir,
         output_averages_dir, output_frames_dir,
         blend_size, blend_frames, num_frames,
         normalize_averages_to_center, normalize_frames_to_center,
         log_dir, snap_shifts_to_grid, run_clip,
         blend_method, maskedcc_opts, priors[tilt_i])
        for tilt_i in range(num_tilts)
    ]

    if show_progress:
        pbar = tqdm.tqdm(total=num_tilts,
                         desc=f"  {ts}",
                         position=tqdm_position,
                         leave=True)
    else:
        pbar = None

    results = {}   # tilt_i → (tilt_angle, blended_avg, blended_frames, commands)

    if num_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_blend_tilt_worker, a): a[0] for a in task_args}
            for future in concurrent.futures.as_completed(futures):
                tilt_i, tilt_angle, avg_path, frm_path, commands = future.result()
                results[tilt_i] = (tilt_angle, avg_path, frm_path, commands)
                if pbar is not None:
                    pbar.set_postfix(angle=f"{tilt_angle:+.1f}°")
                    pbar.update(1)
    else:
        for args in task_args:
            tilt_i, tilt_angle, avg_path, frm_path, commands = _blend_tilt_worker(args)
            results[tilt_i] = (tilt_angle, avg_path, frm_path, commands)
            if pbar is not None:
                pbar.set_postfix(angle=f"{tilt_angle:+.1f}°")
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    # Write a re-runnable shell script of every IMOD command issued for
    # this tilt-series, ordered by tilt index. Useful both for reproducing
    # the run by hand and for debugging when an IMOD step fails.
    sh_path = os.path.join(sh_files_dir, f"{ts}.sh")
    with open(sh_path, 'w') as f:
        f.write("#!/usr/bin/env bash\n")
        f.write(f"# IMOD commands for tilt-series: {ts}\n")
        f.write(f"# Generated by sqap-montage blend step (blend_method={blend_method}).\n")
        if blend_method == 'maskedcc':
            f.write("# maskedcc runs in Python: the lines below are per-tilt summaries,\n")
            f.write("# with the full fit in each tilt's *_maskedcc.json report.\n")
        if blend_method == 'ecd' and mcc_o['ecd_assembler'] == 'maskedcc':
            f.write("# Positions solved from each tilt's .ecd (as exported by maskedcc and\n")
            f.write("# possibly edited in Midas), composited in Python: the lines below are\n")
            f.write("# per-tilt summaries, with details in each *_ecd_composite.json.\n")
        elif blend_method == 'ecd':
            f.write("# blendmont reads edge displacements from each tilt's .ecd\n")
            f.write("# (-readxcorr), as exported by maskedcc and possibly edited in Midas.\n")
        f.write("# Re-run from the same working directory used for the original blend.\n")
        f.write("# The .plin and .filein files these commands reference are written\n")
        f.write("# by sqap-montage and must exist (or be re-created) before re-running.\n")
        f.write("set -e\n\n")
        for tilt_i in sorted(results.keys()):
            tilt_angle, _, _, commands = results[tilt_i]
            f.write(f"# ── Tilt {tilt_i}: angle={tilt_angle} ──\n")
            for cmd in commands:
                f.write(f"{cmd}\n")
            f.write("\n")
    try:
        os.chmod(sh_path, 0o755)
    except OSError:
        pass

    if blend_method == 'maskedcc' and mcc_o['export_imod']:
        _write_midas_script(ts, results, processing_averages_dir, sh_files_dir)

    # Update mdoc with output paths (must happen after all workers finish)
    for tilt_i, (tilt_angle, avg_path, frm_path, _commands) in results.items():
        output_mdoc['z_sections'][tilt_i]['SubFramePath'] = avg_path
        if blend_frames and output_frame_mdoc is not None and frm_path:
            output_frame_mdoc['z_sections'][tilt_i]['SubFramePath'] = frm_path

    write_mdoc_file(output_mdoc,
                    os.path.join(output_averages_mdoc_dir, f"{ts}_blended.mrc.mdoc"))
    if blend_frames and output_frame_mdoc is not None:
        write_mdoc_file(output_frame_mdoc,
                        os.path.join(output_frames_mdoc_dir, f"{ts}_blended_frames.mrc.mdoc"))


@click.command()
@click.option('--mdoc-dir',      default='mdocs',            show_default=True,
              help='Directory containing per-tile .mrc.mdoc files.')
@click.option('--averages-dir',  default='cropped/averages', show_default=True,
              help='Directory of cropped motion-corrected average MRCs.')
@click.option('--frames-dir',    default='cropped/frames',   show_default=True,
              help='Directory of cropped per-exposure frame MRC stacks.')
@click.option('--output-dir',    default='blended',          show_default=True,
              help='Root output directory.')
@click.option('--processing-dir',default='processing',       show_default=True,
              help='Directory for intermediate files.')
@click.option('--blend-size',    default=11664, show_default=True,
              help='Output image edge length in pixels after clip resize.')
@click.option('--blend-frames/--no-blend-frames', default=True, show_default=True,
              help='Also blend per-frame stacks.')
@click.option('--num-frames',    default=4, show_default=True,
              help='Number of frames per exposure (used with --blend-frames).')
@click.option('--normalize-averages-to-center/--no-normalize-averages-to-center',
              default=False, show_default=True,
              help=('Linearly rescale each off-center average tile so its mean and '
                    'standard deviation match the center tile before blending.'))
@click.option('--normalize-frames-to-center/--no-normalize-frames-to-center',
              default=False, show_default=True,
              help=('Linearly rescale each off-center frame tile so its mean and '
                    'standard deviation match the center tile before blending. '
                    'Only applies when --blend-frames is set.'))
@click.option('--ts', 'ts_filter', default=None, multiple=True,
              help='Process only these tilt-series names (repeatable). Defaults to all.')
@click.option('--log-dir', default=None, show_default=True,
              help=('Directory for per-IMOD-command log files '
                    '({ts}_{tilt}_{command}.log). Defaults to '
                    '<processing-dir>/log.'))
@click.option('--sh-files-dir', default=None, show_default=True,
              help=('Directory for per-tilt-series shell scripts '
                    '({ts}.sh). Defaults to <processing-dir>/sh_files.'))
@click.option('--snap-shifts-to-grid/--no-snap-shifts-to-grid',
              default=True, show_default=True,
              help=('Snap PixelShiftFromCenter values to a uniform grid '
                    'before writing the .plin file. blendmont requires '
                    'uniform spacing; SerialEM mdocs can be 1–2 px off.'))
@click.option('--blend-method', type=click.Choice(list(BLEND_METHODS)),
              default='blendmont', show_default=True,
              help=('blendmont: IMOD newstack + blendmont + clip. maskedcc: '
                    'refine tile positions by masked cross-correlation and '
                    'IRLS, then composite in Python (no IMOD). ecd: blendmont '
                    'from the .ecd files of a maskedcc run with export_imod '
                    '(e.g. after fixing edges in Midas).'))
def main(mdoc_dir, averages_dir, frames_dir, output_dir, processing_dir,
         blend_size, blend_frames, num_frames,
         normalize_averages_to_center, normalize_frames_to_center, ts_filter,
         log_dir, sh_files_dir, snap_shifts_to_grid, blend_method):
    """Blend 3×3 montage tile images into a single giant tilt-series."""
    out_avg      = os.path.join(output_dir, 'averages')
    out_frm      = os.path.join(output_dir, 'frames')
    out_avg_mdoc = os.path.join(out_avg, 'mdocs')
    out_frm_mdoc = os.path.join(out_frm, 'mdocs')
    proc_avg     = os.path.join(processing_dir, 'blending_averages')
    proc_frm     = os.path.join(processing_dir, 'blending_frames')

    for d in [out_avg, out_avg_mdoc, proc_avg]:
        os.makedirs(d, exist_ok=True)
    if blend_frames:
        for d in [out_frm, out_frm_mdoc, proc_frm]:
            os.makedirs(d, exist_ok=True)

    ts_list = discover_tilt_series(mdoc_dir)
    if not ts_list:
        print(f"No tilt-series found in '{mdoc_dir}'. Exiting.")
        sys.exit(1)

    if ts_filter:
        ts_list = [ts for ts in ts_list if ts in ts_filter]
        if not ts_list:
            print("No tilt-series matched the --ts filter. Exiting.")
            sys.exit(1)

    print(f"Found {len(ts_list)} tilt-series to process.")

    for i, ts in enumerate(ts_list):
        print(f"\n[{i + 1}/{len(ts_list)}] {ts}")
        process_tilt_series(
            ts=ts,
            mdoc_dir=mdoc_dir,
            cropped_averages_dir=averages_dir,
            cropped_frames_dir=frames_dir,
            processing_averages_dir=proc_avg,
            processing_frames_dir=proc_frm,
            output_averages_dir=out_avg,
            output_frames_dir=out_frm,
            output_averages_mdoc_dir=out_avg_mdoc,
            output_frames_mdoc_dir=out_frm_mdoc,
            blend_size=blend_size,
            blend_frames=blend_frames,
            num_frames=num_frames,
            normalize_averages_to_center=normalize_averages_to_center,
            normalize_frames_to_center=normalize_frames_to_center,
            sh_files_dir=sh_files_dir,
            log_dir=log_dir,
            snap_shifts_to_grid=snap_shifts_to_grid,
            blend_method=blend_method,
        )

    print("\nDone.")


if __name__ == '__main__':
    main()
