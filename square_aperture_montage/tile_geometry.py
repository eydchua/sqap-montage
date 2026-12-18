"""
tile_geometry.py — Record and recall where each cropped tile came from.

When the ``crop`` step cuts a window out of a camera frame it knows exactly
where the original frame's centre lands in the cropped image. That point is
the reference of SerialEM's ``PixelShiftFromCenter``, so any later step that
places tiles by their mdoc shifts needs it. It is written to a JSON sidecar
next to the cropped MRC::

    cropped/averages/<stem>.mrc
    cropped/averages/<stem>.crop.json     ← this module

and read back by :func:`tile_center`, which falls back to the geometric
centre of the cropped image (``size / 2``) for tiles cropped elsewhere.

Coordinates are continuous pixel positions ``(x, y)`` with ``(0, 0)`` at the
corner of pixel ``[0, 0]`` (x = column, y = row), so the centre of a
``W × H`` image is ``(W/2, H/2)``.
"""

from __future__ import annotations

import json
import os
import warnings

CROP_RECORD_VERSION = 1


def crop_record_path(mrc_path: str) -> str:
    """``<dir>/<stem>.crop.json`` for ``<dir>/<stem>.mrc``."""
    root, _ = os.path.splitext(mrc_path)
    return root + '.crop.json'


def write_crop_record(cropped_path, source_path, source_shape_hw,
                      x_start, x_end, y_start, y_end,
                      illumination_center_xy=None, shifted=None):
    """Write the sidecar for one cropped image and return its path.

    ``source_shape_hw`` is the (height, width) of the uncropped frame and the
    window is ``[y_start:y_end, x_start:x_end]`` of it.
    ``illumination_center_xy`` (source coordinates) is recorded for QC only.
    """
    h, w = (int(v) for v in source_shape_hw[-2:])
    record = {
        'version': CROP_RECORD_VERSION,
        'source': os.path.abspath(source_path),
        'source_shape_hw': [h, w],
        'crop_window': {'x_start': int(x_start), 'x_end': int(x_end),
                        'y_start': int(y_start), 'y_end': int(y_end)},
        'crop_shape_hw': [int(y_end - y_start), int(x_end - x_start)],
        # The true tile centre: where the camera frame's centre (the
        # PixelShiftFromCenter reference) lands in the cropped image.
        'frame_center_in_crop_xy': [w / 2 - x_start, h / 2 - y_start],
        'illumination_center_in_crop_xy': (
            None if illumination_center_xy is None else
            [float(illumination_center_xy[0]) - x_start,
             float(illumination_center_xy[1]) - y_start]),
        'shifted': None if shifted is None else bool(shifted),
    }
    path = crop_record_path(cropped_path)
    with open(path, 'w') as f:
        json.dump(record, f, indent=1)
    return path


def read_crop_record(mrc_path):
    """The sidecar dict for ``mrc_path``, or ``None`` if there is none."""
    path = crop_record_path(mrc_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def tile_center(mrc_path, shape_hw):
    """Centre ``(x, y)`` of a tile in its own pixel coordinates, and its source.

    Returns ``((cx, cy), 'crop_record')`` when a sidecar written at crop time
    exists and its crop size matches ``shape_hw`` (the file's actual shape);
    otherwise ``((w/2, h/2), 'estimated')``. A sidecar whose size disagrees
    with the file (e.g. the MRC was replaced after cropping) is ignored with a
    warning rather than trusted.
    """
    h, w = (int(v) for v in shape_hw[-2:])
    estimated = ((w / 2, h / 2), 'estimated')
    try:
        rec = read_crop_record(mrc_path)
    except (OSError, ValueError) as exc:
        warnings.warn(f"unreadable crop record for {mrc_path}: {exc}; using size/2")
        return estimated
    if rec is None:
        return estimated
    if list(rec.get('crop_shape_hw', [])) != [h, w]:
        warnings.warn(
            f"crop record {crop_record_path(mrc_path)} is for a "
            f"{rec.get('crop_shape_hw')} crop but the file is {[h, w]}; using size/2")
        return estimated
    cx, cy = rec['frame_center_in_crop_xy']
    return (float(cx), float(cy)), 'crop_record'


def illumination_center(mrc_path, shape_hw, mask=None):
    """Centre ``(x, y)`` of a tile's illuminated area, and its source.

    Returns ``((cx, cy), 'crop_record')`` from the sidecar's
    ``illumination_center_in_crop_xy`` (the centre of the lit extent found at
    crop time) when it exists and matches ``shape_hw``; else the centroid of
    ``mask`` with source ``'mask_centroid'``; else ``size/2`` and
    ``'estimated'``. Coordinates are in pixels from the tile's corner, with
    pixel ``i`` spanning ``[i, i+1)``.
    """
    h, w = (int(v) for v in shape_hw[-2:])
    try:
        rec = read_crop_record(mrc_path)
    except (OSError, ValueError):
        rec = None
    if (rec is not None and list(rec.get('crop_shape_hw', [])) == [h, w]
            and rec.get('illumination_center_in_crop_xy') is not None):
        cx, cy = rec['illumination_center_in_crop_xy']
        return (float(cx), float(cy)), 'crop_record'
    if mask is not None:
        import numpy as np
        m = np.asarray(mask, dtype=bool)
        if m.any():
            ys, xs = np.nonzero(m)
            return (float(xs.mean()) + 0.5, float(ys.mean()) + 0.5), 'mask_centroid'
    return (w / 2, h / 2), 'estimated'
