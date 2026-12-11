"""
imod_export.py — hand maskedcc tile positions to IMOD (Midas / blendmont).

Midas and blendmont read a montage as ONE image stack (one section per piece,
so every piece has the stack's single NX × NY) plus a piece list of integer
piece-corner coordinates on a regular grid. Displacements of the real pieces
from that grid are carried, per overlap edge, by an edge-correlation
displacement (``.ecd``) file, which Midas lets you edit and ``blendmont
-readxcorr`` blends from.

Layout of the ``.ecd`` (as written by blendmont and verified on real files):

* header: number of X edges and number of Y edges, ``(nx-1)·ny`` and
  ``nx·(ny-1)``;
* then one ``dx dy`` line per edge: X edges first (between grid columns
  ``ix`` and ``ix+1``, ``ix`` varying fastest), then Y edges (between rows
  ``iy`` and ``iy+1``, ``iy`` varying fastest);
* value = (upper piece position − lower piece position) − (their piece-list
  difference), i.e. how far the pair really is from the piece-list spacing.

Everything here is plain numpy, so it can be tested without IMOD.

Coordinates: ``(x, y)`` pixels, y = numpy row index = IMOD Y; a position is
where a piece's pixel [0, 0] lies in the montage.
"""

import numpy as np


def tile_grid(pl_xy):
    """Grid index ``(ix, iy)`` of each piece from its piece-list coordinates.

    Returns ``(grid, nx, ny)`` with ``grid[k] = (ix, iy)``.
    """
    pl = np.asarray(pl_xy, dtype=float)[:, :2]
    xs, ys = np.unique(pl[:, 0]), np.unique(pl[:, 1])
    grid = [(int(np.searchsorted(xs, x)), int(np.searchsorted(ys, y)))
            for x, y in pl]
    if len(set(grid)) != len(grid):
        raise ValueError("two pieces share one grid position in the piece list")
    return grid, len(xs), len(ys)


def grid_edges(nx, ny):
    """Every grid edge in ``.ecd`` order: ``[('X'|'Y', lower, upper), ...]``
    with ``lower``/``upper`` as ``(ix, iy)``."""
    xe = [('X', (ix, iy), (ix + 1, iy)) for iy in range(ny) for ix in range(nx - 1)]
    ye = [('Y', (ix, iy), (ix, iy + 1)) for ix in range(nx) for iy in range(ny - 1)]
    return xe + ye


def common_size_windows(shapes_hw, centers_xy, mode='crop'):
    """Windows that bring tiles of different sizes to one piece size.

    ``mode='crop'`` cuts every tile to the smallest height and width;
    ``'pad'`` extends every tile to the largest (out-of-tile pixels filled
    by :func:`extract_window`). Each window is centred on the tile's centre
    (rounded to whole pixels); in crop mode a window that would leave the
    tile is pushed back inside.

    Returns ``((H, W), offsets)`` where ``offsets[k] = (x0, y0)`` is the
    window's corner in tile ``k``'s own pixel coordinates (negative in pad
    mode where it reaches past the tile).
    """
    shapes = np.asarray(shapes_hw, dtype=int)
    centers = np.asarray(centers_xy, dtype=float)
    if mode == 'crop':
        H, W = int(shapes[:, 0].min()), int(shapes[:, 1].min())
    elif mode == 'pad':
        H, W = int(shapes[:, 0].max()), int(shapes[:, 1].max())
    else:
        raise ValueError(f"unknown imod_tile_size {mode!r}; expected 'crop' or 'pad'")
    offsets = []
    for (h, w), (cx, cy) in zip(shapes, centers):
        x0 = int(np.floor(cx - W / 2 + 0.5))
        y0 = int(np.floor(cy - H / 2 + 0.5))
        if mode == 'crop':
            x0 = min(max(x0, 0), w - W)
            y0 = min(max(y0, 0), h - H)
        offsets.append((x0, y0))
    return (H, W), offsets


def extract_window(img, x0, y0, W, H, fill=None):
    """``img[y0:y0+H, x0:x0+W]``, with any part outside ``img`` set to
    ``fill`` (default: the image mean)."""
    h, w = img.shape
    if 0 <= x0 and 0 <= y0 and x0 + W <= w and y0 + H <= h:
        return np.array(img[y0:y0 + H, x0:x0 + W])
    out = np.full((H, W), float(np.mean(img)) if fill is None else fill,
                  dtype=img.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + W, w), min(y0 + H, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def positions_to_ecd(positions_xy, offsets_xy, pl_xy):
    """``.ecd`` displacements that reproduce refined tile positions.

    ``positions_xy`` are the refined positions of each tile's pixel [0, 0]
    (maskedcc convention); ``offsets_xy`` the windows from
    :func:`common_size_windows`, so piece ``k`` sits at ``positions[k] +
    offsets[k]``; ``pl_xy`` the piece list. Grid edges whose pieces are
    missing get ``(0, 0)``.

    Returns ``(values, n_x_edges, n_y_edges, edges)``; ``values`` is an
    ``(n_edges, 2)`` array in ``.ecd`` order and ``edges`` is from
    :func:`grid_edges`.
    """
    piece = np.asarray(positions_xy, float) + np.asarray(offsets_xy, float)
    pl = np.asarray(pl_xy, dtype=float)[:, :2]
    grid, nx, ny = tile_grid(pl)
    at = {g: k for k, g in enumerate(grid)}
    edges = grid_edges(nx, ny)
    values = np.zeros((len(edges), 2))
    for e, (_, lo, up) in enumerate(edges):
        if lo in at and up in at:
            i, j = at[lo], at[up]
            values[e] = (piece[j] - piece[i]) - (pl[j] - pl[i])
    return values, (nx - 1) * ny, nx * (ny - 1), edges


def ecd_to_positions(values, pl_xy, ref=0):
    """Least-squares piece positions from ``.ecd`` displacements (inverse of
    :func:`positions_to_ecd`, for checks): piece ``ref`` is placed at its
    piece-list coordinates."""
    pl = np.asarray(pl_xy, dtype=float)[:, :2]
    grid, nx, ny = tile_grid(pl)
    at = {g: k for k, g in enumerate(grid)}
    rows, rhs = [], []
    for v, (_, lo, up) in zip(np.asarray(values, float), grid_edges(nx, ny)):
        if lo in at and up in at:
            i, j = at[lo], at[up]
            r = np.zeros(len(pl))
            r[j], r[i] = 1, -1
            rows.append(r)
            rhs.append(v + pl[j] - pl[i])
    A, b = np.array(rows), np.array(rhs)
    keep = [k for k in range(len(pl)) if k != ref]
    sol = np.linalg.lstsq(A[:, keep], b - np.outer(A[:, ref], pl[ref]), rcond=None)[0]
    out = np.empty_like(pl)
    out[ref] = pl[ref]
    out[keep] = sol
    return out


def write_ecd(path, values, n_x_edges, n_y_edges):
    """Write an ``.ecd`` in blendmont's own layout."""
    values = np.asarray(values, float).reshape(-1, 2)
    if len(values) != n_x_edges + n_y_edges:
        raise ValueError(f"{len(values)} displacements for "
                         f"{n_x_edges}+{n_y_edges} edges")
    with open(path, 'w') as f:
        f.write(f"{n_x_edges:7d}{n_y_edges:7d}\n")
        for dx, dy in values:
            f.write(f"{dx:9.3f}{dy:10.3f}\n")


def read_ecd(path):
    """``(header, values)`` from an ``.ecd``; ``header`` is the list of
    integers on the first line, ``values`` an ``(n_edges, 2)`` array (the
    first two numbers of each later line)."""
    lines = [ln.split() for ln in open(path) if ln.strip()]
    header = [int(float(v)) for v in lines[0]]
    values = np.array([[float(v) for v in ln[:2]] for ln in lines[1:]],
                      dtype=float).reshape(-1, 2)
    return header, values
