# sqap-montage

**Square Aperture Montage** — an IMOD wrapper that stitches the 9 tilt-series tiles
collected by SerialEM's square-aperture montage acquisition mode into one large
tilt-series ready for downstream processing (e.g. AreTomo, CTFFIND, Relion).

SerialEM collects a 3 × 3 grid of overlapping tiles, each as a separate
motion-corrected stack. This pipeline:

1. **crop** — detects and removes the dark border outside the illuminated square aperture on each tile image
2. **blend** — calls IMOD `newstack` + `blendmont` + `clip resize` to stitch all 9 tiles per tilt angle into one large image
3. **fill** — fills the blending-seam artefacts with local texture using GPU-accelerated inpainting
4. **make-mdoc** — assembles a single `.mrc.mdoc` metadata file for the blended tilt-series, suitable for AreTomo or other downstream tools

---

## Requirements

| Dependency | Notes |
|---|---|
| [IMOD](https://bio3d.colorado.edu/imod/) | `newstack`, `blendmont`, `clip` must be on `$PATH` |
| Python ≥ 3.9 | via conda-forge or system Python |
| PyTorch (optional) | required only for the `fill` step |

---

## Installation

### Recommended: conda / micromamba (conda-forge)

```bash
# clone the repo
git clone https://github.com/hamid13r/sqap-montage.git
cd sqap-montage

# create the environment (installs all Python dependencies from conda-forge)
micromamba env create -f environment.yml
# or: conda env create -f environment.yml

micromamba activate sqap-montage
# or: conda activate sqap-montage

# install the package itself in editable mode
pip install -e .
```

For GPU support (PyTorch + cc3d for the `fill` step):

```bash
micromamba env create -f environment-gpu.yml
micromamba activate sqap-montage-gpu
pip install -e ".[gpu]"
```

### Pip only

```bash
pip install -e .
```

---

## Usage

All steps are driven by a single config file. Generate a template:

```bash
python sqap_montage.py write-config pipeline.yaml
```

Edit `pipeline.yaml` — at minimum set `data_dir` to your data directory and
`dose_per_tilt` in the `make_mdoc` section — then run each step:

```bash
python sqap_montage.py crop      --config pipeline.yaml
python sqap_montage.py blend     --config pipeline.yaml
python sqap_montage.py fill      --config pipeline.yaml   # requires PyTorch
python sqap_montage.py make-mdoc --config pipeline.yaml
```

If installed via `pip install -e .` the `sqap-montage` command is also available:

```bash
sqap-montage crop      --config pipeline.yaml
sqap-montage blend     --config pipeline.yaml
sqap-montage fill      --config pipeline.yaml
sqap-montage make-mdoc --config pipeline.yaml
```

### Alternative blend method: masked cross-correlation (`method: maskedcc`)

Setting `blend.method: maskedcc` replaces `newstack` + `blendmont` + `clip`
with a pure-Python stitcher modelled on
[StitchTomo](https://github.com/HamishGBrown/StitchTomo):

1. each tile gets a beam mask (threshold relative to the tile median, eroded by `fringe_px`);
2. every overlapping pair of tiles is registered by masked normalized
   cross-correlation (Padfield 2012), coarse at `cc_binning` and then refined at full resolution;
3. the pairwise displacements are reconciled into one set of tile positions by
   iteratively reweighted least squares (Tukey loss by default), so a pair that
   correlated on noise is rejected instead of distorting the montage;
4. tiles are composited at the refined positions (`composite: nearest` takes
   each pixel from the closest tile; `feather` cross-fades).

Positions are measured once on the averages and reused for every frame. A JSON
report per tilt (`processing/blending_averages/{ts}_{tilt}_maskedcc.json`) lists
every measurement, its IRLS weight and the nominal vs refined positions. IMOD is
still used for the preview stacks. Options are in the `blend.maskedcc` section
of the config.

**Tile centres.** The `crop` step writes a `<stem>.crop.json` record next to
every cropped average and frame stack, giving where the original camera frame's
centre (the reference point of `PixelShiftFromCenter`) lies in the crop.
maskedcc uses it to place tiles; for images cropped elsewhere it falls back to
`size / 2` and prints a warning.

**Series prior (opt-in).** With `prior: series_median`, maskedcc first measures
every tilt, takes each tile pair's typical displacement over the series, and
then re-measures, gates and constrains every tilt against it, which helps where
a single tilt's measurements are unreliable. Pair it with
`max_threshold_px: 20`. The prior is written to
`processing/blending_averages/{ts}_maskedcc_prior.json`.

**Tile corrections (opt-in).** These are two corrections applied before
stitching. They are adapted from the round-beam method of Peck et al. 2022
([PMC10081539](https://pmc.ncbi.nlm.nih.gov/articles/PMC10081539/), §3.3) to
square-aperture tiles, and implemented in
`square_aperture_montage/tile_corrections.py`.

- `fringe_detect: true` measures the Fresnel-fringe band at each aperture
  edge instead of trimming a fixed `fringe_px`.
  1. Each tile is band-passed with a difference of Gaussians (`fringe_dog_nm`,
     2 and 6 nm as in the paper; the pixel size comes from the mdoc's
     `PixelSpacing`, or set `pixel_size_A`).
  2. The band-passed tile is averaged along each edge.
  3. The beam mask is cut where the fringe envelope has fallen to
     `fringe_fraction` (0.2) of its peak and stays below it.

  The cut follows defocus and specimen, which a fixed trim cannot. The cut
  pixels are left out of cross-correlation and compositing; they are not
  changed. Where no clear fringe is found, the edge falls back to `fringe_px`.
- `flatfield: true` corrects the drop in intensity from the centre of each
  tile to its edge (about 15 % in the paper), which otherwise darkens the
  overlaps. The paper models it as radial (circular contours). Behind a
  square aperture the falloff has square contours, so here intensity is
  modelled as a function of the square distance `d = max(|x − cx|, |y − cy|)`
  from each tile's illumination centre (from the crop record, else the mask
  centroid).
  1. At each tilt, every tile's mean intensity is profiled against `d`.
  2. Each tile's scale is set from its centre, then refined against the
     merged profile over all `d`.
  3. The scaled profiles are merged with a pixel-weighted median, then
     median-filtered and normalised to 1 at the centre.
  4. The resulting 2-D gain map `g(d(x, y))` is divided out of the averages
     and frames alike.

  The centre tile's map is written to `{ts}_{tilt}_flatfield.mrc` (binned 4×),
  so you can check its shape in 3dmod. The report also gives an
  *anisotropy*: how far the profiles along the edge midpoints and along the
  diagonals depart from square contours. Rounder corners show up on the
  diagonals. A warning is printed above `flatfield_anisotropy_warn` (3 %).

  The profile is estimated from one tilt's tiles, so on a high-contrast
  specimen some specimen structure can leak into it (a few %), and into the
  anisotropy. Raise `flatfield_medfilt_px` for a smoother profile.

**Overlap intensity matching (opt-in).** `overlap_intensity: 1` or `2` is a
port of blendmont's `-intensity 1|2` (from IMOD's
`flib/blend/solvescaling.f90`). It runs once the tile positions are refined,
so it compares the tiles exactly where they overlap.

1. Each side-by-side overlap is sampled in boxes lying inside both tiles' beam
   masks (about 2000 in all, at least 10 per overlap).
2. For each overlap, the mean relative difference between the two tiles is
   measured. When some overlap differs by more than 20 %, the log of the mean
   ratio is used instead.
3. Mode 1 solves these by least squares for one scale per tile, normalised so
   that the scales average to 1.
4. Mode 2 first fits a planar gradient (an intensity tilt across each tile)
   that is shared by all tiles, from the summed X- and Y-overlap
   differences. It then solves the scales and re-estimates the gradient once.
5. Every tile, average and frames alike, becomes
   `I · s / (1 + gx·(x − cx) + gy·(y − cy))` (above blendmont's intensity base,
   0 for positive data). The correction is clipped to
   `[1/x, x]` with `overlap_intensity_max_correction` (1.5).

The `.sh` log reports the scales, the gradient in % across a tile, and the
mean and maximum overlap difference before and after. The full fit is under
`tile_corrections.overlap_intensity` in the report.

- **The ambiguity IMOD warns about.** A brightness change that runs steadily
  across the whole montage gives the same overlap differences as a gradient
  within each tile. Mode 2 treats it as the gradient; mode 1 treats it as a
  trend in the scales.
- **The `normalize_*_to_center` flags.** When this option is on, they are
  ignored, because it replaces them.
- **With `flatfield`.** The two combine: the flat-field removes the falloff
  from the centre of each tile to its edges, and this removes what remains
  between tiles and across them.

Per tile and edge, each tilt's `{ts}_{tilt}_maskedcc.json` records the fringe
cuts and whether each was detected or fell back, under `tile_corrections`. It
also records the flat-field profile, its map and the anisotropy, and the
`.sh` log gets a one-line summary per tilt.

With `export_imod`, the piece stack carries the flat-field and
overlap-intensity corrections, and `{ts}_{tilt}_blended_tile_corrections.json`
lets `method: ecd` apply the same corrections to the frames.
`ecd_assembler: maskedcc` refits the overlap intensity only if Midas edits
moved a tile. blendmont's own `-intensity 2` (in the default
`imod_blend_flags`) then has almost nothing left to correct. blendmont takes no masks, so with
`ecd_assembler: blendmont` the fringe cuts affect only the maskedcc
registration and not the blend; `ecd_assembler: maskedcc` uses them for
both.

### Reviewing maskedcc positions in Midas, then blending with blendmont (`method: ecd`)

1. Run blend with `method: maskedcc` and `maskedcc.export_imod: true`. For
   every tilt this also writes, in `processing/blending_averages/`:
   - an IMOD montage: `{ts}_{tilt}_blended_pieces.st` (the piece stack),
     `.pl` (the snapped mdoc shifts) and `.ecd` (edge displacements that
     reproduce the refined positions);
   - an untouched copy of the `.ecd`, as `.ecd.maskedcc`.

   It also writes `processing/sh_files/{ts}_midas.sh`, with one `midas` command
   per tilt. IMOD reads all pieces from one stack, so every piece must be the
   same size. Tiles of different sizes are therefore cut to the smallest size
   around their centres (`imod_tile_size: crop`), or padded to the largest
   (`pad`).
2. Open a tilt from that script, fix any edges, and save. Midas overwrites the
   `.ecd`, but the original stays in `.ecd.maskedcc`. If you rerun the export
   later, an `.ecd` you edited is kept as `.ecd.edited.<timestamp>`.
3. Rerun blend with `method: ecd`:
   - each average is blended with `blendmont -readxcorr`, so its positions come
     from the `.ecd`;
   - each frame is cut with the same windows as its average and blended with
     the average's `.ecd` and edge functions (`-readxcorr -oldedge`), so every
     frame has the same geometry.

   The blendmont flags are set in `maskedcc.imod_blend_flags`.

   To rebuild with the maskedcc compositor instead, set
   `maskedcc.ecd_assembler: maskedcc`. Tile positions are then solved from the
   `.ecd` and the original full-size tiles are composited as with
   `method: maskedcc`, with no IMOD. Each tilt's
   `{ts}_{tilt}_ecd_composite.json` shows how far each tile moved from the
   maskedcc fit, and the loop-closure residuals your edits left.

   Either way, outputs replace the earlier ones at the usual paths, so copy
   those aside first if you want to compare them.

---

## Step-by-step walk-through
For a detailed walk-through of the pipeline, see [walk-through.md](walkthrough/walk-through.md).

## License

MIT — see `pyproject.toml`.
