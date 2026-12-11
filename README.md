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
