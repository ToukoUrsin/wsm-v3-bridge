# wsm-v3-bridge

**A spiral fit in its default mode needs a `winding_inference` store. The team has published one, for PHercParis4, and villa's own route to a new one
needs a finished fit first. This turns the team's newest winding model, `winding_surface_model_v3`, straight into such a store, without a fit. It comes with
ready-to-fit packs for PHerc0358, PHerc1447 and PHerc0125.**

**Fitting PHercParis4 with the winding store? Look at `"shell_min_confidence": 0`. With the published shell, villa's default ignores about 80 % of
the winding pairs, and the log on screen does not show it ([details](#the-default-fit-ignores-most-winding-pairs)).**

![Slice of PHerc0358 with the exported sheet passages, and the check on human pairs](docs/figure.png)

Built with AI agents (Claude Code), which wrote and ran everything here. The numbers come from the logs in `results/`. The pass marks were
written down before the runs (`results/PLAN.md`), including the one it missed.

## Fit one of the three scrolls (5 minutes once villa is built, plus the download)

1. Set up villa's `spiral-fitting` at main adbc99aab or later, on Ubuntu 24.04 or newer: `bash volume-cartographer/scripts/install_build_deps.sh minimal-build`, then `uv sync` in
   `spiral-fitting`. It compiles C++ code; with 4 compile jobs at once 12 GB of memory was not enough.
2. Unpack `PHerc0358.tar.zst` (or 1447, 0125) from this repository's release. A pack holds the store, the outer shell, the umbilicus and the input manifest.
3. Fetch the public normals, then start villa's default fit:

```sh
bash tools/fetch_lasagna.sh PHerc0358 /path/to/PHerc0358    # 12 GB (PHerc1447: 18 GB), needs rclone
cd /path/to/villa/spiral-fitting      # your villa checkout, not the villa/ folder of this repository
FIT_SPIRAL_CONFIG_OVERRIDES='{"z_begin":6000,"z_end":7000}' .venv/bin/python fit_spiral.py \
  --inputs /path/to/PHerc0358/spiral-inputs.json --object-store /path/to/PHerc0358/scroll.vcobj
```

The first start compiles GPU kernels and stays at 0 iterations for 4 to 8 minutes; later starts take seconds. The default is 30,000 steps (27 minutes on an L40S).
For a short look add `"optimizer_num_training_steps":400` to the overrides. Results go to `out/` in `spiral-fitting`. villa sizes its winding meshes by your patches and
points, so a fit on a pack alone writes a checkpoint and no meshes. This turns the checkpoint into one flattened surface:

```sh
.venv/bin/python flatten_spiral_checkpoint.py out/.../checkpoint_fitted.ckpt surface.tifxyz \
  --umbilicus /path/to/PHerc0358/umbilicus.json --voxel-size-um 9.362
```

Add your own patches, fibres and winding points to `scroll.vcobj` with villa's ingest tools. A pack alone gives the fit density and relative
windings, not a finished unwrapping. `shell_outer_winding_idx` stays at villa's default of 130: set it to your scroll's count.

## Make a store for another scroll

Copy `villa/` over a villa checkout and set up its `vesuvius` environment. `nvcc` (CUDA toolkit; 13.0 worked) must be on PATH during `uv sync`: without it villa builds its reader
without CUDA, and the inference stops with "CUDA transform is unavailable". If that happened, repeat the sync with `--reinstall-package vc-reader`.

```sh
cp -r villa/. /path/to/villa/
cd /path/to/villa/vesuvius
uv sync --extra models --extra tests
. .venv/bin/activate; export PYTHONPATH=/path/to/villa/dinovol
python -m pytest -q src/vesuvius/neural_tracing/winding_models/atlas_surface/test_export_spiral_supervision.py   # 10 synthetic cases
```

Then, with the [model](https://huggingface.co/scrollprize/winding_surface_model_v3) and an umbilicus of the scroll:

```sh
M=vesuvius.neural_tracing.winding_models.atlas_surface
python -m $M.infer_phase_tiles --volume s3://vesuvius-challenge-open-data/.../scan.zarr --volume-scale 0 \
    --ckpt winding_surface_model_v3.pt --out OUT --gpus 0,1,2,3
python -m $M.export_spiral_supervision OUT PACK/winding_inference --umbilicus-json umbilicus.json
python -m $M.winding_sense OUT umbilicus.json      # does the spiral turn CW or ACW?

# shell, object store and manifest; run it in this repository with the Python of spiral-fitting
/path/to/villa/spiral-fitting/.venv/bin/python tools/make_fit_pack.py PACK --name PHerc0358 --sense ACW \
    --volume s3://vesuvius-challenge-open-data/.../scan.zarr --volume-uuid 20250821151737 --voxel-size-um 9.362 \
    --umbilicus umbilicus.json --lasagna-url https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/.../PHerc0358.lasagna.json
```

The manifest expects the Lasagna files in `PACK/lasagna/`.

Use a pyramid level near 9 um, and fit at that level (`fit_volume_level`). An A10G does about 3.1 tiles a second: 6 GPU hours for PHerc0358, 10 for PHerc1447, 9 for PHerc0125.
A stopped run continues where it was. `--part K/N` splits the tiles over machines: copy the parts into one folder, then run the command once more without `--part`, which writes the
tile signs the exporter needs. `--gpus` lists the cards you have (`--gpus 0` for one). `winding_sense` needs a tall part of the scan: on 650 slices of PHerc0358 no loop could vote.

## What was measured

**Is it right?** PHercParis4 has public human pairs of points exactly one winding apart. Each store is asked for the winding step between the
two points of a pair (`tools/score_pairs.py`). Intervals come from resampling the 254 annotation groups.

| test on the same pairs | pairs | published store | v3 store | difference (95 %) |
|---|---|---|---|---|
| v3 read along the published store's own rays | 1,542 | 94.6 % | 94.7 % | +0.1 (-1.2 to +1.4) |
| v3 on its own rays, no fit needed | 1,297 | 94.9 % | 94.4 % | -0.5 (-2.2 to +1.3) |

So the two are level on these pairs. **We had asked for 97 % and neither store reaches it.** On its own rays v3 covers 1,501 of the 1,919 pairs, the published
store 1,588. On 28 of the 30 pairs that both get wrong, both models give the same other answer. Paris 4 may well be in v3's training data: the checkpoint names no
scrolls, so treat this as an in-sample test. On pairs above the heights that villa's code trains on, v3 has 96.3 % against 95.3 % (597 pairs).

**Where the two models differ: the outer windings of PHercParis4.** The human pairs are mostly from the inner part. On 185,749 of the same rays, v3 counts
1 to 5 % fewer sheets than the published store up to 1,200 voxels from the umbilicus, but 16 % more from 1,600 to 2,000 and 25 to 27 % more beyond that (41 % of these rays start beyond
1,600). We cannot say which is right:

| check in the outer part | published store | v3 store |
|---|---|---|
| human pairs beyond 1,600 voxels, same rays (274) | 90.5 % | 92.3 % |
| neighbouring turns of the team's wraps w059-063 (z 9000 to 10500) | 95.4 % | 97.2 % |
| w085-088 | 94.1 % | 84.0 % |
| w095-097 | 92.9 % | 76.8 % |
| w101-103 | 95.4 % | 73.2 % |
| w110-112 | 93.4 % | 55.2 % |

The wraps come from a fit of the team, and the published model was trained on this scroll, so they may favour it. Only passages where both turns lie within 0.15 windings of
an exported sheet are counted; over all passages the shares are lower for both. Against the wraps v3 mostly counts too many, on w101-103 too few. **Compare the winding
count before you trust the outer part of a v3 store.**

**Do the packs sit on the papyrus?** Yes. Where a ray meets a recto patch of ATLAS-15k, the nearest exported passage is 0.34 to 0.40 voxels away (median, 34,136 hits on
294 patches of the three scrolls; chance would give about 3). v3 may have been trained on these patches. **Do they count right?** Only PHerc1447 has published wraps to test: w058,
w060 and w062 are two windings apart. v3 counts two on 75.9 % of 30,027 passages, and on 92.3 % of the 7,586 where both wraps lie within 0.15 windings of an exported sheet
(sheets are 14 voxels apart there, so a wrap that is 3 voxels off can flip the count). For PHerc0358 and PHerc0125 the count is not tested. Logs: `results/independent_check/`.

**Does a default fit start?** Without a store villa refuses, unless you switch to `dense_spacing_mode: "grad_mag"`. With the packs it starts on 3 of 3 scrolls. All stores pass villa's loader with checksums on.

| scroll | rays | sheet passages | fit window | winding losses, step 0 to 200 (relative, density) |
|---|---|---|---|---|
| PHerc0358 | 543,145 | 5,523,705 | z 6000 to 7000 | 13.1, 1.6 to 8.2, 1.2 |
| PHerc1447 | 513,987 | 6,834,454 | z 12000 to 13000 | 12.4, 1.3 to 5.8, 1.0 |
| PHerc0125 | 723,732 | 6,866,122 | z 10000 to 11000 | 11.8, 1.4 to 6.4, 1.3 |

These were 400-step starts. We then followed the steps at the top of this page for PHerc1447 with nothing but its pack: after 7,600 steps the relative
winding loss was down from 12.4 to 0.7. We did not judge the resulting surfaces.

![Slices of PHerc1447 and PHerc0125 with the exported sheet passages](docs/more_scrolls.png)

**Does it improve a good fit?** Not measurably. We added a v3 store to the team's PHerc0332 recipe (FR20, z 1600 to 4700, 10,000 steps, seeds 1 / 2) and used the
team's own scorer. The first run used only a third of the pairs (see the next section), so we ran it again with all of them:

| | without store | with store, default | with store, all pairs | mean change (default, all pairs) |
|---|---|---|---|---|
| slice-line points within a quarter winding (f025) | 55.28 / 54.68 | 55.37 / 55.31 | 55.53 / 55.23 | +0.36, +0.40 |
| within half a winding (f05) | 84.91 / 84.59 | 84.98 / 85.20 | 85.13 / 85.18 | +0.34, +0.41 |
| held-back fibres on the wrong winding (lower is better) | 22.90 / 22.78 | 20.98 / 22.54 | 21.25 / 21.70 | -1.08, -1.37 |

The team puts seed noise in such a window at about 0.8 points of f025, so this is **no gain and no loss**. We cannot rule PHerc0332 out of v3's training data either. That recipe already has 89,622 patches in the window,
and hand-traced fibres. We have not tested what a store adds on a scroll with few annotations.

## The default fit ignores most winding pairs

The fit uses a winding pair only where it trusts the outer shell, and it trusts the shell only close to a shell row. villa's published shells have a row about
every 20 voxels. So most pairs are dropped. The log on screen does not show it; villa records the share only for wandb or `FIT_SPIRAL_METRICS_HISTORY`
(`dense_spacing_winding_model_relative_valid_fraction`; it also leaves out pairs that reach beyond the z window, so our PHerc0358 pack shows 92 % there). Measured with the fit's own code at main adbc99aab (`tools/check_shell_gate.py`):

| shell and store | relative pairs used, default | with `shell_min_confidence` 0 |
|---|---|---|
| PHercParis4, both published by the team, z 4000 to 17000 | 19.5 % | 99.3 % |
| PHerc0332, the team's shell and our store, z 1600 to 4700 | 33.2 % | 99.3 % |
| our three packs (a shell row every 4 voxels) | 99.8 to 99.9 % | 99.8 % |

The setting also lets the pull toward the shell act between its rows. We tried it in the PHerc0332 fits above, where that pull is off, and have not run a PHercParis4 fit with it.
A shell with a row every 4 voxels, as in our packs, avoids the question.

With rows 16 voxels apart on PHerc0358, no pair at all was used and both winding losses were 0. The cause was first described by skuzbucket1 in villa PR #2021,
for the shell loss; a bot closed that PR for inactivity.

## Things worth knowing

- **Read the tiles, not `fields.zarr/phase`.** Inside a tile the v3 phase sits on the sheets. The stitched volume does not: on one Paris 4 slab the
  median disagreement left between neighbouring tiles is 0.25 windings. The same rays read from the stitched phase score 91.1 % against 93.2 % from the tiles
  (325 pairs). The exporter therefore joins tiles along each ray by a whole number of windings, and ends the ray where they disagree.
- **The spiral's sense can be read from v3.** `winding_sense.py` follows the phase around the umbilicus and votes. It agrees with the known sense on all four
  scrolls that have one: PHercParis4 CW 195 to 25, PHerc0332 ACW 210 to 12, PHerc1447 ACW 79 to 23, PHerc0358 ACW 14 to 3.
  The catalog does not state PHerc0125's: it votes CW, 26 to 8, and the pack uses that. Check it by eye.
- **Do not trust the automatic umbilicus on crushed scrolls.** `infer_phase_tiles` writes villa's own estimate. Its median distance from the hand-made axis is
  25 voxels on PHerc0332, 58 on PHercParis4, 110 on PHerc0358 and 994 on PHerc1447. The packs use hand-made axes.
- **Memory.** Stage 2 of `infer_volume.py` with 16 processes used up a 186 GB machine on Paris 4. `infer_phase_tiles` solves the tile signs on coarse cells instead
  (98.4 % the same signs on PHerc0332) and needs no stage 2.

## Limits

- Rays end in torn or unclear places, so coverage there is thin. Nothing is filled in.
- The outer shell is the edge of the masked scan, not a traced surface.
- Rays seen edge-on from the umbilicus, or whose direction contradicts the tile signs, are left out, because the fit could not tell which way they point. That is 32 % of the rays with
  two or more passages on PHerc0358, 36 % on PHerc0125 and 60 % on PHerc1447, which is crushed.

## Related work

Two other repositories read v3 and write rays for the spiral fit: [vesuvius-windsync](https://github.com/mevlanayalcin/vesuvius-windsync) (4.1.0, parts of PHerc0800, PHerc0139 and PHerc0332, with
a winding-field solver on top) and [HoloLock](https://github.com/HassamGani/hololock) (crops, with a surface tracer). Windsync finds v3 alone worse than the team's older-model
store on PHerc0332. Different here: whole scans, villa's own store format and loader, an outer shell and manifest that start a fit, and the check against the PHercParis4 store.

## Files

`villa/` four files for villa (three modules and their tests, 10 synthetic cases with known windings) · `tools/` pack, download, scoring · `results/` plan, logs,
per-pair answers · `THIRD_PARTY.md` sources and licences. Code: MIT. Packs: derived from the open scans, CC BY-NC 4.0.
