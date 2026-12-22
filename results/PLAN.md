# wsm-v3-bridge: plan and kill numbers, written 22.12.2026 before any result
Task numbers (given before start, not changed later):
- A. All 3 stores (PHerc0358, PHerc1447, PHerc0125) pass villa's own winding_inference loader with verify on; a default spiral fit starts on 3 of 3 (today 0 of 3).
- B. Public human winding pairs of PHercParis4: v3 store right on >= 97 % of adjacent pairs AND not worse than the published store on the same pairs. KILL below 93 %.
- C. v3 store added to the team's public PHerc0332 recipe, window z 1600-4700, two seeds each arm. A gain counts only if above their stated noise, 0.8 points. No gain = said plainly.
- First: read the checkpoint's training list. Paris 4 or 0332 in it => result labelled in-sample.
- Spend cap: 40 dollars AWS credit. Nothing leaves the machine.
Sample for B: ALL public human winding pairs of PHercParis4 that fall inside the area both stores cover (area fixed from geometry and cost before scoring; written below before running).

## Findings before any run (22.12, 09:40 UTC)
- Checkpoint winding_surface_model_v3.pt (sha256 f4a8747c...): step 29000, 126 validation cubes. It holds NO list of scrolls, only paths on the
  team's disk (window_index_192_v9_highz_cert.json, pseudo_sheets_v14_224, hfiber caches). Paris 4 and 0332 can therefore not be ruled out:
  every result on them is labelled "in-sample cannot be excluded". villa's split code trains on z < 2/3 of the height and validates above it
  (certify_wrap_ids.compute_z_cut), so pairs above z = 12630 on Paris 4 are reported apart as "outside the training heights by villa's code".
- The published Paris 4 store is also in-sample (its model was trained on Paris 4 and its rays are seeded on a fit that used these pairs).

## B, fixed before any score
Pairs: relative_windings.json from dl.ash2txt (spiral_datasets/PHercParis4): 254 collections with >= 2 points, 1,919 pairs of neighbouring
points, all exactly one winding apart (the 54 pairs of abs_winding.json are reported apart). z 6528-17253, frame 9.6 um.
Store under test: v3 run with villa's own infer_volume.py, default settings, level 2 of 20260411134726-2.400um, whole cross-section, z 6300-17500.
Two exports of the same v3 field: (1) "same rays": the published store's own ray origins and directions; (2) "own rays": the exporter's default seeds.
Scoring of one pair (A, B) on one store: rays whose line passes within 24 voxels of both points, with both projections inside the ray's crossing
span; take the ray with the smallest larger-of-the-two distance. Level at a point = linear interpolation between the ray's crossings.
Outward sign by villa's ray_orientation with the public umbilicus. Predicted difference d; right if round(d) == human difference (sign included).
Pairs with no such ray in a store are "not covered" for it. Headline: export (1), pairs covered by both stores, v3 share right >= 97 % and
>= published share. KILL if v3 share < 93 %. Also given: export (2), share over ALL pairs with not-covered counted as wrong, held-out heights,
95 % interval by resampling collections. Exporter settings may be chosen only on synthetic data or on scrolls other than Paris 4.

## C, fixed before any score
FR20 settings as published (villa 0bddf2757, store wc21), z 1600-4700, seeds 1 and 2, both arms on the same machine type.
Arm W changes only: input_use_winding_inference true, dense_spacing_mode winding_model, loss_weight_dense_spacing 12 (villa defaults for this input).
Steps: 10,000 (stage Va). Main score f025 from the team's frozen scorer; also f05, held patches, held fibre off. Gain counts only if the mean over
seeds is above +0.8 points of f025; loss below -0.8.

## Notes during the work
- 09:50 UTC, seen on PHerc0358 only (no Paris 4 result yet): villa's own stitched phase (fields.zarr/phase) is badly synchronized between tiles
  (median edge residual 0.48 windings, circular concentration 0.14 against 0.78 inside a tile). The exporter therefore reads the tile phases
  (infer_volume --keep-scratch) and links neighbouring tiles along each ray. The export from the stitched field is kept as a second row.
- Published store alone, scored with the frozen rule: 1498/1588 = 94.3 % right on covered pairs (log/pairs_published_only.txt). The 97 % bar stays.
- 10:31 UTC, C: both arms read the links already written into the team's store (object_store_refresh_links false). Recomputing them would take
  over an hour per fit on one core; the store's README says its links are the ones of the published fits. Same for both arms.

## B result, headline export (12:20 UTC, scored once with the frozen rule; log/pairs_samerays.txt)
v3, same rays: 1461/1542 = 94.75 % right (95 % 93.5-95.9); published store on the same 1,542 pairs: 1459/1542 = 94.62 %. Difference +0.13 points
(95 % -1.2 to +1.4). Not killed (>= 93 %), not worse than the published store, but the 97 % bar is MISSED. Above the training heights: 96.3 against
95.3 % (597 pairs). Everything after this line is analysis after the fact and may not change the headline.

## C result (15:35 UTC, the team's frozen scorer, window z 1600-4700, 10,000 steps)
f025: without store 55.28 / 54.68, with store 55.37 / 55.31, mean +0.36 points. Below the 0.8 we required: NO GAIN counted, no loss either.
f05 84.91 / 84.59 against 84.98 / 85.20. Held fibre off (lower is better) 22.90 / 22.78 against 20.98 / 22.54.
Seed 2 with the store was run twice: a memory-hungry job of ours killed the first run near its end, and its folder was deleted without being scored.

## C2, written 16:40 UTC before running it
Found in the logs of C: the team's shell in the PHerc0332 store has a row only about every 40 voxels (polar table 2.5 % occupied), so the fit ignored
every winding pair away from those rows. C therefore tested only part of the store. C2 repeats arm W, seeds 1 and 2, with one more setting:
shell_min_confidence 0 (the shell pull itself is off in FR20, so this only lets the pairs in). Compared with the same B runs. Same rule: a gain counts only
above +0.8 points of mean f025. Both C and C2 are reported. Check that the number of tracks loaded equals B's, otherwise say so.

## C2 result (18:30 UTC)
f025 55.53 / 55.23 with the store and all its pairs, against 55.28 / 54.68 without: mean +0.40. Again below 0.8: NO GAIN counted.
Held fibre off 21.25 / 21.70 against 22.90 / 22.78 (mean -1.37). Tracks loaded: 555,373 in all runs. The held-back patches were not run for C2.
AWS credit used: 25.85 dollars for the machines. All machines stopped.
