"""Only the per-tile phases of ``infer_volume.py``, for the Spiral supervision export.

``infer_volume.py`` also blends band, Q and phase into full-volume arrays, which the
export does not read.  This entry point runs the same tiles through the same model
function and keeps ``scratch/phase_tiles`` alone, plus one sign per tile.  Tiles
already on disk are skipped, so a stopped run continues where it was.

    python -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_phase_tiles \\
        --volume VOLUME.zarr --volume-scale 0 --ckpt winding_surface_model_v3.pt \\
        --out OUT --gpus 0,1,2,3
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from vc_reader.reader import MemoryCache, create_group, open_zarr
from vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume import (
    _estimate_umbilicus_helmholtz_from_slab_grads,
    _load_phase_tile,
    _probe_coarse_foreground_mask,
    _save_phase_tile,
    build_tile_specs,
    load_atlas_checkpoint,
    predict_tile_batch,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    _solve_z2_from_edges,
)


def _worker(gpu, specs, cfg):
    """Read, infer and save one GPU's share of the tiles."""
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, _ = load_atlas_checkpoint(cfg["ckpt"], device, compile_model=cfg["compile"])
    reader = open_zarr(cfg["volume"], level=cfg["level"], threads=4, connections=16,
                       memory_cache=MemoryCache(cfg["reader_cache_mb"] << 20))
    side, out = cfg["side"], Path(cfg["tiles"])

    def read(spec):
        box = tuple(slice(o, o + n) for o, n in zip(spec.origin_zyx, spec.valid_shape_zyx))
        raw = np.ascontiguousarray(reader[box])
        if not (raw > 0).any():
            return spec, None
        if raw.shape != (side,) * 3:
            padded = np.zeros((side,) * 3, raw.dtype)
            padded[tuple(slice(0, n) for n in raw.shape)] = raw
            raw = padded
        return spec, raw

    def save(spec, prediction, row):
        _save_phase_tile(out / f"t{spec.idx:07d}.bin", prediction["phi_96"][row],
                         prediction["band_96_u8"][row], prediction["fg_96"][row])

    started, done, saving, reading, batch = time.time(), 0, [], [], []
    queue = iter(specs)
    with ThreadPoolExecutor(8) as readers, ThreadPoolExecutor(4) as writers:
        while True:
            while len(reading) < 4 * cfg["batch"] + 8 and (spec := next(queue, None)):
                reading.append(readers.submit(read, spec))
            if reading:
                spec, raw = reading.pop(0).result()
                if raw is not None:
                    batch.append((spec, raw))
            if batch and (len(batch) == cfg["batch"] or not reading):
                prediction = predict_tile_batch(
                    model, np.stack([raw for _, raw in batch]), device,
                    q_half_res=True, emit_tifxyz=False)
                saving += [writers.submit(save, spec, prediction, row)
                           for row, (spec, _) in enumerate(batch)]
                while len(saving) > 64:
                    saving.pop(0).result()
                before = done
                done, batch = done + len(batch), []
                if done // 500 != before // 500:
                    print(f"[gpu {gpu}] {done}/{len(specs)} tiles, "
                          f"{done / (time.time() - started):.2f}/s", flush=True)
            if not reading and not batch:
                break
        for job in saving:
            job.result()
    print(f"[gpu {gpu}] finished {done} tiles in {time.time() - started:.0f} s", flush=True)


def _coarse_tile(task):
    """Mean phase, band and mask of a tile on 24^3 cells of 8 inference voxels."""
    path, idx = task
    phase, band, mask = _load_phase_tile(path)
    cells = (24, 4, 24, 4, 24, 4)
    weight = mask.reshape(cells).mean(axis=(1, 3, 5))
    value = phase.reshape(cells).mean(axis=(1, 3, 5))
    gradient = np.stack(np.gradient(value))
    trust = np.where(weight > 0.99, band.reshape(cells).mean(axis=(1, 3, 5)), 0)
    return idx, gradient.astype(np.float16), trust.astype(np.float16)


def tile_signs(specs, tiles, workers=16, side=192):
    """One sign per tile so that neighbouring phases grow alike, and an umbilicus.

    The questions of stage 2 of ``infer_volume.py``, asked on coarse cells: memory
    stays near 0.2 MB per tile, where stage 2 keeps two full slabs per process.  The
    umbilicus is stage 2's own estimate (Helmholtz potential of the phase gradient);
    None when it finds no centre.
    """
    with ProcessPoolExecutor(workers) as pool:
        coarse = {idx: (g, t) for idx, g, t in pool.map(
            _coarse_tile, [(tiles / f"t{s.idx:07d}.bin", s.idx) for s in specs],
            chunksize=32)}
    place = {s.grid_zyx: s for s in specs}
    local = {s.idx: i for i, s in enumerate(specs)}
    edges = []
    for spec in specs:
        for axis in range(3):
            step = tuple(int(axis == a) for a in range(3))
            other = place.get(tuple(g + d for g, d in zip(spec.grid_zyx, step)))
            if other is None:
                continue
            shift = np.rint((np.array(other.origin_zyx) - spec.origin_zyx) / 8).astype(int)
            here = tuple(slice(max(d, 0), 24 + min(d, 0)) for d in shift)
            there = tuple(slice(max(-d, 0), 24 + min(-d, 0)) for d in shift)
            (ga, ta), (gb, tb) = coarse[spec.idx], coarse[other.idx]
            a, b = ga[(slice(None), *here)].astype(float), gb[(slice(None), *there)].astype(float)
            weight = ta[here].astype(float) * tb[there]
            dot = float((weight * (a * b).sum(0)).sum())
            size = float((weight * np.sqrt((a * a).sum(0) * (b * b).sum(0))).sum())
            if size > 0 and abs(dot) > 0.25 * size:
                edges.append((local[spec.idx], local[other.idx], 1 if dot > 0 else -1, abs(dot)))
    signs, stats = _solve_z2_from_edges(len(specs), edges)
    print(f"tile signs: {stats}", flush=True)
    slabs, flat = {}, []
    for spec in specs:
        slabs.setdefault(spec.grid_zyx[0], []).append(spec)
        gradient, trust = (v.astype(float) for v in coarse[spec.idx])
        length = np.hypot(gradient[1], gradient[2])
        weight = np.where((trust > 0.35) & (length > 0.08), trust, 0)
        flat.append(tuple(
            v.sum(0).reshape(12, 2, 12, 2).sum((1, 3)) for v in (
                weight * gradient[1] / np.maximum(length, 1e-6),
                weight * gradient[2] / np.maximum(length, 1e-6), weight)))
    curve = _estimate_umbilicus_helmholtz_from_slab_grads(
        slabs, sorted(slabs), local, signs, flat, side=side, g_step=8)
    return {str(s.idx): int(signs[local[s.idx]]) for s in specs}, curve


def infer_phase_tiles(volume, out, ckpt, *, level=2, bbox=None, side=192, overlap=38,
                      gpus=(0,), batch=2, compile_model=True, workers=16,
                      reader_cache_mb=1024, part=(1, 1)):
    """Write ``out`` in the layout ``export_spiral_supervision --phase tiles`` reads."""
    out = Path(out)
    tiles = out / "scratch" / "phase_tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    probe = open_zarr(volume, level=level)
    shape = tuple(int(v) for v in probe.shape[:3])
    box = tuple(int(v) for v in (bbox or (0, 0, 0, *shape)))
    # Tile origins must be even: the phase lives on the half-resolution grid.
    box = tuple(v & ~1 for v in box[:3]) + tuple(min(v, n) for v, n in zip(box[3:], shape))
    voxel = getattr(probe, "voxel_size", None)
    attrs = {"source_volume": str(volume), "volume_scale": int(level),
             "voxel_size_um": float(voxel) if voxel else None,
             "q_phase_downsample": 2, "tile_side": side, "tile_overlap": overlap,
             "tile_stride": side - overlap, "bbox_zyx": list(box), "checkpoint": Path(ckpt).name}
    stored = out / "attrs.json"
    if stored.is_file() and json.loads(stored.read_text()) != attrs:
        raise RuntimeError(f"{out} holds the tiles of another run")
    stored.write_text(json.dumps(attrs))
    create_group(out / "fields.zarr", attrs=attrs, version=2, overwrite=True)
    specs = build_tile_specs(shape, box, side=side, stride=side - overlap,
                             coarse_fg=_probe_coarse_foreground_mask(volume, level, shape, box))
    first, last = ((part[0] - k) * len(specs) // part[1] for k in (1, 0))
    todo = [s for s in specs[first:last] if not (tiles / f"t{s.idx:07d}.bin").is_file()]
    print(f"{len(specs)} tiles in {box}, {len(todo)} to do", flush=True)
    cfg = {"volume": volume, "level": level, "ckpt": str(ckpt), "side": side,
           "tiles": str(tiles), "batch": batch, "compile": compile_model,
           "reader_cache_mb": reader_cache_mb}
    context = mp.get_context("spawn")
    shares = [todo[i * len(todo) // len(gpus) : (i + 1) * len(todo) // len(gpus)]
              for i in range(len(gpus))]
    jobs = [context.Process(target=_worker, args=(gpu, share, cfg))
            for gpu, share in zip(gpus, shares) if share]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode for job in jobs):
        raise RuntimeError("a GPU worker failed; run the command again to continue")
    if part[1] > 1:
        print("part done; copy all parts into one folder and run once without --part")
        return
    written = [s for s in specs if (tiles / f"t{s.idx:07d}.bin").is_file()]
    (out / "tiles.json").write_text(json.dumps(
        [[s.idx, *s.grid_zyx, *s.origin_zyx] for s in written]))
    signs, curve = tile_signs(written, tiles, workers, side)
    (out / "phase_sync.json").write_text(json.dumps(
        {"signs": signs, "umbilicus_curve": curve}))
    if curve:
        (out / "umbilicus_estimate.json").write_text(json.dumps({"control_points": [
            {"z": z, "y": y, "x": x} for z, y, x in curve]}, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--volume-scale", type=int, default=2)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bbox", type=int, nargs=6, default=None,
                        metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--part", default="1/1", metavar="K/N",
                        help="only the K-th of N shares of the tiles, for several machines")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    infer_phase_tiles(
        args.volume, args.out, args.ckpt, level=args.volume_scale, bbox=args.bbox,
        gpus=[int(g) for g in args.gpus.split(",")], batch=args.batch_size,
        compile_model=not args.no_compile, workers=args.workers,
        part=tuple(int(v) for v in args.part.split("/")))


if __name__ == "__main__":
    main()
