"""Which way does the spiral turn?  A vote of closed loops around the umbilicus.

A fit needs ``spiral_outward_sense`` (CW or ACW).  Follow the tile phases once around
the umbilicus back to the start, then a short way outward.  The loop comes back one
winding higher or lower; its sign against the outward growth is the sense.  Loops that
break (torn sheet, tiles that disagree) or come back by anything else do not vote.

    python winding_sense.py INFER_OUT umbilicus.json
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp

import numpy as np

from vesuvius.neural_tracing.winding_models.atlas_surface.export_spiral_supervision import (
    RaySettings,
    Tiles,
    read_umbilicus,
    sample_tile_rays,
)

SPOKE = 48


def loops(job):
    source, umbilicus, z, radii = job
    tiles, settings, votes = Tiles(source), RaySettings(), Counter()
    cy, cx = (np.interp(z, umbilicus[:, 0], umbilicus[:, k]) for k in (1, 2))
    for radius in radii:
        n = int(2 * np.pi * radius)
        for start in np.arange(4) * np.pi / 2:
            # x to the right, y down: a growing angle turns clockwise in the slice.
            angle = np.concatenate([start + np.arange(n + 1) / n * 2 * np.pi,
                                    np.full(SPOKE, start)])
            r = np.concatenate([np.full(n + 1, float(radius)),
                                radius + 1.0 + np.arange(SPOKE)])
            path = np.stack([np.full(len(r), float(z)), cy + r * np.sin(angle),
                             cx + r * np.cos(angle)], -1)
            phase, _, ok, linked = sample_tile_rays(tiles, path[None], n // 2, settings)
            phase = phase[0]
            if (not ok.all() or not linked.all()
                    or (np.abs(np.diff(phase)) > settings.max_slope).any()):
                votes["broken"] += 1
                continue
            around, outward = phase[n] - phase[0], phase[-1] - phase[n]
            if abs(abs(around) - 1) > 0.25 or abs(outward) < 1:
                votes["unclear"] += 1
            else:
                votes["CW" if around * outward < 0 else "ACW"] += 1
    return votes


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("umbilicus")
    parser.add_argument("--heights", type=int, default=64)
    parser.add_argument("--radii", type=int, nargs="+",
                        default=[200, 300, 400, 500, 600, 800, 1000])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    umbilicus = read_umbilicus(args.umbilicus)
    box = Tiles(args.source).attrs["bbox_zyx"]
    low, high = max(box[0], umbilicus[0, 0]), min(box[3], umbilicus[-1, 0])
    heights = np.linspace(low, high, args.heights + 2)[1:-1]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        votes = sum(pool.map(loops, [(args.source, umbilicus, z, args.radii)
                                     for z in heights]), Counter())
    print(json.dumps(dict(votes)))


if __name__ == "__main__":
    main()
