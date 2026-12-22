"""Everything else a default spiral fit wants next to a winding_inference store.

Writes into PACK: outer_shell/ (tifxyz, the edge of the masked scan about the
umbilicus), umbilicus.json, scroll.vcobj (an object store that holds the shell) and
spiral-inputs.json.  Run it in villa/spiral-fitting's environment.

    python make_fit_pack.py PACK --name PHerc0358 --volume-uuid 20250821151737 \\
        --volume s3://vesuvius-challenge-open-data/PHerc0358/volumes/....zarr \\
        --voxel-size-um 9.362 --umbilicus umbilicus.json --sense ACW \\
        --lasagna-url https://.../PHerc0358.lasagna.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from vc_object_store import ObjectStore, surfaces
from vc_reader import tifxyz
from vc_reader.reader import open_zarr

def umbilicus_points(path):
    raw = json.loads(Path(path).read_text())
    points = raw if isinstance(raw, list) else (raw.get("control_points") or raw["points"])
    rows = [(p["z"], p["y"], p["x"]) if isinstance(p, dict) else (p[2], p[1], p[0])
            for p in points]
    return np.asarray(sorted(rows), float)


def mask_edge(volume, umbilicus, *, level=3, row_step=4, angles=720):
    """Outermost CT voxel per height and angle: (rows, angles, 3) xyz and validity.

    Rows are ``row_step`` voxels apart. The fit bins the shell per voxel of height and
    trusts a bin only near a row; with rows 8 or more voxels apart its confidence stays
    under shell_min_confidence, and every winding-model pair is silently ignored.
    """
    ct = open_zarr(volume, level=level, threads=4, connections=32)
    scale, shape = 2**level, ct.shape
    theta = (np.arange(angles) + 0.5) / angles * 2 * np.pi
    reach = np.arange(0, np.hypot(*shape[1:]), 0.5)

    def one_slab(start):
        chunk = np.asarray(ct[start : start + 128]) > 0
        rows = []
        for z in range(start, min(start + 128, shape[0])):
            plane = chunk[z - start]
            full_z = z * scale + (scale - 1) / 2
            cy, cx = (np.interp(full_z, umbilicus[:, 0], umbilicus[:, k]) for k in (1, 2))
            y = (cy / scale + reach[:, None] * np.sin(theta)).round().astype(int)
            x = (cx / scale + reach[:, None] * np.cos(theta)).round().astype(int)
            inside = (y >= 0) & (y < shape[1]) & (x >= 0) & (x < shape[2])
            hit = np.zeros(inside.shape, bool)
            hit[inside] = plane[y[inside], x[inside]]
            last = len(reach) - 1 - np.argmax(hit[::-1], axis=0)
            rows.append((full_z, reach[last] * scale, hit.any(axis=0)))
        return rows

    with ThreadPoolExecutor(8) as pool:
        rows = [row for slab in pool.map(one_slab, range(0, shape[0], 128)) for row in slab]
    planes = np.array([r[0] for r in rows])
    z = np.arange(max(planes[0], umbilicus[0, 0]), min(planes[-1], umbilicus[-1, 0]), row_step)
    above = np.clip(np.searchsorted(planes, z), 1, len(planes) - 1)
    share = ((z - planes[above - 1]) / scale)[:, None]
    radius, hit = np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])
    radius = (1 - share) * radius[above - 1] + share * radius[above]
    valid = hit[above - 1] & hit[above]
    cy, cx = (np.interp(z, umbilicus[:, 0], umbilicus[:, k])[:, None] for k in (1, 2))
    xyz = np.stack([cx + radius * np.cos(theta), cy + radius * np.sin(theta),
                    np.repeat(z[:, None], angles, 1)], -1).astype(np.float32)
    return xyz, valid, row_step


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pack", type=Path)
    for name in ("name", "volume-uuid", "volume", "umbilicus"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--voxel-size-um", type=float, required=True)
    parser.add_argument("--sense", choices=("CW", "ACW"), required=True)
    parser.add_argument("--lasagna-url", required=True)
    parser.add_argument("--num-windings", type=int, default=None)
    args = parser.parse_args()
    pack = args.pack
    pack.mkdir(parents=True, exist_ok=True)
    umbilicus = umbilicus_points(args.umbilicus)
    if Path(args.umbilicus).resolve() != (pack / "umbilicus.json").resolve():
        shutil.copy(args.umbilicus, pack / "umbilicus.json")
    xyz, valid, step = mask_edge(args.volume, umbilicus)
    shell = pack / "outer_shell"
    if shell.exists():
        shutil.rmtree(shell)
    tifxyz.write(str(shell), tifxyz.Surface(
        np.where(valid[..., None], xyz, -1), mask=valid, scale=[1 / step, 1 / step],
        extra={"source": "edge of the masked scan about the umbilicus"}),
        overwrite=True, pixel_um=args.voxel_size_um)
    database = pack / "scroll.vcobj"
    for old in pack.glob("scroll.vcobj*"):
        old.unlink()
    ObjectStore.create(str(database), author="make_fit_pack", hostname="pack").close()
    surfaces.create_surface(
        str(database), np.where(valid[..., None], xyz, -1), name="outer_shell",
        scale=1.0 / step, volume=args.volume_uuid, tool="make_fit_pack.py",
        tags=["spiral-outer-shell"], author="make_fit_pack")
    scroll = {"name": args.name, "voxel_size_um": args.voxel_size_um,
              "base_shape_zyx": [int(v) for v in open_zarr(args.volume, level=0).shape],
              "spiral_outward_sense": args.sense}
    if args.num_windings:
        scroll["num_windings"] = args.num_windings
    (pack / "spiral-inputs.json").write_text(json.dumps({
        "schema_version": 1, "volume_uuid": args.volume_uuid, "scroll": scroll,
        "umbilicus": {"path": "umbilicus.json"},
        "lasagna": {"manifest": "lasagna/" + args.lasagna_url.rsplit("/", 1)[-1],
                    "original_url": args.lasagna_url},
        "winding_inference": "winding_inference"}, indent=2) + "\n")
    print(json.dumps({"shell_rows": int(valid.any(1).sum()), "shell_valid": float(valid.mean()),
                      "z": [float(xyz[valid][:, 2].min()), float(xyz[valid][:, 2].max())]}))


if __name__ == "__main__":
    main()
