"""Synthetic scrolls with a known winding number at every voxel."""
import json

import numpy as np
import pytest

from vc_reader.reader import ZarrWriter, create_group
from vesuvius.neural_tracing.winding_models.atlas_surface import (
    export_spiral_supervision as ES,
)
from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as IV
from vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.export_spiral_supervision import (
    validate_spiral_supervision,
)

SHAPE = (160, 512, 512)
CENTRE = (256.0, 256.0)
PITCH = 16.0


def winding(points):
    """Winding number that is continuous everywhere except on the +x half-plane."""
    dy, dx = points[..., -2] - CENTRE[0], points[..., -1] - CENTRE[1]
    turn = np.mod(np.arctan2(dy, dx), 2 * np.pi) / (2 * np.pi)
    return np.hypot(dy, dx) / PITCH - turn


def write_tiles(root, *, rng_seed=0, broken=False):
    """Tiles with their own sign, whole-winding offset and small phase error."""
    rng = np.random.default_rng(rng_seed)
    out = root / "scratch" / "phase_tiles"
    out.mkdir(parents=True)
    rows, signs = [], {}
    for spec in IV.build_tile_specs(SHAPE, (0, 0, 0, *SHAPE)):
        axes = [spec.origin_zyx[a] + 2.0 * np.arange(96) + 0.5 for a in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        dy, dx = grid[..., 1] - CENTRE[0], grid[..., 2] - CENTRE[1]
        middle = np.arctan2(spec.origin_zyx[1] + 95.5 - CENTRE[0],
                            spec.origin_zyx[2] + 95.5 - CENTRE[1])
        turn = np.angle(np.exp(1j * (np.arctan2(dy, dx) - middle))) + middle
        w = np.hypot(dy, dx) / PITCH - turn / (2 * np.pi)
        mask = ((np.hypot(dy, dx) > 12) & (np.hypot(dy, dx) < 235)
                & np.all(grid < np.array(SHAPE), axis=-1))
        band = np.exp(-0.5 * ((w - np.round(w)) * PITCH / 2.0) ** 2)
        sign = int(rng.choice([-1, 1]))
        error = 0.45 if broken and spec.grid_zyx[1] == 1 else rng.uniform(-0.1, 0.1)
        IV._save_phase_tile(out / f"t{spec.idx:07d}.bin",
                            sign * (w + rng.integers(-9, 9) + error),
                            np.round(band * 255).astype(np.uint8), mask)
        rows.append([spec.idx, *spec.grid_zyx, *spec.origin_zyx])
        signs[str(spec.idx)] = -sign  # one global sign is free: here phase grows inward
    (root / "tiles.json").write_text(json.dumps(rows))
    sync = json.loads((root / "phase_sync.json").read_text())
    (root / "phase_sync.json").write_text(json.dumps({**sync, "signs": signs}))


def write_fields(root, seam=None, missing_ridges=False, box=(0, 0, 0, *SHAPE)):
    root.mkdir()
    half = tuple(v // 2 for v in SHAPE)
    grid = np.stack(np.meshgrid(*[2.0 * np.arange(v) + 0.5 for v in half],
                                indexing="ij"), -1)
    radius = np.hypot(grid[..., 1] - CENTRE[0], grid[..., 2] - CENTRE[1])
    phase = winding(grid)
    if seam == "sharp":
        phase = phase + (grid[..., 1] > 200)
    elif seam == "blended":
        phase = phase + np.clip((grid[..., 1] - 180) / 38.0, 0, 1)
    phase = np.where((radius > 12) & (radius < 235), phase, 0.0).astype(np.float32)
    full = np.stack(np.meshgrid(*[np.arange(v, dtype=np.float32) for v in SHAPE],
                                indexing="ij"), -1)
    w = winding(full)
    band = 255 * np.exp(-0.5 * ((w - np.round(w)) * PITCH / 2.0) ** 2)
    if missing_ridges:
        band = np.where(full[..., 1] < 250, 0, band)
    fields = root / "fields.zarr"
    create_group(fields, attrs={
        "q_phase_downsample": 2, "volume_scale": 0, "tile_side": 192, "tile_stride": 154,
        "bbox_zyx": list(box)}, version=2, overwrite=True)
    for name, value in (("phase", phase), ("band", band.astype(np.uint8))):
        out = ZarrWriter.create(
            str(fields / name), shape=value.shape, chunks=(64, 64, 64),
            dtype=value.dtype.name, compressor="blosc", cname="zstd", shuffle=1,
            fill_value=0, version=2, overwrite=True, skip_empty=True)
        out[tuple(slice(0, v) for v in value.shape)] = value
    (root / "phase_sync.json").write_text(json.dumps({
        "umbilicus_curve": [[0.0, *CENTRE], [float(SHAPE[0]), *CENTRE]]}))
    return root


def crossings(store):
    shard = store / "shard_0"
    load = {p.stem: np.load(p) for p in shard.glob("*.npy")}
    ray = np.repeat(np.arange(len(load["ray_origin_zyx"])),
                    np.diff(load["crossing_offsets"]))
    points = load["ray_origin_zyx"][ray] + load["crossing_t"][:, None] * load["ray_step_zyx"][ray]
    same = ray[1:] == ray[:-1]
    return points, load["crossing_level"].astype(int), ray, same


def true_step(points, same):
    """Continuous winding change between neighbouring crossings of one ray."""
    dy, dx = points[:, 1] - CENTRE[0], points[:, 2] - CENTRE[1]
    angle = np.angle(np.exp(1j * np.diff(np.arctan2(dy, dx))))
    step = np.diff(np.hypot(dy, dx)) / PITCH - angle / (2 * np.pi)
    return np.round(step)[same], np.abs(step - np.round(step))[same]


def export(tmp_path, name="out", **kwargs):
    kwargs.setdefault("phase", "stitched")
    ES.export_fields(tmp_path / "infer", tmp_path / name, workers=1,
                     settings=ES.RaySettings(seed_spacing=40), **kwargs)
    validate_spiral_supervision(tmp_path / name)
    return tmp_path / name


def test_counts_and_positions(tmp_path):
    write_fields(tmp_path / "infer")
    points, level, ray, same = crossings(export(tmp_path))
    step, error = true_step(points, same)
    assert same.sum() > 3000
    assert np.array_equal(np.diff(level)[same], step)
    # No ray crosses the cut, and crossings sit on the sheets.
    assert (step == 1).all()
    w = winding(points)
    assert np.quantile(np.abs(w - np.round(w)) * PITCH, 0.99) < 0.5


def test_sharp_seam_never_miscounts(tmp_path):
    write_fields(tmp_path / "infer", seam="sharp")
    points, level, ray, same = crossings(export(tmp_path))
    step, _ = true_step(points, same)
    assert np.array_equal(np.diff(level)[same], step)


def test_ridge_check_catches_a_blended_seam(tmp_path):
    write_fields(tmp_path / "infer", seam="blended")
    wrong = {}
    for check in (0.0, 0.5):
        out = tmp_path / f"check{check}"
        ES.export_fields(tmp_path / "infer", out, workers=1, phase="stitched",
                         settings=ES.RaySettings(seed_spacing=40, ridge_check=check))
        points, level, ray, same = crossings(out)
        # Whole-ray error: levels against the true winding, both from the first crossing.
        first = np.flatnonzero(np.r_[True, ray[1:] != ray[:-1]])[ray]
        true = winding(points)
        wrong[check] = np.mean(np.abs((level - level[first]) - (true - true[first])) > 0.5)
    assert wrong[0.0] > 0.03
    assert wrong[0.5] < 0.25 * wrong[0.0]


def test_missing_probability_does_not_cut_rays(tmp_path):
    write_fields(tmp_path / "infer", missing_ridges=True)
    _, level, ray, _ = crossings(export(tmp_path))
    assert np.bincount(ray).max() > 8


def test_tiles_with_their_own_signs_and_offsets(tmp_path):
    write_fields(tmp_path / "infer", seam="blended")  # must not be read
    write_tiles(tmp_path / "infer")
    points, level, ray, same = crossings(export(tmp_path, phase="tiles"))
    step, error = true_step(points, same)
    assert np.bincount(ray).max() >= 13  # longer than one tile
    assert np.array_equal(np.diff(level)[same], np.abs(step))
    assert (np.abs(step) == 1).all()
    assert np.quantile(error, 0.99) < 0.2


def test_ray_ends_where_tiles_disagree(tmp_path):
    write_fields(tmp_path / "infer")
    write_tiles(tmp_path / "infer", broken=True)
    points, level, ray, same = crossings(export(tmp_path, phase="tiles"))
    step, _ = true_step(points, same)
    assert np.array_equal(np.diff(level)[same], np.abs(step))
    place = points[:, 1] > 173  # border between tile rows 0 and 1
    assert not np.any(place[1:][same] != place[:-1][same])


def test_umbilicus_points_every_ray_outward(tmp_path):
    write_fields(tmp_path / "infer")
    write_tiles(tmp_path / "infer")
    umbilicus = np.array([[0.0, *CENTRE], [float(SHAPE[0]), *CENTRE]])
    points, level, ray, same = crossings(
        export(tmp_path, phase="tiles", umbilicus=umbilicus))
    step, _ = true_step(points, same)
    assert same.sum() > 3000
    assert np.array_equal(np.diff(level)[same], step) and (step == 1).all()


def test_reuses_the_rays_of_another_store(tmp_path):
    write_fields(tmp_path / "infer")
    first = export(tmp_path, "first")
    second = export(tmp_path, "second", rays_from=first)
    a, b = (np.load(p / "shard_0" / "ray_origin_zyx.npy") for p in (first, second))
    assert len(b) == len(a)
    assert {tuple(row) for row in a.round(3)} == {tuple(row) for row in b.round(3)}
    assert (np.load(first / "shard_0" / "crossing_t.npy").sum()
            == pytest.approx(np.load(second / "shard_0" / "crossing_t.npy").sum(), rel=1e-6))


def test_edge_block_too_thin_for_a_seed(tmp_path):
    # The box ends 6 voxels into a second block along x, where the lattice has no point.
    assert not len(ES.seed_grid((0, 0, ES.BLOCK), (*SHAPE[:2], ES.BLOCK + 6), 40))
    for phase in ("tiles", "stitched"):
        stores = []
        for extra in (0, 6):
            case = tmp_path / f"{phase}{extra}"
            case.mkdir()
            write_fields(case / "infer", box=(0, 0, 0, *SHAPE[:2], ES.BLOCK + extra))
            write_tiles(case / "infer")
            stores.append(export(case, phase=phase) / "shard_0")
        for path in stores[0].glob("*.npy"):
            assert np.array_equal(np.load(path), np.load(stores[1] / path.name))


def test_refuses_to_overwrite(tmp_path):
    write_fields(tmp_path / "infer")
    export(tmp_path)
    with pytest.raises(FileExistsError):
        export(tmp_path)
