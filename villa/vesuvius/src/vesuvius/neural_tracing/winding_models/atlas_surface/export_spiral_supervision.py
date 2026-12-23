"""Export Atlas Surface (v14 / winding_surface_model_v3) phase as Spiral supervision.

The spiral fit reads a ``winding_inference_crossings`` directory: straight rays with
the positions at which each ray passes from one sheet to the next.  ``infer_volume.py``
writes something else, a phase that is an integer on every recto sheet and grows by
one per winding.  This module samples that phase along rays and writes the
directory, with the array writer, manifest fingerprint and validator of the exporter
for the older 9 um model, so ``WindingInferenceStore`` reads both alike.

``--phase tiles`` (default) reads the per-tile phases that
``infer_volume.py --keep-scratch`` leaves in ``scratch/phase_tiles``.  Inside one tile
the phase is locked to the predicted sheets.  Where a ray passes into the next tile,
both tiles are sampled along the ray in their overlap; they are joined by a whole
number of windings, and the ray ends there if they do not agree.  Neither the global
offsets of stage 2 nor its branch cut are needed, because a ray only states winding
differences.  ``--phase stitched`` reads ``fields.zarr/phase`` instead.

A ray keeps the part around its seed where the phase can be trusted.  It is cut

* where the CT mask ends or a tile is missing,
* where two tiles disagree (``--max-link-residual``, ``--max-link-spread``),
* where the phase falls by more than ``--max-drop`` or changes faster than
  ``--max-slope`` windings per voxel,
* between two crossings with a strong surface-probability ridge half-way between
  them, i.e. a sheet the phase did not count (``--ridge-check``).

Coordinates are voxels of the pyramid level the inference ran on.  Use that level as
the fit volume (``fit_volume_level`` = ``--volume-scale``).

    python -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume \\
        --volume VOLUME.zarr --volume-scale 0 --ckpt winding_surface_model_v3.pt \\
        --out OUT --no-tifxyz --keep-scratch
    python -m vesuvius.neural_tracing.winding_models.atlas_surface.export_spiral_supervision \\
        OUT /path/to/dataset/winding_inference --umbilicus-json umbilicus.json
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np

from vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume import (
    _load_phase_tile,
    _probe_coarse_foreground_mask,
    build_tile_specs,
)
from vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.export_spiral_supervision import (
    FORMAT_NAME,
    FORMAT_VERSION,
    _canonical_digest,
    _file_digest,
    _save_array,
    finish_store,
    validate_spiral_supervision,
)

BLOCK = 256  # seeds are processed in cubes of this many inference voxels


@dataclass(frozen=True)
class RaySettings:
    """Sampling and rejection rules. Lengths are inference voxels."""

    seed_spacing: int = 60
    half_length: int = 192
    min_slope: float = 0.01
    max_slope: float = 0.35
    max_drop: float = 0.25
    cut_margin: float = 3.0
    ridge_check: float = 0.5
    min_crossings: int = 2
    link_window: int = 12
    max_link_residual: float = 0.25
    max_link_spread: float = 0.5


def trilinear(volume, valid, points):
    """Sample ``volume`` at ``points`` (..., 3); valid only if all 8 corners are."""
    shape = np.asarray(volume.shape)
    base = np.floor(points).astype(np.int64)
    frac = (points - base).astype(np.float32)
    inside = np.all((base >= 0) & (base + 1 < shape), axis=-1)
    base = np.clip(base, 0, shape - 2)
    out = np.zeros(points.shape[:-1], np.float32)
    ok = inside.copy()
    for corner in range(8):
        off = np.array([(corner >> 2) & 1, (corner >> 1) & 1, corner & 1])
        idx = base + off
        weight = np.prod(np.where(off, frac, 1.0 - frac), axis=-1)
        key = (idx[..., 0], idx[..., 1], idx[..., 2])
        out += weight * volume[key]
        ok &= valid[key]
    return out, ok


def decode_phase_rays(phase, ok, anchor, settings, band=None, linked=None):
    """Return a list of (positions, levels), one per ray, empty when rejected.

    ``phase`` rows are oriented so that the winding number grows along the ray.
    ``linked[:, i]`` is False where samples i and i + 1 lie in tiles that disagree.
    """
    phase = np.asarray(phase, np.float64)
    n_rays, n = phase.shape
    ok = np.asarray(ok, bool)
    # A bad step separates samples i and i + 1: walk outward from the anchor.
    good_step = ((np.abs(np.diff(phase, axis=1)) <= settings.max_slope)
                 & ok[:, 1:] & ok[:, :-1])
    if linked is not None:
        good_step &= linked
    index = np.arange(n - 1)
    lo = np.where(~good_step & (index < anchor), index + 1, 0).max(axis=1)
    hi = np.where(~good_step & (index >= anchor), index + 1, n).min(axis=1)
    results = []
    for row in range(n_rays):
        empty = (np.empty(0, np.float32), np.empty(0, np.int64))
        if not ok[row, anchor]:
            results.append(empty)
            continue
        a, b = int(lo[row]), int(hi[row])
        values = phase[row]
        # Cut where the phase turns back by more than max_drop.
        up = values[anchor:b]
        turned = np.flatnonzero(np.maximum.accumulate(up) - up > settings.max_drop)
        if len(turned):
            b = anchor + int(np.argmax(up[: turned[0] + 1])) + 1
        down = values[a : anchor + 1][::-1]
        turned = np.flatnonzero(down - np.minimum.accumulate(down) > settings.max_drop)
        if len(turned):
            a = anchor - int(np.argmin(down[: turned[0] + 1]))
        if b - a < 2:
            results.append(empty)
            continue
        monotone = np.maximum.accumulate(values[a:b])
        first, last = math.ceil(monotone[0] + 1e-9), math.floor(monotone[-1])
        if last - first + 1 < settings.min_crossings:
            results.append(empty)
            continue
        levels = np.arange(first, last + 1)
        right = np.searchsorted(monotone, levels, side="left")
        right = np.clip(right, 1, len(monotone) - 1)
        base = monotone[right - 1]
        rise = np.maximum(monotone[right] - base, 1e-9)
        positions = a + right - 1 + np.clip((levels - base) / rise, 0.0, 1.0)
        if band is not None and settings.ridge_check > 0:
            keep_from, keep_to = ridge_window(
                band[row], positions, anchor, settings.ridge_check)
            positions = positions[keep_from:keep_to]
            levels = levels[keep_from:keep_to]
        if len(positions) < settings.min_crossings or np.any(np.diff(positions) <= 0):
            results.append(empty)
            continue
        results.append((positions.astype(np.float32), levels.astype(np.int64)))
    return results


def ridge_window(band, positions, anchor, threshold):
    """Longest crossing window around the anchor without an uncounted ridge."""
    bad = np.zeros(max(len(positions) - 1, 0), bool)
    peak = np.zeros(len(band), bool)
    peak[1:-1] = ((band[1:-1] >= band[:-2]) & (band[1:-1] > band[2:])
                  & (band[1:-1] >= threshold))
    where = np.flatnonzero(peak)
    if len(where) and len(bad):
        gap = np.searchsorted(positions, where) - 1
        inside = (gap >= 0) & (gap < len(bad))
        gap, where = gap[inside], where[inside]
        share = (where - positions[gap]) / np.maximum(
            positions[gap + 1] - positions[gap], 1e-6)
        bad[gap[(share > 0.3) & (share < 0.7)]] = True
    if not bad.any():
        return 0, len(positions)
    breaks = np.concatenate([[-1], np.flatnonzero(bad), [len(positions) - 1]])
    centre = np.clip(np.searchsorted(positions, anchor), 0, len(positions) - 1)
    for left, right in zip(breaks[:-1], breaks[1:]):
        if left < centre <= right:
            return int(left) + 1, int(right) + 1
    return 0, 0


class Fields:
    """Lazy access to one inference output."""

    def __init__(self, source):
        from vc_reader.reader import open_group, open_zarr

        self.root = Path(source)
        fields = self.root / "fields.zarr"
        self.attrs = dict(open_group(str(fields)).attrs)
        self.phase = open_zarr(str(fields / "phase"), threads=2)
        self.band = open_zarr(str(fields / "band"), threads=2)
        self.down = int(self.attrs.get("q_phase_downsample", 2))
        sync = json.loads((self.root / "phase_sync.json").read_text())
        curve = sync.get("umbilicus_curve")
        self.curve = np.asarray(curve, float) if curve else None

    def centre(self, z):
        return np.stack([np.interp(z, self.curve[:, 0], self.curve[:, 1]),
                         np.interp(z, self.curve[:, 0], self.curve[:, 2])], -1)

    def to_phase_index(self, points):
        # Phase voxels are means of `down` voxels: index i sits at down*i + (down-1)/2.
        return (points - (self.down - 1) / 2.0) / self.down

    def crop(self, lo, hi, *, band=True):
        """Phase and band for the voxel box [lo, hi) with their array origins."""
        shape = np.asarray(self.band.shape)
        lo = np.maximum(np.asarray(lo) // self.down * self.down, 0)
        hi = np.minimum(np.asarray(hi), shape)
        plo, phi = lo // self.down, np.minimum(-(-hi // self.down), self.phase.shape)
        phase = np.asarray(self.phase[tuple(slice(a, b) for a, b in zip(plo, phi))],
                           np.float32)
        probability = None
        if band:
            probability = np.asarray(
                self.band[tuple(slice(a, b) for a, b in zip(lo, hi))])
        return lo, plo, phase, phase != 0.0, probability


class Tiles:
    """The per-tile phases of one inference output, addressed by grid place."""

    CACHE = 260  # tiles held per worker, about 5 MB each; one block needs up to 216

    def __init__(self, source):
        from vc_reader.reader import open_group

        self.root = Path(source)
        self.attrs = dict(open_group(str(self.root / "fields.zarr")).attrs)
        self.side = int(self.attrs["tile_side"])
        self.index = tile_index(self.root, self.attrs)
        self.signs = {int(k): int(v) for k, v in json.loads(
            (self.root / "phase_sync.json").read_text()).get("signs", {}).items()}
        keys = np.array(list(self.index))
        # Tile origins per axis; a position belongs to the tile with the nearest centre.
        self.origins = []
        for axis in range(3):
            table = {}
            for key, (_idx, origin) in self.index.items():
                table[key[axis]] = origin[axis]
            size = int(keys[:, axis].max()) + 1
            full = np.full(size, np.nan)
            full[list(table)] = list(table.values())
            known = np.flatnonzero(~np.isnan(full))
            self.origins.append(np.interp(np.arange(size), known, full[known]))
        self.cache = OrderedDict()

    def grid_place(self, points):
        """Grid index of the most interior tile for every point."""
        place = np.empty(points.shape, np.int64)
        for axis in range(3):
            centres = self.origins[axis] + (self.side - 1) / 2.0
            edges = (centres[1:] + centres[:-1]) / 2.0
            place[..., axis] = np.searchsorted(edges, points[..., axis])
        return place

    def tile_signs(self, points):
        """Stage 2's sign of the tile around each point (0 when unknown)."""
        place = self.grid_place(points)
        return np.array([self.signs.get(self.index[key][0], 0) if key in self.index
                         else 0 for key in map(tuple, place.tolist())], float)

    def load(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        entry = self.index.get(key)
        value = None
        if entry is not None:
            path = self.root / "scratch" / "phase_tiles" / f"t{entry[0]:07d}.bin"
            if path.is_file():
                phase, band, mask = _load_phase_tile(path)
                value = (phase, np.round(band * 255).astype(np.uint8), mask,
                         np.asarray(entry[1]))
        self.cache[key] = value
        while len(self.cache) > self.CACHE:
            self.cache.popitem(last=False)
        return value

    def sample(self, points, places):
        """Phase, surface probability and validity of points in the given tiles."""
        phase = np.zeros(len(points), np.float32)
        band = np.zeros(len(points), np.float32)
        ok = np.zeros(len(points), bool)
        code = (places[:, 0] * 4096 + places[:, 1]) * 4096 + places[:, 2]
        order = np.argsort(code, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(code[order]) != 0])
        for rows in np.split(order, starts[1:]) if len(order) else []:
            tile = self.load(tuple(int(v) for v in places[rows[0]]))
            if tile is None:
                continue
            values, probability, mask, origin = tile
            # Half-resolution voxel i is the mean of voxels 2i and 2i + 1.
            local = (points[rows] - origin - 0.5) / 2.0
            phase[rows], ok[rows] = trilinear(values, mask, local)
            band[rows] = trilinear(probability, mask, local)[0] / 255.0
        return phase, band, ok


def tile_index(root, attrs):
    """{grid place: (tile number, origin)} as infer_volume enumerated the tiles."""
    from vc_reader.reader import open_zarr

    stored = Path(root) / "tiles.json"
    if not stored.is_file():
        box = tuple(int(v) for v in attrs["bbox_zyx"])
        volume, level = str(attrs["source_volume"]), int(attrs["volume_scale"])
        shape = tuple(int(v) for v in open_zarr(volume, level=level).shape[:3])
        specs = build_tile_specs(
            shape, box, side=int(attrs["tile_side"]), stride=int(attrs["tile_stride"]),
            coarse_fg=_probe_coarse_foreground_mask(volume, level, shape, box))
        written = {int(p.stem[1:]) for p in
                   (Path(root) / "scratch" / "phase_tiles").glob("t*.bin")}
        if not written:
            raise FileNotFoundError(
                f"no phase tiles under {root}/scratch: run infer_volume.py with "
                "--keep-scratch, or use --phase stitched")
        if max(written) >= len(specs):
            raise RuntimeError("the phase tiles do not match the volume's tile grid")
        temporary = stored.with_name(f".tiles-{os.getpid()}.json")
        temporary.write_text(json.dumps(
            [[s.idx, *s.grid_zyx, *s.origin_zyx] for s in specs if s.idx in written]))
        os.replace(temporary, stored)
    return {tuple(row[1:4]): (row[0], tuple(row[4:7]))
            for row in json.loads(stored.read_text())}


def link_tiles(before, after, settings):
    """Sign and whole-winding offset that turn ``after`` into ``before``.

    Both hold one tile's phase at the same samples. Returns None when no whole
    number of windings explains the difference.
    """
    if len(before) < settings.link_window:
        return None
    best = None
    for sign in (1.0, -1.0):
        difference = before - sign * after
        low, middle, high = np.quantile(difference, (0.1, 0.5, 0.9))
        if best is None or high - low < best[0]:
            best = (high - low, sign, middle)
    spread, sign, middle = best
    offset = float(np.round(middle))
    if spread > settings.max_link_spread or abs(middle - offset) > settings.max_link_residual:
        return None
    return sign, offset


def sample_tile_rays(tiles, points, anchor, settings):
    """Sample paths (rows of zyx points) tile by tile and join them into one phase each."""
    n, n_samples = points.shape[:2]
    places = tiles.grid_place(points)
    phase, band, ok = (v.reshape(n, n_samples) for v in tiles.sample(
        points.reshape(-1, 3), places.reshape(-1, 3)))
    phase = phase.astype(np.float64)
    linked = np.ones((n, n_samples - 1), bool)
    change = np.any(places[:, 1:] != places[:, :-1], axis=-1)
    ray, at = np.nonzero(change)  # samples at and at + 1 lie in different tiles
    if not len(ray):
        return phase, band, ok, linked
    w = settings.link_window
    window = np.arange(-w + 1, w + 1)
    index = at[:, None] + window[None]
    inside = (index >= 0) & (index < n_samples)
    index = np.clip(index, 0, n_samples - 1)
    where = points[ray[:, None], index].reshape(-1, 3)
    sides = []
    for place in (places[ray, at], places[ray, at + 1]):
        value, _, valid = tiles.sample(where, np.repeat(place, 2 * w, axis=0))
        sides.append((value.reshape(-1, 2 * w), valid.reshape(-1, 2 * w) & inside))
    both = sides[0][1] & sides[1][1]
    raw_change = {r: np.flatnonzero(change[r]) for r in np.unique(ray)}
    sign, offset, previous = 1.0, 0.0, -1
    for k in range(len(ray)):
        r, i = ray[k], at[k]
        if r != previous:
            sign, offset, previous = 1.0, 0.0, r
            borders = np.r_[-1, raw_change[r], n_samples - 1]
            piece = 0
        piece += 1
        stop = borders[piece + 1]
        link = link_tiles(sides[0][0][k, both[k]], sides[1][0][k, both[k]], settings)
        if link is None:
            linked[r, i] = False
            sign, offset = 1.0, 0.0
            continue
        old_sign, old_offset = sign, offset
        offset = old_offset + old_sign * link[1]
        sign = old_sign * link[0]
        phase[r, i + 1 : stop + 1] = sign * phase[r, i + 1 : stop + 1] + offset
        # Fade from one tile to the other so that the residual makes no step.
        half = min(w, i - borders[piece - 1], stop - i)
        for j in range(-half + 1, half + 1):
            column = j + w - 1
            if both[k, column]:
                share = (j + half - 0.5) / (2 * half)
                a = old_sign * sides[0][0][k, column] + old_offset
                b = sign * sides[1][0][k, column] + offset
                phase[r, i + j] = (1 - share) * a + share * b
    # Rows start with the first tile's sign; give them the sign of the anchor's tile.
    own, _, _ = tiles.sample(
        np.concatenate([points[:, anchor - 1], points[:, anchor + 1]]),
        np.tile(places[:, anchor], (2, 1)))
    slope = (own[n:] - own[:n]) * (phase[:, anchor + 1] - phase[:, anchor - 1])
    return phase * np.where(slope < 0, -1.0, 1.0)[:, None], band, ok, linked


def tile_seed_directions(tiles, seeds, settings):
    """Unit phase gradient at each seed, from the most interior tile."""
    offsets = np.stack(np.meshgrid(*[(-4.0, 0.0, 4.0)] * 3, indexing="ij"), -1
                       ).reshape(-1, 3)
    reach = 6.0
    gradient = np.zeros_like(seeds)
    ok = np.ones(len(seeds), bool)
    place = np.repeat(tiles.grid_place(seeds), len(offsets), axis=0)
    for axis in range(3):
        unit = np.zeros(3)
        unit[axis] = reach
        value = []
        for way in (1.0, -1.0):
            points = (seeds[:, None] + offsets[None] + way * unit).reshape(-1, 3)
            v, _, valid = tiles.sample(points, place)
            value.append(v.reshape(len(seeds), -1))
            ok &= valid.reshape(len(seeds), -1).all(axis=1)
        gradient[:, axis] = np.median(value[0] - value[1], axis=1) / (2 * reach)
    norm = np.linalg.norm(gradient, axis=1)
    ok &= (norm >= settings.min_slope) & (norm <= settings.max_slope)
    return gradient / np.maximum(norm, 1e-9)[:, None], ok


def cut_side(points, fields, settings):
    """Per sample, True while the ray stays off the branch cut (the +x half-plane)."""
    if fields.curve is None:
        return np.ones(points.shape[:-1], bool)
    centre = fields.centre(points[..., 0])
    dy = points[..., 1] - centre[..., 0]
    dx = points[..., 2] - centre[..., 1]
    crossed = np.zeros(dy.shape, bool)
    crossed[:, 1:] = (np.sign(dy[:, 1:]) != np.sign(dy[:, :-1])) & (dx[:, 1:] > 0)
    near = (np.abs(dy) < settings.cut_margin) & (dx > 0)
    return ~(crossed | near)


def sample_rays(fields, origins, steps, anchor, n_samples, settings, crop):
    """Sample and decode rays given by origin/step (zyx)."""
    if isinstance(fields, Tiles):
        t = np.arange(n_samples, dtype=np.float64)
        points = origins[:, None] + t[None, :, None] * steps[:, None]
        values, ridge, ok, linked = sample_tile_rays(fields, points, anchor, settings)
        sign = ray_sign(values, linked, anchor)
        return decode_phase_rays(values * sign[:, None], ok, anchor, settings,
                                 band=ridge, linked=linked), sign * fields.tile_signs(
                                     origins + anchor * steps)
    lo, plo, phase, valid, band = crop
    t = np.arange(n_samples, dtype=np.float64)
    points = origins[:, None] + t[None, :, None] * steps[:, None]
    values, ok = trilinear(phase, valid, fields.to_phase_index(points) - plo)
    ok &= cut_side(points, fields, settings)
    ridge = None
    if settings.ridge_check > 0 and band is not None:
        ridge, _ = trilinear(band, np.ones(band.shape, bool), points - lo)
        ridge = ridge / 255.0
    sign = ray_sign(values, None, anchor)
    return decode_phase_rays(
        values * sign[:, None], ok, anchor, settings, band=ridge), sign


def ray_sign(values, linked, anchor, window=8):
    """+1 where the phase grows along the ray around its anchor, else -1."""
    n_samples = values.shape[1]
    near = values[:, max(anchor - window, 0) : min(anchor + window, n_samples - 1) + 1]
    step = np.diff(near, axis=1)
    if linked is not None:
        step = step * linked[:, max(anchor - window, 0) : max(anchor - window, 0) + step.shape[1]]
    return np.where(step.sum(axis=1) >= 0, 1.0, -1.0)


def seed_grid(lo, hi, spacing):
    """Body-centred grid points of a global lattice inside [lo, hi)."""
    grids = []
    for shift in (0.25, 0.75):
        pitch = spacing * 2.0 ** (1.0 / 3.0)
        axes = [np.arange(math.ceil(a / pitch - shift), math.ceil(b / pitch - shift))
                for a, b in zip(lo, hi)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        grids.append((grid + shift) * pitch)
    return np.concatenate(grids)


def seed_directions(fields, seeds, crop, settings):
    """Unit phase gradient at each seed; rejects flat, torn or masked places."""
    _lo, plo, phase, valid, _band = crop
    reach = 6.0
    gradient = np.zeros_like(seeds)
    ok = np.ones(len(seeds), bool)
    offsets = np.stack(np.meshgrid(*[(-4.0, 0.0, 4.0)] * 3, indexing="ij"), -1
                       ).reshape(-1, 3)
    for axis in range(3):
        unit = np.zeros(3)
        unit[axis] = reach
        plus, ok_plus = trilinear(phase, valid, fields.to_phase_index(
            seeds[:, None] + offsets[None] + unit) - plo)
        minus, ok_minus = trilinear(phase, valid, fields.to_phase_index(
            seeds[:, None] + offsets[None] - unit) - plo)
        ok &= ok_plus.all(1) & ok_minus.all(1)
        gradient[:, axis] = np.median(plus - minus, axis=1) / (2 * reach)
    norm = np.linalg.norm(gradient, axis=1)
    ok &= (norm >= settings.min_slope) & (norm <= settings.max_slope)
    return gradient / np.maximum(norm, 1e-9)[:, None], ok


_FIELDS = None


def _init_worker(source, phase):
    global _FIELDS
    _FIELDS = (Tiles if phase == "tiles" else Fields)(source)


def _pack(decoded, sense, origins, steps, anchor):
    keep, positions, levels, seeds = [], [], [], []
    for row, (t, level) in enumerate(decoded):
        if not len(t):
            continue
        reference = int(level[np.argmin(np.abs(t - anchor))])
        keep.append(row)
        positions.append(t)
        levels.append(level - reference)
        seeds.append(np.clip(reference, -32768, 32767))
    lengths = np.array([len(t) for t in positions], np.int64)
    return {
        "ray_origin_zyx": origins[keep].astype(np.float32).reshape(-1, 3),
        "ray_step_zyx": steps[keep].astype(np.float32).reshape(-1, 3),
        "lengths": lengths,
        "crossing_t": (np.concatenate(positions) if keep
                       else np.empty(0)).astype(np.float32),
        "crossing_level": (np.concatenate(levels) if keep
                           else np.empty(0)).astype(np.int16),
        "seed_winding": np.array(seeds, np.int16),
        "sense": np.asarray(sense, np.int8)[keep],
        "rows": np.array(keep, np.int64),
    }


def _block_task(task):
    """Seed, orient, sample and decode one block of the volume."""
    lo, hi, part, settings, given = task
    if part.is_file():
        with np.load(part, allow_pickle=False) as stored:
            return part, int(stored["sources"]), len(stored["lengths"])
    fields = _FIELDS
    anchor, n_samples = settings.half_length, 2 * settings.half_length + 1
    if given is None:
        halo = settings.half_length + 4
        seeds = seed_grid(lo, hi, settings.seed_spacing)
        crop = None
        if not len(seeds):  # an edge block can be too thin to hold a lattice point
            steps = seeds
        elif isinstance(fields, Tiles):
            directions, ok = tile_seed_directions(fields, seeds, settings)
            seeds, steps = seeds[ok], directions[ok]
        elif (crop := fields.crop(
                np.asarray(lo) - halo, np.asarray(hi) + halo))[3].any():
            directions, ok = seed_directions(fields, seeds, crop, settings)
            seeds, steps = seeds[ok], directions[ok]
        else:
            seeds, steps = seeds[:0], seeds[:0]
        origins = seeds - anchor * steps
        rows = np.arange(len(origins))
    else:
        origins, steps, rows, anchor, n_samples = given
        ends = np.concatenate([origins, origins + (n_samples - 1) * steps])
        crop = None if isinstance(fields, Tiles) else fields.crop(
            np.floor(ends.min(0)).astype(int) - 4, np.ceil(ends.max(0)).astype(int) + 5)
    pieces = []
    for start in range(0, len(origins), 512):
        o, s = origins[start : start + 512], steps[start : start + 512]
        packed = _pack(*sample_rays(fields, o, s, anchor, n_samples, settings, crop),
                       o, s, anchor)
        packed["rows"] = rows[start : start + 512][packed["rows"]]
        pieces.append(packed)
    if not pieces:
        pieces = [_pack([], [], np.empty((0, 3)), np.empty((0, 3)), anchor)]
    merged = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    temporary = part.with_name(f".{part.stem}-{os.getpid()}.npz")
    np.savez(temporary, sources=len(origins), **merged)
    os.replace(temporary, part)
    return part, len(origins), len(merged["lengths"])


def _seed_blocks(fields, settings, parts):
    box = fields.attrs["bbox_zyx"]
    tasks = []
    for z in range(box[0], box[3], BLOCK):
        for y in range(box[1], box[4], BLOCK):
            for x in range(box[2], box[5], BLOCK):
                lo = (z, y, x)
                hi = tuple(min(v + BLOCK, m) for v, m in zip(lo, box[3:]))
                tasks.append((lo, hi, parts / f"{z:06d}_{y:06d}_{x:06d}.npz",
                              settings, None))
    return tasks


def _given_blocks(store, settings, parts, bbox):
    """Group the rays of an existing store by place, keeping their geometry."""
    store = Path(store)
    manifest = json.loads((store / "manifest.json").read_text())
    origins = np.concatenate([np.load(store / s["name"] / "ray_origin_zyx.npy")
                              for s in manifest["shards"]]).astype(np.float64)
    steps = np.concatenate([np.load(store / s["name"] / "ray_step_zyx.npy")
                            for s in manifest["shards"]]).astype(np.float64)
    anchor = int(manifest["anchor_sample"])
    n_samples = int(manifest.get("ray_samples", 2 * anchor))
    seeds = origins + anchor * steps
    inside = np.all((seeds >= bbox[:3]) & (seeds < bbox[3:]), axis=1)
    cell = (seeds // BLOCK).astype(np.int64)
    code = cell[:, 0] * 10**8 + cell[:, 1] * 10**4 + cell[:, 2]
    order = np.flatnonzero(inside)
    order = order[np.argsort(code[order], kind="stable")]
    tasks = []
    if len(order):
        for rows in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
            c = cell[rows[0]]
            tasks.append((None, None, parts / ("%06d_%06d_%06d.npz" % tuple(c * BLOCK)),
                          settings, (origins[rows], steps[rows], rows, anchor, n_samples)))
    return tasks, anchor, n_samples


def read_umbilicus(path):
    """(z, y, x) control points, sorted by z, from a villa umbilicus JSON."""
    raw = json.loads(Path(path).read_text())
    points = raw if isinstance(raw, list) else (raw.get("control_points") or raw["points"])
    rows = [(p["z"], p["y"], p["x"]) if isinstance(p, dict) else (p[2], p[1], p[0])
            for p in points]
    return np.asarray(sorted(rows), float)


def radial_trend(arrays, offsets, umbilicus):
    """Change of the distance to the umbilicus per voxel, first to last crossing."""
    first, last = offsets[:-1], offsets[1:] - 1
    radius = []
    for index in (first, last):
        t = arrays["crossing_t"][index].astype(float)[:, None]
        p = arrays["ray_origin_zyx"] + t * arrays["ray_step_zyx"]
        centre = np.stack([np.interp(p[:, 0], umbilicus[:, 0], umbilicus[:, k])
                           for k in (1, 2)], -1)
        radius.append(np.linalg.norm(p[:, 1:] - centre, axis=1))
    length = arrays["crossing_t"][last] - arrays["crossing_t"][first]
    return (radius[1] - radius[0]) / np.maximum(length, 1e-6)


def point_outward(arrays, umbilicus, n_samples):
    """Turn the rays whose winding number grows toward the umbilicus.

    Dropped are rays between the two directions (a sheet seen edge-on from the
    umbilicus; the fit's loader would keep whatever direction they have) and rays
    whose radial direction contradicts stage 2's tile signs (folded sheets, where
    the radius falls while the winding grows).
    """
    offsets = np.concatenate([[0], np.cumsum(arrays["lengths"])])
    trend = radial_trend(arrays, offsets, umbilicus)
    keep = np.abs(trend) > 0.5
    agreement = np.sign(trend) * arrays["sense"]
    if agreement[keep].any():
        keep &= agreement * np.sign(agreement[keep].sum()) >= 0
    ray = np.repeat(np.arange(len(trend)), arrays["lengths"])
    inward = trend < 0
    flip = inward[ray]
    order = np.where(
        flip, offsets[:-1][ray] + offsets[1:][ray] - 1 - np.arange(len(ray)),
        np.arange(len(ray)))
    t = arrays["crossing_t"][order]
    level = arrays["crossing_level"][order]
    end = n_samples - 1
    out = dict(arrays)
    out["ray_origin_zyx"] = np.where(
        inward[:, None], arrays["ray_origin_zyx"] + end * arrays["ray_step_zyx"],
        arrays["ray_origin_zyx"]).astype(np.float32)
    out["ray_step_zyx"] = np.where(
        inward[:, None], -arrays["ray_step_zyx"], arrays["ray_step_zyx"])
    out["crossing_t"] = np.where(flip, end - t, t).astype(np.float32)
    out["crossing_level"] = np.where(flip, -level, level).astype(np.int16)
    for key in ("ray_origin_zyx", "ray_step_zyx", "lengths", "seed_winding", "sense"):
        out[key] = out[key][keep]
    for key in ("crossing_t", "crossing_level"):
        out[key] = out[key][keep[ray]]
    return out, int(inward.sum()), int((~keep).sum())


def export_fields(source, output, *, settings=RaySettings(), rays_from=None,
                  phase="tiles", umbilicus=None, workers=8, checkpoint_sha256=None):
    """Write ``output`` from an ``infer_volume.py`` output directory."""
    started = time.monotonic()
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    fields = (Tiles if phase == "tiles" else Fields)(source)
    identity = {
        "phase": phase,
        "source_attributes": fields.attrs,
        "phase_sync_sha256": _file_digest(source / "phase_sync.json"),
        "settings": asdict(settings),
        "rays_from": (json.loads((Path(rays_from) / "manifest.json").read_text())
                      ["fingerprint"] if rays_from else None),
    }
    partial = output.with_name(output.name + ".partial")
    parts = partial / "parts"
    marker = partial / "identity.json"
    if marker.is_file() and json.loads(marker.read_text()) != json.loads(
            json.dumps(identity)):
        shutil.rmtree(partial)
    parts.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(identity))
    anchor, n_samples = settings.half_length, 2 * settings.half_length + 1
    if rays_from:
        tasks, anchor, n_samples = _given_blocks(
            rays_from, settings, parts, fields.attrs["bbox_zyx"])
    else:
        tasks = _seed_blocks(fields, settings, parts)
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker,
                                 initargs=(str(source), phase)) as pool:
            done = list(pool.map(_block_task, tasks))
    else:
        _init_worker(str(source), phase)
        done = [_block_task(task) for task in tasks]

    shard = partial / "shard_0"
    shard.mkdir(exist_ok=True)
    pieces = {key: [] for key in ("ray_origin_zyx", "ray_step_zyx", "lengths",
                                  "crossing_t", "crossing_level", "seed_winding", "sense")}
    for part, _sources, retained in sorted(done, key=lambda item: item[0].name):
        if retained:
            with np.load(part, allow_pickle=False) as stored:
                for key in pieces:
                    pieces[key].append(stored[key])
    if not pieces["lengths"]:
        raise RuntimeError("no ray crosses two sheets: check the inference output")
    arrays = {key: np.concatenate(value) for key, value in pieces.items()}
    turned = dropped = 0
    if umbilicus is not None and rays_from is None:
        arrays, turned, dropped = point_outward(arrays, umbilicus, n_samples)
    lengths = arrays.pop("lengths")
    arrays.pop("sense")
    arrays["crossing_offsets"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    sources = int(sum(item[1] for item in done))
    result = {
        "name": "shard_0",
        "num_source_rays": sources,
        "num_available_rays": sources,
        "num_retained_rays": int(len(lengths)),
        "num_crossings": int(lengths.sum()),
        "crossings_per_ray": {"min": int(lengths.min()),
                              "median": float(np.median(lengths)),
                              "max": int(lengths.max())},
        "elapsed_seconds": time.monotonic() - started,
        "arrays": {key: _save_array(shard, key, value)
                   for key, value in arrays.items()},
    }
    (shard / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    marker.unlink()
    manifest = {
        "artifact_type": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "coordinate_order": "zyx",
        "coordinate_space": "voxels of the inference level (see source_attributes.volume_scale)",
        "export_mode": "atlas_surface_fields",
        "source_cache": None,
        "source_identity": _canonical_digest(identity),
        "source_attributes": fields.attrs,
        "phase_sync_sha256": identity["phase_sync_sha256"],
        "checkpoint_sha256": checkpoint_sha256,
        "ray_settings": identity["settings"],
        "rays_from": identity["rays_from"],
        "phase_source": phase,
        "rays_turned_outward": turned,
        "rays_dropped_without_direction": dropped,
        "anchor_sample": int(anchor),
        "ray_samples": int(n_samples),
        "num_rays": result["num_retained_rays"],
        "num_crossings": result["num_crossings"],
        "shards": [result],
        "elapsed_seconds": time.monotonic() - started,
        "export_workers": int(workers),
    }
    return finish_store(partial, output, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="infer_volume.py output directory")
    parser.add_argument("output", type=Path, help="new winding_inference directory")
    parser.add_argument("--rays-from", type=Path, default=None,
                        help="reuse the ray geometry of an existing store")
    parser.add_argument("--phase", choices=("tiles", "stitched"), default="tiles",
                        help="per-tile phases (needs --keep-scratch) or fields.zarr/phase")
    parser.add_argument("--umbilicus-json", type=Path, default=None,
                        help="umbilicus in inference voxels: point every ray outward")
    parser.add_argument("--ckpt", type=Path, default=None,
                        help="record this checkpoint's sha256 in the manifest")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    for name, value in asdict(RaySettings()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args(argv)
    settings = RaySettings(**{key: getattr(args, key) for key in asdict(RaySettings())})
    export_fields(args.source, args.output, settings=settings, rays_from=args.rays_from,
                  phase=args.phase, workers=args.workers,
                  umbilicus=(read_umbilicus(args.umbilicus_json)
                             if args.umbilicus_json else None),
                  checkpoint_sha256=_file_digest(args.ckpt) if args.ckpt else None)
    print(json.dumps(validate_spiral_supervision(args.output), indent=2))


if __name__ == "__main__":
    main()
