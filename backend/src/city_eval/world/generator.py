"""Deterministic procedural generator for a grounded, large-scale natural Earth environment."""

from __future__ import annotations

import math
import random

from city_eval.world.noise import fbm_2d
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState


def _normalize_grid(grid: list[list[float]]) -> list[list[float]]:
    flat = [v for row in grid for v in row]
    lo = min(flat)
    hi = max(flat)
    span = hi - lo
    if span <= 1e-9:
        return [[0.5 for _ in row] for row in grid]
    return [[(v - lo) / span for v in row] for row in grid]


def _carve_stream(
    elevation: list[list[float]],
    moisture: list[list[float]],
    width: int,
    height: int,
    rng: random.Random,
    water_level: float,
    *,
    horizontal: bool | None = None,
    width_scale: float = 1.0,
) -> set[tuple[int, int]]:
    """Carve a meandering natural river/stream and lake basin scaled to map size."""
    water_cells: set[tuple[int, int]] = set()
    if horizontal is None:
        horizontal = rng.random() < 0.65

    span = min(width, height)
    size_scale = max(1.0, span / 44.0) * width_scale
    phase = rng.uniform(0.0, math.tau)
    freq = rng.uniform(0.055, 0.095) / max(1.0, (width if horizontal else height) / 64.0)
    amp = (height if horizontal else width) * rng.uniform(0.14, 0.22)
    center = (height if horizontal else width) * rng.uniform(0.28, 0.72)
    pond_t = rng.uniform(0.25, 0.75)

    steps = width if horizontal else height
    for s in range(steps):
        t = s / max(1, steps - 1)
        offset = math.sin(s * freq + phase) * amp + math.cos(s * freq * 0.5 - phase) * (amp * 0.35)
        c = center + offset
        radius = (1.45 + 0.45 * math.sin(s * 0.16 + phase)) * min(2.4, size_scale)

        dist_pond = abs(t - pond_t)
        if dist_pond < 0.12:
            radius += (1.0 - dist_pond / 0.12) * 2.4 * min(2.5, size_scale)

        cx, cy = (float(s), c) if horizontal else (c, float(s))
        r_ceil = math.ceil(radius + 3.0)
        for dy in range(-r_ceil, r_ceil + 1):
            for dx in range(-r_ceil, r_ceil + 1):
                nx = int(round(cx)) + dx
                ny = int(round(cy)) + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                d = math.hypot(nx - cx, ny - cy)
                if d <= radius:
                    depth_factor = max(0.0, 1.0 - d / max(0.1, radius))
                    target_elev = water_level * (0.25 + 0.60 * (1.0 - depth_factor))
                    elevation[ny][nx] = min(elevation[ny][nx], target_elev)
                    moisture[ny][nx] = min(1.0, moisture[ny][nx] + 0.45 * depth_factor)
                    water_cells.add((nx, ny))
                elif d <= radius + 3.0:
                    bank_factor = 1.0 - (d - radius) / 3.0
                    moisture[ny][nx] = min(1.0, moisture[ny][nx] + 0.28 * bank_factor)

    return water_cells


def _carve_dirt_trail(
    terrain_grid: list[list[TerrainType]],
    width: int,
    height: int,
    rng: random.Random,
    *,
    horizontal: bool = True,
) -> set[tuple[int, int]]:
    """Trace an organic footpath across walkable land, avoiding water."""
    trail: set[tuple[int, int]] = set()
    base = rng.uniform((height if horizontal else width) * 0.22, (height if horizontal else width) * 0.78)
    phase = rng.uniform(0.0, math.tau)
    amp = (height if horizontal else width) * 0.11
    freq = 0.06 if max(width, height) >= 160 else (0.08 if max(width, height) >= 96 else 0.15)

    steps = width if horizontal else height
    for s in range(steps):
        target = int(round(base + math.sin(s * freq + phase) * amp))
        limit = (height if horizontal else width) - 3
        target = max(2, min(limit, target))
        x, y = (s, target) if horizontal else (target, s)
        if terrain_grid[y][x] in (TerrainType.GRASS, TerrainType.FIELD, TerrainType.SHORE):
            terrain_grid[y][x] = TerrainType.DIRT_PATH
            trail.add((x, y))
            prev_x, prev_y = (x - 1, y - 1)
            alt_x, alt_y = (x, y - 1) if horizontal else (x - 1, y)
            if (prev_x, prev_y) in trail and terrain_grid[alt_y][alt_x] in (
                TerrainType.GRASS,
                TerrainType.FIELD,
            ):
                terrain_grid[alt_y][alt_x] = TerrainType.DIRT_PATH
                trail.add((alt_x, alt_y))
    return trail


def generate_world(config: WorldConfig | None = None) -> WorldState:
    """Generate a deterministic, grounded natural Earth world (no city or buildings)."""
    cfg = config or WorldConfig()
    rng = random.Random(cfg.seed)
    w, h = cfg.width, cfg.height

    macro_scale = max(1.0, min(w, h) / 48.0)
    elev_scale = 0.085 / (macro_scale**0.55)
    moist_scale = 0.075 / (macro_scale**0.55)
    forest_scale = 0.13 / (macro_scale**0.45)

    raw_elev = [
        [fbm_2d(x * elev_scale, y * elev_scale, cfg.seed + 17, octaves=4) for x in range(w)]
        for y in range(h)
    ]
    raw_moist = [
        [fbm_2d(x * moist_scale, y * moist_scale, cfg.seed + 7919, octaves=4) for x in range(w)]
        for y in range(h)
    ]
    raw_forest = [
        [fbm_2d(x * forest_scale, y * forest_scale, cfg.seed + 31337, octaves=3) for x in range(w)]
        for y in range(h)
    ]

    elevation = _normalize_grid(raw_elev)
    moisture = _normalize_grid(raw_moist)
    forest = _normalize_grid(raw_forest)

    main_horiz = rng.random() < 0.65
    _carve_stream(elevation, moisture, w, h, rng, cfg.water_level, horizontal=main_horiz, width_scale=1.0)
    if w * h >= 6400:
        _carve_stream(
            elevation,
            moisture,
            w,
            h,
            rng,
            cfg.water_level,
            horizontal=not main_horiz,
            width_scale=0.65,
        )
    if w * h >= 25000:
        # Second tributary stream for very large wilderness maps
        _carve_stream(
            elevation,
            moisture,
            w,
            h,
            rng,
            cfg.water_level,
            horizontal=main_horiz,
            width_scale=0.55,
        )

    terrain_grid: list[list[TerrainType]] = []
    deep_cutoff = cfg.water_level * 0.62
    shore_cutoff = cfg.water_level + 0.055

    for y in range(h):
        row: list[TerrainType] = []
        for x in range(w):
            e = elevation[y][x]
            m = moisture[y][x]
            if e < deep_cutoff:
                t = TerrainType.DEEP_WATER
            elif e < cfg.water_level:
                t = TerrainType.SHALLOW_WATER
            elif e < shore_cutoff:
                t = TerrainType.SHORE
            elif e > 0.84:
                t = TerrainType.ROCKY_GROUND
            elif e >= cfg.field_threshold and m < 0.56:
                t = TerrainType.FIELD
            else:
                t = TerrainType.GRASS
            row.append(t)
        terrain_grid.append(row)

    for y in range(h):
        for x in range(w):
            if terrain_grid[y][x] in (TerrainType.GRASS, TerrainType.FIELD):
                touches_water = any(
                    0 <= nx < w
                    and 0 <= ny < h
                    and terrain_grid[ny][nx] in (TerrainType.DEEP_WATER, TerrainType.SHALLOW_WATER)
                    for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                )
                if touches_water and elevation[y][x] < cfg.water_level + 0.14:
                    terrain_grid[y][x] = TerrainType.SHORE

    trail_cells = _carve_dirt_trail(terrain_grid, w, h, rng, horizontal=True)
    if w * h >= 6400:
        trail_cells |= _carve_dirt_trail(terrain_grid, w, h, rng, horizontal=False)

    tiles: list[list[Tile]] = []
    for y in range(h):
        tile_row: list[Tile] = []
        for x in range(w):
            terrain = terrain_grid[y][x]
            e = elevation[y][x]
            m = moisture[y][x]
            f_val = forest[y][x]
            variant = rng.randint(0, 3)
            feature = FeatureType.NONE

            on_trail = (x, y) in trail_cells
            if not on_trail:
                if terrain is TerrainType.GRASS:
                    tree_prob = cfg.tree_density * (1.85 if f_val > 0.54 else 0.18)
                    roll = rng.random()
                    if roll < tree_prob:
                        feature = FeatureType.PINE_TREE if e > 0.63 else FeatureType.OAK_TREE
                    elif roll < tree_prob + 0.045 and f_val > 0.46:
                        feature = FeatureType.BERRY_BUSH if m > 0.48 else FeatureType.BUSH
                    elif roll < tree_prob + 0.056 and f_val > 0.58:
                        feature = FeatureType.FALLEN_LOG
                    elif roll < tree_prob + 0.068 and f_val > 0.50:
                        feature = FeatureType.THORN_BRAMBLE
                    elif roll < tree_prob + 0.115 and f_val < 0.45:
                        feature = FeatureType.WILDFLOWERS
                elif terrain is TerrainType.FIELD:
                    roll = rng.random()
                    if roll < cfg.tree_density * 0.12:
                        feature = FeatureType.OAK_TREE
                    elif roll < cfg.tree_density * 0.12 + 0.025:
                        feature = FeatureType.BUSH
                    elif roll < cfg.tree_density * 0.12 + 0.038:
                        feature = FeatureType.THORN_BRAMBLE
                    elif roll < cfg.tree_density * 0.12 + 0.16:
                        feature = FeatureType.WILDFLOWERS
                elif terrain is TerrainType.ROCKY_GROUND:
                    roll = rng.random()
                    if roll < cfg.rock_density * 6.5:
                        feature = FeatureType.BOULDER
                    elif roll < cfg.rock_density * 11.5:
                        feature = FeatureType.LOOSE_STONE
                    elif roll < cfg.rock_density * 11.5 + cfg.tree_density * 0.30:
                        feature = FeatureType.PINE_TREE
                elif terrain is TerrainType.SHORE:
                    roll = rng.random()
                    if roll < cfg.rock_density * 1.4:
                        feature = FeatureType.BOULDER
                    elif roll < cfg.rock_density * 3.8:
                        feature = FeatureType.LOOSE_STONE

            tile_row.append(
                Tile(
                    x=x,
                    y=y,
                    terrain=terrain,
                    elevation=e,
                    moisture=m,
                    feature=feature,
                    variant=variant,
                )
            )
        tiles.append(tile_row)

    return WorldState(config=cfg, tiles=tiles, world_time_s=cfg.start_time_s, agents=[])
