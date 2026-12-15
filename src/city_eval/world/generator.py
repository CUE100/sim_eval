"""Deterministic procedural generator for a grounded natural Earth environment."""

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
) -> set[tuple[int, int]]:
    """Carve a gentle meandering natural stream and small pond basin."""
    water_cells: set[tuple[int, int]] = set()
    horizontal = rng.random() < 0.65

    phase = rng.uniform(0.0, math.tau)
    freq = rng.uniform(0.09, 0.16)
    amp = (height if horizontal else width) * rng.uniform(0.14, 0.22)
    center = (height if horizontal else width) * rng.uniform(0.35, 0.65)
    pond_t = rng.uniform(0.3, 0.7)

    steps = width if horizontal else height
    for s in range(steps):
        t = s / max(1, steps - 1)
        offset = math.sin(s * freq + phase) * amp + math.cos(s * freq * 0.5 - phase) * (amp * 0.35)
        c = center + offset
        radius = 1.45 + 0.45 * math.sin(s * 0.23 + phase)
        # Widen slightly into a natural pond along the stream
        dist_pond = abs(t - pond_t)
        if dist_pond < 0.12:
            radius += (1.0 - dist_pond / 0.12) * 2.1

        cx, cy = (float(s), c) if horizontal else (c, float(s))
        r_ceil = math.ceil(radius + 2.5)
        for dy in range(-r_ceil, r_ceil + 1):
            for dx in range(-r_ceil, r_ceil + 1):
                nx = int(round(cx)) + dx
                ny = int(round(cy)) + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                d = math.hypot(nx - cx, ny - cy)
                if d <= radius:
                    depth_factor = max(0.0, 1.0 - d / max(0.1, radius))
                    target_elev = water_level * (0.28 + 0.58 * (1.0 - depth_factor))
                    elevation[ny][nx] = min(elevation[ny][nx], target_elev)
                    moisture[ny][nx] = min(1.0, moisture[ny][nx] + 0.45 * depth_factor)
                    water_cells.add((nx, ny))
                elif d <= radius + 2.5:
                    bank_factor = 1.0 - (d - radius) / 2.5
                    moisture[ny][nx] = min(1.0, moisture[ny][nx] + 0.28 * bank_factor)

    return water_cells


def _carve_dirt_trail(
    terrain_grid: list[list[TerrainType]],
    width: int,
    height: int,
    rng: random.Random,
) -> set[tuple[int, int]]:
    """Trace an organic footpath across walkable land, avoiding water."""
    trail: set[tuple[int, int]] = set()
    y = rng.uniform(height * 0.22, height * 0.78)
    phase = rng.uniform(0.0, math.tau)
    amp = height * 0.12

    for x in range(width):
        target_y = int(round(y + math.sin(x * 0.15 + phase) * amp))
        target_y = max(2, min(height - 3, target_y))
        if terrain_grid[target_y][x] in (
            TerrainType.GRASS,
            TerrainType.FIELD,
            TerrainType.SHORE,
        ):
            terrain_grid[target_y][x] = TerrainType.DIRT_PATH
            trail.add((x, target_y))
            # Occasional 1-tile natural widening for organic feel
            if x > 0 and (x - 1, target_y - 1) in trail and terrain_grid[target_y - 1][x] in (
                TerrainType.GRASS,
                TerrainType.FIELD,
            ):
                terrain_grid[target_y - 1][x] = TerrainType.DIRT_PATH
                trail.add((x, target_y - 1))
    return trail


def generate_world(config: WorldConfig | None = None) -> WorldState:
    """Generate a deterministic, grounded natural Earth world (no city or buildings)."""
    cfg = config or WorldConfig()
    rng = random.Random(cfg.seed)
    w, h = cfg.width, cfg.height

    elev_scale = 0.085
    moist_scale = 0.075
    forest_scale = 0.13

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

    _carve_stream(elevation, moisture, w, h, rng, cfg.water_level)

    # First pass: classify base terrain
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

    # Smooth shoreline: ensure any land tile directly adjacent to water becomes shore if low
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

    trail_cells = _carve_dirt_trail(terrain_grid, w, h, rng)

    # Second pass: place grounded ecological features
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
                    # Woodland groves cluster where forest noise is high
                    tree_prob = cfg.tree_density * (1.85 if f_val > 0.54 else 0.18)
                    roll = rng.random()
                    if roll < tree_prob:
                        feature = FeatureType.PINE_TREE if e > 0.63 else FeatureType.OAK_TREE
                    elif roll < tree_prob + 0.045 and f_val > 0.48:
                        feature = FeatureType.BERRY_BUSH if m > 0.52 else FeatureType.BUSH
                    elif roll < tree_prob + 0.052 and f_val > 0.62:
                        feature = FeatureType.FALLEN_LOG
                    elif roll < tree_prob + 0.11 and f_val < 0.45:
                        feature = FeatureType.WILDFLOWERS
                elif terrain is TerrainType.FIELD:
                    roll = rng.random()
                    if roll < cfg.tree_density * 0.12:
                        feature = FeatureType.OAK_TREE
                    elif roll < cfg.tree_density * 0.12 + 0.025:
                        feature = FeatureType.BUSH
                    elif roll < cfg.tree_density * 0.12 + 0.16:
                        feature = FeatureType.WILDFLOWERS
                elif terrain is TerrainType.ROCKY_GROUND:
                    roll = rng.random()
                    if roll < cfg.rock_density * 6.5:
                        feature = FeatureType.BOULDER
                    elif roll < cfg.rock_density * 6.5 + cfg.tree_density * 0.35:
                        feature = FeatureType.PINE_TREE
                elif terrain is TerrainType.SHORE:
                    if rng.random() < cfg.rock_density * 1.4:
                        feature = FeatureType.BOULDER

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

    return WorldState(config=cfg, tiles=tiles, tick=0, agents=[])
