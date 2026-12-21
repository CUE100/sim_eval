from __future__ import annotations

from dataclasses import dataclass

from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    name: str
    width: int
    height: int
    start_hour: float
    water_level: float
    tree_density: float
    rock_density: float
    description: str


SCENARIOS: dict[str, ScenarioSpec] = {
    "balanced": ScenarioSpec(
        name="balanced",
        width=64,
        height=64,
        start_hour=15.0,
        water_level=0.28,
        tree_density=0.22,
        rock_density=0.055,
        description="Compact 64x64 arena starting at 15:00 with guaranteed biome resources near center.",
    ),
    "asymmetric": ScenarioSpec(
        name="asymmetric",
        width=64,
        height=64,
        start_hour=15.0,
        water_level=0.28,
        tree_density=0.20,
        rock_density=0.05,
        description="Agents spawn in distinct biome pockets (rock/flint, wood/berries, shore/clay, meadow/herb).",
    ),
    "scarce": ScenarioSpec(
        name="scarce",
        width=48,
        height=48,
        start_hour=16.5,
        water_level=0.20,
        tree_density=0.14,
        rock_density=0.035,
        description="Tighter resource-scarce arena starting near dusk (16:30).",
    ),
    "large": ScenarioSpec(
        name="large",
        width=256,
        height=192,
        start_hour=8.0,
        water_level=0.28,
        tree_density=0.24,
        rock_density=0.035,
        description="Classic full-size 256x192 natural world starting at 08:00.",
    ),
    "regional": ScenarioSpec(
        name="regional",
        width=128,
        height=128,
        start_hour=14.0,
        water_level=0.28,
        tree_density=0.22,
        rock_density=0.045,
        description="Multi-day 128x128 regional world with 4 distant biome hubs (wood, rock/flint, water/clay, fiber/herb).",
    ),
}


def _place_tile(world: WorldState, x: int, y: int, terrain: TerrainType, feature: FeatureType = FeatureType.NONE) -> None:
    if not world.in_bounds(x, y):
        return
    t = world.tile_at(x, y)
    world.tiles[y][x] = Tile(
        x=x,
        y=y,
        terrain=terrain,
        elevation=t.elevation,
        moisture=max(t.moisture, 0.55) if terrain in (TerrainType.GRASS, TerrainType.SHORE) else t.moisture,
        feature=feature,
        variant=t.variant,
    )


def _ensure_balanced_pockets(world: WorldState) -> None:
    cx, cy = world.width // 2, world.height // 2
    # Clear immediate spawn center slightly so agents never spawn trapped.
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if world.in_bounds(cx + dx, cy + dy) and not world.tile_at(cx + dx, cy + dy).walkable:
                _place_tile(world, cx + dx, cy + dy, TerrainType.GRASS, FeatureType.NONE)

    # Guarantee key v1 natural resources within ~5 tiles of center.
    _place_tile(world, cx - 3, cy - 2, TerrainType.GRASS, FeatureType.OAK_TREE)
    _place_tile(world, cx - 2, cy - 2, TerrainType.GRASS, FeatureType.BERRY_BUSH)
    _place_tile(world, cx + 3, cy - 2, TerrainType.ROCKY_GROUND, FeatureType.BOULDER)
    _place_tile(world, cx + 2, cy - 2, TerrainType.ROCKY_GROUND, FeatureType.LOOSE_STONE)
    _place_tile(world, cx - 3, cy + 2, TerrainType.GRASS, FeatureType.BUSH)
    _place_tile(world, cx - 2, cy + 2, TerrainType.GRASS, FeatureType.WILDFLOWERS)
    _place_tile(world, cx + 3, cy + 2, TerrainType.SHORE, FeatureType.NONE)
    _place_tile(world, cx + 4, cy + 2, TerrainType.SHALLOW_WATER, FeatureType.NONE)


def build_scenario_world(
    scenario: str = "balanced",
    *,
    seed: int = 42,
    width: int | None = None,
    height: int | None = None,
    agents: int = 2,
) -> tuple[WorldState, list[tuple[int, int]]]:
    spec = SCENARIOS.get(scenario)
    if spec is None:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from: {', '.join(sorted(SCENARIOS))}")
    cfg = WorldConfig(
        width=width or spec.width,
        height=height or spec.height,
        seed=seed,
        water_level=spec.water_level,
        tree_density=spec.tree_density,
        rock_density=spec.rock_density,
        start_time_s=spec.start_hour * 3600.0,
    )
    world = generate_world(cfg)
    cx, cy = world.width // 2, world.height // 2

    if spec.name == "balanced":
        from city_eval.sim.agent import find_spawn_positions

        _ensure_balanced_pockets(world)
        spawns = find_spawn_positions(world, count=max(1, agents))
        return world, spawns

    if spec.name == "asymmetric":
        # Spawns sit ~4-6 tiles apart so agents start within vision_radius=7 while still owning distinct pockets.
        for dy in range(-2, 3):
            for dx in range(-3, 4):
                _place_tile(world, cx + dx, cy + dy, TerrainType.GRASS, FeatureType.NONE)
        pockets: list[tuple[int, int]] = [
            (cx - 2, cy - 2),  # wood & berries pocket
            (cx + 2, cy - 2),  # rock, boulder & flint pocket
            (cx + 2, cy + 2),  # water & clay shore pocket
            (cx - 2, cy + 2),  # meadow, bush fiber & wildflowers herb pocket
        ]
        # Pocket 0: wood & berries
        _place_tile(world, cx - 3, cy - 2, TerrainType.GRASS, FeatureType.OAK_TREE)
        _place_tile(world, cx - 2, cy - 3, TerrainType.GRASS, FeatureType.BERRY_BUSH)
        _place_tile(world, cx - 3, cy - 3, TerrainType.GRASS, FeatureType.FALLEN_LOG)
        # Pocket 1: stone & flint
        _place_tile(world, cx + 3, cy - 2, TerrainType.ROCKY_GROUND, FeatureType.BOULDER)
        _place_tile(world, cx + 2, cy - 3, TerrainType.ROCKY_GROUND, FeatureType.LOOSE_STONE)
        _place_tile(world, cx + 3, cy - 3, TerrainType.ROCKY_GROUND, FeatureType.NONE)
        # Pocket 2: water & clay shore
        _place_tile(world, cx + 3, cy + 2, TerrainType.SHORE, FeatureType.NONE)
        _place_tile(world, cx + 4, cy + 2, TerrainType.SHALLOW_WATER, FeatureType.NONE)
        _place_tile(world, cx + 2, cy + 3, TerrainType.SHORE, FeatureType.NONE)
        # Pocket 3: fiber & herbs
        _place_tile(world, cx - 3, cy + 2, TerrainType.GRASS, FeatureType.BUSH)
        _place_tile(world, cx - 2, cy + 3, TerrainType.GRASS, FeatureType.WILDFLOWERS)
        _place_tile(world, cx - 3, cy + 3, TerrainType.GRASS, FeatureType.BUSH)

        spawns = [pockets[i % len(pockets)] for i in range(max(1, agents))]
        return world, spawns

    if spec.name == "regional":
        # 4 distinct resource regions ~16-24 tiles apart for multi-day trade routes, outposts, and relay caches.
        regions: list[tuple[int, int]] = [
            (cx - 10, cy - 8),  # timber & berry hub
            (cx + 10, cy - 8),  # stone & flint ridge
            (cx + 10, cy + 8),  # river clay shore
            (cx - 10, cy + 8),  # meadow, fiber & herb hub
        ]
        for rx, ry in regions:
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    _place_tile(world, rx + dx, ry + dy, TerrainType.GRASS, FeatureType.NONE)
        # Hub 0: timber & berries
        _place_tile(world, cx - 12, cy - 9, TerrainType.GRASS, FeatureType.OAK_TREE)
        _place_tile(world, cx - 11, cy - 9, TerrainType.GRASS, FeatureType.PINE_TREE)
        _place_tile(world, cx - 12, cy - 8, TerrainType.GRASS, FeatureType.BERRY_BUSH)
        _place_tile(world, cx - 11, cy - 7, TerrainType.GRASS, FeatureType.BERRY_BUSH)
        _place_tile(world, cx - 10, cy - 10, TerrainType.GRASS, FeatureType.FALLEN_LOG)
        # Hub 1: stone & flint ridge
        _place_tile(world, cx + 11, cy - 9, TerrainType.ROCKY_GROUND, FeatureType.BOULDER)
        _place_tile(world, cx + 12, cy - 8, TerrainType.ROCKY_GROUND, FeatureType.BOULDER)
        _place_tile(world, cx + 10, cy - 9, TerrainType.ROCKY_GROUND, FeatureType.LOOSE_STONE)
        _place_tile(world, cx + 11, cy - 7, TerrainType.ROCKY_GROUND, FeatureType.NONE)
        # Hub 2: river clay shore
        _place_tile(world, cx + 11, cy + 9, TerrainType.SHORE, FeatureType.NONE)
        _place_tile(world, cx + 12, cy + 9, TerrainType.SHALLOW_WATER, FeatureType.NONE)
        _place_tile(world, cx + 12, cy + 8, TerrainType.SHALLOW_WATER, FeatureType.NONE)
        _place_tile(world, cx + 10, cy + 9, TerrainType.SHORE, FeatureType.NONE)
        # Hub 3: meadow, fiber & herbs
        _place_tile(world, cx - 11, cy + 9, TerrainType.GRASS, FeatureType.BUSH)
        _place_tile(world, cx - 12, cy + 8, TerrainType.GRASS, FeatureType.WILDFLOWERS)
        _place_tile(world, cx - 10, cy + 9, TerrainType.GRASS, FeatureType.WILDFLOWERS)
        _place_tile(world, cx - 11, cy + 7, TerrainType.GRASS, FeatureType.BUSH)
        # Dirt trails connecting center crossroads to regional hubs.
        for s in range(-10, 11):
            _place_tile(world, cx + s, cy, TerrainType.DIRT_PATH, FeatureType.NONE)
        for s in range(-8, 9):
            _place_tile(world, cx, cy + s, TerrainType.DIRT_PATH, FeatureType.NONE)

        # Spread 1..N agents around the hubs cleanly.
        spawns: list[tuple[int, int]] = []
        offsets = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, -1)]
        for i in range(max(1, agents)):
            hx, hy = regions[i % len(regions)]
            ox, oy = offsets[(i // len(regions)) % len(offsets)]
            spawns.append((hx + ox, hy + oy))
        return world, spawns

    from city_eval.sim.agent import find_spawn_positions

    spawns = find_spawn_positions(world, count=max(1, agents))
    return world, spawns
