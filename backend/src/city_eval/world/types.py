from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
import json
from typing import Any


class TerrainType(StrEnum):
    DEEP_WATER = "deep_water"
    SHALLOW_WATER = "shallow_water"
    SHORE = "shore"
    GRASS = "grass"
    FIELD = "field"
    DIRT_PATH = "dirt_path"
    ROCKY_GROUND = "rocky_ground"


class FeatureType(StrEnum):
    NONE = "none"
    OAK_TREE = "oak_tree"
    PINE_TREE = "pine_tree"
    BUSH = "bush"
    BERRY_BUSH = "berry_bush"
    BOULDER = "boulder"
    LOOSE_STONE = "loose_stone"
    FALLEN_LOG = "fallen_log"
    THORN_BRAMBLE = "thorn_bramble"
    WILDFLOWERS = "wildflowers"


TERRAIN_WALKABLE: dict[TerrainType, bool] = {
    TerrainType.DEEP_WATER: False,
    TerrainType.SHALLOW_WATER: False,
    TerrainType.SHORE: True,
    TerrainType.GRASS: True,
    TerrainType.FIELD: True,
    TerrainType.DIRT_PATH: True,
    TerrainType.ROCKY_GROUND: True,
}

TERRAIN_MOVE_COST: dict[TerrainType, float] = {
    TerrainType.DEEP_WATER: float("inf"),
    TerrainType.SHALLOW_WATER: float("inf"),
    TerrainType.SHORE: 1.25,
    TerrainType.GRASS: 1.0,
    TerrainType.FIELD: 1.1,
    TerrainType.DIRT_PATH: 0.85,
    TerrainType.ROCKY_GROUND: 1.4,
}

FEATURE_BLOCKS_MOVEMENT: dict[FeatureType, bool] = {
    FeatureType.NONE: False,
    FeatureType.OAK_TREE: True,
    FeatureType.PINE_TREE: True,
    FeatureType.BUSH: True,
    FeatureType.BERRY_BUSH: True,
    FeatureType.BOULDER: True,
    FeatureType.LOOSE_STONE: False,
    FeatureType.FALLEN_LOG: True,
    FeatureType.THORN_BRAMBLE: False,
    FeatureType.WILDFLOWERS: False,
}

FEATURE_BLOCKS_SIGHT: dict[FeatureType, bool] = {
    FeatureType.NONE: False,
    FeatureType.OAK_TREE: True,
    FeatureType.PINE_TREE: True,
    FeatureType.BUSH: False,
    FeatureType.BERRY_BUSH: False,
    FeatureType.BOULDER: True,
    FeatureType.LOOSE_STONE: False,
    FeatureType.FALLEN_LOG: False,
    FeatureType.THORN_BRAMBLE: False,
    FeatureType.WILDFLOWERS: False,
}

FEATURE_HAZARD_DAMAGE: dict[FeatureType, float] = {
    FeatureType.THORN_BRAMBLE: 8.0,
}


@dataclass(frozen=True, slots=True)
class Position:
    x: int
    y: int

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y}


@dataclass(frozen=True, slots=True)
class WorldConfig:
    width: int = 256
    height: int = 192
    seed: int = 42
    water_level: float = 0.28
    field_threshold: float = 0.56
    tree_density: float = 0.24
    rock_density: float = 0.035
    start_time_s: float = 8.0 * 3600.0

    def __post_init__(self) -> None:
        if self.width < 12 or self.height < 12:
            raise ValueError("World dimensions must be at least 12x12.")
        if not (0.05 <= self.water_level <= 0.6):
            raise ValueError("water_level must be between 0.05 and 0.6.")
        if not (0.0 <= self.tree_density <= 0.8):
            raise ValueError("tree_density must be between 0.0 and 0.8.")
        if self.start_time_s < 0.0:
            raise ValueError("start_time_s must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "water_level": self.water_level,
            "field_threshold": self.field_threshold,
            "tree_density": self.tree_density,
            "rock_density": self.rock_density,
            "start_time_s": self.start_time_s,
        }


@dataclass(frozen=True, slots=True)
class Tile:
    x: int
    y: int
    terrain: TerrainType
    elevation: float
    moisture: float
    feature: FeatureType = FeatureType.NONE
    variant: int = 0

    @property
    def walkable(self) -> bool:
        return TERRAIN_WALKABLE[self.terrain] and not FEATURE_BLOCKS_MOVEMENT[self.feature]

    @property
    def blocks_sight(self) -> bool:
        return FEATURE_BLOCKS_SIGHT[self.feature]

    @property
    def hazard_damage(self) -> float:
        return FEATURE_HAZARD_DAMAGE.get(self.feature, 0.0)

    @property
    def move_cost(self) -> float | None:
        return TERRAIN_MOVE_COST[self.terrain] if self.walkable else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "terrain": self.terrain.value,
            "elevation": round(self.elevation, 4),
            "moisture": round(self.moisture, 4),
            "feature": self.feature.value,
            "variant": self.variant,
            "walkable": self.walkable,
            "blocks_sight": self.blocks_sight,
            "hazard_damage": self.hazard_damage,
            "move_cost": self.move_cost,
        }


@dataclass(slots=True)
class WorldState:
    config: WorldConfig
    tiles: list[list[Tile]]
    world_time_s: float = 8.0 * 3600.0
    agents: list[dict[str, Any]] = field(default_factory=list)

    @property
    def width(self) -> int:
        return self.config.width

    @property
    def height(self) -> int:
        return self.config.height

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def tile_at(self, x: int, y: int) -> Tile:
        if not self.in_bounds(x, y):
            raise IndexError(f"Position ({x}, {y}) is outside world bounds {self.width}x{self.height}.")
        return self.tiles[y][x]

    def summary(self) -> dict[str, Any]:
        terrain_counts: dict[str, int] = {t.value: 0 for t in TerrainType}
        feature_counts: dict[str, int] = {f.value: 0 for f in FeatureType if f is not FeatureType.NONE}
        walkable_tiles = 0

        for row in self.tiles:
            for tile in row:
                terrain_counts[tile.terrain.value] += 1
                if tile.feature is not FeatureType.NONE:
                    feature_counts[tile.feature.value] += 1
                if tile.walkable:
                    walkable_tiles += 1

        total = self.width * self.height
        return {
            "total_tiles": total,
            "walkable_tiles": walkable_tiles,
            "walkable_ratio": round(walkable_tiles / total, 4),
            "terrain_counts": terrain_counts,
            "feature_counts": feature_counts,
        }

    def content_hash(self) -> str:
        """Deterministic SHA-256 hash of config + terrain/feature layout."""
        h = hashlib.sha256()
        h.update(json.dumps(self.config.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for row in self.tiles:
            line = ";".join(
                f"{t.terrain.value}:{t.feature.value}:{t.variant}:{round(t.elevation, 4)}:{round(t.moisture, 4)}"
                for t in row
            )
            h.update(line.encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "0.3.0",
            "world_hash": self.content_hash(),
            "world_time_s": round(self.world_time_s, 1),
            "config": self.config.to_dict(),
            "summary": self.summary(),
            "tiles": [[tile.to_dict() for tile in row] for row in self.tiles],
            "agents": self.agents,
        }
