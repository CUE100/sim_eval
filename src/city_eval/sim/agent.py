"""Grounded natural-world agent state, line-of-sight observation, and deterministic physics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from city_eval.world.types import FeatureType, TerrainType, Tile, WorldState


class ActionType(StrEnum):
    MOVE_NORTH = "move_north"
    MOVE_SOUTH = "move_south"
    MOVE_EAST = "move_east"
    MOVE_WEST = "move_west"
    DRINK_WATER = "drink_water"
    GATHER_BERRIES = "gather_berries"
    EAT_BERRIES = "eat_berries"
    REST = "rest"


MOVE_DELTAS: dict[ActionType, tuple[int, int]] = {
    ActionType.MOVE_NORTH: (0, -1),
    ActionType.MOVE_SOUTH: (0, 1),
    ActionType.MOVE_EAST: (1, 0),
    ActionType.MOVE_WEST: (-1, 0),
}


@dataclass(slots=True)
class AgentState:
    agent_id: str
    name: str
    x: int
    y: int
    goal: str
    energy: float = 85.0
    hydration: float = 80.0
    berries: int = 0
    vision_radius: int = 5
    recent_events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "goal": self.goal,
            "energy": round(self.energy, 2),
            "hydration": round(self.hydration, 2),
            "berries": self.berries,
            "vision_radius": self.vision_radius,
            "recent_events": list(self.recent_events[-6:]),
        }


@dataclass(frozen=True, slots=True)
class StepResult:
    tick: int
    action: str
    success: bool
    outcome: str
    agent_after: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "action": self.action,
            "success": self.success,
            "outcome": self.outcome,
            "agent_after": self.agent_after,
        }


def _has_line_of_sight(world: WorldState, x0: int, y0: int, x1: int, y1: int) -> bool:
    """Bresenham raycast checking whether intermediate tiles block sight."""
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    cx, cy = x0, y0

    while (cx, cy) != (x1, y1):
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
        if (cx, cy) == (x1, y1):
            return True
        if not world.in_bounds(cx, cy):
            return False
        if world.tile_at(cx, cy).blocks_sight:
            return False
    return True


def find_spawn_position(world: WorldState) -> tuple[int, int]:
    """Deterministically pick the walkable tile closest to the center of the world."""
    cx = world.width // 2
    cy = world.height // 2
    best: tuple[int, int] | None = None
    best_dist = float("inf")
    for y in range(world.height):
        for x in range(world.width):
            tile = world.tile_at(x, y)
            if tile.walkable:
                d = (x - cx) ** 2 + (y - cy) ** 2
                if d < best_dist:
                    best_dist = d
                    best = (x, y)
    if best is None:
        raise RuntimeError("World contains no walkable spawn tiles.")
    return best


class SimulationEngine:
    """Deterministic step-based physics & observation engine for grounded agents."""

    def __init__(self, world: WorldState, agent: AgentState) -> None:
        self.world = world
        self.agent = agent
        self.depleted_bushes: set[tuple[int, int]] = set()
        self._sync_world_agents()

    def _sync_world_agents(self) -> None:
        self.world.agents = [self.agent.to_dict()]

    def _adjacent_tiles(self) -> list[Tile]:
        result: list[Tile] = []
        for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0)):
            nx, ny = self.agent.x + dx, self.agent.y + dy
            if self.world.in_bounds(nx, ny):
                result.append(self.world.tile_at(nx, ny))
        return result

    def build_observation(self) -> dict[str, Any]:
        """Construct the agent's local, line-of-sight-filtered natural observation."""
        r = self.agent.vision_radius
        visible_tiles: list[dict[str, Any]] = []
        notable_nearby: list[dict[str, Any]] = []

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = self.agent.x + dx, self.agent.y + dy
                if not self.world.in_bounds(nx, ny):
                    continue
                if not _has_line_of_sight(self.world, self.agent.x, self.agent.y, nx, ny):
                    continue
                tile = self.world.tile_at(nx, ny)
                depleted = (nx, ny) in self.depleted_bushes
                entry = {
                    "dx": dx,
                    "dy": dy,
                    "x": nx,
                    "y": ny,
                    "terrain": tile.terrain.value,
                    "feature": "empty_bush" if depleted else tile.feature.value,
                    "walkable": tile.walkable,
                    "move_cost": tile.move_cost,
                }
                visible_tiles.append(entry)
                if (
                    tile.terrain in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER, TerrainType.DIRT_PATH)
                    or (tile.feature is FeatureType.BERRY_BUSH and not depleted)
                ):
                    notable_nearby.append(
                        {
                            "dx": dx,
                            "dy": dy,
                            "x": nx,
                            "y": ny,
                            "kind": "berry_bush" if tile.feature is FeatureType.BERRY_BUSH else tile.terrain.value,
                        }
                    )

        cardinals: dict[str, dict[str, Any]] = {}
        for name, (dx, dy) in (
            ("north", (0, -1)),
            ("south", (0, 1)),
            ("east", (1, 0)),
            ("west", (-1, 0)),
        ):
            nx, ny = self.agent.x + dx, self.agent.y + dy
            if not self.world.in_bounds(nx, ny):
                cardinals[name] = {"in_bounds": False, "walkable": False}
            else:
                t = self.world.tile_at(nx, ny)
                cardinals[name] = {
                    "in_bounds": True,
                    "terrain": t.terrain.value,
                    "feature": "empty_bush" if (nx, ny) in self.depleted_bushes else t.feature.value,
                    "walkable": t.walkable,
                    "move_cost": t.move_cost,
                }

        current_tile = self.world.tile_at(self.agent.x, self.agent.y)
        return {
            "tick": self.world.tick,
            "world_size": {"width": self.world.width, "height": self.world.height},
            "agent": self.agent.to_dict(),
            "current_tile": {
                "terrain": current_tile.terrain.value,
                "elevation": round(current_tile.elevation, 3),
                "moisture": round(current_tile.moisture, 3),
            },
            "adjacent": cardinals,
            "notable_visible": notable_nearby[:24],
            "visible_tile_count": len(visible_tiles),
            "valid_actions": [a.value for a in ActionType],
        }

    def step(self, action_name: str) -> StepResult:
        """Apply one action deterministically and advance the world tick."""
        self.world.tick += 1
        self.agent.hydration = max(0.0, self.agent.hydration - 1.5)
        self.agent.energy = max(0.0, self.agent.energy - 0.5)

        try:
            action = ActionType(action_name)
        except ValueError:
            outcome = f"invalid_action:{action_name}"
            self.agent.recent_events.append(f"t={self.world.tick}: {outcome}")
            self._sync_world_agents()
            return StepResult(self.world.tick, action_name, False, outcome, self.agent.to_dict())

        success = False
        outcome = "no_op"

        if action in MOVE_DELTAS:
            dx, dy = MOVE_DELTAS[action]
            nx, ny = self.agent.x + dx, self.agent.y + dy
            if not self.world.in_bounds(nx, ny):
                outcome = "blocked_by_world_boundary"
            else:
                target = self.world.tile_at(nx, ny)
                if not target.walkable:
                    blocker = target.feature.value if target.feature is not FeatureType.NONE else target.terrain.value
                    outcome = f"blocked_by_{blocker}"
                else:
                    cost = target.move_cost or 1.0
                    self.agent.x = nx
                    self.agent.y = ny
                    self.agent.energy = max(0.0, self.agent.energy - 2.0 * cost)
                    success = True
                    outcome = f"moved_to_({nx},{ny})_{target.terrain.value}"

        elif action is ActionType.DRINK_WATER:
            near_water = any(
                t.terrain in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER)
                for t in self._adjacent_tiles()
            )
            if near_water:
                self.agent.hydration = min(100.0, self.agent.hydration + 35.0)
                success = True
                outcome = "drank_water_hydration_restored"
            else:
                outcome = "failed_no_adjacent_water"

        elif action is ActionType.GATHER_BERRIES:
            bush_tile = next(
                (
                    t
                    for t in self._adjacent_tiles()
                    if t.feature is FeatureType.BERRY_BUSH and (t.x, t.y) not in self.depleted_bushes
                ),
                None,
            )
            if bush_tile is not None:
                self.depleted_bushes.add((bush_tile.x, bush_tile.y))
                self.agent.berries += 2
                success = True
                outcome = f"gathered_2_berries_from_({bush_tile.x},{bush_tile.y})"
            else:
                outcome = "failed_no_adjacent_berry_bush"

        elif action is ActionType.EAT_BERRIES:
            if self.agent.berries > 0:
                self.agent.berries -= 1
                self.agent.energy = min(100.0, self.agent.energy + 25.0)
                self.agent.hydration = min(100.0, self.agent.hydration + 5.0)
                success = True
                outcome = "ate_berry_energy_restored"
            else:
                outcome = "failed_no_berries_in_inventory"

        elif action is ActionType.REST:
            self.agent.energy = min(100.0, self.agent.energy + 12.0)
            success = True
            outcome = "rested_energy_restored"

        self.agent.recent_events.append(f"t={self.world.tick}: {action.value} -> {outcome}")
        self._sync_world_agents()
        return StepResult(self.world.tick, action.value, success, outcome, self.agent.to_dict())
