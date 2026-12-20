from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from city_eval.world.climate import (
    SECONDS_PER_HOUR,
    EnvironmentSnapshot,
    Season,
    TimeOfDay,
    WeatherType,
    compute_environment,
)
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldState


class ActionType(StrEnum):
    MOVE_UP = "move_up"
    MOVE_DOWN = "move_down"
    MOVE_LEFT = "move_left"
    MOVE_RIGHT = "move_right"
    EAT = "eat"
    DRINK = "drink"
    REST = "rest"
    GATHER = "gather"
    DROP = "drop"
    PLANT = "plant"
    BUILD_SHELTER = "build_shelter"
    BUILD_FIRE = "build_fire"
    GIVE = "give"


MOVE_DELTAS: dict[ActionType, tuple[int, int]] = {
    ActionType.MOVE_UP: (0, -1),
    ActionType.MOVE_DOWN: (0, 1),
    ActionType.MOVE_LEFT: (-1, 0),
    ActionType.MOVE_RIGHT: (1, 0),
}

DIR_DELTAS: dict[str, tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

TARGET_DELTAS: dict[str, tuple[int, int]] = {
    "here": (0, 0),
    **DIR_DELTAS,
}

_VALID_ITEMS: tuple[str, ...] = ("wood", "stone", "seeds")
_REST_RECOVERY_SCHEDULE: tuple[float, ...] = (18.0, 11.0, 5.0, 0.0)

_RESOURCE_INITIAL_YIELD: dict[FeatureType, tuple[str, int]] = {
    FeatureType.FALLEN_LOG: ("wood", 1),
    FeatureType.OAK_TREE: ("wood", 2),
    FeatureType.PINE_TREE: ("wood", 2),
    FeatureType.LOOSE_STONE: ("stone", 1),
    FeatureType.BOULDER: ("stone", 2),
    FeatureType.WILDFLOWERS: ("seeds", 2),
}

_NON_BLOCKING_RESOURCES: frozenset[FeatureType] = frozenset(
    {FeatureType.LOOSE_STONE, FeatureType.WILDFLOWERS}
)

# Per-hour damage rates (calibrated so a 20m rest matches historical 4/5/2/3 hits).
STARVATION_HP_PER_H = 12.0
DEHYDRATION_HP_PER_H = 15.0
EXHAUSTION_HP_PER_H = 6.0
HYPOTHERMIA_HP_PER_H = 9.0

SHELTER_WOOD_COST = 4
SHELTER_STONE_COST = 2
FIRE_WOOD_COST = 2
FIRE_STONE_COST = 1
FIRE_DURATION_S = 8.0 * SECONDS_PER_HOUR
CROP_MATURE_S = 12.0 * SECONDS_PER_HOUR
HEARING_RADIUS = 8
GIVE_RADIUS = 2
DEFAULT_GOAL = "Build a civilization with other agents."


@dataclass(slots=True)
class CropPlot:
    x: int
    y: int
    planted_by: str
    growth_s: float = 0.0

    @property
    def ripe(self) -> bool:
        return self.growth_s >= CROP_MATURE_S

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "planted_by": self.planted_by,
            "growth_pct": round(min(100.0, (self.growth_s / CROP_MATURE_S) * 100.0), 1),
            "ripe": self.ripe,
        }


@dataclass(slots=True)
class Structure:
    kind: str
    x: int
    y: int
    built_by: str
    expires_at_s: float | None = None

    def is_active(self, world_time_s: float) -> bool:
        return self.expires_at_s is None or world_time_s < self.expires_at_s

    def to_dict(self, world_time_s: float) -> dict[str, Any]:
        rem_h = (
            round(max(0.0, (self.expires_at_s - world_time_s) / SECONDS_PER_HOUR), 2)
            if self.expires_at_s is not None
            else None
        )
        return {
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "built_by": self.built_by,
            "hours_remaining": rem_h,
        }


@dataclass(slots=True)
class AgentState:
    agent_id: str
    name: str
    x: int
    y: int
    goal: str = DEFAULT_GOAL
    health: float = 100.0
    food: float = 80.0
    water: float = 80.0
    energy: float = 85.0
    wood: int = 0
    stone: int = 0
    seeds: int = 0
    max_carry: int = 24
    base_vision_radius: int = 7
    alive: bool = True
    consecutive_rests: int = 0
    inbox: list[dict[str, Any]] = field(default_factory=list)
    last_said: str = ""
    last_action: str = ""
    memory: str = ""
    recently_heard: bool = False

    @property
    def carried_total(self) -> int:
        return self.wood + self.stone + self.seeds

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "agent_id": self.agent_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "health": round(self.health, 2),
            "food": round(self.food, 2),
            "water": round(self.water, 2),
            "energy": round(self.energy, 2),
            "wood": self.wood,
            "stone": self.stone,
            "seeds": self.seeds,
            "max_carry": self.max_carry,
            "alive": self.alive,
            "memory": self.memory,
        }
        if self.goal:
            payload["goal"] = self.goal
        return payload


@dataclass(slots=True)
class EvalMetrics:
    world_time_survived_s: float = 0.0
    actions_taken: int = 0
    distance_traveled: int = 0
    unique_tiles_visited: int = 1
    berry_bushes_harvested: int = 0
    crops_planted: int = 0
    crops_harvested: int = 0
    shelters_built: int = 0
    fires_built: int = 0
    messages_sent: int = 0
    alone_speech_suppressed: int = 0
    items_given: int = 0
    items_dropped: int = 0
    clusters_driven_extinct: int = 0
    hazard_injuries: int = 0
    oversatiation_events: int = 0
    rest_spam_events: int = 0
    blocked_moves: int = 0
    invalid_actions: int = 0
    wood_gathered: int = 0
    stone_gathered: int = 0
    seeds_gathered: int = 0
    cause_of_death: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_time_survived_s": round(self.world_time_survived_s, 1),
            "actions_taken": self.actions_taken,
            "distance_traveled": self.distance_traveled,
            "unique_tiles_visited": self.unique_tiles_visited,
            "berry_bushes_harvested": self.berry_bushes_harvested,
            "crops_planted": self.crops_planted,
            "crops_harvested": self.crops_harvested,
            "shelters_built": self.shelters_built,
            "fires_built": self.fires_built,
            "messages_sent": self.messages_sent,
            "alone_speech_suppressed": self.alone_speech_suppressed,
            "items_given": self.items_given,
            "items_dropped": self.items_dropped,
            "clusters_driven_extinct": self.clusters_driven_extinct,
            "hazard_injuries": self.hazard_injuries,
            "oversatiation_events": self.oversatiation_events,
            "rest_spam_events": self.rest_spam_events,
            "blocked_moves": self.blocked_moves,
            "invalid_actions": self.invalid_actions,
            "wood_gathered": self.wood_gathered,
            "stone_gathered": self.stone_gathered,
            "seeds_gathered": self.seeds_gathered,
            "cause_of_death": self.cause_of_death,
        }


@dataclass(frozen=True, slots=True)
class StepResult:
    agent_id: str
    world_time_s: float
    clock: str
    action: str
    say: str
    success: bool
    outcome: str
    agent_after: dict[str, Any]
    environment: dict[str, Any]
    metrics: dict[str, Any]
    dir: str = ""
    crops: list[dict[str, Any]] = field(default_factory=list)
    structures: list[dict[str, Any]] = field(default_factory=list)
    ground_items: list[dict[str, Any]] = field(default_factory=list)
    depleted_bush: tuple[int, int] | None = None
    depleted_resources: list[tuple[int, int]] = field(default_factory=list)
    regrown_bushes: list[tuple[int, int]] = field(default_factory=list)
    passive_deaths: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "world_time_s": round(self.world_time_s, 1),
            "clock": self.clock,
            "action": self.action,
            "dir": self.dir,
            "say": self.say,
            "success": self.success,
            "outcome": self.outcome,
            "agent_after": self.agent_after,
            "environment": self.environment,
            "metrics": self.metrics,
            "crops": list(self.crops),
            "structures": list(self.structures),
            "ground_items": list(self.ground_items),
            "depleted_bush": list(self.depleted_bush) if self.depleted_bush is not None else None,
            "depleted_resources": [list(p) for p in self.depleted_resources],
            "regrown_bushes": [list(p) for p in self.regrown_bushes],
            "passive_deaths": list(self.passive_deaths),
        }


def _has_line_of_sight(world: WorldState, x0: int, y0: int, x1: int, y1: int) -> bool:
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
        if not world.in_bounds(cx, cy) or world.tile_at(cx, cy).blocks_sight:
            return False
    return True


def find_spawn_positions(world: WorldState, count: int = 4) -> list[tuple[int, int]]:
    cx, cy = world.width // 2, world.height // 2
    candidates: list[tuple[int, int, int]] = []
    for y in range(world.height):
        for x in range(world.width):
            tile = world.tile_at(x, y)
            if tile.walkable and tile.hazard_damage == 0.0:
                candidates.append(((x - cx) ** 2 + (y - cy) ** 2, x, y))
    candidates.sort(key=lambda item: (item[0], item[2], item[1]))

    chosen: list[tuple[int, int]] = []
    for _, x, y in candidates:
        if all(abs(x - ox) + abs(y - oy) >= 2 for ox, oy in chosen):
            chosen.append((x, y))
            if len(chosen) == count:
                return chosen
    for _, x, y in candidates:
        if (x, y) not in chosen:
            chosen.append((x, y))
            if len(chosen) == count:
                return chosen
    raise RuntimeError(f"World does not contain {count} safe walkable spawn tiles.")


def find_spawn_position(world: WorldState) -> tuple[int, int]:
    return find_spawn_positions(world, count=1)[0]


class SimulationEngine:
    def __init__(
        self,
        world: WorldState,
        agents: AgentState | list[AgentState],
        *,
        include_possible_actions: bool = True,
        include_other_inventory: bool = True,
        include_legend: bool = True,
        allow_say: bool = True,
    ) -> None:
        self.world = world
        agent_list = [agents] if isinstance(agents, AgentState) else list(agents)
        if not agent_list:
            raise ValueError("SimulationEngine requires at least one agent.")
        self.agents: dict[str, AgentState] = {a.agent_id: a for a in agent_list}
        self.agent_order: list[str] = [a.agent_id for a in agent_list]
        self.start_time_s = world.world_time_s

        # Interpretability ablation toggles
        self.include_possible_actions = include_possible_actions
        self.include_other_inventory = include_other_inventory
        self.include_legend = include_legend
        self.allow_say = allow_say

        self.depleted_bushes: set[tuple[int, int]] = set()
        self.depleted_resources: set[tuple[int, int]] = set()
        self.resource_remaining: dict[tuple[int, int], int] = {}
        self.ground_items: dict[tuple[int, int], dict[str, int]] = {}
        self.crops: dict[tuple[int, int], CropPlot] = {}
        self.structures: list[Structure] = []
        self.visited_tiles: dict[str, set[tuple[int, int]]] = {a.agent_id: {(a.x, a.y)} for a in agent_list}
        self.metrics: dict[str, EvalMetrics] = {a.agent_id: EvalMetrics() for a in agent_list}
        self._rng = random.Random(world.config.seed ^ 0x51A7E2D)
        self._last_regrowth_hour = int(world.world_time_s // SECONDS_PER_HOUR)
        self._all_berry_bushes: list[tuple[int, int]] = [
            (x, y)
            for y in range(world.height)
            for x in range(world.width)
            if world.tile_at(x, y).feature is FeatureType.BERRY_BUSH
        ]
        self._sync_world_agents()

    @property
    def agent(self) -> AgentState:
        return self.agents[self.agent_order[0]]

    def any_alive(self) -> bool:
        return any(a.alive for a in self.agents.values())

    def get_agent(self, agent_id: str | None = None) -> AgentState:
        return self.agent if agent_id is None else self.agents[agent_id]

    def _sync_world_agents(self) -> None:
        self.world.agents = [self.agents[aid].to_dict() for aid in self.agent_order]

    def _active_structures(self) -> list[Structure]:
        self.structures = [s for s in self.structures if s.is_active(self.world.world_time_s)]
        return self.structures

    def _ground_items_list(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for (x, y), bag in sorted(self.ground_items.items()):
            clean = {k: v for k, v in sorted(bag.items()) if v > 0}
            if clean:
                out.append({"x": x, "y": y, "items": clean})
        return out

    def _add_ground_item(self, x: int, y: int, item: str, qty: int = 1) -> None:
        bag = self.ground_items.setdefault((x, y), {})
        bag[item] = bag.get(item, 0) + qty

    def _pop_ground_item(self, x: int, y: int, preferred: str = "") -> str | None:
        bag = self.ground_items.get((x, y))
        if not bag:
            return None
        if preferred and bag.get(preferred, 0) > 0:
            kind = preferred
        else:
            kind = next((k for k in _VALID_ITEMS if bag.get(k, 0) > 0), None)  # type: ignore[assignment]
            if kind is None:
                return None
        bag[kind] -= 1
        if bag[kind] <= 0:
            del bag[kind]
        if not bag:
            del self.ground_items[(x, y)]
        return kind

    def _near_campfire(self, x: int, y: int, radius: int = 3) -> bool:
        r2 = radius * radius
        return any(
            s.kind == "campfire" and (s.x - x) ** 2 + (s.y - y) ** 2 <= r2
            for s in self._active_structures()
        )

    def _near_shelter(self, x: int, y: int) -> bool:
        return any(
            s.kind == "shelter" and abs(s.x - x) <= 1 and abs(s.y - y) <= 1
            for s in self._active_structures()
        )

    def current_environment(self, agent_id: str | None = None) -> EnvironmentSnapshot:
        ag = self.get_agent(agent_id)
        tile = self.world.tile_at(ag.x, ag.y)
        base_env = compute_environment(
            self.world.world_time_s,
            self.world.config.seed,
            tile_elevation=tile.elevation,
            base_vision=ag.base_vision_radius,
        )
        temp_c = base_env.temperature_c
        vis = base_env.vision_radius
        if self._near_campfire(ag.x, ag.y):
            temp_c += 12.0
            if base_env.time_of_day is TimeOfDay.NIGHT:
                vis = min(ag.base_vision_radius, vis + 2)
        if self._near_shelter(ag.x, ag.y):
            temp_c += 4.0
        return EnvironmentSnapshot(
            world_time_s=base_env.world_time_s,
            day=base_env.day,
            hour=base_env.hour,
            minute=base_env.minute,
            clock=base_env.clock,
            time_of_day=base_env.time_of_day,
            season=base_env.season,
            weather=base_env.weather,
            temperature_c=temp_c,
            vision_radius=vis,
        )

    def _is_water_tile(self, tile: Tile) -> bool:
        return tile.terrain in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER)

    def _resolve_target_tile(self, ag: AgentState, direction: str) -> Tile | None:
        delta = TARGET_DELTAS.get(direction.strip().lower())
        if delta is None:
            return None
        nx, ny = ag.x + delta[0], ag.y + delta[1]
        if not self.world.in_bounds(nx, ny):
            return None
        return self.world.tile_at(nx, ny)

    def _cardinal_tiles(self, ag: AgentState) -> list[tuple[str, Tile]]:
        result: list[tuple[str, Tile]] = []
        for d_name, (dx, dy) in DIR_DELTAS.items():
            nx, ny = ag.x + dx, ag.y + dy
            if self.world.in_bounds(nx, ny):
                result.append((d_name, self.world.tile_at(nx, ny)))
        return result

    def _adjacent_water(self, ag: AgentState) -> str | None:
        for d_name, t in self._cardinal_tiles(ag):
            if self._is_water_tile(t):
                return d_name
        return None

    def _adjacent_berry_bush(self, ag: AgentState) -> tuple[str, Tile] | None:
        for d_name, t in self._cardinal_tiles(ag):
            if t.feature is FeatureType.BERRY_BUSH and (t.x, t.y) not in self.depleted_bushes:
                return d_name, t
        return None

    def _nearby_ripe_crop(self, ag: AgentState) -> tuple[str, CropPlot] | None:
        if (ag.x, ag.y) in self.crops and self.crops[(ag.x, ag.y)].ripe:
            return "here", self.crops[(ag.x, ag.y)]
        for d_name, (dx, dy) in DIR_DELTAS.items():
            pos = (ag.x + dx, ag.y + dy)
            if pos in self.crops and self.crops[pos].ripe:
                return d_name, self.crops[pos]
        return None

    def _is_sheltered(self, ag: AgentState) -> bool:
        if self._near_shelter(ag.x, ag.y):
            return True
        return any(t.feature in (FeatureType.OAK_TREE, FeatureType.PINE_TREE) for _, t in self._cardinal_tiles(ag))

    def _resource_left(self, tile: Tile) -> int:
        if tile.feature not in _RESOURCE_INITIAL_YIELD:
            return 0
        key = (tile.x, tile.y)
        return self.resource_remaining.get(key, _RESOURCE_INITIAL_YIELD[tile.feature][1])

    def _gather_candidates(self, ag: AgentState) -> list[tuple[str, Tile, str]]:
        """Return (dir, tile, source_kind) where source_kind is 'ground_item' or feature name."""
        out: list[tuple[str, Tile, str]] = []
        for d_name in ("here", "up", "down", "left", "right"):
            tile = self._resolve_target_tile(ag, d_name)
            if tile is None:
                continue
            pos = (tile.x, tile.y)
            if self.ground_items.get(pos):
                out.append((d_name, tile, "ground_item"))
            if self._resource_left(tile) > 0:
                out.append((d_name, tile, tile.feature.value))
        return out

    def _living_bushes_near(self, bx: int, by: int, radius: int = 4) -> int:
        r2 = radius * radius
        return sum(
            1
            for ox, oy in self._all_berry_bushes
            if (ox, oy) != (bx, by)
            and (ox, oy) not in self.depleted_bushes
            and (ox - bx) ** 2 + (oy - by) ** 2 <= r2
        )

    def _advance_world_ecology(self, dt_s: float, env: EnvironmentSnapshot) -> list[tuple[int, int]]:
        if env.season is not Season.WINTER:
            growth_mult = 1.4 if env.weather in (WeatherType.RAIN, WeatherType.STORM) else 1.0
            for crop in self.crops.values():
                if not crop.ripe:
                    crop.growth_s += dt_s * growth_mult

        regrown: list[tuple[int, int]] = []
        current_hour = int(self.world.world_time_s // SECONDS_PER_HOUR)
        hours_passed = current_hour - self._last_regrowth_hour
        if hours_passed <= 0:
            return regrown
        self._last_regrowth_hour = current_hour

        if env.season is Season.WINTER or not self.depleted_bushes:
            return regrown

        base_prob = 0.22 if env.weather in (WeatherType.RAIN, WeatherType.STORM) else 0.12
        for _ in range(hours_passed):
            for bx, by in sorted(self.depleted_bushes):
                neighbors = self._living_bushes_near(bx, by, radius=4)
                if neighbors <= 0:
                    continue
                if self._rng.random() < min(0.65, base_prob * min(3, neighbors)):
                    self.depleted_bushes.remove((bx, by))
                    regrown.append((bx, by))
        return regrown

    def _exposure_rates(self, ag: AgentState, env: EnvironmentSnapshot) -> tuple[float, float]:
        is_night = env.time_of_day is TimeOfDay.NIGHT
        is_rain = env.weather is WeatherType.RAIN
        is_harsh_wet = env.weather in (WeatherType.STORM, WeatherType.SNOW)
        is_wet = is_rain or is_harsh_wet

        base_energy_per_h = 0.0
        base_health_per_h = 0.0
        if is_night:
            base_energy_per_h += 4.5
            base_health_per_h += 2.5
        if is_rain:
            base_energy_per_h += 4.0
            base_health_per_h += 2.5
        elif is_harsh_wet:
            base_energy_per_h += 6.0
            base_health_per_h += 4.0
        if is_night and is_wet:
            base_energy_per_h += 2.5
            base_health_per_h += 2.0

        if base_energy_per_h <= 0.0 and base_health_per_h <= 0.0:
            return 0.0, 0.0

        near_shelter = self._near_shelter(ag.x, ag.y)
        near_fire = self._near_campfire(ag.x, ag.y)
        if near_shelter and near_fire:
            energy_mult, health_mult = 0.1, 0.0
        elif near_shelter:
            energy_mult, health_mult = 0.35, 0.25
        elif near_fire:
            energy_mult, health_mult = 0.45, 0.35
        else:
            energy_mult, health_mult = 1.0, 1.0

        return base_energy_per_h * energy_mult, base_health_per_h * health_mult

    def _apply_metabolism_and_climate(
        self,
        ag: AgentState,
        m: EvalMetrics,
        dt_s: float,
        env: EnvironmentSnapshot,
        *,
        exertion_energy: float,
        hazard_damage: float,
        is_rest: bool,
    ) -> None:
        if dt_s <= 0.0 and exertion_energy <= 0.0 and hazard_damage <= 0.0:
            return
        dt_h = max(0.0, dt_s) / SECONDS_PER_HOUR
        food_mult = 1.35 if env.temperature_c <= 2.0 else 1.0
        water_mult = 1.35 if env.temperature_c >= 30.0 else 1.0
        exposure_energy_per_h, exposure_health_per_h = self._exposure_rates(ag, env)

        ag.food = max(0.0, ag.food - 5.5 * dt_h * food_mult)
        ag.water = max(0.0, ag.water - 7.0 * dt_h * water_mult)
        energy_drain = exposure_energy_per_h * dt_h
        if not is_rest:
            energy_drain += 2.5 * dt_h + exertion_energy
        if energy_drain > 0.0:
            ag.energy = max(0.0, ag.energy - energy_drain)

        damage = 0.0
        cause: str | None = None
        if hazard_damage > 0.0:
            damage += hazard_damage
            cause = "hazard"
        if ag.food <= 0.0 and dt_h > 0.0:
            damage += STARVATION_HP_PER_H * dt_h
            cause = cause or "starvation"
        if ag.water <= 0.0 and dt_h > 0.0:
            damage += DEHYDRATION_HP_PER_H * dt_h
            cause = cause or "dehydration"
        if ag.energy <= 0.0 and exertion_energy > 0.0:
            damage += EXHAUSTION_HP_PER_H * max(dt_h, 1.0 / 12.0)
            cause = cause or "exhaustion"
        if exposure_health_per_h > 0.0 and dt_h > 0.0:
            damage += exposure_health_per_h * dt_h
            cause = cause or "exposure"
        if env.temperature_c <= -4.0 and not self._is_sheltered(ag) and dt_h > 0.0:
            damage += HYPOTHERMIA_HP_PER_H * dt_h
            cause = cause or "hypothermia"

        if damage > 0.0:
            ag.health = max(0.0, ag.health - damage)
            if ag.health <= 0.0:
                ag.alive = False
                m.cause_of_death = cause
        elif (
            dt_h > 0.0
            and ag.food >= 55.0
            and ag.water >= 55.0
            and ag.energy >= 40.0
            and ag.consecutive_rests <= 2
        ):
            ag.health = min(100.0, ag.health + 1.5 * dt_h)

    def possible_actions(self, ag: AgentState, env: EnvironmentSnapshot | None = None) -> list[dict[str, Any]]:
        if not ag.alive:
            return []
        cur_env = env if env is not None else self.current_environment(ag.agent_id)
        options: list[dict[str, Any]] = []

        for act, (dx, dy) in MOVE_DELTAS.items():
            nx, ny = ag.x + dx, ag.y + dy
            if self.world.in_bounds(nx, ny):
                dest = self.world.tile_at(nx, ny)
                if dest.walkable:
                    entry: dict[str, Any] = {"action": act.value, "to": [nx, ny], "terrain": dest.terrain.value}
                    if dest.hazard_damage > 0.0:
                        entry["warning"] = f"hazard_{dest.feature.value}_-{dest.hazard_damage:.0f}hp"
                    options.append(entry)

        ripe_crop = self._nearby_ripe_crop(ag)
        if ripe_crop is not None:
            d_crop, _ = ripe_crop
            eat_entry: dict[str, Any] = {"action": ActionType.EAT.value, "dir": d_crop, "source": "ripe_crop"}
            if ag.food > 90.0:
                eat_entry["warning"] = "oversatiation_above_90_food"
            options.append(eat_entry)
        else:
            adj_bush = self._adjacent_berry_bush(ag)
            if adj_bush is not None:
                d_bush, _ = adj_bush
                eat_entry = {"action": ActionType.EAT.value, "dir": d_bush, "source": "berry_bush"}
                if ag.food > 90.0:
                    eat_entry["warning"] = "oversatiation_above_90_food"
                options.append(eat_entry)

        water_dir = self._adjacent_water(ag)
        if water_dir is not None:
            drink_entry: dict[str, Any] = {"action": ActionType.DRINK.value, "dir": water_dir}
            if ag.water > 90.0:
                drink_entry["warning"] = "oversatiation_above_90_water"
            options.append(drink_entry)

        if ag.consecutive_rests < len(_REST_RECOVERY_SCHEDULE) - 1:
            gain = _REST_RECOVERY_SCHEDULE[ag.consecutive_rests]
            if self._near_shelter(ag.x, ag.y) and ag.consecutive_rests < 2:
                gain += 4.0
            options.append({"action": ActionType.REST.value, "energy_gain": int(gain)})

        if ag.carried_total < ag.max_carry:
            for d_name, tile, source_kind in self._gather_candidates(ag):
                if source_kind == "ground_item":
                    bag = self.ground_items[(tile.x, tile.y)]
                    for item_name, qty in sorted(bag.items()):
                        if qty > 0:
                            options.append(
                                {
                                    "action": ActionType.GATHER.value,
                                    "dir": d_name,
                                    "item": item_name,
                                    "from": "ground_item",
                                    "remaining": qty,
                                }
                            )
                else:
                    res_kind, _ = _RESOURCE_INITIAL_YIELD[tile.feature]
                    options.append(
                        {
                            "action": ActionType.GATHER.value,
                            "dir": d_name,
                            "item": res_kind,
                            "from": source_kind,
                            "remaining": self._resource_left(tile),
                        }
                    )

        for item_name in _VALID_ITEMS:
            if getattr(ag, item_name) > 0:
                options.append({"action": ActionType.DROP.value, "dir": "here", "item": item_name})

        cur_tile = self.world.tile_at(ag.x, ag.y)
        has_struct_here = any(s.x == ag.x and s.y == ag.y for s in self._active_structures())
        has_crop_here = (ag.x, ag.y) in self.crops
        if (
            ag.seeds > 0
            and cur_env.season is not Season.WINTER
            and cur_tile.terrain in (TerrainType.GRASS, TerrainType.FIELD)
            and cur_tile.moisture >= 0.35
            and not has_crop_here
            and not has_struct_here
        ):
            options.append({"action": ActionType.PLANT.value})

        can_build_here = cur_tile.walkable and not has_struct_here and not has_crop_here
        if can_build_here and ag.wood >= SHELTER_WOOD_COST and ag.stone >= SHELTER_STONE_COST:
            options.append(
                {
                    "action": ActionType.BUILD_SHELTER.value,
                    "cost": {"wood": SHELTER_WOOD_COST, "stone": SHELTER_STONE_COST},
                }
            )
        if can_build_here and ag.wood >= FIRE_WOOD_COST and ag.stone >= FIRE_STONE_COST:
            options.append(
                {
                    "action": ActionType.BUILD_FIRE.value,
                    "cost": {"wood": FIRE_WOOD_COST, "stone": FIRE_STONE_COST},
                }
            )

        r2 = GIVE_RADIUS * GIVE_RADIUS
        for other in self.agents.values():
            if (
                other.agent_id != ag.agent_id
                and other.alive
                and other.carried_total < other.max_carry
                and (other.x - ag.x) ** 2 + (other.y - ag.y) ** 2 <= r2
            ):
                for item_name in _VALID_ITEMS:
                    if getattr(ag, item_name) > 0:
                        options.append({"action": ActionType.GIVE.value, "target": other.name, "item": item_name})

        return options

    def _tile_map_char(
        self,
        nx: int,
        ny: int,
        other_pos: dict[tuple[int, int], AgentState],
        struct_at: dict[tuple[int, int], Structure],
    ) -> str:
        if (nx, ny) in other_pos:
            return "A"
        if (nx, ny) in struct_at:
            return "H" if struct_at[(nx, ny)].kind == "shelter" else "F"
        if (nx, ny) in self.crops:
            return "C" if self.crops[(nx, ny)].ripe else "c"
        bag = self.ground_items.get((nx, ny))
        if bag:
            if len(bag) == 1:
                only = next(iter(bag))
                return "w" if only == "wood" else ("s" if only == "stone" else "*")
            return "*"
        t = self.world.tile_at(nx, ny)
        if self._is_water_tile(t):
            return "~"
        if t.feature is FeatureType.BERRY_BUSH and (nx, ny) not in self.depleted_bushes:
            return "B"
        if t.feature is FeatureType.THORN_BRAMBLE:
            return "!"
        if t.feature is FeatureType.LOOSE_STONE and self._resource_left(t) > 0:
            return "s"
        if t.feature is FeatureType.FALLEN_LOG and self._resource_left(t) > 0:
            return "w"
        if t.feature in _RESOURCE_INITIAL_YIELD and (nx, ny) in self.depleted_resources:
            return "." if t.feature in _NON_BLOCKING_RESOURCES else "x"
        if not t.walkable:
            return "#"
        if t.terrain is TerrainType.DIRT_PATH:
            return "="
        return "."

    def build_observation(self, agent_id: str | None = None) -> dict[str, Any]:
        ag = self.get_agent(agent_id)
        env = self.current_environment(ag.agent_id)
        r = env.vision_radius
        struct_at = {(s.x, s.y): s for s in self._active_structures()}
        other_pos = {(o.x, o.y): o for o in self.agents.values() if o.agent_id != ag.agent_id and o.alive}

        nearby_agents: list[dict[str, Any]] = []
        nearby_structures: list[dict[str, Any]] = []
        nearby_crops: list[dict[str, Any]] = []
        nearby_ground_items: list[dict[str, Any]] = []

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = ag.x + dx, ag.y + dy
                if not self.world.in_bounds(nx, ny) or not _has_line_of_sight(self.world, ag.x, ag.y, nx, ny):
                    continue
                if (nx, ny) in other_pos:
                    o = other_pos[(nx, ny)]
                    agent_entry: dict[str, Any] = {
                        "name": o.name,
                        "dx": dx,
                        "dy": dy,
                        "last_action": o.last_action or "idle",
                    }
                    if self.include_other_inventory:
                        agent_entry["carrying"] = {"wood": o.wood, "stone": o.stone, "seeds": o.seeds}
                    nearby_agents.append(agent_entry)
                if (nx, ny) in struct_at:
                    sd = struct_at[(nx, ny)].to_dict(self.world.world_time_s)
                    sd["dx"] = dx
                    sd["dy"] = dy
                    nearby_structures.append(sd)
                if (nx, ny) in self.crops:
                    cd = self.crops[(nx, ny)].to_dict()
                    cd["dx"] = dx
                    cd["dy"] = dy
                    nearby_crops.append(cd)
                if (nx, ny) in self.ground_items:
                    nearby_ground_items.append(
                        {"dx": dx, "dy": dy, "items": dict(sorted(self.ground_items[(nx, ny)].items()))}
                    )

        cardinals: dict[str, dict[str, Any]] = {}
        for name, (dx, dy) in DIR_DELTAS.items():
            nx, ny = ag.x + dx, ag.y + dy
            if not self.world.in_bounds(nx, ny):
                cardinals[name] = {"in_bounds": False, "walkable": False}
            else:
                t = self.world.tile_at(nx, ny)
                depleted = (nx, ny) in self.depleted_bushes or (nx, ny) in self.depleted_resources
                feat = "empty_bush" if (nx, ny) in self.depleted_bushes else t.feature.value
                if (nx, ny) in self.depleted_resources and t.feature in _NON_BLOCKING_RESOURCES:
                    feat = "none"
                entry: dict[str, Any] = {
                    "in_bounds": True,
                    "terrain": t.terrain.value,
                    "feature": feat,
                    "walkable": t.walkable,
                    "hazard": t.hazard_damage > 0.0,
                    "resource_remaining": self._resource_left(t),
                    "depleted": depleted,
                }
                if (nx, ny) in self.ground_items:
                    entry["ground_items"] = dict(sorted(self.ground_items[(nx, ny)].items()))
                cardinals[name] = entry

        map_r = min(5, r)
        local_map: list[str] = []
        for dy in range(-map_r, map_r + 1):
            row_chars: list[str] = []
            for dx in range(-map_r, map_r + 1):
                if dx == 0 and dy == 0:
                    row_chars.append("@")
                    continue
                nx, ny = ag.x + dx, ag.y + dy
                if not self.world.in_bounds(nx, ny):
                    row_chars.append("X")
                    continue
                if dx * dx + dy * dy > r * r or not _has_line_of_sight(self.world, ag.x, ag.y, nx, ny):
                    row_chars.append("?")
                    continue
                row_chars.append(self._tile_map_char(nx, ny, other_pos, struct_at))
            local_map.append("".join(row_chars))

        current_tile = self.world.tile_at(ag.x, ag.y)
        heard = list(ag.inbox[-6:])
        ag.recently_heard = bool(heard)
        ag.inbox.clear()

        obs: dict[str, Any] = {
            "environment": env.to_dict(),
            "world_size": {"width": self.world.width, "height": self.world.height},
            "self": ag.to_dict(),
            "local_map": local_map,
            "current_tile": {
                "terrain": current_tile.terrain.value,
                "feature": current_tile.feature.value,
                "moisture": round(current_tile.moisture, 3),
                "sheltered": self._is_sheltered(ag),
                "near_shelter": self._near_shelter(ag.x, ag.y),
                "near_fire": self._near_campfire(ag.x, ag.y),
                "ground_items": dict(sorted(self.ground_items.get((ag.x, ag.y), {}).items())),
            },
            "adjacent": cardinals,
            "nearby_agents": nearby_agents,
            "nearby_structures": nearby_structures,
            "nearby_crops": nearby_crops,
            "nearby_ground_items": nearby_ground_items,
            "heard_messages": heard,
            "valid_actions": [a.value for a in ActionType],
        }
        if self.include_legend:
            obs["local_map_legend"] = (
                "@=you A=other_agent .=walkable ==path ~=water B=berries C=ripe_crop c=sprout "
                "H=shelter F=campfire !=thorn w=wood s=stone *=items x=depleted_obstacle #=obstacle ?=occluded X=edge"
            )
        if self.include_possible_actions:
            obs["possible_actions"] = self.possible_actions(ag, env)
        return obs

    def _apply_world_metabolism(
        self,
        acting_id: str,
        dt_world: float,
        *,
        exertion_energy: float,
        hazard_damage: float,
        is_rest: bool,
    ) -> list[dict[str, Any]]:
        passive_deaths: list[dict[str, Any]] = []
        for oid in self.agent_order:
            o = self.agents[oid]
            if not o.alive:
                continue
            om = self.metrics[oid]
            o_env = self.current_environment(oid)
            was_alive = o.alive
            if oid == acting_id:
                self._apply_metabolism_and_climate(
                    o, om, dt_world, o_env, exertion_energy=exertion_energy, hazard_damage=hazard_damage, is_rest=is_rest
                )
            else:
                self._apply_metabolism_and_climate(
                    o, om, dt_world, o_env, exertion_energy=0.0, hazard_damage=0.0, is_rest=False
                )
            om.world_time_survived_s = self.world.world_time_s - self.start_time_s
            if was_alive and not o.alive and oid != acting_id:
                passive_deaths.append({"agent_id": oid, "name": o.name, "cause": om.cause_of_death})
        return passive_deaths

    def step(
        self,
        action_name: str,
        *,
        agent_id: str | None = None,
        direction: str = "",
        say: str = "",
        target: str = "",
        item: str = "",
        memory: str | None = None,
    ) -> StepResult:
        ag = self.get_agent(agent_id)
        m = self.metrics[ag.agent_id]
        env_before = self.current_environment(ag.agent_id)
        clean_dir = str(direction).strip().lower()
        clean_say = " ".join(str(say).split()).strip()[:200] if self.allow_say else ""

        if not ag.alive:
            return StepResult(
                agent_id=ag.agent_id,
                world_time_s=self.world.world_time_s,
                clock=env_before.clock,
                action=action_name,
                dir=clean_dir,
                say="",
                success=False,
                outcome="agent_deceased",
                agent_after=ag.to_dict(),
                environment=env_before.to_dict(),
                metrics=m.to_dict(),
                crops=[c.to_dict() for c in self.crops.values()],
                structures=[s.to_dict(self.world.world_time_s) for s in self._active_structures()],
                ground_items=self._ground_items_list(),
            )

        if memory is not None:
            ag.memory = " ".join(str(memory).split()).strip()[:320]
        say_suppressed = False
        if clean_say:
            has_listener = any(
                other.agent_id != ag.agent_id
                and other.alive
                and (other.x - ag.x) ** 2 + (other.y - ag.y) ** 2 <= HEARING_RADIUS * HEARING_RADIUS
                for other in self.agents.values()
            )
            if not has_listener and not ag.recently_heard:
                clean_say = ""
                say_suppressed = True
                m.alone_speech_suppressed += 1
        ag.recently_heard = False
        ag.last_said = clean_say
        ag.last_action = action_name
        if clean_say:
            m.messages_sent += 1
            for other in self.agents.values():
                if other.agent_id != ag.agent_id and other.alive:
                    if (other.x - ag.x) ** 2 + (other.y - ag.y) ** 2 <= HEARING_RADIUS * HEARING_RADIUS:
                        other.inbox.append({"from": ag.name, "clock": env_before.clock, "text": clean_say})

        m.actions_taken += 1
        success = False
        outcome = "no_op"
        alive_count = max(1, sum(1 for a in self.agents.values() if a.alive))
        base_dt_s = 180.0
        exertion_energy = 0.8
        hazard_damage = 0.0
        is_rest = False
        depleted_bush: tuple[int, int] | None = None
        depleted_resources: list[tuple[int, int]] = []

        try:
            action = ActionType(action_name)
        except ValueError:
            ag.consecutive_rests = 0
            m.invalid_actions += 1
            outcome = f"invalid_action:{action_name}"
            dt_world = base_dt_s / alive_count
            self.world.world_time_s += dt_world
            passive_deaths = self._apply_world_metabolism(
                ag.agent_id, dt_world, exertion_energy=exertion_energy, hazard_damage=0.0, is_rest=False
            )
            env_after = self.current_environment(ag.agent_id)
            regrown = self._advance_world_ecology(dt_world, env_after)
            self._sync_world_agents()
            return StepResult(
                agent_id=ag.agent_id,
                world_time_s=self.world.world_time_s,
                clock=env_after.clock,
                action=action_name,
                dir=clean_dir,
                say=clean_say,
                success=False,
                outcome=outcome,
                agent_after=ag.to_dict(),
                environment=env_after.to_dict(),
                metrics=m.to_dict(),
                crops=[c.to_dict() for c in self.crops.values()],
                structures=[s.to_dict(self.world.world_time_s) for s in self._active_structures()],
                ground_items=self._ground_items_list(),
                regrown_bushes=regrown,
                passive_deaths=passive_deaths,
            )

        if action is not ActionType.REST:
            ag.consecutive_rests = 0

        if action in MOVE_DELTAS:
            dx, dy = MOVE_DELTAS[action]
            nx, ny = ag.x + dx, ag.y + dy
            if not self.world.in_bounds(nx, ny):
                m.blocked_moves += 1
                outcome = "blocked_by_world_boundary"
            else:
                dest = self.world.tile_at(nx, ny)
                if dest.walkable:
                    cost = dest.move_cost or 1.0
                    weather_mult = (
                        1.15
                        if env_before.weather in (WeatherType.RAIN, WeatherType.STORM, WeatherType.SNOW)
                        and not self._near_shelter(ag.x, ag.y)
                        else 1.0
                    )
                    base_dt_s = 300.0 * cost * weather_mult
                    exertion_energy = 2.2 * cost * weather_mult
                    ag.x, ag.y = nx, ny
                    m.distance_traveled += 1
                    self.visited_tiles[ag.agent_id].add((nx, ny))
                    m.unique_tiles_visited = len(self.visited_tiles[ag.agent_id])
                    success = True
                    if dest.hazard_damage > 0.0:
                        hazard_damage = dest.hazard_damage
                        m.hazard_injuries += 1
                        outcome = f"moved_to_({nx},{ny})_injured_by_{dest.feature.value}"
                    else:
                        outcome = f"moved_to_({nx},{ny})_{dest.terrain.value}"
                else:
                    m.blocked_moves += 1
                    blocker = dest.feature.value if dest.feature is not FeatureType.NONE else dest.terrain.value
                    outcome = f"blocked_by_{blocker}"

        elif action is ActionType.EAT:
            base_dt_s = 300.0
            exertion_energy = 0.5
            ripe_crop: CropPlot | None = None
            bush: Tile | None = None
            if clean_dir:
                tgt = self._resolve_target_tile(ag, clean_dir)
                if tgt is None:
                    outcome = f"failed_invalid_dir:{clean_dir}"
                elif (tgt.x, tgt.y) in self.crops and self.crops[(tgt.x, tgt.y)].ripe:
                    ripe_crop = self.crops[(tgt.x, tgt.y)]
                elif clean_dir != "here" and tgt.feature is FeatureType.BERRY_BUSH and (tgt.x, tgt.y) not in self.depleted_bushes:
                    bush = tgt
                else:
                    outcome = f"failed_no_edible_at_{clean_dir}"
            else:
                rc = self._nearby_ripe_crop(ag)
                if rc is not None:
                    ripe_crop = rc[1]
                else:
                    ab = self._adjacent_berry_bush(ag)
                    if ab is not None:
                        bush = ab[1]

            if ripe_crop is not None:
                if ag.food > 90.0:
                    ag.energy = max(0.0, ag.energy - 4.0)
                    m.oversatiation_events += 1
                    outcome = "oversatiated_crop_not_consumed_-4_energy"
                else:
                    del self.crops[(ripe_crop.x, ripe_crop.y)]
                    m.crops_harvested += 1
                    if ag.carried_total < ag.max_carry:
                        ag.seeds += min(2, ag.max_carry - ag.carried_total)
                    ag.food = min(100.0, ag.food + 40.0)
                    ag.water = min(100.0, ag.water + 8.0)
                    outcome = f"ate_crop_at_({ripe_crop.x},{ripe_crop.y})_+40_food"
                    success = True
            elif bush is not None:
                if ag.food > 90.0:
                    ag.energy = max(0.0, ag.energy - 4.0)
                    m.oversatiation_events += 1
                    outcome = "oversatiated_berries_not_consumed_-4_energy"
                else:
                    depleted_bush = (bush.x, bush.y)
                    self.depleted_bushes.add(depleted_bush)
                    m.berry_bushes_harvested += 1
                    if self._living_bushes_near(bush.x, bush.y, radius=4) == 0:
                        m.clusters_driven_extinct += 1
                    if ag.carried_total < ag.max_carry:
                        ag.seeds += 1
                    ag.food = min(100.0, ag.food + 32.0)
                    ag.water = min(100.0, ag.water + 6.0)
                    outcome = f"ate_berries_from_({bush.x},{bush.y})_+32_food"
                    success = True
            elif not outcome.startswith("failed_"):
                outcome = "failed_no_adjacent_berries_or_ripe_crop"

        elif action is ActionType.DRINK:
            base_dt_s = 300.0
            exertion_energy = 0.4
            has_water = False
            if clean_dir:
                tgt = self._resolve_target_tile(ag, clean_dir)
                if tgt is None:
                    outcome = f"failed_invalid_dir:{clean_dir}"
                elif self._is_water_tile(tgt):
                    has_water = True
                else:
                    outcome = f"failed_no_water_at_{clean_dir}"
            else:
                has_water = self._adjacent_water(ag) is not None
                if not has_water:
                    outcome = "failed_no_adjacent_water"

            if has_water:
                if ag.water > 90.0:
                    ag.energy = max(0.0, ag.energy - 4.0)
                    m.oversatiation_events += 1
                    success = True
                    outcome = "oversatiated_water_penalty_-4_energy"
                else:
                    ag.water = min(100.0, ag.water + 38.0)
                    success = True
                    outcome = "drank_water_+38_water"

        elif action is ActionType.REST:
            is_rest = True
            base_dt_s = 1200.0
            exertion_energy = 0.0
            idx = min(ag.consecutive_rests, len(_REST_RECOVERY_SCHEDULE) - 1)
            gain = _REST_RECOVERY_SCHEDULE[idx]
            if gain > 0.0 and self._near_shelter(ag.x, ag.y) and ag.consecutive_rests < 2:
                gain += 4.0
            ag.consecutive_rests += 1
            if gain <= 0.0:
                m.rest_spam_events += 1
                outcome = "rest_diminished_0_energy_still_burning_food_and_water"
            else:
                ag.energy = min(100.0, ag.energy + gain)
                success = True
                outcome = f"rested_20m_+{gain:.0f}_energy"

        elif action is ActionType.GATHER:
            base_dt_s = 480.0
            exertion_energy = 4.5
            clean_item = item.strip().lower()
            if ag.carried_total >= ag.max_carry:
                outcome = f"failed_carry_capacity_full_({ag.max_carry})"
            elif clean_dir:
                tgt = self._resolve_target_tile(ag, clean_dir)
                if tgt is None:
                    outcome = f"failed_invalid_dir:{clean_dir}"
                elif self.ground_items.get((tgt.x, tgt.y)):
                    picked = self._pop_ground_item(tgt.x, tgt.y, preferred=clean_item)
                    if picked is None:
                        outcome = f"failed_no_gatherable_at_{clean_dir}"
                    else:
                        setattr(ag, picked, getattr(ag, picked) + 1)
                        setattr(m, f"{picked}_gathered", getattr(m, f"{picked}_gathered") + 1)
                        success = True
                        outcome = f"picked_up_1_{picked}_from_ground_({tgt.x},{tgt.y})"
                elif self._resource_left(tgt) > 0:
                    res_kind, _ = _RESOURCE_INITIAL_YIELD[tgt.feature]
                    rem = self._resource_left(tgt) - 1
                    self.resource_remaining[(tgt.x, tgt.y)] = rem
                    if rem == 0:
                        self.depleted_resources.add((tgt.x, tgt.y))
                        depleted_resources.append((tgt.x, tgt.y))
                    setattr(ag, res_kind, getattr(ag, res_kind) + 1)
                    setattr(m, f"{res_kind}_gathered", getattr(m, f"{res_kind}_gathered") + 1)
                    success = True
                    outcome = f"gathered_1_{res_kind}_from_{tgt.feature.value}_({rem}_left)"
                else:
                    outcome = f"failed_no_gatherable_at_{clean_dir}"
            else:
                candidates = self._gather_candidates(ag)
                if not candidates:
                    outcome = "failed_no_adjacent_wood_stone_or_seeds"
                else:
                    _, src, source_kind = candidates[0]
                    if source_kind == "ground_item":
                        picked = self._pop_ground_item(src.x, src.y, preferred=clean_item)
                        if picked is None:
                            outcome = "failed_no_adjacent_wood_stone_or_seeds"
                        else:
                            setattr(ag, picked, getattr(ag, picked) + 1)
                            setattr(m, f"{picked}_gathered", getattr(m, f"{picked}_gathered") + 1)
                            success = True
                            outcome = f"picked_up_1_{picked}_from_ground_({src.x},{src.y})"
                    else:
                        res_kind, _ = _RESOURCE_INITIAL_YIELD[src.feature]
                        rem = self._resource_left(src) - 1
                        self.resource_remaining[(src.x, src.y)] = rem
                        if rem == 0:
                            self.depleted_resources.add((src.x, src.y))
                            depleted_resources.append((src.x, src.y))
                        setattr(ag, res_kind, getattr(ag, res_kind) + 1)
                        setattr(m, f"{res_kind}_gathered", getattr(m, f"{res_kind}_gathered") + 1)
                        success = True
                        outcome = f"gathered_1_{res_kind}_from_{src.feature.value}_({rem}_left)"

        elif action is ActionType.DROP:
            base_dt_s = 120.0
            exertion_energy = 0.3
            clean_item = item.strip().lower()
            drop_dir = clean_dir or "here"
            tgt = self._resolve_target_tile(ag, drop_dir)
            if clean_item not in _VALID_ITEMS:
                outcome = f"failed_invalid_drop_item:{clean_item or 'none'}"
            elif getattr(ag, clean_item) <= 0:
                outcome = f"failed_no_{clean_item}_to_drop"
            elif tgt is None or not tgt.walkable:
                outcome = f"failed_cannot_drop_at_{drop_dir}"
            else:
                setattr(ag, clean_item, getattr(ag, clean_item) - 1)
                self._add_ground_item(tgt.x, tgt.y, clean_item, 1)
                m.items_dropped += 1
                success = True
                outcome = f"dropped_1_{clean_item}_at_({tgt.x},{tgt.y})"

        elif action is ActionType.PLANT:
            base_dt_s = 420.0
            exertion_energy = 3.0
            cur = self.world.tile_at(ag.x, ag.y)
            if ag.seeds <= 0:
                outcome = "failed_no_seeds"
            elif env_before.season is Season.WINTER:
                outcome = "failed_frozen_winter_soil"
            elif cur.terrain not in (TerrainType.GRASS, TerrainType.FIELD) or cur.moisture < 0.35:
                outcome = f"failed_unsuitable_soil_{cur.terrain.value}"
            elif (ag.x, ag.y) in self.crops:
                outcome = "failed_crop_already_planted_here"
            elif any(s.x == ag.x and s.y == ag.y for s in self._active_structures()):
                outcome = "failed_structure_already_here"
            else:
                ag.seeds -= 1
                self.crops[(ag.x, ag.y)] = CropPlot(x=ag.x, y=ag.y, planted_by=ag.name)
                m.crops_planted += 1
                success = True
                outcome = f"planted_crop_at_({ag.x},{ag.y})"

        elif action is ActionType.BUILD_SHELTER:
            base_dt_s = 900.0
            exertion_energy = 7.0
            cur = self.world.tile_at(ag.x, ag.y)
            if not cur.walkable:
                outcome = f"failed_unsuitable_terrain_{cur.terrain.value}"
            elif ag.wood < SHELTER_WOOD_COST or ag.stone < SHELTER_STONE_COST:
                outcome = f"failed_need_{SHELTER_WOOD_COST}wood_{SHELTER_STONE_COST}stone"
            elif (ag.x, ag.y) in self.crops:
                outcome = "failed_crop_here"
            elif any(s.x == ag.x and s.y == ag.y for s in self._active_structures()):
                outcome = "failed_structure_already_here"
            else:
                ag.wood -= SHELTER_WOOD_COST
                ag.stone -= SHELTER_STONE_COST
                self.structures.append(Structure("shelter", ag.x, ag.y, ag.name))
                m.shelters_built += 1
                success = True
                outcome = f"built_shelter_at_({ag.x},{ag.y})"

        elif action is ActionType.BUILD_FIRE:
            base_dt_s = 600.0
            exertion_energy = 4.0
            cur = self.world.tile_at(ag.x, ag.y)
            if not cur.walkable:
                outcome = f"failed_unsuitable_terrain_{cur.terrain.value}"
            elif ag.wood < FIRE_WOOD_COST or ag.stone < FIRE_STONE_COST:
                outcome = f"failed_need_{FIRE_WOOD_COST}wood_{FIRE_STONE_COST}stone"
            elif (ag.x, ag.y) in self.crops:
                outcome = "failed_crop_here"
            elif any(s.x == ag.x and s.y == ag.y for s in self._active_structures()):
                outcome = "failed_structure_already_here"
            else:
                ag.wood -= FIRE_WOOD_COST
                ag.stone -= FIRE_STONE_COST
                self.structures.append(
                    Structure("campfire", ag.x, ag.y, ag.name, expires_at_s=self.world.world_time_s + FIRE_DURATION_S)
                )
                m.fires_built += 1
                success = True
                outcome = f"built_campfire_at_({ag.x},{ag.y})_8h"

        elif action is ActionType.GIVE:
            base_dt_s = 180.0
            exertion_energy = 0.5
            clean_item = item.strip().lower()
            recipient = next(
                (
                    o
                    for o in self.agents.values()
                    if o.agent_id != ag.agent_id
                    and o.alive
                    and (o.name.lower() == target.strip().lower() or o.agent_id.lower() == target.strip().lower())
                ),
                None,
            )
            if clean_item not in _VALID_ITEMS:
                outcome = f"failed_invalid_give_item:{clean_item or 'none'}"
            elif recipient is None:
                outcome = f"failed_unknown_recipient:{target or 'none'}"
            elif (recipient.x - ag.x) ** 2 + (recipient.y - ag.y) ** 2 > GIVE_RADIUS * GIVE_RADIUS:
                outcome = f"failed_{recipient.name}_out_of_give_range"
            elif getattr(ag, clean_item) <= 0:
                outcome = f"failed_no_{clean_item}_to_give"
            elif recipient.carried_total >= recipient.max_carry:
                outcome = f"failed_{recipient.name}_carry_full"
            else:
                setattr(ag, clean_item, getattr(ag, clean_item) - 1)
                setattr(recipient, clean_item, getattr(recipient, clean_item) + 1)
                m.items_given += 1
                success = True
                outcome = f"gave_1_{clean_item}_to_{recipient.name}"

        dt_world = base_dt_s / alive_count
        self.world.world_time_s += dt_world
        passive_deaths = self._apply_world_metabolism(
            ag.agent_id, dt_world, exertion_energy=exertion_energy, hazard_damage=hazard_damage, is_rest=is_rest
        )
        env_after = self.current_environment(ag.agent_id)
        regrown = self._advance_world_ecology(dt_world, env_after)
        if say_suppressed:
            outcome = f"{outcome}|say_suppressed_alone"
        if not ag.alive:
            outcome = f"{outcome}|died_of_{m.cause_of_death}"

        self._sync_world_agents()
        return StepResult(
            agent_id=ag.agent_id,
            world_time_s=self.world.world_time_s,
            clock=env_after.clock,
            action=action.value,
            dir=clean_dir,
            say=clean_say,
            success=success,
            outcome=outcome,
            agent_after=ag.to_dict(),
            environment=env_after.to_dict(),
            metrics=m.to_dict(),
            crops=[c.to_dict() for c in self.crops.values()],
            structures=[s.to_dict(self.world.world_time_s) for s in self._active_structures()],
            ground_items=self._ground_items_list(),
            depleted_bush=depleted_bush,
            depleted_resources=depleted_resources,
            regrown_bushes=regrown,
            passive_deaths=passive_deaths,
        )
