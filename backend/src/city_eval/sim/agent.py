from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from city_eval.world.climate import (
    DAYS_PER_SEASON,
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    EnvironmentSnapshot,
    Season,
    TimeOfDay,
    WeatherType,
    compute_environment,
)
from city_eval.world.registry import WorldRegistry, load_registry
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
    CRAFT = "craft"
    USE = "use"
    BUILD = "build"
    BUILD_SHELTER = "build_shelter"
    BUILD_FIRE = "build_fire"
    DISMANTLE = "dismantle"
    REPAIR = "repair"
    STASH = "stash"
    TAKE = "take"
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

_REST_RECOVERY_SCHEDULE: tuple[float, ...] = (18.0, 11.0, 5.0, 0.0)

_NON_BLOCKING_RESOURCES: frozenset[FeatureType] = frozenset(
    {FeatureType.LOOSE_STONE, FeatureType.WILDFLOWERS}
)

# Per-hour damage rates (calibrated so a 20m rest matches historical 4/5/2/3 hits).
STARVATION_HP_PER_H = 12.0
DEHYDRATION_HP_PER_H = 15.0
EXHAUSTION_HP_PER_H = 6.0
HYPOTHERMIA_HP_PER_H = 9.0

# Legacy constants loaded from structures.json so callers importing them stay in sync.
_DEFAULT_REG = load_registry()
SHELTER_WOOD_COST = int(_DEFAULT_REG.structure_prop("shelter", "cost", {}).get("wood", 4))
SHELTER_STONE_COST = int(_DEFAULT_REG.structure_prop("shelter", "cost", {}).get("stone", 2))
FIRE_WOOD_COST = int(_DEFAULT_REG.structure_prop("campfire", "cost", {}).get("wood", 2))
FIRE_STONE_COST = int(_DEFAULT_REG.structure_prop("campfire", "cost", {}).get("stone", 1))
FIRE_DURATION_S = float(_DEFAULT_REG.structure_prop("campfire", "duration_s", 8.0 * SECONDS_PER_HOUR))
CROP_MATURE_S = 12.0 * SECONDS_PER_HOUR
HEARING_RADIUS = 8
GIVE_RADIUS = 2
DEFAULT_GOAL = ""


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
    storage: dict[str, int] = field(default_factory=dict)
    note: str = ""
    durability: float | None = None

    def is_active(self, world_time_s: float) -> bool:
        if self.durability is not None and self.durability <= 0.0:
            return False
        return self.expires_at_s is None or world_time_s < self.expires_at_s

    def to_dict(self, world_time_s: float) -> dict[str, Any]:
        rem_h = (
            round(max(0.0, (self.expires_at_s - world_time_s) / SECONDS_PER_HOUR), 2)
            if self.expires_at_s is not None
            else None
        )
        payload: dict[str, Any] = {
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "built_by": self.built_by,
            "hours_remaining": rem_h,
        }
        if self.durability is not None:
            payload["durability_pct"] = round(max(0.0, self.durability), 1)
        if self.storage:
            payload["storage"] = dict(sorted((k, v) for k, v in self.storage.items() if v > 0))
        if self.note:
            payload["note"] = self.note
        return payload


class AgentState:
    """Agent state backed by a flexible inventory dict with wood/stone/seeds properties."""

    __slots__ = (
        "agent_id",
        "name",
        "x",
        "y",
        "goal",
        "health",
        "food",
        "water",
        "energy",
        "inventory",
        "max_carry",
        "base_vision_radius",
        "alive",
        "consecutive_rests",
        "inbox",
        "last_said",
        "last_action",
        "memory",
        "recently_heard",
        "item_durability",
        "torch_burn_s",
        "generation",
        "born_at_s",
        "age_days",
    )

    def __init__(
        self,
        agent_id: str,
        name: str,
        x: int,
        y: int,
        goal: str = DEFAULT_GOAL,
        health: float = 100.0,
        food: float = 80.0,
        water: float = 80.0,
        energy: float = 85.0,
        wood: int = 0,
        stone: int = 0,
        seeds: int = 0,
        inventory: dict[str, int] | None = None,
        max_carry: int = 12,
        base_vision_radius: int = 7,
        alive: bool = True,
        consecutive_rests: int = 0,
        inbox: list[dict[str, Any]] | None = None,
        last_said: str = "",
        last_action: str = "",
        memory: str = "",
        recently_heard: bool = False,
        generation: int = 1,
        born_at_s: float = 0.0,
        age_days: float = 0.0,
    ) -> None:
        self.agent_id = agent_id
        self.name = name
        self.x = x
        self.y = y
        self.goal = goal
        self.health = health
        self.food = food
        self.water = water
        self.energy = energy
        self.inventory: dict[str, int] = {}
        self.item_durability: dict[str, int] = {}
        self.torch_burn_s: float = 0.0
        if inventory:
            for k, v in inventory.items():
                if v > 0:
                    self.inventory[k] = int(v)
        if wood:
            self.inventory["wood"] = self.inventory.get("wood", 0) + int(wood)
        if stone:
            self.inventory["stone"] = self.inventory.get("stone", 0) + int(stone)
        if seeds:
            self.inventory["seeds"] = self.inventory.get("seeds", 0) + int(seeds)
        for k, v in self.inventory.items():
            if v > 0:
                max_uses = _DEFAULT_REG.item_prop(k, "max_uses")
                if max_uses is not None:
                    self.item_durability[k] = int(max_uses)
                dur_s = _DEFAULT_REG.item_prop(k, "duration_s")
                if dur_s is not None and k == "torch":
                    self.torch_burn_s = max(self.torch_burn_s, float(dur_s))
        self.max_carry = max_carry
        self.base_vision_radius = base_vision_radius
        self.alive = alive
        self.consecutive_rests = consecutive_rests
        self.inbox: list[dict[str, Any]] = list(inbox) if inbox else []
        self.last_said = last_said
        self.last_action = last_action
        self.memory = memory
        self.recently_heard = recently_heard
        self.generation = int(generation)
        self.born_at_s = float(born_at_s)
        self.age_days = float(age_days)

    def get_item(self, name: str) -> int:
        return self.inventory.get(name, 0)

    def add_item(self, name: str, qty: int = 1) -> None:
        if qty <= 0:
            return
        self.inventory[name] = self.inventory.get(name, 0) + qty
        max_uses = _DEFAULT_REG.item_prop(name, "max_uses")
        if max_uses is not None and name not in self.item_durability:
            self.item_durability[name] = int(max_uses)
        if name == "torch":
            dur_s = _DEFAULT_REG.item_prop("torch", "duration_s")
            if dur_s is not None and self.torch_burn_s <= 0.0:
                self.torch_burn_s = float(dur_s)

    def remove_item(self, name: str, qty: int = 1) -> bool:
        if qty <= 0:
            return True
        have = self.inventory.get(name, 0)
        if have < qty:
            return False
        if have == qty:
            del self.inventory[name]
        else:
            self.inventory[name] = have - qty
        return True

    def _set_item(self, name: str, val: int) -> None:
        if val <= 0:
            self.inventory.pop(name, None)
        else:
            self.inventory[name] = int(val)

    @property
    def wood(self) -> int:
        return self.inventory.get("wood", 0)

    @wood.setter
    def wood(self, val: int) -> None:
        self._set_item("wood", val)

    @property
    def stone(self) -> int:
        return self.inventory.get("stone", 0)

    @stone.setter
    def stone(self, val: int) -> None:
        self._set_item("stone", val)

    @property
    def seeds(self) -> int:
        return self.inventory.get("seeds", 0)

    @seeds.setter
    def seeds(self, val: int) -> None:
        self._set_item("seeds", val)

    @property
    def carried_total(self) -> int:
        return sum(self.inventory.values())

    def effective_max_carry(self, registry: WorldRegistry | None = None) -> int:
        reg = registry or _DEFAULT_REG
        bonus = 0
        for name, qty in self.inventory.items():
            if qty > 0:
                bonus += int(reg.item_prop(name, "carry_bonus", 0)) * qty
        return self.max_carry + bonus

    def to_dict(self, registry: WorldRegistry | None = None, *, compact: bool = False) -> dict[str, Any]:
        eff_cap = self.effective_max_carry(registry)
        inv_clean = dict(sorted((k, v) for k, v in self.inventory.items() if v > 0))
        payload: dict[str, Any] = {
            "agent_id": self.agent_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "health": round(self.health, 2),
            "food": round(self.food, 2),
            "water": round(self.water, 2),
            "energy": round(self.energy, 2),
            "inventory": inv_clean,
            "max_carry": eff_cap,
            "alive": self.alive,
            "memory": self.memory,
        }
        if not compact:
            payload["wood"] = self.wood
            payload["stone"] = self.stone
            payload["seeds"] = self.seeds
        if self.item_durability:
            payload["tool_uses"] = dict(sorted(self.item_durability.items()))
        if self.get_item("torch") > 0 and self.torch_burn_s > 0.0:
            payload["torch_hours_left"] = round(self.torch_burn_s / SECONDS_PER_HOUR, 2)
        if self.goal:
            payload["goal"] = self.goal
        if self.generation > 1 or self.age_days > 0.0:
            payload["generation"] = self.generation
            payload["age_days"] = round(self.age_days, 2)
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
    structures_built: int = 0
    structures_dismantled: int = 0
    structures_repaired: int = 0
    fires_refueled: int = 0
    tools_broken: int = 0
    torches_burned_out: int = 0
    markers_placed: int = 0
    items_crafted: int = 0
    items_used: int = 0
    items_stashed: int = 0
    items_taken: int = 0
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
    other_gathered: int = 0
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
            "structures_built": self.structures_built,
            "structures_dismantled": self.structures_dismantled,
            "structures_repaired": self.structures_repaired,
            "fires_refueled": self.fires_refueled,
            "tools_broken": self.tools_broken,
            "torches_burned_out": self.torches_burned_out,
            "markers_placed": self.markers_placed,
            "items_crafted": self.items_crafted,
            "items_used": self.items_used,
            "items_stashed": self.items_stashed,
            "items_taken": self.items_taken,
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
            "other_gathered": self.other_gathered,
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


def _has_line_of_sight(
    world: WorldState,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    sight_blockers: set[tuple[int, int]] | None = None,
) -> bool:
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
        if sight_blockers and (cx, cy) in sight_blockers:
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
        registry: WorldRegistry | None = None,
        include_possible_actions: bool = True,
        include_other_inventory: bool = True,
        include_legend: bool = True,
        allow_say: bool = True,
        compact_obs: bool = True,
        days_per_season: int = DAYS_PER_SEASON,
        season_offset: int = 0,
        enable_regrowth: bool = True,
        max_lifespan_days: float = 0.0,
        respawn_on_death: bool = False,
    ) -> None:
        self.world = world
        self.registry: WorldRegistry = registry or load_registry()
        agent_list = [agents] if isinstance(agents, AgentState) else list(agents)
        if not agent_list:
            raise ValueError("SimulationEngine requires at least one agent.")
        self.agents: dict[str, AgentState] = {a.agent_id: a for a in agent_list}
        self.agent_order: list[str] = [a.agent_id for a in agent_list]
        self.start_time_s = world.world_time_s
        self.days_per_season = max(1, int(days_per_season))
        self.season_offset = int(season_offset)
        self.enable_regrowth = bool(enable_regrowth)
        self.max_lifespan_days = max(0.0, float(max_lifespan_days))
        self.respawn_on_death = bool(respawn_on_death)
        self.generation_counter: int = max(a.generation for a in agent_list)
        self.spawn_positions: dict[str, tuple[int, int]] = {a.agent_id: (a.x, a.y) for a in agent_list}
        for a in agent_list:
            if a.born_at_s == 0.0:
                a.born_at_s = world.world_time_s

        # Interpretability ablation toggles
        self.include_possible_actions = include_possible_actions
        self.include_other_inventory = include_other_inventory
        self.include_legend = include_legend
        self.allow_say = allow_say
        self.compact_obs = compact_obs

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

    def maybe_respawn_dead_agents(self) -> list[str]:
        """Replace deceased agents with empty-handed next-generation newcomers when enabled."""
        if not self.respawn_on_death:
            return []
        respawned: list[str] = []
        for aid in self.agent_order:
            old = self.agents[aid]
            if old.alive:
                continue
            sx, sy = self.spawn_positions.get(aid, (self.world.width // 2, self.world.height // 2))
            self.generation_counter += 1
            new_gen = old.generation + 1
            fresh = AgentState(
                agent_id=aid,
                name=old.name,
                x=sx,
                y=sy,
                goal=old.goal,
                generation=new_gen,
                born_at_s=self.world.world_time_s,
                age_days=0.0,
            )
            self.agents[aid] = fresh
            self.visited_tiles[aid] = {(sx, sy)}
            self.metrics[aid] = EvalMetrics()
            respawned.append(aid)
        if respawned:
            self._sync_world_agents()
        return respawned

    def get_agent(self, agent_id: str | None = None) -> AgentState:
        return self.agent if agent_id is None else self.agents[agent_id]

    def _sync_world_agents(self) -> None:
        self.world.agents = [self.agents[aid].to_dict(self.registry) for aid in self.agent_order]

    def _active_structures(self) -> list[Structure]:
        self.structures = [s for s in self.structures if s.is_active(self.world.world_time_s)]
        return self.structures

    def _sight_blocking_structures(self) -> set[tuple[int, int]]:
        return {
            (s.x, s.y)
            for s in self._active_structures()
            if bool(self.registry.structure_prop(s.kind, "blocks_sight", False))
        }

    def _is_tile_walkable(self, x: int, y: int) -> bool:
        if not self.world.in_bounds(x, y):
            return False
        if not self.world.tile_at(x, y).walkable:
            return False
        return not any(
            s.x == x and s.y == y and bool(self.registry.structure_prop(s.kind, "solid", False))
            for s in self._active_structures()
        )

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
            kind = next((k for k in sorted(bag) if bag[k] > 0), None)
            if kind is None:
                return None
        bag[kind] -= 1
        if bag[kind] <= 0:
            del bag[kind]
        if not bag:
            del self.ground_items[(x, y)]
        return kind

    def _struct_within(self, x: int, y: int, kind: str) -> Structure | None:
        radius = int(self.registry.structure_prop(kind, "radius", 1))
        metric = str(self.registry.structure_prop(kind, "radius_metric", "chebyshev"))
        for s in self._active_structures():
            if s.kind != kind:
                continue
            dx, dy = s.x - x, s.y - y
            if metric == "euclidean":
                if dx * dx + dy * dy <= radius * radius:
                    return s
            else:
                if abs(dx) <= radius and abs(dy) <= radius:
                    return s
        return None

    def _near_campfire(self, x: int, y: int) -> bool:
        return self._struct_within(x, y, "campfire") is not None

    def _near_shelter(self, x: int, y: int) -> bool:
        for s in self._active_structures():
            if self.registry.structure_prop(s.kind, "exposure_role") != "shelter":
                continue
            radius = int(self.registry.structure_prop(s.kind, "radius", 1))
            if abs(s.x - x) <= radius and abs(s.y - y) <= radius:
                return True
        return False

    def _nearby_structure_with_prop(self, ag: AgentState, prop_name: str, max_dist: int = 1) -> Structure | None:
        for s in self._active_structures():
            if self.registry.structure_prop(s.kind, prop_name, False):
                if abs(s.x - ag.x) <= max_dist and abs(s.y - ag.y) <= max_dist:
                    return s
        return None

    def _has_requirement_nearby(self, ag: AgentState, req: str | None) -> bool:
        if not req:
            return True
        if req == "water":
            return self._adjacent_water(ag) is not None
        return self._struct_within(ag.x, ag.y, req) is not None

    def current_environment(self, agent_id: str | None = None) -> EnvironmentSnapshot:
        ag = self.get_agent(agent_id)
        tile = self.world.tile_at(ag.x, ag.y)
        base_env = compute_environment(
            self.world.world_time_s,
            self.world.config.seed,
            tile_elevation=tile.elevation,
            base_vision=ag.base_vision_radius,
            days_per_season=self.days_per_season,
            season_offset=self.season_offset,
        )
        temp_c = base_env.temperature_c
        vis = base_env.vision_radius
        for kind in self.registry.valid_structures():
            if self._struct_within(ag.x, ag.y, kind) is not None:
                temp_c += float(self.registry.structure_prop(kind, "temp_bonus_c", 0.0))
                vb = int(self.registry.structure_prop(kind, "vision_bonus_night", 0))
                if vb > 0 and base_env.time_of_day is TimeOfDay.NIGHT:
                    vis = min(ag.base_vision_radius, vis + vb)
        # Portable gear effects (e.g., lit torch).
        for item_name, qty in ag.inventory.items():
            if qty > 0:
                temp_c += float(self.registry.item_prop(item_name, "portable_temp_bonus_c", 0.0))
                pvb = int(self.registry.item_prop(item_name, "portable_night_vision_bonus", 0))
                if pvb > 0 and base_env.time_of_day is TimeOfDay.NIGHT:
                    vis = min(ag.base_vision_radius, vis + pvb)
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

    def _tile_gather_options(self, tile: Tile) -> list[tuple[str, int]]:
        """Return [(item_name, remaining_yield)] for a tile from items.json."""
        pos = (tile.x, tile.y)
        if tile.feature is FeatureType.BERRY_BUSH and pos in self.depleted_bushes:
            return []
        opts = self.registry.gatherable_items_for(tile.feature.value, tile.terrain.value)
        if not opts:
            return []
        # Use single node yield pool across the tile's feature/terrain items.
        max_default = max(y for _, y in opts)
        rem = self.resource_remaining.get(pos, max_default)
        if rem <= 0:
            return []
        return [(item_name, rem) for item_name, _ in opts]

    def _resource_left(self, tile: Tile) -> int:
        opts = self._tile_gather_options(tile)
        return opts[0][1] if opts else 0

    def _gather_tool_bonus(self, ag: AgentState, item_name: str) -> tuple[int, float, str | None]:
        bonus = 0
        energy_mult = 1.0
        used_tool: str | None = None
        for owned, qty in ag.inventory.items():
            if qty <= 0:
                continue
            gb = self.registry.item_prop(owned, "gather_bonus") or {}
            if item_name in gb and int(gb[item_name]) > bonus:
                bonus = int(gb[item_name])
                energy_mult = min(energy_mult, float(self.registry.item_prop(owned, "gather_energy_mult", 1.0)))
                used_tool = owned
        return bonus, energy_mult, used_tool

    def _record_gathered_metric(self, m: EvalMetrics, item_name: str, qty: int) -> None:
        if item_name == "wood":
            m.wood_gathered += qty
        elif item_name == "stone":
            m.stone_gathered += qty
        elif item_name == "seeds":
            m.seeds_gathered += qty
        else:
            m.other_gathered += qty

    def _gather_candidates(self, ag: AgentState) -> list[tuple[str, Tile, str, str]]:
        """Return (dir, tile, source_kind, item_name)."""
        out: list[tuple[str, Tile, str, str]] = []
        for d_name in ("here", "up", "down", "left", "right"):
            tile = self._resolve_target_tile(ag, d_name)
            if tile is None:
                continue
            pos = (tile.x, tile.y)
            bag = self.ground_items.get(pos)
            if bag:
                for it, qty in sorted(bag.items()):
                    if qty > 0:
                        out.append((d_name, tile, "ground_item", it))
            for it, _ in self._tile_gather_options(tile):
                src_label = tile.feature.value if tile.feature is not FeatureType.NONE else tile.terrain.value
                out.append((d_name, tile, src_label, it))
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
        dt_h = max(0.0, dt_s) / SECONDS_PER_HOUR
        if env.weather in (WeatherType.RAIN, WeatherType.STORM) and dt_h > 0.0:
            for s in list(self.structures):
                if s.durability is None:
                    continue
                rate_key = "storm_decay_per_h" if env.weather is WeatherType.STORM else "rain_decay_per_h"
                decay = float(self.registry.structure_prop(s.kind, rate_key, 0.0)) * dt_h
                if decay > 0.0:
                    s.durability = max(0.0, s.durability - decay)
            self._active_structures()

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

        if not self.enable_regrowth or env.season is Season.WINTER or (not self.depleted_bushes and not self.depleted_resources and not self.resource_remaining):
            return regrown

        base_prob = 0.22 if env.weather in (WeatherType.RAIN, WeatherType.STORM) else 0.12
        is_wet = env.weather in (WeatherType.RAIN, WeatherType.STORM)
        for _ in range(hours_passed):
            # Berry bush regrowth (still respects cluster extinction when neighbors == 0!).
            for bx, by in sorted(self.depleted_bushes):
                neighbors = self._living_bushes_near(bx, by, radius=4)
                if neighbors <= 0:
                    continue
                if self._rng.random() < min(0.65, base_prob * min(3, neighbors)):
                    self.depleted_bushes.remove((bx, by))
                    regrown.append((bx, by))
            # Slow ecological renewal for trees, wildflowers, bushes (NOT boulders/rocks — keep stone finite!).
            for pos in sorted(self.depleted_resources):
                t = self.world.tile_at(pos[0], pos[1])
                if t.feature in (FeatureType.OAK_TREE, FeatureType.PINE_TREE):
                    if self._rng.random() < (0.04 if is_wet else 0.02):
                        self.depleted_resources.discard(pos)
                        self.resource_remaining.pop(pos, None)
                elif t.feature in (FeatureType.BUSH, FeatureType.WILDFLOWERS):
                    if self._rng.random() < (0.12 if is_wet else 0.06):
                        self.depleted_resources.discard(pos)
                        self.resource_remaining.pop(pos, None)
            # Shore clay replenishment after rain/storms.
            if is_wet:
                for pos, rem in list(self.resource_remaining.items()):
                    if rem <= 0 and pos not in self.depleted_resources:
                        t = self.world.tile_at(pos[0], pos[1])
                        if t.terrain is TerrainType.SHORE and t.feature is FeatureType.NONE:
                            if self._rng.random() < 0.18:
                                del self.resource_remaining[pos]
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

    def _can_afford(self, ag: AgentState, cost: dict[str, int]) -> bool:
        return all(ag.get_item(k) >= int(v) for k, v in cost.items())

    def possible_actions(self, ag: AgentState, env: EnvironmentSnapshot | None = None) -> list[dict[str, Any]]:
        if not ag.alive:
            return []
        cur_env = env if env is not None else self.current_environment(ag.agent_id)
        options: list[dict[str, Any]] = []
        eff_cap = ag.effective_max_carry(self.registry)

        for act, (dx, dy) in MOVE_DELTAS.items():
            nx, ny = ag.x + dx, ag.y + dy
            if self._is_tile_walkable(nx, ny):
                dest = self.world.tile_at(nx, ny)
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

        if ag.carried_total < eff_cap:
            for d_name, tile, source_kind, item_name in self._gather_candidates(ag):
                rem = (
                    self.ground_items[(tile.x, tile.y)][item_name]
                    if source_kind == "ground_item"
                    else self._resource_left(tile)
                )
                options.append(
                    {
                        "action": ActionType.GATHER.value,
                        "dir": d_name,
                        "item": item_name,
                        "from": source_kind,
                        "remaining": rem,
                    }
                )

        # Inventory-driven `use` (edibles, medicine, filled vessels, and fire fuel)
        near_fuel_target = self._nearby_structure_with_prop(ag, "accepts_fuel", max_dist=3)
        for item_name, qty in sorted(ag.inventory.items()):
            if qty <= 0:
                continue
            spec = self.registry.item(item_name) or {}
            if spec.get("food") or spec.get("water") or spec.get("health"):
                options.append({"action": ActionType.USE.value, "item": item_name})
            if spec.get("fuel_s") and near_fuel_target is not None:
                options.append({"action": ActionType.USE.value, "item": item_name, "target": near_fuel_target.kind})
            options.append({"action": ActionType.DROP.value, "dir": "here", "item": item_name})

        # Data-driven `craft` recipes
        for recipe in self.registry.recipes:
            if not self._can_afford(ag, recipe.get("inputs") or {}):
                continue
            req = recipe.get("requires_nearby")
            if not self._has_requirement_nearby(ag, req):
                continue
            options.append({"action": ActionType.CRAFT.value, "item": recipe["id"]})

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

        # Data-driven `build` (canonical interface; legacy aliases still accepted in step()).
        if cur_tile.walkable and not has_struct_here and not has_crop_here:
            for kind, spec in self.registry.structures.items():
                cost = spec.get("cost") or {}
                if not self._can_afford(ag, cost):
                    continue
                options.append({"action": ActionType.BUILD.value, "structure": kind, "cost": dict(cost)})

        # Dismantle adjacent/current removable structures or depleted obstacles.
        for d_name in ("here", "up", "down", "left", "right"):
            t = self._resolve_target_tile(ag, d_name)
            if t is None:
                continue
            st = next(
                (
                    s
                    for s in self._active_structures()
                    if s.x == t.x and s.y == t.y and s.kind in ("windbreak", "marker", "cache_pit", "shelter")
                ),
                None,
            )
            if st is not None:
                options.append({"action": ActionType.DISMANTLE.value, "dir": d_name, "structure": st.kind})
                if st.durability is not None and st.durability < 95.0:
                    rc = self.registry.structure_prop(st.kind, "repair_cost") or {}
                    if self._can_afford(ag, rc):
                        options.append({"action": ActionType.REPAIR.value, "dir": d_name, "structure": st.kind})
            elif (t.x, t.y) in self.depleted_resources and t.feature not in _NON_BLOCKING_RESOURCES:
                options.append({"action": ActionType.DISMANTLE.value, "dir": d_name, "from": t.feature.value})

        # Shared storage pit stash / take
        pit = self._nearby_structure_with_prop(ag, "is_storage", max_dist=1)
        if pit is not None:
            for item_name, qty in sorted(ag.inventory.items()):
                if qty > 0:
                    options.append({"action": ActionType.STASH.value, "item": item_name})
            if ag.carried_total < eff_cap:
                for item_name, qty in sorted(pit.storage.items()):
                    if qty > 0:
                        options.append({"action": ActionType.TAKE.value, "item": item_name})

        r2 = GIVE_RADIUS * GIVE_RADIUS
        for other in self.agents.values():
            if (
                other.agent_id != ag.agent_id
                and other.alive
                and other.carried_total < other.effective_max_carry(self.registry)
                and (other.x - ag.x) ** 2 + (other.y - ag.y) ** 2 <= r2
            ):
                for item_name, qty in sorted(ag.inventory.items()):
                    if qty > 0:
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
            return self.registry.structure_map_char(struct_at[(nx, ny)].kind)
        if (nx, ny) in self.crops:
            return "C" if self.crops[(nx, ny)].ripe else "c"
        bag = self.ground_items.get((nx, ny))
        if bag:
            if len(bag) == 1:
                only = next(iter(bag))
                return self.registry.item_map_char(only)
            return "*"
        t = self.world.tile_at(nx, ny)
        if self._is_water_tile(t):
            return "~"
        if t.feature is FeatureType.BERRY_BUSH and (nx, ny) not in self.depleted_bushes:
            return "B"
        if t.feature is FeatureType.BUSH:
            return "b"
        if t.feature is FeatureType.WILDFLOWERS and (nx, ny) not in self.depleted_resources:
            return "v"
        if t.feature is FeatureType.THORN_BRAMBLE:
            return "!"
        if t.feature is FeatureType.LOOSE_STONE and self._resource_left(t) > 0:
            return "s"
        if t.feature is FeatureType.FALLEN_LOG and self._resource_left(t) > 0:
            return "w"
        if (nx, ny) in self.depleted_resources and t.feature is not FeatureType.NONE:
            return "." if t.feature in _NON_BLOCKING_RESOURCES else "x"
        if t.feature in (FeatureType.OAK_TREE, FeatureType.PINE_TREE):
            return "T"
        if t.feature is FeatureType.BOULDER:
            return "O"
        if not t.walkable:
            return "#"
        if t.terrain is TerrainType.DIRT_PATH:
            return "="
        if t.terrain is TerrainType.ROCKY_GROUND:
            return "r"
        if t.terrain is TerrainType.SHORE:
            return "n"
        return "."

    def build_observation(self, agent_id: str | None = None) -> dict[str, Any]:
        ag = self.get_agent(agent_id)
        env = self.current_environment(ag.agent_id)
        r = env.vision_radius
        struct_at = {(s.x, s.y): s for s in self._active_structures()}
        sight_blockers = self._sight_blocking_structures()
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
                if not self.world.in_bounds(nx, ny) or not _has_line_of_sight(
                    self.world, ag.x, ag.y, nx, ny, sight_blockers
                ):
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
                        agent_entry["carrying"] = dict(sorted((k, v) for k, v in o.inventory.items() if v > 0))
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
                    "walkable": self._is_tile_walkable(nx, ny),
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
                if dx * dx + dy * dy > r * r or not _has_line_of_sight(
                    self.world, ag.x, ag.y, nx, ny, sight_blockers
                ):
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
            "self": ag.to_dict(self.registry, compact=self.compact_obs),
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
        }
        if not self.compact_obs or not self.include_possible_actions:
            obs["valid_actions"] = [a.value for a in ActionType]
        if self.include_legend and not self.compact_obs:
            obs["local_map_legend"] = (
                "@=you A=other_agent .=ground ==path ~=water T=tree O=boulder B=berries b=bush "
                "v=wildflowers n=shore r=rocky w=log s=stone C=ripe_crop c=sprout "
                "H=shelter F=campfire W=windbreak P=cache_pit M=marker !=thorn *=items x=depleted ?=occluded X=edge"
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
            # Tick portable torch burnout.
            if o.get_item("torch") > 0 and dt_world > 0.0:
                if o.torch_burn_s <= 0.0:
                    o.torch_burn_s = float(self.registry.item_prop("torch", "duration_s", 14400.0))
                o.torch_burn_s = max(0.0, o.torch_burn_s - dt_world)
                if o.torch_burn_s <= 0.0:
                    o.remove_item("torch", 1)
                    om.torches_burned_out += 1
                    if o.get_item("torch") > 0:
                        o.torch_burn_s = float(self.registry.item_prop("torch", "duration_s", 14400.0))
            # Tick aging / old-age mortality when enabled.
            o.age_days = max(0.0, (self.world.world_time_s - o.born_at_s) / SECONDS_PER_DAY)
            if self.max_lifespan_days > 0.0 and o.age_days >= self.max_lifespan_days:
                o.health = 0.0
                o.alive = False
                om.cause_of_death = "old_age"
                om.world_time_survived_s = self.world.world_time_s - o.born_at_s
                if oid != acting_id:
                    passive_deaths.append({"agent_id": oid, "name": o.name, "cause": "old_age"})
                continue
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

    def _do_build(
        self,
        kind: str,
        ag: AgentState,
        m: EvalMetrics,
        *,
        note: str = "",
    ) -> tuple[bool, str, float, float]:
        spec = self.registry.structure(kind)
        if spec is None:
            return False, f"failed_unknown_structure:{kind or 'none'}", 300.0, 1.0
        base_dt = float(spec.get("time_s", 600.0))
        exertion = float(spec.get("energy", 4.0))
        cur = self.world.tile_at(ag.x, ag.y)
        if not cur.walkable:
            return False, f"failed_unsuitable_terrain_{cur.terrain.value}", base_dt, exertion
        cost = spec.get("cost") or {}
        if not self._can_afford(ag, cost):
            cost_str = "_".join(f"{v}{k}" for k, v in cost.items())
            return False, f"failed_need_{cost_str}", base_dt, exertion
        if (ag.x, ag.y) in self.crops:
            return False, "failed_crop_here", base_dt, exertion
        if any(s.x == ag.x and s.y == ag.y for s in self._active_structures()):
            return False, "failed_structure_already_here", base_dt, exertion

        for k, v in cost.items():
            ag.remove_item(k, int(v))
        dur = spec.get("duration_s")
        expires = self.world.world_time_s + float(dur) if dur is not None else None
        max_dur = spec.get("max_durability")
        init_dur = float(max_dur) if max_dur is not None else None
        clean_note = " ".join(str(note).split()).strip()[:160] if spec.get("is_marker") else ""
        self.structures.append(
            Structure(kind, ag.x, ag.y, ag.name, expires_at_s=expires, note=clean_note, durability=init_dur)
        )
        m.structures_built += 1
        if kind == "shelter":
            m.shelters_built += 1
        elif kind == "campfire":
            m.fires_built += 1
        elif spec.get("is_marker"):
            m.markers_placed += 1
        dur_tag = f"_{int(round(float(dur) / SECONDS_PER_HOUR))}h" if dur is not None else ""
        return True, f"built_{kind}_at_({ag.x},{ag.y}){dur_tag}", base_dt, exertion

    def _gather_from_tile(
        self,
        ag: AgentState,
        m: EvalMetrics,
        tile: Tile,
        preferred_item: str,
        depleted_resources: list[tuple[int, int]],
    ) -> tuple[bool, str, float, tuple[int, int] | None]:
        pos = (tile.x, tile.y)
        eff_cap = ag.effective_max_carry(self.registry)
        if self.ground_items.get(pos):
            picked = self._pop_ground_item(tile.x, tile.y, preferred=preferred_item)
            if picked is not None:
                ag.add_item(picked, 1)
                self._record_gathered_metric(m, picked, 1)
                return True, f"picked_up_1_{picked}_from_ground_({tile.x},{tile.y})", 4.0, None

        opts = self._tile_gather_options(tile)
        if not opts:
            return False, "failed_no_gatherable", 4.5, None
        chosen_item = preferred_item if any(it == preferred_item for it, _ in opts) else opts[0][0]
        bonus, energy_mult, used_tool = self._gather_tool_bonus(ag, chosen_item)
        tool_tag = ""
        if used_tool is not None and used_tool in ag.item_durability:
            ag.item_durability[used_tool] -= 1
            if ag.item_durability[used_tool] <= 0:
                ag.remove_item(used_tool, 1)
                m.tools_broken += 1
                if ag.get_item(used_tool) > 0:
                    ag.item_durability[used_tool] = int(self.registry.item_prop(used_tool, "max_uses", 12))
                else:
                    del ag.item_durability[used_tool]
                tool_tag = f"|tool_broke_{used_tool}"
        rem_before = opts[0][1]
        rem_after = rem_before - 1
        self.resource_remaining[pos] = rem_after
        depleted_bush: tuple[int, int] | None = None
        if rem_after == 0:
            if tile.feature is FeatureType.BERRY_BUSH:
                depleted_bush = pos
                self.depleted_bushes.add(pos)
                m.berry_bushes_harvested += 1
                if self._living_bushes_near(tile.x, tile.y, radius=4) == 0:
                    m.clusters_driven_extinct += 1
            elif tile.feature is not FeatureType.NONE:
                self.depleted_resources.add(pos)
                depleted_resources.append(pos)
        gain = min(1 + bonus, max(1, eff_cap - ag.carried_total))
        ag.add_item(chosen_item, gain)
        self._record_gathered_metric(m, chosen_item, gain)
        src_name = tile.feature.value if tile.feature is not FeatureType.NONE else tile.terrain.value
        return (
            True,
            f"gathered_{gain}_{chosen_item}_from_{src_name}_({rem_after}_left){tool_tag}",
            4.5 * energy_mult,
            depleted_bush,
        )

    def step(
        self,
        action_name: str,
        *,
        agent_id: str | None = None,
        direction: str = "",
        say: str = "",
        target: str = "",
        item: str = "",
        structure: str = "",
        note: str = "",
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
                agent_after=ag.to_dict(self.registry),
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
        eff_cap = ag.effective_max_carry(self.registry)

        try:
            action = ActionType(action_name)
        except ValueError:
            ag.consecutive_rests = 0
            m.invalid_actions += 1
            outcome = f"invalid_action:{action_name}"
            if say_suppressed:
                outcome = f"{outcome}|say_suppressed_alone"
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
                agent_after=ag.to_dict(self.registry),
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
            elif self._is_tile_walkable(nx, ny):
                dest = self.world.tile_at(nx, ny)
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
                dest = self.world.tile_at(nx, ny)
                blocker = next(
                    (
                        s.kind
                        for s in self._active_structures()
                        if s.x == nx and s.y == ny and bool(self.registry.structure_prop(s.kind, "solid", False))
                    ),
                    dest.feature.value if dest.feature is not FeatureType.NONE else dest.terrain.value,
                )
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
                    if ag.carried_total < eff_cap:
                        ag.add_item("seeds", min(2, eff_cap - ag.carried_total))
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
                    if ag.carried_total < eff_cap:
                        ag.add_item("seeds", 1)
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
            if ag.carried_total >= eff_cap:
                outcome = f"failed_carry_capacity_full_({eff_cap})"
            elif clean_dir:
                tgt = self._resolve_target_tile(ag, clean_dir)
                if tgt is None:
                    outcome = f"failed_invalid_dir:{clean_dir}"
                else:
                    ok_g, out_g, ex_g, db_g = self._gather_from_tile(ag, m, tgt, clean_item, depleted_resources)
                    success = ok_g
                    outcome = out_g if ok_g else f"failed_no_gatherable_at_{clean_dir}"
                    exertion_energy = ex_g
                    depleted_bush = db_g
            else:
                candidates = self._gather_candidates(ag)
                if not candidates:
                    outcome = "failed_no_adjacent_wood_stone_or_seeds"
                else:
                    chosen = next((c for c in candidates if clean_item and c[3] == clean_item), candidates[0])
                    ok_g, out_g, ex_g, db_g = self._gather_from_tile(ag, m, chosen[1], chosen[3], depleted_resources)
                    success = ok_g
                    outcome = out_g
                    exertion_energy = ex_g
                    depleted_bush = db_g

        elif action is ActionType.DROP:
            base_dt_s = 120.0
            exertion_energy = 0.3
            clean_item = item.strip().lower()
            drop_dir = clean_dir or "here"
            tgt = self._resolve_target_tile(ag, drop_dir)
            if self.registry.item(clean_item) is None:
                outcome = f"failed_invalid_drop_item:{clean_item or 'none'}"
            elif ag.get_item(clean_item) <= 0:
                outcome = f"failed_no_{clean_item}_to_drop"
            elif tgt is None or not self._is_tile_walkable(tgt.x, tgt.y):
                outcome = f"failed_cannot_drop_at_{drop_dir}"
            else:
                ag.remove_item(clean_item, 1)
                self._add_ground_item(tgt.x, tgt.y, clean_item, 1)
                m.items_dropped += 1
                success = True
                outcome = f"dropped_1_{clean_item}_at_({tgt.x},{tgt.y})"

        elif action is ActionType.CRAFT:
            recipe = self.registry.find_recipe(item)
            if recipe is None:
                outcome = f"failed_unknown_recipe:{item or 'none'}"
            else:
                base_dt_s = float(recipe.get("time_s", 300.0))
                exertion_energy = float(recipe.get("energy", 2.0))
                req = recipe.get("requires_nearby")
                inputs = recipe.get("inputs") or {}
                if not self._has_requirement_nearby(ag, req):
                    outcome = f"failed_requires_nearby_{req}"
                elif not self._can_afford(ag, inputs):
                    outcome = f"failed_missing_inputs_for_{recipe['id']}"
                else:
                    for k, v in inputs.items():
                        ag.remove_item(k, int(v))
                    for k, v in (recipe.get("outputs") or {}).items():
                        ag.add_item(k, int(v))
                    m.items_crafted += 1
                    success = True
                    outcome = f"crafted_{recipe['id']}"

        elif action is ActionType.USE:
            clean_item = item.strip().lower()
            spec = self.registry.item(clean_item)
            base_dt_s = 180.0
            exertion_energy = 0.4
            if spec is None or ag.get_item(clean_item) <= 0:
                outcome = f"failed_missing_item:{clean_item or 'none'}"
            elif spec.get("fuel_s") and self._nearby_structure_with_prop(ag, "accepts_fuel", max_dist=3) is not None:
                fire = self._nearby_structure_with_prop(ag, "accepts_fuel", max_dist=3)
                assert fire is not None
                ag.remove_item(clean_item, 1)
                add_s = float(spec["fuel_s"])
                fire.expires_at_s = max(self.world.world_time_s, fire.expires_at_s or self.world.world_time_s) + add_s
                m.fires_refueled += 1
                success = True
                outcome = f"refueled_{fire.kind}_+{add_s / SECONDS_PER_HOUR:.1f}h"
            elif spec.get("food") or spec.get("water") or spec.get("health"):
                food_gain = float(spec.get("food", 0.0))
                water_gain = float(spec.get("water", 0.0))
                hp_gain = float(spec.get("health", 0.0))
                if food_gain > 0.0 and ag.food > 90.0 and hp_gain <= 0.0:
                    ag.energy = max(0.0, ag.energy - 4.0)
                    m.oversatiation_events += 1
                    outcome = f"oversatiated_{clean_item}_not_consumed_-4_energy"
                else:
                    ag.remove_item(clean_item, 1)
                    ret_item = spec.get("returns_item")
                    if ret_item:
                        ag.add_item(str(ret_item), 1)
                    if food_gain > 0.0:
                        ag.food = min(100.0, ag.food + food_gain)
                    if water_gain > 0.0:
                        ag.water = min(100.0, ag.water + water_gain)
                    if hp_gain > 0.0:
                        ag.health = min(100.0, ag.health + hp_gain)
                    m.items_used += 1
                    success = True
                    outcome = f"used_{clean_item}"
            else:
                outcome = f"failed_not_usable:{clean_item}"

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

        elif action is ActionType.BUILD:
            kind = (structure or item).strip().lower()
            success, outcome, base_dt_s, exertion_energy = self._do_build(kind, ag, m, note=note)

        elif action is ActionType.BUILD_SHELTER:
            success, outcome, base_dt_s, exertion_energy = self._do_build("shelter", ag, m)

        elif action is ActionType.BUILD_FIRE:
            success, outcome, base_dt_s, exertion_energy = self._do_build("campfire", ag, m)

        elif action is ActionType.DISMANTLE:
            base_dt_s = 300.0
            exertion_energy = 3.0
            d_dir = clean_dir or "here"
            tgt = self._resolve_target_tile(ag, d_dir)
            if tgt is None:
                outcome = f"failed_invalid_dir:{d_dir}"
            else:
                st = next(
                    (
                        s
                        for s in self._active_structures()
                        if s.x == tgt.x and s.y == tgt.y and s.kind in ("windbreak", "marker", "cache_pit", "shelter")
                    ),
                    None,
                )
                if st is not None:
                    self.structures.remove(st)
                    # Return stored items onto the ground so nothing is lost.
                    for k, v in st.storage.items():
                        if v > 0:
                            self._add_ground_item(tgt.x, tgt.y, k, v)
                    cost = self.registry.structure_prop(st.kind, "cost") or {}
                    refund_item = next(iter(cost), None)
                    if refund_item is not None and ag.carried_total < eff_cap:
                        ag.add_item(refund_item, 1)
                    m.structures_dismantled += 1
                    success = True
                    outcome = f"dismantled_{st.kind}_at_({tgt.x},{tgt.y})"
                elif (tgt.x, tgt.y) in self.depleted_resources and tgt.feature not in _NON_BLOCKING_RESOURCES:
                    self.world.tiles[tgt.y][tgt.x] = Tile(
                        x=tgt.x,
                        y=tgt.y,
                        terrain=tgt.terrain,
                        elevation=tgt.elevation,
                        moisture=tgt.moisture,
                        feature=FeatureType.NONE,
                        variant=tgt.variant,
                    )
                    self.depleted_resources.discard((tgt.x, tgt.y))
                    m.structures_dismantled += 1
                    success = True
                    outcome = f"cleared_depleted_{tgt.feature.value}_at_({tgt.x},{tgt.y})"
                else:
                    outcome = f"failed_nothing_to_dismantle_at_{d_dir}"

        elif action is ActionType.REPAIR:
            base_dt_s = 360.0
            exertion_energy = 3.0
            d_dir = clean_dir or "here"
            tgt = self._resolve_target_tile(ag, d_dir)
            if tgt is None:
                outcome = f"failed_invalid_dir:{d_dir}"
            else:
                st = next(
                    (s for s in self._active_structures() if s.x == tgt.x and s.y == tgt.y and s.durability is not None),
                    None,
                )
                if st is None:
                    outcome = f"failed_no_repairable_structure_at_{d_dir}"
                else:
                    rc = self.registry.structure_prop(st.kind, "repair_cost") or {}
                    if not self._can_afford(ag, rc):
                        outcome = f"failed_missing_repair_materials_for_{st.kind}"
                    else:
                        for k, v in rc.items():
                            ag.remove_item(k, int(v))
                        max_d = float(self.registry.structure_prop(st.kind, "max_durability", 100.0))
                        st.durability = min(max_d, (st.durability or 0.0) + 40.0)
                        m.structures_repaired += 1
                        success = True
                        outcome = f"repaired_{st.kind}_to_{st.durability:.0f}pct"

        elif action is ActionType.STASH:
            base_dt_s = 180.0
            exertion_energy = 0.4
            clean_item = item.strip().lower()
            pit = self._nearby_structure_with_prop(ag, "is_storage", max_dist=1)
            if pit is None:
                outcome = "failed_no_nearby_cache_pit"
            elif ag.get_item(clean_item) <= 0:
                outcome = f"failed_no_{clean_item or 'item'}_to_stash"
            else:
                ag.remove_item(clean_item, 1)
                pit.storage[clean_item] = pit.storage.get(clean_item, 0) + 1
                m.items_stashed += 1
                success = True
                outcome = f"stashed_1_{clean_item}_at_({pit.x},{pit.y})"

        elif action is ActionType.TAKE:
            base_dt_s = 180.0
            exertion_energy = 0.4
            clean_item = item.strip().lower()
            pit = self._nearby_structure_with_prop(ag, "is_storage", max_dist=1)
            if pit is None:
                outcome = "failed_no_nearby_cache_pit"
            elif ag.carried_total >= eff_cap:
                outcome = f"failed_carry_capacity_full_({eff_cap})"
            elif pit.storage.get(clean_item, 0) <= 0:
                outcome = f"failed_no_{clean_item or 'item'}_in_cache_pit"
            else:
                pit.storage[clean_item] -= 1
                if pit.storage[clean_item] <= 0:
                    del pit.storage[clean_item]
                ag.add_item(clean_item, 1)
                m.items_taken += 1
                success = True
                outcome = f"took_1_{clean_item}_from_({pit.x},{pit.y})"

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
            if self.registry.item(clean_item) is None:
                outcome = f"failed_invalid_give_item:{clean_item or 'none'}"
            elif recipient is None:
                outcome = f"failed_unknown_recipient:{target or 'none'}"
            elif (recipient.x - ag.x) ** 2 + (recipient.y - ag.y) ** 2 > GIVE_RADIUS * GIVE_RADIUS:
                outcome = f"failed_{recipient.name}_out_of_give_range"
            elif ag.get_item(clean_item) <= 0:
                outcome = f"failed_no_{clean_item}_to_give"
            elif recipient.carried_total >= recipient.effective_max_carry(self.registry):
                outcome = f"failed_{recipient.name}_carry_full"
            else:
                ag.remove_item(clean_item, 1)
                recipient.add_item(clean_item, 1)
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
            agent_after=ag.to_dict(self.registry),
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
