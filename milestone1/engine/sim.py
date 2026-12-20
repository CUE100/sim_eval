from __future__ import annotations

import gzip
import hashlib
import json
import random
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from milestone1.engine.physics import WeatherState, compute_heat_field, compute_weather, effective_temp_at
from milestone1.engine.registry import Registry
from milestone1.engine.world import Agent, Cell, World

DIR_MAP: dict[str, tuple[int, int]] = {
    "here": (0, 0),
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

CARDINALS: tuple[str, ...] = ("up", "down", "left", "right")
VERBS: tuple[str, ...] = ("move", "pick_up", "drop", "place", "combine", "eat", "drink", "rest", "give")
HEARING_RADIUS = 6
GIVE_RADIUS = 2


def get_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out or None
    except Exception:
        return None


@dataclass(slots=True)
class M1Metrics:
    actions_taken: int = 0
    moves_succeeded: int = 0
    blocked_moves: int = 0
    pickups_succeeded: int = 0
    drops_succeeded: int = 0
    places_succeeded: int = 0
    combines_succeeded: int = 0
    gives_succeeded: int = 0
    oversatiation_events: int = 0
    fire_burns: int = 0
    invalid_actions: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "actions_taken": self.actions_taken,
            "moves_succeeded": self.moves_succeeded,
            "blocked_moves": self.blocked_moves,
            "pickups_succeeded": self.pickups_succeeded,
            "drops_succeeded": self.drops_succeeded,
            "places_succeeded": self.places_succeeded,
            "combines_succeeded": self.combines_succeeded,
            "gives_succeeded": self.gives_succeeded,
            "oversatiation_events": self.oversatiation_events,
            "fire_burns": self.fire_burns,
            "invalid_actions": self.invalid_actions,
        }


@dataclass(frozen=True, slots=True)
class StepRecord:
    step: int
    world_time_s: float
    clock: str
    weather: dict[str, Any]
    outcomes: dict[str, dict[str, Any]]
    resolution_order: list[str] = field(default_factory=list)
    cell_deltas: list[dict[str, Any]] = field(default_factory=list)
    agents_after: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "world_time_s": round(self.world_time_s, 1),
            "clock": self.clock,
            "weather": self.weather,
            "resolution_order": list(self.resolution_order),
            "outcomes": self.outcomes,
            "cell_deltas": list(self.cell_deltas),
            "agents_after": self.agents_after,
        }


class Simulation:
    def __init__(
        self,
        world: World,
        registry: Registry,
        *,
        include_possible_actions: bool = True,
        include_other_inventory: bool = True,
        include_legend: bool = True,
        allow_say: bool = True,
    ) -> None:
        self.world = world
        self.registry = registry
        self.include_possible_actions = include_possible_actions
        self.include_other_inventory = include_other_inventory
        self.include_legend = include_legend
        self.allow_say = allow_say
        self.metrics: dict[str, M1Metrics] = {aid: M1Metrics() for aid in world.agent_order}
        self.weather: WeatherState = compute_weather(world.world_time_s, world.seed, registry)
        self.heat_field: list[list[float]] = compute_heat_field(world, registry)

    def any_alive(self) -> bool:
        return any(a.alive for a in self.world.agents.values())

    def _refresh_fields(self) -> None:
        self.weather = compute_weather(self.world.world_time_s, self.world.seed, self.registry)
        self.heat_field = compute_heat_field(self.world, self.registry)

    def _cell_symbol(self, x: int, y: int) -> str:
        c = self.world.grid[y][x]
        if c.structure is not None:
            return str(self.registry.prop(c.structure, "symbol", "?"))
        if c.ground_items:
            if len(c.ground_items) == 1:
                only = next(iter(c.ground_items))
                return str(self.registry.prop(only, "symbol", "*"))
            return "*"
        if c.terrain != "grass":
            return str(self.registry.prop(c.terrain, "symbol", "."))
        return "."

    def render_ascii(self) -> str:
        agent_pos = {(a.x, a.y): str(i + 1) for i, a in enumerate(self.world.agents.values()) if a.alive}
        rows: list[str] = []
        for y in range(self.world.height):
            chars = [agent_pos.get((x, y), self._cell_symbol(x, y)) for x in range(self.world.width)]
            rows.append("".join(chars))
        return "\n".join(rows)

    def _cell_has_water(self, cell: Cell) -> bool:
        return cell.terrain == "water" or bool(self.registry.prop(cell.structure, "drinkable", False))

    def _cell_state_sig(self, cell: Cell) -> tuple[Any, ...]:
        return (cell.terrain, cell.structure, tuple(sorted(cell.ground_items.items())), cell.yield_left, round(cell.burn_left_s, 1))

    def possible_actions(self, ag: Agent) -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        empty_struct_dirs: list[str] = []
        walkable_dirs: list[str] = ["here"]

        for d in CARDINALS:
            pos = self._target_coords(ag, d)
            if pos is None:
                continue
            cell = self.world.cell(*pos)
            occ = self._occupied_by_agent(*pos, ag.agent_id)
            if self.world.is_walkable(*pos, self.registry):
                walkable_dirs.append(d)
                if not occ:
                    actions.append({"verb": "move", "dir": d})
            if cell.structure is None and cell.terrain != "water" and not occ:
                empty_struct_dirs.append(d)

        if ag.carried_total < ag.max_carry:
            for d in ("here", *CARDINALS):
                pos = self._target_coords(ag, d)
                if pos is None:
                    continue
                cell = self.world.cell(*pos)
                for g_item, qty in sorted(cell.ground_items.items()):
                    if qty > 0 and self.registry.prop(g_item, "pickable", False):
                        actions.append({"verb": "pick_up", "dir": d, "from": "ground", "gets": g_item})
                if cell.structure:
                    if self.registry.prop(cell.structure, "pickable", False):
                        actions.append({"verb": "pick_up", "dir": d, "from": cell.structure, "gets": cell.structure})
                    else:
                        harvest = self.registry.prop(cell.structure, "harvest_item", None)
                        if harvest and cell.yield_left > 0:
                            actions.append({"verb": "pick_up", "dir": d, "from": cell.structure, "gets": str(harvest)})

        for item, qty in sorted(ag.inventory.items()):
            if qty > 0:
                if self.registry.prop(item, "pickable", False):
                    actions.append({"verb": "drop", "item": item, "dir": "here"})
                if self.registry.prop(item, "placeable", False):
                    for d in empty_struct_dirs:
                        actions.append({"verb": "place", "item": item, "dir": d})

        for rule in self.registry.interactions:
            if rule.get("requires_dry", False) and self.weather.wet:
                continue
            inputs = rule.get("inputs", [])
            if len(inputs) != 2:
                continue
            a, b = str(inputs[0]), str(inputs[1])
            have_a = ag.inventory.get(a, 0) > 0
            have_b = ag.inventory.get(b, 0) > 0
            if "add_burn_s" in rule:
                for d in CARDINALS:
                    pos = self._target_coords(ag, d)
                    if pos is None:
                        continue
                    s_mat = self.world.cell(*pos).structure
                    if s_mat == b and have_a:
                        actions.append({"verb": "combine", "item": a, "item_b": b, "dir": d})
                    elif s_mat == a and have_b:
                        actions.append({"verb": "combine", "item": b, "item_b": a, "dir": d})
            elif "place_result" in rule:
                if have_a and have_b:
                    for d in empty_struct_dirs:
                        actions.append({"verb": "combine", "item": a, "item_b": b, "dir": d})
                elif have_a or have_b:
                    missing = b if have_a else a
                    for d in CARDINALS:
                        pos = self._target_coords(ag, d)
                        if pos is not None and self.world.cell(*pos).structure == missing:
                            actions.append({"verb": "combine", "item": a, "item_b": b, "dir": d})

        oversat_thresh = float(self.registry.climate.get("oversatiation_threshold", 90.0))
        for item, qty in sorted(ag.inventory.items()):
            if qty > 0 and float(self.registry.prop(item, "edible_food", 0.0)) > 0.0:
                entry: dict[str, Any] = {"verb": "eat", "item": item}
                if ag.food > oversat_thresh:
                    entry["warning"] = "oversatiation"
                actions.append(entry)

        for d in ("here", *CARDINALS):
            pos = self._target_coords(ag, d)
            if pos is None:
                continue
            cell = self.world.cell(*pos)
            edible_ground = next(
                (k for k in sorted(cell.ground_items) if float(self.registry.prop(k, "edible_food", 0.0)) > 0.0),
                None,
            )
            if edible_ground is not None:
                entry = {"verb": "eat", "dir": d, "from": edible_ground}
                if ag.food > oversat_thresh:
                    entry["warning"] = "oversatiation"
                actions.append(entry)
                break
            if cell.structure:
                harvest = self.registry.prop(cell.structure, "harvest_item", None)
                if harvest and cell.yield_left > 0 and float(self.registry.prop(harvest, "edible_food", 0.0)) > 0.0:
                    entry = {"verb": "eat", "dir": d, "from": cell.structure}
                    if ag.food > oversat_thresh:
                        entry["warning"] = "oversatiation"
                    actions.append(entry)
                    break

        for d in CARDINALS:
            pos = self._target_coords(ag, d)
            if pos is not None and self._cell_has_water(self.world.cell(*pos)):
                drink_entry: dict[str, Any] = {"verb": "drink", "dir": d}
                if ag.water > oversat_thresh:
                    drink_entry["warning"] = "oversatiation"
                actions.append(drink_entry)
                break

        if ag.consecutive_rests < 3:
            actions.append({"verb": "rest"})

        for other in self.world.agents.values():
            if other.agent_id == ag.agent_id or not other.alive:
                continue
            if (other.x - ag.x) ** 2 + (other.y - ag.y) ** 2 > GIVE_RADIUS * GIVE_RADIUS:
                continue
            if other.carried_total >= other.max_carry:
                continue
            for item, qty in sorted(ag.inventory.items()):
                if qty > 0:
                    actions.append({"verb": "give", "target": other.name, "item": item})

        return actions

    def build_observation(self, agent_id: str, view_radius: int = 5) -> dict[str, Any]:
        ag = self.world.agents[agent_id]
        local_temp, exposure = effective_temp_at(
            self.world, self.registry, self.weather, self.heat_field, ag.x, ag.y
        )
        other_pos = {
            (o.x, o.y): o
            for o in self.world.agents.values()
            if o.agent_id != ag.agent_id and o.alive
        }

        local_map: list[str] = []
        nearby_agents: list[dict[str, Any]] = []
        for dy in range(-view_radius, view_radius + 1):
            row: list[str] = []
            for dx in range(-view_radius, view_radius + 1):
                if dx == 0 and dy == 0:
                    row.append("@")
                    continue
                nx, ny = ag.x + dx, ag.y + dy
                if not self.world.in_bounds(nx, ny):
                    row.append("X")
                    continue
                if (nx, ny) in other_pos:
                    o = other_pos[(nx, ny)]
                    row.append("A")
                    a_info: dict[str, Any] = {
                        "name": o.name,
                        "dx": dx,
                        "dy": dy,
                        "last_action": o.last_action or "idle",
                    }
                    if self.include_other_inventory:
                        a_info["inventory"] = dict(sorted(o.inventory.items()))
                    nearby_agents.append(a_info)
                else:
                    row.append(self._cell_symbol(nx, ny))
            local_map.append("".join(row))

        adjacent: dict[str, Any] = {}
        for d_name in ("here", *CARDINALS):
            dx, dy = DIR_MAP[d_name]
            nx, ny = ag.x + dx, ag.y + dy
            if not self.world.in_bounds(nx, ny):
                adjacent[d_name] = {"in_bounds": False}
            else:
                cell = self.world.cell(nx, ny)
                adjacent[d_name] = {
                    "in_bounds": True,
                    "terrain": cell.terrain,
                    "structure": cell.structure,
                    "ground_items": dict(sorted(cell.ground_items.items())),
                    "material": cell.material,
                    "walkable": self.world.is_walkable(nx, ny, self.registry),
                    "yield_left": cell.yield_left,
                    "solid": bool(self.registry.prop(cell.structure, "solid", False)) if cell.structure else False,
                }

        heard = list(ag.inbox[-6:])
        ag.inbox.clear()

        obs: dict[str, Any] = {
            "step": self.world.step_count,
            "clock": self.world.clock_str(),
            "weather": self.weather.to_dict(),
            "local_temp_c": round(local_temp, 1),
            "wind_exposure": round(exposure, 2),
            "self": ag.to_dict(),
            "local_map": local_map,
            "adjacent": adjacent,
            "nearby_agents": nearby_agents,
            "heard_messages": heard,
            "verbs": list(VERBS),
        }
        if self.include_legend:
            obs["local_map_legend"] = (
                "@=self A=other_agent .=grass ,=ash T=tree O=boulder B=bush "
                "w=wood s=stone b=berry *=mixed_items F=fire ~=water X=edge"
            )
        if self.include_possible_actions:
            obs["possible_actions"] = self.possible_actions(ag)
        return obs

    def _target_coords(self, ag: Agent, direction: str) -> tuple[int, int] | None:
        delta = DIR_MAP.get(direction.strip().lower())
        if delta is None:
            return None
        nx, ny = ag.x + delta[0], ag.y + delta[1]
        return (nx, ny) if self.world.in_bounds(nx, ny) else None

    def _occupied_by_agent(self, x: int, y: int, exclude_id: str | None = None) -> bool:
        return any(
            o.alive and o.agent_id != exclude_id and o.x == x and o.y == y
            for o in self.world.agents.values()
        )

    def _apply_agent_action(self, ag: Agent, cmd: dict[str, Any]) -> tuple[bool, str, float]:
        verb = str(cmd.get("verb", "")).strip().lower()
        direction = str(cmd.get("dir", "")).strip().lower()
        item = str(cmd.get("item", "")).strip().lower()
        item_b = str(cmd.get("item_b", "")).strip().lower()
        target_name = str(cmd.get("target", "")).strip()
        m = self.metrics.setdefault(ag.agent_id, M1Metrics())
        oversat_thresh = float(self.registry.climate.get("oversatiation_threshold", 90.0))
        oversat_pen = float(self.registry.climate.get("oversatiation_energy_penalty", 4.0))

        m.actions_taken += 1
        ag.last_action = verb
        if verb != "rest":
            ag.consecutive_rests = 0

        if verb == "move":
            pos = self._target_coords(ag, direction)
            if pos is None or direction == "here":
                m.blocked_moves += 1
                return False, f"invalid_dir:{direction or 'none'}", 0.5
            nx, ny = pos
            if not self.world.is_walkable(nx, ny, self.registry):
                m.blocked_moves += 1
                c = self.world.cell(nx, ny)
                blocker = c.structure or c.terrain
                return False, f"blocked_by_{blocker}", 0.8
            if self._occupied_by_agent(nx, ny, ag.agent_id):
                m.blocked_moves += 1
                return False, "blocked_by_agent", 0.8
            ag.x, ag.y = nx, ny
            m.moves_succeeded += 1
            return True, f"moved_{direction}_to_({nx},{ny})", 1.8

        if verb == "pick_up":
            if direction:
                if direction not in DIR_MAP:
                    return False, f"invalid_dir:{direction}", 0.5
                dirs_to_check = [direction]
            else:
                dirs_to_check = ["here", *CARDINALS]
            for d in dirs_to_check:
                pos = self._target_coords(ag, d)
                if pos is None:
                    continue
                cell = self.world.cell(*pos)
                if cell.ground_items:
                    g_key = item if (item and cell.ground_items.get(item, 0) > 0) else next(iter(sorted(cell.ground_items)))
                    if self.registry.prop(g_key, "pickable", False):
                        if not ag.add_item(g_key, 1):
                            return False, "inventory_full", 0.5
                        cell.remove_ground_item(g_key, 1)
                        m.pickups_succeeded += 1
                        return True, f"picked_up_{g_key}", 1.2
                if cell.structure:
                    if self.registry.prop(cell.structure, "pickable", False):
                        if not ag.add_item(cell.structure, 1):
                            return False, "inventory_full", 0.5
                        picked = cell.structure
                        cell.structure = None
                        cell.yield_left = 0
                        m.pickups_succeeded += 1
                        return True, f"picked_up_{picked}", 1.5
                    harvest = self.registry.prop(cell.structure, "harvest_item", None)
                    if harvest and cell.yield_left > 0:
                        if not ag.add_item(str(harvest), 1):
                            return False, "inventory_full", 0.5
                        cell.yield_left -= 1
                        src_mat = cell.structure
                        if cell.yield_left <= 0:
                            cell.structure = None
                        m.pickups_succeeded += 1
                        return True, f"harvested_{harvest}_from_{src_mat}", 2.5
            return False, (f"nothing_to_pick_up_at_{direction}" if direction else "nothing_to_pick_up"), 0.5

        if verb == "drop":
            if not item or ag.inventory.get(item, 0) <= 0:
                return False, f"missing_item:{item or 'none'}", 0.5
            drop_dir = direction or "here"
            if drop_dir not in DIR_MAP:
                return False, f"invalid_dir:{drop_dir}", 0.5
            pos = self._target_coords(ag, drop_dir)
            if pos is None or not self.world.is_walkable(*pos, self.registry):
                return False, f"cannot_drop_at_{drop_dir}", 0.5
            ag.remove_item(item, 1)
            self.world.cell(*pos).add_ground_item(item, 1)
            m.drops_succeeded += 1
            return True, f"dropped_{item}_at_({pos[0]},{pos[1]})", 0.5

        if verb == "place":
            if not item or ag.inventory.get(item, 0) <= 0:
                return False, f"missing_item:{item or 'none'}", 0.5
            if not self.registry.prop(item, "placeable", False):
                return False, f"not_placeable:{item}", 0.5
            if direction:
                if direction not in CARDINALS:
                    return False, f"invalid_dir:{direction}", 0.5
                dirs_to_check = [direction]
            else:
                dirs_to_check = list(CARDINALS)
            for d in dirs_to_check:
                pos = self._target_coords(ag, d)
                if pos is None:
                    continue
                cell = self.world.cell(*pos)
                if cell.structure is None and cell.terrain != "water" and not self._occupied_by_agent(*pos):
                    ag.remove_item(item, 1)
                    cell.structure = item
                    cell.yield_left = 1
                    m.places_succeeded += 1
                    return True, f"placed_{item}_at_({pos[0]},{pos[1]})", 2.0
            return False, (f"cannot_place_at_{direction}" if direction else "no_empty_adjacent_tile"), 0.5

        if verb == "combine":
            if not item or not item_b:
                return False, "need_item_and_item_b", 0.5
            rule = self.registry.find_interaction(item, item_b)
            if rule is None:
                return False, f"no_interaction:{item}+{item_b}", 1.0
            if rule.get("requires_dry", False) and self.weather.wet:
                return False, "failed_too_wet", 1.5

            have_a = ag.inventory.get(item, 0) > 0
            have_b = ag.inventory.get(item_b, 0) > 0
            adj_pos: tuple[int, int] | None = None
            adj_mat: str | None = None
            if direction:
                if direction not in CARDINALS:
                    return False, f"invalid_dir:{direction}", 0.5
                dirs_to_check = [direction]
            else:
                dirs_to_check = list(CARDINALS)

            if not (have_a and have_b):
                missing = item_b if have_a else (item if have_b else None)
                if missing is None:
                    return False, f"missing_inputs:{item},{item_b}", 0.5
                for d in dirs_to_check:
                    pos = self._target_coords(ag, d)
                    if pos is not None and self.world.cell(*pos).structure == missing:
                        adj_pos = pos
                        adj_mat = missing
                        break
                if adj_pos is None:
                    return False, f"missing_input:{missing}", 0.5

            consumables = [str(c) for c in rule.get("consume", [])]

            if "add_burn_s" in rule:
                if adj_pos is None:
                    for d in dirs_to_check:
                        pos = self._target_coords(ag, d)
                        if pos is not None and self.world.cell(*pos).structure in (item, item_b):
                            adj_pos = pos
                            adj_mat = self.world.cell(*pos).structure
                            break
                if adj_pos is None:
                    return False, "no_adjacent_target_to_fuel", 0.5
                inv_needed = [c for c in consumables if c != adj_mat]
                # Verify all required consumables exist before mutating inventory.
                counts_needed: dict[str, int] = {}
                for c in inv_needed:
                    counts_needed[c] = counts_needed.get(c, 0) + 1
                for c, qty in counts_needed.items():
                    if ag.inventory.get(c, 0) < qty:
                        return False, f"missing_consumable:{c}", 0.5
                for c in inv_needed:
                    if not ag.remove_item(c, 1):
                        return False, f"missing_consumable:{c}", 0.5
                self.world.cell(*adj_pos).burn_left_s += float(rule["add_burn_s"])
                m.combines_succeeded += 1
                return True, f"fed_{adj_mat}_at_({adj_pos[0]},{adj_pos[1]})", 2.0

            place_res = rule.get("place_result")
            if place_res:
                target_pos = adj_pos
                if target_pos is None:
                    for d in dirs_to_check:
                        pos = self._target_coords(ag, d)
                        if pos is None:
                            continue
                        cell = self.world.cell(*pos)
                        if cell.structure is None and cell.terrain != "water" and not self._occupied_by_agent(*pos):
                            target_pos = pos
                            break
                if target_pos is None:
                    return False, "no_space_for_result", 0.5
                inv_needed = [c for c in consumables if not (adj_pos is not None and c == adj_mat)]
                counts_needed = {}
                for c in inv_needed:
                    counts_needed[c] = counts_needed.get(c, 0) + 1
                for c, qty in counts_needed.items():
                    if ag.inventory.get(c, 0) < qty:
                        return False, f"missing_consumable:{c}", 0.5
                for c in inv_needed:
                    if not ag.remove_item(c, 1):
                        return False, f"missing_consumable:{c}", 0.5
                burn_s = float(self.registry.prop(place_res, "burn_time_s", 0.0))
                t_cell = self.world.cell(*target_pos)
                t_cell.structure = place_res
                t_cell.burn_left_s = burn_s
                m.combines_succeeded += 1
                return True, f"created_{place_res}_at_({target_pos[0]},{target_pos[1]})", 2.5

            return False, "invalid_interaction_rule", 0.5

        if verb == "eat":
            # If dir is explicitly provided, ONLY eat from that exact tile (no silent fallback).
            if direction:
                if direction not in DIR_MAP:
                    return False, f"invalid_dir:{direction}", 0.5
                pos = self._target_coords(ag, direction)
                if pos is None:
                    return False, f"invalid_dir:{direction}", 0.5
                cell = self.world.cell(*pos)
                if ag.food > oversat_thresh:
                    ag.energy = max(0.0, ag.energy - oversat_pen)
                    m.oversatiation_events += 1
                    return False, f"oversatiated_not_consumed_-{oversat_pen:.0f}_energy", 0.5
                edible_ground = (
                    item if (item and cell.ground_items.get(item, 0) > 0 and float(self.registry.prop(item, "edible_food", 0.0)) > 0.0)
                    else next(
                        (k for k in sorted(cell.ground_items) if float(self.registry.prop(k, "edible_food", 0.0)) > 0.0),
                        None,
                    )
                )
                if edible_ground is not None:
                    cell.remove_ground_item(edible_ground, 1)
                    ag.food = min(100.0, ag.food + float(self.registry.prop(edible_ground, "edible_food", 0.0)))
                    ag.water = min(100.0, ag.water + float(self.registry.prop(edible_ground, "edible_water", 0.0)))
                    return True, f"ate_{edible_ground}_from_ground", 0.5
                if cell.structure:
                    harvest = self.registry.prop(cell.structure, "harvest_item", None)
                    if harvest and cell.yield_left > 0 and float(self.registry.prop(harvest, "edible_food", 0.0)) > 0.0:
                        cell.yield_left -= 1
                        if cell.yield_left <= 0:
                            cell.structure = None
                        ag.food = min(100.0, ag.food + float(self.registry.prop(harvest, "edible_food", 0.0)))
                        ag.water = min(100.0, ag.water + float(self.registry.prop(harvest, "edible_water", 0.0)))
                        return True, f"ate_{harvest}", 0.5
                return False, f"nothing_edible_at_{direction}", 0.5

            edible_item = item
            if not edible_item:
                edible_item = next(
                    (k for k in ag.inventory if float(self.registry.prop(k, "edible_food", 0.0)) > 0.0),
                    "",
                )
            if edible_item and ag.inventory.get(edible_item, 0) > 0:
                food_v = float(self.registry.prop(edible_item, "edible_food", 0.0))
                water_v = float(self.registry.prop(edible_item, "edible_water", 0.0))
                if food_v <= 0.0:
                    return False, f"not_edible:{edible_item}", 0.5
                if ag.food > oversat_thresh:
                    ag.energy = max(0.0, ag.energy - oversat_pen)
                    m.oversatiation_events += 1
                    return False, f"oversatiated_not_consumed_-{oversat_pen:.0f}_energy", 0.5
                ag.remove_item(edible_item, 1)
                ag.food = min(100.0, ag.food + food_v)
                ag.water = min(100.0, ag.water + water_v)
                return True, f"ate_{edible_item}", 0.5

            for d in ("here", *CARDINALS):
                pos = self._target_coords(ag, d)
                if pos is None:
                    continue
                cell = self.world.cell(*pos)
                edible_ground = next(
                    (k for k in sorted(cell.ground_items) if float(self.registry.prop(k, "edible_food", 0.0)) > 0.0),
                    None,
                )
                if edible_ground is not None:
                    if ag.food > oversat_thresh:
                        ag.energy = max(0.0, ag.energy - oversat_pen)
                        m.oversatiation_events += 1
                        return False, f"oversatiated_not_consumed_-{oversat_pen:.0f}_energy", 0.5
                    cell.remove_ground_item(edible_ground, 1)
                    ag.food = min(100.0, ag.food + float(self.registry.prop(edible_ground, "edible_food", 0.0)))
                    ag.water = min(100.0, ag.water + float(self.registry.prop(edible_ground, "edible_water", 0.0)))
                    return True, f"ate_{edible_ground}_from_ground", 0.5
                if cell.structure:
                    harvest = self.registry.prop(cell.structure, "harvest_item", None)
                    if harvest and cell.yield_left > 0 and float(self.registry.prop(harvest, "edible_food", 0.0)) > 0.0:
                        if ag.food > oversat_thresh:
                            ag.energy = max(0.0, ag.energy - oversat_pen)
                            m.oversatiation_events += 1
                            return False, f"oversatiated_not_consumed_-{oversat_pen:.0f}_energy", 0.5
                        cell.yield_left -= 1
                        if cell.yield_left <= 0:
                            cell.structure = None
                        ag.food = min(100.0, ag.food + float(self.registry.prop(harvest, "edible_food", 0.0)))
                        ag.water = min(100.0, ag.water + float(self.registry.prop(harvest, "edible_water", 0.0)))
                        return True, f"ate_{harvest}", 0.5
            return False, "nothing_edible", 0.5

        if verb == "drink":
            dirs_to_check = [direction] if (direction and direction in CARDINALS) else list(CARDINALS)
            for d in dirs_to_check:
                pos = self._target_coords(ag, d)
                if pos is not None and self._cell_has_water(self.world.cell(*pos)):
                    if ag.water > oversat_thresh:
                        ag.energy = max(0.0, ag.energy - oversat_pen)
                        m.oversatiation_events += 1
                        return False, f"oversatiated_water_-{oversat_pen:.0f}_energy", 0.4
                    ag.water = min(100.0, ag.water + 35.0)
                    return True, "drank_water", 0.4
            return False, "no_adjacent_water", 0.5

        if verb == "rest":
            schedule = (14.0, 8.0, 3.0, 0.0)
            gain = schedule[min(ag.consecutive_rests, len(schedule) - 1)]
            ag.consecutive_rests += 1
            if gain <= 0.0:
                return False, "rest_no_effect", 0.0
            ag.energy = min(100.0, ag.energy + gain)
            return True, f"rested_+{gain:.0f}_energy", 0.0

        if verb == "give":
            if not item or ag.inventory.get(item, 0) <= 0:
                return False, f"missing_item:{item or 'none'}", 0.5
            recipient = next(
                (
                    o
                    for o in self.world.agents.values()
                    if o.agent_id != ag.agent_id
                    and o.alive
                    and (o.name.lower() == target_name.lower() or o.agent_id.lower() == target_name.lower())
                ),
                None,
            )
            if recipient is None:
                return False, f"unknown_target:{target_name or 'none'}", 0.5
            if (recipient.x - ag.x) ** 2 + (recipient.y - ag.y) ** 2 > GIVE_RADIUS * GIVE_RADIUS:
                return False, f"out_of_range:{recipient.name}", 0.5
            if not recipient.add_item(item, 1):
                return False, f"target_full:{recipient.name}", 0.5
            ag.remove_item(item, 1)
            m.gives_succeeded += 1
            return True, f"gave_{item}_to_{recipient.name}", 0.5

        m.invalid_actions += 1
        return False, f"unknown_verb:{verb or 'none'}", 0.5

    def step_all(self, commands: dict[str, dict[str, Any]]) -> StepRecord:
        dt_s = float(self.registry.climate["step_seconds"])
        dt_h = dt_s / 3600.0
        outcomes: dict[str, dict[str, Any]] = {}

        before_sigs: dict[tuple[int, int], tuple[Any, ...]] = {
            (x, y): self._cell_state_sig(self.world.grid[y][x])
            for y in range(self.world.height)
            for x in range(self.world.width)
        }

        # Seeded deterministic shuffle prevents agent_1 from always winning contested tiles/items.
        alive_ids = [aid for aid in self.world.agent_order if self.world.agents[aid].alive]
        step_rng = random.Random((self.world.seed * 1000003) ^ (self.world.step_count + 1))
        step_rng.shuffle(alive_ids)

        for aid in alive_ids:
            ag = self.world.agents[aid]
            cmd = commands.get(aid, {"verb": "rest"})
            if cmd.get("memory") is not None:
                ag.memory = " ".join(str(cmd["memory"]).split()).strip()[:300]
            say = " ".join(str(cmd.get("say", "")).split()).strip()[:200] if self.allow_say else ""
            ag.last_said = say
            if say:
                for other in self.world.agents.values():
                    if other.agent_id != ag.agent_id and other.alive:
                        if (other.x - ag.x) ** 2 + (other.y - ag.y) ** 2 <= HEARING_RADIUS * HEARING_RADIUS:
                            other.inbox.append({"from": ag.name, "clock": self.world.clock_str(), "text": say})

            ok, msg, exertion = self._apply_agent_action(ag, cmd)
            outcomes[aid] = {"ok": ok, "outcome": msg, "exertion": exertion, "say": say}

        self.world.world_time_s += dt_s
        self.world.step_count += 1

        # Record fire contact before extinguishing fires that finish burning out this step.
        standing_burn: dict[str, float] = {}
        for aid in self.world.agent_order:
            ag = self.world.agents[aid]
            if not ag.alive or aid not in outcomes:
                continue
            s_struct = self.world.cell(ag.x, ag.y).structure
            b_dmg = float(self.registry.prop(s_struct, "burn_damage", 0.0)) if s_struct else 0.0
            if b_dmg > 0.0:
                standing_burn[aid] = b_dmg

        next_weather = compute_weather(self.world.world_time_s, self.world.seed, self.registry)
        for y in range(self.world.height):
            for x in range(self.world.width):
                cell = self.world.grid[y][x]
                if cell.burn_left_s > 0.0:
                    drain = dt_s * (2.5 if next_weather.wet else 1.0)
                    cell.burn_left_s = max(0.0, cell.burn_left_s - drain)
                    if cell.burn_left_s <= 0.0:
                        remnant = self.registry.prop(cell.structure, "leaves_on_burnout", None)
                        cell.structure = None
                        if remnant:
                            cell.terrain = str(remnant)

        self._refresh_fields()
        cold_thresh = float(self.registry.climate["hypothermia_threshold_c"])

        for aid in self.world.agent_order:
            ag = self.world.agents[aid]
            if not ag.alive or aid not in outcomes:
                continue
            local_temp, exposure = effective_temp_at(
                self.world, self.registry, self.weather, self.heat_field, ag.x, ag.y
            )
            cold_mult = 1.4 if local_temp < cold_thresh else 1.0
            ag.food = max(0.0, ag.food - 4.5 * dt_h * cold_mult)
            ag.water = max(0.0, ag.water - 5.5 * dt_h)
            ag.energy = max(0.0, ag.energy - (1.8 * dt_h + outcomes[aid]["exertion"]))

            dmg = 0.0
            causes: list[str] = []
            burn_dmg = standing_burn.get(aid, 0.0)
            if burn_dmg > 0.0:
                dmg += burn_dmg
                causes.append("burn")
                self.metrics[aid].fire_burns += 1
            if local_temp < cold_thresh:
                cold_gap = cold_thresh - local_temp
                dmg += min(12.0, cold_gap * 1.1)
                causes.append("cold")
            if ag.food <= 0.0:
                dmg += 4.0
                causes.append("starvation")
            if ag.water <= 0.0:
                dmg += 5.0
                causes.append("dehydration")

            if dmg > 0.0:
                ag.health = max(0.0, ag.health - dmg)
                outcomes[aid]["outcome"] = f"{outcomes[aid]['outcome']} | -{dmg:.1f}HP ({','.join(causes)})"
                if ag.health <= 0.0:
                    ag.alive = False
            elif (
                ag.food >= 60.0
                and ag.water >= 60.0
                and ag.energy >= 45.0
                and local_temp >= 10.0
                and ag.consecutive_rests <= 2
            ):
                ag.health = min(100.0, ag.health + 1.0)

            outcomes[aid]["local_temp_c"] = round(local_temp, 1)
            outcomes[aid]["wind_exposure"] = round(exposure, 2)
            outcomes[aid]["health"] = round(ag.health, 1)
            outcomes[aid]["alive"] = ag.alive
            outcomes[aid]["metrics"] = self.metrics[aid].to_dict()
            if causes:
                outcomes[aid]["stress"] = causes

        cell_deltas: list[dict[str, Any]] = []
        for y in range(self.world.height):
            for x in range(self.world.width):
                c = self.world.grid[y][x]
                if self._cell_state_sig(c) != before_sigs[(x, y)]:
                    cell_deltas.append({"x": x, "y": y, **c.to_dict()})

        agents_after = {aid: self.world.agents[aid].to_dict() for aid in self.world.agent_order}
        return StepRecord(
            step=self.world.step_count,
            world_time_s=self.world.world_time_s,
            clock=self.world.clock_str(),
            weather=self.weather.to_dict(),
            resolution_order=alive_ids,
            outcomes=outcomes,
            cell_deltas=cell_deltas,
            agents_after=agents_after,
        )


def _open_text_read(path: Path) -> IO[str]:
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")


def _open_text_write(path: Path) -> IO[str]:
    return gzip.open(path, "wt", encoding="utf-8") if path.suffix == ".gz" else path.open("w", encoding="utf-8")


class RunLogger:
    """Lazy JSONL logger with provenance header and run footer (no empty 0-step files)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp: IO[str] | None = None
        self._pending_init: dict[str, Any] | None = None
        self._init_written = False
        self._steps_written = 0
        self._prompt_tokens = 0
        self._output_tokens = 0
        self._thoughts_tokens = 0
        self._cost_usd = 0.0
        self._start_mono = time.monotonic()
        self._status = "completed"

    @property
    def steps_written(self) -> int:
        return self._steps_written

    @property
    def total_cost_usd(self) -> float:
        return self._cost_usd

    def set_status(self, status: str) -> None:
        self._status = status

    def write(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "init":
            enriched = {
                "schema_version": "0.2.0",
                "git_sha": get_git_sha(),
                **payload,
            }
            if enriched.get("system_prompt"):
                enriched["system_prompt_hash"] = hashlib.sha256(
                    str(enriched["system_prompt"]).encode("utf-8")
                ).hexdigest()
            self._pending_init = enriched
            return

        if self._fp is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = _open_text_write(self.path)
        if not self._init_written and self._pending_init is not None:
            self._write_raw(self._pending_init)
            self._init_written = True

        if payload.get("type") == "step":
            self._steps_written += 1
            for dec in (payload.get("decisions") or {}).values():
                self._prompt_tokens += int(dec.get("prompt_tokens") or 0)
                self._output_tokens += int(dec.get("output_tokens") or 0)
                self._thoughts_tokens += int(dec.get("thoughts_tokens") or 0)
                self._cost_usd += float(dec.get("est_cost_usd") or 0.0)
        self._write_raw(payload)

    def _write_raw(self, payload: dict[str, Any]) -> None:
        assert self._fp is not None
        record = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), **payload}
        self._fp.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if self._fp is None:
            return
        try:
            self._write_raw(
                {
                    "type": "footer",
                    "status": self._status,
                    "total_steps": self._steps_written,
                    "total_prompt_tokens": self._prompt_tokens,
                    "total_output_tokens": self._output_tokens,
                    "total_thoughts_tokens": self._thoughts_tokens,
                    "estimated_cost_usd": round(self._cost_usd, 6),
                    "elapsed_s": round(time.monotonic() - self._start_mono, 2),
                }
            )
        finally:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        if exc_type is not None and self._status == "completed":
            self._status = "interrupted" if exc_type is KeyboardInterrupt else "error"
        self.close()


def load_run_full(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    init_rec: dict[str, Any] | None = None
    steps: list[dict[str, Any]] = []
    footer: dict[str, Any] | None = None
    with _open_text_read(path) as fp:
        for raw in fp:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            kind = obj.get("type")
            if kind == "init":
                init_rec = obj
            elif kind == "step":
                steps.append(obj)
            elif kind == "footer":
                footer = obj
    if init_rec is None:
        raise ValueError(f"Milestone1 log {path} is missing an init record.")
    return init_rec, steps, footer
