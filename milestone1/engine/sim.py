from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

VERBS: tuple[str, ...] = ("move", "pick_up", "place", "combine", "eat", "drink", "rest", "give")
HEARING_RADIUS = 6
GIVE_RADIUS = 2


@dataclass(frozen=True, slots=True)
class StepRecord:
    step: int
    world_time_s: float
    clock: str
    weather: dict[str, Any]
    outcomes: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "world_time_s": round(self.world_time_s, 1),
            "clock": self.clock,
            "weather": self.weather,
            "outcomes": self.outcomes,
        }


class Simulation:
    def __init__(self, world: World, registry: Registry) -> None:
        self.world = world
        self.registry = registry
        self.weather: WeatherState = compute_weather(world.world_time_s, world.seed, registry)
        self.heat_field: list[list[float]] = compute_heat_field(world, registry)

    def any_alive(self) -> bool:
        return any(a.alive for a in self.world.agents.values())

    def _refresh_fields(self) -> None:
        self.weather = compute_weather(self.world.world_time_s, self.world.seed, self.registry)
        self.heat_field = compute_heat_field(self.world, self.registry)

    def _cell_symbol(self, x: int, y: int) -> str:
        mat = self.world.grid[y][x].material
        if not mat:
            return "."
        return str(self.registry.prop(mat, "symbol", "?"))

    def render_ascii(self) -> str:
        agent_pos = {(a.x, a.y): str(i + 1) for i, a in enumerate(self.world.agents.values()) if a.alive}
        rows: list[str] = []
        for y in range(self.world.height):
            chars = [agent_pos.get((x, y), self._cell_symbol(x, y)) for x in range(self.world.width)]
            rows.append("".join(chars))
        return "\n".join(rows)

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
                    nearby_agents.append(
                        {
                            "name": o.name,
                            "dx": dx,
                            "dy": dy,
                            "last_action": o.last_action or "idle",
                            "inventory": dict(sorted(o.inventory.items())),
                        }
                    )
                else:
                    row.append(self._cell_symbol(nx, ny))
            local_map.append("".join(row))

        adjacent: dict[str, Any] = {}
        for d_name in ("here", "up", "down", "left", "right"):
            dx, dy = DIR_MAP[d_name]
            nx, ny = ag.x + dx, ag.y + dy
            if not self.world.in_bounds(nx, ny):
                adjacent[d_name] = {"in_bounds": False}
            else:
                cell = self.world.cell(nx, ny)
                adjacent[d_name] = {
                    "in_bounds": True,
                    "material": cell.material,
                    "solid": bool(self.registry.prop(cell.material, "solid", False)),
                }

        heard = list(ag.inbox[-6:])
        ag.inbox.clear()

        return {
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

        ag.last_action = verb

        if verb == "move":
            pos = self._target_coords(ag, direction)
            if pos is None or direction == "here":
                return False, f"invalid_dir:{direction or 'none'}", 0.5
            nx, ny = pos
            if not self.world.is_walkable(nx, ny, self.registry):
                return False, f"blocked_by_{self.world.cell(nx, ny).material or 'edge'}", 0.8
            if self._occupied_by_agent(nx, ny, ag.agent_id):
                return False, "blocked_by_agent", 0.8
            ag.x, ag.y = nx, ny
            return True, f"moved_{direction}_to_({nx},{ny})", 1.8

        if verb == "pick_up":
            dirs_to_check = [direction] if direction in DIR_MAP else ["here", "up", "down", "left", "right"]
            for d in dirs_to_check:
                pos = self._target_coords(ag, d)
                if pos is None:
                    continue
                cell = self.world.cell(*pos)
                if not cell.material:
                    continue
                if self.registry.prop(cell.material, "pickable", False):
                    if not ag.add_item(cell.material, 1):
                        return False, "inventory_full", 0.5
                    picked = cell.material
                    cell.material = None
                    cell.yield_left = 0
                    return True, f"picked_up_{picked}", 1.5
                harvest = self.registry.prop(cell.material, "harvest_item", None)
                if harvest and cell.yield_left > 0:
                    if not ag.add_item(str(harvest), 1):
                        return False, "inventory_full", 0.5
                    cell.yield_left -= 1
                    src_mat = cell.material
                    if cell.yield_left <= 0:
                        cell.material = None
                    return True, f"harvested_{harvest}_from_{src_mat}", 2.5
            return False, "nothing_to_pick_up", 0.5

        if verb == "place":
            if not item or ag.inventory.get(item, 0) <= 0:
                return False, f"missing_item:{item or 'none'}", 0.5
            if not self.registry.prop(item, "placeable", False):
                return False, f"not_placeable:{item}", 0.5
            dirs_to_check = [direction] if direction in ("up", "down", "left", "right") else ["up", "down", "left", "right"]
            for d in dirs_to_check:
                pos = self._target_coords(ag, d)
                if pos is None:
                    continue
                if self.world.cell(*pos).material is None and not self._occupied_by_agent(*pos):
                    ag.remove_item(item, 1)
                    self.world.grid[pos[1]][pos[0]] = Cell(material=item, yield_left=1)
                    return True, f"placed_{item}_at_({pos[0]},{pos[1]})", 2.0
            return False, "no_empty_adjacent_tile", 0.5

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
            dirs_to_check = [direction] if direction in ("up", "down", "left", "right") else ["up", "down", "left", "right"]

            if not (have_a and have_b):
                missing = item_b if have_a else (item if have_b else None)
                if missing is None:
                    return False, f"missing_inputs:{item},{item_b}", 0.5
                for d in dirs_to_check:
                    pos = self._target_coords(ag, d)
                    if pos is not None and self.world.cell(*pos).material == missing:
                        adj_pos = pos
                        adj_mat = missing
                        break
                if adj_pos is None:
                    return False, f"missing_input:{missing}", 0.5

            if "add_burn_s" in rule:
                if adj_pos is None:
                    for d in dirs_to_check:
                        pos = self._target_coords(ag, d)
                        if pos is not None and self.world.cell(*pos).material in (item, item_b):
                            adj_pos = pos
                            adj_mat = self.world.cell(*pos).material
                            break
                if adj_pos is None:
                    return False, "no_adjacent_target_to_fuel", 0.5
                for c in rule.get("consume", []):
                    ag.remove_item(c, 1)
                self.world.cell(*adj_pos).burn_left_s += float(rule["add_burn_s"])
                return True, f"fed_{adj_mat}_at_({adj_pos[0]},{adj_pos[1]})", 2.0

            place_res = rule.get("place_result")
            if place_res:
                target_pos = adj_pos
                if target_pos is None:
                    for d in dirs_to_check:
                        pos = self._target_coords(ag, d)
                        if pos is not None and self.world.cell(*pos).material is None and not self._occupied_by_agent(*pos):
                            target_pos = pos
                            break
                if target_pos is None:
                    return False, "no_space_for_result", 0.5
                for c in rule.get("consume", []):
                    if adj_pos is not None and c == adj_mat:
                        continue
                    if not ag.remove_item(c, 1):
                        return False, f"missing_consumable:{c}", 0.5
                burn_s = float(self.registry.prop(place_res, "burn_time_s", 0.0))
                self.world.grid[target_pos[1]][target_pos[0]] = Cell(material=place_res, burn_left_s=burn_s)
                return True, f"created_{place_res}_at_({target_pos[0]},{target_pos[1]})", 2.5

            return False, "invalid_interaction_rule", 0.5

        if verb == "eat":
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
                ag.remove_item(edible_item, 1)
                ag.food = min(100.0, ag.food + food_v)
                ag.water = min(100.0, ag.water + water_v)
                return True, f"ate_{edible_item}", 0.5
            for d in ("here", "up", "down", "left", "right"):
                pos = self._target_coords(ag, d)
                if pos is None:
                    continue
                cell = self.world.cell(*pos)
                if not cell.material:
                    continue
                if float(self.registry.prop(cell.material, "edible_food", 0.0)) > 0.0:
                    mat = cell.material
                    ag.food = min(100.0, ag.food + float(self.registry.prop(mat, "edible_food", 0.0)))
                    ag.water = min(100.0, ag.water + float(self.registry.prop(mat, "edible_water", 0.0)))
                    cell.material = None
                    return True, f"ate_{mat}_from_ground", 0.5
                harvest = self.registry.prop(cell.material, "harvest_item", None)
                if harvest and cell.yield_left > 0 and float(self.registry.prop(harvest, "edible_food", 0.0)) > 0.0:
                    cell.yield_left -= 1
                    if cell.yield_left <= 0:
                        cell.material = None
                    ag.food = min(100.0, ag.food + float(self.registry.prop(harvest, "edible_food", 0.0)))
                    ag.water = min(100.0, ag.water + float(self.registry.prop(harvest, "edible_water", 0.0)))
                    return True, f"ate_{harvest}", 0.5
            return False, "nothing_edible", 0.5

        if verb == "drink":
            for d in ("up", "down", "left", "right"):
                pos = self._target_coords(ag, d)
                if pos is not None and self.registry.prop(self.world.cell(*pos).material, "drinkable", False):
                    ag.water = min(100.0, ag.water + 35.0)
                    return True, "drank_water", 0.4
            return False, "no_adjacent_water", 0.5

        if verb == "rest":
            ag.energy = min(100.0, ag.energy + 14.0)
            return True, "rested", 0.0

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
            return True, f"gave_{item}_to_{recipient.name}", 0.5

        return False, f"unknown_verb:{verb or 'none'}", 0.5

    def step_all(self, commands: dict[str, dict[str, Any]]) -> StepRecord:
        dt_s = float(self.registry.climate["step_seconds"])
        dt_h = dt_s / 3600.0
        outcomes: dict[str, dict[str, Any]] = {}

        for aid in self.world.agent_order:
            ag = self.world.agents[aid]
            if not ag.alive:
                continue
            cmd = commands.get(aid, {"verb": "rest"})
            if cmd.get("memory") is not None:
                ag.memory = " ".join(str(cmd["memory"]).split()).strip()[:300]
            say = " ".join(str(cmd.get("say", "")).split()).strip()[:200]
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

        next_weather = compute_weather(self.world.world_time_s, self.world.seed, self.registry)
        for y in range(self.world.height):
            for x in range(self.world.width):
                cell = self.world.grid[y][x]
                if cell.burn_left_s > 0.0:
                    drain = dt_s * (2.5 if next_weather.wet else 1.0)
                    cell.burn_left_s = max(0.0, cell.burn_left_s - drain)
                    if cell.burn_left_s <= 0.0:
                        cell.material = None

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
                if ag.health <= 0.0:
                    ag.alive = False
            elif ag.food >= 55.0 and ag.water >= 55.0 and ag.energy >= 40.0:
                ag.health = min(100.0, ag.health + 1.5)

            outcomes[aid]["local_temp_c"] = round(local_temp, 1)
            outcomes[aid]["wind_exposure"] = round(exposure, 2)
            outcomes[aid]["health"] = round(ag.health, 1)
            outcomes[aid]["alive"] = ag.alive
            if causes:
                outcomes[aid]["stress"] = causes

        return StepRecord(
            step=self.world.step_count,
            world_time_s=self.world.world_time_s,
            clock=self.world.clock_str(),
            weather=self.weather.to_dict(),
            outcomes=outcomes,
        )


class RunLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")

    def write(self, payload: dict[str, Any]) -> None:
        record = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), **payload}
        self._fp.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
