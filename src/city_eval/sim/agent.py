"""Grounded natural-world agent state, line-of-sight observation, notes, and property-based physics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from city_eval.world.materials import PhysicalObject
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
    WRITE_NOTE = "write_note"
    STRIKE = "strike"
    PICK_UP = "pick_up"
    DROP = "drop"
    ATTACH = "attach"
    PUSH = "push"


MOVE_DELTAS: dict[ActionType, tuple[int, int]] = {
    ActionType.MOVE_NORTH: (0, -1),
    ActionType.MOVE_SOUTH: (0, 1),
    ActionType.MOVE_EAST: (1, 0),
    ActionType.MOVE_WEST: (-1, 0),
}

DIR_DELTAS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}

NEIGHBOR_8_DELTAS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
)


@dataclass(slots=True)
class AgentState:
    agent_id: str
    name: str
    x: int
    y: int
    goal: str
    energy: float = 80.0
    hydration: float = 80.0
    berries: int = 0
    mass: float = 50.0
    max_carry_mass: float = 65.0
    vision_radius: int = 7
    notes: list[str] = field(default_factory=list)
    inventory: list[PhysicalObject] = field(default_factory=list)

    @property
    def carried_mass(self) -> float:
        return round(sum(o.total_mass for o in self.inventory), 2)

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
            "mass": self.mass,
            "carried_mass": self.carried_mass,
            "max_carry_mass": self.max_carry_mass,
            "vision_radius": self.vision_radius,
            "inventory": [o.to_dict() for o in self.inventory],
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class StepResult:
    tick: int
    action: str
    success: bool
    outcome: str
    agent_after: dict[str, Any]
    depleted_bush: tuple[int, int] | None = None
    cleared_tile: tuple[int, int] | None = None
    world_objects: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "action": self.action,
            "success": self.success,
            "outcome": self.outcome,
            "agent_after": self.agent_after,
            "depleted_bush": list(self.depleted_bush) if self.depleted_bush is not None else None,
            "cleared_tile": list(self.cleared_tile) if self.cleared_tile is not None else None,
            "world_objects": list(self.world_objects),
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
    """Deterministically pick a walkable tile near the center of the world."""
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
    """Deterministic physics & observation engine with property-based objects and zero hardcoded recipes."""

    def __init__(self, world: WorldState, agent: AgentState) -> None:
        self.world = world
        self.agent = agent
        self.depleted_bushes: set[tuple[int, int]] = set()
        self.world_objects: list[PhysicalObject] = []
        self._obj_seq = 0
        self._sync_world_agents()

    def _next_obj_id(self, prefix: str) -> str:
        self._obj_seq += 1
        return f"{prefix}_{self._obj_seq}"

    def _sync_world_agents(self) -> None:
        self.world.agents = [self.agent.to_dict()]

    def _objects_at(self, x: int, y: int) -> list[PhysicalObject]:
        return [o for o in self.world_objects if o.x == x and o.y == y]

    def _is_water_tile(self, tile: Tile) -> bool:
        return tile.terrain in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER)

    def _floating_carrier_at(self, x: int, y: int) -> PhysicalObject | None:
        return next(
            (o for o in self._objects_at(x, y) if o.can_float(extra_load=self.agent.mass)),
            None,
        )

    def _tile_passable_for_agent(self, tile: Tile) -> bool:
        if tile.walkable:
            return True
        if self._is_water_tile(tile):
            if self._floating_carrier_at(tile.x, tile.y) is not None:
                return True
            if tile.terrain is TerrainType.SHALLOW_WATER and any(
                o.supports_shallow_crossing() for o in self._objects_at(tile.x, tile.y)
            ):
                return True
        return False

    def _nearby_interaction_tiles(self) -> list[Tile]:
        result: list[Tile] = []
        for dx, dy in NEIGHBOR_8_DELTAS:
            nx, ny = self.agent.x + dx, self.agent.y + dy
            if self.world.in_bounds(nx, ny):
                result.append(self.world.tile_at(nx, ny))
        return result

    def _can_drink_water(self) -> bool:
        return any(self._is_water_tile(t) for t in self._nearby_interaction_tiles())

    def _adjacent_berry_bush(self) -> Tile | None:
        return next(
            (
                t
                for t in self._nearby_interaction_tiles()
                if t.feature is FeatureType.BERRY_BUSH and (t.x, t.y) not in self.depleted_bushes
            ),
            None,
        )

    def _resolve_target_tile(self, direction: str | None) -> Tile | None:
        if direction and direction in DIR_DELTAS:
            dx, dy = DIR_DELTAS[direction]
            nx, ny = self.agent.x + dx, self.agent.y + dy
            return self.world.tile_at(nx, ny) if self.world.in_bounds(nx, ny) else None
        return None

    def build_observation(self) -> dict[str, Any]:
        """Construct the agent's raw, line-of-sight-filtered natural observation."""
        r = self.agent.vision_radius
        visible_count = 0
        visible_objects: list[dict[str, Any]] = []
        obj_coords = {(o.x, o.y) for o in self.world_objects if o.x is not None and o.y is not None}

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                d2 = dx * dx + dy * dy
                if d2 > r * r:
                    continue
                nx, ny = self.agent.x + dx, self.agent.y + dy
                if not self.world.in_bounds(nx, ny):
                    continue
                if not _has_line_of_sight(self.world, self.agent.x, self.agent.y, nx, ny):
                    continue
                visible_count += 1
                if (nx, ny) in obj_coords:
                    for obj in self._objects_at(nx, ny):
                        d = obj.to_dict()
                        d["dx"] = dx
                        d["dy"] = dy
                        visible_objects.append(d)

        cardinals: dict[str, dict[str, Any]] = {}
        for name, (dx, dy) in DIR_DELTAS.items():
            nx, ny = self.agent.x + dx, self.agent.y + dy
            if not self.world.in_bounds(nx, ny):
                cardinals[name] = {"in_bounds": False, "walkable": False}
            else:
                t = self.world.tile_at(nx, ny)
                cardinals[name] = {
                    "in_bounds": True,
                    "terrain": t.terrain.value,
                    "feature": "empty_bush" if (nx, ny) in self.depleted_bushes else t.feature.value,
                    "walkable": self._tile_passable_for_agent(t),
                    "objects": [o.to_dict() for o in self._objects_at(nx, ny)],
                }

        map_r = min(5, r)
        local_map: list[str] = []
        for dy in range(-map_r, map_r + 1):
            row_chars: list[str] = []
            for dx in range(-map_r, map_r + 1):
                if dx == 0 and dy == 0:
                    row_chars.append("@")
                    continue
                nx, ny = self.agent.x + dx, self.agent.y + dy
                if not self.world.in_bounds(nx, ny):
                    row_chars.append("X")
                    continue
                if dx * dx + dy * dy > r * r or not _has_line_of_sight(self.world, self.agent.x, self.agent.y, nx, ny):
                    row_chars.append("?")
                    continue
                if (nx, ny) in obj_coords:
                    row_chars.append("O")
                    continue
                t = self.world.tile_at(nx, ny)
                if self._is_water_tile(t):
                    row_chars.append("~")
                elif t.feature is FeatureType.BERRY_BUSH and (nx, ny) not in self.depleted_bushes:
                    row_chars.append("B")
                elif not t.walkable:
                    row_chars.append("#")
                elif t.terrain is TerrainType.DIRT_PATH:
                    row_chars.append("=")
                else:
                    row_chars.append(".")
            local_map.append("".join(row_chars))

        current_tile = self.world.tile_at(self.agent.x, self.agent.y)
        return {
            "tick": self.world.tick,
            "world_size": {"width": self.world.width, "height": self.world.height},
            "agent": self.agent.to_dict(),
            "local_map_legend": "@=you .=walkable ==path ~=water #=obstacle B=berry_bush O=object ?=occluded X=edge (north=up, east=right)",
            "local_map": local_map,
            "current_tile": {
                "terrain": current_tile.terrain.value,
                "elevation": round(current_tile.elevation, 3),
                "moisture": round(current_tile.moisture, 3),
                "objects": [o.to_dict() for o in self._objects_at(self.agent.x, self.agent.y)],
            },
            "adjacent": cardinals,
            "nearby_objects": visible_objects[:20],
            "visible_tile_count": visible_count,
            "valid_actions": [a.value for a in ActionType],
        }

    def _clear_tile_feature(self, tile: Tile) -> None:
        tile.feature = FeatureType.NONE
        tile.blocks_sight = False
        if not self._is_water_tile(tile):
            tile.walkable = True
            tile.move_cost = tile.move_cost or 1.0

    def step(self, action_name: str, action_args: dict[str, Any] | None = None) -> StepResult:
        """Apply one raw physical action deterministically and advance the world tick."""
        args = action_args or {}
        self.world.tick += 1
        self.agent.hydration = max(0.0, self.agent.hydration - 0.8)
        self.agent.energy = max(0.0, self.agent.energy - 0.4)

        try:
            action = ActionType(action_name)
        except ValueError:
            outcome = f"invalid_action:{action_name}"
            self._sync_world_agents()
            return StepResult(
                self.world.tick,
                action_name,
                False,
                outcome,
                self.agent.to_dict(),
                world_objects=[o.to_dict() for o in self.world_objects],
            )

        success = False
        outcome = "no_op"
        depleted_bush: tuple[int, int] | None = None
        cleared_tile: tuple[int, int] | None = None

        if action in MOVE_DELTAS:
            dx, dy = MOVE_DELTAS[action]
            nx, ny = self.agent.x + dx, self.agent.y + dy
            if not self.world.in_bounds(nx, ny):
                outcome = "blocked_by_world_boundary"
            else:
                cur_tile = self.world.tile_at(self.agent.x, self.agent.y)
                target = self.world.tile_at(nx, ny)
                cur_float = self._floating_carrier_at(self.agent.x, self.agent.y) if self._is_water_tile(cur_tile) else None

                if self._tile_passable_for_agent(target):
                    cost = target.move_cost or 1.0
                    self.agent.x = nx
                    self.agent.y = ny
                    self.agent.energy = max(0.0, self.agent.energy - 1.0 * cost)
                    success = True
                    outcome = f"moved_to_({nx},{ny})_{target.terrain.value}"
                elif cur_float is not None and self._is_water_tile(target):
                    # Floating structure carries the agent across water
                    cur_float.x = nx
                    cur_float.y = ny
                    self.agent.x = nx
                    self.agent.y = ny
                    self.agent.energy = max(0.0, self.agent.energy - 1.2)
                    success = True
                    outcome = f"floated_on_{cur_float.obj_id}_to_({nx},{ny})"
                else:
                    blocker = target.feature.value if target.feature is not FeatureType.NONE else target.terrain.value
                    outcome = f"blocked_by_{blocker}"

        elif action is ActionType.DRINK_WATER:
            if self._can_drink_water():
                self.agent.hydration = min(100.0, self.agent.hydration + 35.0)
                success = True
                outcome = "drank_water_+35_hydration"
            else:
                outcome = "failed_no_adjacent_water"

        elif action is ActionType.GATHER_BERRIES:
            bush_tile = self._adjacent_berry_bush()
            if bush_tile is not None:
                depleted_bush = (bush_tile.x, bush_tile.y)
                self.depleted_bushes.add(depleted_bush)
                self.agent.berries += 2
                success = True
                outcome = f"gathered_2_berries_from_({bush_tile.x},{bush_tile.y})"
            else:
                outcome = "failed_no_adjacent_berry_bush"

        elif action is ActionType.EAT_BERRIES:
            if self.agent.berries > 0:
                self.agent.berries -= 1
                self.agent.energy = min(100.0, self.agent.energy + 25.0)
                self.agent.hydration = min(100.0, self.agent.hydration + 6.0)
                success = True
                outcome = "ate_berry_+25_energy_+6_hydration"
            else:
                outcome = "failed_no_berries_in_inventory"

        elif action is ActionType.REST:
            self.agent.energy = min(100.0, self.agent.energy + 12.0)
            success = True
            outcome = "rested_+12_energy"

        elif action is ActionType.WRITE_NOTE:
            text = " ".join(str(args.get("text", "")).split()).strip()
            if text:
                self.agent.notes.append(f"[t={self.world.tick}] {text[:220]}")
                success = True
                outcome = f"note_saved_({len(self.agent.notes)}_total)"
            else:
                outcome = "failed_empty_note_text"

        elif action is ActionType.STRIKE:
            direction = str(args.get("direction", "")).lower().strip()
            target = self._resolve_target_tile(direction)
            if target is None:
                # If direction omitted, pick first adjacent strikable feature
                target = next(
                    (
                        t
                        for t in self._nearby_interaction_tiles()
                        if t.feature
                        in (
                            FeatureType.OAK_TREE,
                            FeatureType.PINE_TREE,
                            FeatureType.FALLEN_LOG,
                            FeatureType.BOULDER,
                            FeatureType.BUSH,
                            FeatureType.BERRY_BUSH,
                        )
                    ),
                    None,
                )
            if target is None:
                outcome = "failed_nothing_adjacent_to_strike"
            elif target.feature in (FeatureType.OAK_TREE, FeatureType.PINE_TREE):
                self._clear_tile_feature(target)
                cleared_tile = (target.x, target.y)
                log_obj = PhysicalObject(self._next_obj_id("log"), ["wood_log"], target.x, target.y)
                vine_obj = PhysicalObject(self._next_obj_id("vine"), ["vine"], target.x, target.y)
                self.world_objects.extend([log_obj, vine_obj])
                self.agent.energy = max(0.0, self.agent.energy - 3.0)
                success = True
                outcome = f"struck_tree_dropped_{log_obj.obj_id}_and_{vine_obj.obj_id}"
            elif target.feature is FeatureType.FALLEN_LOG:
                self._clear_tile_feature(target)
                cleared_tile = (target.x, target.y)
                log_obj = PhysicalObject(self._next_obj_id("log"), ["wood_log"], target.x, target.y)
                self.world_objects.append(log_obj)
                self.agent.energy = max(0.0, self.agent.energy - 2.0)
                success = True
                outcome = f"struck_fallen_log_dropped_{log_obj.obj_id}"
            elif target.feature is FeatureType.BOULDER:
                self._clear_tile_feature(target)
                cleared_tile = (target.x, target.y)
                stone_obj = PhysicalObject(self._next_obj_id("stone"), ["stone"], target.x, target.y)
                self.world_objects.append(stone_obj)
                self.agent.energy = max(0.0, self.agent.energy - 4.0)
                success = True
                outcome = f"struck_boulder_dropped_{stone_obj.obj_id}"
            elif target.feature in (FeatureType.BUSH, FeatureType.BERRY_BUSH):
                self._clear_tile_feature(target)
                cleared_tile = (target.x, target.y)
                branch_obj = PhysicalObject(self._next_obj_id("branch"), ["branch"], target.x, target.y)
                vine_obj = PhysicalObject(self._next_obj_id("vine"), ["vine"], target.x, target.y)
                self.world_objects.extend([branch_obj, vine_obj])
                self.agent.energy = max(0.0, self.agent.energy - 1.5)
                success = True
                outcome = f"struck_bush_dropped_{branch_obj.obj_id}_and_{vine_obj.obj_id}"
            else:
                outcome = f"failed_cannot_strike_{target.feature.value}"

        elif action is ActionType.PICK_UP:
            direction = str(args.get("direction", "")).lower().strip()
            item_id = str(args.get("item_a", "")).strip()
            candidates: list[PhysicalObject] = []
            if direction and direction in DIR_DELTAS:
                t = self._resolve_target_tile(direction)
                if t is not None:
                    candidates = self._objects_at(t.x, t.y)
            else:
                candidates = self._objects_at(self.agent.x, self.agent.y)
                if not candidates:
                    for t in self._nearby_interaction_tiles():
                        candidates.extend(self._objects_at(t.x, t.y))
            chosen = next((o for o in candidates if o.obj_id == item_id), None) if item_id else (candidates[0] if candidates else None)
            if chosen is None:
                outcome = "failed_no_object_to_pick_up"
            elif self.agent.carried_mass + chosen.total_mass > self.agent.max_carry_mass:
                outcome = f"failed_too_heavy_({chosen.total_mass}kg)"
            else:
                self.world_objects.remove(chosen)
                chosen.x = None
                chosen.y = None
                self.agent.inventory.append(chosen)
                success = True
                outcome = f"picked_up_{chosen.obj_id}_({chosen.total_mass}kg)"

        elif action is ActionType.DROP:
            item_id = str(args.get("item_a", "")).strip()
            direction = str(args.get("direction", "")).lower().strip()
            chosen = next((o for o in self.agent.inventory if o.obj_id == item_id), None) if item_id else (self.agent.inventory[0] if self.agent.inventory else None)
            if chosen is None:
                outcome = "failed_no_item_in_inventory"
            else:
                target = self._resolve_target_tile(direction) if direction else self.world.tile_at(self.agent.x, self.agent.y)
                if target is None:
                    outcome = "failed_drop_out_of_bounds"
                elif not target.walkable and not self._is_water_tile(target):
                    outcome = f"failed_drop_blocked_by_{target.feature.value}"
                else:
                    self.agent.inventory.remove(chosen)
                    chosen.x = target.x
                    chosen.y = target.y
                    self.world_objects.append(chosen)
                    success = True
                    float_state = "floating" if (self._is_water_tile(target) and chosen.can_float(0.0)) else "placed"
                    outcome = f"dropped_{chosen.obj_id}_at_({target.x},{target.y})_{float_state}"

        elif action is ActionType.ATTACH:
            id_a = str(args.get("item_a", "")).strip()
            id_b = str(args.get("item_b", "")).strip()
            inv = self.agent.inventory
            binder = next((o for o in inv if o.has_bindable and o.obj_id not in (id_a, id_b)), None)
            non_binders = [o for o in inv if o is not binder]
            obj_a = next((o for o in inv if o.obj_id == id_a), None) if id_a else (non_binders[0] if len(non_binders) >= 1 else None)
            obj_b = next((o for o in inv if o.obj_id == id_b and o is not obj_a), None) if id_b else (
                next((o for o in non_binders if o is not obj_a), None)
            )
            if binder is None:
                # Allow attaching if one of obj_a/obj_b already has a bindable part (e.g. adding a log to a vine-bound bundle)
                if obj_a is not None and obj_b is not None and (obj_a.has_bindable or obj_b.has_bindable):
                    pass
                else:
                    outcome = "failed_need_bindable_material_(e.g._vine)"
            if outcome == "no_op":
                if obj_a is None or obj_b is None:
                    outcome = "failed_need_two_objects_in_inventory"
                else:
                    binder_parts = list(binder.parts) if binder is not None else []
                    new_obj = obj_a.attach(obj_b, new_id=self._next_obj_id("comp"), binder_parts=binder_parts)
                    self.agent.inventory.remove(obj_a)
                    self.agent.inventory.remove(obj_b)
                    if binder is not None:
                        self.agent.inventory.remove(binder)
                    self.agent.inventory.append(new_obj)
                    success = True
                    outcome = (
                        f"attached_{new_obj.obj_id}_mass={new_obj.total_mass}_"
                        f"buoyancy={new_obj.total_buoyancy}_lift={new_obj.net_lift}"
                    )

        elif action is ActionType.PUSH:
            direction = str(args.get("direction", "")).lower().strip()
            if direction not in DIR_DELTAS:
                outcome = "failed_push_requires_direction"
            else:
                dx, dy = DIR_DELTAS[direction]
                src_x, src_y = self.agent.x + dx, self.agent.y + dy
                dst_x, dst_y = src_x + dx, src_y + dy
                objs = self._objects_at(src_x, src_y) if self.world.in_bounds(src_x, src_y) else []
                if not objs:
                    outcome = "failed_no_object_in_direction_to_push"
                elif not self.world.in_bounds(dst_x, dst_y):
                    outcome = "failed_push_blocked_by_boundary"
                else:
                    dst_tile = self.world.tile_at(dst_x, dst_y)
                    if not dst_tile.walkable and not self._is_water_tile(dst_tile):
                        outcome = f"failed_push_blocked_by_{dst_tile.feature.value}"
                    else:
                        obj = objs[0]
                        obj.x = dst_x
                        obj.y = dst_y
                        self.agent.energy = max(0.0, self.agent.energy - 1.5)
                        success = True
                        outcome = f"pushed_{obj.obj_id}_to_({dst_x},{dst_y})"

        self._sync_world_agents()
        return StepResult(
            self.world.tick,
            action.value,
            success,
            outcome,
            self.agent.to_dict(),
            depleted_bush=depleted_bush,
            cleared_tile=cleared_tile,
            world_objects=[o.to_dict() for o in self.world_objects],
        )
