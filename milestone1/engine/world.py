from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

from milestone1.engine.registry import Registry

_LOOSE_SCATTER_ITEMS: frozenset[str] = frozenset({"wood", "stone", "berry"})
_TERRAIN_MATERIALS: frozenset[str] = frozenset({"water", "ash", "grass"})


class Cell:
    """Layered physical cell: terrain + optional structure + walkable ground_items."""

    __slots__ = ("terrain", "structure", "ground_items", "yield_left", "burn_left_s")

    def __init__(
        self,
        material: str | None = None,
        yield_left: int = 0,
        burn_left_s: float = 0.0,
        *,
        terrain: str = "grass",
        structure: str | None = None,
        ground_items: dict[str, int] | None = None,
        as_structure: bool = False,
    ) -> None:
        self.terrain: str = terrain
        self.structure: str | None = structure
        self.ground_items: dict[str, int] = dict(ground_items) if ground_items else {}
        self.yield_left: int = yield_left
        self.burn_left_s: float = burn_left_s
        if material is not None:
            self.material = material if not as_structure else None
            if as_structure:
                if material in _TERRAIN_MATERIALS:
                    self.terrain = material
                else:
                    self.structure = material

    @property
    def material(self) -> str | None:
        """Primary visible material for backward compatibility."""
        if self.structure is not None:
            return self.structure
        if self.ground_items:
            return next(iter(sorted(self.ground_items)))
        if self.terrain != "grass":
            return self.terrain
        return None

    @material.setter
    def material(self, value: str | None) -> None:
        if value is None:
            self.structure = None
            self.ground_items.clear()
            if self.terrain == "water":
                self.terrain = "grass"
        elif value in _TERRAIN_MATERIALS:
            self.terrain = value
            self.structure = None
        elif value in _LOOSE_SCATTER_ITEMS:
            self.ground_items[value] = self.ground_items.get(value, 0) + 1
        else:
            self.structure = value

    def add_ground_item(self, item: str, qty: int = 1) -> None:
        self.ground_items[item] = self.ground_items.get(item, 0) + qty

    def remove_ground_item(self, item: str, qty: int = 1) -> bool:
        have = self.ground_items.get(item, 0)
        if have < qty:
            return False
        if have == qty:
            del self.ground_items[item]
        else:
            self.ground_items[item] = have - qty
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "terrain": self.terrain,
            "structure": self.structure,
            "ground_items": dict(sorted(self.ground_items.items())),
            "material": self.material,
            "yield_left": self.yield_left,
            "burn_left_s": round(self.burn_left_s, 1),
        }


@dataclass(slots=True)
class Agent:
    agent_id: str
    name: str
    x: int
    y: int
    health: float = 100.0
    food: float = 80.0
    water: float = 80.0
    energy: float = 85.0
    inventory: dict[str, int] = field(default_factory=dict)
    max_carry: int = 16
    alive: bool = True
    consecutive_rests: int = 0
    memory: str = ""
    last_action: str = ""
    last_said: str = ""
    inbox: list[dict[str, Any]] = field(default_factory=list)

    @property
    def carried_total(self) -> int:
        return sum(self.inventory.values())

    def add_item(self, item: str, qty: int = 1) -> bool:
        if self.carried_total + qty > self.max_carry:
            return False
        self.inventory[item] = self.inventory.get(item, 0) + qty
        return True

    def remove_item(self, item: str, qty: int = 1) -> bool:
        have = self.inventory.get(item, 0)
        if have < qty:
            return False
        if have == qty:
            del self.inventory[item]
        else:
            self.inventory[item] = have - qty
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "health": round(self.health, 1),
            "food": round(self.food, 1),
            "water": round(self.water, 1),
            "energy": round(self.energy, 1),
            "inventory": dict(sorted(self.inventory.items())),
            "max_carry": self.max_carry,
            "alive": self.alive,
            "memory": self.memory,
        }


@dataclass(slots=True)
class World:
    width: int
    height: int
    seed: int
    world_time_s: float
    grid: list[list[Cell]]
    agents: dict[str, Agent]
    agent_order: list[str]
    step_count: int = 0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def cell(self, x: int, y: int) -> Cell:
        return self.grid[y][x]

    def clock_str(self) -> str:
        day = int(self.world_time_s // 86400) + 1
        sec = self.world_time_s % 86400
        hour = int(sec // 3600)
        minute = int((sec % 3600) // 60)
        return f"Day {day} {hour:02d}:{minute:02d}"

    def is_walkable(self, x: int, y: int, registry: Registry) -> bool:
        if not self.in_bounds(x, y):
            return False
        c = self.grid[y][x]
        if registry.prop(c.terrain, "solid", False):
            return False
        if c.structure is not None and registry.prop(c.structure, "solid", False):
            return False
        return True

    def content_hash(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.width}x{self.height}:{self.seed}:{round(self.world_time_s, 1)}\n".encode("utf-8"))
        for row in self.grid:
            line = ";".join(
                f"{c.terrain}:{c.structure or ''}:{','.join(f'{k}={v}' for k, v in sorted(c.ground_items.items()))}:{c.yield_left}"
                for c in row
            )
            h.update((line + "\n").encode("utf-8"))
        return h.hexdigest()

    def snapshot_cells(self) -> list[dict[str, Any]]:
        """Sparse list of non-empty cells for compact replay logging."""
        out: list[dict[str, Any]] = []
        for y in range(self.height):
            for x in range(self.width):
                c = self.grid[y][x]
                if c.terrain != "grass" or c.structure is not None or c.ground_items:
                    out.append({"x": x, "y": y, **c.to_dict()})
        return out


def create_world(
    registry: Registry,
    *,
    width: int = 24,
    height: int = 24,
    seed: int = 42,
    agent_count: int = 1,
    start_hour: float = 16.0,
) -> World:
    rng = random.Random(seed)
    grid = [[Cell() for _ in range(width)] for _ in range(height)]

    pond_x = rng.randint(width // 4, (3 * width) // 4)
    pond_y = rng.randint(height // 4, (3 * height) // 4)
    for y in range(height):
        for x in range(width):
            if math.hypot(x - pond_x, y - pond_y) <= 2.3:
                grid[y][x] = Cell(terrain="water")

    for y in range(height):
        for x in range(width):
            if grid[y][x].terrain != "grass":
                continue
            r = rng.random()
            if r < 0.14:
                grid[y][x] = Cell(structure="tree", yield_left=int(registry.prop("tree", "harvest_yield", 3)))
            elif r < 0.19:
                grid[y][x] = Cell(structure="boulder", yield_left=int(registry.prop("boulder", "harvest_yield", 3)))
            elif r < 0.24:
                grid[y][x] = Cell(structure="bush", yield_left=int(registry.prop("bush", "harvest_yield", 2)))
            elif r < 0.28:
                grid[y][x] = Cell(ground_items={"wood": 1}, yield_left=1)
            elif r < 0.31:
                grid[y][x] = Cell(ground_items={"stone": 1}, yield_left=1)

    cx, cy = width // 2, height // 2
    open_tiles = [
        ((x - cx) ** 2 + (y - cy) ** 2, x, y)
        for y in range(height)
        for x in range(width)
        if grid[y][x].terrain == "grass" and grid[y][x].structure is None
    ]
    open_tiles.sort()

    agents: dict[str, Agent] = {}
    agent_order: list[str] = []
    chosen: list[tuple[int, int]] = []
    for _, x, y in open_tiles:
        if all(abs(x - ox) + abs(y - oy) >= 2 for ox, oy in chosen):
            chosen.append((x, y))
            if len(chosen) == agent_count:
                break
    for _, x, y in open_tiles:
        if len(chosen) >= agent_count:
            break
        if (x, y) not in chosen:
            chosen.append((x, y))

    for i, (sx, sy) in enumerate(chosen[:agent_count]):
        aid = f"agent_{i + 1}"
        agents[aid] = Agent(agent_id=aid, name=f"Agent-{i + 1}", x=sx, y=sy)
        agent_order.append(aid)

    return World(
        width=width,
        height=height,
        seed=seed,
        world_time_s=start_hour * 3600.0,
        grid=grid,
        agents=agents,
        agent_order=agent_order,
    )
