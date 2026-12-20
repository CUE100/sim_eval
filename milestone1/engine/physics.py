from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from milestone1.engine.registry import Registry
from milestone1.engine.world import World

DIRS_8: tuple[tuple[int, int], ...] = (
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
)

DIRS_4: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))


@dataclass(frozen=True, slots=True)
class WeatherState:
    name: str
    ambient_temp_c: float
    wind_speed: float
    wet: bool
    hour: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "weather": self.name,
            "ambient_temp_c": round(self.ambient_temp_c, 1),
            "wind_speed": round(self.wind_speed, 2),
            "wet": self.wet,
        }


def _det_hash(seed: int, index: int) -> float:
    n = (seed * 374761393) ^ (index * 668265263) ^ 0x5BF03635
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFFFF) / 4294967295.0


def compute_weather(world_time_s: float, seed: int, registry: Registry) -> WeatherState:
    cfg = registry.climate
    sec_in_day = world_time_s % 86400.0
    hour = sec_in_day / 3600.0

    peak = float(cfg["peak_hour"])
    base = float(cfg["base_temp_c"])
    amp = float(cfg["diurnal_amplitude_c"])
    diurnal = amp * math.cos(((hour - peak) / 24.0) * math.tau)

    window_s = float(cfg["weather_window_s"])
    roll = _det_hash(seed + 4099, int(world_time_s // window_s))
    states = cfg["weather_states"]
    picked = states[0]
    acc = 0.0
    for st in states:
        acc += float(st["weight"])
        if roll <= acc:
            picked = st
            break

    return WeatherState(
        name=str(picked["name"]),
        ambient_temp_c=base + diurnal + float(picked["temp_delta_c"]),
        wind_speed=float(picked["wind_speed"]),
        wet=bool(picked["wet"]),
        hour=hour,
    )


def compute_wind_exposure(world: World, registry: Registry, x: int, y: int, ray_dist: int = 3) -> tuple[float, float]:
    open_rays = 0
    insulation_sum = 0.0
    for dx, dy in DIRS_8:
        blocked = False
        for step in range(1, ray_dist + 1):
            nx, ny = x + dx * step, y + dy * step
            if not world.in_bounds(nx, ny):
                break
            mat = world.grid[ny][nx].material
            if registry.prop(mat, "blocks_wind", False):
                blocked = True
                if step == 1:
                    insulation_sum += float(registry.prop(mat, "insulation", 0.0))
                break
        if not blocked:
            open_rays += 1

    exposure = open_rays / len(DIRS_8)
    enclosure_insulation = min(1.0, insulation_sum / 4.0)
    return exposure, enclosure_insulation


def compute_heat_field(world: World, registry: Registry) -> list[list[float]]:
    w, h = world.width, world.height
    steps = int(registry.climate["heat_diffusion_steps"])
    decay = float(registry.climate["heat_decay"])

    sources = [[0.0] * w for _ in range(h)]
    field = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            emit = float(registry.prop(world.grid[y][x].material, "heat_emission", 0.0))
            if emit > 0.0:
                sources[y][x] = emit
                field[y][x] = emit

    for _ in range(steps):
        nxt = [[0.0] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                if sources[y][x] > 0.0:
                    nxt[y][x] = sources[y][x]
                    continue
                ins = float(registry.prop(world.grid[y][x].material, "insulation", 0.0))
                pass_factor = max(0.15, 1.0 - ins * 0.75)
                best = field[y][x] * 0.5
                for dx, dy in DIRS_4:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        cand = field[ny][nx] * decay * pass_factor
                        if cand > best:
                            best = cand
                nxt[y][x] = best
        field = nxt
    return field


def effective_temp_at(
    world: World,
    registry: Registry,
    weather: WeatherState,
    heat_field: list[list[float]],
    x: int,
    y: int,
) -> tuple[float, float]:
    exposure, enclosure_ins = compute_wind_exposure(world, registry, x, y)
    wind_chill = float(registry.climate["wind_chill_max_c"]) * weather.wind_speed * exposure
    body_trapped_warmth = 3.5 * enclosure_ins * (1.0 - exposure)
    radiant_heat = heat_field[y][x]
    return weather.ambient_temp_c - wind_chill + body_trapped_warmth + radiant_heat, exposure
