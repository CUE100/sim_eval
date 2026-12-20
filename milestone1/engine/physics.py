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
    wind_dir_deg: float = 0.0

    @property
    def wind_vec(self) -> tuple[float, float]:
        rad = math.radians(self.wind_dir_deg)
        return (math.cos(rad), math.sin(rad))

    def to_dict(self) -> dict[str, Any]:
        return {
            "weather": self.name,
            "ambient_temp_c": round(self.ambient_temp_c, 1),
            "wind_speed": round(self.wind_speed, 2),
            "wind_dir_deg": round(self.wind_dir_deg, 1),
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
    window_idx = int(world_time_s // window_s)
    roll = _det_hash(seed + 4099, window_idx)
    wind_dir_deg = _det_hash(seed + 13109, window_idx) * 360.0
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
        wind_dir_deg=wind_dir_deg,
    )


def compute_wind_exposure(
    world: World,
    registry: Registry,
    x: int,
    y: int,
    ray_dist: int = 3,
    *,
    wind_dir_deg: float | None = None,
) -> tuple[float, float]:
    """Compute directional wind exposure (0=fully sheltered, 1=fully exposed) and enclosure insulation."""
    if wind_dir_deg is not None:
        rad = math.radians(wind_dir_deg)
        # Upwind rays point AGAINST the wind travel vector.
        upx, upy = -math.cos(rad), -math.sin(rad)
    else:
        upx, upy = 0.0, 0.0

    total_weight = 0.0
    open_weight = 0.0
    insulation_sum = 0.0

    for dx, dy in DIRS_8:
        norm = math.hypot(dx, dy)
        if wind_dir_deg is not None:
            align = (dx / norm) * upx + (dy / norm) * upy
            # Upwind side weighted strongly (up to 1.8), downwind side still counts slightly (0.35).
            ray_w = max(0.35, 1.0 + 0.8 * align)
        else:
            ray_w = 1.0
        total_weight += ray_w

        blocked = False
        for step in range(1, ray_dist + 1):
            nx, ny = x + dx * step, y + dy * step
            if not world.in_bounds(nx, ny):
                break
            c = world.grid[ny][nx]
            struct_mat = c.structure
            if struct_mat and registry.prop(struct_mat, "blocks_wind", False):
                blocked = True
                if step == 1:
                    insulation_sum += float(registry.prop(struct_mat, "insulation", 0.0))
                break
        if not blocked:
            open_weight += ray_w

    exposure = open_weight / total_weight if total_weight > 0.0 else 1.0
    enclosure_insulation = min(1.0, insulation_sum / 4.0)
    return exposure, enclosure_insulation


def compute_heat_field(world: World, registry: Registry) -> list[list[float]]:
    """Additive damped heat diffusion across grid with O(W*H) early exit when no sources exist."""
    w, h = world.width, world.height
    steps = int(registry.climate["heat_diffusion_steps"])
    decay = float(registry.climate["heat_decay"])

    sources = [[0.0] * w for _ in range(h)]
    field = [[0.0] * w for _ in range(h)]
    has_source = False
    for y in range(h):
        for x in range(w):
            struct_mat = world.grid[y][x].structure
            emit = float(registry.prop(struct_mat, "heat_emission", 0.0)) if struct_mat else 0.0
            if emit > 0.0:
                sources[y][x] = emit
                field[y][x] = emit
                has_source = True

    if not has_source:
        return field

    # Cap cumulative stacked heat reasonably so adjacent fires warm additively without runaway explosion.
    max_ambient_boost = 48.0
    for _ in range(steps):
        nxt = [[0.0] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                if sources[y][x] > 0.0:
                    nxt[y][x] = sources[y][x]
                    continue
                struct_mat = world.grid[y][x].structure
                ins = float(registry.prop(struct_mat, "insulation", 0.0)) if struct_mat else 0.0
                pass_factor = max(0.15, 1.0 - ins * 0.75)
                neighbor_sum = 0.0
                neighbor_count = 0
                for dx, dy in DIRS_4:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        neighbor_sum += field[ny][nx]
                        neighbor_count += 1
                # Mix mean flux (allows two fires to stack) with retention so single fires retain realistic warmth.
                if neighbor_count > 0:
                    inflow = (neighbor_sum / 2.2) * decay * pass_factor
                else:
                    inflow = 0.0
                nxt[y][x] = min(max_ambient_boost, max(field[y][x] * 0.25, inflow))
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
    exposure, enclosure_ins = compute_wind_exposure(
        world, registry, x, y, wind_dir_deg=weather.wind_dir_deg
    )
    wind_chill = float(registry.climate["wind_chill_max_c"]) * weather.wind_speed * exposure
    body_trapped_warmth = 3.5 * enclosure_ins * (1.0 - exposure)
    radiant_heat = heat_field[y][x]
    return weather.ambient_temp_c - wind_chill + body_trapped_warmth + radiant_heat, exposure
