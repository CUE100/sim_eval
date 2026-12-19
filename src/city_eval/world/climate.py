"""Deterministic continuous world clock, day/night cycle, seasons, weather, and ambient temperature."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

SECONDS_PER_MINUTE = 60.0
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86400.0
DAYS_PER_SEASON = 7
WEATHER_WINDOW_S = 4.0 * SECONDS_PER_HOUR  # Weather transitions deterministically every 4 in-world hours


class Season(StrEnum):
    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"
    WINTER = "winter"


class TimeOfDay(StrEnum):
    DAWN = "dawn"
    DAY = "day"
    DUSK = "dusk"
    NIGHT = "night"


class WeatherType(StrEnum):
    CLEAR = "clear"
    CLOUDY = "cloudy"
    RAIN = "rain"
    STORM = "storm"
    FOG = "fog"
    SNOW = "snow"


_SEASONS_ORDER: tuple[Season, ...] = (
    Season.SPRING,
    Season.SUMMER,
    Season.AUTUMN,
    Season.WINTER,
)

_SEASON_BASE_TEMP_C: dict[Season, float] = {
    Season.SPRING: 16.0,
    Season.SUMMER: 28.0,
    Season.AUTUMN: 13.0,
    Season.WINTER: -2.0,
}

_WEATHER_TEMP_DELTA_C: dict[WeatherType, float] = {
    WeatherType.CLEAR: 1.5,
    WeatherType.CLOUDY: -0.5,
    WeatherType.FOG: -1.5,
    WeatherType.RAIN: -3.0,
    WeatherType.STORM: -5.0,
    WeatherType.SNOW: -4.0,
}

# Weighted weather distributions per season: (threshold, weather)
_SEASON_WEATHER_WEIGHTS: dict[Season, tuple[tuple[float, WeatherType], ...]] = {
    Season.SPRING: (
        (0.38, WeatherType.CLEAR),
        (0.62, WeatherType.CLOUDY),
        (0.84, WeatherType.RAIN),
        (0.93, WeatherType.FOG),
        (1.00, WeatherType.STORM),
    ),
    Season.SUMMER: (
        (0.55, WeatherType.CLEAR),
        (0.76, WeatherType.CLOUDY),
        (0.88, WeatherType.RAIN),
        (0.94, WeatherType.FOG),
        (1.00, WeatherType.STORM),
    ),
    Season.AUTUMN: (
        (0.30, WeatherType.CLEAR),
        (0.58, WeatherType.CLOUDY),
        (0.78, WeatherType.RAIN),
        (0.92, WeatherType.FOG),
        (1.00, WeatherType.STORM),
    ),
    Season.WINTER: (
        (0.28, WeatherType.CLEAR),
        (0.52, WeatherType.CLOUDY),
        (0.64, WeatherType.FOG),
        (0.90, WeatherType.SNOW),
        (1.00, WeatherType.STORM),
    ),
}


def _det_hash(seed: int, index: int) -> float:
    n = (seed * 374761393) ^ (index * 668265263) ^ 0x5BF03635
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFFFF) / 4294967295.0


@dataclass(frozen=True, slots=True)
class EnvironmentSnapshot:
    world_time_s: float
    day: int
    hour: int
    minute: int
    clock: str
    time_of_day: TimeOfDay
    season: Season
    weather: WeatherType
    temperature_c: float
    vision_radius: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_time_s": round(self.world_time_s, 1),
            "day": self.day,
            "clock": self.clock,
            "time_of_day": self.time_of_day.value,
            "season": self.season.value,
            "weather": self.weather.value,
            "temperature_c": round(self.temperature_c, 1),
            "vision_radius": self.vision_radius,
        }


def compute_environment(
    world_time_s: float,
    seed: int,
    *,
    tile_elevation: float = 0.5,
    base_vision: int = 7,
) -> EnvironmentSnapshot:
    """Pure deterministic computation of time-of-day, season, weather, temperature, and vision."""
    total_days = int(world_time_s // SECONDS_PER_DAY)
    day = total_days + 1
    sec_in_day = world_time_s % SECONDS_PER_DAY
    hour = int(sec_in_day // SECONDS_PER_HOUR)
    minute = int((sec_in_day % SECONDS_PER_HOUR) // SECONDS_PER_MINUTE)
    clock = f"Day {day} {hour:02d}:{minute:02d}"

    if 5 <= hour < 7:
        tod = TimeOfDay.DAWN
    elif 7 <= hour < 18:
        tod = TimeOfDay.DAY
    elif 18 <= hour < 20:
        tod = TimeOfDay.DUSK
    else:
        tod = TimeOfDay.NIGHT

    season_idx = (total_days // DAYS_PER_SEASON) % len(_SEASONS_ORDER)
    season = _SEASONS_ORDER[season_idx]

    window_idx = int(world_time_s // WEATHER_WINDOW_S)
    roll = _det_hash(seed + 9973, window_idx)
    weather = WeatherType.CLEAR
    for threshold, w_type in _SEASON_WEATHER_WEIGHTS[season]:
        if roll <= threshold:
            weather = w_type
            break

    # Diurnal temperature curve: coldest near 04:00, warmest near 15:00
    hour_f = sec_in_day / SECONDS_PER_HOUR
    diurnal = 5.5 * math.sin(((hour_f - 9.0) / 24.0) * math.tau)
    elev_lapse = -6.0 * max(0.0, tile_elevation - 0.3)
    temp_c = _SEASON_BASE_TEMP_C[season] + diurnal + _WEATHER_TEMP_DELTA_C[weather] + elev_lapse

    if tod is TimeOfDay.DAY:
        vis = base_vision
    elif tod in (TimeOfDay.DAWN, TimeOfDay.DUSK):
        vis = max(3, base_vision - 2)
    else:
        vis = max(3, base_vision - 4)

    if weather in (WeatherType.STORM, WeatherType.FOG, WeatherType.SNOW):
        vis = max(2, vis - 1)

    return EnvironmentSnapshot(
        world_time_s=world_time_s,
        day=day,
        hour=hour,
        minute=minute,
        clock=clock,
        time_of_day=tod,
        season=season,
        weather=weather,
        temperature_c=temp_c,
        vision_radius=vis,
    )
