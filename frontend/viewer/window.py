"""Native 2.5D desktop window viewer powered by pygame-ce (multi-agent, farming, building, speech, live & replay)."""

from __future__ import annotations

import math
import queue
import random
import threading
from pathlib import Path
from typing import Any

from city_eval.sim.agent import SimulationEngine
from city_eval.sim.gemini_policy import GeminiPolicy
from city_eval.sim.logger import TrajectoryLogger, load_trajectory
from city_eval.world.climate import compute_environment
from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState

TILE_SIZE = 32
PAD_TOP = 28

AGENT_COLORS: tuple[tuple[int, int, int], ...] = (
    (232, 96, 70),   # Agent-1 coral
    (76, 178, 240),  # Agent-2 sky blue
    (242, 186, 66),  # Agent-3 amber
    (176, 124, 242), # Agent-4 violet
    (96, 214, 152),  # Agent-5 mint
    (240, 120, 182), # Agent-6 rose
)

TERRAIN_COLORS: dict[TerrainType, list[tuple[int, int, int]]] = {
    TerrainType.DEEP_WATER: [(28, 90, 119), (25, 83, 110), (31, 96, 126), (27, 87, 115)],
    TerrainType.SHALLOW_WATER: [(53, 140, 163), (57, 146, 170), (49, 134, 157), (61, 151, 175)],
    TerrainType.SHORE: [(203, 189, 152), (197, 183, 145), (208, 194, 158), (194, 180, 142)],
    TerrainType.GRASS: [(102, 155, 80), (97, 149, 75), (107, 160, 85), (94, 145, 72)],
    TerrainType.FIELD: [(152, 176, 83), (158, 182, 88), (146, 170, 78), (162, 186, 93)],
    TerrainType.DIRT_PATH: [(102, 155, 80), (97, 149, 75), (107, 160, 85), (94, 145, 72)],
    TerrainType.ROCKY_GROUND: [(129, 135, 123), (122, 128, 116), (135, 141, 129), (118, 124, 112)],
}


def _agent_color(index: int) -> tuple[int, int, int]:
    return AGENT_COLORS[index % len(AGENT_COLORS)]


def _hash2(x: int, y: int, salt: int = 0) -> float:
    n = (x * 374761393) ^ (y * 668265263) ^ (salt * 1442695041)
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFFFF) / 4294967295.0


def _clamp_color(r: float, g: float, b: float) -> tuple[int, int, int]:
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
    )


def _is_water(tile: Tile | None) -> bool:
    return tile is not None and tile.terrain in (TerrainType.DEEP_WATER, TerrainType.SHALLOW_WATER)


def _tile_or_none(world: WorldState, x: int, y: int) -> Tile | None:
    return world.tile_at(x, y) if world.in_bounds(x, y) else None


def render_world_surface(world: WorldState, *, show_grid: bool = False) -> Any:
    """Render the full 2.5D natural world onto a pygame Surface (works headless too)."""
    import pygame

    world_w = world.width * TILE_SIZE
    world_h = world.height * TILE_SIZE
    pad_bot = 16
    surf = pygame.Surface((world_w, world_h + PAD_TOP + pad_bot), pygame.SRCALPHA)

    pygame.draw.rect(surf, (58, 46, 34), (0, PAD_TOP + world_h, world_w, 11))
    pygame.draw.rect(surf, (43, 33, 24), (0, PAD_TOP + world_h + 7, world_w, 5))

    for y in range(world.height):
        py = PAD_TOP + y * TILE_SIZE
        for x in range(world.width):
            tile = world.tile_at(x, y)
            px = x * TILE_SIZE
            base = TERRAIN_COLORS[tile.terrain][tile.variant % 4]

            if not _is_water(tile):
                delta = (tile.elevation - 0.52) * 28.0
                base = _clamp_color(base[0] + delta, base[1] + delta * 0.95, base[2] + delta * 0.7)

            pygame.draw.rect(surf, base, (px, py, TILE_SIZE, TILE_SIZE))

            if _is_water(tile):
                ripple_col = (190, 236, 248) if tile.terrain is TerrainType.SHALLOW_WATER else (120, 182, 206)
                pygame.draw.line(surf, ripple_col, (px + 6, py + 11), (px + 18, py + 11), 1)
                pygame.draw.line(surf, ripple_col, (px + 13, py + 23), (px + 25, py + 23), 1)

                foam = (224, 245, 248)
                n = _tile_or_none(world, x, y - 1)
                s = _tile_or_none(world, x, y + 1)
                w = _tile_or_none(world, x - 1, y)
                e = _tile_or_none(world, x + 1, y)
                if n and not _is_water(n):
                    pygame.draw.rect(surf, foam, (px, py, TILE_SIZE, 3))
                if s and not _is_water(s):
                    pygame.draw.rect(surf, foam, (px, py + TILE_SIZE - 2, TILE_SIZE, 2))
                if w and not _is_water(w):
                    pygame.draw.rect(surf, foam, (px, py, 3, TILE_SIZE))
                if e and not _is_water(e):
                    pygame.draw.rect(surf, foam, (px + TILE_SIZE - 2, py, 2, TILE_SIZE))

                if tile.terrain is TerrainType.SHALLOW_WATER and _hash2(x, y, 99) > 0.89:
                    lx = int(px + 8 + _hash2(x, y, 101) * 16)
                    ly = int(py + 8 + _hash2(x, y, 102) * 16)
                    pygame.draw.circle(surf, (63, 140, 77), (lx, ly), 4)
                    pygame.draw.line(surf, base, (lx, ly), (lx + 4, ly), 1)

            elif tile.terrain is TerrainType.GRASS:
                h1 = _hash2(x, y, 1)
                if h1 > 0.28:
                    gx = int(px + 5 + h1 * 20)
                    gy = int(py + 7 + _hash2(x, y, 2) * 18)
                    pygame.draw.line(surf, (58, 102, 44), (gx, gy + 4), (gx - 2, gy), 1)
                    pygame.draw.line(surf, (58, 102, 44), (gx + 2, gy + 4), (gx + 3, gy - 1), 1)

            elif tile.terrain is TerrainType.FIELD:
                for i in range(4):
                    bx = int(px + 4 + _hash2(x, y, 10 + i) * 24)
                    by = int(py + 7 + _hash2(x, y, 20 + i) * 20)
                    pygame.draw.line(surf, (218, 210, 122), (bx, by + 5), (bx + 1, by - 1), 1)

            elif tile.terrain is TerrainType.SHORE:
                for i in range(4):
                    rx = int(px + 4 + _hash2(x, y, 30 + i) * 24)
                    ry = int(py + 4 + _hash2(x, y, 40 + i) * 24)
                    col = (156, 140, 106) if i % 2 == 0 else (232, 224, 198)
                    pygame.draw.rect(surf, col, (rx, ry, 2, 2))

            elif tile.terrain is TerrainType.ROCKY_GROUND:
                for i in range(3):
                    rx = int(px + 5 + _hash2(x, y, 50 + i) * 18)
                    ry = int(py + 6 + _hash2(x, y, 60 + i) * 18)
                    col = (86, 92, 82) if i == 0 else (164, 170, 158)
                    pygame.draw.rect(surf, col, (rx, ry, 4 + i, 2))

            if show_grid:
                pygame.draw.rect(surf, (0, 0, 0, 38), (px, py, TILE_SIZE, TILE_SIZE), 1)

    for y in range(world.height):
        py = PAD_TOP + y * TILE_SIZE
        for x in range(world.width):
            tile = world.tile_at(x, y)
            px = x * TILE_SIZE
            if tile.terrain is TerrainType.DIRT_PATH:
                _draw_dirt_path(surf, world, x, y, px, py)
            if tile.feature is FeatureType.WILDFLOWERS:
                _draw_wildflowers(surf, px, py, x, y)
            elif tile.feature is FeatureType.LOOSE_STONE:
                _draw_loose_stone(surf, px + TILE_SIZE // 2, py + TILE_SIZE // 2)
            elif tile.feature is FeatureType.THORN_BRAMBLE:
                _draw_thorn_bramble(surf, px + TILE_SIZE // 2, py + TILE_SIZE // 2)

    for y in range(world.height):
        cy = PAD_TOP + y * TILE_SIZE + TILE_SIZE // 2
        for x in range(world.width):
            tile = world.tile_at(x, y)
            cx = x * TILE_SIZE + TILE_SIZE // 2
            if tile.feature is FeatureType.OAK_TREE:
                _draw_oak_tree(surf, cx, cy, tile.variant)
            elif tile.feature is FeatureType.PINE_TREE:
                _draw_pine_tree(surf, cx, cy, tile.variant)
            elif tile.feature is FeatureType.BUSH:
                _draw_bush(surf, cx, cy, has_berries=False)
            elif tile.feature is FeatureType.BERRY_BUSH:
                _draw_bush(surf, cx, cy, has_berries=True)
            elif tile.feature is FeatureType.BOULDER:
                _draw_boulder(surf, cx, cy, tile.variant)
            elif tile.feature is FeatureType.FALLEN_LOG:
                _draw_fallen_log(surf, cx, cy)

    pygame.draw.rect(surf, (255, 255, 255, 36), (0, PAD_TOP, world_w, world_h), 1)
    return surf


def _draw_dirt_path(surf: Any, world: WorldState, x: int, y: int, px: int, py: int) -> None:
    import pygame

    cx, cy = px + TILE_SIZE // 2, py + TILE_SIZE // 2
    n = _tile_or_none(world, x, y - 1)
    s = _tile_or_none(world, x, y + 1)
    w = _tile_or_none(world, x - 1, y)
    e = _tile_or_none(world, x + 1, y)

    for col, rad, width in (((145, 117, 79), 11, 22), ((179, 149, 106), 8, 16)):
        pygame.draw.circle(surf, col, (cx, cy), rad)
        if n and n.terrain is TerrainType.DIRT_PATH:
            pygame.draw.line(surf, col, (cx, cy), (cx, py), width)
        if s and s.terrain is TerrainType.DIRT_PATH:
            pygame.draw.line(surf, col, (cx, cy), (cx, py + TILE_SIZE), width)
        if w and w.terrain is TerrainType.DIRT_PATH:
            pygame.draw.line(surf, col, (cx, cy), (px, cy), width)
        if e and e.terrain is TerrainType.DIRT_PATH:
            pygame.draw.line(surf, col, (cx, cy), (px + TILE_SIZE, cy), width)

    for i in range(3):
        rx = int(cx - 6 + _hash2(x, y, 120 + i) * 12)
        ry = int(cy - 6 + _hash2(x, y, 130 + i) * 12)
        col = (128, 102, 66) if i == 0 else (212, 192, 152)
        pygame.draw.rect(surf, col, (rx, ry, 2, 2))


def _draw_wildflowers(surf: Any, px: int, py: int, tx: int, ty: int) -> None:
    import pygame

    colors = [(250, 245, 202), (245, 202, 99), (218, 201, 245), (255, 255, 255)]
    for i in range(4):
        fx = int(px + 5 + _hash2(tx, ty, 70 + i) * 22)
        fy = int(py + 6 + _hash2(tx, ty, 80 + i) * 20)
        pygame.draw.line(surf, (52, 98, 42), (fx, fy + 3), (fx, fy), 1)
        pygame.draw.circle(surf, colors[(tx + ty + i) % 4], (fx, fy), 2)


def _draw_loose_stone(surf: Any, cx: int, cy: int) -> None:
    import pygame

    for dx, dy, r in ((-5, 2, 4), (3, -2, 3), (4, 4, 3), (-1, -4, 2)):
        pygame.draw.circle(surf, (112, 118, 110), (cx + dx, cy + dy), r)
        pygame.draw.circle(surf, (162, 168, 160), (cx + dx - 1, cy + dy - 1), max(1, r - 2))


def _draw_thorn_bramble(surf: Any, cx: int, cy: int) -> None:
    import pygame

    pygame.draw.circle(surf, (58, 42, 38, 150), (cx, cy + 1), 9)
    pygame.draw.line(surf, (88, 52, 48), (cx - 8, cy + 4), (cx + 8, cy - 5), 2)
    pygame.draw.line(surf, (88, 52, 48), (cx - 7, cy - 5), (cx + 7, cy + 5), 2)
    pygame.draw.line(surf, (148, 66, 62), (cx - 5, cy), (cx + 5, cy - 2), 1)


def _draw_oak_tree(surf: Any, cx: int, cy: int, variant: int) -> None:
    import pygame

    s = 0.92 + (variant % 3) * 0.09
    pygame.draw.ellipse(surf, (14, 26, 16, 72), (int(cx - 9 * s), int(cy + 1), int(30 * s), int(14 * s)))
    pygame.draw.ellipse(surf, (10, 20, 12, 55), (int(cx - 7 * s), int(cy + 2), int(15 * s), int(8 * s)))

    trunk_pts = [(cx - 5, cy + 7), (cx - 3, cy - 9), (cx + 3, cy - 9), (cx + 5, cy + 7)]
    pygame.draw.polygon(surf, (86, 59, 36), trunk_pts)
    pygame.draw.rect(surf, (119, 85, 55), (cx - 3, cy - 9, 2, 15))

    top_y = int(cy - 17 * s)
    pygame.draw.circle(surf, (36, 82, 40), (cx, top_y + 4), int(14 * s))
    pygame.draw.circle(surf, (54, 114, 54), (cx - 5, top_y + 1), int(10 * s))
    pygame.draw.circle(surf, (54, 114, 54), (cx + 5, top_y + 1), int(10 * s))
    pygame.draw.circle(surf, (54, 114, 54), (cx, top_y - 4), int(10 * s))
    pygame.draw.circle(surf, (77, 145, 67), (cx - 4, top_y - 3), int(7 * s))
    pygame.draw.circle(surf, (77, 145, 67), (cx + 2, top_y - 4), int(6 * s))
    pygame.draw.circle(surf, (114, 182, 90), (cx - 5, top_y - 5), int(4 * s))


def _draw_pine_tree(surf: Any, cx: int, cy: int, variant: int) -> None:
    import pygame

    s = 0.9 + (variant % 3) * 0.09
    pygame.draw.ellipse(surf, (10, 22, 15, 72), (int(cx - 6 * s), int(cy + 1), int(24 * s), int(12 * s)))
    pygame.draw.rect(surf, (75, 50, 32), (cx - 2, cy - 4, 5, 11))

    tiers = [
        (cy - 2, int(13 * s), int(12 * s), (27, 66, 48), (42, 96, 69)),
        (cy - 11, int(11 * s), int(11 * s), (32, 77, 55), (49, 110, 79)),
        (cy - 19, int(8 * s), int(10 * s), (39, 92, 65), (66, 140, 102)),
    ]
    for y0, w, h, dark, light in tiers:
        pygame.draw.polygon(surf, dark, [(cx, y0 - h), (cx + w, y0), (cx - w, y0)])
        pygame.draw.polygon(surf, light, [(cx, y0 - h), (cx - w, y0), (cx - 1, y0)])


def _draw_bush(surf: Any, cx: int, cy: int, *, has_berries: bool) -> None:
    import pygame

    pygame.draw.ellipse(surf, (12, 24, 14, 68), (cx - 7, cy + 1, 20, 10))
    pygame.draw.circle(surf, (43, 94, 47), (cx, cy + 1), 9)
    pygame.draw.circle(surf, (67, 130, 64), (cx - 4, cy - 2), 6)
    pygame.draw.circle(surf, (67, 130, 64), (cx + 4, cy - 1), 5)
    pygame.draw.circle(surf, (98, 166, 85), (cx - 3, cy - 4), 3)
    if has_berries:
        for dx, dy in ((-3, -2), (2, -3), (4, 1), (-1, 2), (-5, 1)):
            pygame.draw.circle(surf, (217, 67, 80), (cx + dx, cy + dy), 2)


def _draw_boulder(surf: Any, cx: int, cy: int, variant: int) -> None:
    import pygame

    s = 0.88 + (variant % 3) * 0.1
    pygame.draw.ellipse(surf, (12, 16, 14, 72), (int(cx - 7 * s), int(cy), int(22 * s), int(11 * s)))
    body = [
        (int(cx - 10 * s), cy + 3),
        (int(cx - 7 * s), int(cy - 7 * s)),
        (int(cx + 3 * s), int(cy - 9 * s)),
        (int(cx + 10 * s), int(cy - 2 * s)),
        (int(cx + 8 * s), cy + 5),
        (int(cx - 6 * s), cy + 6),
    ]
    top = [
        (int(cx - 7 * s), int(cy - 7 * s)),
        (int(cx + 3 * s), int(cy - 9 * s)),
        (int(cx + 5 * s), int(cy - 2 * s)),
        (int(cx - 4 * s), int(cy - 1 * s)),
    ]
    pygame.draw.polygon(surf, (98, 104, 96), body)
    pygame.draw.polygon(surf, (148, 154, 145), top)


def _draw_fallen_log(surf: Any, cx: int, cy: int) -> None:
    import pygame

    pygame.draw.ellipse(surf, (12, 20, 14, 65), (cx - 11, cy + 2, 24, 7))
    pygame.draw.rect(surf, (98, 68, 41), (cx - 11, cy - 3, 21, 8))
    pygame.draw.rect(surf, (132, 95, 60), (cx - 11, cy - 3, 21, 3))
    pygame.draw.ellipse(surf, (200, 167, 125), (cx + 8, cy - 3, 5, 8))


def _set_bush_berries(world_surf: Any, bx: int, by: int, *, has_berries: bool) -> None:
    cx = bx * TILE_SIZE + TILE_SIZE // 2
    cy = PAD_TOP + by * TILE_SIZE + TILE_SIZE // 2
    _draw_bush(world_surf, cx, cy, has_berries=has_berries)


def _draw_crops_and_structures(
    screen: Any,
    crops: list[dict[str, Any]],
    structures: list[dict[str, Any]],
    cam_x: float,
    cam_y: float,
    zoom: float,
    now_ms: int,
) -> None:
    """Render planted crop plots, shelters, and glowing campfires on top of the terrain."""
    import pygame

    sw, sh = screen.get_size()
    ts = TILE_SIZE * zoom

    for crop in crops:
        cx = int(cam_x + (crop["x"] + 0.5) * TILE_SIZE * zoom)
        cy = int(cam_y + (PAD_TOP + (crop["y"] + 0.5) * TILE_SIZE) * zoom)
        if cx < -ts or cx > sw + ts or cy < -ts or cy > sh + ts:
            continue
        pw = max(6, int(22 * zoom))
        ph = max(6, int(18 * zoom))
        pygame.draw.rect(screen, (94, 66, 42), (cx - pw // 2, cy - ph // 2, pw, ph), border_radius=max(2, int(3 * zoom)))
        pygame.draw.rect(screen, (72, 48, 30), (cx - pw // 2, cy - ph // 2, pw, ph), 1, border_radius=max(2, int(3 * zoom)))
        if crop.get("ripe", False):
            stalk_col = (242, 206, 76)
            tip_col = (255, 238, 146)
            for dx in (-6, -2, 2, 6):
                sx = int(cx + dx * zoom)
                pygame.draw.line(screen, stalk_col, (sx, cy + int(5 * zoom)), (sx, cy - int(6 * zoom)), max(1, int(2 * zoom)))
                pygame.draw.circle(screen, tip_col, (sx, cy - int(7 * zoom)), max(1, int(2.5 * zoom)))
        else:
            sprout_col = (108, 208, 92)
            for dx in (-5, 0, 5):
                sx = int(cx + dx * zoom)
                pygame.draw.line(screen, sprout_col, (sx, cy + int(3 * zoom)), (sx - int(2 * zoom), cy - int(2 * zoom)), max(1, int(1.5 * zoom)))
                pygame.draw.line(screen, sprout_col, (sx, cy + int(3 * zoom)), (sx + int(2 * zoom), cy - int(2 * zoom)), max(1, int(1.5 * zoom)))

    for st in structures:
        sx = int(cam_x + (st["x"] + 0.5) * TILE_SIZE * zoom)
        sy = int(cam_y + (PAD_TOP + (st["y"] + 0.5) * TILE_SIZE) * zoom)
        if sx < -ts * 4 or sx > sw + ts * 4 or sy < -ts * 4 or sy > sh + ts * 4:
            continue
        kind = st.get("kind", "")
        if kind == "shelter":
            w = max(10, int(26 * zoom))
            h = max(8, int(16 * zoom))
            pygame.draw.ellipse(screen, (10, 18, 12, 100), (sx - w // 2, sy + h // 4, w, max(4, int(10 * zoom))))
            pygame.draw.rect(screen, (148, 106, 68), (sx - w // 2, sy - h // 2, w, h))
            pygame.draw.rect(screen, (92, 62, 38), (sx - w // 2, sy - h // 2, w, h), max(1, int(1.5 * zoom)))
            roof = [
                (sx - w // 2 - int(3 * zoom), sy - h // 2 + int(2 * zoom)),
                (sx, sy - h // 2 - int(11 * zoom)),
                (sx + w // 2 + int(3 * zoom), sy - h // 2 + int(2 * zoom)),
            ]
            pygame.draw.polygon(screen, (118, 72, 44), roof)
            pygame.draw.polygon(screen, (72, 42, 24), roof, max(1, int(1.5 * zoom)))
            dw = max(3, int(6 * zoom))
            dh = max(4, int(9 * zoom))
            pygame.draw.rect(screen, (52, 34, 22), (sx - dw // 2, sy + h // 2 - dh, dw, dh))
        elif kind == "campfire":
            glow_r = max(12, int(3.0 * TILE_SIZE * zoom))
            glow_surf = pygame.Surface((glow_r * 2 + 4, glow_r * 2 + 4), pygame.SRCALPHA)
            flicker = int(8 * math.sin(now_ms * 0.012 + st["x"]))
            pygame.draw.circle(glow_surf, (255, 168, 68, max(16, 34 + flicker)), (glow_r + 2, glow_r + 2), glow_r)
            pygame.draw.circle(glow_surf, (255, 198, 96, 54), (glow_r + 2, glow_r + 2), glow_r, 1)
            screen.blit(glow_surf, (sx - glow_r - 2, sy - glow_r - 2))

            ring_r = max(4, int(7 * zoom))
            for ang in range(0, 360, 60):
                rx = sx + int(math.cos(math.radians(ang)) * ring_r)
                ry = sy + int(math.sin(math.radians(ang)) * ring_r * 0.75)
                pygame.draw.circle(screen, (132, 138, 130), (rx, ry), max(2, int(2.5 * zoom)))

            flame_h = max(5, int((10 + 2.0 * math.sin(now_ms * 0.02 + st["y"])) * zoom))
            flame_w = max(3, int(5 * zoom))
            pygame.draw.polygon(screen, (238, 108, 36), [(sx, sy - flame_h), (sx + flame_w, sy + 2), (sx - flame_w, sy + 2)])
            pygame.draw.polygon(
                screen,
                (255, 224, 96),
                [(sx, sy - int(flame_h * 0.65)), (sx + max(2, flame_w // 2), sy + 1), (sx - max(2, flame_w // 2), sy + 1)],
            )


def _draw_atmosphere_overlay(screen: Any, env: dict[str, Any], now_ms: int) -> None:
    """Subtle day/night tint and weather precipitation overlay."""
    import pygame

    sw, sh = screen.get_size()
    tod = env.get("time_of_day", "day")
    weather = env.get("weather", "clear")

    tint: tuple[int, int, int, int] | None = None
    if tod == "night":
        tint = (12, 20, 42, 96)
    elif tod == "dusk":
        tint = (76, 42, 24, 44)
    elif tod == "dawn":
        tint = (68, 54, 38, 34)
    elif weather == "fog":
        tint = (188, 198, 196, 42)
    elif weather == "storm":
        tint = (18, 26, 36, 52)

    if tint is not None:
        ov = pygame.Surface((sw, sh), pygame.SRCALPHA)
        ov.fill(tint)
        screen.blit(ov, (0, 0))

    if weather in ("rain", "storm"):
        count = 110 if weather == "storm" else 65
        speed = now_ms * 0.45
        for i in range(count):
            rx = int((_hash2(i, 1, 7) * sw + speed * 0.25) % sw)
            ry = int((_hash2(i, 2, 11) * sh + speed) % sh)
            pygame.draw.line(screen, (182, 214, 232), (rx, ry), (rx - 3, ry + 11), 1)
    elif weather == "snow":
        speed = now_ms * 0.08
        for i in range(75):
            sx = int((_hash2(i, 3, 19) * sw + math.sin(now_ms * 0.002 + i) * 18) % sw)
            sy = int((_hash2(i, 4, 23) * sh + speed) % sh)
            pygame.draw.circle(screen, (236, 244, 250), (sx, sy), 2)


def _blit_viewport(screen: Any, world_surf: Any, cam_x: float, cam_y: float, zoom: float) -> None:
    """Viewport-cropped blit: scales only visible pixels for smooth 60 FPS on large maps."""
    import pygame

    sw, sh = screen.get_size()
    ww, wh = world_surf.get_size()

    src_x0 = max(0, int(math.floor(-cam_x / zoom)))
    src_y0 = max(0, int(math.floor(-cam_y / zoom)))
    src_x1 = min(ww, int(math.ceil((sw - cam_x) / zoom)))
    src_y1 = min(wh, int(math.ceil((sh - cam_y) / zoom)))

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return

    crop = world_surf.subsurface((src_x0, src_y0, src_x1 - src_x0, src_y1 - src_y0))
    dst_x = int(round(cam_x + src_x0 * zoom))
    dst_y = int(round(cam_y + src_y0 * zoom))
    dst_w = max(1, int(round((src_x1 - src_x0) * zoom)))
    dst_h = max(1, int(round((src_y1 - src_y0) * zoom)))

    if abs(zoom - 1.0) < 1e-3:
        screen.blit(crop, (dst_x, dst_y))
    else:
        scaled = pygame.transform.smoothscale(crop, (dst_w, dst_h))
        screen.blit(scaled, (dst_x, dst_y))


def _build_minimap(world_surf: Any, max_w: int = 216, max_h: int = 162) -> Any:
    import pygame

    ww, wh = world_surf.get_size()
    scale = min(max_w / ww, max_h / wh)
    return pygame.transform.smoothscale(world_surf, (max(1, int(ww * scale)), max(1, int(wh * scale))))


def _draw_minimap(
    screen: Any,
    mini_surf: Any,
    world_surf: Any,
    cam_x: float,
    cam_y: float,
    zoom: float,
    *,
    agents: list[dict[str, Any]] | None = None,
    trails: dict[str, list[tuple[int, int]]] | None = None,
    structures: list[dict[str, Any]] | None = None,
    focused_id: str | None = None,
) -> Any:
    """Draw top-right minimap with camera viewport box, structures, and all agents."""
    import pygame

    mw, mh = mini_surf.get_size()
    ww, wh = world_surf.get_size()
    sw, sh = screen.get_size()
    mx0 = sw - mw - 16
    my0 = 16

    frame = pygame.Surface((mw + 8, mh + 8), pygame.SRCALPHA)
    frame.fill((14, 20, 17, 220))
    pygame.draw.rect(frame, (255, 255, 255, 45), frame.get_rect(), 1, border_radius=6)
    screen.blit(frame, (mx0 - 4, my0 - 4))
    screen.blit(mini_surf, (mx0, my0))

    sx = mw / ww
    sy = mh / wh

    if structures:
        for st in structures:
            px = int(mx0 + (st["x"] + 0.5) * TILE_SIZE * sx)
            py = int(my0 + (PAD_TOP + (st["y"] + 0.5) * TILE_SIZE) * sy)
            col = (255, 168, 62) if st.get("kind") == "campfire" else (196, 152, 102)
            pygame.draw.rect(screen, col, (px - 2, py - 2, 4, 4))

    if agents:
        for idx, ag in enumerate(agents):
            aid = ag.get("agent_id", str(idx))
            col = _agent_color(idx)
            if trails and aid in trails and len(trails[aid]) >= 2:
                pts = [
                    (int(mx0 + (tx + 0.5) * TILE_SIZE * sx), int(my0 + (PAD_TOP + (ty + 0.5) * TILE_SIZE) * sy))
                    for tx, ty in trails[aid]
                ]
                pygame.draw.lines(screen, col, False, pts, 1)
            ax = int(mx0 + (ag["x"] + 0.5) * TILE_SIZE * sx)
            ay = int(my0 + (PAD_TOP + (ag["y"] + 0.5) * TILE_SIZE) * sy)
            dot_col = col if ag.get("alive", True) else (120, 124, 122)
            rad = 4 if aid == focused_id else 3
            pygame.draw.circle(screen, dot_col, (ax, ay), rad)
            pygame.draw.circle(screen, (255, 255, 255), (ax, ay), rad, 1)

    vx0 = max(0.0, -cam_x / zoom) * sx
    vy0 = max(0.0, -cam_y / zoom) * sy
    vx1 = min(float(ww), (sw - cam_x) / zoom) * sx
    vy1 = min(float(wh), (sh - cam_y) / zoom) * sy
    if vx1 > vx0 and vy1 > vy0:
        pygame.draw.rect(
            screen,
            (255, 255, 255),
            (int(mx0 + vx0), int(my0 + vy0), max(4, int(vx1 - vx0)), max(4, int(vy1 - vy0))),
            1,
        )

    return pygame.Rect(mx0, my0, mw, mh)


def _wrap_text(text: str, max_chars: int = 58) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or ["—"]


def _draw_agent_overlay(
    screen: Any,
    font: Any,
    agent: dict[str, Any],
    env: dict[str, Any],
    trail: list[tuple[int, int]],
    cam_x: float,
    cam_y: float,
    zoom: float,
    *,
    color: tuple[int, int, int] = (230, 96, 68),
    focused: bool = True,
    render_x: float | None = None,
    render_y: float | None = None,
    thinking_sec: float | None = None,
    speech: str = "",
) -> None:
    import pygame

    rx = float(agent["x"]) if render_x is None else render_x
    ry = float(agent["y"]) if render_y is None else render_y

    if len(trail) >= 2:
        pts = [
            (
                int(cam_x + (tx + 0.5) * TILE_SIZE * zoom),
                int(cam_y + (PAD_TOP + (ty + 0.5) * TILE_SIZE) * zoom),
            )
            for tx, ty in trail
        ]
        trail_col = (
            min(255, int(color[0] * 0.8 + 55)),
            min(255, int(color[1] * 0.8 + 55)),
            min(255, int(color[2] * 0.8 + 55)),
        )
        pygame.draw.lines(screen, trail_col, False, pts, max(1, int((2.5 if focused else 1.5) * zoom)))

    ax = int(cam_x + (rx + 0.5) * TILE_SIZE * zoom)
    ay = int(cam_y + (PAD_TOP + (ry + 0.5) * TILE_SIZE) * zoom)

    if focused:
        vr = int(env.get("vision_radius", 7) * TILE_SIZE * zoom)
        ring_surf = pygame.Surface((vr * 2 + 4, vr * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(ring_surf, (255, 245, 200, 18), (vr + 2, vr + 2), vr)
        pygame.draw.circle(ring_surf, (255, 245, 200, 82), (vr + 2, vr + 2), vr, 1)
        screen.blit(ring_surf, (ax - vr - 2, ay - vr - 2))

    r = max(5, int((8.5 if focused else 7.5) * zoom))
    if thinking_sec is not None:
        pulse = (math.sin(thinking_sec * 5.0) + 1.0) * 0.5
        pr = int(r + 5 + pulse * 9)
        p_surf = pygame.Surface((pr * 2 + 4, pr * 2 + 4), pygame.SRCALPHA)
        alpha = int(180 - pulse * 100)
        pygame.draw.circle(p_surf, (*color, alpha), (pr + 2, pr + 2), pr, 2)
        screen.blit(p_surf, (ax - pr - 2, ay - int(r * 0.35) - pr - 2))

    body_col = color if agent.get("alive", True) else (120, 124, 122)
    pygame.draw.ellipse(screen, (0, 0, 0, 120), (ax - r, ay + int(r * 0.4), r * 2, max(4, int(r * 0.9))))
    pygame.draw.circle(screen, body_col, (ax, ay - int(r * 0.35)), r)
    border_col = (255, 246, 196) if focused else (255, 255, 255)
    pygame.draw.circle(screen, border_col, (ax, ay - int(r * 0.35)), r, 2)

    label = font.render(str(agent.get("name", "Agent")), True, (242, 248, 244))
    bg = pygame.Surface((label.get_width() + 10, 18), pygame.SRCALPHA)
    bg.fill((14, 20, 17, 220))
    if focused:
        pygame.draw.rect(bg, (*color, 180), bg.get_rect(), 1, border_radius=4)
    label_y = ay - r - 24
    screen.blit(bg, (ax - bg.get_width() // 2, label_y))
    screen.blit(label, (ax - label.get_width() // 2, label_y + 2))

    clean_speech = " ".join(speech.split()).strip()
    if clean_speech:
        snippet = clean_speech if len(clean_speech) <= 44 else clean_speech[:41] + "..."
        sp_surf = font.render(f'"{snippet}"', True, (24, 30, 26))
        sp_bg = pygame.Surface((sp_surf.get_width() + 14, 22), pygame.SRCALPHA)
        sp_bg.fill((246, 248, 240, 236))
        pygame.draw.rect(sp_bg, (*color, 210), sp_bg.get_rect(), 1, border_radius=6)
        screen.blit(sp_bg, (ax - sp_bg.get_width() // 2, label_y - 26))
        screen.blit(sp_surf, (ax - sp_surf.get_width() // 2, label_y - 23))


def _draw_vital_bar(screen: Any, font: Any, x: int, y: int, label: str, val: float, col: tuple[int, int, int]) -> None:
    import pygame

    frac = max(0.0, min(100.0, val)) / 100.0
    screen.blit(font.render(f"{label} {val:3.0f}", True, (226, 236, 228)), (x, y))
    pygame.draw.rect(screen, (36, 48, 42), (x + 54, y + 3, 66, 10), border_radius=4)
    if frac > 0:
        pygame.draw.rect(screen, col, (x + 54, y + 3, max(3, int(66 * frac)), 10), border_radius=4)


def _draw_agent_strip(
    screen: Any,
    font: Any,
    agent_order: list[str],
    agents_map: dict[str, dict[str, Any]],
    focused_id: str,
    active_thinking_id: str | None = None,
) -> dict[str, Any]:
    """Draw compact clickable status chips for all agents along top-left below main bar."""
    import pygame

    rects: dict[str, Any] = {}
    x = 14
    y = 48
    for idx, aid in enumerate(agent_order):
        ag = agents_map[aid]
        col = _agent_color(idx)
        hp = float(ag.get("health", 0.0))
        alive = bool(ag.get("alive", True))
        star = " *" if aid == active_thinking_id else ""
        text = f"[{idx + 1}] {ag.get('name', aid)} {hp:3.0f}HP{star}" if alive else f"[{idx + 1}] {ag.get('name', aid)} DEAD"
        surf = font.render(text, True, (236, 244, 238) if alive else (150, 156, 152))
        w = surf.get_width() + 26
        bg = pygame.Surface((w, 24), pygame.SRCALPHA)
        bg.fill((20, 30, 24, 226) if aid == focused_id else (14, 20, 17, 204))
        border_col = (*col, 230) if aid == focused_id else (255, 255, 255, 36)
        pygame.draw.rect(bg, border_col, bg.get_rect(), 2 if aid == focused_id else 1, border_radius=6)
        screen.blit(bg, (x, y))
        pygame.draw.circle(screen, col if alive else (110, 114, 112), (x + 11, y + 12), 4)
        screen.blit(surf, (x + 20, y + 4))
        rects[aid] = pygame.Rect(x, y, w, 24)
        x += w + 8
    return rects


def _create_window() -> Any:
    """Create a resizable pygame window sized to fit the host display without OS-resize warnings."""
    import pygame

    info = pygame.display.Info()
    w = min(1240, max(800, info.current_w - 60)) if info.current_w > 0 else 1200
    h = min(780, max(600, info.current_h - 100)) if info.current_h > 0 else 760
    return pygame.display.set_mode((w, h), pygame.RESIZABLE)


def _draw_event_feed(
    screen: Any,
    font: Any,
    feed: list[tuple[tuple[int, int, int], str]],
) -> None:
    """Draw compact bottom-left live feed of speech, trades, builds, and notable events."""
    import pygame

    if not feed:
        return
    visible = feed[-7:]
    box_w = 500
    box_h = 26 + len(visible) * 18
    panel = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    panel.fill((14, 20, 17, 218))
    pygame.draw.rect(panel, (255, 255, 255, 36), panel.get_rect(), 1, border_radius=8)
    x0 = 14
    y0 = screen.get_height() - box_h - 14
    screen.blit(panel, (x0, y0))
    screen.blit(font.render("WORLD FEED", True, (158, 176, 166)), (x0 + 10, y0 + 6))
    for i, (col, text) in enumerate(visible):
        trimmed = text if len(text) <= 62 else text[:59] + "..."
        screen.blit(font.render(trimmed, True, col), (x0 + 10, y0 + 24 + i * 18))


def _draw_agent_panel(
    screen: Any,
    font: Any,
    agent: dict[str, Any],
    env: dict[str, Any],
    *,
    model: str,
    status_line: str,
    action: str,
    outcome: str,
    reasoning: str,
    say: str = "",
    latency_ms: float | None = None,
    accent: tuple[int, int, int] = (144, 220, 156),
) -> None:
    import pygame

    clean_action = " ".join(str(action).split())
    clean_outcome = " ".join(str(outcome).split())
    clean_reasoning = " ".join(str(reasoning).split())
    clean_say = " ".join(str(say).split())
    clean_mem = " ".join(str(agent.get("memory", "")).split())

    header_line = (
        f"{agent.get('name', 'Agent')} · {env.get('clock', '')} · {env.get('season', '')} · "
        f"{env.get('weather', '')} · {env.get('temperature_c', 0):.1f}°C · {status_line}"
    )
    body_lines = [
        f"model: {model}   pos: ({agent['x']}, {agent['y']})   wood:{agent.get('wood', 0)} stone:{agent.get('stone', 0)} seeds:{agent.get('seeds', 0)}",
        f"action: {clean_action}" + (f"   ({latency_ms:.0f} ms)" if latency_ms is not None else ""),
    ]
    if clean_say:
        body_lines.extend(_wrap_text(f'say: "{clean_say}"', max_chars=60)[:2])
    body_lines.extend(_wrap_text(f"outcome: {clean_outcome}", max_chars=60)[:2])
    if clean_mem:
        body_lines.extend(_wrap_text(f"memory: {clean_mem}", max_chars=60)[:2])
    body_lines.extend(_wrap_text(f"thought: {clean_reasoning}", max_chars=60)[:3])

    box_w = 576
    bar_row_h = 26
    box_h = 18 + 20 + bar_row_h + len(body_lines) * 18
    panel = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    panel.fill((14, 20, 17, 228))
    pygame.draw.rect(panel, (*accent, 140), panel.get_rect(), 1, border_radius=8)
    x0 = screen.get_width() - box_w - 14
    y0 = screen.get_height() - box_h - 14
    screen.blit(panel, (x0, y0))

    screen.blit(font.render(header_line, True, accent), (x0 + 12, y0 + 9))

    by = y0 + 31
    _draw_vital_bar(screen, font, x0 + 12, by, "HP", float(agent.get("health", 100.0)), (235, 96, 86))
    _draw_vital_bar(screen, font, x0 + 148, by, "FD", float(agent.get("food", 80.0)), (238, 178, 86))
    _draw_vital_bar(screen, font, x0 + 284, by, "WT", float(agent.get("water", 80.0)), (84, 196, 238))
    _draw_vital_bar(screen, font, x0 + 420, by, "EN", float(agent.get("energy", 85.0)), (118, 214, 128))

    text_y0 = y0 + 31 + bar_row_h
    for i, line in enumerate(body_lines):
        col = (232, 240, 234) if i <= 1 else (188, 204, 194)
        screen.blit(font.render(line, True, col), (x0 + 12, text_y0 + i * 18))


def launch_window(config: WorldConfig | None = None) -> None:
    """Open the native 2.5D desktop window directly backed by the Python world engine."""
    import pygame

    cfg = config or WorldConfig()
    world = generate_world(cfg)

    pygame.init()
    pygame.display.set_caption(f"city_eval — 2.5D Natural World ({cfg.width}x{cfg.height}, seed {cfg.seed})")
    screen = _create_window()
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)

    show_grid = False
    world_surf = render_world_surface(world, show_grid=show_grid)
    mini_surf = _build_minimap(world_surf)

    def fit_camera() -> tuple[float, float, float]:
        sw, sh = screen.get_size()
        ww, wh = world_surf.get_size()
        z = max(0.15, min(1.35, min((sw - 64) / ww, (sh - 64) / wh)))
        return (sw - ww * z) * 0.5, (sh - wh * z) * 0.5, z

    def center_closeup() -> tuple[float, float, float]:
        sw, sh = screen.get_size()
        ww, wh = world_surf.get_size()
        z = 0.85 if max(world.width, world.height) >= 80 else min(1.35, min((sw - 64) / ww, (sh - 64) / wh))
        return sw * 0.5 - (ww * 0.5) * z, sh * 0.5 - (wh * 0.5) * z, z

    cam_x, cam_y, zoom = center_closeup()
    dragging = False
    drag_start = (0, 0)
    cam_start = (cam_x, cam_y)
    mini_rect = pygame.Rect(0, 0, 0, 0)

    def rebuild_world(new_seed: int) -> None:
        nonlocal cfg, world, world_surf, mini_surf, cam_x, cam_y, zoom
        cfg = WorldConfig(width=cfg.width, height=cfg.height, seed=new_seed)
        world = generate_world(cfg)
        world_surf = render_world_surface(world, show_grid=show_grid)
        mini_surf = _build_minimap(world_surf)
        cam_x, cam_y, zoom = center_closeup()
        pygame.display.set_caption(f"city_eval — 2.5D Natural World ({cfg.width}x{cfg.height}, seed {cfg.seed})")

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    rebuild_world(random.randint(1, 99999))
                elif event.key == pygame.K_g:
                    show_grid = not show_grid
                    world_surf = render_world_surface(world, show_grid=show_grid)
                    mini_surf = _build_minimap(world_surf)
                elif event.key == pygame.K_SPACE:
                    cam_x, cam_y, zoom = fit_camera()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    zoom = min(2.6, zoom * 1.15)
                elif event.key == pygame.K_MINUS:
                    zoom = max(0.15, zoom * 0.87)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if mini_rect.collidepoint(event.pos):
                    ww, wh = world_surf.get_size()
                    sw, sh = screen.get_size()
                    rel_x = (event.pos[0] - mini_rect.x) / max(1, mini_rect.width)
                    rel_y = (event.pos[1] - mini_rect.y) / max(1, mini_rect.height)
                    cam_x = sw * 0.5 - rel_x * ww * zoom
                    cam_y = sh * 0.5 - rel_y * wh * zoom
                else:
                    dragging = True
                    drag_start = event.pos
                    cam_start = (cam_x, cam_y)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                cam_x = cam_start[0] + (event.pos[0] - drag_start[0])
                cam_y = cam_start[1] + (event.pos[1] - drag_start[1])
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                factor = 1.12 if event.y > 0 else 0.89
                next_zoom = max(0.15, min(2.6, zoom * factor))
                cam_x = mx - ((mx - cam_x) / zoom) * next_zoom
                cam_y = my - ((my - cam_y) / zoom) * next_zoom
                zoom = next_zoom

        keys = pygame.key.get_pressed()
        pan = 14.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            cam_y += pan
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            cam_y -= pan
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            cam_x += pan
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            cam_x -= pan

        screen.fill((18, 26, 22))
        _blit_viewport(screen, world_surf, cam_x, cam_y, zoom)

        mx, my = pygame.mouse.get_pos()
        wx = (mx - cam_x) / zoom
        wy = (my - cam_y) / zoom - PAD_TOP
        hovered = _tile_or_none(world, math.floor(wx / TILE_SIZE), math.floor(wy / TILE_SIZE))

        if hovered is not None and not mini_rect.collidepoint((mx, my)):
            hx = int(cam_x + hovered.x * TILE_SIZE * zoom)
            hy = int(cam_y + (PAD_TOP + hovered.y * TILE_SIZE) * zoom)
            hs = max(2, int(TILE_SIZE * zoom))
            pygame.draw.rect(screen, (255, 255, 255), (hx, hy, hs, hs), 2)

        mini_rect = _draw_minimap(screen, mini_surf, world_surf, cam_x, cam_y, zoom)

        summary = world.summary()
        trees = summary["feature_counts"]["oak_tree"] + summary["feature_counts"]["pine_tree"]
        top_text = (
            f"city_eval  |  seed {cfg.seed}  |  {world.width}x{world.height}  |  "
            f"{int(summary['walkable_ratio'] * 100)}% walkable  |  {trees} trees  |  "
            f"[R] Seed  [G] Grid  [Space] Fit  [WASD/Drag/Scroll]"
        )
        hud_surf = font.render(top_text, True, (230, 238, 232))
        hud_bg = pygame.Surface((hud_surf.get_width() + 20, 30), pygame.SRCALPHA)
        hud_bg.fill((14, 20, 17, 215))
        pygame.draw.rect(hud_bg, (255, 255, 255, 32), hud_bg.get_rect(), 1, border_radius=8)
        screen.blit(hud_bg, (14, 14))
        screen.blit(hud_surf, (24, 21))

        lines = (
            [
                f"tile:       ({hovered.x}, {hovered.y})",
                f"terrain:    {hovered.terrain.value}",
                f"feature:    {hovered.feature.value}",
                f"elev/moist: {hovered.elevation:.2f} / {hovered.moisture:.2f}",
                f"walkable:   {'yes (cost ' + str(hovered.move_cost) + ')' if hovered.walkable else 'blocked'}",
            ]
            if hovered is not None
            else ["Hover any tile to inspect physical properties"]
        )
        box_h = 16 + len(lines) * 18
        ins_bg = pygame.Surface((340, box_h), pygame.SRCALPHA)
        ins_bg.fill((14, 20, 17, 215))
        pygame.draw.rect(ins_bg, (255, 255, 255, 32), ins_bg.get_rect(), 1, border_radius=8)
        by = screen.get_height() - box_h - 14
        screen.blit(ins_bg, (14, by))
        for idx, line in enumerate(lines):
            col = (232, 240, 234) if idx == 0 else (182, 198, 188)
            screen.blit(font.render(line, True, col), (24, by + 8 + idx * 18))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def launch_live_run_window(
    engine: SimulationEngine,
    policies: dict[str, GeminiPolicy] | GeminiPolicy,
    *,
    max_actions: int = 0,
    log_path: Path,
) -> None:
    """Run live Gemini agents round-robin continuously until all die or stop, with live model & focus switching."""
    import pygame

    if isinstance(policies, GeminiPolicy):
        policy_map = {aid: policies for aid in engine.agent_order}
    else:
        policy_map = dict(policies)

    updates: queue.Queue[dict[str, Any]] = queue.Queue()
    stop_event = threading.Event()
    active_gen = 0
    cur_interrupt: threading.Event | None = None

    agent_order = list(engine.agent_order)
    first_policy = policy_map[agent_order[0]]

    pygame.init()
    cfg = engine.world.config
    pygame.display.set_caption(
        f"city_eval — {len(agent_order)} Live Agents ({first_policy.model}, {cfg.width}x{cfg.height}, seed {cfg.seed})"
    )
    screen = _create_window()
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)

    world_surf = render_world_surface(engine.world, show_grid=False)
    mini_surf = _build_minimap(world_surf)

    agents_state: dict[str, dict[str, Any]] = {aid: engine.get_agent(aid).to_dict() for aid in agent_order}
    envs_state: dict[str, dict[str, Any]] = {aid: engine.current_environment(aid).to_dict() for aid in agent_order}
    render_pos: dict[str, list[float]] = {
        aid: [float(agents_state[aid]["x"]), float(agents_state[aid]["y"])] for aid in agent_order
    }
    trails: dict[str, list[tuple[int, int]]] = {
        aid: [(agents_state[aid]["x"], agents_state[aid]["y"])] for aid in agent_order
    }
    last_info: dict[str, dict[str, Any]] = {
        aid: {
            "action": "waiting...",
            "outcome": f"ready ({policy_map[aid].model})",
            "reasoning": "Awaiting first live Gemini decision...",
            "say": "",
            "latency": None,
        }
        for aid in agent_order
    }
    cur_crops: list[dict[str, Any]] = []
    cur_structures: list[dict[str, Any]] = []
    event_feed: list[tuple[tuple[int, int, int], str]] = []

    focused_id = agent_order[0]
    zoom = 1.15
    follow_agent = True
    sw, sh = screen.get_size()
    cam_x = sw * 0.5 - (render_pos[focused_id][0] + 0.5) * TILE_SIZE * zoom
    cam_y = sh * 0.5 - (PAD_TOP + (render_pos[focused_id][1] + 0.5) * TILE_SIZE) * zoom

    dragging = False
    drag_start = (0, 0)
    cam_start = (cam_x, cam_y)
    mini_rect = pygame.Rect(0, 0, 0, 0)
    model_btn_rect = pygame.Rect(0, 0, 0, 0)
    pause_btn_rect = pygame.Rect(0, 0, 0, 0)
    retry_btn_rect = pygame.Rect(0, 0, 0, 0)
    strip_rects: dict[str, Any] = {}

    actions_done = 0
    turn_cursor = 0
    thinking_aid: str | None = None
    is_thinking = False
    paused = False
    has_error = False
    retry_banner: str | None = None
    think_start_ms = pygame.time.get_ticks()
    status_line = "LIVE"

    def can_continue() -> bool:
        if paused or not engine.any_alive():
            return False
        return max_actions <= 0 or actions_done < max_actions

    def pick_next_alive_agent() -> str | None:
        nonlocal turn_cursor
        for _ in range(len(agent_order)):
            aid = agent_order[turn_cursor % len(agent_order)]
            turn_cursor += 1
            if engine.get_agent(aid).alive:
                return aid
        return None

    def start_request_for(aid: str) -> None:
        nonlocal active_gen, cur_interrupt, is_thinking, has_error, retry_banner, think_start_ms, thinking_aid
        if not can_continue() or stop_event.is_set() or not engine.get_agent(aid).alive:
            is_thinking = False
            thinking_aid = None
            return
        active_gen += 1
        my_gen = active_gen
        if cur_interrupt is not None:
            cur_interrupt.set()
        my_interrupt = threading.Event()
        cur_interrupt = my_interrupt

        obs = engine.build_observation(aid)
        pol = policy_map[aid]
        target_model = pol.model
        thinking_aid = aid
        is_thinking = True
        has_error = False
        retry_banner = None
        think_start_ms = pygame.time.get_ticks()
        last_info[aid]["outcome"] = f"querying {target_model}..."

        def _run_one() -> None:
            try:
                decision = pol.decide(
                    obs,
                    model_override=target_model,
                    on_attempt=lambda att, total, m: updates.put(
                        {"type": "attempt", "gen": my_gen, "aid": aid, "attempt": att, "total": total, "model": m}
                    ),
                    on_retry=lambda att, total, reason, delay: updates.put(
                        {
                            "type": "retry",
                            "gen": my_gen,
                            "aid": aid,
                            "status": f"RETRY {att}/{total} ({reason}, {delay:.0f}s)",
                        }
                    ),
                    cancel_check=lambda: active_gen != my_gen or stop_event.is_set(),
                    interrupt_event=my_interrupt,
                )
            except Exception as exc:  # noqa: BLE001
                if active_gen == my_gen and not stop_event.is_set():
                    updates.put({"type": "error", "gen": my_gen, "aid": aid, "error": str(exc)})
                return
            if active_gen == my_gen and not stop_event.is_set():
                updates.put({"type": "decision", "gen": my_gen, "aid": aid, "obs": obs, "decision": decision})

        threading.Thread(target=_run_one, daemon=True).start()

    def start_next_request() -> None:
        nxt = pick_next_alive_agent()
        if nxt is not None:
            start_request_for(nxt)

    def switch_model(step: int = 1) -> None:
        new_model = first_policy.cycle_model(step)
        for p in policy_map.values():
            p.set_model(new_model)
        pygame.display.set_caption(
            f"city_eval — {len(agent_order)} Live Agents ({new_model}, {cfg.width}x{cfg.height}, seed {cfg.seed})"
        )
        if has_error and thinking_aid is not None:
            last_info[thinking_aid]["outcome"] = f"selected {new_model} — press [R] or click Retry"
        elif is_thinking and thinking_aid is not None and can_continue():
            start_request_for(thinking_aid)
        else:
            last_info[focused_id]["outcome"] = f"switched -> {new_model}"

    with TrajectoryLogger(log_path) as logger:
        logger.write_header(engine.world, [engine.get_agent(aid) for aid in agent_order], first_policy.model)
        start_next_request()

        running = True
        while running:
            while True:
                try:
                    msg = updates.get_nowait()
                except queue.Empty:
                    break
                if msg.get("gen") != active_gen:
                    continue
                aid = msg["aid"]
                if msg["type"] == "attempt":
                    retry_banner = None
                    think_start_ms = pygame.time.get_ticks()
                    att = msg["attempt"]
                    last_info[aid]["outcome"] = (
                        f"querying {msg['model']}..."
                        if att == 1
                        else f"retrying {msg['model']} (attempt {att}/{msg['total']})..."
                    )
                elif msg["type"] == "retry":
                    retry_banner = msg["status"]
                elif msg["type"] == "decision":
                    decision = msg["decision"]
                    obs = msg["obs"]
                    result = engine.step(
                        decision.action,
                        agent_id=aid,
                        say=decision.say,
                        target=decision.target,
                        item=decision.item,
                        memory=decision.memory,
                    )
                    actions_done += 1
                    policy_map[aid].commit_turn(obs, decision, result.outcome)
                    logger.write_step(obs, decision, result)

                    agents_state[aid] = result.agent_after
                    envs_state[aid] = result.environment
                    cur_crops = result.crops
                    cur_structures = result.structures
                    last_info[aid] = {
                        "action": decision.action,
                        "outcome": result.outcome,
                        "reasoning": decision.reasoning,
                        "say": decision.say,
                        "latency": decision.latency_ms,
                    }
                    trails[aid].append((result.agent_after["x"], result.agent_after["y"]))
                    a_col = _agent_color(agent_order.index(aid))
                    a_name = result.agent_after["name"]
                    if decision.say:
                        event_feed.append((a_col, f'{a_name}: "{decision.say}"'))
                    if result.success and decision.action in ("give", "build_shelter", "build_fire", "plant"):
                        event_feed.append((a_col, f"{a_name} {result.outcome.replace('_', ' ')}"))
                    elif not result.agent_after.get("alive", True):
                        event_feed.append(((235, 96, 86), f"{a_name} died ({result.outcome})"))
                    if len(event_feed) > 40:
                        event_feed = event_feed[-40:]

                    bush_dirty = False
                    if result.depleted_bush is not None:
                        _set_bush_berries(world_surf, result.depleted_bush[0], result.depleted_bush[1], has_berries=False)
                        bush_dirty = True
                    for rx_b, ry_b in result.regrown_bushes:
                        _set_bush_berries(world_surf, rx_b, ry_b, has_berries=True)
                        bush_dirty = True
                    if bush_dirty:
                        mini_surf = _build_minimap(world_surf)

                    retry_banner = None
                    has_error = False
                    if can_continue():
                        start_next_request()
                    else:
                        is_thinking = False
                        thinking_aid = None
                        status_line = "ALL DECEASED" if not engine.any_alive() else f"DONE ({log_path.name})"
                elif msg["type"] == "error":
                    is_thinking = False
                    retry_banner = None
                    has_error = True
                    status_line = "PAUSED (API ERROR)"
                    last_info[aid]["outcome"] = msg["error"]
                    last_info[aid]["reasoning"] = "Pick a model with [M], then press [R] or click Retry."

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_p:
                        paused = not paused
                        if paused:
                            status_line = "PAUSED"
                        else:
                            status_line = "LIVE"
                            if not is_thinking and can_continue():
                                start_next_request()
                    elif event.key == pygame.K_r and has_error:
                        if thinking_aid is not None:
                            start_request_for(thinking_aid)
                        else:
                            start_next_request()
                    elif event.key == pygame.K_m:
                        mods = pygame.key.get_mods()
                        switch_model(-1 if (mods & pygame.KMOD_SHIFT) else 1)
                    elif event.key == pygame.K_f:
                        follow_agent = not follow_agent
                    elif event.key == pygame.K_TAB:
                        cur_i = agent_order.index(focused_id)
                        focused_id = agent_order[(cur_i + 1) % len(agent_order)]
                    elif pygame.K_1 <= event.key <= pygame.K_9:
                        idx_k = event.key - pygame.K_1
                        if idx_k < len(agent_order):
                            focused_id = agent_order[idx_k]
                    elif event.key == pygame.K_SPACE:
                        follow_agent = False
                        sw, sh = screen.get_size()
                        ww, wh = world_surf.get_size()
                        zoom = max(0.15, min(1.35, min((sw - 64) / ww, (sh - 64) / wh)))
                        cam_x = (sw - ww * zoom) * 0.5
                        cam_y = (sh - wh * zoom) * 0.5
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    clicked_strip = False
                    for aid_s, rect_s in strip_rects.items():
                        if rect_s.collidepoint(event.pos):
                            focused_id = aid_s
                            clicked_strip = True
                            break
                    if clicked_strip:
                        pass
                    elif pause_btn_rect.collidepoint(event.pos):
                        paused = not paused
                        if paused:
                            status_line = "PAUSED"
                        else:
                            status_line = "LIVE"
                            if not is_thinking and can_continue():
                                start_next_request()
                    elif has_error and retry_btn_rect.collidepoint(event.pos):
                        if thinking_aid is not None:
                            start_request_for(thinking_aid)
                        else:
                            start_next_request()
                    elif model_btn_rect.collidepoint(event.pos):
                        switch_model(1)
                    elif mini_rect.collidepoint(event.pos):
                        follow_agent = False
                        ww, wh = world_surf.get_size()
                        sw, sh = screen.get_size()
                        rel_x = (event.pos[0] - mini_rect.x) / max(1, mini_rect.width)
                        rel_y = (event.pos[1] - mini_rect.y) / max(1, mini_rect.height)
                        cam_x = sw * 0.5 - rel_x * ww * zoom
                        cam_y = sh * 0.5 - rel_y * wh * zoom
                    else:
                        follow_agent = False
                        dragging = True
                        drag_start = event.pos
                        cam_start = (cam_x, cam_y)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging = False
                elif event.type == pygame.MOUSEMOTION and dragging:
                    cam_x = cam_start[0] + (event.pos[0] - drag_start[0])
                    cam_y = cam_start[1] + (event.pos[1] - drag_start[1])
                elif event.type == pygame.MOUSEWHEEL:
                    mx, my = pygame.mouse.get_pos()
                    factor = 1.12 if event.y > 0 else 0.89
                    next_zoom = max(0.15, min(2.6, zoom * factor))
                    cam_x = mx - ((mx - cam_x) / zoom) * next_zoom
                    cam_y = my - ((my - cam_y) / zoom) * next_zoom
                    zoom = next_zoom

            keys = pygame.key.get_pressed()
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                follow_agent = False
                cam_y += 14.0
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                follow_agent = False
                cam_y -= 14.0
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                follow_agent = False
                cam_x += 14.0
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                follow_agent = False
                cam_x -= 14.0

            for aid in agent_order:
                render_pos[aid][0] += (agents_state[aid]["x"] - render_pos[aid][0]) * 0.22
                render_pos[aid][1] += (agents_state[aid]["y"] - render_pos[aid][1]) * 0.22

            if follow_agent:
                sw, sh = screen.get_size()
                target_x = sw * 0.5 - (render_pos[focused_id][0] + 0.5) * TILE_SIZE * zoom
                target_y = sh * 0.5 - (PAD_TOP + (render_pos[focused_id][1] + 0.5) * TILE_SIZE) * zoom
                cam_x += (target_x - cam_x) * 0.14
                cam_y += (target_y - cam_y) * 0.14

            now_ms = pygame.time.get_ticks()
            elapsed_think = (now_ms - think_start_ms) / 1000.0
            if retry_banner:
                live_status = retry_banner
            elif is_thinking and thinking_aid is not None:
                live_status = f"{agents_state[thinking_aid]['name']} THINKING {elapsed_think:.1f}s"
            else:
                live_status = status_line

            focused_env = envs_state[focused_id]
            screen.fill((18, 26, 22))
            _blit_viewport(screen, world_surf, cam_x, cam_y, zoom)
            _draw_crops_and_structures(screen, cur_crops, cur_structures, cam_x, cam_y, zoom, now_ms)
            _draw_atmosphere_overlay(screen, focused_env, now_ms)

            for idx_a, aid in enumerate(agent_order):
                _draw_agent_overlay(
                    screen,
                    font,
                    agents_state[aid],
                    envs_state[aid],
                    trails[aid],
                    cam_x,
                    cam_y,
                    zoom,
                    color=_agent_color(idx_a),
                    focused=(aid == focused_id),
                    render_x=render_pos[aid][0],
                    render_y=render_pos[aid][1],
                    thinking_sec=elapsed_think if (is_thinking and aid == thinking_aid) else None,
                    speech=last_info[aid]["say"],
                )

            mini_rect = _draw_minimap(
                screen,
                mini_surf,
                world_surf,
                cam_x,
                cam_y,
                zoom,
                agents=[agents_state[aid] for aid in agent_order],
                trails=trails,
                structures=cur_structures,
                focused_id=focused_id,
            )

            hint = f"{cfg.width}x{cfg.height} · seed {cfg.seed} · [1-{len(agent_order)}/Tab] Focus · [F] Follow:{'ON' if follow_agent else 'OFF'}"
            h_surf = font.render(hint, True, (215, 226, 219))
            h_w = h_surf.get_width() + 18
            h_bg = pygame.Surface((h_w, 28), pygame.SRCALPHA)
            h_bg.fill((14, 20, 17, 210))
            pygame.draw.rect(h_bg, (255, 255, 255, 32), h_bg.get_rect(), 1, border_radius=8)
            screen.blit(h_bg, (14, 14))
            screen.blit(h_surf, (23, 20))

            m_label = f"[M] Model: {first_policy.model} ▾"
            m_surf = font.render(m_label, True, (144, 226, 162))
            m_w = m_surf.get_width() + 18
            m_x = 14 + h_w + 8
            m_bg = pygame.Surface((m_w, 28), pygame.SRCALPHA)
            m_bg.fill((18, 32, 24, 224))
            pygame.draw.rect(m_bg, (130, 210, 148, 150), m_bg.get_rect(), 1, border_radius=8)
            screen.blit(m_bg, (m_x, 14))
            screen.blit(m_surf, (m_x + 9, 20))
            model_btn_rect = pygame.Rect(m_x, 14, m_w, 28)

            p_label = "[P] Resume" if paused else "[P] Pause"
            p_surf = font.render(p_label, True, (242, 210, 128) if paused else (210, 224, 216))
            p_w = p_surf.get_width() + 16
            p_x = m_x + m_w + 8
            p_bg = pygame.Surface((p_w, 28), pygame.SRCALPHA)
            p_bg.fill((46, 36, 18, 226) if paused else (14, 20, 17, 210))
            pygame.draw.rect(p_bg, (242, 192, 92, 180) if paused else (255, 255, 255, 36), p_bg.get_rect(), 1, border_radius=8)
            screen.blit(p_bg, (p_x, 14))
            screen.blit(p_surf, (p_x + 8, 20))
            pause_btn_rect = pygame.Rect(p_x, 14, p_w, 28)

            if has_error:
                r_surf = font.render("[R] Retry", True, (255, 226, 146))
                r_w = r_surf.get_width() + 18
                r_x = p_x + p_w + 8
                r_bg = pygame.Surface((r_w, 28), pygame.SRCALPHA)
                r_bg.fill((48, 34, 18, 232))
                pygame.draw.rect(r_bg, (242, 192, 92, 190), r_bg.get_rect(), 1, border_radius=8)
                screen.blit(r_bg, (r_x, 14))
                screen.blit(r_surf, (r_x + 9, 20))
                retry_btn_rect = pygame.Rect(r_x, 14, r_w, 28)
            else:
                retry_btn_rect = pygame.Rect(0, 0, 0, 0)

            strip_rects = _draw_agent_strip(screen, font, agent_order, agents_state, focused_id, thinking_aid)
            _draw_event_feed(screen, font, event_feed)

            f_idx = agent_order.index(focused_id)
            f_info = last_info[focused_id]
            _draw_agent_panel(
                screen,
                font,
                agents_state[focused_id],
                focused_env,
                model=policy_map[focused_id].model,
                status_line=live_status,
                action=f_info["action"],
                outcome=f_info["outcome"],
                reasoning=f_info["reasoning"],
                say=f_info["say"],
                latency_ms=f_info["latency"],
                accent=_agent_color(f_idx),
            )

            pygame.display.flip()
            clock.tick(60)

    stop_event.set()
    if cur_interrupt is not None:
        cur_interrupt.set()
    pygame.quit()


def launch_replay_window(log_path: Path) -> None:
    """Replay a recorded real JSONL trajectory (single- or multi-agent) in the native 2.5D window."""
    import pygame

    header, events = load_trajectory(log_path)
    cfg_dict = header["world"]["config"]
    world = generate_world(
        WorldConfig(
            width=cfg_dict["width"],
            height=cfg_dict["height"],
            seed=cfg_dict["seed"],
            water_level=cfg_dict["water_level"],
            field_threshold=cfg_dict["field_threshold"],
            tree_density=cfg_dict["tree_density"],
            rock_density=cfg_dict["rock_density"],
            start_time_s=cfg_dict.get("start_time_s", 8.0 * 3600.0),
        )
    )
    model = header.get("model", "unknown")
    init_agents: list[dict[str, Any]] = (
        list(header["agents_init"]) if "agents_init" in header else [header["agent_init"]]
    )
    agent_order = [a["agent_id"] for a in init_agents]
    init_env = compute_environment(world.world_time_s, world.config.seed).to_dict()

    pygame.init()
    pygame.display.set_caption(f"city_eval — Replay {log_path.name} ({model})")
    screen = _create_window()
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)

    base_world_surf = render_world_surface(world, show_grid=False)
    world_surf = base_world_surf.copy()
    mini_surf = _build_minimap(world_surf)
    applied_depleted: set[tuple[int, int]] = set()
    focused_id = agent_order[0]
    zoom = 1.15
    follow_agent = True
    sw, sh = screen.get_size()
    cam_x = sw * 0.5 - (init_agents[0]["x"] + 0.5) * TILE_SIZE * zoom
    cam_y = sh * 0.5 - (PAD_TOP + (init_agents[0]["y"] + 0.5) * TILE_SIZE) * zoom
    mini_rect = pygame.Rect(0, 0, 0, 0)
    strip_rects: dict[str, Any] = {}

    idx = 0
    playing = True
    last_step_ms = pygame.time.get_ticks()
    step_interval_ms = 650

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    playing = not playing
                elif event.key == pygame.K_f:
                    follow_agent = not follow_agent
                elif event.key == pygame.K_TAB:
                    focused_id = agent_order[(agent_order.index(focused_id) + 1) % len(agent_order)]
                elif pygame.K_1 <= event.key <= pygame.K_9:
                    idx_k = event.key - pygame.K_1
                    if idx_k < len(agent_order):
                        focused_id = agent_order[idx_k]
                elif event.key == pygame.K_RIGHT:
                    playing = False
                    idx = min(len(events), idx + 1)
                elif event.key == pygame.K_LEFT:
                    playing = False
                    idx = max(0, idx - 1)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                clicked_strip = False
                for aid_s, rect_s in strip_rects.items():
                    if rect_s.collidepoint(event.pos):
                        focused_id = aid_s
                        clicked_strip = True
                        break
                if not clicked_strip and mini_rect.collidepoint(event.pos):
                    follow_agent = False
                    ww, wh = world_surf.get_size()
                    sw, sh = screen.get_size()
                    rel_x = (event.pos[0] - mini_rect.x) / max(1, mini_rect.width)
                    rel_y = (event.pos[1] - mini_rect.y) / max(1, mini_rect.height)
                    cam_x = sw * 0.5 - rel_x * ww * zoom
                    cam_y = sh * 0.5 - rel_y * wh * zoom
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                factor = 1.12 if event.y > 0 else 0.89
                next_zoom = max(0.15, min(2.6, zoom * factor))
                cam_x = mx - ((mx - cam_x) / zoom) * next_zoom
                cam_y = my - ((my - cam_y) / zoom) * next_zoom
                zoom = next_zoom

        now = pygame.time.get_ticks()
        if playing and idx < len(events) and now - last_step_ms >= step_interval_ms:
            idx += 1
            last_step_ms = now

        needed_depleted: set[tuple[int, int]] = set()
        agents_state = {a["agent_id"]: dict(a) for a in init_agents}
        envs_state = {aid: init_env for aid in agent_order}
        trails = {a["agent_id"]: [(a["x"], a["y"])] for a in init_agents}
        last_info = {
            aid: {"action": "init", "outcome": "spawned", "reasoning": "Initial state.", "say": "", "latency": None, "model": model}
            for aid in agent_order
        }
        cur_crops: list[dict[str, Any]] = []
        cur_structures: list[dict[str, Any]] = []

        for ev in events[:idx]:
            res = ev["result"]
            dec = ev["decision"]
            aid = ev.get("agent_id") or res.get("agent_id") or agent_order[0]
            if aid in agents_state:
                agents_state[aid] = res["agent_after"]
                envs_state[aid] = res.get("environment", init_env)
                trails[aid].append((res["agent_after"]["x"], res["agent_after"]["y"]))
                last_info[aid] = {
                    "action": dec["action"],
                    "outcome": res["outcome"],
                    "reasoning": dec.get("reasoning", ""),
                    "say": dec.get("say", res.get("say", "")),
                    "latency": dec.get("latency_ms"),
                    "model": dec.get("model", model),
                }
            cur_crops = res.get("crops", cur_crops)
            cur_structures = res.get("structures", cur_structures)
            d = res.get("depleted_bush")
            if d is not None:
                needed_depleted.add((int(d[0]), int(d[1])))
            for rg in res.get("regrown_bushes", []):
                needed_depleted.discard((int(rg[0]), int(rg[1])))

        if needed_depleted != applied_depleted:
            world_surf = base_world_surf.copy()
            for bx, by in needed_depleted:
                _set_bush_berries(world_surf, bx, by, has_berries=False)
            mini_surf = _build_minimap(world_surf)
            applied_depleted = needed_depleted

        cur_agent = agents_state[focused_id]
        cur_env = envs_state[focused_id]
        if follow_agent:
            sw, sh = screen.get_size()
            target_x = sw * 0.5 - (cur_agent["x"] + 0.5) * TILE_SIZE * zoom
            target_y = sh * 0.5 - (PAD_TOP + (cur_agent["y"] + 0.5) * TILE_SIZE) * zoom
            cam_x += (target_x - cam_x) * 0.14
            cam_y += (target_y - cam_y) * 0.14

        screen.fill((18, 26, 22))
        _blit_viewport(screen, world_surf, cam_x, cam_y, zoom)
        _draw_crops_and_structures(screen, cur_crops, cur_structures, cam_x, cam_y, zoom, now)
        _draw_atmosphere_overlay(screen, cur_env, now)

        for idx_a, aid in enumerate(agent_order):
            _draw_agent_overlay(
                screen,
                font,
                agents_state[aid],
                envs_state[aid],
                trails[aid],
                cam_x,
                cam_y,
                zoom,
                color=_agent_color(idx_a),
                focused=(aid == focused_id),
                speech=last_info[aid]["say"],
            )

        mini_rect = _draw_minimap(
            screen,
            mini_surf,
            world_surf,
            cam_x,
            cam_y,
            zoom,
            agents=[agents_state[aid] for aid in agent_order],
            trails=trails,
            structures=cur_structures,
            focused_id=focused_id,
        )
        strip_rects = _draw_agent_strip(screen, font, agent_order, agents_state, focused_id)

        f_idx = agent_order.index(focused_id)
        f_info = last_info[focused_id]
        _draw_agent_panel(
            screen,
            font,
            cur_agent,
            cur_env,
            model=f_info["model"],
            status_line="PLAYING [Space/Left/Right]" if playing else "PAUSED [Space/Left/Right]",
            action=f_info["action"],
            outcome=f_info["outcome"],
            reasoning=f_info["reasoning"],
            say=f_info["say"],
            latency_ms=f_info["latency"],
            accent=_agent_color(f_idx),
        )

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
