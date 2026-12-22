from __future__ import annotations

import math
import queue
import random
import threading
from pathlib import Path
from typing import Any

from city_eval.sim.agent import SimulationEngine
from city_eval.sim.gemini_policy import GeminiPolicy
from city_eval.sim.logger import TrajectoryLogger, load_trajectory_full
from city_eval.world.climate import TimeOfDay, compute_environment
from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState

TILE_SIZE = 32
PAD_TOP = 28
MAX_TRAIL_POINTS = 250

_GLOW_CACHE: dict[tuple[int, int, int, int, int], Any] = {}
_TINT_CACHE: dict[tuple[int, int, tuple[int, int, int, int]], Any] = {}
_RING_CACHE: dict[tuple[int, tuple[int, int, int], int], Any] = {}
_PANEL_CACHE: dict[tuple[int, int, tuple[int, int, int, int], tuple[int, int, int, int], int, int], Any] = {}


def _get_panel_surface(
    w: int,
    h: int,
    fill: tuple[int, int, int, int],
    border: tuple[int, int, int, int],
    border_w: int = 1,
    radius: int = 8,
) -> Any:
    import pygame

    key = (w, h, fill, border, border_w, radius)
    surf = _PANEL_CACHE.get(key)
    if surf is None:
        if len(_PANEL_CACHE) > 256:
            _PANEL_CACHE.clear()
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        if radius > 0:
            pygame.draw.rect(surf, fill, surf.get_rect(), border_radius=radius)
            pygame.draw.rect(surf, border, surf.get_rect(), border_w, border_radius=radius)
        else:
            surf.fill(fill)
            pygame.draw.rect(surf, border, surf.get_rect(), border_w)
        _PANEL_CACHE[key] = surf
    return surf


def _get_tint_surface(sw: int, sh: int, tint: tuple[int, int, int, int]) -> Any:
    import pygame

    key = (sw, sh, tint)
    surf = _TINT_CACHE.get(key)
    if surf is None:
        if len(_TINT_CACHE) > 16:
            _TINT_CACHE.clear()
        surf = pygame.Surface((sw, sh), pygame.SRCALPHA)
        surf.fill(tint)
        _TINT_CACHE[key] = surf
    return surf


def _get_circle_surface(radius: int, fill: tuple[int, int, int, int], border: tuple[int, int, int, int], width: int = 1) -> Any:
    import pygame

    key = (radius, fill[0], fill[1], fill[2], fill[3])
    surf = _GLOW_CACHE.get(key)
    if surf is None:
        if len(_GLOW_CACHE) > 128:
            _GLOW_CACHE.clear()
        surf = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
        if fill[3] > 0:
            pygame.draw.circle(surf, fill, (radius + 2, radius + 2), radius)
        if border[3] > 0 and width > 0:
            pygame.draw.circle(surf, border, (radius + 2, radius + 2), radius, width)
        _GLOW_CACHE[key] = surf
    return surf


def _get_ring_surface(radius: int, color: tuple[int, int, int], alpha: int, width: int = 2) -> Any:
    import pygame

    key = (radius, color, alpha)
    surf = _RING_CACHE.get(key)
    if surf is None:
        if len(_RING_CACHE) > 128:
            _RING_CACHE.clear()
        surf = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(surf, (*color, alpha), (radius + 2, radius + 2), radius, width)
        _RING_CACHE[key] = surf
    return surf

AGENT_COLORS: tuple[tuple[int, int, int], ...] = (
    (232, 96, 70),
    (76, 178, 240),
    (242, 186, 66),
    (176, 124, 242),
    (96, 214, 152),
    (240, 120, 182),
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


def _set_resource_depleted(world_surf: Any, world: WorldState, rx: int, ry: int) -> None:
    import pygame

    if not world.in_bounds(rx, ry):
        return
    tile = world.tile_at(rx, ry)
    px = rx * TILE_SIZE
    py = PAD_TOP + ry * TILE_SIZE
    base = TERRAIN_COLORS[tile.terrain][tile.variant % 4]
    if not _is_water(tile):
        delta = (tile.elevation - 0.52) * 28.0
        base = _clamp_color(base[0] + delta, base[1] + delta * 0.95, base[2] + delta * 0.7)
    pygame.draw.rect(world_surf, base, (px, py, TILE_SIZE, TILE_SIZE))
    cx, cy = px + TILE_SIZE // 2, py + TILE_SIZE // 2
    if tile.feature in (FeatureType.OAK_TREE, FeatureType.PINE_TREE):
        pygame.draw.ellipse(world_surf, (92, 66, 42), (cx - 6, cy - 1, 12, 8))
        pygame.draw.ellipse(world_surf, (176, 144, 102), (cx - 5, cy - 2, 10, 5))
    elif tile.feature is FeatureType.BOULDER:
        pygame.draw.polygon(
            world_surf,
            (84, 88, 82),
            [(cx - 7, cy + 4), (cx - 4, cy - 3), (cx + 5, cy - 2), (cx + 6, cy + 4)],
        )
    elif tile.feature is FeatureType.FALLEN_LOG:
        pygame.draw.rect(world_surf, (78, 56, 38), (cx - 6, cy, 12, 4))


def _draw_ground_items(
    screen: Any,
    ground_items: list[dict[str, Any]],
    cam_x: float,
    cam_y: float,
    zoom: float,
) -> None:
    import pygame

    sw, sh = screen.get_size()
    ts = TILE_SIZE * zoom
    for entry in ground_items:
        cx = int(cam_x + (entry["x"] + 0.5) * TILE_SIZE * zoom)
        cy = int(cam_y + (PAD_TOP + (entry["y"] + 0.5) * TILE_SIZE) * zoom)
        if cx < -ts or cx > sw + ts or cy < -ts or cy > sh + ts:
            continue
        bag = entry.get("items") or {}
        offset = -5
        if bag.get("wood", 0) > 0:
            w = max(4, int(10 * zoom))
            h = max(3, int(5 * zoom))
            pygame.draw.rect(screen, (148, 96, 52), (cx + int(offset * zoom) - w // 2, cy, w, h), border_radius=1)
            offset += 6
        if bag.get("stone", 0) > 0:
            pygame.draw.circle(screen, (162, 168, 160), (cx + int(offset * zoom), cy + 2), max(2, int(3.5 * zoom)))
            offset += 6
        if bag.get("seeds", 0) > 0:
            pygame.draw.circle(screen, (238, 214, 112), (cx + int(offset * zoom), cy + 2), max(2, int(3 * zoom)))
            offset += 6
        extra_keys = [k for k, v in bag.items() if v > 0 and k not in ("wood", "stone", "seeds")]
        if extra_keys:
            pygame.draw.circle(screen, (156, 214, 178), (cx + int(offset * zoom), cy + 2), max(2, int(3 * zoom)))


def reconstruct_replay_state(
    world: WorldState,
    init_agents: list[dict[str, Any]],
    events: list[dict[str, Any]],
    idx: int,
    *,
    model: str = "unknown",
) -> dict[str, Any]:
    """Pure, testable replay state reconstruction without duplicate trails or stale env."""
    agent_order = [a["agent_id"] for a in init_agents]
    agents_state = {a["agent_id"]: dict(a) for a in init_agents}
    trails: dict[str, list[tuple[int, int]]] = {a["agent_id"]: [(a["x"], a["y"])] for a in init_agents}
    last_info: dict[str, dict[str, Any]] = {
        aid: {
            "action": "init",
            "outcome": "spawned",
            "reasoning": "Initial state.",
            "say": "",
            "latency": None,
            "model": model,
        }
        for aid in agent_order
    }
    cur_crops: list[dict[str, Any]] = []
    cur_structures: list[dict[str, Any]] = []
    cur_ground_items: list[dict[str, Any]] = []
    needed_depleted_bushes: set[tuple[int, int]] = set()
    needed_depleted_resources: set[tuple[int, int]] = set()
    world_time_s = world.world_time_s

    for ev in events[:idx]:
        res = ev.get("result") or {}
        dec = ev.get("decision") or {}
        aid = ev.get("agent_id") or res.get("agent_id") or agent_order[0]
        world_time_s = float(res.get("world_time_s", ev.get("world_time_s", world_time_s)))
        if aid in agents_state and "agent_after" in res:
            after = res["agent_after"]
            agents_state[aid] = after
            trails[aid].append((after["x"], after["y"]))
            last_info[aid] = {
                "action": dec.get("action", res.get("action", "")),
                "outcome": res.get("outcome", ""),
                "reasoning": dec.get("reasoning", ""),
                "say": dec.get("say", res.get("say", "")),
                "plan": dec.get("plan", ""),
                "latency": dec.get("latency_ms"),
                "model": dec.get("model", model),
            }
        for pd in res.get("passive_deaths") or []:
            pid = pd.get("agent_id")
            if pid in agents_state:
                agents_state[pid] = {**agents_state[pid], "alive": False}
                last_info[pid] = {
                    **last_info[pid],
                    "outcome": f"died_of_{pd.get('cause', 'unknown')}",
                }
        cur_crops = res.get("crops", cur_crops)
        cur_structures = res.get("structures", cur_structures)
        cur_ground_items = res.get("ground_items", cur_ground_items)
        d = res.get("depleted_bush")
        if d is not None:
            needed_depleted_bushes.add((int(d[0]), int(d[1])))
        for rg in res.get("regrown_bushes", []):
            needed_depleted_bushes.discard((int(rg[0]), int(rg[1])))
        for dr in res.get("depleted_resources", []):
            needed_depleted_resources.add((int(dr[0]), int(dr[1])))

    envs_state: dict[str, dict[str, Any]] = {}
    for aid in agent_order:
        ag = agents_state[aid]
        ax, ay = int(ag["x"]), int(ag["y"])
        elev = world.tile_at(ax, ay).elevation if world.in_bounds(ax, ay) else 0.5
        base_env = compute_environment(world_time_s, world.config.seed, tile_elevation=elev, base_vision=7)
        temp_c = base_env.temperature_c
        vis = base_env.vision_radius
        near_fire = any(
            s.get("kind") == "campfire" and (s["x"] - ax) ** 2 + (s["y"] - ay) ** 2 <= 9 for s in cur_structures
        )
        near_shelter = any(
            s.get("kind") == "shelter" and abs(s["x"] - ax) <= 1 and abs(s["y"] - ay) <= 1 for s in cur_structures
        )
        if near_fire:
            temp_c += 12.0
            if base_env.time_of_day is TimeOfDay.NIGHT:
                vis = min(7, vis + 2)
        if near_shelter:
            temp_c += 4.0
        envs_state[aid] = {
            **base_env.to_dict(),
            "temperature_c": round(temp_c, 1),
            "vision_radius": vis,
        }

    return {
        "agents_state": agents_state,
        "envs_state": envs_state,
        "trails": trails,
        "last_info": last_info,
        "crops": cur_crops,
        "structures": cur_structures,
        "ground_items": cur_ground_items,
        "depleted_bushes": needed_depleted_bushes,
        "depleted_resources": needed_depleted_resources,
        "world_time_s": world_time_s,
    }


class ReplayCache:
    """Keyframe cache so multi-day replays scrub and play in O(step) instead of O(N) per frame."""

    def __init__(
        self,
        world: WorldState,
        init_agents: list[dict[str, Any]],
        events: list[dict[str, Any]],
        *,
        model: str = "unknown",
        keyframe_every: int = 100,
        max_trail_points: int = MAX_TRAIL_POINTS,
    ) -> None:
        self.world = world
        self.init_agents = init_agents
        self.events = events
        self.model = model
        self.keyframe_every = max(10, int(keyframe_every))
        self.max_trail_points = max(10, int(max_trail_points))
        self._agent_order = [a["agent_id"] for a in init_agents]
        self._frames: dict[int, dict[str, Any]] = {}
        self._last_idx = -1
        self._last_state: dict[str, Any] | None = None

    def _clone(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            "agents_state": {k: dict(v) for k, v in state["agents_state"].items()},
            "envs_state": {k: dict(v) for k, v in state["envs_state"].items()},
            "trails": {k: list(v) for k, v in state["trails"].items()},
            "last_info": {k: dict(v) for k, v in state["last_info"].items()},
            "crops": list(state["crops"]),
            "structures": list(state["structures"]),
            "ground_items": list(state["ground_items"]),
            "depleted_bushes": set(state["depleted_bushes"]),
            "depleted_resources": set(state["depleted_resources"]),
            "world_time_s": state["world_time_s"],
        }

    def _advance_one(self, state: dict[str, Any], ev: dict[str, Any]) -> None:
        res = ev.get("result") or {}
        dec = ev.get("decision") or {}
        aid = ev.get("agent_id") or res.get("agent_id") or self._agent_order[0]
        state["world_time_s"] = float(res.get("world_time_s", ev.get("world_time_s", state["world_time_s"])))
        if aid in state["agents_state"] and "agent_after" in res:
            after = res["agent_after"]
            state["agents_state"][aid] = after
            tr = state["trails"][aid]
            tr.append((after["x"], after["y"]))
            if len(tr) > self.max_trail_points:
                del tr[: len(tr) - self.max_trail_points]
            state["last_info"][aid] = {
                "action": dec.get("action", res.get("action", "")),
                "outcome": res.get("outcome", ""),
                "reasoning": dec.get("reasoning", ""),
                "say": dec.get("say", res.get("say", "")),
                "plan": dec.get("plan", ""),
                "latency": dec.get("latency_ms"),
                "model": dec.get("model", self.model),
            }
        for pd in res.get("passive_deaths") or []:
            pid = pd.get("agent_id")
            if pid in state["agents_state"]:
                state["agents_state"][pid] = {**state["agents_state"][pid], "alive": False}
                state["last_info"][pid] = {**state["last_info"][pid], "outcome": f"died_of_{pd.get('cause', 'unknown')}"}
        state["crops"] = res.get("crops", state["crops"])
        state["structures"] = res.get("structures", state["structures"])
        state["ground_items"] = res.get("ground_items", state["ground_items"])
        d = res.get("depleted_bush")
        if d is not None:
            state["depleted_bushes"].add((int(d[0]), int(d[1])))
        for rg in res.get("regrown_bushes", []):
            state["depleted_bushes"].discard((int(rg[0]), int(rg[1])))
        for dr in res.get("depleted_resources", []):
            state["depleted_resources"].add((int(dr[0]), int(dr[1])))

    def _refresh_envs(self, state: dict[str, Any]) -> None:
        wt = state["world_time_s"]
        structs = state["structures"]
        for aid in self._agent_order:
            ag = state["agents_state"][aid]
            ax, ay = int(ag["x"]), int(ag["y"])
            elev = self.world.tile_at(ax, ay).elevation if self.world.in_bounds(ax, ay) else 0.5
            base_env = compute_environment(wt, self.world.config.seed, tile_elevation=elev, base_vision=7)
            temp_c = base_env.temperature_c
            vis = base_env.vision_radius
            near_fire = any(s.get("kind") == "campfire" and (s["x"] - ax) ** 2 + (s["y"] - ay) ** 2 <= 9 for s in structs)
            near_shelter = any(
                s.get("kind") == "shelter" and abs(s["x"] - ax) <= 1 and abs(s["y"] - ay) <= 1 for s in structs
            )
            if near_fire:
                temp_c += 12.0
                if base_env.time_of_day is TimeOfDay.NIGHT:
                    vis = min(7, vis + 2)
            if near_shelter:
                temp_c += 4.0
            state["envs_state"][aid] = {**base_env.to_dict(), "temperature_c": round(temp_c, 1), "vision_radius": vis}

    def state_at(self, idx: int) -> dict[str, Any]:
        target = max(0, min(len(self.events), int(idx)))
        if target == self._last_idx and self._last_state is not None:
            return self._last_state
        if self._last_state is not None and 0 <= self._last_idx < target:
            st = self._last_state
            start = self._last_idx
        else:
            kf = (target // self.keyframe_every) * self.keyframe_every
            if kf in self._frames:
                st = self._clone(self._frames[kf])
                start = kf
            else:
                st = reconstruct_replay_state(self.world, self.init_agents, self.events, 0, model=self.model)
                self._frames[0] = self._clone(st)
                start = 0
        for i in range(start, target):
            self._advance_one(st, self.events[i])
            if (i + 1) % self.keyframe_every == 0 and (i + 1) not in self._frames:
                self._frames[i + 1] = self._clone(st)
        self._refresh_envs(st)
        self._last_idx = target
        self._last_state = st
        return st


def _draw_crops_and_structures(
    screen: Any,
    crops: list[dict[str, Any]],
    structures: list[dict[str, Any]],
    cam_x: float,
    cam_y: float,
    zoom: float,
    now_ms: int,
) -> None:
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
            dur_pct = st.get("durability_pct")
            if dur_pct is not None and dur_pct < 99.0:
                bw = w
                pygame.draw.rect(screen, (36, 40, 36), (sx - bw // 2, sy - h // 2 - int(15 * zoom), bw, 3))
                pygame.draw.rect(screen, (226, 178, 86), (sx - bw // 2, sy - h // 2 - int(15 * zoom), max(2, int(bw * dur_pct / 100.0)), 3))
        elif kind == "campfire":
            glow_r = max(12, int(3.0 * TILE_SIZE * zoom))
            flicker = int(8 * math.sin(now_ms * 0.012 + st["x"]))
            alpha = max(16, min(60, (34 + flicker) // 4 * 4))
            glow_surf = _get_circle_surface(glow_r, (255, 168, 68, alpha), (255, 198, 96, 54), 1)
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
        elif kind == "windbreak":
            w = max(10, int(28 * zoom))
            h = max(10, int(22 * zoom))
            pygame.draw.rect(screen, (112, 82, 50), (sx - w // 2, sy - h // 2, w, h), border_radius=max(2, int(3 * zoom)))
            pygame.draw.rect(screen, (72, 50, 30), (sx - w // 2, sy - h // 2, w, h), max(1, int(1.5 * zoom)), border_radius=max(2, int(3 * zoom)))
            for off in (-6, 0, 6):
                pygame.draw.line(screen, (142, 108, 66), (sx + int(off * zoom), sy - h // 2 + 2), (sx + int(off * zoom), sy + h // 2 - 2), 1)
            dur_pct = st.get("durability_pct")
            if dur_pct is not None and dur_pct < 99.0:
                pygame.draw.rect(screen, (36, 40, 36), (sx - w // 2, sy - h // 2 - 5, w, 3))
                pygame.draw.rect(screen, (226, 178, 86), (sx - w // 2, sy - h // 2 - 5, max(2, int(w * dur_pct / 100.0)), 3))
        elif kind == "cache_pit":
            r = max(6, int(11 * zoom))
            pygame.draw.circle(screen, (124, 128, 118), (sx, sy), r)
            pygame.draw.circle(screen, (48, 38, 28), (sx, sy), max(3, int(7 * zoom)))
            if st.get("storage"):
                pygame.draw.circle(screen, (232, 198, 104), (sx, sy), max(2, int(3 * zoom)))
        elif kind == "marker":
            s_r = max(3, int(6 * zoom))
            pygame.draw.circle(screen, (138, 144, 134), (sx, sy + int(3 * zoom)), s_r)
            pygame.draw.line(screen, (118, 86, 54), (sx, sy + int(2 * zoom)), (sx, sy - int(11 * zoom)), max(2, int(3 * zoom)))
            pygame.draw.rect(screen, (196, 168, 124), (sx - int(4 * zoom), sy - int(12 * zoom), max(4, int(12 * zoom)), max(3, int(6 * zoom))), border_radius=1)


def _draw_atmosphere_overlay(screen: Any, env: dict[str, Any], now_ms: int) -> None:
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
        screen.blit(_get_tint_surface(sw, sh, tint), (0, 0))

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
    import pygame

    mw, mh = mini_surf.get_size()
    ww, wh = world_surf.get_size()
    sw, sh = screen.get_size()
    mx0 = sw - mw - 16
    my0 = 16

    frame = _get_panel_surface(mw + 8, mh + 8, (14, 20, 17, 220), (255, 255, 255, 45), 1, 6)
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
        ring_surf = _get_circle_surface(vr, (255, 245, 200, 18), (255, 245, 200, 82), 1)
        screen.blit(ring_surf, (ax - vr - 2, ay - vr - 2))

    r = max(5, int((8.5 if focused else 7.5) * zoom))
    if thinking_sec is not None:
        pulse = (math.sin(thinking_sec * 5.0) + 1.0) * 0.5
        pr = int(r + 5 + pulse * 9)
        alpha = max(60, min(200, int(180 - pulse * 100) // 10 * 10))
        p_surf = _get_ring_surface(pr, color, alpha, 2)
        screen.blit(p_surf, (ax - pr - 2, ay - int(r * 0.35) - pr - 2))

    inv_dict = agent.get("inventory") or {}
    if isinstance(inv_dict, dict) and inv_dict.get("torch", 0) > 0:
        tg_r = max(12, int(1.6 * TILE_SIZE * zoom))
        screen.blit(_get_circle_surface(tg_r, (255, 196, 88, 36), (255, 224, 128, 64), 1), (ax - tg_r - 2, ay - tg_r - 2))

    body_col = color if agent.get("alive", True) else (120, 124, 122)
    pygame.draw.ellipse(screen, (0, 0, 0, 120), (ax - r, ay + int(r * 0.4), r * 2, max(4, int(r * 0.9))))
    pygame.draw.circle(screen, body_col, (ax, ay - int(r * 0.35)), r)
    border_col = (255, 246, 196) if focused else (255, 255, 255)
    pygame.draw.circle(screen, border_col, (ax, ay - int(r * 0.35)), r, 2)

    label = font.render(str(agent.get("name", "Agent")), True, (242, 248, 244))
    bg = _get_panel_surface(
        label.get_width() + 10,
        18,
        (14, 20, 17, 220),
        (*color, 180) if focused else (0, 0, 0, 0),
        1,
        4,
    )
    label_y = ay - r - 24
    screen.blit(bg, (ax - bg.get_width() // 2, label_y))
    screen.blit(label, (ax - label.get_width() // 2, label_y + 2))

    clean_speech = " ".join(speech.split()).strip()
    if clean_speech:
        snippet = clean_speech if len(clean_speech) <= 44 else clean_speech[:41] + "..."
        sp_surf = font.render(f'"{snippet}"', True, (24, 30, 26))
        sp_bg = _get_panel_surface(sp_surf.get_width() + 14, 22, (246, 248, 240, 236), (*color, 210), 1, 6)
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
        bg = _get_panel_surface(
            w,
            24,
            (20, 30, 24, 226) if aid == focused_id else (14, 20, 17, 204),
            (*col, 230) if aid == focused_id else (255, 255, 255, 36),
            2 if aid == focused_id else 1,
            6,
        )
        screen.blit(bg, (x, y))
        pygame.draw.circle(screen, col if alive else (110, 114, 112), (x + 11, y + 12), 4)
        screen.blit(surf, (x + 20, y + 4))
        rects[aid] = pygame.Rect(x, y, w, 24)
        x += w + 8
    return rects


def _create_window() -> Any:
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
    import pygame

    if not feed:
        return
    visible = feed[-7:]
    box_w = 500
    box_h = 26 + len(visible) * 18
    panel = _get_panel_surface(box_w, box_h, (14, 20, 17, 218), (255, 255, 255, 36), 1, 8)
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
    plan: str = "",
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
    inv = agent.get("inventory")
    if isinstance(inv, dict) and inv:
        inv_str = " ".join(f"{k}:{v}" for k, v in sorted(inv.items()))
    else:
        inv_str = f"wood:{agent.get('wood', 0)} stone:{agent.get('stone', 0)} seeds:{agent.get('seeds', 0)}"
    body_lines = [
        f"model: {model}   pos: ({agent['x']}, {agent['y']})   cap:{agent.get('max_carry', 24)}",
        *_wrap_text(f"inv: {inv_str}", max_chars=60)[:2],
        f"action: {clean_action}" + (f"   ({latency_ms:.0f} ms)" if latency_ms is not None else ""),
    ]
    if clean_say:
        body_lines.extend(_wrap_text(f'say: "{clean_say}"', max_chars=60)[:2])
    clean_plan = " ".join(str(plan).split())
    if clean_plan:
        body_lines.extend(_wrap_text(f"plan: {clean_plan}", max_chars=60)[:1])
    body_lines.extend(_wrap_text(f"outcome: {clean_outcome}", max_chars=60)[:2])
    if clean_mem:
        body_lines.extend(_wrap_text(f"memory: {clean_mem}", max_chars=60)[:2])
    body_lines.extend(_wrap_text(f"thought: {clean_reasoning}", max_chars=60)[:3])

    box_w = 576
    bar_row_h = 26
    box_h = 18 + 20 + bar_row_h + len(body_lines) * 18
    panel = _get_panel_surface(box_w, box_h, (14, 20, 17, 228), (*accent, 140), 1, 8)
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
        hud_bg = _get_panel_surface(hud_surf.get_width() + 20, 30, (14, 20, 17, 215), (255, 255, 255, 32), 1, 8)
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
        ins_bg = _get_panel_surface(340, box_h, (14, 20, 17, 215), (255, 255, 255, 32), 1, 8)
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
    policies: dict[str, Any] | GeminiPolicy,
    *,
    max_actions: int = 100,
    max_budget_usd: float = 0.0,
    retry_wait_s: float = 60.0,
    log_path: Path,
    experiment_config: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    include_full_world: bool = False,
) -> None:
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
    cur_ground_items: list[dict[str, Any]] = []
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
    next_retry_ms: int | None = None
    retry_banner: str | None = None
    think_start_ms = pygame.time.get_ticks()
    status_line = "LIVE"

    def can_continue() -> bool:
        if paused or not engine.any_alive():
            return False
        if max_budget_usd > 0.0 and logger.total_cost_usd >= max_budget_usd:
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
        nonlocal active_gen, cur_interrupt, is_thinking, has_error, next_retry_ms, retry_banner, think_start_ms, thinking_aid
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
        next_retry_ms = None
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
            except Exception as exc:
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
            next_retry_ms = None
            last_info[thinking_aid]["outcome"] = f"selected {new_model} — press [R] or click Retry"
        elif is_thinking and thinking_aid is not None and can_continue():
            start_request_for(thinking_aid)
        else:
            last_info[focused_id]["outcome"] = f"switched -> {new_model}"

    with TrajectoryLogger(log_path, include_full_world=include_full_world) as logger:
        logger.write_header(
            engine.world,
            [engine.get_agent(aid) for aid in agent_order],
            first_policy.model,
            experiment_config=experiment_config,
            system_prompt=system_prompt,
        )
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
                        direction=decision.dir,
                        say=decision.say,
                        target=decision.target,
                        item=decision.item,
                        structure=decision.structure,
                        note=decision.note,
                        memory=decision.memory,
                    )
                    actions_done += 1
                    policy_map[aid].commit_turn(obs, decision, result.outcome)
                    logger.write_step(obs, decision, result)

                    agents_state[aid] = result.agent_after
                    for other_aid in agent_order:
                        agents_state[other_aid] = engine.get_agent(other_aid).to_dict()
                        envs_state[other_aid] = engine.current_environment(other_aid).to_dict()
                    cur_crops = result.crops
                    cur_structures = result.structures
                    cur_ground_items = result.ground_items
                    last_info[aid] = {
                        "action": f"{decision.action}({decision.dir})" if decision.dir else decision.action,
                        "outcome": result.outcome,
                        "reasoning": decision.reasoning,
                        "say": decision.say,
                        "plan": decision.plan,
                        "latency": decision.latency_ms,
                    }
                    trails[aid].append((result.agent_after["x"], result.agent_after["y"]))
                    if len(trails[aid]) > MAX_TRAIL_POINTS:
                        del trails[aid][: len(trails[aid]) - MAX_TRAIL_POINTS]
                    a_col = _agent_color(agent_order.index(aid))
                    a_name = result.agent_after["name"]
                    if decision.say:
                        event_feed.append((a_col, f'{a_name}: "{decision.say}"'))
                    if result.success and decision.action in (
                        "give",
                        "drop",
                        "craft",
                        "use",
                        "build",
                        "build_shelter",
                        "build_fire",
                        "dismantle",
                        "repair",
                        "plant",
                        "stash",
                        "take",
                    ):
                        event_feed.append((a_col, f"{a_name} {result.outcome.replace('_', ' ')}"))
                    elif not result.agent_after.get("alive", True):
                        event_feed.append(((235, 96, 86), f"{a_name} died ({result.outcome})"))
                    for pd in result.passive_deaths:
                        event_feed.append(((235, 96, 86), f"{pd['name']} died ({pd['cause']})"))
                    if len(event_feed) > 40:
                        event_feed = event_feed[-40:]

                    bush_dirty = False
                    if result.depleted_bush is not None:
                        _set_bush_berries(world_surf, result.depleted_bush[0], result.depleted_bush[1], has_berries=False)
                        bush_dirty = True
                    for rx_d, ry_d in result.depleted_resources:
                        _set_resource_depleted(world_surf, engine.world, rx_d, ry_d)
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
                        if not engine.any_alive():
                            status_line = "ALL DECEASED"
                        elif max_budget_usd > 0.0 and logger.total_cost_usd >= max_budget_usd:
                            logger.set_status("budget_cap_reached")
                            status_line = f"BUDGET CAP (${max_budget_usd:.4f})"
                        else:
                            status_line = f"DONE ({log_path.name})"
                elif msg["type"] == "error":
                    is_thinking = False
                    has_error = True
                    if retry_wait_s > 0.0 and not paused:
                        next_retry_ms = pygame.time.get_ticks() + int(retry_wait_s * 1000)
                        retry_banner = f"PAUSED (TIME FROZEN) — RETRY IN {retry_wait_s:.0f}s"
                        status_line = f"PAUSED — RETRY IN {retry_wait_s:.0f}s"
                        last_info[aid]["reasoning"] = "Sim clock frozen. Will auto-retry (or update .env key / press [R] now / [P] hold / [M] model)."
                    else:
                        next_retry_ms = None
                        retry_banner = None
                        status_line = "PAUSED (API ERROR)"
                        last_info[aid]["reasoning"] = "Pick a model with [M], then press [R] or click Retry."
                    last_info[aid]["outcome"] = msg["error"]

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_p:
                        paused = not paused
                        if paused:
                            next_retry_ms = None
                            retry_banner = None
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
                            next_retry_ms = None
                            retry_banner = None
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
            if has_error and next_retry_ms is not None and not paused:
                rem_s = (next_retry_ms - now_ms) / 1000.0
                if rem_s <= 0.0:
                    next_retry_ms = None
                    retry_aid = thinking_aid or pick_next_alive_agent()
                    if retry_aid is not None:
                        reload_fn = getattr(policy_map[retry_aid], "reload_api_key", None)
                        if callable(reload_fn):
                            reload_fn()
                        start_request_for(retry_aid)
                else:
                    retry_banner = f"PAUSED (TIME FROZEN) — RETRY IN {rem_s:.0f}s ([R]=now)"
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
            _draw_ground_items(screen, cur_ground_items, cam_x, cam_y, zoom)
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
            h_bg = _get_panel_surface(h_w, 28, (14, 20, 17, 210), (255, 255, 255, 32), 1, 8)
            screen.blit(h_bg, (14, 14))
            screen.blit(h_surf, (23, 20))

            m_label = f"[M] Model: {policy_map[focused_id].model} ▾"
            m_surf = font.render(m_label, True, (144, 226, 162))
            m_w = m_surf.get_width() + 18
            m_x = 14 + h_w + 8
            m_bg = _get_panel_surface(m_w, 28, (18, 32, 24, 224), (130, 210, 148, 150), 1, 8)
            screen.blit(m_bg, (m_x, 14))
            screen.blit(m_surf, (m_x + 9, 20))
            model_btn_rect = pygame.Rect(m_x, 14, m_w, 28)

            p_label = "[P] Resume" if paused else "[P] Pause"
            p_surf = font.render(p_label, True, (242, 210, 128) if paused else (210, 224, 216))
            p_w = p_surf.get_width() + 16
            p_x = m_x + m_w + 8
            p_bg = _get_panel_surface(
                p_w,
                28,
                (46, 36, 18, 226) if paused else (14, 20, 17, 210),
                (242, 192, 92, 180) if paused else (255, 255, 255, 36),
                1,
                8,
            )
            screen.blit(p_bg, (p_x, 14))
            screen.blit(p_surf, (p_x + 8, 20))
            pause_btn_rect = pygame.Rect(p_x, 14, p_w, 28)

            if has_error:
                r_surf = font.render("[R] Retry", True, (255, 226, 146))
                r_w = r_surf.get_width() + 18
                r_x = p_x + p_w + 8
                r_bg = _get_panel_surface(r_w, 28, (48, 34, 18, 232), (242, 192, 92, 190), 1, 8)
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
                plan=f_info.get("plan", ""),
                latency_ms=f_info["latency"],
                accent=_agent_color(f_idx),
            )

            pygame.display.flip()
            clock.tick(60)

        if (
            engine.any_alive()
            and (max_actions <= 0 or actions_done < max_actions)
            and not (max_budget_usd > 0.0 and logger.total_cost_usd >= max_budget_usd)
        ):
            logger.set_status("stopped_early")

    stop_event.set()
    if cur_interrupt is not None:
        cur_interrupt.set()
    pygame.quit()


def launch_replay_window(log_path: Path) -> None:
    import pygame

    header, events, footer = load_trajectory_full(log_path)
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

    pygame.init()
    status_tag = f" · {footer.get('status')}" if footer else ""
    pygame.display.set_caption(f"city_eval — Replay {log_path.name} ({model}{status_tag})")
    screen = _create_window()
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)

    base_world_surf = render_world_surface(world, show_grid=False)
    world_surf = base_world_surf.copy()
    mini_surf = _build_minimap(world_surf)
    applied_depleted_bushes: set[tuple[int, int]] = set()
    applied_depleted_resources: set[tuple[int, int]] = set()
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
    replay_cache = ReplayCache(world, init_agents, events, model=model)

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
                elif event.key == pygame.K_LEFTBRACKET:
                    step_interval_ms = min(2000, int(step_interval_ms * 1.4))
                elif event.key == pygame.K_RIGHTBRACKET:
                    step_interval_ms = max(80, int(step_interval_ms * 0.7))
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

        keys = pygame.key.get_pressed()
        if keys[pygame.K_w]:
            follow_agent = False
            cam_y += 14.0
        if keys[pygame.K_s]:
            follow_agent = False
            cam_y -= 14.0
        if keys[pygame.K_a]:
            follow_agent = False
            cam_x += 14.0
        if keys[pygame.K_d]:
            follow_agent = False
            cam_x -= 14.0

        now = pygame.time.get_ticks()
        if playing and idx < len(events) and now - last_step_ms >= step_interval_ms:
            idx += 1
            last_step_ms = now

        state = replay_cache.state_at(idx)
        agents_state = state["agents_state"]
        envs_state = state["envs_state"]
        trails = state["trails"]
        last_info = state["last_info"]
        cur_crops = state["crops"]
        cur_structures = state["structures"]
        cur_ground_items = state["ground_items"]
        needed_bushes = state["depleted_bushes"]
        needed_res = state["depleted_resources"]

        if needed_bushes != applied_depleted_bushes or needed_res != applied_depleted_resources:
            world_surf = base_world_surf.copy()
            for bx, by in needed_bushes:
                _set_bush_berries(world_surf, bx, by, has_berries=False)
            for rx_d, ry_d in needed_res:
                _set_resource_depleted(world_surf, world, rx_d, ry_d)
            mini_surf = _build_minimap(world_surf)
            applied_depleted_bushes = set(needed_bushes)
            applied_depleted_resources = set(needed_res)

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
        _draw_ground_items(screen, cur_ground_items, cam_x, cam_y, zoom)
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
        status_str = (
            f"{'PLAYING' if playing else 'PAUSED'} {idx}/{len(events)} ({step_interval_ms}ms) [Space/←/→/[/]]"
        )
        _draw_agent_panel(
            screen,
            font,
            cur_agent,
            cur_env,
            model=f_info["model"],
            status_line=status_str,
            action=f_info["action"],
            outcome=f_info["outcome"],
            reasoning=f_info["reasoning"],
            say=f_info["say"],
            plan=f_info.get("plan", ""),
            latency_ms=f_info["latency"],
            accent=_agent_color(f_idx),
        )

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
