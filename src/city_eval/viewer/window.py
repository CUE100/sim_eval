"""Native 2.5D desktop window viewer powered by pygame-ce (scaled maps, minimap, live run & replay)."""

from __future__ import annotations

import math
import queue
import random
import threading
from pathlib import Path
from typing import Any

from city_eval.sim.agent import AgentState, SimulationEngine
from city_eval.sim.gemini_policy import GeminiPolicy
from city_eval.sim.logger import TrajectoryLogger, load_trajectory
from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState

TILE_SIZE = 32
PAD_TOP = 28

TERRAIN_COLORS: dict[TerrainType, list[tuple[int, int, int]]] = {
    TerrainType.DEEP_WATER: [(28, 90, 119), (25, 83, 110), (31, 96, 126), (27, 87, 115)],
    TerrainType.SHALLOW_WATER: [(53, 140, 163), (57, 146, 170), (49, 134, 157), (61, 151, 175)],
    TerrainType.SHORE: [(203, 189, 152), (197, 183, 145), (208, 194, 158), (194, 180, 142)],
    TerrainType.GRASS: [(102, 155, 80), (97, 149, 75), (107, 160, 85), (94, 145, 72)],
    TerrainType.FIELD: [(152, 176, 83), (158, 182, 88), (146, 170, 78), (162, 186, 93)],
    TerrainType.DIRT_PATH: [(102, 155, 80), (97, 149, 75), (107, 160, 85), (94, 145, 72)],
    TerrainType.ROCKY_GROUND: [(129, 135, 123), (122, 128, 116), (135, 141, 129), (118, 124, 112)],
}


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
    agent: dict[str, Any] | None = None,
    trail: list[tuple[int, int]] | None = None,
) -> Any:
    """Draw top-right minimap with camera viewport box and return its screen Rect."""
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

    if trail and len(trail) >= 2:
        pts = [(int(mx0 + (tx + 0.5) * TILE_SIZE * sx), int(my0 + (PAD_TOP + (ty + 0.5) * TILE_SIZE) * sy)) for tx, ty in trail]
        pygame.draw.lines(screen, (255, 226, 128), False, pts, 2)

    if agent is not None:
        ax = int(mx0 + (agent["x"] + 0.5) * TILE_SIZE * sx)
        ay = int(my0 + (PAD_TOP + (agent["y"] + 0.5) * TILE_SIZE) * sy)
        pygame.draw.circle(screen, (235, 92, 68), (ax, ay), 4)
        pygame.draw.circle(screen, (255, 255, 255), (ax, ay), 4, 1)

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


def _action_badge(action: str, outcome: str) -> tuple[str, tuple[int, int, int]] | None:
    if action == "drink_water" and "drank_water" in outcome:
        return ("+35 Hydration", (94, 204, 244))
    if action == "gather_berries" and "gathered_" in outcome:
        return ("+2 Berries", (242, 108, 120))
    if action == "eat_berries" and "ate_berry" in outcome:
        return ("+25 Energy", (126, 226, 138))
    if action == "rest" and "rested" in outcome:
        return ("+12 Energy", (238, 202, 112))
    if action == "write_note" and "note_saved" in outcome:
        return ("Note Saved", (176, 198, 246))
    if action == "strike" and "struck_" in outcome:
        return ("Harvested", (238, 186, 102))
    if action == "attach" and "attached_" in outcome:
        return ("Bound Object", (136, 232, 178))
    if action == "drop" and "floating" in outcome:
        return ("Floating", (102, 224, 242))
    return None


def _deplete_bush_on_surface(world_surf: Any, bx: int, by: int) -> None:
    cx = bx * TILE_SIZE + TILE_SIZE // 2
    cy = PAD_TOP + by * TILE_SIZE + TILE_SIZE // 2
    _draw_bush(world_surf, cx, cy, has_berries=False)


def _clear_tile_on_surface(world_surf: Any, world: WorldState, tx: int, ty: int) -> None:
    """Redraw the underlying ground terrain after a tree, boulder, log, or bush is cleared."""
    import pygame

    if not world.in_bounds(tx, ty):
        return
    tile = world.tile_at(tx, ty)
    px = tx * TILE_SIZE
    py = PAD_TOP + ty * TILE_SIZE
    base = TERRAIN_COLORS[tile.terrain][tile.variant % 4]
    if not _is_water(tile):
        delta = (tile.elevation - 0.52) * 28.0
        base = _clamp_color(base[0] + delta, base[1] + delta * 0.95, base[2] + delta * 0.7)
    pygame.draw.rect(world_surf, base, (px, py, TILE_SIZE, TILE_SIZE))
    if tile.terrain is TerrainType.DIRT_PATH:
        _draw_dirt_path(world_surf, world, tx, ty, px, py)


def _draw_world_objects(
    screen: Any,
    world_objects: list[dict[str, Any]],
    cam_x: float,
    cam_y: float,
    zoom: float,
) -> None:
    """Render raw materials and bound composite physical objects on land or floating on water."""
    import pygame

    for obj in world_objects:
        ox = obj.get("x")
        oy = obj.get("y")
        if ox is None or oy is None:
            continue
        cx = int(cam_x + (ox + 0.5) * TILE_SIZE * zoom)
        cy = int(cam_y + (PAD_TOP + (oy + 0.5) * TILE_SIZE) * zoom)
        parts: list[str] = list(obj.get("parts", []))
        s = max(0.45, zoom)

        if len(parts) > 1:
            w = int(22 * s)
            h = int(16 * s)
            can_carry_agent = float(obj.get("net_lift", 0.0)) >= 50.0
            if can_carry_agent:
                pygame.draw.ellipse(screen, (118, 230, 246), (cx - w // 2 - 3, cy - h // 2 - 3, w + 6, h + 6), 2)
            for row in range(3):
                ry = cy - h // 2 + int(row * (h / 3))
                pygame.draw.rect(screen, (124, 86, 52), (cx - w // 2, ry, w, max(3, int(5 * s))), border_radius=2)
                pygame.draw.rect(screen, (162, 118, 74), (cx - w // 2, ry, w, max(1, int(2 * s))))
            pygame.draw.line(screen, (76, 152, 74), (cx - w // 4, cy - h // 2), (cx - w // 4, cy + h // 2), max(1, int(2 * s)))
            pygame.draw.line(screen, (76, 152, 74), (cx + w // 4, cy - h // 2), (cx + w // 4, cy + h // 2), max(1, int(2 * s)))
        elif parts == ["wood_log"]:
            w, h = int(18 * s), max(4, int(7 * s))
            pygame.draw.rect(screen, (112, 76, 44), (cx - w // 2, cy - h // 2, w, h), border_radius=2)
            pygame.draw.rect(screen, (152, 108, 68), (cx - w // 2, cy - h // 2, w, max(1, h // 3)))
        elif parts == ["stone"]:
            r = max(3, int(6 * s))
            pygame.draw.circle(screen, (128, 134, 126), (cx, cy), r)
            pygame.draw.circle(screen, (168, 174, 165), (cx - max(1, r // 3), cy - max(1, r // 3)), max(2, r // 2))
        elif parts == ["vine"]:
            r = max(3, int(5 * s))
            pygame.draw.circle(screen, (78, 156, 74), (cx, cy), r, max(1, int(2 * s)))
        else:
            pygame.draw.line(screen, (134, 96, 58), (cx - int(7 * s), cy + int(3 * s)), (cx + int(7 * s), cy - int(3 * s)), max(2, int(2.5 * s)))


def _draw_notes_panel(screen: Any, font: Any, notes: list[str], *, visible: bool) -> None:
    """Draw a live, toggleable ([N]) panel displaying the agent's self-written text notes."""
    import pygame

    if not visible:
        return

    box_w = 356
    wrapped_lines: list[tuple[str, tuple[int, int, int]]] = []
    if not notes:
        wrapped_lines.append(("No notes written yet.", (154, 170, 160)))
    else:
        for note in notes[-10:]:
            for idx, ln in enumerate(_wrap_text(note, max_chars=42)[:3]):
                col = (224, 236, 228) if idx == 0 else (182, 198, 188)
                wrapped_lines.append((ln, col))
    wrapped_lines = wrapped_lines[-14:]

    box_h = 36 + len(wrapped_lines) * 18 + 8
    panel = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    panel.fill((14, 20, 17, 218))
    pygame.draw.rect(panel, (156, 188, 238, 110), panel.get_rect(), 1, border_radius=8)
    x0, y0 = 14, 52
    screen.blit(panel, (x0, y0))
    screen.blit(font.render(f"Agent Notes ({len(notes)})  [N] hide", True, (176, 206, 248)), (x0 + 12, y0 + 9))
    for i, (ln, col) in enumerate(wrapped_lines):
        screen.blit(font.render(ln, True, col), (x0 + 12, y0 + 32 + i * 18))


def _draw_agent_overlay(
    screen: Any,
    font: Any,
    agent: dict[str, Any],
    trail: list[tuple[int, int]],
    cam_x: float,
    cam_y: float,
    zoom: float,
    *,
    render_x: float | None = None,
    render_y: float | None = None,
    thinking_sec: float | None = None,
    event_badge: tuple[str, tuple[int, int, int]] | None = None,
    badge_alpha: int = 255,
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
        pygame.draw.lines(screen, (255, 226, 128), False, pts, max(2, int(2.5 * zoom)))

    ax = int(cam_x + (rx + 0.5) * TILE_SIZE * zoom)
    ay = int(cam_y + (PAD_TOP + (ry + 0.5) * TILE_SIZE) * zoom)

    vr = int(agent.get("vision_radius", 7) * TILE_SIZE * zoom)
    ring_surf = pygame.Surface((vr * 2 + 4, vr * 2 + 4), pygame.SRCALPHA)
    pygame.draw.circle(ring_surf, (255, 245, 200, 26), (vr + 2, vr + 2), vr)
    pygame.draw.circle(ring_surf, (255, 245, 200, 95), (vr + 2, vr + 2), vr, 1)
    screen.blit(ring_surf, (ax - vr - 2, ay - vr - 2))

    r = max(5, int(8 * zoom))
    if thinking_sec is not None:
        pulse = (math.sin(thinking_sec * 5.0) + 1.0) * 0.5
        pr = int(r + 5 + pulse * 9)
        p_surf = pygame.Surface((pr * 2 + 4, pr * 2 + 4), pygame.SRCALPHA)
        alpha = int(170 - pulse * 100)
        pygame.draw.circle(p_surf, (130, 220, 156, alpha), (pr + 2, pr + 2), pr, 2)
        screen.blit(p_surf, (ax - pr - 2, ay - int(r * 0.35) - pr - 2))

    pygame.draw.ellipse(screen, (0, 0, 0, 120), (ax - r, ay + int(r * 0.4), r * 2, max(4, int(r * 0.9))))
    pygame.draw.circle(screen, (230, 96, 68), (ax, ay - int(r * 0.35)), r)
    pygame.draw.circle(screen, (255, 255, 255), (ax, ay - int(r * 0.35)), r, 2)

    label = font.render(str(agent.get("name", "Agent")), True, (242, 248, 244))
    bg = pygame.Surface((label.get_width() + 10, 18), pygame.SRCALPHA)
    bg.fill((14, 20, 17, 215))
    screen.blit(bg, (ax - bg.get_width() // 2, ay - r - 24))
    screen.blit(label, (ax - label.get_width() // 2, ay - r - 22))

    if event_badge is not None and badge_alpha > 8:
        b_text, b_col = event_badge
        b_lbl = font.render(b_text, True, b_col)
        bw = b_lbl.get_width() + 14
        bh = 20
        pill = pygame.Surface((bw, bh), pygame.SRCALPHA)
        pill.fill((14, 22, 18, int(230 * (badge_alpha / 255.0))))
        pygame.draw.rect(pill, (*b_col, badge_alpha), pill.get_rect(), 1, border_radius=6)
        b_lbl.set_alpha(badge_alpha)
        pill.blit(b_lbl, (7, 2))
        screen.blit(pill, (ax - bw // 2, ay - r - 48))


def _draw_agent_panel(
    screen: Any,
    font: Any,
    agent: dict[str, Any],
    *,
    tick: int,
    max_ticks: int,
    model: str,
    status_line: str,
    action: str,
    outcome: str,
    reasoning: str,
    latency_ms: float | None = None,
) -> None:
    import pygame

    clean_action = " ".join(str(action).split())
    clean_outcome = " ".join(str(outcome).split())
    clean_reasoning = " ".join(str(reasoning).split())

    tick_cap = "∞" if max_ticks <= 0 else str(max_ticks)
    inv_count = len(agent.get("inventory", []))
    header_line = f"model: {model}   tick: {tick}/{tick_cap}   {status_line}"
    body_lines = [f"pos: ({agent['x']}, {agent['y']})   inv: {inv_count}   action: {clean_action}"]
    body_lines.extend(_wrap_text(f"outcome: {clean_outcome}", max_chars=58)[:2])
    if latency_ms is not None:
        body_lines.append(f"latency: {latency_ms:.0f} ms")
    body_lines.extend(_wrap_text(f"thought: {clean_reasoning}", max_chars=58)[:3])

    box_w = 540
    bar_row_h = 26
    box_h = 18 + 20 + bar_row_h + len(body_lines) * 18
    panel = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    panel.fill((14, 20, 17, 224))
    pygame.draw.rect(panel, (130, 202, 142, 120), panel.get_rect(), 1, border_radius=8)
    x0 = screen.get_width() - box_w - 14
    y0 = screen.get_height() - box_h - 14
    screen.blit(panel, (x0, y0))

    screen.blit(font.render(header_line, True, (144, 220, 156)), (x0 + 12, y0 + 9))

    # Visual Energy & Hydration bars + berries counter
    energy = max(0.0, min(100.0, float(agent["energy"]))) / 100.0
    hydration = max(0.0, min(100.0, float(agent["hydration"]))) / 100.0
    e_col = (118, 214, 128) if energy >= 0.55 else (238, 188, 92) if energy >= 0.30 else (235, 96, 86)
    h_col = (84, 196, 238) if hydration >= 0.50 else (238, 188, 92) if hydration >= 0.25 else (235, 96, 86)

    by = y0 + 31
    screen.blit(font.render(f"E {agent['energy']:3.0f}", True, (226, 236, 228)), (x0 + 12, by))
    pygame.draw.rect(screen, (36, 48, 42), (x0 + 62, by + 3, 130, 10), border_radius=4)
    if energy > 0:
        pygame.draw.rect(screen, e_col, (x0 + 62, by + 3, max(4, int(130 * energy)), 10), border_radius=4)

    screen.blit(font.render(f"H {agent['hydration']:3.0f}", True, (226, 236, 228)), (x0 + 206, by))
    pygame.draw.rect(screen, (36, 48, 42), (x0 + 256, by + 3, 130, 10), border_radius=4)
    if hydration > 0:
        pygame.draw.rect(screen, h_col, (x0 + 256, by + 3, max(4, int(130 * hydration)), 10), border_radius=4)

    berries_val = int(agent["berries"])
    b_col = (242, 114, 124) if berries_val > 0 else (164, 178, 170)
    screen.blit(font.render(f"berries: {berries_val}", True, b_col), (x0 + 404, by))

    text_y0 = y0 + 31 + bar_row_h
    for i, line in enumerate(body_lines):
        col = (232, 240, 234) if i == 0 else (188, 204, 194)
        screen.blit(font.render(line, True, col), (x0 + 12, text_y0 + i * 18))


def launch_window(config: WorldConfig | None = None) -> None:
    """Open the native 2.5D desktop window directly backed by the Python world engine."""
    import pygame

    cfg = config or WorldConfig()
    world = generate_world(cfg)

    pygame.init()
    pygame.display.set_caption(f"city_eval — 2.5D Natural World ({cfg.width}x{cfg.height}, seed {cfg.seed})")
    screen = pygame.display.set_mode((1280, 820), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)

    show_grid = False
    world_surf = render_world_surface(world, show_grid=show_grid)
    mini_surf = _build_minimap(world_surf)

    def fit_camera() -> tuple[float, float, float]:
        sw, sh = screen.get_size()
        ww, wh = world_surf.get_size()
        z = max(0.22, min(1.35, min((sw - 64) / ww, (sh - 64) / wh)))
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
                    zoom = max(0.2, zoom * 0.87)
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
                next_zoom = max(0.2, min(2.6, zoom * factor))
                cam_x = mx - ((mx - cam_x) / zoom) * next_zoom
                cam_y = my - ((my - cam_y) / zoom) * next_zoom
                zoom = next_zoom

        keys = pygame.key.get_pressed()
        pan = 12.0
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
    policy: GeminiPolicy,
    *,
    steps: int,
    log_path: Path,
) -> None:
    """Run a live Gemini agent step-by-step asynchronously with instant non-blocking model switching."""
    import pygame

    updates: queue.Queue[dict[str, Any]] = queue.Queue()
    stop_event = threading.Event()
    active_gen = 0
    cur_interrupt: threading.Event | None = None

    pygame.init()
    cfg = engine.world.config
    pygame.display.set_caption(f"city_eval — Live Run ({policy.model}, {cfg.width}x{cfg.height}, seed {cfg.seed})")
    screen = pygame.display.set_mode((1280, 820), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)

    world_surf = render_world_surface(engine.world, show_grid=False)
    mini_surf = _build_minimap(world_surf)

    cur_agent = engine.agent.to_dict()
    render_x = float(cur_agent["x"])
    render_y = float(cur_agent["y"])
    zoom = 1.15
    follow_agent = True
    sw, sh = screen.get_size()
    cam_x = sw * 0.5 - (render_x + 0.5) * TILE_SIZE * zoom
    cam_y = sh * 0.5 - (PAD_TOP + (render_y + 0.5) * TILE_SIZE) * zoom

    dragging = False
    drag_start = (0, 0)
    cam_start = (cam_x, cam_y)
    mini_rect = pygame.Rect(0, 0, 0, 0)
    model_btn_rect = pygame.Rect(0, 0, 0, 0)
    retry_btn_rect = pygame.Rect(0, 0, 0, 0)

    trail: list[tuple[int, int]] = [(cur_agent["x"], cur_agent["y"])]
    cur_world_objects: list[dict[str, Any]] = [o.to_dict() for o in engine.world_objects]
    show_notes = True
    cur_tick = 0
    cur_action = "waiting..."
    cur_outcome = f"querying {policy.model}..."
    cur_reasoning = "Awaiting first live Gemini model decision..."
    cur_latency: float | None = None
    is_thinking = False
    has_error = False
    retry_banner: str | None = None
    think_start_ms = pygame.time.get_ticks()
    event_badge: tuple[str, tuple[int, int, int]] | None = None
    badge_start_ms = 0
    status_line = "LIVE"

    def has_more_ticks() -> bool:
        return steps <= 0 or cur_tick < steps

    def start_tick_request() -> None:
        nonlocal active_gen, cur_interrupt, is_thinking, has_error, retry_banner, think_start_ms, cur_outcome
        if not has_more_ticks() or stop_event.is_set():
            is_thinking = False
            return
        active_gen += 1
        my_gen = active_gen
        if cur_interrupt is not None:
            cur_interrupt.set()
        my_interrupt = threading.Event()
        cur_interrupt = my_interrupt

        obs = engine.build_observation()
        target_model = policy.model
        is_thinking = True
        has_error = False
        retry_banner = None
        think_start_ms = pygame.time.get_ticks()
        cur_outcome = f"querying {target_model}..."

        def _run_one() -> None:
            try:
                decision = policy.decide(
                    obs,
                    model_override=target_model,
                    on_attempt=lambda att, total, m: updates.put(
                        {"type": "attempt", "gen": my_gen, "attempt": att, "total": total, "model": m}
                    ),
                    on_retry=lambda att, total, code, delay: updates.put(
                        {
                            "type": "retry",
                            "gen": my_gen,
                            "status": f"RETRY {att}/{total} (HTTP {code}, {delay:.0f}s)",
                        }
                    ),
                    cancel_check=lambda: active_gen != my_gen or stop_event.is_set(),
                    interrupt_event=my_interrupt,
                )
            except Exception as exc:  # noqa: BLE001
                if active_gen == my_gen and not stop_event.is_set():
                    updates.put({"type": "error", "gen": my_gen, "error": str(exc)})
                return
            if active_gen == my_gen and not stop_event.is_set():
                updates.put({"type": "decision", "gen": my_gen, "obs": obs, "decision": decision})

        threading.Thread(target=_run_one, daemon=True).start()

    def switch_model(step: int = 1) -> None:
        nonlocal cur_outcome
        new_model = policy.cycle_model(step)
        pygame.display.set_caption(f"city_eval — Live Run ({new_model}, {cfg.width}x{cfg.height}, seed {cfg.seed})")
        if has_error:
            cur_outcome = f"selected {new_model} — press [R] or click Retry"
        elif is_thinking and has_more_ticks():
            start_tick_request()
        else:
            cur_outcome = f"switched -> {new_model}"

    with TrajectoryLogger(log_path) as logger:
        logger.write_header(engine.world, engine.agent, policy.model)
        start_tick_request()

        running = True
        while running:
            while True:
                try:
                    msg = updates.get_nowait()
                except queue.Empty:
                    break
                if msg.get("gen") != active_gen:
                    continue
                if msg["type"] == "attempt":
                    retry_banner = None
                    think_start_ms = pygame.time.get_ticks()
                    att = msg["attempt"]
                    cur_outcome = (
                        f"querying {msg['model']}..."
                        if att == 1
                        else f"retrying {msg['model']} (attempt {att}/{msg['total']})..."
                    )
                elif msg["type"] == "retry":
                    retry_banner = msg["status"]
                elif msg["type"] == "decision":
                    decision = msg["decision"]
                    obs = msg["obs"]
                    result = engine.step(decision.action, decision.action_args)
                    policy.commit_turn(obs, decision, result.outcome)
                    logger.write_step(obs, decision, result)

                    cur_tick = result.tick
                    cur_agent = result.agent_after
                    cur_world_objects = result.world_objects
                    cur_action = decision.action
                    cur_outcome = result.outcome
                    cur_reasoning = decision.reasoning
                    cur_latency = decision.latency_ms
                    trail.append((cur_agent["x"], cur_agent["y"]))
                    if result.depleted_bush is not None:
                        _deplete_bush_on_surface(world_surf, result.depleted_bush[0], result.depleted_bush[1])
                        mini_surf = _build_minimap(world_surf)
                    if result.cleared_tile is not None:
                        _clear_tile_on_surface(world_surf, engine.world, result.cleared_tile[0], result.cleared_tile[1])
                        mini_surf = _build_minimap(world_surf)
                    badge = _action_badge(cur_action, cur_outcome)
                    if badge is not None:
                        event_badge = badge
                        badge_start_ms = pygame.time.get_ticks()

                    retry_banner = None
                    has_error = False
                    if has_more_ticks():
                        start_tick_request()
                    else:
                        is_thinking = False
                        status_line = f"DONE ({log_path.name})"
                elif msg["type"] == "error":
                    is_thinking = False
                    retry_banner = None
                    has_error = True
                    status_line = "PAUSED (API ERROR)"
                    cur_outcome = msg["error"]
                    cur_reasoning = "Pick a model with [M], then press [R] or click Retry."

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r and has_error:
                        start_tick_request()
                    elif event.key == pygame.K_m:
                        mods = pygame.key.get_mods()
                        switch_model(-1 if (mods & pygame.KMOD_SHIFT) else 1)
                    elif event.key == pygame.K_f:
                        follow_agent = not follow_agent
                    elif event.key == pygame.K_n:
                        show_notes = not show_notes
                    elif event.key == pygame.K_SPACE:
                        follow_agent = False
                        sw, sh = screen.get_size()
                        ww, wh = world_surf.get_size()
                        zoom = max(0.22, min(1.35, min((sw - 64) / ww, (sh - 64) / wh)))
                        cam_x = (sw - ww * zoom) * 0.5
                        cam_y = (sh - wh * zoom) * 0.5
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if has_error and retry_btn_rect.collidepoint(event.pos):
                        start_tick_request()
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
                    next_zoom = max(0.2, min(2.6, zoom * factor))
                    cam_x = mx - ((mx - cam_x) / zoom) * next_zoom
                    cam_y = my - ((my - cam_y) / zoom) * next_zoom
                    zoom = next_zoom

            keys = pygame.key.get_pressed()
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                follow_agent = False
                cam_y += 12.0
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                follow_agent = False
                cam_y -= 12.0
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                follow_agent = False
                cam_x += 12.0
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                follow_agent = False
                cam_x -= 12.0

            render_x += (cur_agent["x"] - render_x) * 0.22
            render_y += (cur_agent["y"] - render_y) * 0.22

            if follow_agent:
                sw, sh = screen.get_size()
                target_x = sw * 0.5 - (render_x + 0.5) * TILE_SIZE * zoom
                target_y = sh * 0.5 - (PAD_TOP + (render_y + 0.5) * TILE_SIZE) * zoom
                cam_x += (target_x - cam_x) * 0.14
                cam_y += (target_y - cam_y) * 0.14

            now_ms = pygame.time.get_ticks()
            elapsed_think = (now_ms - think_start_ms) / 1000.0
            if retry_banner:
                live_status = retry_banner
            elif is_thinking:
                live_status = f"THINKING {elapsed_think:.1f}s"
            else:
                live_status = status_line

            badge_alpha = 0
            if event_badge is not None:
                age_s = (now_ms - badge_start_ms) / 1000.0
                if age_s < 1.8:
                    badge_alpha = 255
                elif age_s < 2.8:
                    badge_alpha = int(255 * (1.0 - (age_s - 1.8)))
                else:
                    event_badge = None

            screen.fill((18, 26, 22))
            _blit_viewport(screen, world_surf, cam_x, cam_y, zoom)
            _draw_world_objects(screen, cur_world_objects, cam_x, cam_y, zoom)
            _draw_agent_overlay(
                screen,
                font,
                cur_agent,
                trail,
                cam_x,
                cam_y,
                zoom,
                render_x=render_x,
                render_y=render_y,
                thinking_sec=elapsed_think if is_thinking else None,
                event_badge=event_badge,
                badge_alpha=badge_alpha,
            )
            mini_rect = _draw_minimap(
                screen, mini_surf, world_surf, cam_x, cam_y, zoom, agent=cur_agent, trail=trail
            )
            _draw_notes_panel(screen, font, cur_agent.get("notes", []), visible=show_notes)

            # Compact top-left controls hint + clickable model switcher button
            hint = f"{cfg.width}x{cfg.height} · seed {cfg.seed} · [F] Follow:{'ON' if follow_agent else 'OFF'} · [N] Notes:{'ON' if show_notes else 'OFF'}"
            h_surf = font.render(hint, True, (215, 226, 219))
            h_w = h_surf.get_width() + 18
            h_bg = pygame.Surface((h_w, 28), pygame.SRCALPHA)
            h_bg.fill((14, 20, 17, 210))
            pygame.draw.rect(h_bg, (255, 255, 255, 32), h_bg.get_rect(), 1, border_radius=8)
            screen.blit(h_bg, (14, 14))
            screen.blit(h_surf, (23, 20))

            m_label = f"[M] Model: {policy.model} ▾"
            m_surf = font.render(m_label, True, (144, 226, 162))
            m_w = m_surf.get_width() + 18
            m_x = 14 + h_w + 8
            m_bg = pygame.Surface((m_w, 28), pygame.SRCALPHA)
            m_bg.fill((18, 32, 24, 224))
            pygame.draw.rect(m_bg, (130, 210, 148, 150), m_bg.get_rect(), 1, border_radius=8)
            screen.blit(m_bg, (m_x, 14))
            screen.blit(m_surf, (m_x + 9, 20))
            model_btn_rect = pygame.Rect(m_x, 14, m_w, 28)

            if has_error:
                r_surf = font.render("[R] Retry", True, (255, 226, 146))
                r_w = r_surf.get_width() + 18
                r_x = m_x + m_w + 8
                r_bg = pygame.Surface((r_w, 28), pygame.SRCALPHA)
                r_bg.fill((48, 34, 18, 232))
                pygame.draw.rect(r_bg, (242, 192, 92, 190), r_bg.get_rect(), 1, border_radius=8)
                screen.blit(r_bg, (r_x, 14))
                screen.blit(r_surf, (r_x + 9, 20))
                retry_btn_rect = pygame.Rect(r_x, 14, r_w, 28)
            else:
                retry_btn_rect = pygame.Rect(0, 0, 0, 0)

            _draw_agent_panel(
                screen,
                font,
                cur_agent,
                tick=cur_tick,
                max_ticks=steps,
                model=policy.model,
                status_line=live_status,
                action=cur_action,
                outcome=cur_outcome,
                reasoning=cur_reasoning,
                latency_ms=cur_latency,
            )

            pygame.display.flip()
            clock.tick(60)

    stop_event.set()
    if cur_interrupt is not None:
        cur_interrupt.set()
    pygame.quit()


def launch_replay_window(log_path: Path) -> None:
    """Replay a recorded real JSONL trajectory in the native 2.5D desktop window."""
    import pygame

    header, steps = load_trajectory(log_path)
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
        )
    )
    model = header.get("model", "unknown")
    init_agent = header["agent_init"]

    pygame.init()
    pygame.display.set_caption(f"city_eval — Replay {log_path.name} ({model})")
    screen = pygame.display.set_mode((1280, 820), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)

    base_world_surf = render_world_surface(world, show_grid=False)
    world_surf = base_world_surf.copy()
    mini_surf = _build_minimap(world_surf)
    applied_depleted: set[tuple[int, int]] = set()
    applied_cleared: set[tuple[int, int]] = set()
    show_notes = True
    zoom = 1.15
    follow_agent = True
    sw, sh = screen.get_size()
    cam_x = sw * 0.5 - (init_agent["x"] + 0.5) * TILE_SIZE * zoom
    cam_y = sh * 0.5 - (PAD_TOP + (init_agent["y"] + 0.5) * TILE_SIZE) * zoom
    mini_rect = pygame.Rect(0, 0, 0, 0)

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
                elif event.key == pygame.K_n:
                    show_notes = not show_notes
                elif event.key == pygame.K_RIGHT:
                    playing = False
                    idx = min(len(steps), idx + 1)
                elif event.key == pygame.K_LEFT:
                    playing = False
                    idx = max(0, idx - 1)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and mini_rect.collidepoint(event.pos):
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
                next_zoom = max(0.2, min(2.6, zoom * factor))
                cam_x = mx - ((mx - cam_x) / zoom) * next_zoom
                cam_y = my - ((my - cam_y) / zoom) * next_zoom
                zoom = next_zoom

        now = pygame.time.get_ticks()
        if playing and idx < len(steps) and now - last_step_ms >= step_interval_ms:
            idx += 1
            last_step_ms = now

        needed_depleted = {
            (int(d[0]), int(d[1]))
            for s in steps[:idx]
            if (d := s["result"].get("depleted_bush")) is not None
        }
        needed_cleared = {
            (int(c[0]), int(c[1]))
            for s in steps[:idx]
            if (c := s["result"].get("cleared_tile")) is not None
        }
        if needed_depleted != applied_depleted or needed_cleared != applied_cleared:
            world_surf = base_world_surf.copy()
            for bx, by in needed_depleted:
                _deplete_bush_on_surface(world_surf, bx, by)
            for cx_t, cy_t in needed_cleared:
                _clear_tile_on_surface(world_surf, world, cx_t, cy_t)
            mini_surf = _build_minimap(world_surf)
            applied_depleted = needed_depleted
            applied_cleared = needed_cleared

        trail = [(init_agent["x"], init_agent["y"])] + [
            (s["result"]["agent_after"]["x"], s["result"]["agent_after"]["y"]) for s in steps[:idx]
        ]
        if idx == 0:
            cur_agent = init_agent
            cur_world_objects = []
            step_model = model
            action, outcome, reasoning, latency = "init", "spawned", "Initial state before tick 1.", None
        else:
            st = steps[idx - 1]
            cur_agent = st["result"]["agent_after"]
            cur_world_objects = st["result"].get("world_objects", [])
            step_model = st["decision"].get("model", model)
            action = st["decision"]["action"]
            outcome = st["result"]["outcome"]
            reasoning = st["decision"]["reasoning"]
            latency = st["decision"].get("latency_ms")

        if follow_agent:
            sw, sh = screen.get_size()
            target_x = sw * 0.5 - (cur_agent["x"] + 0.5) * TILE_SIZE * zoom
            target_y = sh * 0.5 - (PAD_TOP + (cur_agent["y"] + 0.5) * TILE_SIZE) * zoom
            cam_x += (target_x - cam_x) * 0.14
            cam_y += (target_y - cam_y) * 0.14

        screen.fill((18, 26, 22))
        _blit_viewport(screen, world_surf, cam_x, cam_y, zoom)
        _draw_world_objects(screen, cur_world_objects, cam_x, cam_y, zoom)
        _draw_agent_overlay(
            screen,
            font,
            cur_agent,
            trail,
            cam_x,
            cam_y,
            zoom,
            event_badge=_action_badge(action, outcome),
        )
        mini_rect = _draw_minimap(
            screen, mini_surf, world_surf, cam_x, cam_y, zoom, agent=cur_agent, trail=trail
        )
        _draw_notes_panel(screen, font, cur_agent.get("notes", []), visible=show_notes)
        _draw_agent_panel(
            screen,
            font,
            cur_agent,
            tick=idx,
            max_ticks=len(steps),
            model=step_model,
            status_line="PLAYING [Space/Left/Right]" if playing else "PAUSED [Space/Left/Right]",
            action=action,
            outcome=outcome,
            reasoning=reasoning,
            latency_ms=latency,
        )

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
