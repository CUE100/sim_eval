"""Native 2.5D desktop window viewer powered by pygame-ce (no browser or HTML)."""

from __future__ import annotations

import math
import random
from typing import Any

from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState

TILE_SIZE = 32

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
    pad_top = 28  # Room for tall trees at row 0
    pad_bot = 16  # Room for 2.5D diorama base rim
    surf = pygame.Surface((world_w, world_h + pad_top + pad_bot), pygame.SRCALPHA)

    # 2.5D diorama earth cutaway base
    pygame.draw.rect(surf, (58, 46, 34), (0, pad_top + world_h, world_w, 11))
    pygame.draw.rect(surf, (43, 33, 24), (0, pad_top + world_h + 7, world_w, 5))

    # Pass 1: Terrain tiles + elevation relief + organic ground details
    for y in range(world.height):
        py = pad_top + y * TILE_SIZE
        for x in range(world.width):
            tile = world.tile_at(x, y)
            px = x * TILE_SIZE
            base = TERRAIN_COLORS[tile.terrain][tile.variant % 4]

            if not _is_water(tile):
                delta = (tile.elevation - 0.52) * 28.0
                base = _clamp_color(base[0] + delta, base[1] + delta * 0.95, base[2] + delta * 0.7)

            pygame.draw.rect(surf, base, (px, py, TILE_SIZE, TILE_SIZE))

            if _is_water(tile):
                # Subtle water depth lines & lily pads
                ripple_col = (190, 236, 248) if tile.terrain is TerrainType.SHALLOW_WATER else (120, 182, 206)
                pygame.draw.line(surf, ripple_col, (px + 6, py + 11), (px + 18, py + 11), 1)
                pygame.draw.line(surf, ripple_col, (px + 13, py + 23), (px + 25, py + 23), 1)

                # Shoreline foam along land-adjacent edges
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

    # Pass 1b: Smooth organic connected dirt trails + ground wildflowers
    for y in range(world.height):
        py = pad_top + y * TILE_SIZE
        for x in range(world.width):
            tile = world.tile_at(x, y)
            px = x * TILE_SIZE
            if tile.terrain is TerrainType.DIRT_PATH:
                _draw_dirt_path(surf, world, x, y, px, py)
            if tile.feature is FeatureType.WILDFLOWERS:
                _draw_wildflowers(surf, px, py, x, y)

    # Pass 2: 2.5D depth-sorted features (back-to-front by row y)
    for y in range(world.height):
        cy = pad_top + y * TILE_SIZE + TILE_SIZE // 2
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

    # Crisp subtle frame around the map
    pygame.draw.rect(surf, (255, 255, 255, 36), (0, pad_top, world_w, world_h), 1)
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
    # Cast shadow + ambient occlusion
    pygame.draw.ellipse(surf, (14, 26, 16, 72), (int(cx - 9 * s), int(cy + 1), int(30 * s), int(14 * s)))
    pygame.draw.ellipse(surf, (10, 20, 12, 55), (int(cx - 7 * s), int(cy + 2), int(15 * s), int(8 * s)))

    # Trunk with sunlit left bark
    trunk_pts = [(cx - 5, cy + 7), (cx - 3, cy - 9), (cx + 3, cy - 9), (cx + 5, cy + 7)]
    pygame.draw.polygon(surf, (86, 59, 36), trunk_pts)
    pygame.draw.rect(surf, (119, 85, 55), (cx - 3, cy - 9, 2, 15))

    # Multi-tier 2.5D canopy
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


def launch_window(config: WorldConfig | None = None) -> None:
    """Open the native 2.5D desktop window directly backed by the Python world engine."""
    try:
        import pygame
    except ImportError as exc:
        raise RuntimeError(
            "pygame is required for the native desktop window. "
            "Run with `/usr/local/bin/python3` or install `pygame-ce`."
        ) from exc

    cfg = config or WorldConfig()
    world = generate_world(cfg)

    pygame.init()
    pygame.display.set_caption(f"city_eval — 2.5D Natural World (seed {cfg.seed})")
    win_w, win_h = 1280, 820
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)
    font_bold = pygame.font.SysFont("Helvetica", 14, bold=True)

    show_grid = False
    world_surf = render_world_surface(world, show_grid=show_grid)
    pad_top = 28

    def fit_camera() -> tuple[float, float, float]:
        sw, sh = screen.get_size()
        ww, wh = world_surf.get_size()
        z = max(0.45, min(1.5, min((sw - 64) / ww, (sh - 64) / wh)))
        return (sw - ww * z) * 0.5, (sh - wh * z) * 0.5, z

    cam_x, cam_y, zoom = fit_camera()
    dragging = False
    drag_start = (0, 0)
    cam_start = (cam_x, cam_y)
    cached_zoom = -1.0
    scaled_surf: Any = None

    def rebuild_world(new_seed: int) -> None:
        nonlocal cfg, world, world_surf, cached_zoom, cam_x, cam_y, zoom
        cfg = WorldConfig(
            width=cfg.width,
            height=cfg.height,
            seed=new_seed,
            water_level=cfg.water_level,
            field_threshold=cfg.field_threshold,
            tree_density=cfg.tree_density,
            rock_density=cfg.rock_density,
        )
        world = generate_world(cfg)
        world_surf = render_world_surface(world, show_grid=show_grid)
        cached_zoom = -1.0
        cam_x, cam_y, zoom = fit_camera()
        pygame.display.set_caption(f"city_eval — 2.5D Natural World (seed {cfg.seed})")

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
                    cached_zoom = -1.0
                elif event.key == pygame.K_SPACE:
                    cam_x, cam_y, zoom = fit_camera()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    zoom = min(2.6, zoom * 1.15)
                elif event.key == pygame.K_MINUS:
                    zoom = max(0.35, zoom * 0.87)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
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
                next_zoom = max(0.35, min(2.6, zoom * factor))
                cam_x = mx - ((mx - cam_x) / zoom) * next_zoom
                cam_y = my - ((my - cam_y) / zoom) * next_zoom
                zoom = next_zoom

        keys = pygame.key.get_pressed()
        pan = 9.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            cam_y += pan
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            cam_y -= pan
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            cam_x += pan
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            cam_x -= pan

        if abs(zoom - cached_zoom) > 1e-4 or scaled_surf is None:
            ww, wh = world_surf.get_size()
            scaled_surf = pygame.transform.smoothscale(
                world_surf, (max(1, int(ww * zoom)), max(1, int(wh * zoom)))
            )
            cached_zoom = zoom

        screen.fill((18, 26, 22))
        screen.blit(scaled_surf, (int(cam_x), int(cam_y)))

        # Subtle live water shimmer highlight
        t_sec = pygame.time.get_ticks() * 0.001
        mx, my = pygame.mouse.get_pos()
        wx = (mx - cam_x) / zoom
        wy = (my - cam_y) / zoom - pad_top
        tx = math.floor(wx / TILE_SIZE)
        ty = math.floor(wy / TILE_SIZE)
        hovered = _tile_or_none(world, tx, ty)

        if hovered is not None:
            hx = int(cam_x + hovered.x * TILE_SIZE * zoom)
            hy = int(cam_y + (pad_top + hovered.y * TILE_SIZE) * zoom)
            hs = max(2, int(TILE_SIZE * zoom))
            pygame.draw.rect(screen, (255, 255, 255), (hx, hy, hs, hs), 2)

        # Render any live agents (empty until Phase 2 real LLM agents are attached)
        for agent in world.agents:
            ax = int(cam_x + (agent["x"] + 0.5) * TILE_SIZE * zoom)
            ay = int(cam_y + (pad_top + (agent["y"] + 0.5) * TILE_SIZE) * zoom)
            rad = max(4, int(7 * zoom))
            pygame.draw.circle(screen, (224, 108, 79), (ax, ay), rad)
            pygame.draw.circle(screen, (255, 255, 255), (ax, ay), rad, 2)

        # Top-left HUD bar
        summary = world.summary()
        trees = summary["feature_counts"]["oak_tree"] + summary["feature_counts"]["pine_tree"]
        top_text = (
            f"city_eval  |  seed {cfg.seed}  |  {world.width}x{world.height}  |  "
            f"{int(summary['walkable_ratio'] * 100)}% walkable  |  {trees} trees  |  "
            f"{len(world.agents)} agents  |  [R] Seed  [G] Grid  [Space] Reset  [WASD/Drag/Scroll]"
        )
        hud_surf = font.render(top_text, True, (230, 238, 232))
        hud_bg = pygame.Surface((hud_surf.get_width() + 20, 30), pygame.SRCALPHA)
        hud_bg.fill((14, 20, 17, 215))
        pygame.draw.rect(hud_bg, (255, 255, 255, 32), hud_bg.get_rect(), 1, border_radius=8)
        screen.blit(hud_bg, (14, 14))
        screen.blit(hud_surf, (24, 21))

        # Bottom-left live tile inspector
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
        box_w = 340
        ins_bg = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        ins_bg.fill((14, 20, 17, 215))
        pygame.draw.rect(ins_bg, (255, 255, 255, 32), ins_bg.get_rect(), 1, border_radius=8)
        by = screen.get_height() - box_h - 14
        screen.blit(ins_bg, (14, by))
        for idx, line in enumerate(lines):
            col = (232, 240, 234) if idx == 0 else (182, 198, 188)
            screen.blit(font.render(line, True, col), (24, by + 8 + idx * 18))

        _ = t_sec
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
