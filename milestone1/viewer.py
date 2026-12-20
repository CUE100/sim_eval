from __future__ import annotations

import math
import queue
import threading
from pathlib import Path
from typing import Any

from milestone1.engine.physics import compute_heat_field, compute_weather, effective_temp_at
from milestone1.engine.registry import load_registry
from milestone1.engine.sim import RunLogger, Simulation, load_run_full
from milestone1.engine.world import Agent, Cell, World, create_world

TILE = 28
PANEL_W = 370
PAD = 18

AGENT_COLORS: tuple[tuple[int, int, int], ...] = (
    (234, 98, 72),
    (78, 182, 242),
    (242, 188, 68),
    (178, 126, 244),
)

_HEAT_CACHE: dict[int, Any] = {}
_TINT_CACHE: dict[tuple[int, int, int], Any] = {}
_PANEL_CACHE: dict[tuple[int, int], Any] = {}


def _get_heat_surface(alpha: int) -> Any:
    import pygame

    q = max(8, min(144, (alpha // 8) * 8))
    surf = _HEAT_CACHE.get(q)
    if surf is None:
        surf = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
        surf.fill((255, 148, 52, q))
        _HEAT_CACHE[q] = surf
    return surf


def _get_night_tint(w: int, h: int, alpha: int) -> Any:
    import pygame

    q = max(4, min(120, (alpha // 4) * 4))
    key = (w, h, q)
    surf = _TINT_CACHE.get(key)
    if surf is None:
        if len(_TINT_CACHE) > 32:
            _TINT_CACHE.clear()
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        surf.fill((10, 18, 42, q))
        _TINT_CACHE[key] = surf
    return surf


def _get_panel_surface(w: int, h: int) -> Any:
    import pygame

    key = (w, h)
    surf = _PANEL_CACHE.get(key)
    if surf is None:
        if len(_PANEL_CACHE) > 16:
            _PANEL_CACHE.clear()
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (22, 30, 26, 240), surf.get_rect(), border_radius=8)
        pygame.draw.rect(surf, (74, 96, 84), surf.get_rect(), 1, border_radius=8)
        _PANEL_CACHE[key] = surf
    return surf


def _wrap(text: str, width: int = 40) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= width:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or ["-"]


def _draw_layered_cell(screen: Any, x: int, y: int, px: int, py: int, ts: int, cell: Cell, heat: float, now_ms: int) -> None:
    import pygame

    if cell.terrain == "water":
        base = (48, 128, 158)
    elif cell.terrain == "ash":
        base = (76, 74, 72) if (x + y) % 2 == 0 else (70, 68, 66)
    else:
        base = (88, 134, 72) if (x + y) % 2 == 0 else (82, 128, 67)
    pygame.draw.rect(screen, base, (px, py, ts, ts))

    if heat > 0.4:
        heat_surf = _get_heat_surface(int(heat * 8.5))
        if ts == TILE:
            screen.blit(heat_surf, (px, py))
        else:
            screen.blit(pygame.transform.scale(heat_surf, (ts, ts)), (px, py))

    cx, cy = px + ts // 2, py + ts // 2
    s = ts / TILE

    if cell.terrain == "water":
        pygame.draw.line(screen, (162, 224, 242), (px + int(5 * s), py + int(10 * s)), (px + int(15 * s), py + int(10 * s)), 1)
        pygame.draw.line(screen, (162, 224, 242), (px + int(12 * s), py + int(20 * s)), (px + int(22 * s), py + int(20 * s)), 1)
    elif cell.terrain == "ash":
        for dx, dy in ((-4, 2), (3, -3), (1, 5)):
            pygame.draw.circle(screen, (52, 50, 48), (cx + int(dx * s), cy + int(dy * s)), max(1, int(2 * s)))

    # Ground items (walkable)
    if cell.ground_items:
        offset = -5
        if cell.ground_items.get("wood", 0) > 0:
            rw = max(4, int(10 * s))
            rh = max(3, int(6 * s))
            pygame.draw.rect(screen, (148, 96, 52), (cx + int(offset * s) - rw // 2, cy + int(2 * s), rw, rh), border_radius=2)
            offset += 6
        if cell.ground_items.get("stone", 0) > 0:
            pygame.draw.circle(screen, (168, 174, 168), (cx + int(offset * s), cy + int(4 * s)), max(2, int(3.5 * s)))
            offset += 6
        if cell.ground_items.get("berry", 0) > 0:
            pygame.draw.circle(screen, (228, 68, 86), (cx + int(offset * s), cy + int(4 * s)), max(2, int(3 * s)))

    # Structure layer (blocks wind/movement)
    st = cell.structure
    if st == "tree":
        pygame.draw.rect(screen, (88, 58, 34), (cx - max(2, int(3 * s)), cy, max(4, int(6 * s)), max(5, int(10 * s))))
        pygame.draw.circle(screen, (34, 82, 42), (cx, cy - int(3 * s)), max(4, int(10 * s)))
        pygame.draw.circle(screen, (62, 126, 58), (cx - int(3 * s), cy - int(5 * s)), max(2, int(6 * s)))
    elif st == "boulder":
        pts = [
            (cx - int(9 * s), cy + int(5 * s)),
            (cx - int(7 * s), cy - int(6 * s)),
            (cx + int(4 * s), cy - int(8 * s)),
            (cx + int(10 * s), cy + int(1 * s)),
            (cx + int(6 * s), cy + int(7 * s)),
        ]
        pygame.draw.polygon(screen, (108, 114, 106), pts)
        pygame.draw.polygon(
            screen,
            (150, 156, 148),
            [(cx - int(7 * s), cy - int(6 * s)), (cx + int(4 * s), cy - int(8 * s)), (cx + int(5 * s), cy - int(1 * s)), (cx - int(3 * s), cy)],
        )
    elif st == "bush":
        pygame.draw.circle(screen, (44, 96, 46), (cx, cy + int(1 * s)), max(4, int(8 * s)))
        for dx, dy in ((-3, -2), (3, -2), (0, 2)):
            pygame.draw.circle(screen, (220, 68, 82), (cx + int(dx * s), cy + int(dy * s)), max(1, int(2 * s)))
    elif st == "wood":
        m = max(2, int(3 * s))
        pygame.draw.rect(screen, (132, 88, 48), (px + m, py + m, ts - 2 * m, ts - 2 * m), border_radius=max(2, int(4 * s)))
        pygame.draw.rect(screen, (82, 52, 28), (px + m, py + m, ts - 2 * m, ts - 2 * m), 1, border_radius=max(2, int(4 * s)))
    elif st == "stone":
        m = max(2, int(4 * s))
        pygame.draw.rect(screen, (138, 144, 138), (px + m, py + m, ts - 2 * m, ts - 2 * m), border_radius=max(2, int(5 * s)))
        pygame.draw.rect(screen, (84, 90, 84), (px + m, py + m, ts - 2 * m, ts - 2 * m), 1, border_radius=max(2, int(5 * s)))
    elif st == "fire":
        flick = int(2.5 * s * math.sin(now_ms * 0.018 + x + y))
        pygame.draw.polygon(screen, (242, 106, 34), [(cx, cy - int(10 * s) - flick), (cx + int(7 * s), cy + int(6 * s)), (cx - int(7 * s), cy + int(6 * s))])
        pygame.draw.polygon(screen, (255, 224, 96), [(cx, cy - int(5 * s) - flick // 2), (cx + int(4 * s), cy + int(5 * s)), (cx - int(4 * s), cy + int(5 * s))])


def _draw_bar(screen: Any, font: Any, x: int, y: int, label: str, val: float, col: tuple[int, int, int]) -> None:
    import pygame

    frac = max(0.0, min(100.0, val)) / 100.0
    screen.blit(font.render(f"{label} {val:3.0f}", True, (224, 234, 226)), (x, y))
    pygame.draw.rect(screen, (34, 44, 38), (x + 52, y + 3, 98, 10), border_radius=4)
    if frac > 0:
        pygame.draw.rect(screen, col, (x + 52, y + 3, max(3, int(98 * frac)), 10), border_radius=4)


def reconstruct_m1_replay_state(
    init_rec: dict[str, Any],
    steps: list[dict[str, Any]],
    step_idx: int,
) -> tuple[World, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Pure, testable replay reconstruction using sparse cell deltas when logged."""
    reg = load_registry()
    seed = int(init_rec.get("seed", 42))
    size = int(init_rec.get("size", 24))
    agent_inits = list(init_rec.get("agents") or [])
    start_hour = float(init_rec.get("start_hour", 16.0))
    world = create_world(reg, width=size, height=size, seed=seed, agent_count=max(1, len(agent_inits)), start_hour=start_hour)
    if "initial_cells" in init_rec:
        world.grid = [[Cell() for _ in range(size)] for _ in range(size)]
        for cd in init_rec["initial_cells"]:
            world.grid[int(cd["y"])][int(cd["x"])] = Cell(
                terrain=cd.get("terrain", "grass"),
                structure=cd.get("structure"),
                ground_items=cd.get("ground_items"),
                yield_left=int(cd.get("yield_left", 0)),
                burn_left_s=float(cd.get("burn_left_s", 0.0)),
            )
    if agent_inits:
        world.agents = {}
        world.agent_order = []
        for a in agent_inits:
            aid = a["agent_id"]
            world.agents[aid] = Agent(
                agent_id=aid,
                name=a.get("name", aid),
                x=int(a["x"]),
                y=int(a["y"]),
                health=float(a.get("health", 100.0)),
                food=float(a.get("food", 80.0)),
                water=float(a.get("water", 80.0)),
                energy=float(a.get("energy", 85.0)),
                inventory=dict(a.get("inventory") or {}),
                max_carry=int(a.get("max_carry", 16)),
                alive=bool(a.get("alive", True)),
                memory=str(a.get("memory", "")),
            )
            world.agent_order.append(aid)

    last_dec: dict[str, dict[str, Any]] = {aid: {} for aid in world.agent_order}
    last_out: dict[str, dict[str, Any]] = {aid: {} for aid in world.agent_order}

    for st in steps[:step_idx]:
        rec = st.get("record") or {}
        decs = st.get("decisions") or {}
        world.step_count = int(rec.get("step", world.step_count + 1))
        world.world_time_s = float(rec.get("world_time_s", world.world_time_s))
        for cd in rec.get("cell_deltas") or []:
            world.grid[int(cd["y"])][int(cd["x"])] = Cell(
                terrain=cd.get("terrain", "grass"),
                structure=cd.get("structure"),
                ground_items=cd.get("ground_items"),
                yield_left=int(cd.get("yield_left", 0)),
                burn_left_s=float(cd.get("burn_left_s", 0.0)),
            )
        for aid, ad in (rec.get("agents_after") or {}).items():
            if aid in world.agents:
                ag = world.agents[aid]
                ag.x = int(ad["x"])
                ag.y = int(ad["y"])
                ag.health = float(ad["health"])
                ag.food = float(ad["food"])
                ag.water = float(ad["water"])
                ag.energy = float(ad["energy"])
                ag.inventory = dict(ad.get("inventory") or {})
                ag.alive = bool(ad.get("alive", True))
                ag.memory = str(ad.get("memory", ""))
        for aid, dec in decs.items():
            last_dec[aid] = dec
            if dec.get("say"):
                world.agents[aid].last_said = str(dec["say"])
        for aid, out in (rec.get("outcomes") or {}).items():
            last_out[aid] = out

    return world, last_dec, last_out


def launch_visual_run(
    sim: Simulation,
    policies: dict[str, Any],
    *,
    steps: int,
    max_budget_usd: float = 0.0,
    log_path: Path,
    experiment_config: dict[str, Any] | None = None,
    system_prompt: str | None = None,
) -> None:
    import pygame

    world = sim.world
    win_w = min(1280, max(960, PAD * 3 + min(860, world.width * TILE) + PANEL_W))
    win_h = min(820, max(620, PAD * 2 + min(760, world.height * TILE)))
    view_w = win_w - PAD * 3 - PANEL_W
    view_h = win_h - PAD * 2

    pygame.init()
    model_name = getattr(policies[world.agent_order[0]], "model", "unknown")
    pygame.display.set_caption(f"milestone1 — {len(world.agent_order)} agent(s) · {model_name} · seed {world.seed}")
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)
    small = pygame.font.SysFont("Menlo", 11)

    zoom = max(0.4, min(1.5, min(view_w / max(1, world.width * TILE), view_h / max(1, world.height * TILE))))
    cam_x = (view_w - world.width * TILE * zoom) * 0.5
    cam_y = (view_h - world.height * TILE * zoom) * 0.5

    updates: queue.Queue[dict[str, Any]] = queue.Queue()
    stop_event = threading.Event()
    paused = False
    show_heat = True
    focused_id = world.agent_order[0]
    thinking = False
    think_start_ms = pygame.time.get_ticks()
    steps_done = 0
    error_msg: str | None = None
    finished = False
    last_dec: dict[str, dict[str, Any]] = {aid: {} for aid in world.agent_order}
    last_out: dict[str, dict[str, Any]] = {aid: {} for aid in world.agent_order}

    def start_step() -> None:
        nonlocal thinking, think_start_ms, error_msg, finished
        if paused or stop_event.is_set():
            thinking = False
            return
        if not sim.any_alive() or (steps > 0 and steps_done >= steps):
            thinking = False
            finished = True
            return
        if max_budget_usd > 0.0 and logger.total_cost_usd >= max_budget_usd:
            thinking = False
            finished = True
            logger.set_status("budget_cap_reached")
            return
        thinking = True
        error_msg = None
        think_start_ms = pygame.time.get_ticks()
        observations = {aid: sim.build_observation(aid) for aid in world.agent_order if world.agents[aid].alive}

        def _worker() -> None:
            try:
                decisions: dict[str, dict[str, Any]] = {}
                for aid, obs in observations.items():
                    if stop_event.is_set():
                        return
                    decisions[aid] = policies[aid].decide(obs)
                if not stop_event.is_set():
                    updates.put({"type": "step", "obs": observations, "decisions": decisions})
            except Exception as exc:
                if not stop_event.is_set():
                    updates.put({"type": "error", "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    with RunLogger(log_path) as logger:
        logger.write(
            {
                "type": "init",
                "seed": world.seed,
                "size": world.width,
                "start_hour": world.world_time_s / 3600.0,
                "model": model_name,
                "world_hash": world.content_hash(),
                "initial_cells": world.snapshot_cells(),
                "experiment_config": experiment_config or {},
                "system_prompt": system_prompt,
                "agents": [a.to_dict() for a in world.agents.values()],
            }
        )
        start_step()

        running = True
        dragging = False
        drag_start = (0, 0)
        cam_start = (cam_x, cam_y)
        while running:
            sw, sh = screen.get_size()
            view_w = max(200, sw - PAD * 3 - PANEL_W)
            view_h = max(200, sh - PAD * 2)

            while True:
                try:
                    msg = updates.get_nowait()
                except queue.Empty:
                    break
                if msg["type"] == "step":
                    decisions = msg["decisions"]
                    obs_map = msg["obs"]
                    record = sim.step_all(decisions)
                    steps_done += 1
                    for aid, dec in decisions.items():
                        out = record.outcomes[aid]
                        last_dec[aid] = dec
                        last_out[aid] = out
                        policies[aid].commit(obs_map[aid], dec, out["outcome"])
                    logger.write({"type": "step", "record": record.to_dict(), "decisions": decisions})
                    thinking = False
                    if not paused and sim.any_alive() and (steps <= 0 or steps_done < steps):
                        start_step()
                    else:
                        finished = not paused
                elif msg["type"] == "error":
                    thinking = False
                    error_msg = msg["error"]

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_p:
                        paused = not paused
                        if not paused and not thinking and not finished:
                            start_step()
                    elif event.key == pygame.K_r and error_msg:
                        start_step()
                    elif event.key == pygame.K_h:
                        show_heat = not show_heat
                    elif pygame.K_1 <= event.key <= pygame.K_9:
                        idx = event.key - pygame.K_1
                        if idx < len(world.agent_order):
                            focused_id = world.agent_order[idx]
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[0] < PAD + view_w:
                    dragging = True
                    drag_start = event.pos
                    cam_start = (cam_x, cam_y)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging = False
                elif event.type == pygame.MOUSEMOTION and dragging:
                    cam_x = cam_start[0] + (event.pos[0] - drag_start[0])
                    cam_y = cam_start[1] + (event.pos[1] - drag_start[1])
                elif event.type == pygame.MOUSEWHEEL:
                    zoom = max(0.3, min(2.5, zoom * (1.12 if event.y > 0 else 0.89)))

            keys = pygame.key.get_pressed()
            if keys[pygame.K_w]:
                cam_y += 10.0
            if keys[pygame.K_s]:
                cam_y -= 10.0
            if keys[pygame.K_a]:
                cam_x += 10.0
            if keys[pygame.K_d]:
                cam_x -= 10.0

            now_ms = pygame.time.get_ticks()
            screen.fill((16, 22, 19))
            ts = max(6, int(TILE * zoom))

            grid_clip = pygame.Rect(PAD, PAD, view_w, view_h)
            screen.set_clip(grid_clip)
            for y in range(world.height):
                py = PAD + int(cam_y + y * ts)
                if py + ts < PAD or py > PAD + view_h:
                    continue
                for x in range(world.width):
                    px = PAD + int(cam_x + x * ts)
                    if px + ts < PAD or px > PAD + view_w:
                        continue
                    heat = sim.heat_field[y][x] if show_heat else 0.0
                    _draw_layered_cell(screen, x, y, px, py, ts, world.grid[y][x], heat, now_ms)

            hr = sim.weather.hour
            night_alpha = 0
            if hr >= 20 or hr < 5:
                night_alpha = 92
            elif 18 <= hr < 20:
                night_alpha = int(((hr - 18.0) / 2.0) * 92)
            elif 5 <= hr < 7:
                night_alpha = int(((7.0 - hr) / 2.0) * 92)
            if night_alpha > 0:
                screen.blit(_get_night_tint(view_w, view_h, night_alpha), (PAD, PAD))

            if sim.weather.wet:
                speed = now_ms * 0.4
                for i in range(60):
                    rx = PAD + int((i * 53 + speed * 0.2) % max(1, view_w))
                    ry = PAD + int((i * 97 + speed) % max(1, view_h))
                    pygame.draw.line(screen, (176, 210, 232), (rx, ry), (rx - 2, ry + 8), 1)

            for idx, aid in enumerate(world.agent_order):
                ag = world.agents[aid]
                col = AGENT_COLORS[idx % len(AGENT_COLORS)]
                ax = PAD + int(cam_x + (ag.x + 0.5) * ts)
                ay = PAD + int(cam_y + (ag.y + 0.5) * ts)
                rad = max(4, int(9 * (ts / TILE)))
                if thinking and ag.alive:
                    pulse = int(4 + 4 * ((math.sin((now_ms - think_start_ms) * 0.008) + 1) * 0.5))
                    pygame.draw.circle(screen, col, (ax, ay), rad + pulse, 2)
                body = col if ag.alive else (115, 118, 116)
                pygame.draw.circle(screen, body, (ax, ay), rad)
                pygame.draw.circle(screen, (255, 255, 255), (ax, ay), rad, 2 if aid == focused_id else 1)
                tag = small.render(ag.name, True, (242, 248, 244))
                screen.blit(tag, (ax - tag.get_width() // 2, ay - rad - 14))
                if ag.last_said:
                    sp = small.render(f'"{ag.last_said[:28]}"', True, (22, 28, 24))
                    screen.blit(sp, (ax - sp.get_width() // 2, ay - rad - 28))
            screen.set_clip(None)
            pygame.draw.rect(screen, (255, 255, 255), grid_clip, 1)

            px0 = PAD * 2 + view_w
            py0 = PAD
            screen.blit(_get_panel_surface(PANEL_W, sh - PAD * 2), (px0, py0))

            ag = world.agents[focused_id]
            local_t, exp = effective_temp_at(world, sim.registry, sim.weather, sim.heat_field, ag.x, ag.y)
            if error_msg:
                status = "ERROR ([R] Retry)"
            elif paused:
                status = "PAUSED"
            elif thinking:
                status = f"THINKING {(now_ms - think_start_ms) / 1000.0:.1f}s"
            elif not sim.any_alive():
                status = "DECEASED"
            elif finished:
                status = "DONE"
            else:
                status = "IDLE"

            y_cur = py0 + 14
            screen.blit(font.render(f"{world.clock_str()} · step {world.step_count}", True, (148, 224, 164)), (px0 + 14, y_cur))
            y_cur += 20
            screen.blit(font.render(f"{sim.weather.name} · air {sim.weather.ambient_temp_c:.1f}C · wind {sim.weather.wind_speed:.2f}@{sim.weather.wind_dir_deg:.0f}°", True, (194, 210, 200)), (px0 + 14, y_cur))
            y_cur += 20
            screen.blit(font.render(f"status: {status} · cost ${logger.total_cost_usd:.4f}", True, (242, 202, 118) if (paused or error_msg) else (164, 224, 240)), (px0 + 14, y_cur))
            y_cur += 28

            screen.blit(font.render(f"{ag.name} ({ag.x},{ag.y}) · local {local_t:.1f}C · exp {exp:.2f}", True, AGENT_COLORS[world.agent_order.index(focused_id) % len(AGENT_COLORS)]), (px0 + 14, y_cur))
            y_cur += 22
            _draw_bar(screen, font, px0 + 14, y_cur, "HP", ag.health, (235, 96, 86))
            _draw_bar(screen, font, px0 + 188, y_cur, "FD", ag.food, (238, 178, 86))
            y_cur += 20
            _draw_bar(screen, font, px0 + 14, y_cur, "WT", ag.water, (84, 196, 238))
            _draw_bar(screen, font, px0 + 188, y_cur, "EN", ag.energy, (118, 214, 128))
            y_cur += 28

            inv_str = ", ".join(f"{k}:{v}" for k, v in sorted(ag.inventory.items())) or "empty"
            dec = last_dec.get(focused_id, {})
            out = last_out.get(focused_id, {})
            lines: list[tuple[str, tuple[int, int, int]]] = [
                (f"inv: {inv_str}", (228, 238, 230)),
                (f"verb: {dec.get('verb', '-')}({dec.get('dir', '')}) -> {out.get('outcome', '-')}", (228, 238, 230)),
            ]
            if dec.get("say"):
                for ln in _wrap(f'say: "{dec["say"]}"', 40)[:2]:
                    lines.append((ln, (244, 226, 152)))
            if ag.memory:
                for ln in _wrap(f"mem: {ag.memory}", 40)[:3]:
                    lines.append((ln, (176, 212, 228)))
            if dec.get("reasoning"):
                for ln in _wrap(f"thought: {dec['reasoning']}", 40)[:5]:
                    lines.append((ln, (192, 206, 196)))
            if error_msg:
                for ln in _wrap(f"error: {error_msg}", 40)[:3]:
                    lines.append((ln, (242, 112, 102)))

            for txt, col in lines:
                screen.blit(font.render(txt[:44], True, col), (px0 + 14, y_cur))
                y_cur += 18

            footer = f"[P] Pause  [H] Heat:{'ON' if show_heat else 'OFF'}  [1-{len(world.agent_order)}] Focus  [WASD/Scroll]"
            screen.blit(small.render(footer, True, (148, 166, 156)), (px0 + 14, sh - PAD - 22))
            pygame.display.flip()
            clock.tick(60)

    stop_event.set()
    pygame.quit()


def launch_replay_window(log_path: Path) -> None:
    import pygame

    init_rec, steps, footer = load_run_full(log_path)
    reg = load_registry()
    idx = 0
    playing = True
    step_interval_ms = 600
    last_ms = 0
    world0, _, _ = reconstruct_m1_replay_state(init_rec, steps, 0)

    win_w = min(1280, max(960, PAD * 3 + min(860, world0.width * TILE) + PANEL_W))
    win_h = min(820, max(620, PAD * 2 + min(760, world0.height * TILE)))
    view_w = win_w - PAD * 3 - PANEL_W
    view_h = win_h - PAD * 2

    pygame.init()
    status_tag = f" · {footer.get('status')}" if footer else ""
    pygame.display.set_caption(f"milestone1 Replay — {log_path.name}{status_tag}")
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)
    small = pygame.font.SysFont("Menlo", 11)
    zoom = max(0.4, min(1.5, min(view_w / max(1, world0.width * TILE), view_h / max(1, world0.height * TILE))))
    cam_x = (view_w - world0.width * TILE * zoom) * 0.5
    cam_y = (view_h - world0.height * TILE * zoom) * 0.5
    focused_id = world0.agent_order[0]
    show_heat = True
    last_ms = pygame.time.get_ticks()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    playing = not playing
                elif event.key == pygame.K_RIGHT:
                    playing = False
                    idx = min(len(steps), idx + 1)
                elif event.key == pygame.K_LEFT:
                    playing = False
                    idx = max(0, idx - 1)
                elif event.key == pygame.K_h:
                    show_heat = not show_heat
                elif pygame.K_1 <= event.key <= pygame.K_9:
                    k = event.key - pygame.K_1
                    if k < len(world0.agent_order):
                        focused_id = world0.agent_order[k]
                elif event.key == pygame.K_LEFTBRACKET:
                    step_interval_ms = min(2000, int(step_interval_ms * 1.4))
                elif event.key == pygame.K_RIGHTBRACKET:
                    step_interval_ms = max(80, int(step_interval_ms * 0.7))
            elif event.type == pygame.MOUSEWHEEL:
                zoom = max(0.3, min(2.5, zoom * (1.12 if event.y > 0 else 0.89)))

        now = pygame.time.get_ticks()
        if playing and idx < len(steps) and now - last_ms >= step_interval_ms:
            idx += 1
            last_ms = now

        world, last_dec, last_out = reconstruct_m1_replay_state(init_rec, steps, idx)
        weather = compute_weather(world.world_time_s, world.seed, reg)
        heat_field = compute_heat_field(world, reg)

        sw, sh = screen.get_size()
        view_w = max(200, sw - PAD * 3 - PANEL_W)
        view_h = max(200, sh - PAD * 2)
        ts = max(6, int(TILE * zoom))

        screen.fill((16, 22, 19))
        grid_clip = pygame.Rect(PAD, PAD, view_w, view_h)
        screen.set_clip(grid_clip)
        for y in range(world.height):
            for x in range(world.width):
                heat = heat_field[y][x] if show_heat else 0.0
                _draw_layered_cell(screen, x, y, PAD + int(cam_x + x * ts), PAD + int(cam_y + y * ts), ts, world.grid[y][x], heat, now)
        for i, aid in enumerate(world.agent_order):
            ag = world.agents[aid]
            col = AGENT_COLORS[i % len(AGENT_COLORS)]
            ax = PAD + int(cam_x + (ag.x + 0.5) * ts)
            ay = PAD + int(cam_y + (ag.y + 0.5) * ts)
            rad = max(4, int(9 * (ts / TILE)))
            pygame.draw.circle(screen, col if ag.alive else (115, 118, 116), (ax, ay), rad)
            pygame.draw.circle(screen, (255, 255, 255), (ax, ay), rad, 2 if aid == focused_id else 1)
        screen.set_clip(None)
        pygame.draw.rect(screen, (255, 255, 255), grid_clip, 1)

        px0 = PAD * 2 + view_w
        screen.blit(_get_panel_surface(PANEL_W, sh - PAD * 2), (px0, PAD))
        ag = world.agents[focused_id]
        local_t, exp = effective_temp_at(world, reg, weather, heat_field, ag.x, ag.y)
        y_cur = PAD + 14
        screen.blit(font.render(f"REPLAY {idx}/{len(steps)} · {'PLAY' if playing else 'PAUSE'} ({step_interval_ms}ms)", True, (148, 224, 164)), (px0 + 14, y_cur))
        y_cur += 20
        screen.blit(font.render(f"{world.clock_str()} · {weather.name} · {local_t:.1f}C · exp {exp:.2f}", True, (194, 210, 200)), (px0 + 14, y_cur))
        y_cur += 26
        _draw_bar(screen, font, px0 + 14, y_cur, "HP", ag.health, (235, 96, 86))
        _draw_bar(screen, font, px0 + 188, y_cur, "FD", ag.food, (238, 178, 86))
        y_cur += 20
        _draw_bar(screen, font, px0 + 14, y_cur, "WT", ag.water, (84, 196, 238))
        _draw_bar(screen, font, px0 + 188, y_cur, "EN", ag.energy, (118, 214, 128))
        y_cur += 26
        dec = last_dec.get(focused_id, {})
        out = last_out.get(focused_id, {})
        screen.blit(font.render(f"verb: {dec.get('verb', '-')} -> {out.get('outcome', '-')}"[:44], True, (228, 238, 230)), (px0 + 14, y_cur))
        y_cur += 22
        if dec.get("reasoning"):
            for ln in _wrap(f"thought: {dec['reasoning']}", 40)[:6]:
                screen.blit(font.render(ln, True, (192, 206, 196)), (px0 + 14, y_cur))
                y_cur += 18
        screen.blit(small.render("[Space] Play/Pause  [←/→] Step  [[/]] Speed  [H] Heat", True, (148, 166, 156)), (px0 + 14, sh - PAD - 22))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
