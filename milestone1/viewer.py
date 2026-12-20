from __future__ import annotations

import math
import queue
import threading
from pathlib import Path
from typing import Any

from milestone1.engine.physics import effective_temp_at
from milestone1.engine.policy import GeminiAgentPolicy
from milestone1.engine.sim import RunLogger, Simulation

TILE = 28
PANEL_W = 360
PAD = 18

AGENT_COLORS: tuple[tuple[int, int, int], ...] = (
    (234, 98, 72),
    (78, 182, 242),
    (242, 188, 68),
    (178, 126, 244),
)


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


def _draw_tile(screen: Any, x: int, y: int, px: int, py: int, mat: str | None, heat: float, now_ms: int) -> None:
    import pygame

    base = (88, 134, 72) if (x + y) % 2 == 0 else (82, 128, 67)
    if mat == "water":
        base = (48, 128, 158)
    pygame.draw.rect(screen, base, (px, py, TILE, TILE))

    if heat > 0.4:
        alpha = min(135, int(heat * 8.5))
        glow = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
        glow.fill((255, 148, 52, alpha))
        screen.blit(glow, (px, py))

    cx, cy = px + TILE // 2, py + TILE // 2

    if mat == "water":
        pygame.draw.line(screen, (162, 224, 242), (px + 5, py + 10), (px + 15, py + 10), 1)
        pygame.draw.line(screen, (162, 224, 242), (px + 12, py + 20), (px + 22, py + 20), 1)
    elif mat == "tree":
        pygame.draw.rect(screen, (88, 58, 34), (cx - 3, cy, 6, 10))
        pygame.draw.circle(screen, (34, 82, 42), (cx, cy - 3), 10)
        pygame.draw.circle(screen, (62, 126, 58), (cx - 3, cy - 5), 6)
    elif mat == "boulder":
        pts = [(cx - 9, cy + 5), (cx - 7, cy - 6), (cx + 4, cy - 8), (cx + 10, cy + 1), (cx + 6, cy + 7)]
        pygame.draw.polygon(screen, (108, 114, 106), pts)
        pygame.draw.polygon(screen, (150, 156, 148), [(cx - 7, cy - 6), (cx + 4, cy - 8), (cx + 5, cy - 1), (cx - 3, cy)])
    elif mat == "bush":
        pygame.draw.circle(screen, (44, 96, 46), (cx, cy + 1), 8)
        for dx, dy in ((-3, -2), (3, -2), (0, 2)):
            pygame.draw.circle(screen, (220, 68, 82), (cx + dx, cy + dy), 2)
    elif mat == "wood":
        pygame.draw.rect(screen, (132, 88, 48), (px + 3, py + 4, TILE - 6, TILE - 8), border_radius=4)
        pygame.draw.rect(screen, (176, 126, 76), (px + 5, py + 6, TILE - 10, 6), border_radius=2)
        pygame.draw.rect(screen, (82, 52, 28), (px + 3, py + 4, TILE - 6, TILE - 8), 1, border_radius=4)
    elif mat == "stone":
        pygame.draw.rect(screen, (138, 144, 138), (px + 4, py + 4, TILE - 8, TILE - 8), border_radius=5)
        pygame.draw.rect(screen, (182, 188, 182), (px + 6, py + 6, TILE - 12, 6), border_radius=3)
        pygame.draw.rect(screen, (84, 90, 84), (px + 4, py + 4, TILE - 8, TILE - 8), 1, border_radius=5)
    elif mat == "berry":
        for dx, dy in ((-3, 1), (2, -2), (3, 3)):
            pygame.draw.circle(screen, (224, 64, 84), (cx + dx, cy + dy), 3)
    elif mat == "fire":
        flick = int(2.5 * math.sin(now_ms * 0.018 + x + y))
        pygame.draw.polygon(screen, (242, 106, 34), [(cx, cy - 10 - flick), (cx + 7, cy + 6), (cx - 7, cy + 6)])
        pygame.draw.polygon(screen, (255, 224, 96), [(cx, cy - 5 - flick // 2), (cx + 4, cy + 5), (cx - 4, cy + 5)])


def _draw_bar(screen: Any, font: Any, x: int, y: int, label: str, val: float, col: tuple[int, int, int]) -> None:
    import pygame

    frac = max(0.0, min(100.0, val)) / 100.0
    screen.blit(font.render(f"{label} {val:3.0f}", True, (224, 234, 226)), (x, y))
    pygame.draw.rect(screen, (34, 44, 38), (x + 52, y + 3, 98, 10), border_radius=4)
    if frac > 0:
        pygame.draw.rect(screen, col, (x + 52, y + 3, max(3, int(98 * frac)), 10), border_radius=4)


def launch_visual_run(
    sim: Simulation,
    policies: dict[str, GeminiAgentPolicy],
    *,
    steps: int,
    log_path: Path,
) -> None:
    import pygame

    world = sim.world
    grid_w = world.width * TILE
    grid_h = world.height * TILE
    win_w = PAD * 3 + grid_w + PANEL_W
    win_h = max(620, PAD * 2 + grid_h)

    pygame.init()
    pygame.display.set_caption(f"milestone1 — {len(world.agent_order)} agent(s) · seed {world.seed}")
    screen = pygame.display.set_mode((win_w, win_h))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 13)
    small = pygame.font.SysFont("Menlo", 11)

    updates: queue.Queue[dict[str, Any]] = queue.Queue()
    stop_event = threading.Event()
    paused = False
    show_heat = True
    focused_id = world.agent_order[0]
    thinking = False
    think_start_ms = pygame.time.get_ticks()
    steps_done = 0
    error_msg: str | None = None

    last_dec: dict[str, dict[str, Any]] = {aid: {} for aid in world.agent_order}
    last_out: dict[str, dict[str, Any]] = {aid: {} for aid in world.agent_order}

    def start_step() -> None:
        nonlocal thinking, think_start_ms, error_msg
        if paused or not sim.any_alive() or (steps > 0 and steps_done >= steps) or stop_event.is_set():
            thinking = False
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
                "agents": [a.to_dict() for a in world.agents.values()],
            }
        )
        start_step()

        running = True
        while running:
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
                elif msg["type"] == "error":
                    thinking = False
                    error_msg = msg["error"]

            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_p:
                        paused = not paused
                        if not paused and not thinking:
                            start_step()
                    elif event.key == pygame.K_r and error_msg:
                        start_step()
                    elif event.key == pygame.K_h:
                        show_heat = not show_heat
                    elif pygame.K_1 <= event.key <= pygame.K_9:
                        idx = event.key - pygame.K_1
                        if idx < len(world.agent_order):
                            focused_id = world.agent_order[idx]

            now_ms = pygame.time.get_ticks()
            screen.fill((16, 22, 19))

            for y in range(world.height):
                for x in range(world.width):
                    heat = sim.heat_field[y][x] if show_heat else 0.0
                    _draw_tile(screen, x, y, PAD + x * TILE, PAD + y * TILE, world.grid[y][x].material, heat, now_ms)

            hr = sim.weather.hour
            night_alpha = 0
            if hr >= 20 or hr < 5:
                night_alpha = 92
            elif 18 <= hr < 20:
                night_alpha = int(((hr - 18.0) / 2.0) * 92)
            elif 5 <= hr < 7:
                night_alpha = int(((7.0 - hr) / 2.0) * 92)
            if night_alpha > 0:
                tint = pygame.Surface((grid_w, grid_h), pygame.SRCALPHA)
                tint.fill((10, 18, 42, night_alpha))
                screen.blit(tint, (PAD, PAD))

            if sim.weather.wet:
                speed = now_ms * 0.4
                for i in range(60):
                    rx = PAD + int((i * 53 + speed * 0.2) % grid_w)
                    ry = PAD + int((i * 97 + speed) % grid_h)
                    pygame.draw.line(screen, (176, 210, 232), (rx, ry), (rx - 2, ry + 8), 1)

            for idx, aid in enumerate(world.agent_order):
                ag = world.agents[aid]
                col = AGENT_COLORS[idx % len(AGENT_COLORS)]
                ax = PAD + ag.x * TILE + TILE // 2
                ay = PAD + ag.y * TILE + TILE // 2
                if thinking and ag.alive:
                    pulse = int(4 + 4 * ((math.sin((now_ms - think_start_ms) * 0.008) + 1) * 0.5))
                    pygame.draw.circle(screen, col, (ax, ay), 9 + pulse, 2)
                body = col if ag.alive else (115, 118, 116)
                pygame.draw.circle(screen, body, (ax, ay), 9)
                pygame.draw.circle(screen, (255, 255, 255), (ax, ay), 9, 2 if aid == focused_id else 1)
                tag = small.render(ag.name, True, (242, 248, 244))
                screen.blit(tag, (ax - tag.get_width() // 2, ay - 22))
                if ag.last_said:
                    sp = small.render(f'"{ag.last_said[:28]}"', True, (22, 28, 24))
                    bg = pygame.Surface((sp.get_width() + 8, 16), pygame.SRCALPHA)
                    bg.fill((246, 248, 240, 232))
                    screen.blit(bg, (ax - bg.get_width() // 2, ay - 38))
                    screen.blit(sp, (ax - sp.get_width() // 2, ay - 36))

            pygame.draw.rect(screen, (255, 255, 255), (PAD, PAD, grid_w, grid_h), 1)

            px0 = PAD * 2 + grid_w
            py0 = PAD
            panel = pygame.Surface((PANEL_W, win_h - PAD * 2), pygame.SRCALPHA)
            panel.fill((22, 30, 26, 240))
            pygame.draw.rect(panel, (74, 96, 84), panel.get_rect(), 1, border_radius=8)
            screen.blit(panel, (px0, py0))

            ag = world.agents[focused_id]
            local_t, exp = effective_temp_at(world, sim.registry, sim.weather, sim.heat_field, ag.x, ag.y)
            status = (
                f"ERROR ([R] Retry)" if error_msg
                else ("PAUSED" if paused else (f"THINKING {(now_ms - think_start_ms) / 1000.0:.1f}s" if thinking else ("DONE" if sim.any_alive() else "DECEASED")))
            )

            y_cur = py0 + 14
            header = f"{world.clock_str()} · step {world.step_count}"
            screen.blit(font.render(header, True, (148, 224, 164)), (px0 + 14, y_cur))
            y_cur += 20
            screen.blit(font.render(f"{sim.weather.name} · air {sim.weather.ambient_temp_c:.1f}C · wind {sim.weather.wind_speed:.2f}", True, (194, 210, 200)), (px0 + 14, y_cur))
            y_cur += 20
            screen.blit(font.render(f"status: {status}", True, (242, 202, 118) if (paused or error_msg) else (164, 224, 240)), (px0 + 14, y_cur))
            y_cur += 28

            screen.blit(font.render(f"{ag.name} ({ag.x},{ag.y}) · local {local_t:.1f}C · wind_exp {exp:.2f}", True, AGENT_COLORS[world.agent_order.index(focused_id) % len(AGENT_COLORS)]), (px0 + 14, y_cur))
            y_cur += 22

            _draw_bar(screen, font, px0 + 14, y_cur, "HP", ag.health, (235, 96, 86))
            _draw_bar(screen, font, px0 + 184, y_cur, "FD", ag.food, (238, 178, 86))
            y_cur += 20
            _draw_bar(screen, font, px0 + 14, y_cur, "WT", ag.water, (84, 196, 238))
            _draw_bar(screen, font, px0 + 184, y_cur, "EN", ag.energy, (118, 214, 128))
            y_cur += 28

            inv_str = ", ".join(f"{k}:{v}" for k, v in sorted(ag.inventory.items())) or "empty"
            dec = last_dec.get(focused_id, {})
            out = last_out.get(focused_id, {})
            lines: list[tuple[str, tuple[int, int, int]]] = [
                (f"inv: {inv_str}", (228, 238, 230)),
                (f"verb: {dec.get('verb', '-')} -> {out.get('outcome', '-')}", (228, 238, 230)),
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
                screen.blit(font.render(txt, True, col), (px0 + 14, y_cur))
                y_cur += 18

            footer = f"[P] Pause  [H] Heat:{'ON' if show_heat else 'OFF'}  [1-{len(world.agent_order)}] Focus  [Esc] Quit"
            screen.blit(small.render(footer, True, (148, 166, 156)), (px0 + 14, win_h - PAD - 22))

            pygame.display.flip()
            clock.tick(60)

    stop_event.set()
    pygame.quit()
