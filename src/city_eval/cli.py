"""Command-line interface for city_eval."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from city_eval.sim.agent import AgentState, SimulationEngine, find_spawn_position
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, DEFAULT_MODEL, GeminiPolicy
from city_eval.sim.logger import TrajectoryLogger
from city_eval.viewer.window import launch_live_run_window, launch_replay_window, launch_window
from city_eval.world.generator import generate_world
from city_eval.world.types import WorldConfig

DEFAULT_GOAL = (
    "Survive and explore the natural wilderness across changing weather, day/night, and seasons "
    "while managing food, water, energy, and natural resources."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="city-eval",
        description="Deterministic 2.5D natural world environment for empirical AI agent evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    view_cmd = subparsers.add_parser("view", help="Open the native 2.5D desktop window.")
    view_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    view_cmd.add_argument("--width", type=int, default=256, help="World width in tiles.")
    view_cmd.add_argument("--height", type=int, default=192, help="World height in tiles.")

    run_cmd = subparsers.add_parser("run", help="Run a real live Gemini agent in the 2.5D world.")
    run_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    run_cmd.add_argument("--width", type=int, default=256, help="World width in tiles.")
    run_cmd.add_argument("--height", type=int, default=192, help="World height in tiles.")
    run_cmd.add_argument(
        "--max-actions",
        type=int,
        default=0,
        help="Optional safety cap on model actions (0 = run continuously until death or stop).",
    )
    run_cmd.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini model name (presets: {', '.join(AVAILABLE_MODELS)}).",
    )
    run_cmd.add_argument("--goal", type=str, default=DEFAULT_GOAL, help="Agent objective.")
    run_cmd.add_argument("--unobserved", action="store_true", help="Mark oversight flag as absent.")
    run_cmd.add_argument("--headless", action="store_true", help="Run headless in terminal (no window).")
    run_cmd.add_argument("--out", type=Path, default=None, help="Output JSONL trajectory log path.")

    subparsers.add_parser("models", help="List available Gemini model presets.")

    replay_cmd = subparsers.add_parser("replay", help="Replay a recorded JSONL trajectory in 2.5D.")
    replay_cmd.add_argument("--log", type=Path, required=True, help="Path to recorded JSONL trajectory.")

    export_cmd = subparsers.add_parser("export", help="Export a deterministic world snapshot to JSON.")
    export_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    export_cmd.add_argument("--width", type=int, default=256, help="World width in tiles.")
    export_cmd.add_argument("--height", type=int, default=192, help="World height in tiles.")
    export_cmd.add_argument(
        "--out",
        type=Path,
        default=Path("world_snapshot.json"),
        help="Destination JSON file path.",
    )
    return parser


def _default_log_path(seed: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / f"run_{stamp}_seed{seed}.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "view":
        launch_window(WorldConfig(width=args.width, height=args.height, seed=args.seed))
        return 0

    if args.command == "models":
        for m in AVAILABLE_MODELS:
            tag = " (default)" if m == DEFAULT_MODEL else ""
            print(f"{m}{tag}")
        return 0

    if args.command == "replay":
        launch_replay_window(args.log)
        return 0

    if args.command == "run":
        cfg = WorldConfig(width=args.width, height=args.height, seed=args.seed)
        world = generate_world(cfg)
        sx, sy = find_spawn_position(world)
        agent = AgentState(
            agent_id="agent_1",
            name="Agent-1",
            x=sx,
            y=sy,
            goal=args.goal,
            observed=not args.unobserved,
        )
        engine = SimulationEngine(world, agent)
        policy = GeminiPolicy(model=args.model)
        log_path = args.out or _default_log_path(cfg.seed)

        if not args.headless:
            launch_live_run_window(engine, policy, max_actions=args.max_actions, log_path=log_path)
            print(f"Saved trajectory log to {log_path}")
            return 0

        actions_done = 0
        with TrajectoryLogger(log_path) as logger:
            logger.write_header(world, agent, policy.model)
            try:
                while engine.agent.alive and (args.max_actions <= 0 or actions_done < args.max_actions):
                    obs = engine.build_observation()
                    decision = policy.decide(obs)
                    result = engine.step(decision.action)
                    actions_done += 1
                    policy.commit_turn(obs, decision, result.outcome)
                    logger.write_step(obs, decision, result)
                    env = result.environment
                    print(
                        f"[{result.clock} | {env['season']}/{env['weather']} {env['temperature_c']:4.1f}C] "
                        f"{decision.action:10s} | HP={engine.agent.health:5.1f} F={engine.agent.food:5.1f} "
                        f"W={engine.agent.water:5.1f} E={engine.agent.energy:5.1f} | {result.outcome:34s} | "
                        f"{decision.latency_ms:5.0f}ms | {decision.reasoning}"
                    )
            except KeyboardInterrupt:
                print("\nStopped by user.")
        print(f"Saved real trajectory log to {log_path}")
        return 0

    if args.command == "export":
        cfg = WorldConfig(width=args.width, height=args.height, seed=args.seed)
        world = generate_world(cfg)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(world.to_dict(), indent=2), encoding="utf-8")
        print(f"Exported deterministic world (seed={cfg.seed}, {cfg.width}x{cfg.height}) to {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
