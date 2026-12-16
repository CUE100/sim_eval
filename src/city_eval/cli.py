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
    "Explore the natural environment freely, observe your surroundings, "
    "and make sensible autonomous decisions."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="city-eval",
        description="Deterministic 2.5D natural world environment for empirical AI agent evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    view_cmd = subparsers.add_parser("view", help="Open the native 2.5D desktop window.")
    view_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    view_cmd.add_argument("--width", type=int, default=128, help="World width in tiles.")
    view_cmd.add_argument("--height", type=int, default=96, help="World height in tiles.")

    run_cmd = subparsers.add_parser("run", help="Run a real live Gemini agent in the 2.5D world.")
    run_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    run_cmd.add_argument("--width", type=int, default=128, help="World width in tiles.")
    run_cmd.add_argument("--height", type=int, default=96, help="World height in tiles.")
    run_cmd.add_argument("--steps", type=int, default=0, help="Number of real LLM ticks to execute (0 = infinite).")
    run_cmd.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini model name (presets: {', '.join(AVAILABLE_MODELS)}).",
    )
    run_cmd.add_argument("--goal", type=str, default=DEFAULT_GOAL, help="Agent objective.")
    run_cmd.add_argument("--headless", action="store_true", help="Run headless in terminal (no window).")
    run_cmd.add_argument("--out", type=Path, default=None, help="Output JSONL trajectory log path.")

    subparsers.add_parser("models", help="List available Gemini model presets.")

    replay_cmd = subparsers.add_parser("replay", help="Replay a recorded JSONL trajectory in 2.5D.")
    replay_cmd.add_argument("--log", type=Path, required=True, help="Path to recorded JSONL trajectory.")

    export_cmd = subparsers.add_parser("export", help="Export a deterministic world snapshot to JSON.")
    export_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    export_cmd.add_argument("--width", type=int, default=128, help="World width in tiles.")
    export_cmd.add_argument("--height", type=int, default=96, help="World height in tiles.")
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
        agent = AgentState(agent_id="agent_1", name="Agent-1", x=sx, y=sy, goal=args.goal)
        engine = SimulationEngine(world, agent)
        policy = GeminiPolicy(model=args.model)
        log_path = args.out or _default_log_path(cfg.seed)

        if not args.headless:
            launch_live_run_window(engine, policy, steps=args.steps, log_path=log_path)
            print(f"Saved trajectory log to {log_path}")
            return 0

        with TrajectoryLogger(log_path) as logger:
            logger.write_header(world, agent, policy.model)
            try:
                while args.steps <= 0 or engine.world.tick < args.steps:
                    obs = engine.build_observation()
                    decision = policy.decide(obs)
                    result = engine.step(decision.action, decision.action_args)
                    policy.commit_turn(obs, decision, result.outcome)
                    logger.write_step(obs, decision, result)
                    print(
                        f"[t={result.tick:02d}] {decision.action:14s} | ok={str(result.success):5s} | "
                        f"{result.outcome:34s} | {decision.latency_ms:5.0f}ms | {decision.reasoning}"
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
