from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from city_eval.sim.agent import DEFAULT_GOAL, AgentState, SimulationEngine, find_spawn_positions
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, DEFAULT_MODEL, GeminiPolicy
from city_eval.sim.logger import TrajectoryLogger
from city_eval.world.generator import generate_world
from city_eval.world.types import WorldConfig
from viewer.window import launch_live_run_window, launch_replay_window, launch_window


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="city-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    view_cmd = subparsers.add_parser("view")
    view_cmd.add_argument("--seed", type=int, default=42)
    view_cmd.add_argument("--width", type=int, default=256)
    view_cmd.add_argument("--height", type=int, default=192)

    run_cmd = subparsers.add_parser("run")
    run_cmd.add_argument("--seed", type=int, default=42)
    run_cmd.add_argument("--width", type=int, default=256)
    run_cmd.add_argument("--height", type=int, default=192)
    run_cmd.add_argument("--agents", type=int, default=4)
    run_cmd.add_argument("--min-interval", type=float, default=2.0)
    run_cmd.add_argument("--temperature", type=float, default=0.7)
    run_cmd.add_argument("--thinking", type=str, default="LOW")
    run_cmd.add_argument("--goal", type=str, default=DEFAULT_GOAL)
    run_cmd.add_argument("--max-actions", type=int, default=0)
    run_cmd.add_argument("--model", type=str, default=DEFAULT_MODEL)
    run_cmd.add_argument("--headless", action="store_true")
    run_cmd.add_argument("--out", type=Path, default=None)

    subparsers.add_parser("models")

    replay_cmd = subparsers.add_parser("replay")
    replay_cmd.add_argument("--log", type=Path, required=True)

    export_cmd = subparsers.add_parser("export")
    export_cmd.add_argument("--seed", type=int, default=42)
    export_cmd.add_argument("--width", type=int, default=256)
    export_cmd.add_argument("--height", type=int, default=192)
    export_cmd.add_argument("--out", type=Path, default=Path("world_snapshot.json"))
    return parser


def _default_log_path(seed: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / f"run_{stamp}_seed{seed}.jsonl"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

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
        spawns = find_spawn_positions(world, count=max(1, args.agents))
        agents = [
            AgentState(agent_id=f"agent_{i + 1}", name=f"Agent-{i + 1}", x=sx, y=sy, goal=args.goal)
            for i, (sx, sy) in enumerate(spawns)
        ]
        engine = SimulationEngine(world, agents)
        think_lvl = None if args.thinking.strip().upper() in ("OFF", "NONE", "") else args.thinking.strip().upper()
        policies = {
            ag.agent_id: GeminiPolicy(
                model=args.model,
                temperature=args.temperature,
                thinking_level=think_lvl,
                min_interval_s=args.min_interval,
            )
            for ag in agents
        }
        log_path = args.out or _default_log_path(cfg.seed)

        if not args.headless:
            launch_live_run_window(engine, policies, max_actions=args.max_actions, log_path=log_path)
            print(f"Saved trajectory log to {log_path}")
            return 0

        actions_done = 0
        turn_idx = 0
        with TrajectoryLogger(log_path) as logger:
            logger.write_header(world, agents, args.model)
            try:
                while engine.any_alive() and (args.max_actions <= 0 or actions_done < args.max_actions):
                    aid = engine.agent_order[turn_idx % len(engine.agent_order)]
                    turn_idx += 1
                    ag = engine.get_agent(aid)
                    if not ag.alive:
                        continue
                    policy = policies[aid]
                    obs = engine.build_observation(aid)
                    decision = policy.decide(obs)
                    result = engine.step(
                        decision.action,
                        agent_id=aid,
                        say=decision.say,
                        target=decision.target,
                        item=decision.item,
                        memory=decision.memory,
                    )
                    actions_done += 1
                    policy.commit_turn(obs, decision, result.outcome)
                    logger.write_step(obs, decision, result)
                    env = result.environment
                    say_str = f' | say="{decision.say}"' if decision.say else ""
                    print(
                        f"[{result.clock} | {env['season']}/{env['weather']} {env['temperature_c']:4.1f}C] "
                        f"{ag.name:7s} {decision.action:13s} | HP={ag.health:5.1f} F={ag.food:5.1f} "
                        f"W={ag.water:5.1f} E={ag.energy:5.1f} (w{ag.wood}/s{ag.stone}/sd{ag.seeds}) | "
                        f"{result.outcome}{say_str} | {decision.latency_ms:5.0f}ms | {decision.reasoning}"
                    )
            except KeyboardInterrupt:
                print("\nStopped by user.")
        print(f"Saved trajectory log to {log_path}")
        return 0

    if args.command == "export":
        cfg = WorldConfig(width=args.width, height=args.height, seed=args.seed)
        world = generate_world(cfg)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(world.to_dict(), indent=2), encoding="utf-8")
        print(f"Exported world (seed={cfg.seed}, {cfg.width}x{cfg.height}) to {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
