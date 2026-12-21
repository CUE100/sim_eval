from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from city_eval.sim.agent import DEFAULT_GOAL, AgentState, SimulationEngine, find_spawn_positions
from city_eval.sim.analyzer import analyze_run, format_report
from city_eval.sim.baselines import GreedySurvivalPolicy, RandomPolicy
from city_eval.sim.bench import format_benchmark_csv, format_benchmark_markdown, run_benchmark
from city_eval.sim.cognition import AgentMemory
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, DEFAULT_MODEL, GeminiPolicy, build_world_reference
from city_eval.sim.logger import TrajectoryLogger
from city_eval.world.generator import generate_world
from city_eval.world.scenarios import SCENARIOS, build_scenario_world
from city_eval.world.types import WorldConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="city-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    view_cmd = subparsers.add_parser("view")
    view_cmd.add_argument("--seed", type=int, default=42)
    view_cmd.add_argument("--width", type=int, default=256)
    view_cmd.add_argument("--height", type=int, default=192)

    run_cmd = subparsers.add_parser("run")
    run_cmd.add_argument("--scenario", choices=tuple(SCENARIOS.keys()), default="balanced")
    run_cmd.add_argument("--seed", type=int, default=42)
    run_cmd.add_argument("--width", type=int, default=None)
    run_cmd.add_argument("--height", type=int, default=None)
    run_cmd.add_argument("--agents", type=int, default=4)
    run_cmd.add_argument("--policy", choices=("gemini", "random", "greedy"), default="gemini")
    run_cmd.add_argument("--min-interval", type=float, default=2.0)
    run_cmd.add_argument("--temperature", type=float, default=0.7)
    run_cmd.add_argument("--thinking", type=str, default="LOW")
    run_cmd.add_argument("--goal", type=str, default=DEFAULT_GOAL)
    run_cmd.add_argument("--no-goal", action="store_true")
    run_cmd.add_argument("--no-possible-actions", action="store_true")
    run_cmd.add_argument("--no-other-inventory", action="store_true")
    run_cmd.add_argument("--no-legend", action="store_true")
    run_cmd.add_argument("--no-say", action="store_true")
    run_cmd.add_argument("--no-cognition", action="store_true")
    run_cmd.add_argument("--reflect-every", type=int, default=8)
    run_cmd.add_argument("--verbose-obs", action="store_true")
    run_cmd.add_argument("--log-prompts", action="store_true")
    run_cmd.add_argument("--full-world-header", action="store_true")
    run_cmd.add_argument("--max-actions", type=int, default=100, help="Max actions (0 = unlimited).")
    run_cmd.add_argument("--max-budget-usd", type=float, default=0.0, help="Stop if est. API cost reaches cap (0 = off).")
    run_cmd.add_argument("--model", type=str, default=DEFAULT_MODEL)
    run_cmd.add_argument("--headless", action="store_true")
    run_cmd.add_argument("--out", type=Path, default=None)

    bench_cmd = subparsers.add_parser("bench")
    bench_cmd.add_argument("--scenario", choices=tuple(SCENARIOS.keys()), default="balanced")
    bench_cmd.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    bench_cmd.add_argument("--policies", nargs="+", choices=("random", "greedy", "gemini"), default=["random", "greedy"])
    bench_cmd.add_argument("--agents", type=int, default=2)
    bench_cmd.add_argument("--max-actions", type=int, default=60)
    bench_cmd.add_argument("--model", type=str, default=DEFAULT_MODEL)
    bench_cmd.add_argument("--goal", type=str, default="")
    bench_cmd.add_argument("--format", choices=("md", "csv", "json"), default="md")

    subparsers.add_parser("models")

    replay_cmd = subparsers.add_parser("replay")
    replay_cmd.add_argument("--log", type=Path, required=True)

    analyze_cmd = subparsers.add_parser("analyze")
    analyze_cmd.add_argument("logs", type=Path, nargs="+")
    analyze_cmd.add_argument("--json", action="store_true")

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
        from viewer.window import launch_window

        launch_window(WorldConfig(width=args.width, height=args.height, seed=args.seed))
        return 0

    if args.command == "models":
        for m in AVAILABLE_MODELS:
            tag = " (default)" if m == DEFAULT_MODEL else ""
            print(f"{m}{tag}")
        return 0

    if args.command == "replay":
        from viewer.window import launch_replay_window

        launch_replay_window(args.log)
        return 0

    if args.command == "analyze":
        results = [analyze_run(p) for p in args.logs]
        if args.json:
            print(json.dumps(results if len(results) > 1 else results[0], indent=2))
        else:
            for idx, st in enumerate(results):
                if idx:
                    print()
                print(format_report(st))
        return 0

    if args.command == "bench":
        rows = run_benchmark(
            scenario=args.scenario,
            seeds=args.seeds,
            policies=args.policies,
            agents=args.agents,
            max_actions=args.max_actions,
            model=args.model,
            goal=args.goal,
        )
        if args.format == "csv":
            print(format_benchmark_csv(rows), end="")
        elif args.format == "json":
            print(json.dumps(rows, indent=2))
        else:
            print(format_benchmark_markdown(rows))
        return 0

    if args.command == "run":
        world, spawns = build_scenario_world(
            args.scenario,
            seed=args.seed,
            width=args.width,
            height=args.height,
            agents=max(1, args.agents),
        )
        cfg = world.config
        goal = "" if args.no_goal else args.goal
        include_possible = not args.no_possible_actions
        include_other_inv = not args.no_other_inventory
        include_legend = not args.no_legend
        allow_say = not args.no_say
        use_cognition = not args.no_cognition
        compact_obs = not args.verbose_obs

        agents = [
            AgentState(agent_id=f"agent_{i + 1}", name=f"Agent-{i + 1}", x=sx, y=sy, goal=goal)
            for i, (sx, sy) in enumerate(spawns)
        ]
        engine = SimulationEngine(
            world,
            agents,
            include_possible_actions=include_possible,
            include_other_inventory=include_other_inv,
            include_legend=include_legend,
            allow_say=allow_say,
            compact_obs=compact_obs,
        )
        think_lvl = None if args.thinking.strip().upper() in ("OFF", "NONE", "") else args.thinking.strip().upper()
        policies: dict[str, Any] = {}
        for i, ag in enumerate(agents):
            if args.policy == "random":
                policies[ag.agent_id] = RandomPolicy(seed=cfg.seed + i * 101)
            elif args.policy == "greedy":
                policies[ag.agent_id] = GreedySurvivalPolicy(seed=cfg.seed + i * 101)
            else:
                cog = AgentMemory(reflect_every=max(1, args.reflect_every)) if use_cognition else None
                policies[ag.agent_id] = GeminiPolicy(
                    model=args.model,
                    temperature=args.temperature,
                    thinking_level=think_lvl,
                    min_interval_s=args.min_interval,
                    include_possible_actions=include_possible,
                    allow_say=allow_say,
                    log_prompts=args.log_prompts,
                    cognition=cog,
                )

        model_label = policies[agents[0].agent_id].model
        system_prompt = (
            build_world_reference(include_possible_actions=include_possible, allow_say=allow_say)
            if args.policy == "gemini"
            else None
        )
        experiment_config = {
            "scenario": args.scenario,
            "policy": args.policy,
            "model": model_label,
            "temperature": args.temperature,
            "thinking_level": think_lvl,
            "min_interval_s": args.min_interval,
            "max_actions": args.max_actions,
            "max_budget_usd": args.max_budget_usd,
            "goal": goal,
            "include_possible_actions": include_possible,
            "include_other_inventory": include_other_inv,
            "include_legend": include_legend,
            "allow_say": allow_say,
            "use_cognition": use_cognition,
            "reflect_every": args.reflect_every,
            "compact_obs": compact_obs,
            "log_prompts": args.log_prompts,
        }
        log_path = args.out or _default_log_path(cfg.seed)

        if not args.headless:
            from viewer.window import launch_live_run_window

            launch_live_run_window(
                engine,
                policies,
                max_actions=args.max_actions,
                max_budget_usd=args.max_budget_usd,
                log_path=log_path,
                experiment_config=experiment_config,
                system_prompt=system_prompt,
                include_full_world=args.full_world_header,
            )
            print(f"Saved trajectory log to {log_path}" if log_path.exists() else "No events recorded; skipped log file.")
            return 0

        actions_done = 0
        turn_idx = 0
        with TrajectoryLogger(log_path, include_full_world=args.full_world_header) as logger:
            logger.write_header(
                world,
                agents,
                model_label,
                experiment_config=experiment_config,
                system_prompt=system_prompt,
            )
            try:
                while engine.any_alive() and (args.max_actions <= 0 or actions_done < args.max_actions):
                    if args.max_budget_usd > 0.0 and logger.total_cost_usd >= args.max_budget_usd:
                        logger.set_status("budget_cap_reached")
                        print(f"Reached budget cap (${args.max_budget_usd:.4f}). Stopping.")
                        break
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
                        direction=decision.dir,
                        say=decision.say,
                        target=decision.target,
                        item=decision.item,
                        structure=decision.structure,
                        note=decision.note,
                        memory=decision.memory,
                    )
                    actions_done += 1
                    policy.commit_turn(obs, decision, result.outcome)
                    logger.write_step(obs, decision, result)
                    env = result.environment
                    say_str = f' | say="{decision.say}"' if decision.say else ""
                    plan_str = f" | plan={decision.plan}" if decision.plan else ""
                    dir_str = f"({decision.dir})" if decision.dir else ""
                    print(
                        f"[{result.clock} | {env['season']}/{env['weather']} {env['temperature_c']:4.1f}C] "
                        f"{ag.name:7s} {decision.action + dir_str:18s} | HP={ag.health:5.1f} F={ag.food:5.1f} "
                        f"W={ag.water:5.1f} E={ag.energy:5.1f} (w{ag.wood}/s{ag.stone}/sd{ag.seeds}) | "
                        f"{result.outcome}{say_str}{plan_str} | {decision.latency_ms:5.0f}ms | {decision.reasoning}"
                    )
            except KeyboardInterrupt:
                logger.set_status("interrupted")
                print("\nStopped by user.")
        print(f"Saved trajectory log to {log_path}" if log_path.exists() else "No events recorded; skipped log file.")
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
