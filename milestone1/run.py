from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from milestone1.engine.analyzer import analyze_m1_run, format_m1_report
from milestone1.engine.baselines import GreedyM1Policy, RandomM1Policy
from milestone1.engine.policy import DEFAULT_MODEL, GeminiAgentPolicy, build_world_interface
from milestone1.engine.registry import load_registry
from milestone1.engine.sim import RunLogger, Simulation
from milestone1.engine.world import create_world


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="milestone1")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run")
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--size", type=int, default=24)
    run_p.add_argument("--agents", type=int, default=1)
    run_p.add_argument("--steps", type=int, default=60)
    run_p.add_argument("--start-hour", type=float, default=16.0)
    run_p.add_argument("--policy", choices=("gemini", "random", "greedy"), default="gemini")
    run_p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    run_p.add_argument("--thinking", type=str, default="LOW")
    run_p.add_argument("--min-interval", type=float, default=2.0)
    run_p.add_argument("--max-budget-usd", type=float, default=0.0)
    run_p.add_argument("--no-possible-actions", action="store_true")
    run_p.add_argument("--no-other-inventory", action="store_true")
    run_p.add_argument("--no-legend", action="store_true")
    run_p.add_argument("--no-say", action="store_true")
    run_p.add_argument("--log-prompts", action="store_true")
    run_p.add_argument("--headless", action="store_true")
    run_p.add_argument("--show-map", action="store_true")
    run_p.add_argument("--out", type=Path, default=None)

    replay_p = sub.add_parser("replay")
    replay_p.add_argument("--log", type=Path, required=True)

    analyze_p = sub.add_parser("analyze")
    analyze_p.add_argument("logs", type=Path, nargs="+")
    analyze_p.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Keep `python -m milestone1.run --seed 42` backward compatible.
    if not raw_argv or raw_argv[0] not in ("run", "replay", "analyze", "-h", "--help"):
        raw_argv = ["run", *raw_argv]
    args = _build_parser().parse_args(raw_argv)

    if args.command == "replay":
        from milestone1.viewer import launch_replay_window

        launch_replay_window(args.log)
        return 0

    if args.command == "analyze":
        results = [analyze_m1_run(p) for p in args.logs]
        if args.json:
            print(json.dumps(results if len(results) > 1 else results[0], indent=2))
        else:
            for idx, st in enumerate(results):
                if idx:
                    print()
                print(format_m1_report(st))
        return 0

    include_possible = not args.no_possible_actions
    include_other_inv = not args.no_other_inventory
    include_legend = not args.no_legend
    allow_say = not args.no_say

    registry = load_registry()
    world = create_world(
        registry,
        width=args.size,
        height=args.size,
        seed=args.seed,
        agent_count=max(1, args.agents),
        start_hour=args.start_hour,
    )
    sim = Simulation(
        world,
        registry,
        include_possible_actions=include_possible,
        include_other_inventory=include_other_inv,
        include_legend=include_legend,
        allow_say=allow_say,
    )
    think = None if args.thinking.strip().upper() in ("OFF", "NONE", "") else args.thinking.strip().upper()
    policies: dict[str, Any] = {}
    for idx, aid in enumerate(world.agent_order):
        if args.policy == "random":
            policies[aid] = RandomM1Policy(seed=args.seed + idx * 101)
        elif args.policy == "greedy":
            policies[aid] = GreedyM1Policy(seed=args.seed + idx * 101)
        else:
            policies[aid] = GeminiAgentPolicy(
                model=args.model,
                thinking_level=think,
                min_interval_s=args.min_interval,
                include_possible_actions=include_possible,
                allow_say=allow_say,
                log_prompts=args.log_prompts,
            )

    model_label = policies[world.agent_order[0]].model
    system_prompt = (
        build_world_interface(include_possible_actions=include_possible, allow_say=allow_say)
        if args.policy == "gemini"
        else None
    )
    exp_cfg = {
        "policy": args.policy,
        "model": model_label,
        "thinking_level": think,
        "min_interval_s": args.min_interval,
        "steps": args.steps,
        "max_budget_usd": args.max_budget_usd,
        "include_possible_actions": include_possible,
        "include_other_inventory": include_other_inv,
        "include_legend": include_legend,
        "allow_say": allow_say,
        "log_prompts": args.log_prompts,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = args.out or (Path("milestone1/runs") / f"m1_{stamp}_seed{args.seed}.jsonl")

    if not args.headless:
        from milestone1.viewer import launch_visual_run

        launch_visual_run(
            sim,
            policies,
            steps=args.steps,
            max_budget_usd=args.max_budget_usd,
            log_path=log_path,
            experiment_config=exp_cfg,
            system_prompt=system_prompt,
        )
        print(f"Saved log to {log_path}" if log_path.exists() else "No steps recorded; skipped log file.")
        return 0

    with RunLogger(log_path) as logger:
        logger.write(
            {
                "type": "init",
                "seed": args.seed,
                "size": args.size,
                "start_hour": args.start_hour,
                "model": model_label,
                "world_hash": world.content_hash(),
                "initial_cells": world.snapshot_cells(),
                "experiment_config": exp_cfg,
                "system_prompt": system_prompt,
                "agents": [a.to_dict() for a in world.agents.values()],
            }
        )
        try:
            for _ in range(args.steps):
                if not sim.any_alive():
                    break
                if args.max_budget_usd > 0.0 and logger.total_cost_usd >= args.max_budget_usd:
                    logger.set_status("budget_cap_reached")
                    print(f"Reached budget cap (${args.max_budget_usd:.4f}). Stopping.")
                    break
                observations = {aid: sim.build_observation(aid) for aid in world.agent_order if world.agents[aid].alive}
                decisions: dict[str, dict[str, Any]] = {}
                for aid, obs in observations.items():
                    decisions[aid] = policies[aid].decide(obs)

                record = sim.step_all(decisions)
                for aid, dec in decisions.items():
                    out = record.outcomes[aid]
                    policies[aid].commit(observations[aid], dec, out["outcome"])

                logger.write({"type": "step", "record": record.to_dict(), "decisions": decisions})

                w = record.weather
                print(f"\n[{record.clock} | {w['weather']} | ambient {w['ambient_temp_c']}C | wind {w['wind_speed']}@{w['wind_dir_deg']}°]")
                for aid, out in record.outcomes.items():
                    ag = world.agents[aid]
                    dec = decisions[aid]
                    say_txt = f' say="{out["say"]}"' if out["say"] else ""
                    print(
                        f"  {ag.name}: {dec.get('verb')} ({out['outcome']}) | "
                        f"local={out['local_temp_c']}C exp={out['wind_exposure']} | "
                        f"HP={ag.health:.1f} F={ag.food:.1f} W={ag.water:.1f} E={ag.energy:.1f} "
                        f"inv={ag.inventory} | {dec.get('latency_ms', 0):.0f}ms{say_txt}"
                    )
                    print(f"    thought: {dec.get('reasoning', '')}")
                if args.show_map:
                    print(sim.render_ascii())
        except KeyboardInterrupt:
            logger.set_status("interrupted")
            print("\nStopped.")

    print(f"Saved log to {log_path}" if log_path.exists() else "No steps recorded; skipped log file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
