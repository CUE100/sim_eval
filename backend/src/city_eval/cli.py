from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from city_eval.sim.agent import DEFAULT_GOAL, AgentState, SimulationEngine
from city_eval.sim.analyzer import analyze_run, format_report
from city_eval.sim.baselines import GreedySurvivalPolicy, RandomPolicy
from city_eval.sim.bench import format_benchmark_csv, format_benchmark_markdown, run_benchmark
from city_eval.sim.checkpoint import load_checkpoint, save_checkpoint
from city_eval.sim.cognition import AgentMemory
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, DEFAULT_MODEL, GeminiPolicy, build_world_reference
from city_eval.sim.heartbeat import HeartbeatWriter
from city_eval.sim.logger import TrajectoryLogger
from city_eval.sim.web_server import serve_dashboard
from city_eval.world.climate import DAYS_PER_SEASON
from city_eval.world.generator import generate_world
from city_eval.world.scenarios import SCENARIOS, build_scenario_world
from city_eval.world.types import WorldConfig

_SEASON_OFFSETS: dict[str, int] = {"spring": 0, "summer": 1, "autumn": 2, "winter": 3}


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
    run_cmd.add_argument("--max-runtime-hours", type=float, default=0.0, help="Stop cleanly after N real hours (0 = off; e.g. 72 for 3 days).")
    run_cmd.add_argument("--max-budget-usd", type=float, default=0.0, help="Stop if est. API cost reaches cap (0 = off).")
    run_cmd.add_argument("--max-rpd", type=int, default=0, help="Local requests-per-day pacing cap per agent (0 = off).")
    run_cmd.add_argument("--model", type=str, default=DEFAULT_MODEL)
    run_cmd.add_argument("--fallback-models", nargs="*", default=[])
    run_cmd.add_argument("--quota-sleep-s", type=float, default=0.0, help="Sleep seconds if all models hit daily quota (0 = fail fast).")
    run_cmd.add_argument("--retry-wait-s", type=float, default=60.0, help="On any API/key failure, pause time & retry after N seconds (0 = fail fast).")
    run_cmd.add_argument("--max-consecutive-failures", type=int, default=0, help="Stop cleanly after N consecutive failed turns (0 = keep retrying).")
    run_cmd.add_argument("--days-per-season", type=int, default=DAYS_PER_SEASON)
    run_cmd.add_argument("--start-season", choices=tuple(_SEASON_OFFSETS.keys()), default="spring")
    run_cmd.add_argument("--no-regrowth", action="store_true")
    run_cmd.add_argument("--max-lifespan-days", type=float, default=0.0, help="Optional old-age mortality in in-game days (0 = immortal).")
    run_cmd.add_argument("--respawn-on-death", action="store_true", help="Replace deceased agents with empty-handed next-gen newcomers.")
    run_cmd.add_argument("--checkpoint", type=Path, default=None, help="Path for periodic atomic checkpoint JSON.")
    run_cmd.add_argument("--checkpoint-every", type=int, default=25)
    run_cmd.add_argument("--resume", type=Path, default=None, help="Resume from an existing checkpoint JSON.")
    run_cmd.add_argument("--rotate-every", type=int, default=0, help="Rotate log file every N events (0 = single file).")
    run_cmd.add_argument("--status-file", type=Path, default=None, help="Write atomic status.json heartbeat here.")
    run_cmd.add_argument("--webhook-url", type=str, default=None, help="Optional webhook URL for death/cap/error alerts.")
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

    serve_cmd = subparsers.add_parser("serve", help="Host a live visual web dashboard for headless runs.")
    serve_cmd.add_argument("--runs-dir", type=Path, default=Path("runs"))
    serve_cmd.add_argument("--status-file", type=Path, default=None)
    serve_cmd.add_argument("--host", type=str, default="0.0.0.0")
    serve_cmd.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    serve_cmd.add_argument("--token", type=str, default=os.environ.get("DASHBOARD_TOKEN", ""))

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

    if args.command == "serve":
        serve_dashboard(
            runs_dir=args.runs_dir,
            status_file=args.status_file or (args.runs_dir / "status.json"),
            host=args.host,
            port=args.port,
            auth_token=args.token,
        )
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
        think_lvl = None if args.thinking.strip().upper() in ("OFF", "NONE", "") else args.thinking.strip().upper()
        goal = "" if args.no_goal else args.goal
        include_possible = not args.no_possible_actions
        include_other_inv = not args.no_other_inventory
        include_legend = not args.no_legend
        allow_say = not args.no_say
        use_cognition = not args.no_cognition
        compact_obs = not args.verbose_obs

        def _make_policy(aid: str, idx: int, seed_val: int) -> Any:
            if args.policy == "random":
                return RandomPolicy(seed=seed_val + idx * 101)
            if args.policy == "greedy":
                return GreedySurvivalPolicy(seed=seed_val + idx * 101)
            cog = AgentMemory(reflect_every=max(1, args.reflect_every)) if use_cognition else None
            return GeminiPolicy(
                model=args.model,
                temperature=args.temperature,
                thinking_level=think_lvl,
                min_interval_s=args.min_interval,
                include_possible_actions=include_possible,
                allow_say=allow_say,
                log_prompts=args.log_prompts,
                cognition=cog,
                fallback_models=list(args.fallback_models or []),
                quota_sleep_s=args.quota_sleep_s,
                max_rpd=args.max_rpd,
            )

        actions_done = 0
        turn_idx = 0
        prior_cost_usd = 0.0
        scenario_name = args.scenario

        if args.resume is not None:
            def _factory(aid: str, pd: dict[str, Any]) -> Any:
                idx = int(aid.split("_")[-1]) if "_" in aid and aid.split("_")[-1].isdigit() else 0
                return _make_policy(aid, idx, args.seed)

            engine, policies, meta = load_checkpoint(args.resume, policy_factory=_factory)
            world = engine.world
            cfg = world.config
            agents = [engine.get_agent(aid) for aid in engine.agent_order]
            scenario_name = str(meta.get("scenario", args.scenario))
            actions_done = int(meta.get("actions_done", 0))
            turn_idx = int(meta.get("turn_idx", 0))
            prior_cost_usd = float(meta.get("total_cost_usd", 0.0))
            print(f"Resumed {args.resume} at action {actions_done}, clock={engine.current_environment().clock}")
        else:
            world, spawns = build_scenario_world(
                args.scenario,
                seed=args.seed,
                width=args.width,
                height=args.height,
                agents=max(1, args.agents),
            )
            cfg = world.config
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
                days_per_season=max(1, args.days_per_season),
                season_offset=_SEASON_OFFSETS[args.start_season],
                enable_regrowth=not args.no_regrowth,
                max_lifespan_days=args.max_lifespan_days,
                respawn_on_death=args.respawn_on_death,
            )
            policies = {ag.agent_id: _make_policy(ag.agent_id, i, cfg.seed) for i, ag in enumerate(agents)}

        model_label = policies[agents[0].agent_id].model
        system_prompt = (
            build_world_reference(include_possible_actions=include_possible, allow_say=allow_say)
            if args.policy == "gemini"
            else None
        )
        experiment_config = {
            "scenario": scenario_name,
            "policy": args.policy,
            "model": model_label,
            "fallback_models": list(args.fallback_models or []),
            "retry_wait_s": args.retry_wait_s,
            "max_consecutive_failures": args.max_consecutive_failures,
            "temperature": args.temperature,
            "thinking_level": think_lvl,
            "min_interval_s": args.min_interval,
            "max_actions": args.max_actions,
            "max_runtime_hours": args.max_runtime_hours,
            "max_budget_usd": args.max_budget_usd,
            "days_per_season": engine.days_per_season,
            "start_season": args.start_season,
            "enable_regrowth": engine.enable_regrowth,
            "max_lifespan_days": engine.max_lifespan_days,
            "respawn_on_death": engine.respawn_on_death,
            "goal": goal,
            "include_possible_actions": include_possible,
            "include_other_inventory": include_other_inv,
            "include_legend": include_legend,
            "allow_say": allow_say,
            "use_cognition": use_cognition,
            "reflect_every": args.reflect_every,
            "compact_obs": compact_obs,
            "log_prompts": args.log_prompts,
            "resumed_from": str(args.resume) if args.resume else None,
        }
        log_path = args.out or _default_log_path(cfg.seed)
        ckpt_path = args.checkpoint
        heartbeat = HeartbeatWriter(args.status_file, webhook_url=args.webhook_url)
        run_started_mono = time.monotonic()

        if not args.headless:
            from viewer.window import launch_live_run_window

            launch_live_run_window(
                engine,
                policies,
                max_actions=args.max_actions,
                max_budget_usd=args.max_budget_usd,
                retry_wait_s=args.retry_wait_s,
                log_path=log_path,
                experiment_config=experiment_config,
                system_prompt=system_prompt,
                include_full_world=args.full_world_header,
            )
            print(f"Saved trajectory log to {log_path}" if log_path.exists() else "No events recorded; skipped log file.")
            return 0

        last_error = ""
        final_status = "completed"
        paused_total_s = 0.0
        consecutive_failures = 0
        retry_wait_s = max(0.0, float(args.retry_wait_s))
        max_failures = max(0, int(args.max_consecutive_failures))
        with TrajectoryLogger(log_path, include_full_world=args.full_world_header, rotate_every=args.rotate_every) as logger:
            logger.write_header(
                world,
                [engine.get_agent(aid) for aid in engine.agent_order],
                model_label,
                experiment_config=experiment_config,
                system_prompt=system_prompt,
            )
            heartbeat.notify(f"city_eval started: scenario={scenario_name} seed={cfg.seed} agents={len(engine.agent_order)} model={model_label}")
            try:
                while (engine.any_alive() or engine.respawn_on_death) and (
                    args.max_actions <= 0 or actions_done < args.max_actions
                ):
                    elapsed_h = max(0.0, time.monotonic() - run_started_mono - paused_total_s) / 3600.0
                    if args.max_runtime_hours > 0.0 and elapsed_h >= args.max_runtime_hours:
                        final_status = "max_runtime_reached"
                        logger.set_status(final_status)
                        msg = f"Reached max runtime ({args.max_runtime_hours:.2f}h) after {actions_done} actions."
                        print(msg)
                        heartbeat.notify(msg)
                        break
                    total_cost = prior_cost_usd + logger.total_cost_usd
                    if args.max_budget_usd > 0.0 and total_cost >= args.max_budget_usd:
                        final_status = "budget_cap_reached"
                        logger.set_status(final_status)
                        msg = f"Reached budget cap (${args.max_budget_usd:.4f}) after {actions_done} actions."
                        print(msg)
                        heartbeat.notify(msg)
                        break

                    # Handle generational respawns before picking next turn.
                    respawned = engine.maybe_respawn_dead_agents()
                    for rid in respawned:
                        idx_r = engine.agent_order.index(rid)
                        policies[rid] = _make_policy(rid, idx_r, cfg.seed + engine.generation_counter * 17)
                        print(f"[GEN {engine.get_agent(rid).generation}] Spawned newcomer {engine.get_agent(rid).name}")
                        heartbeat.notify(f"Newcomer spawned: {engine.get_agent(rid).name} (gen {engine.get_agent(rid).generation})")

                    aid = engine.agent_order[turn_idx % len(engine.agent_order)]
                    turn_idx += 1
                    ag = engine.get_agent(aid)
                    if not ag.alive:
                        continue
                    policy = policies[aid]
                    obs = engine.build_observation(aid)
                    while True:
                        try:
                            decision = policy.decide(obs)
                            consecutive_failures = 0
                            last_error = ""
                            break
                        except Exception as exc:
                            if retry_wait_s <= 0.0:
                                raise
                            consecutive_failures += 1
                            last_error = str(exc)
                            total_cost = prior_cost_usd + logger.total_cost_usd
                            if ckpt_path is not None:
                                save_checkpoint(
                                    ckpt_path,
                                    engine,
                                    policies,
                                    scenario=scenario_name,
                                    actions_done=actions_done,
                                    turn_idx=turn_idx - 1,
                                    total_cost_usd=total_cost,
                                    experiment_config=experiment_config,
                                )
                            cur_e = engine.current_environment()
                            if max_failures > 0 and consecutive_failures >= max_failures:
                                final_status = "error"
                                logger.set_status(final_status)
                                stop_msg = (
                                    f"Stopped cleanly after {consecutive_failures} consecutive API failures: "
                                    f"{last_error[:200]}"
                                )
                                print(stop_msg)
                                heartbeat.notify(stop_msg)
                                raise
                            heartbeat.write(
                                status="paused_retry",
                                actions_done=actions_done,
                                alive_count=sum(1 for a in engine.agents.values() if a.alive),
                                total_agents=len(engine.agent_order),
                                generation=engine.generation_counter,
                                world_clock=cur_e.clock,
                                season=cur_e.season.value,
                                weather=cur_e.weather.value,
                                model=policy.model,
                                est_cost_usd=total_cost,
                                last_error=last_error,
                            )
                            if consecutive_failures == 1:
                                heartbeat.notify(
                                    f"city_eval paused (clock frozen at {cur_e.clock}), retrying every {retry_wait_s:.0f}s: {last_error[:180]}"
                                )
                            print(
                                f"[PAUSED @ {cur_e.clock}] API/key error (failure #{consecutive_failures}): "
                                f"{last_error[:180]} | sim time & runtime timer frozen; retrying in {retry_wait_s:.0f}s..."
                            )
                            pause_started = time.monotonic()
                            try:
                                time.sleep(retry_wait_s)
                            finally:
                                paused_total_s += max(0.0, time.monotonic() - pause_started)
                            reload_fn = getattr(policy, "reload_api_key", None)
                            if callable(reload_fn) and reload_fn():
                                print("[PAUSED] Detected updated GEMINI_API_KEY in .env; retrying with new key.")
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
                    if not ag.alive:
                        heartbeat.notify(f"{ag.name} (gen {ag.generation}) died: {result.outcome}")
                    for pd in result.passive_deaths:
                        heartbeat.notify(f"{pd['name']} died: {pd['cause']}")

                    say_str = f' | say="{decision.say}"' if decision.say else ""
                    plan_str = f" | plan={decision.plan}" if decision.plan else ""
                    dir_str = f"({decision.dir})" if decision.dir else ""
                    print(
                        f"[{result.clock} | {env['season']}/{env['weather']} {env['temperature_c']:4.1f}C] "
                        f"{ag.name:7s}(g{ag.generation}) {decision.action + dir_str:16s} | HP={ag.health:5.1f} F={ag.food:5.1f} "
                        f"W={ag.water:5.1f} E={ag.energy:5.1f} | "
                        f"{result.outcome}{say_str}{plan_str} | {decision.latency_ms:5.0f}ms"
                    )
                    total_cost = prior_cost_usd + logger.total_cost_usd
                    heartbeat.write(
                        status="running",
                        actions_done=actions_done,
                        alive_count=sum(1 for a in engine.agents.values() if a.alive),
                        total_agents=len(engine.agent_order),
                        generation=engine.generation_counter,
                        world_clock=result.clock,
                        season=str(env["season"]),
                        weather=str(env["weather"]),
                        model=decision.model,
                        est_cost_usd=total_cost,
                        last_error=last_error,
                    )
                    if ckpt_path is not None and args.checkpoint_every > 0 and actions_done % args.checkpoint_every == 0:
                        save_checkpoint(
                            ckpt_path,
                            engine,
                            policies,
                            scenario=scenario_name,
                            actions_done=actions_done,
                            turn_idx=turn_idx,
                            total_cost_usd=total_cost,
                            experiment_config=experiment_config,
                        )
            except KeyboardInterrupt:
                final_status = "interrupted"
                logger.set_status(final_status)
                print("\nStopped by user.")
            except Exception as exc:
                final_status = "error"
                last_error = str(exc)
                logger.set_status(final_status)
                heartbeat.notify(f"city_eval error after {actions_done} actions: {last_error[:200]}")
                raise
            finally:
                total_cost = prior_cost_usd + logger.total_cost_usd
                if ckpt_path is not None:
                    save_checkpoint(
                        ckpt_path,
                        engine,
                        policies,
                        scenario=scenario_name,
                        actions_done=actions_done,
                        turn_idx=turn_idx,
                        total_cost_usd=total_cost,
                        experiment_config=experiment_config,
                    )
                cur_e = engine.current_environment()
                heartbeat.write(
                    status=final_status,
                    actions_done=actions_done,
                    alive_count=sum(1 for a in engine.agents.values() if a.alive),
                    total_agents=len(engine.agent_order),
                    generation=engine.generation_counter,
                    world_clock=cur_e.clock,
                    season=cur_e.season.value,
                    weather=cur_e.weather.value,
                    model=policies[engine.agent_order[0]].model,
                    est_cost_usd=total_cost,
                    last_error=last_error,
                )
        print(f"Saved trajectory log to {logger.path}" if logger.path.exists() else "No events recorded; skipped log file.")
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
