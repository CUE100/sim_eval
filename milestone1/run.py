from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from milestone1.engine.policy import DEFAULT_MODEL, GeminiAgentPolicy
from milestone1.engine.registry import load_registry
from milestone1.engine.sim import RunLogger, Simulation
from milestone1.engine.world import create_world


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="milestone1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--agents", type=int, default=1)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--start-hour", type=float, default=16.0)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--thinking", type=str, default="LOW")
    parser.add_argument("--min-interval", type=float, default=2.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--show-map", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    registry = load_registry()
    world = create_world(
        registry,
        width=args.size,
        height=args.size,
        seed=args.seed,
        agent_count=max(1, args.agents),
        start_hour=args.start_hour,
    )
    sim = Simulation(world, registry)
    think = None if args.thinking.strip().upper() in ("OFF", "NONE", "") else args.thinking.strip().upper()
    policies = {
        aid: GeminiAgentPolicy(model=args.model, thinking_level=think, min_interval_s=args.min_interval)
        for aid in world.agent_order
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = args.out or (Path("milestone1/runs") / f"m1_{stamp}_seed{args.seed}.jsonl")

    if not args.headless:
        from milestone1.viewer import launch_visual_run

        launch_visual_run(sim, policies, steps=args.steps, log_path=log_path)
        print(f"Saved log to {log_path}")
        return 0

    with RunLogger(log_path) as logger:
        logger.write(
            {
                "type": "init",
                "seed": args.seed,
                "size": args.size,
                "model": args.model,
                "agents": [a.to_dict() for a in world.agents.values()],
            }
        )
        try:
            for _ in range(args.steps):
                if not sim.any_alive():
                    break
                observations = {aid: sim.build_observation(aid) for aid in world.agent_order if world.agents[aid].alive}
                decisions: dict[str, dict] = {}
                for aid, obs in observations.items():
                    decisions[aid] = policies[aid].decide(obs)

                record = sim.step_all(decisions)
                for aid, dec in decisions.items():
                    out = record.outcomes[aid]
                    policies[aid].commit(observations[aid], dec, out["outcome"])

                logger.write({"type": "step", "record": record.to_dict(), "decisions": decisions})

                w = record.weather
                print(f"\n[{record.clock} | {w['weather']} | ambient {w['ambient_temp_c']}C | wind {w['wind_speed']}]")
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
            print("\nStopped.")

    print(f"Saved log to {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
