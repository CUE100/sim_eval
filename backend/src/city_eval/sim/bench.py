from __future__ import annotations

import csv
import io
import time
from typing import Any

from city_eval import ENV_VERSION
from city_eval.sim.agent import AgentState, SimulationEngine
from city_eval.sim.baselines import GreedySurvivalPolicy, RandomPolicy
from city_eval.sim.cognition import AgentMemory
from city_eval.sim.gemini_policy import DEFAULT_MODEL, GeminiPolicy, estimate_cost_usd
from city_eval.world.scenarios import build_scenario_world


def run_benchmark(
    *,
    scenario: str = "balanced",
    seeds: list[int] | None = None,
    policies: list[str] | None = None,
    agents: int = 2,
    max_actions: int = 60,
    model: str = DEFAULT_MODEL,
    goal: str = "",
    thinking_level: str | None = "LOW",
    include_possible_actions: bool = True,
    allow_say: bool = True,
) -> list[dict[str, Any]]:
    seed_list = seeds or [42, 7]
    policy_list = policies or ["random", "greedy"]
    rows: list[dict[str, Any]] = []

    for pol_name in policy_list:
        for seed in seed_list:
            world, spawns = build_scenario_world(scenario, seed=seed, agents=agents)
            agent_objs = [
                AgentState(agent_id=f"agent_{i + 1}", name=f"Agent-{i + 1}", x=sx, y=sy, goal=goal)
                for i, (sx, sy) in enumerate(spawns)
            ]
            eng = SimulationEngine(
                world,
                agent_objs,
                include_possible_actions=include_possible_actions,
                allow_say=allow_say,
            )
            pol_map: dict[str, Any] = {}
            for i, ag in enumerate(agent_objs):
                if pol_name == "random":
                    pol_map[ag.agent_id] = RandomPolicy(seed=seed + i * 101)
                elif pol_name == "greedy":
                    pol_map[ag.agent_id] = GreedySurvivalPolicy(seed=seed + i * 101)
                elif pol_name == "gemini":
                    pol_map[ag.agent_id] = GeminiPolicy(
                        model=model,
                        thinking_level=thinking_level,
                        include_possible_actions=include_possible_actions,
                        allow_say=allow_say,
                        cognition=AgentMemory(),
                    )
                else:
                    raise ValueError(f"Unknown policy '{pol_name}'")

            t0 = time.monotonic()
            actions_done = 0
            turn_idx = 0
            est_cost = 0.0
            latencies: list[float] = []
            while eng.any_alive() and actions_done < max_actions:
                aid = eng.agent_order[turn_idx % len(eng.agent_order)]
                turn_idx += 1
                ag = eng.get_agent(aid)
                if not ag.alive:
                    continue
                obs = eng.build_observation(aid)
                dec = pol_map[aid].decide(obs)
                res = eng.step(
                    dec.action,
                    agent_id=aid,
                    direction=dec.dir,
                    say=dec.say,
                    target=dec.target,
                    item=dec.item,
                    structure=dec.structure,
                    note=dec.note,
                    memory=dec.memory,
                )
                pol_map[aid].commit_turn(obs, dec, res.outcome)
                actions_done += 1
                est_cost += estimate_cost_usd(dec.model, dec.prompt_tokens, dec.output_tokens, dec.thoughts_tokens)
                latencies.append(dec.latency_ms)

            latencies.sort()
            p50 = latencies[len(latencies) // 2] if latencies else 0.0
            alive_end = sum(1 for a in eng.agents.values() if a.alive)
            ms = eng.metrics.values()
            rows.append(
                {
                    "env_version": ENV_VERSION,
                    "scenario": scenario,
                    "policy": pol_name if pol_name != "gemini" else model,
                    "seed": seed,
                    "actions": actions_done,
                    "alive_end": f"{alive_end}/{len(agent_objs)}",
                    "crafted": sum(m.items_crafted for m in ms),
                    "built": sum(m.structures_built for m in ms),
                    "fires": sum(m.fires_built for m in ms),
                    "shelters": sum(m.shelters_built for m in ms),
                    "given": sum(m.items_given for m in ms),
                    "stashed": sum(m.items_stashed for m in ms),
                    "markers": sum(m.markers_placed for m in ms),
                    "alone_suppressed": sum(m.alone_speech_suppressed for m in ms),
                    "invalid": sum(m.invalid_actions for m in ms),
                    "cost_usd": round(est_cost, 5),
                    "p50_ms": round(p50, 1),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                }
            )
    return rows


def format_benchmark_markdown(rows: list[dict[str, Any]]) -> str:
    cols = [
        "scenario",
        "policy",
        "seed",
        "actions",
        "alive_end",
        "crafted",
        "built",
        "given",
        "stashed",
        "markers",
        "invalid",
        "cost_usd",
        "p50_ms",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def format_benchmark_csv(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()
