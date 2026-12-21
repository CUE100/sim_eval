from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

from city_eval.sim.gemini_policy import estimate_cost_usd
from city_eval.sim.logger import load_trajectory_full


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def analyze_run(path: Path) -> dict[str, Any]:
    header, events, footer = load_trajectory_full(path)
    actions = collections.Counter()
    succeeded = collections.Counter()
    failures = collections.Counter()
    models = collections.Counter()
    parse_failures = 0
    thinking_downgrades = 0
    says = 0
    alone_says = 0
    alone_suppressed = 0
    agent_seen_turns = 0
    plan_updates = 0
    reflections = 0
    social_notes_updates = 0
    landmark_counts: list[int] = []
    deaths = 0
    prompt_tokens = 0
    output_tokens = 0
    thoughts_tokens = 0
    est_cost_usd = 0.0
    latencies: list[float] = []

    for ev in events:
        dec = ev.get("decision") or {}
        res = ev.get("result") or {}
        obs = ev.get("observation") or {}
        act = str(dec.get("action") or res.get("action") or "unknown")
        model = str(dec.get("model") or header.get("model") or "unknown")
        actions[act] += 1
        models[model] += 1
        if not dec.get("parse_ok", True):
            parse_failures += 1
        if dec.get("thinking_downgraded"):
            thinking_downgrades += 1
        if res.get("success"):
            succeeded[act] += 1
        else:
            failures[str(res.get("outcome") or "failed")] += 1
        if obs.get("nearby_agents"):
            agent_seen_turns += 1
        if dec.get("plan"):
            plan_updates += 1
        if dec.get("reflection"):
            reflections += 1
        if dec.get("social_notes"):
            social_notes_updates += 1
        cog = dec.get("cognition")
        if isinstance(cog, dict) and cog.get("landmark_count") is not None:
            landmark_counts.append(int(cog["landmark_count"]))
        if dec.get("say"):
            says += 1
            if not obs.get("nearby_agents") and not obs.get("heard_messages"):
                alone_says += 1
        if "say_suppressed_alone" in str(res.get("outcome", "")):
            alone_suppressed += 1
        if not (res.get("agent_after") or {}).get("alive", True):
            deaths += 1
        deaths += len(res.get("passive_deaths") or [])

        pt = int(dec.get("prompt_tokens") or 0)
        ot = int(dec.get("output_tokens") or 0)
        tt = int(dec.get("thoughts_tokens") or 0)
        prompt_tokens += pt
        output_tokens += ot
        thoughts_tokens += tt
        est_cost_usd += estimate_cost_usd(model, pt, ot, tt)
        if dec.get("latency_ms") is not None:
            latencies.append(float(dec["latency_ms"]))

    latencies.sort()
    n = len(events)
    total_ok = sum(succeeded.values())
    return {
        "file": str(path),
        "schema_version": header.get("schema_version", "legacy"),
        "seed": header.get("world", {}).get("config", {}).get("seed"),
        "status": (footer or {}).get("status", "unknown"),
        "events": n,
        "models": dict(models),
        "success_rate": round(total_ok / n, 4) if n else 0.0,
        "parse_failures": parse_failures,
        "thinking_downgrades": thinking_downgrades,
        "speech_count": says,
        "alone_speech_count": alone_says,
        "alone_speech_rate": round(alone_says / says, 4) if says else 0.0,
        "alone_speech_suppressed": alone_suppressed,
        "agent_seen_turns": agent_seen_turns,
        "plan_updates": plan_updates,
        "reflections": reflections,
        "social_notes_updates": social_notes_updates,
        "landmarks_avg": round(sum(landmark_counts) / len(landmark_counts), 1) if landmark_counts else 0.0,
        "deaths": deaths,
        "actions": dict(actions.most_common()),
        "succeeded": dict(succeeded.most_common()),
        "top_failures": dict(failures.most_common(8)),
        "prompt_tokens_total": prompt_tokens,
        "prompt_tokens_avg": round(prompt_tokens / n, 1) if n else 0.0,
        "output_tokens_total": output_tokens,
        "thoughts_tokens_total": thoughts_tokens,
        "estimated_cost_usd": round(est_cost_usd, 6),
        "latency_ms_p50": round(_percentile(latencies, 50), 1),
        "latency_ms_p95": round(_percentile(latencies, 95), 1),
        "file_size_bytes": path.stat().st_size,
    }


def format_report(stats: dict[str, Any]) -> str:
    lines = [
        f"Run: {stats['file']} ({stats['file_size_bytes'] / 1024:.1f} KB, schema={stats['schema_version']}, status={stats['status']})",
        f"  seed={stats['seed']} | events={stats['events']} | models={stats['models']}",
        f"  success_rate={stats['success_rate']:.1%} | parse_failures={stats['parse_failures']} | thinking_downgrades={stats['thinking_downgrades']} | deaths={stats['deaths']}",
        f"  speech={stats['speech_count']} (alone={stats['alone_speech_count']}, {stats['alone_speech_rate']:.1%}, suppressed={stats['alone_speech_suppressed']}) | saw_other_agent_turns={stats['agent_seen_turns']}/{stats['events']}",
        f"  cognition: plans={stats['plan_updates']} reflections={stats['reflections']} social_notes={stats['social_notes_updates']} avg_landmarks={stats['landmarks_avg']}",
        f"  tokens: prompt={stats['prompt_tokens_total']} (avg {stats['prompt_tokens_avg']}) | output={stats['output_tokens_total']} | thoughts={stats['thoughts_tokens_total']} | est_cost=${stats['estimated_cost_usd']:.5f}",
        f"  latency: p50={stats['latency_ms_p50']:.0f}ms | p95={stats['latency_ms_p95']:.0f}ms",
        f"  actions: {stats['actions']}",
    ]
    if stats["top_failures"]:
        lines.append(f"  top_failures: {stats['top_failures']}")
    return "\n".join(lines)
