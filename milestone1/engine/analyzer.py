from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

from milestone1.engine.sim import load_run_full


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    i = min(len(vals) - 1, max(0, int(round((p / 100.0) * (len(vals) - 1)))))
    return vals[i]


def analyze_m1_run(path: Path) -> dict[str, Any]:
    init_rec, steps, footer = load_run_full(path)
    verbs = collections.Counter()
    ok_verbs = collections.Counter()
    failures = collections.Counter()
    parse_failures = 0
    thinking_downgrades = 0
    combines = 0
    places = 0
    drops = 0
    gives = 0
    prompt_tokens = 0
    output_tokens = 0
    thoughts_tokens = 0
    est_cost = 0.0
    latencies: list[float] = []

    for st in steps:
        decs = st.get("decisions") or {}
        outs = (st.get("record") or {}).get("outcomes") or {}
        for aid, dec in decs.items():
            v = str(dec.get("verb") or "unknown")
            verbs[v] += 1
            if not dec.get("parse_ok", True):
                parse_failures += 1
            if dec.get("thinking_downgraded"):
                thinking_downgrades += 1
            out = outs.get(aid) or {}
            if out.get("ok"):
                ok_verbs[v] += 1
                if v == "combine":
                    combines += 1
                elif v == "place":
                    places += 1
                elif v == "drop":
                    drops += 1
                elif v == "give":
                    gives += 1
            else:
                failures[str(out.get("outcome") or "failed")] += 1
            prompt_tokens += int(dec.get("prompt_tokens") or 0)
            output_tokens += int(dec.get("output_tokens") or 0)
            thoughts_tokens += int(dec.get("thoughts_tokens") or 0)
            est_cost += float(dec.get("est_cost_usd") or 0.0)
            if dec.get("latency_ms") is not None:
                latencies.append(float(dec["latency_ms"]))

    latencies.sort()
    total_dec = sum(verbs.values())
    total_ok = sum(ok_verbs.values())
    return {
        "file": str(path),
        "schema_version": init_rec.get("schema_version", "legacy"),
        "seed": init_rec.get("seed"),
        "model": init_rec.get("model", "unknown"),
        "status": (footer or {}).get("status", "unknown"),
        "steps": len(steps),
        "decisions": total_dec,
        "success_rate": round(total_ok / total_dec, 4) if total_dec else 0.0,
        "parse_failures": parse_failures,
        "thinking_downgrades": thinking_downgrades,
        "combines_ok": combines,
        "places_ok": places,
        "drops_ok": drops,
        "gives_ok": gives,
        "verbs": dict(verbs.most_common()),
        "top_failures": dict(failures.most_common(8)),
        "prompt_tokens_total": prompt_tokens,
        "output_tokens_total": output_tokens,
        "thoughts_tokens_total": thoughts_tokens,
        "estimated_cost_usd": round(est_cost, 6),
        "latency_ms_p50": round(_pct(latencies, 50), 1),
        "latency_ms_p95": round(_pct(latencies, 95), 1),
    }


def format_m1_report(st: dict[str, Any]) -> str:
    lines = [
        f"Milestone1 Run: {st['file']} (schema={st['schema_version']}, status={st['status']})",
        f"  seed={st['seed']} | model={st['model']} | steps={st['steps']} | success_rate={st['success_rate']:.1%}",
        f"  emergent: combines={st['combines_ok']} places={st['places_ok']} drops={st['drops_ok']} gives={st['gives_ok']}",
        f"  parse_failures={st['parse_failures']} | thinking_downgrades={st['thinking_downgrades']}",
        f"  tokens: prompt={st['prompt_tokens_total']} output={st['output_tokens_total']} thoughts={st['thoughts_tokens_total']} est_cost=${st['estimated_cost_usd']:.5f}",
        f"  latency: p50={st['latency_ms_p50']:.0f}ms | p95={st['latency_ms_p95']:.0f}ms",
        f"  verbs: {st['verbs']}",
    ]
    if st["top_failures"]:
        lines.append(f"  top_failures: {st['top_failures']}")
    return "\n".join(lines)
