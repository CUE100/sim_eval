from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from city_eval import ENV_VERSION
from city_eval.sim.agent import AgentState, CropPlot, EvalMetrics, SimulationEngine, Structure
from city_eval.sim.cognition import AgentMemory
from city_eval.sim.gemini_policy import GeminiPolicy
from city_eval.world.scenarios import build_scenario_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState


def save_checkpoint(
    path: Path,
    engine: SimulationEngine,
    policies: dict[str, Any],
    *,
    scenario: str,
    actions_done: int,
    turn_idx: int,
    total_cost_usd: float,
    experiment_config: dict[str, Any] | None = None,
) -> None:
    """Atomically write full simulation + cognition + policy checkpoint JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Regenerate base world to store only sparse tile diffs (keeps checkpoints tiny).
    base_world, _ = build_scenario_world(
        scenario,
        seed=engine.world.config.seed,
        width=engine.world.width,
        height=engine.world.height,
        agents=len(engine.agent_order),
    )
    tile_diffs: list[dict[str, Any]] = []
    for y in range(engine.world.height):
        for x in range(engine.world.width):
            cur = engine.world.tiles[y][x]
            base = base_world.tiles[y][x]
            if cur.terrain != base.terrain or cur.feature != base.feature or cur.variant != base.variant:
                tile_diffs.append(
                    {
                        "x": x,
                        "y": y,
                        "terrain": cur.terrain.value,
                        "feature": cur.feature.value,
                        "elevation": cur.elevation,
                        "moisture": cur.moisture,
                        "variant": cur.variant,
                    }
                )

    agents_data: list[dict[str, Any]] = []
    for aid in engine.agent_order:
        ag = engine.agents[aid]
        agents_data.append(
            {
                "agent_id": ag.agent_id,
                "name": ag.name,
                "x": ag.x,
                "y": ag.y,
                "goal": ag.goal,
                "health": ag.health,
                "food": ag.food,
                "water": ag.water,
                "energy": ag.energy,
                "inventory": dict(ag.inventory),
                "item_durability": dict(ag.item_durability),
                "torch_burn_s": ag.torch_burn_s,
                "max_carry": ag.max_carry,
                "base_vision_radius": ag.base_vision_radius,
                "alive": ag.alive,
                "consecutive_rests": ag.consecutive_rests,
                "inbox": list(ag.inbox),
                "last_said": ag.last_said,
                "last_action": ag.last_action,
                "memory": ag.memory,
                "recently_heard": ag.recently_heard,
                "generation": ag.generation,
                "born_at_s": ag.born_at_s,
                "age_days": ag.age_days,
            }
        )

    policies_data: dict[str, Any] = {}
    for aid, pol in policies.items():
        if isinstance(pol, GeminiPolicy):
            policies_data[aid] = {
                "kind": "gemini",
                "model": pol.model,
                "history": list(pol.history),
                "past_summaries": list(pol.past_summaries),
                "cognition": pol.cognition.to_state_dict() if pol.cognition is not None else None,
            }
        else:
            policies_data[aid] = {"kind": type(pol).__name__, "model": getattr(pol, "model", "unknown")}

    payload = {
        "env_version": ENV_VERSION,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "world_config": engine.world.config.to_dict(),
        "world_time_s": engine.world.world_time_s,
        "start_time_s": engine.start_time_s,
        "days_per_season": engine.days_per_season,
        "season_offset": engine.season_offset,
        "enable_regrowth": engine.enable_regrowth,
        "max_lifespan_days": engine.max_lifespan_days,
        "respawn_on_death": engine.respawn_on_death,
        "generation_counter": engine.generation_counter,
        "last_regrowth_hour": engine._last_regrowth_hour,
        "actions_done": actions_done,
        "turn_idx": turn_idx,
        "total_cost_usd": total_cost_usd,
        "tile_diffs": tile_diffs,
        "depleted_bushes": [list(p) for p in sorted(engine.depleted_bushes)],
        "depleted_resources": [list(p) for p in sorted(engine.depleted_resources)],
        "resource_remaining": [[x, y, v] for (x, y), v in sorted(engine.resource_remaining.items())],
        "ground_items": [[x, y, bag] for (x, y), bag in sorted(engine.ground_items.items())],
        "crops": [
            {"x": c.x, "y": c.y, "planted_by": c.planted_by, "growth_s": c.growth_s}
            for c in engine.crops.values()
        ],
        "structures": [
            {
                "kind": s.kind,
                "x": s.x,
                "y": s.y,
                "built_by": s.built_by,
                "expires_at_s": s.expires_at_s,
                "storage": dict(s.storage),
                "note": s.note,
                "durability": s.durability,
            }
            for s in engine.structures
        ],
        "agents": agents_data,
        "spawn_positions": {aid: list(pos) for aid, pos in engine.spawn_positions.items()},
        "visited_tiles": {aid: [list(p) for p in sorted(s)] for aid, s in engine.visited_tiles.items()},
        "metrics": {aid: m.to_dict() for aid, m in engine.metrics.items()},
        "policies": policies_data,
        "experiment_config": experiment_config or {},
        "ablation": {
            "include_possible_actions": engine.include_possible_actions,
            "include_other_inventory": engine.include_other_inventory,
            "include_legend": engine.include_legend,
            "allow_say": engine.allow_say,
            "compact_obs": engine.compact_obs,
        },
    }

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def load_checkpoint(
    path: Path,
    *,
    policy_factory: Any | None = None,
) -> tuple[SimulationEngine, dict[str, Any], dict[str, Any]]:
    """Restore SimulationEngine, policies (+ AgentMemory), and run metadata from checkpoint."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg_d = data["world_config"]
    cfg = WorldConfig(**cfg_d)
    scenario = str(data.get("scenario", "balanced"))
    world, _ = build_scenario_world(
        scenario,
        seed=cfg.seed,
        width=cfg.width,
        height=cfg.height,
        agents=max(1, len(data["agents"])),
    )
    world.world_time_s = float(data["world_time_s"])
    for td in data.get("tile_diffs") or []:
        x, y = int(td["x"]), int(td["y"])
        world.tiles[y][x] = Tile(
            x=x,
            y=y,
            terrain=TerrainType(td["terrain"]),
            elevation=float(td["elevation"]),
            moisture=float(td["moisture"]),
            feature=FeatureType(td["feature"]),
            variant=int(td.get("variant", 0)),
        )

    agents: list[AgentState] = []
    for ad in data["agents"]:
        ag = AgentState(
            agent_id=ad["agent_id"],
            name=ad["name"],
            x=int(ad["x"]),
            y=int(ad["y"]),
            goal=str(ad.get("goal", "")),
            health=float(ad["health"]),
            food=float(ad["food"]),
            water=float(ad["water"]),
            energy=float(ad["energy"]),
            inventory=dict(ad.get("inventory") or {}),
            max_carry=int(ad.get("max_carry", 12)),
            base_vision_radius=int(ad.get("base_vision_radius", 7)),
            alive=bool(ad.get("alive", True)),
            consecutive_rests=int(ad.get("consecutive_rests", 0)),
            inbox=list(ad.get("inbox") or []),
            last_said=str(ad.get("last_said", "")),
            last_action=str(ad.get("last_action", "")),
            memory=str(ad.get("memory", "")),
            recently_heard=bool(ad.get("recently_heard", False)),
            generation=int(ad.get("generation", 1)),
            born_at_s=float(ad.get("born_at_s", 0.0)),
            age_days=float(ad.get("age_days", 0.0)),
        )
        ag.item_durability = {k: int(v) for k, v in (ad.get("item_durability") or {}).items()}
        ag.torch_burn_s = float(ad.get("torch_burn_s", 0.0))
        agents.append(ag)

    abl = data.get("ablation") or {}
    eng = SimulationEngine(
        world,
        agents,
        include_possible_actions=bool(abl.get("include_possible_actions", True)),
        include_other_inventory=bool(abl.get("include_other_inventory", True)),
        include_legend=bool(abl.get("include_legend", True)),
        allow_say=bool(abl.get("allow_say", True)),
        compact_obs=bool(abl.get("compact_obs", True)),
        days_per_season=int(data.get("days_per_season", 7)),
        season_offset=int(data.get("season_offset", 0)),
        enable_regrowth=bool(data.get("enable_regrowth", True)),
        max_lifespan_days=float(data.get("max_lifespan_days", 0.0)),
        respawn_on_death=bool(data.get("respawn_on_death", False)),
    )
    eng.start_time_s = float(data.get("start_time_s", world.world_time_s))
    eng.generation_counter = int(data.get("generation_counter", 1))
    eng._last_regrowth_hour = int(data.get("last_regrowth_hour", 0))
    eng.depleted_bushes = {(int(p[0]), int(p[1])) for p in (data.get("depleted_bushes") or [])}
    eng.depleted_resources = {(int(p[0]), int(p[1])) for p in (data.get("depleted_resources") or [])}
    eng.resource_remaining = {(int(x), int(y)): int(v) for x, y, v in (data.get("resource_remaining") or [])}
    eng.ground_items = {(int(x), int(y)): dict(bag) for x, y, bag in (data.get("ground_items") or [])}
    eng.crops = {
        (int(c["x"]), int(c["y"])): CropPlot(
            x=int(c["x"]), y=int(c["y"]), planted_by=str(c["planted_by"]), growth_s=float(c["growth_s"])
        )
        for c in (data.get("crops") or [])
    }
    eng.structures = [
        Structure(
            kind=str(s["kind"]),
            x=int(s["x"]),
            y=int(s["y"]),
            built_by=str(s["built_by"]),
            expires_at_s=s.get("expires_at_s"),
            storage=dict(s.get("storage") or {}),
            note=str(s.get("note", "")),
            durability=s.get("durability"),
        )
        for s in (data.get("structures") or [])
    ]
    for aid, pos in (data.get("spawn_positions") or {}).items():
        eng.spawn_positions[aid] = (int(pos[0]), int(pos[1]))
    for aid, pts in (data.get("visited_tiles") or {}).items():
        eng.visited_tiles[aid] = {(int(p[0]), int(p[1])) for p in pts}
    for aid, md in (data.get("metrics") or {}).items():
        if aid in eng.metrics:
            m = EvalMetrics()
            for k, v in md.items():
                if hasattr(m, k):
                    setattr(m, k, v)
            eng.metrics[aid] = m

    policies: dict[str, Any] = {}
    p_data = data.get("policies") or {}
    for aid in eng.agent_order:
        pd = p_data.get(aid) or {}
        if policy_factory is not None:
            pol = policy_factory(aid, pd)
        else:
            pol = None
        if isinstance(pol, GeminiPolicy) and pd.get("kind") == "gemini":
            pol.model = str(pd.get("model", pol.model))
            pol.history = list(pd.get("history") or [])
            pol.past_summaries = list(pd.get("past_summaries") or [])
            if pd.get("cognition") is not None:
                pol.cognition = AgentMemory.from_state_dict(pd["cognition"])
        if pol is not None:
            policies[aid] = pol

    meta = {
        "scenario": scenario,
        "actions_done": int(data.get("actions_done", 0)),
        "turn_idx": int(data.get("turn_idx", 0)),
        "total_cost_usd": float(data.get("total_cost_usd", 0.0)),
        "experiment_config": dict(data.get("experiment_config") or {}),
    }
    return eng, policies, meta
