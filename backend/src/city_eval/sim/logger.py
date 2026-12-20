"""Structured JSONL trajectory logger and loader for multi-agent continuous-time behavioral evals."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from city_eval.sim.agent import AgentState, StepResult
from city_eval.sim.gemini_policy import PolicyDecision
from city_eval.world.types import WorldState


class TrajectoryLogger:
    """Writes one JSON object per line: header first, then one event record per executed action."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")

    def write_header(self, world: WorldState, agents: AgentState | list[AgentState], model: str) -> None:
        agent_list = [agents] if isinstance(agents, AgentState) else list(agents)
        record = {
            "type": "run_header",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "world": world.to_dict(),
            "agents_init": [a.to_dict() for a in agent_list],
        }
        self._write(record)

    def write_step(
        self,
        observation: dict[str, Any],
        decision: PolicyDecision,
        step_result: StepResult,
    ) -> None:
        record = {
            "type": "event",
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "agent_id": step_result.agent_id,
            "world_time_s": round(step_result.world_time_s, 1),
            "clock": step_result.clock,
            "observation": observation,
            "decision": decision.to_dict(),
            "result": step_result.to_dict(),
        }
        self._write(record)

    def _write(self, payload: dict[str, Any]) -> None:
        self._fp.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> TrajectoryLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_trajectory(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a recorded JSONL trajectory into (header, events)."""
    header: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if obj.get("type") == "run_header":
            header = obj
        elif obj.get("type") in ("event", "step"):
            events.append(obj)
    if header is None:
        raise ValueError(f"Trajectory file {path} is missing a run_header record.")
    return header, events
