from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from city_eval import ENV_VERSION
from city_eval.sim.agent import AgentState, StepResult
from city_eval.sim.gemini_policy import PolicyDecision, estimate_cost_usd
from city_eval.world.types import WorldState


def get_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out or None
    except Exception:
        return None


def _open_text_read(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _open_text_write(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "wt", encoding="utf-8")
    return path.open("w", encoding="utf-8")


class TrajectoryLogger:
    """Lazy, compact JSONL trajectory logger with provenance and run footer."""

    def __init__(self, path: Path, *, include_full_world: bool = False, rotate_every: int = 0) -> None:
        self.path = path
        self.base_path = path
        self.include_full_world = include_full_world
        self.rotate_every = max(0, int(rotate_every))
        self._chunk_idx = 0
        self._chunk_events = 0
        self._fp: IO[str] | None = None
        self._header: dict[str, Any] | None = None
        self._header_written = False
        self._events_written = 0
        self._prompt_tokens = 0
        self._output_tokens = 0
        self._thoughts_tokens = 0
        self._cost_usd = 0.0
        self._start_mono = time.monotonic()
        self._status = "completed"

    def _current_chunk_path(self) -> Path:
        if self.rotate_every <= 0:
            return self.base_path
        stem = self.base_path.name
        if stem.endswith(".jsonl.gz"):
            prefix, ext = stem[:-9], ".jsonl.gz"
        elif stem.endswith(".jsonl"):
            prefix, ext = stem[:-6], ".jsonl"
        else:
            prefix, ext = stem, ".jsonl"
        return self.base_path.with_name(f"{prefix}_part{self._chunk_idx + 1:03d}{ext}")

    @property
    def events_written(self) -> int:
        return self._events_written

    @property
    def total_cost_usd(self) -> float:
        return self._cost_usd

    def set_status(self, status: str) -> None:
        self._status = status

    def write_header(
        self,
        world: WorldState,
        agents: AgentState | list[AgentState],
        model: str,
        *,
        experiment_config: dict[str, Any] | None = None,
        system_prompt: str | None = None,
    ) -> None:
        agent_list = [agents] if isinstance(agents, AgentState) else list(agents)
        world_payload: dict[str, Any]
        if self.include_full_world:
            world_payload = world.to_dict()
        else:
            world_payload = {
                "schema_version": "0.3.0",
                "world_hash": world.content_hash(),
                "world_time_s": round(world.world_time_s, 1),
                "config": world.config.to_dict(),
                "summary": world.summary(),
            }
        self._header = {
            "type": "run_header",
            "schema_version": "1.0.0",
            "env_version": ENV_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "model": model,
            "experiment_config": experiment_config or {},
            "system_prompt_hash": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest() if system_prompt else None,
            "system_prompt": system_prompt,
            "world": world_payload,
            "agents_init": [a.to_dict() for a in agent_list],
        }

    def _ensure_open_and_header(self) -> IO[str]:
        if self._fp is None:
            self.path = self._current_chunk_path()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = _open_text_write(self.path)
        if not self._header_written and self._header is not None:
            self._write_raw(self._header)
            self._header_written = True
        return self._fp

    def write_step(
        self,
        observation: dict[str, Any],
        decision: PolicyDecision,
        step_result: StepResult,
    ) -> None:
        if self.rotate_every > 0 and self._chunk_events >= self.rotate_every and self._fp is not None:
            self._close_chunk("rotated")
            self._chunk_idx += 1
            self._chunk_events = 0
            self._header_written = False
        self._ensure_open_and_header()
        self._events_written += 1
        self._chunk_events += 1
        self._prompt_tokens += int(decision.prompt_tokens or 0)
        self._output_tokens += int(decision.output_tokens or 0)
        self._thoughts_tokens += int(decision.thoughts_tokens or 0)
        self._cost_usd += estimate_cost_usd(
            decision.model, decision.prompt_tokens, decision.output_tokens, decision.thoughts_tokens
        )
        self._write_raw(
            {
                "type": "event",
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "agent_id": step_result.agent_id,
                "world_time_s": round(step_result.world_time_s, 1),
                "clock": step_result.clock,
                "observation": observation,
                "decision": decision.to_dict(),
                "result": step_result.to_dict(),
            }
        )

    def _write_raw(self, payload: dict[str, Any]) -> None:
        assert self._fp is not None
        self._fp.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._fp.flush()

    def _close_chunk(self, status: str) -> None:
        if self._fp is None:
            return
        try:
            self._write_raw(
                {
                    "type": "run_footer",
                    "ended_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": status,
                    "chunk_index": self._chunk_idx + 1,
                    "chunk_events": self._chunk_events,
                    "total_events": self._events_written,
                    "total_prompt_tokens": self._prompt_tokens,
                    "total_output_tokens": self._output_tokens,
                    "total_thoughts_tokens": self._thoughts_tokens,
                    "estimated_cost_usd": round(self._cost_usd, 6),
                    "elapsed_s": round(time.monotonic() - self._start_mono, 2),
                }
            )
        finally:
            self._fp.close()
            self._fp = None

    def close(self) -> None:
        self._close_chunk(self._status)

    def __enter__(self) -> TrajectoryLogger:
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        if exc_type is not None and self._status == "completed":
            self._status = "error" if exc_type is not KeyboardInterrupt else "interrupted"
        self.close()


def load_trajectory_full(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    header: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    footer: dict[str, Any] | None = None
    with _open_text_read(path) as fp:
        for raw in fp:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            kind = obj.get("type")
            if kind == "run_header":
                header = obj
            elif kind in ("event", "step"):
                events.append(obj)
            elif kind == "run_footer":
                footer = obj
    if header is None:
        raise ValueError(f"Trajectory file {path} is missing a run_header record.")
    return header, events, footer


def load_trajectory(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    header, events, _ = load_trajectory_full(path)
    return header, events
