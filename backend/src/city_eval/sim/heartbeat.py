from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HeartbeatWriter:
    """Atomic status.json heartbeat + optional webhook notifications for multi-day headless runs."""

    def __init__(self, status_path: Path | None = None, *, webhook_url: str | None = None) -> None:
        self.status_path = status_path
        self.webhook_url = (webhook_url or "").strip() or None
        self.started_mono = time.monotonic()

    def write(
        self,
        *,
        status: str,
        actions_done: int,
        alive_count: int,
        total_agents: int,
        generation: int,
        world_clock: str,
        season: str,
        weather: str,
        model: str,
        est_cost_usd: float,
        last_error: str = "",
        note: str = "",
    ) -> None:
        if self.status_path is None:
            return
        elapsed_s = max(0.001, time.monotonic() - self.started_mono)
        payload: dict[str, Any] = {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "uptime_hours": round(elapsed_s / 3600.0, 3),
            "actions_done": actions_done,
            "actions_per_hour": round((actions_done / elapsed_s) * 3600.0, 1),
            "alive": f"{alive_count}/{total_agents}",
            "generation": generation,
            "world_clock": world_clock,
            "season": season,
            "weather": weather,
            "model": model,
            "est_cost_usd": round(est_cost_usd, 6),
        }
        if last_error:
            payload["last_error"] = last_error[:300]
        if note:
            payload["note"] = note[:200]
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(self.status_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def notify(self, message: str) -> None:
        if not self.webhook_url:
            return
        try:
            body = json.dumps({"content": message, "text": message}).encode("utf-8")
            req = urllib.request.Request(
                self.webhook_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8.0):
                pass
        except Exception:
            pass
