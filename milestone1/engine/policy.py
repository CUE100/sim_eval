from __future__ import annotations

import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from milestone1.engine.sim import VERBS

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.5-flash"

_PACER_LOCK = threading.Lock()
_LAST_MONO = 0.0


def _ssl_ctx() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def load_api_key(env_path: Path | None = None) -> str:
    root = Path(__file__).resolve()
    candidates = [env_path] if env_path is not None else [
        Path.cwd() / ".env",
        root.parents[2] / ".env",
        root.parents[1] / ".env",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    raise RuntimeError("GEMINI_API_KEY not found in .env or environment.")


WORLD_INTERFACE = (
    "You exist in a 2D physical grid world.\n"
    "Map symbols: @=self, A=another agent, .=empty, T=tree, O=boulder, B=bush, "
    "w=wood, s=stone, b=berry, F=fire, ~=water, X=edge.\n"
    "Available verbs: move (dir), pick_up (optional dir), place (item, dir), "
    "combine (item, item_b, optional dir), eat (optional item), drink, rest, give (target, item).\n"
    "You may also output `say` (heard nearby, or \"\") and `memory` (your private note for next step).\n"
    "Respond in JSON with: reasoning, memory, verb, dir, item, item_b, target, say."
)


class GeminiAgentPolicy:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        temperature: float = 0.7,
        thinking_level: str | None = "LOW",
        timeout_s: float = 45.0,
        min_interval_s: float = 2.0,
        max_history_turns: int = 8,
    ) -> None:
        self.model = model
        self.api_key = api_key or load_api_key()
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self.max_history_turns = max_history_turns
        self.history: list[dict[str, Any]] = []

    def _pace(self) -> None:
        global _LAST_MONO
        if self.min_interval_s <= 0.0:
            return
        with _PACER_LOCK:
            now = time.monotonic()
            wait_s = (_LAST_MONO + self.min_interval_s) - now
            _LAST_MONO = now + wait_s if wait_s > 0.0 else now
        if wait_s > 0.0:
            time.sleep(wait_s)

    def commit(self, obs: dict[str, Any], decision: dict[str, Any], outcome: str) -> None:
        self.history.append({"role": "user", "parts": [{"text": json.dumps(obs, separators=(",", ":"))}]})
        reply = json.dumps(decision, separators=(",", ":")) + f"\n[outcome: {outcome}]"
        self.history.append({"role": "model", "parts": [{"text": reply}]})
        cap = max(2, self.max_history_turns * 2)
        if len(self.history) > cap:
            self.history = self.history[-cap:]

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        self._pace()
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "reasoning": {"type": "STRING"},
                    "memory": {"type": "STRING"},
                    "verb": {"type": "STRING", "enum": list(VERBS)},
                    "dir": {"type": "STRING"},
                    "item": {"type": "STRING"},
                    "item_b": {"type": "STRING"},
                    "target": {"type": "STRING"},
                    "say": {"type": "STRING"},
                },
                "required": ["reasoning", "memory", "verb", "say"],
            },
        }
        include_thinking = bool(self.thinking_level)
        ssl_ctx = _ssl_ctx()
        last_err: Exception | None = None

        for attempt in range(5):
            cfg = dict(gen_cfg)
            if include_thinking and self.thinking_level:
                cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
            contents = list(self.history) + [
                {"role": "user", "parts": [{"text": json.dumps(obs, separators=(",", ":"))}]}
            ]
            body = {
                "systemInstruction": {"parts": [{"text": WORLD_INTERFACE}]},
                "contents": contents,
                "generationConfig": cfg,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s, context=ssl_ctx) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                parts = (payload.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                raw_text = "".join(p.get("text", "") for p in parts).strip()
                parsed = json.loads(raw_text)
                parsed["latency_ms"] = latency_ms
                return parsed
            except urllib.error.HTTPError as exc:
                raw_err = exc.read().decode("utf-8", errors="replace")
                if exc.code == 400 and include_thinking and "thinking" in raw_err.lower():
                    include_thinking = False
                    continue
                last_err = RuntimeError(f"HTTP {exc.code}: {raw_err[:240]}")
                if exc.code in (429, 500, 503) and attempt < 4:
                    time.sleep(min(16.0, 2.5 * (2**attempt)))
                    continue
                raise last_err from exc
            except TimeoutError as exc:
                last_err = RuntimeError(f"Timeout after {self.timeout_s:.0f}s")
                if attempt < 4:
                    time.sleep(min(10.0, 2.0 * (attempt + 1)))
                    continue
                raise last_err from exc

        raise last_err or RuntimeError("Gemini API failed")
