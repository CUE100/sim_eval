from __future__ import annotations

import hashlib
import json
import os
import random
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

MODEL_PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-4-hydrogen": (1.25, 10.00),
}

_PACER_LOCK = threading.Lock()
_LAST_MONO = 0.0
_SSL_LOCK = threading.Lock()
_SSL_CTX: ssl.SSLContext | None = None
_VALID_VERBS: frozenset[str] = frozenset(VERBS)


def _get_ssl_ctx() -> ssl.SSLContext:
    global _SSL_CTX
    if _SSL_CTX is not None:
        return _SSL_CTX
    with _SSL_LOCK:
        if _SSL_CTX is None:
            try:
                import certifi

                _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
            except Exception:
                _SSL_CTX = ssl.create_default_context()
    return _SSL_CTX


def estimate_cost_usd(
    model: str,
    prompt_tokens: int | None,
    output_tokens: int | None,
    thoughts_tokens: int | None = None,
) -> float:
    in_r, out_r = MODEL_PRICING_USD_PER_MTOK.get(model, (0.30, 2.50))
    return (
        max(0, int(prompt_tokens or 0)) * in_r
        + (max(0, int(output_tokens or 0)) + max(0, int(thoughts_tokens or 0))) * out_r
    ) / 1_000_000.0


def _parse_retry_after(headers: Any, default_delay: float) -> float:
    if headers is None:
        return default_delay
    raw = headers.get("Retry-After")
    if not raw:
        return default_delay
    try:
        return max(0.5, min(60.0, float(str(raw).strip())))
    except ValueError:
        return default_delay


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


def build_world_interface(*, include_possible_actions: bool = True, allow_say: bool = True) -> str:
    action_note = (
        "Each observation includes `possible_actions`: concrete actions currently executable from your position and inventory."
        if include_possible_actions
        else "Inspect `adjacent`, `local_map`, and `self` to choose executable actions."
    )
    say_note = (
        'You may also output `say` (heard within 6 tiles; leave "" when no agent is nearby or replying) and `memory`.'
        if allow_say
        else 'Speech is disabled: always output `say` as "". You may output `memory` (your private note).'
    )
    return (
        "You exist in a 2D layered physical grid world.\n"
        "Map symbols: @=self, A=another agent, .=grass, ,=ash, T=tree, O=boulder, B=bush, "
        "w=wood, s=stone, b=berry, *=multiple ground items, F=fire (burns if stood on), ~=water, X=edge.\n"
        "Available verbs: move (dir), pick_up (optional dir, optional item), drop (item, optional dir -> walkable ground), "
        "place (item, dir -> solid windbreak wall), combine (item, item_b, optional dir), eat (optional item or dir), "
        "drink (optional dir), rest, give (target, item).\n"
        "Note: loose ground items do not block walking; placed walls block movement and wind. "
        "When you specify `dir`, only that exact tile is targeted.\n"
        f"{action_note}\n"
        f"{say_note}\n"
        "Respond in JSON with: reasoning, memory, verb, dir, item, item_b, target, say."
    )


WORLD_INTERFACE = build_world_interface()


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
        include_possible_actions: bool = True,
        allow_say: bool = True,
        log_prompts: bool = False,
    ) -> None:
        self.model = model
        self.api_key = api_key or load_api_key()
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self.max_history_turns = max_history_turns
        self.include_possible_actions = include_possible_actions
        self.allow_say = allow_say
        self.log_prompts = log_prompts
        self.system_prompt = build_world_interface(
            include_possible_actions=include_possible_actions,
            allow_say=allow_say,
        )
        self.history: list[dict[str, Any]] = []
        self._rng = random.Random()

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
        raw = decision.get("raw_text") or json.dumps(
            {k: v for k, v in decision.items() if k not in ("request_payload", "raw_text")},
            separators=(",", ":"),
        )
        reply = f"{raw}\n[outcome: {outcome}]"
        self.history.append({"role": "model", "parts": [{"text": reply}]})
        cap = max(2, self.max_history_turns * 2)
        if len(self.history) > cap:
            self.history = self.history[-cap:]

    def _parse_response(
        self,
        payload: dict[str, Any],
        latency_ms: float,
        *,
        thinking_downgraded: bool,
        prompt_hash: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        usage = payload.get("usageMetadata") or {}
        pt = usage.get("promptTokenCount")
        ot = usage.get("candidatesTokenCount")
        tt = usage.get("thoughtsTokenCount")
        candidates = payload.get("candidates") or []
        finish_reason = candidates[0].get("finishReason") if candidates else None
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        raw_text = "".join(str(p.get("text", "")) for p in parts).strip()
        cost = estimate_cost_usd(self.model, pt, ot, tt)
        meta: dict[str, Any] = {
            "model": self.model,
            "latency_ms": latency_ms,
            "prompt_tokens": pt,
            "output_tokens": ot,
            "thoughts_tokens": tt,
            "finish_reason": finish_reason,
            "thinking_downgraded": thinking_downgraded,
            "prompt_hash": prompt_hash,
            "est_cost_usd": round(cost, 6),
            "raw_text": raw_text,
        }
        if self.log_prompts:
            meta["request_payload"] = body
        try:
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            verb = str(parsed.get("verb", "")).strip().lower()
            if verb not in _VALID_VERBS:
                raise ValueError(f"Invalid verb: {verb}")
            parsed["verb"] = verb
            if not self.allow_say:
                parsed["say"] = ""
            parsed["parse_ok"] = True
            parsed.update(meta)
            return parsed
        except Exception as exc:
            return {
                "verb": "invalid_json_response",
                "reasoning": "",
                "memory": "",
                "say": "",
                "parse_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                **meta,
            }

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
        thinking_downgraded = False
        ssl_ctx = _get_ssl_ctx()
        last_err: Exception | None = None

        for attempt in range(5):
            cfg = dict(gen_cfg)
            if include_thinking and self.thinking_level:
                cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
            contents = list(self.history) + [
                {"role": "user", "parts": [{"text": json.dumps(obs, separators=(",", ":"))}]}
            ]
            body = {
                "systemInstruction": {"parts": [{"text": self.system_prompt}]},
                "contents": contents,
                "generationConfig": cfg,
            }
            body_bytes = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            prompt_hash = hashlib.sha256(body_bytes).hexdigest()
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
                return self._parse_response(
                    payload,
                    latency_ms,
                    thinking_downgraded=thinking_downgraded,
                    prompt_hash=prompt_hash,
                    body=body,
                )
            except urllib.error.HTTPError as exc:
                raw_err = exc.read().decode("utf-8", errors="replace")
                if exc.code == 400 and include_thinking and "thinking" in raw_err.lower():
                    include_thinking = False
                    thinking_downgraded = True
                    continue
                last_err = RuntimeError(f"HTTP {exc.code}: {raw_err[:240]}")
                low_err = raw_err.lower()
                is_daily_quota = exc.code == 429 and (
                    "per day" in low_err
                    or "free_tier_requests" in low_err
                    or ("exceeded your current quota" in low_err and "retry in" in low_err)
                )
                if is_daily_quota:
                    raise RuntimeError(
                        f"Gemini API daily quota exhausted for {self.model} (try another --model): {raw_err[:240]}"
                    ) from exc
                if exc.code in (429, 500, 503) and attempt < 4:
                    base_delay = min(16.0, 2.5 * (2**attempt)) * self._rng.uniform(0.85, 1.15)
                    time.sleep(_parse_retry_after(exc.headers, base_delay))
                    continue
                raise last_err from exc
            except TimeoutError as exc:
                last_err = RuntimeError(f"Timeout after {self.timeout_s:.0f}s")
                if attempt < 4:
                    time.sleep(min(10.0, 2.0 * (attempt + 1)) * self._rng.uniform(0.85, 1.15))
                    continue
                raise last_err from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"Network error ({self.model}): {exc.reason}") from exc

        raise last_err or RuntimeError("Gemini API failed")
