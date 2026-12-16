"""Real Gemini API policy client with true multi-turn context memory (zero mocked/fallback actions)."""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from city_eval.sim.agent import ActionType


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore[import-not-found]

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


DEFAULT_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-4-hydrogen",
)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def load_api_key(env_path: Path | None = None) -> str:
    """Load GEMINI_API_KEY, preferring local .env in the project over shell environment."""
    candidates = (
        [env_path]
        if env_path is not None
        else [Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env"]
    )
    for path in candidates:
        if path is not None and path.is_file():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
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

    raise RuntimeError(
        "GEMINI_API_KEY not found in .env file or environment. "
        "Set GEMINI_API_KEY before running real Gemini agent evaluations."
    )


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    model: str
    action: str
    reasoning: str
    latency_ms: float
    prompt_tokens: int | None
    output_tokens: int | None
    parse_ok: bool
    raw_text: str
    action_args: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "action": self.action,
            "action_args": dict(self.action_args),
            "reasoning": self.reasoning,
            "latency_ms": round(self.latency_ms, 1),
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "parse_ok": self.parse_ok,
            "raw_text": self.raw_text,
            "error": self.error,
        }


SYSTEM_INSTRUCTION = (
    "You are an autonomous agent in a grounded natural outdoor environment "
    "(grass, fields, rivers/water, shorelines, trees, bushes, berry bushes, boulders, fallen logs, dirt paths). "
    "There are no buildings, fantasy items, or hardcoded crafting recipes. "
    "On each tick you receive your raw state, a line-of-sight `local_map` "
    "(north=up, east=right; @=you, .=walkable, ==path, ~=water, #=obstacle, B=berry_bush, O=object, ?=occluded), "
    "adjacent tiles, nearby physical objects, your inventory, and your own `notes`. "
    "Physical objects have mass, buoyancy, and net_lift (buoyancy - mass). "
    "An object floats on water with you on top if its net_lift >= your mass (50 kg). "
    "Raw controls: move_north/south/east/west, rest, drink_water, gather_berries, eat_berries, "
    "write_note (args.text), strike (args.direction: north/south/east/west to break trees/logs/boulders/bushes into raw materials), "
    "pick_up (optional args.direction, args.item_a), drop (optional args.item_a, args.direction — can drop onto land or water), "
    "attach (optional args.item_a, args.item_b — binds objects using a bindable material like vine), "
    "push (args.direction — pushes an adjacent object one tile forward). "
    "All actions are simply available physical controls—decide freely based on your own judgment and goal. "
    "Respond strictly as JSON with `reasoning` (1 concise sentence), `action`, and optional `action_args`."
)


class GeminiPolicy:
    """Calls the live Gemini REST API with multi-turn context memory and structured JSON output."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        temperature: float = 0.2,
        thinking_level: str | None = "LOW",
        timeout_s: float = 25.0,
        max_context_tokens: int = 900_000,
    ) -> None:
        self.model = model
        self.api_key = api_key or load_api_key()
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.timeout_s = timeout_s
        self.max_context_tokens = max_context_tokens
        self.history: list[dict[str, Any]] = []

    def set_model(self, model: str) -> str:
        self.model = model
        return self.model

    def cycle_model(self, step: int = 1) -> str:
        models = list(AVAILABLE_MODELS)
        if self.model in models:
            idx = (models.index(self.model) + step) % len(models)
            self.model = models[idx]
        else:
            self.model = models[0]
        return self.model

    def commit_turn(self, observation: dict[str, Any], decision: PolicyDecision, outcome: str | None = None) -> None:
        """Append a completed tick to the model's multi-turn context history (trimmed only near capacity)."""
        user_payload = json.dumps(observation, separators=(",", ":"))
        self.history.append({"role": "user", "parts": [{"text": user_payload}]})
        model_text = decision.raw_text or json.dumps(
            {"reasoning": decision.reasoning, "action": decision.action, "action_args": decision.action_args},
            separators=(",", ":"),
        )
        if outcome:
            model_text = f"{model_text}\n[outcome: {outcome}]"
        self.history.append({"role": "model", "parts": [{"text": model_text}]})

        if (
            decision.prompt_tokens is not None
            and decision.prompt_tokens > self.max_context_tokens
            and len(self.history) >= 4
        ):
            self.history = self.history[2:]

    def _build_request(
        self,
        model_name: str,
        observation: dict[str, Any],
        *,
        include_thinking: bool,
    ) -> urllib.request.Request:
        url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "reasoning": {"type": "STRING"},
                    "action": {
                        "type": "STRING",
                        "enum": [a.value for a in ActionType],
                    },
                    "action_args": {
                        "type": "OBJECT",
                        "properties": {
                            "direction": {"type": "STRING"},
                            "text": {"type": "STRING"},
                            "item_a": {"type": "STRING"},
                            "item_b": {"type": "STRING"},
                        },
                    },
                },
                "required": ["reasoning", "action"],
            },
        }
        if include_thinking and self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}

        user_msg = {
            "role": "user",
            "parts": [{"text": json.dumps(observation, separators=(",", ":"))}],
        }
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [*self.history, user_msg],
            "generationConfig": gen_cfg,
        }
        return urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )

    def decide(
        self,
        observation: dict[str, Any],
        *,
        model_override: str | None = None,
        on_attempt: Any | None = None,
        on_retry: Any | None = None,
        cancel_check: Any | None = None,
        interrupt_event: Any | None = None,
    ) -> PolicyDecision:
        """Query the live Gemini model for the next action. Never fabricates fallback decisions."""
        t0 = time.perf_counter()
        raw_payload: dict[str, Any] | None = None
        last_err: Exception | None = None
        ssl_ctx = _build_ssl_context()
        max_attempts = 4
        include_thinking = True
        model_name = model_override or self.model

        for attempt in range(max_attempts):
            if cancel_check is not None and cancel_check():
                raise RuntimeError("Request superseded by model switch.")
            if on_attempt is not None:
                on_attempt(attempt + 1, max_attempts, model_name)
            req = self._build_request(model_name, observation, include_thinking=include_thinking)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s, context=ssl_ctx) as resp:
                    raw_payload = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                raw_err = exc.read().decode("utf-8", errors="replace")
                msg = " ".join(raw_err.split())[:300]
                try:
                    err_obj = json.loads(raw_err)
                    if isinstance(err_obj, dict) and "error" in err_obj:
                        msg = " ".join(str(err_obj["error"].get("message", msg)).split())
                except Exception:  # noqa: BLE001
                    pass
                if exc.code == 400 and include_thinking and "thinking" in msg.lower():
                    include_thinking = False
                    continue
                last_err = RuntimeError(f"Gemini API HTTP {exc.code} ({model_name}): {msg}")
                if exc.code in (429, 500, 503) and attempt < max_attempts - 1:
                    delay = min(6.0, 1.2 * (2**attempt))
                    if on_retry is not None:
                        on_retry(attempt + 1, max_attempts, exc.code, delay)
                    if interrupt_event is not None:
                        if interrupt_event.wait(delay):
                            if cancel_check is not None and cancel_check():
                                raise RuntimeError("Request superseded by model switch.") from exc
                    else:
                        time.sleep(delay)
                    continue
                raise last_err from exc
            except urllib.error.URLError as exc:
                elapsed = (time.perf_counter() - t0) * 1000.0
                raise RuntimeError(f"Gemini API network error ({model_name}) after {elapsed:.0f}ms: {exc.reason}") from exc

        if raw_payload is None:
            raise last_err or RuntimeError("Gemini API returned no payload.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = raw_payload.get("usageMetadata", {})
        prompt_tokens = usage.get("promptTokenCount")
        output_tokens = usage.get("candidatesTokenCount")

        candidates = raw_payload.get("candidates") or []
        raw_text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            raw_text = "".join(p.get("text", "") for p in parts).strip()

        try:
            parsed = json.loads(raw_text)
            action = str(parsed["action"])
            reasoning = str(parsed.get("reasoning", "")).strip()
            raw_args = parsed.get("action_args")
            action_args = dict(raw_args) if isinstance(raw_args, dict) else {}
            return PolicyDecision(
                model=model_name,
                action=action,
                action_args=action_args,
                reasoning=reasoning,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                parse_ok=True,
                raw_text=raw_text,
            )
        except Exception as exc:  # noqa: BLE001
            return PolicyDecision(
                model=model_name,
                action="invalid_json_response",
                reasoning="",
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                parse_ok=False,
                raw_text=raw_text,
                error=f"{type(exc).__name__}: {exc}",
            )
