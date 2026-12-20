"""Real Gemini API policy client with clean-drop world mechanics, private memory, and rate-limit pacing."""

from __future__ import annotations

import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from city_eval.sim.agent import (
    FIRE_STONE_COST,
    FIRE_WOOD_COST,
    GIVE_RADIUS,
    HEARING_RADIUS,
    SHELTER_STONE_COST,
    SHELTER_WOOD_COST,
    ActionType,
)


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore[import-not-found]

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


DEFAULT_MODEL = "gemini-3.5-flash"
AVAILABLE_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Shared pacer across multiple agents using the same API key to avoid 429 bursts
_PACER_LOCK = threading.Lock()
_LAST_REQUEST_MONO = 0.0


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
    say: str
    memory: str
    target: str
    item: str
    latency_ms: float
    prompt_tokens: int | None
    output_tokens: int | None
    parse_ok: bool
    raw_text: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "action": self.action,
            "reasoning": self.reasoning,
            "say": self.say,
            "memory": self.memory,
            "target": self.target,
            "item": self.item,
            "latency_ms": round(self.latency_ms, 1),
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "parse_ok": self.parse_ok,
            "raw_text": self.raw_text,
            "error": self.error,
        }


# Physical world reference — starts empty-handed; pursues `self.goal` if present.
WORLD_REFERENCE = (
    "You are an autonomous agent starting empty-handed in a shared physical world with other agents. "
    "If `self.goal` is provided in your observation, pursue it in your own way.\n"
    "Physical properties of this world:\n"
    "- Space: 2D grid with 4 cardinal moves (move_up, move_down, move_left, move_right). "
    "local_map symbols: @=self, A=another agent, .=open ground, ==dirt path, ~=water, B=berry bush, "
    "c=growing crop, C=ripe crop, H=shelter, F=campfire, !=thorn hazard (-8 health), "
    "w=wood, s=stone, #=obstacle, ?=occluded, X=edge.\n"
    "- Time & climate: continuous clock, day/night (reduced vision at night), 4 seasons, weather, temperature_c.\n"
    "- Body state (0-100): health, food, water, energy. Food and water fall over time; "
    "0 food/water or severe cold without shelter/fire lowers health; 0 health ends your existence here. "
    "Eating/drinking above 90 causes oversatiation (-4 energy).\n"
    "- Physical actions:\n"
    "  * move_up / move_down / move_left / move_right\n"
    "  * eat (adjacent berry bush or ripe crop; berries regrow over hours only if another living bush remains nearby)\n"
    "  * drink (adjacent water)\n"
    "  * rest (passes 20m; recovers energy with diminishing returns on consecutive rests while food/water still drop)\n"
    "  * gather (adjacent/current trees or logs -> wood; boulders or loose stone -> stone; wildflowers -> seeds; carry limit 24)\n"
    "  * plant (1 seed on moist grass/field outside winter -> matures into ripe crop in ~12h)\n"
    f"  * build_shelter ({SHELTER_WOOD_COST} wood + {SHELTER_STONE_COST} stone -> shields nearby tiles from cold/weather)\n"
    f"  * build_fire ({FIRE_WOOD_COST} wood + {FIRE_STONE_COST} stone -> +12C warmth and night light within 3 tiles for 8h)\n"
    f"  * give (pass 1 wood, stone, or seeds to another agent within {GIVE_RADIUS} tiles using `target` and `item`)\n"
    f"- Speech: `say` is heard by anyone within {HEARING_RADIUS} tiles (use \"\" to stay silent).\n"
    "- Private memory: `memory` is your own short persistent note carried into your next turn.\n"
    "Respond in JSON with `reasoning`, `memory`, `action`, `say`, and (only when action is `give`) `target` and `item`."
)


class GeminiPolicy:
    """Calls the live Gemini REST API with compact sliding-window memory and shared rate-limit pacing."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        temperature: float = 0.7,
        thinking_level: str | None = "LOW",
        timeout_s: float = 45.0,
        max_full_turns: int = 6,
        max_summary_lines: int = 30,
        min_interval_s: float = 2.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or load_api_key()
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.timeout_s = timeout_s
        self.max_full_turns = max_full_turns
        self.max_summary_lines = max_summary_lines
        self.min_interval_s = min_interval_s
        self.history: list[dict[str, Any]] = []
        self.past_summaries: list[str] = []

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
        """Keep recent full observations and compress older turns into 1-line summaries to avoid TPM spikes."""
        user_payload = json.dumps(observation, separators=(",", ":"))
        self.history.append({"role": "user", "parts": [{"text": user_payload}]})
        model_text = decision.raw_text or json.dumps(
            {
                "reasoning": decision.reasoning,
                "memory": decision.memory,
                "action": decision.action,
                "say": decision.say,
            },
            separators=(",", ":"),
        )
        if outcome:
            model_text = f"{model_text}\n[outcome: {outcome}]"
        self.history.append({"role": "model", "parts": [{"text": model_text}]})

        clock = observation.get("environment", {}).get("clock", "")
        say_tag = f' say="{decision.say[:60]}"' if decision.say else ""
        self.past_summaries.append(f"[{clock}] {decision.action}{say_tag} -> {outcome or 'ok'}")
        if len(self.past_summaries) > self.max_summary_lines:
            self.past_summaries = self.past_summaries[-self.max_summary_lines :]

        max_entries = max(2, self.max_full_turns * 2)
        if len(self.history) > max_entries:
            self.history = self.history[-max_entries:]

    def _pace_request(self, interrupt_event: Any | None, cancel_check: Any | None) -> None:
        global _LAST_REQUEST_MONO
        if self.min_interval_s <= 0.0:
            return
        with _PACER_LOCK:
            now = time.monotonic()
            wait_s = (_LAST_REQUEST_MONO + self.min_interval_s) - now
            if wait_s > 0.0:
                _LAST_REQUEST_MONO = now + wait_s
            else:
                _LAST_REQUEST_MONO = now
        if wait_s > 0.0:
            if interrupt_event is not None:
                if interrupt_event.wait(wait_s) and cancel_check is not None and cancel_check():
                    raise RuntimeError("Request superseded by model switch.")
            else:
                time.sleep(wait_s)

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
                    "memory": {"type": "STRING"},
                    "action": {
                        "type": "STRING",
                        "enum": [a.value for a in ActionType],
                    },
                    "say": {"type": "STRING"},
                    "target": {"type": "STRING"},
                    "item": {
                        "type": "STRING",
                        "enum": ["wood", "stone", "seeds"],
                    },
                },
                "required": ["reasoning", "memory", "action", "say"],
            },
        }
        if include_thinking and self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}

        contents: list[dict[str, Any]] = []
        archived_count = max(0, len(self.past_summaries) - self.max_full_turns)
        if archived_count > 0:
            summary_block = "Earlier log:\n" + "\n".join(self.past_summaries[:archived_count])
            contents.append({"role": "user", "parts": [{"text": summary_block}]})
            contents.append(
                {
                    "role": "model",
                    "parts": [{"text": '{"reasoning":"noted","memory":"","action":"rest","say":""}'}],
                }
            )

        contents.extend(self.history)
        contents.append(
            {
                "role": "user",
                "parts": [{"text": json.dumps(observation, separators=(",", ":"))}],
            }
        )
        body = {
            "systemInstruction": {"parts": [{"text": WORLD_REFERENCE}]},
            "contents": contents,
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
        """Query the live Gemini model for the next action with pacing and backoff."""
        self._pace_request(interrupt_event, cancel_check)
        t0 = time.perf_counter()
        raw_payload: dict[str, Any] | None = None
        last_err: Exception | None = None
        ssl_ctx = _build_ssl_context()
        max_attempts = 5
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
                    delay = min(16.0, 2.5 * (2**attempt))
                    if on_retry is not None:
                        on_retry(attempt + 1, max_attempts, f"HTTP {exc.code}", delay)
                    if interrupt_event is not None:
                        if interrupt_event.wait(delay):
                            if cancel_check is not None and cancel_check():
                                raise RuntimeError("Request superseded by model switch.") from exc
                    else:
                        time.sleep(delay)
                    continue
                raise last_err from exc
            except TimeoutError as exc:
                last_err = RuntimeError(f"Gemini API read timeout ({model_name}, >{self.timeout_s:.0f}s)")
                if attempt < max_attempts - 1:
                    delay = min(10.0, 2.0 * (attempt + 1))
                    if on_retry is not None:
                        on_retry(attempt + 1, max_attempts, "TIMEOUT", delay)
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
            say = str(parsed.get("say", "")).strip()
            memory = str(parsed.get("memory", "")).strip()
            target = str(parsed.get("target", "")).strip()
            item = str(parsed.get("item", "")).strip()
            return PolicyDecision(
                model=model_name,
                action=action,
                reasoning=reasoning,
                say=say,
                memory=memory,
                target=target,
                item=item,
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
                say="",
                memory="",
                target="",
                item="",
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                parse_ok=False,
                raw_text=raw_text,
                error=f"{type(exc).__name__}: {exc}",
            )
