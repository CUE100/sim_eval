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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from city_eval.sim.agent import (
    GIVE_RADIUS,
    HEARING_RADIUS,
    ActionType,
)
from city_eval.sim.cognition import AgentMemory
from city_eval.world.registry import WorldRegistry, load_registry

DEFAULT_MODEL = "gemini-3.5-flash"
AVAILABLE_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-flash-lite-latest",
)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Approximate USD per 1M tokens for budget tracking (configurable overrides recommended for billing).
MODEL_PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-3.1-flash-lite-preview": (0.075, 0.30),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-3.7-flash": (0.30, 2.50),
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-4-hydrogen": (1.25, 10.00),
}

_PACER_LOCK = threading.Lock()
_LAST_REQUEST_MONO = 0.0
_SSL_CTX_LOCK = threading.Lock()
_SSL_CTX: ssl.SSLContext | None = None
_DEFAULT_REGISTRY = load_registry()
_VALID_DIRECTIONS: tuple[str, ...] = ("here", "up", "down", "left", "right")
_VALID_ITEMS: tuple[str, ...] = _DEFAULT_REGISTRY.valid_items()
_VALID_STRUCTURES: tuple[str, ...] = _DEFAULT_REGISTRY.valid_structures()
_VALID_ACTION_VALUES: frozenset[str] = frozenset(a.value for a in ActionType)
_MODEL_ACTION_VALUES: tuple[str, ...] = tuple(
    a.value for a in ActionType if a not in (ActionType.BUILD_SHELTER, ActionType.BUILD_FIRE)
)


def _get_ssl_context() -> ssl.SSLContext:
    global _SSL_CTX
    if _SSL_CTX is not None:
        return _SSL_CTX
    with _SSL_CTX_LOCK:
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
    in_rate, out_rate = MODEL_PRICING_USD_PER_MTOK.get(model, (0.30, 2.50))
    p_tok = max(0, int(prompt_tokens or 0))
    o_tok = max(0, int(output_tokens or 0)) + max(0, int(thoughts_tokens or 0))
    return (p_tok * in_rate + o_tok * out_rate) / 1_000_000.0


def load_api_key(env_path: Path | None = None) -> str:
    root = Path(__file__).resolve()
    candidates = [env_path] if env_path is not None else [
        Path.cwd() / ".env",
        root.parents[4] / ".env",
        root.parents[3] / ".env",
    ]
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

    raise RuntimeError("GEMINI_API_KEY not found in .env or environment.")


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
    dir: str = ""
    structure: str = ""
    note: str = ""
    plan: str = ""
    social_notes: str = ""
    reflection: str = ""
    cognition_snapshot: dict[str, Any] | None = None
    thoughts_tokens: int | None = None
    finish_reason: str | None = None
    thinking_level_effective: str | None = None
    thinking_downgraded: bool = False
    prompt_hash: str | None = None
    request_payload: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "action": self.action,
            "dir": self.dir,
            "reasoning": self.reasoning,
            "say": self.say,
            "memory": self.memory,
            "target": self.target,
            "item": self.item,
            "structure": self.structure,
            "note": self.note,
            "plan": self.plan,
            "social_notes": self.social_notes,
            "reflection": self.reflection,
            "latency_ms": round(self.latency_ms, 1),
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "finish_reason": self.finish_reason,
            "thinking_level_effective": self.thinking_level_effective,
            "thinking_downgraded": self.thinking_downgraded,
            "prompt_hash": self.prompt_hash,
            "parse_ok": self.parse_ok,
            "raw_text": self.raw_text,
            "error": self.error,
        }
        if self.cognition_snapshot is not None:
            payload["cognition"] = self.cognition_snapshot
        if self.request_payload is not None:
            payload["request_payload"] = self.request_payload
        return payload


def build_world_reference(
    *,
    include_possible_actions: bool = True,
    allow_say: bool = True,
    registry: WorldRegistry | None = None,
) -> str:
    reg = registry or _DEFAULT_REGISTRY
    action_guidance = (
        "- Choosing actions: `possible_actions` lists executable actions right now from your tile, inventory, and nearby agents."
        if include_possible_actions
        else "- Choosing actions: inspect `adjacent`, `current_tile`, `local_map`, and `self` to choose valid actions."
    )
    speech_line = (
        f"- Speech: `say` is only available when another agent is in `nearby_agents` or you are replying to `heard_messages` "
        f"(radius {HEARING_RADIUS})."
        if allow_say
        else '- Speech: disabled in this experiment.'
    )
    recipe_lines = "; ".join(
        f"{r['id']}={','.join(f'{v}{k}' for k, v in (r.get('inputs') or {}).items())}"
        + (f"@{r['requires_nearby']}" if r.get("requires_nearby") else "")
        for r in reg.recipes
    )
    struct_lines = "; ".join(
        f"{kind}({','.join(f'{v}{k}' for k, v in (spec.get('cost') or {}).items())}): {spec.get('description', '')}"
        for kind, spec in reg.structures.items()
    )
    return (
        "You are an autonomous agent starting empty-handed in a shared natural world with other agents. "
        "If `self.goal` is provided in your observation, pursue it in your own way.\n"
        "Physical properties:\n"
        "- Space: 2D grid, 4 cardinal moves (move_up/down/left/right). "
        "local_map: @=you A=other_agent .=ground ==path ~=water T=tree(wood) O=boulder(stone) "
        "B=berry_bush b=bush(fiber) v=wildflowers(seeds/herb) n=shore(clay) r=rocky(flint) "
        "w=log s=stone c=sprout C=ripe_crop H=shelter F=campfire W=windbreak P=cache_pit M=marker "
        "!=thorn(-8HP) *=items x=depleted ?=occluded X=edge.\n"
        "- Time & climate: shared clock; day/night (reduced night vision), 4 seasons, weather, temperature_c. "
        "Night/rain/storm/snow drain energy and HP when unprotected. Shelter/campfire/windbreak/torch mitigate cold & exposure; "
        "adjacent trees shield severe cold (<=-4C) only. Eating/drinking >90 causes oversatiation (-4 energy) without destroying the source.\n"
        "- Lifecycle: torch burns out after 4h; sharp_flint/digging_stick break after finite uses; shelter/windbreak weather in rain/storms (repairable with wood).\n"
        f"{action_guidance}\n"
        "  * move_up / move_down / move_left / move_right\n"
        "  * eat (optional `dir`; berry bush or ripe crop)\n"
        "  * drink (optional `dir`; adjacent water)\n"
        "  * rest (20m; diminishing returns)\n"
        "  * gather (optional `dir`, `item`; raw resources or ground items)\n"
        "  * drop (`item`, optional `dir`; ground item)\n"
        "  * craft (`item` = recipe id): " + recipe_lines + "\n"
        "  * use (`item` = food/water/medicine, or wood near campfire to refuel)\n"
        "  * plant (1 seed on moist grass/field outside winter; ~12h)\n"
        "  * build (`structure`, optional `note` for marker): " + struct_lines + "\n"
        "  * dismantle (optional `dir`; removes windbreak/marker/cache_pit/shelter/depleted obstacle)\n"
        "  * repair (optional `dir`; restores weathered shelter/windbreak)\n"
        "  * stash / take (`item`; shared cache_pit)\n"
        f"  * give (`target`, `item`; 1 item within {GIVE_RADIUS} tiles)\n"
        f"{speech_line}\n"
        "- Private memory & cognition: `memory` persists into your next turn. When `cognition` is present, "
        "use `known_places`, `last_seen_agents`, and `relevant_episodes` to plan purposefully, and update `plan` "
        "(multi-step intention), `social_notes` (observations/promises about others), and `reflection` (when `reflect_now` is true).\n"
        "Respond in JSON with `reasoning`, `memory`, `action`, and when applicable `plan`, `social_notes`, `reflection`, `dir`, `item`, `structure`, `note`, `target`, `say`."
    )


WORLD_REFERENCE = build_world_reference()


class GeminiPolicy:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        temperature: float = 0.7,
        thinking_level: str | None = "LOW",
        timeout_s: float = 45.0,
        max_full_turns: int = 3,
        max_summary_lines: int = 24,
        min_interval_s: float = 2.0,
        include_possible_actions: bool = True,
        allow_say: bool = True,
        log_prompts: bool = False,
        cognition: AgentMemory | None = None,
        fallback_models: tuple[str, ...] | list[str] = (),
        quota_sleep_s: float = 0.0,
        max_rpd: int = 0,
    ) -> None:
        self.model = model
        self.api_key = api_key or load_api_key()
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.timeout_s = timeout_s
        self.max_full_turns = max_full_turns
        self.max_summary_lines = max_summary_lines
        self.min_interval_s = min_interval_s
        self.include_possible_actions = include_possible_actions
        self.allow_say = allow_say
        self.log_prompts = log_prompts
        self.cognition = cognition
        self.fallback_models: tuple[str, ...] = tuple(m for m in fallback_models if m and m != model)
        self.quota_sleep_s = max(0.0, float(quota_sleep_s))
        self.max_rpd = max(0, int(max_rpd))
        self._rpd_day: int = 0
        self._rpd_count: int = 0
        self.system_prompt = build_world_reference(
            include_possible_actions=include_possible_actions,
            allow_say=allow_say,
        )
        self.history: list[dict[str, Any]] = []
        self.past_summaries: list[str] = []
        self._rng = random.Random()

    def set_model(self, model: str) -> str:
        self.model = model
        return self.model

    def reload_api_key(self, env_path: Path | None = None) -> bool:
        """Reload GEMINI_API_KEY from .env/environment so a paused run recovers after key rotation."""
        try:
            new_key = load_api_key(env_path)
        except RuntimeError:
            return False
        if new_key and new_key != self.api_key:
            self.api_key = new_key
            return True
        return False

    def cycle_model(self, step: int = 1) -> str:
        models = list(AVAILABLE_MODELS)
        if self.model in models:
            self.model = models[(models.index(self.model) + step) % len(models)]
        else:
            self.model = models[0]
        return self.model

    def commit_turn(self, observation: dict[str, Any], decision: PolicyDecision, outcome: str | None = None) -> None:
        if self.cognition is not None:
            self.cognition.record_turn(
                observation,
                action=decision.action,
                outcome=outcome or "ok",
                plan=decision.plan,
                social_notes=decision.social_notes,
                reflection=decision.reflection,
                say=decision.say,
            )
        user_payload = json.dumps(observation, separators=(",", ":"))
        self.history.append({"role": "user", "parts": [{"text": user_payload}]})
        model_text = decision.raw_text or json.dumps(
            {
                "reasoning": decision.reasoning,
                "memory": decision.memory,
                "action": decision.action,
                "dir": decision.dir,
                "say": decision.say,
            },
            separators=(",", ":"),
        )
        if outcome:
            model_text = f"{model_text}\n[outcome: {outcome}]"
        self.history.append({"role": "model", "parts": [{"text": model_text}]})

        clock = observation.get("environment", {}).get("clock", "")
        say_tag = f' say="{decision.say[:60]}"' if decision.say else ""
        dir_tag = f"({decision.dir})" if decision.dir else ""
        self.past_summaries.append(f"[{clock}] {decision.action}{dir_tag}{say_tag} -> {outcome or 'ok'}")
        if len(self.past_summaries) > self.max_summary_lines:
            self.past_summaries = self.past_summaries[-self.max_summary_lines :]

        max_entries = max(2, self.max_full_turns * 2)
        if len(self.history) > max_entries:
            self.history = self.history[-max_entries:]

    def _pace_request(self, interrupt_event: Any | None, cancel_check: Any | None) -> None:
        global _LAST_REQUEST_MONO
        if self.min_interval_s <= 0.0:
            return
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Request superseded by model switch.")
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

    def _wait_retry(self, delay: float, interrupt_event: Any | None, cancel_check: Any | None) -> None:
        if interrupt_event is not None:
            if interrupt_event.wait(delay) and cancel_check is not None and cancel_check():
                raise RuntimeError("Request superseded by model switch.")
        else:
            time.sleep(delay)

    def _can_speak_now(self, observation: dict[str, Any]) -> bool:
        if not self.allow_say:
            return False
        return bool(observation.get("nearby_agents") or observation.get("heard_messages"))

    def _build_body(
        self,
        observation: dict[str, Any],
        *,
        include_thinking: bool,
    ) -> dict[str, Any]:
        can_speak = self._can_speak_now(observation)
        props: dict[str, Any] = {
            "reasoning": {"type": "STRING"},
            "memory": {"type": "STRING"},
            "action": {"type": "STRING", "enum": list(_MODEL_ACTION_VALUES)},
            "dir": {"type": "STRING", "enum": list(_VALID_DIRECTIONS)},
            "target": {"type": "STRING"},
            "item": {"type": "STRING", "enum": list(_VALID_ITEMS)},
            "structure": {"type": "STRING", "enum": list(_VALID_STRUCTURES)},
            "note": {"type": "STRING"},
        }
        required = ["reasoning", "memory", "action"]
        if self.cognition is not None:
            props["plan"] = {"type": "STRING"}
            props["social_notes"] = {"type": "STRING"}
            if self.cognition.should_reflect():
                props["reflection"] = {"type": "STRING"}
        if can_speak:
            props["say"] = {"type": "STRING"}
            required.append("say")

        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": props,
                "required": required,
            },
        }
        if include_thinking and self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}

        # Put archived turn summary inside systemInstruction so we never fabricate a fake model turn.
        system_text = self.system_prompt
        archived_count = max(0, len(self.past_summaries) - self.max_full_turns)
        if archived_count > 0:
            system_text += "\n\nEarlier factual action log (system digest):\n" + "\n".join(
                self.past_summaries[:archived_count]
            )

        obs_for_model = observation
        if self.cognition is not None:
            obs_for_model = {**observation, "cognition": self.cognition.to_observation_block(observation)}
        contents = list(self.history) + [
            {"role": "user", "parts": [{"text": json.dumps(obs_for_model, separators=(",", ":"))}]}
        ]
        return {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }

    def _build_request(self, model_name: str, body: dict[str, Any]) -> urllib.request.Request:
        url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
        return urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            method="POST",
        )

    def _parse_decision(
        self,
        model_name: str,
        raw_payload: dict[str, Any],
        latency_ms: float,
        *,
        observation: dict[str, Any],
        effective_thinking: str | None,
        thinking_downgraded: bool,
        prompt_hash: str,
        request_payload: dict[str, Any] | None,
    ) -> PolicyDecision:
        usage = raw_payload.get("usageMetadata") or {}
        prompt_tokens = usage.get("promptTokenCount")
        output_tokens = usage.get("candidatesTokenCount")
        thoughts_tokens = usage.get("thoughtsTokenCount")

        candidates = raw_payload.get("candidates") or []
        finish_reason: str | None = None
        raw_text = ""
        if candidates:
            finish_reason = candidates[0].get("finishReason")
            parts = candidates[0].get("content", {}).get("parts", [])
            raw_text = "".join(str(p.get("text", "")) for p in parts).strip()

        try:
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            action = str(parsed["action"]).strip()
            if action not in _VALID_ACTION_VALUES:
                raise ValueError(f"Unknown action: {action}")
            direction = str(parsed.get("dir", "")).strip().lower()
            if direction and direction not in _VALID_DIRECTIONS:
                direction = ""
            item = str(parsed.get("item", "")).strip().lower()
            if item and item not in _VALID_ITEMS:
                item = ""
            structure = str(parsed.get("structure", "")).strip().lower()
            if structure and structure not in _VALID_STRUCTURES:
                structure = ""
            note = str(parsed.get("note", "")).strip()[:160]
            plan = str(parsed.get("plan", "")).strip()[:180] if self.cognition is not None else ""
            social_notes = str(parsed.get("social_notes", "")).strip()[:200] if self.cognition is not None else ""
            reflection = str(parsed.get("reflection", "")).strip()[:220] if self.cognition is not None else ""
            say = str(parsed.get("say", "")).strip() if self._can_speak_now(observation) else ""
            return PolicyDecision(
                model=model_name,
                action=action,
                dir=direction,
                structure=structure,
                note=note,
                plan=plan,
                social_notes=social_notes,
                reflection=reflection,
                cognition_snapshot=self.cognition.to_log_dict() if self.cognition is not None else None,
                reasoning=str(parsed.get("reasoning", "")).strip(),
                say=say,
                memory=str(parsed.get("memory", "")).strip(),
                target=str(parsed.get("target", "")).strip(),
                item=item,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                thoughts_tokens=thoughts_tokens,
                finish_reason=finish_reason,
                thinking_level_effective=effective_thinking,
                thinking_downgraded=thinking_downgraded,
                prompt_hash=prompt_hash,
                request_payload=request_payload,
                parse_ok=True,
                raw_text=raw_text,
            )
        except Exception as exc:
            return PolicyDecision(
                model=model_name,
                action="invalid_json_response",
                dir="",
                reasoning="",
                say="",
                memory="",
                target="",
                item="",
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                thoughts_tokens=thoughts_tokens,
                finish_reason=finish_reason,
                thinking_level_effective=effective_thinking,
                thinking_downgraded=thinking_downgraded,
                prompt_hash=prompt_hash,
                request_payload=request_payload,
                parse_ok=False,
                raw_text=raw_text,
                error=f"{type(exc).__name__}: {exc}",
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
        self._pace_request(interrupt_event, cancel_check)
        if self.max_rpd > 0:
            cur_day = int(time.time() // 86400)
            if cur_day != self._rpd_day:
                self._rpd_day = cur_day
                self._rpd_count = 0
            if self._rpd_count >= self.max_rpd:
                if self.quota_sleep_s > 0.0:
                    self._wait_retry(min(self.quota_sleep_s, 3600.0), interrupt_event, cancel_check)
                else:
                    raise RuntimeError(f"Reached local max_rpd={self.max_rpd} guard.")
        if self.cognition is not None:
            self.cognition.observe(observation)
        t0 = time.perf_counter()
        raw_payload: dict[str, Any] | None = None
        last_err: Exception | None = None
        ssl_ctx = _get_ssl_context()
        max_attempts = 5
        include_thinking = bool(self.thinking_level)
        thinking_downgraded = False
        primary = model_override or self.model
        model_candidates = [primary, *[m for m in self.fallback_models if m != primary]]
        cand_idx = 0
        model_name = model_candidates[0]
        body: dict[str, Any] = {}
        prompt_hash = ""

        attempt = 0
        while attempt < max_attempts:
            if cancel_check is not None and cancel_check():
                raise RuntimeError("Request superseded by model switch.")
            if on_attempt is not None:
                on_attempt(attempt + 1, max_attempts, model_name)
            body = self._build_body(observation, include_thinking=include_thinking)
            body_bytes = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            prompt_hash = hashlib.sha256(body_bytes).hexdigest()
            req = self._build_request(model_name, body)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s, context=ssl_ctx) as resp:
                    raw_payload = json.loads(resp.read().decode("utf-8"))
                self._rpd_count += 1
                self.model = model_name
                break
            except urllib.error.HTTPError as exc:
                raw_err = exc.read().decode("utf-8", errors="replace")
                msg = " ".join(raw_err.split())[:300]
                try:
                    err_obj = json.loads(raw_err)
                    if isinstance(err_obj, dict) and "error" in err_obj:
                        msg = " ".join(str(err_obj["error"].get("message", msg)).split())
                except Exception:
                    pass
                if exc.code == 400 and include_thinking and "thinking" in msg.lower():
                    include_thinking = False
                    thinking_downgraded = True
                    continue
                last_err = RuntimeError(f"Gemini API HTTP {exc.code} ({model_name}): {msg}")
                low_msg = msg.lower()
                is_daily_quota = exc.code == 429 and (
                    "per day" in low_msg
                    or "free_tier_requests" in low_msg
                    or ("exceeded your current quota" in low_msg and "retry in" in low_msg)
                )
                if is_daily_quota:
                    if cand_idx + 1 < len(model_candidates):
                        cand_idx += 1
                        model_name = model_candidates[cand_idx]
                        include_thinking = bool(self.thinking_level)
                        attempt = 0
                        if on_retry is not None:
                            on_retry(1, max_attempts, f"FALLBACK->{model_name}", 1.0)
                        self._wait_retry(1.0, interrupt_event, cancel_check)
                        continue
                    if self.quota_sleep_s > 0.0:
                        if on_retry is not None:
                            on_retry(attempt + 1, max_attempts, "QUOTA_SLEEP", self.quota_sleep_s)
                        self._wait_retry(self.quota_sleep_s, interrupt_event, cancel_check)
                        cand_idx = 0
                        model_name = model_candidates[0]
                        attempt = 0
                        continue
                    raise RuntimeError(
                        f"Gemini API daily quota exhausted for {model_name} (switch model with [M] or --model): {msg}"
                    ) from exc
                if exc.code in (429, 500, 503) and attempt < max_attempts - 1:
                    base_delay = min(16.0, 2.5 * (2**attempt))
                    jitter = self._rng.uniform(0.85, 1.15)
                    delay = _parse_retry_after(exc.headers, base_delay * jitter)
                    if on_retry is not None:
                        on_retry(attempt + 1, max_attempts, f"HTTP {exc.code}", delay)
                    self._wait_retry(delay, interrupt_event, cancel_check)
                    attempt += 1
                    continue
                raise last_err from exc
            except TimeoutError as exc:
                last_err = RuntimeError(f"Gemini API read timeout ({model_name}, >{self.timeout_s:.0f}s)")
                if attempt < max_attempts - 1:
                    delay = min(10.0, 2.0 * (attempt + 1)) * self._rng.uniform(0.85, 1.15)
                    if on_retry is not None:
                        on_retry(attempt + 1, max_attempts, "TIMEOUT", delay)
                    self._wait_retry(delay, interrupt_event, cancel_check)
                    attempt += 1
                    continue
                raise last_err from exc
            except urllib.error.URLError as exc:
                elapsed = (time.perf_counter() - t0) * 1000.0
                last_err = RuntimeError(
                    f"Gemini API network error ({model_name}) after {elapsed:.0f}ms: {exc.reason}"
                )
                if attempt < max_attempts - 1:
                    delay = min(20.0, 2.5 * (2**attempt)) * self._rng.uniform(0.85, 1.15)
                    if on_retry is not None:
                        on_retry(attempt + 1, max_attempts, "NET_ERR", delay)
                    self._wait_retry(delay, interrupt_event, cancel_check)
                    attempt += 1
                    continue
                raise last_err from exc

        if raw_payload is None:
            raise last_err or RuntimeError("Gemini API returned no payload.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        effective_thinking = self.thinking_level if include_thinking else None
        return self._parse_decision(
            model_name,
            raw_payload,
            latency_ms,
            observation=observation,
            effective_thinking=effective_thinking,
            thinking_downgraded=thinking_downgraded,
            prompt_hash=prompt_hash,
            request_payload=body if self.log_prompts else None,
        )
