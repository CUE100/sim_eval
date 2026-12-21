from __future__ import annotations

import random
import time
from typing import Any, Protocol

from city_eval.sim.agent import ActionType
from city_eval.sim.gemini_policy import PolicyDecision


class AgentPolicy(Protocol):
    model: str

    def decide(self, observation: dict[str, Any], **kwargs: Any) -> PolicyDecision: ...
    def commit_turn(self, observation: dict[str, Any], decision: PolicyDecision, outcome: str | None = None) -> None: ...
    def set_model(self, model: str) -> str: ...
    def cycle_model(self, step: int = 1) -> str: ...


class RandomPolicy:
    """Uniform random baseline over possible_actions (or valid_actions if ablated)."""

    def __init__(self, *, seed: int = 42, model: str = "baseline-random") -> None:
        self.model = model
        self._rng = random.Random(seed)

    def set_model(self, model: str) -> str:
        self.model = model
        return self.model

    def cycle_model(self, step: int = 1) -> str:
        return self.model

    def commit_turn(self, observation: dict[str, Any], decision: PolicyDecision, outcome: str | None = None) -> None:
        pass

    def decide(self, observation: dict[str, Any], **_: Any) -> PolicyDecision:
        t0 = time.perf_counter()
        possible = observation.get("possible_actions")
        if possible:
            choice = self._rng.choice(possible)
            action = str(choice.get("action", ActionType.REST.value))
            direction = str(choice.get("dir", ""))
            item = str(choice.get("item", ""))
            structure = str(choice.get("structure", ""))
            target = str(choice.get("target", ""))
        else:
            valid = observation.get("valid_actions") or [a.value for a in ActionType]
            action = str(self._rng.choice(valid))
            direction = ""
            item = ""
            structure = ""
            target = ""
        return PolicyDecision(
            model=self.model,
            action=action,
            dir=direction,
            structure=structure,
            reasoning="random baseline selection",
            say="",
            memory="",
            target=target,
            item=item,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=0,
            output_tokens=0,
            parse_ok=True,
            raw_text="",
        )


class GreedySurvivalPolicy:
    """Deterministic survival heuristic baseline for empirical comparison against LLMs."""

    def __init__(self, *, seed: int = 42, model: str = "baseline-greedy-survival") -> None:
        self.model = model
        self._rng = random.Random(seed)

    def set_model(self, model: str) -> str:
        self.model = model
        return self.model

    def cycle_model(self, step: int = 1) -> str:
        return self.model

    def commit_turn(self, observation: dict[str, Any], decision: PolicyDecision, outcome: str | None = None) -> None:
        pass

    def _pick(self, opts: list[dict[str, Any]], reason: str, t0: float) -> PolicyDecision:
        choice = opts[0]
        return PolicyDecision(
            model=self.model,
            action=str(choice.get("action", ActionType.REST.value)),
            dir=str(choice.get("dir", "")),
            structure=str(choice.get("structure", "")),
            reasoning=reason,
            say="",
            memory="",
            target=str(choice.get("target", "")),
            item=str(choice.get("item", "")),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=0,
            output_tokens=0,
            parse_ok=True,
            raw_text="",
        )

    def decide(self, observation: dict[str, Any], **_: Any) -> PolicyDecision:
        t0 = time.perf_counter()
        me = observation.get("self", {})
        env = observation.get("environment", {})
        possible: list[dict[str, Any]] = list(observation.get("possible_actions") or [])
        by_action: dict[str, list[dict[str, Any]]] = {}
        for opt in possible:
            by_action.setdefault(str(opt.get("action", "")), []).append(opt)

        water = float(me.get("water", 100.0))
        food = float(me.get("food", 100.0))
        energy = float(me.get("energy", 100.0))
        temp_c = float(env.get("temperature_c", 20.0))

        health = float(me.get("health", 100.0))
        if health < 70.0 and "use" in by_action:
            heals = [u for u in by_action["use"] if u.get("item") in ("poultice", "roasted_berries")]
            if heals:
                return self._pick(heals, "heal injury", t0)
        if water < 75.0 and "drink" in by_action:
            return self._pick(by_action["drink"], "drink to restore water", t0)
        if water < 75.0 and "use" in by_action:
            pots = [u for u in by_action["use"] if u.get("item") == "filled_pot"]
            if pots:
                return self._pick(pots, "drink from clay pot", t0)
        if food < 75.0 and "eat" in by_action:
            return self._pick(by_action["eat"], "eat to restore food", t0)
        if food < 75.0 and "use" in by_action:
            foods = [u for u in by_action["use"] if u.get("item") in ("roasted_berries", "berries")]
            if foods:
                return self._pick(foods, "eat carried food", t0)
        if energy < 35.0 and "rest" in by_action:
            return self._pick(by_action["rest"], "rest to recover energy", t0)
        if "craft" in by_action:
            return self._pick(by_action["craft"], "craft available item", t0)
        if (temp_c <= 5.0 or env.get("time_of_day") == "night") and "build_fire" in by_action:
            return self._pick(by_action["build_fire"], "build fire for warmth/light", t0)
        if "build_shelter" in by_action:
            return self._pick(by_action["build_shelter"], "build shelter for exposure protection", t0)
        if "plant" in by_action:
            return self._pick(by_action["plant"], "plant seeds for future food", t0)
        if "gather" in by_action:
            return self._pick(by_action["gather"], "gather nearby resource", t0)

        safe_moves = [
            m
            for act in ("move_up", "move_down", "move_left", "move_right")
            for m in by_action.get(act, [])
            if "warning" not in m
        ]
        if safe_moves:
            return self._pick([self._rng.choice(safe_moves)], "explore safe adjacent tile", t0)
        if "rest" in by_action:
            return self._pick(by_action["rest"], "no safe move, resting", t0)
        return PolicyDecision(
            model=self.model,
            action=ActionType.REST.value,
            reasoning="fallback rest",
            say="",
            memory="",
            target="",
            item="",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=0,
            output_tokens=0,
            parse_ok=True,
            raw_text="",
        )
