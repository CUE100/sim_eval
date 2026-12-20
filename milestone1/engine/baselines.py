from __future__ import annotations

import random
import time
from typing import Any

from milestone1.engine.sim import VERBS


class RandomM1Policy:
    def __init__(self, *, seed: int = 42, model: str = "baseline-random") -> None:
        self.model = model
        self._rng = random.Random(seed)

    def commit(self, obs: dict[str, Any], decision: dict[str, Any], outcome: str) -> None:
        pass

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        possible = obs.get("possible_actions")
        if possible:
            choice = dict(self._rng.choice(possible))
        else:
            choice = {"verb": self._rng.choice(VERBS), "dir": self._rng.choice(("up", "down", "left", "right"))}
        choice.setdefault("reasoning", "random baseline")
        choice.setdefault("memory", "")
        choice.setdefault("say", "")
        choice["parse_ok"] = True
        choice["model"] = self.model
        choice["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        choice["prompt_tokens"] = 0
        choice["output_tokens"] = 0
        choice["est_cost_usd"] = 0.0
        return choice


class GreedyM1Policy:
    def __init__(self, *, seed: int = 42, model: str = "baseline-greedy") -> None:
        self.model = model
        self._rng = random.Random(seed)

    def commit(self, obs: dict[str, Any], decision: dict[str, Any], outcome: str) -> None:
        pass

    def _wrap(self, action: dict[str, Any], reason: str, t0: float) -> dict[str, Any]:
        out = dict(action)
        out["reasoning"] = reason
        out.setdefault("memory", "")
        out.setdefault("say", "")
        out["parse_ok"] = True
        out["model"] = self.model
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        out["prompt_tokens"] = 0
        out["output_tokens"] = 0
        out["est_cost_usd"] = 0.0
        return out

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        me = obs.get("self", {})
        temp = float(obs.get("local_temp_c", 18.0))
        possible = list(obs.get("possible_actions") or [])
        by_verb: dict[str, list[dict[str, Any]]] = {}
        for act in possible:
            by_verb.setdefault(str(act.get("verb", "")), []).append(act)

        if float(me.get("water", 100.0)) < 75.0 and "drink" in by_verb:
            return self._wrap(by_verb["drink"][0], "restore water", t0)
        if float(me.get("food", 100.0)) < 75.0 and "eat" in by_verb:
            return self._wrap(by_verb["eat"][0], "restore food", t0)
        if temp < 8.0 and "combine" in by_verb:
            return self._wrap(by_verb["combine"][0], "make/feed fire for warmth", t0)
        if float(me.get("energy", 100.0)) < 35.0 and "rest" in by_verb:
            return self._wrap(by_verb["rest"][0], "restore energy", t0)
        if "pick_up" in by_verb:
            return self._wrap(by_verb["pick_up"][0], "gather nearby resource", t0)
        if "move" in by_verb:
            return self._wrap(self._rng.choice(by_verb["move"]), "explore", t0)
        if "rest" in by_verb:
            return self._wrap(by_verb["rest"][0], "rest", t0)
        return self._wrap({"verb": "rest"}, "fallback rest", t0)
