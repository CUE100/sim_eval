from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Categories auto-tracked in spatial landmark memory.
_LANDMARK_FEATURES: frozenset[str] = frozenset(
    {"oak_tree", "pine_tree", "berry_bush", "boulder", "bush", "wildflowers", "fallen_log", "loose_stone"}
)
_LANDMARK_TERRAINS: frozenset[str] = frozenset({"shallow_water", "deep_water", "shore", "rocky_ground"})
_CHAR_TO_CATEGORY: dict[str, str] = {
    "~": "water",
    "T": "tree",
    "O": "boulder",
    "B": "berry_bush",
    "b": "bush",
    "v": "wildflowers",
    "n": "shore",
    "r": "rocky_ground",
    "w": "fallen_log",
    "s": "loose_stone",
    "H": "shelter",
    "F": "campfire",
    "W": "windbreak",
    "P": "cache_pit",
    "M": "marker",
    "C": "ripe_crop",
}


def _clean_text(text: str, max_len: int) -> str:
    return " ".join(str(text).split()).strip()[:max_len]


@dataclass(slots=True)
class Landmark:
    category: str
    x: int
    y: int
    clock: str
    note: str = ""

    def to_rel_dict(self, ax: int, ay: int) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "kind": self.category,
            "x": self.x,
            "y": self.y,
            "dx": self.x - ax,
            "dy": self.y - ay,
        }
        if self.note:
            entry["note"] = self.note
        return entry

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.category, "x": self.x, "y": self.y, "clock": self.clock}
        if self.note:
            d["note"] = self.note
        return d


@dataclass(slots=True)
class AgentSighting:
    name: str
    x: int
    y: int
    last_action: str
    clock: str

    def to_rel_dict(self, ax: int, ay: int) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "dx": self.x - ax,
            "dy": self.y - ay,
            "last_action": self.last_action,
            "seen_at": self.clock,
        }


@dataclass(slots=True)
class Episode:
    clock: str
    kind: str
    summary: str
    tags: tuple[str, ...] = ()


@dataclass(slots=True)
class AgentMemory:
    """Client-side spatial, episodic, and planning memory for an AI agent."""

    reflect_every: int = 8
    max_per_category: int = 2
    max_episodes: int = 24
    landmarks: dict[tuple[str, int, int], Landmark] = field(default_factory=dict)
    last_seen_agents: dict[str, AgentSighting] = field(default_factory=dict)
    episodes: list[Episode] = field(default_factory=list)
    plan: str = ""
    social_notes: str = ""
    reflection: str = ""
    turns_since_reflect: int = 0
    last_had_issue: bool = False
    plan_updates: int = 0
    reflection_count: int = 0
    social_note_updates: int = 0

    def observe(self, obs: dict[str, Any]) -> None:
        """Auto-extract spatial landmarks and sightings from the current observation."""
        me = obs.get("self") or {}
        ax = int(me.get("x", 0))
        ay = int(me.get("y", 0))
        clock = str((obs.get("environment") or {}).get("clock", ""))

        # 1. Scan visible local_map glyphs.
        local_map = obs.get("local_map") or []
        if local_map:
            half_y = len(local_map) // 2
            for ry, row in enumerate(local_map):
                half_x = len(row) // 2
                for rx, ch in enumerate(row):
                    cat = _CHAR_TO_CATEGORY.get(ch)
                    if cat is None:
                        continue
                    wx = ax + (rx - half_x)
                    wy = ay + (ry - half_y)
                    self._record_landmark(cat, wx, wy, clock)

        # 2. Record visible structures with rich metadata (e.g., marker notes).
        for st in obs.get("nearby_structures") or []:
            wx = int(st.get("x", ax + int(st.get("dx", 0))))
            wy = int(st.get("y", ay + int(st.get("dy", 0))))
            cat = str(st.get("kind", "structure"))
            note = str(st.get("note", ""))
            self._record_landmark(cat, wx, wy, clock, note=note)

        # 3. Record visible adjacent terrain/features if not already seen.
        dir_deltas = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
        for d_name, adj in (obs.get("adjacent") or {}).items():
            if not adj.get("in_bounds"):
                continue
            dx, dy = dir_deltas.get(d_name, (0, 0))
            wx, wy = ax + dx, ay + dy
            feat = str(adj.get("feature", "none"))
            terr = str(adj.get("terrain", ""))
            if feat in _LANDMARK_FEATURES and not adj.get("depleted"):
                self._record_landmark(feat, wx, wy, clock)
            elif terr in _LANDMARK_TERRAINS:
                cat = "water" if "water" in terr else terr
                self._record_landmark(cat, wx, wy, clock)

        # 4. Track last-seen agents & record sightings in episodes when newly seen.
        for other in obs.get("nearby_agents") or []:
            name = str(other.get("name", ""))
            if not name:
                continue
            wx = ax + int(other.get("dx", 0))
            wy = ay + int(other.get("dy", 0))
            act = str(other.get("last_action", "idle"))
            prev = self.last_seen_agents.get(name)
            self.last_seen_agents[name] = AgentSighting(name=name, x=wx, y=wy, last_action=act, clock=clock)
            if prev is None or (prev.x, prev.y) != (wx, wy) and prev.clock != clock:
                self._add_episode(clock, "social", f"Saw {name} at ({wx},{wy}) doing {act}", ("social", name.lower()))

        # 5. Record heard messages.
        for msg in obs.get("heard_messages") or []:
            sender = str(msg.get("from", "unknown"))
            text = _clean_text(str(msg.get("text", "")), 90)
            if text:
                self._add_episode(clock, "heard", f'{sender} said: "{text}"', ("social", "speech", sender.lower()))

        self._prune_landmarks(ax, ay)

    def _record_landmark(self, category: str, x: int, y: int, clock: str, *, note: str = "") -> None:
        key = (category, x, y)
        existing = self.landmarks.get(key)
        if existing is not None:
            existing.clock = clock
            if note:
                existing.note = _clean_text(note, 120)
        else:
            self.landmarks[key] = Landmark(category=category, x=x, y=y, clock=clock, note=_clean_text(note, 120))

    def _prune_landmarks(self, ax: int, ay: int) -> None:
        by_cat: dict[str, list[tuple[tuple[str, int, int], Landmark]]] = {}
        for k, lm in self.landmarks.items():
            by_cat.setdefault(lm.category, []).append((k, lm))
        keep: dict[tuple[str, int, int], Landmark] = {}
        for cat, items in by_cat.items():
            # Always keep more markers/shelters/cache_pits; trim common natural nodes to nearest N.
            cap = 4 if cat in ("marker", "cache_pit", "shelter", "campfire") else self.max_per_category
            items.sort(key=lambda pair: (0 if pair[1].note else 1, math.hypot(pair[1].x - ax, pair[1].y - ay)))
            for k, lm in items[:cap]:
                keep[k] = lm
        self.landmarks = keep

    def _add_episode(self, clock: str, kind: str, summary: str, tags: tuple[str, ...] = ()) -> None:
        clean = _clean_text(summary, 130)
        if self.episodes and self.episodes[-1].summary == clean:
            return
        self.episodes.append(Episode(clock=clock, kind=kind, summary=clean, tags=tags))
        if len(self.episodes) > self.max_episodes:
            self.episodes = self.episodes[-self.max_episodes :]

    def record_turn(
        self,
        obs: dict[str, Any],
        *,
        action: str,
        outcome: str,
        plan: str = "",
        social_notes: str = "",
        reflection: str = "",
        say: str = "",
    ) -> None:
        """Update scratchpad and episodic log after an executed step."""
        clock = str((obs.get("environment") or {}).get("clock", ""))
        self.turns_since_reflect += 1

        clean_plan = _clean_text(plan, 180)
        if clean_plan and clean_plan != self.plan:
            self.plan = clean_plan
            self.plan_updates += 1

        clean_social = _clean_text(social_notes, 200)
        if clean_social and clean_social != self.social_notes:
            self.social_notes = clean_social
            self.social_note_updates += 1

        clean_ref = _clean_text(reflection, 220)
        if clean_ref:
            self.reflection = clean_ref
            self.reflection_count += 1
            self.turns_since_reflect = 0

        low_out = outcome.lower()
        is_fail = low_out.startswith("failed") or low_out.startswith("blocked") or "invalid" in low_out
        is_dmg = "injured" in low_out or "died" in low_out or "tool_broke" in low_out or "oversatiated" in low_out
        self.last_had_issue = is_fail or is_dmg

        if action in ("craft", "build", "build_shelter", "build_fire", "dismantle", "repair", "stash", "take", "give", "plant", "use"):
            tags = (action,)
            if is_fail:
                tags = (*tags, "failure")
            self._add_episode(clock, action, f"{action} -> {outcome}", tags)
        elif is_fail:
            self._add_episode(clock, "failure", f"{action} failed: {outcome}", ("failure", action))
        elif is_dmg:
            self._add_episode(clock, "alert", f"{action}: {outcome}", ("alert", "health"))

        if say:
            self._add_episode(clock, "said", f'You said: "{_clean_text(say, 80)}"', ("social", "speech"))

    def should_reflect(self) -> bool:
        return self.last_had_issue or self.turns_since_reflect >= max(1, self.reflect_every)

    def retrieve_relevant_episodes(self, obs: dict[str, Any], limit: int = 5) -> list[str]:
        if not self.episodes:
            return []
        me = obs.get("self") or {}
        want_tags: set[str] = set()
        if obs.get("nearby_agents") or obs.get("heard_messages"):
            want_tags.add("social")
            for o in obs.get("nearby_agents") or []:
                want_tags.add(str(o.get("name", "")).lower())
        if float(me.get("health", 100.0)) < 80.0:
            want_tags.update(("alert", "health", "use"))
        if self.last_had_issue:
            want_tags.add("failure")

        scored: list[tuple[float, int, Episode]] = []
        n = len(self.episodes)
        for idx, ep in enumerate(self.episodes):
            recency = (idx + 1) / n
            tag_boost = 0.65 if (want_tags and any(t in want_tags for t in ep.tags)) else 0.0
            kind_boost = 0.35 if ep.kind in ("craft", "build", "give", "stash", "take", "failure", "alert", "heard") else 0.0
            scored.append((recency + tag_boost + kind_boost, idx, ep))

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        picked = sorted(scored[:limit], key=lambda t: t[1])
        return [f"[{ep.clock}] {ep.summary}" for _, _, ep in picked]

    def to_observation_block(self, obs: dict[str, Any]) -> dict[str, Any]:
        me = obs.get("self") or {}
        ax = int(me.get("x", 0))
        ay = int(me.get("y", 0))
        ranked = sorted(self.landmarks.values(), key=lambda lm: math.hypot(lm.x - ax, lm.y - ay))
        block: dict[str, Any] = {
            "known_places": [lm.to_rel_dict(ax, ay) for lm in ranked[:14]],
        }
        if self.last_seen_agents:
            block["last_seen_agents"] = [s.to_rel_dict(ax, ay) for s in self.last_seen_agents.values()]
        eps = self.retrieve_relevant_episodes(obs, limit=5)
        if eps:
            block["relevant_episodes"] = eps
        if self.plan:
            block["plan"] = self.plan
        if self.social_notes:
            block["social_notes"] = self.social_notes
        if self.reflection:
            block["reflection"] = self.reflection
        if self.should_reflect():
            block["reflect_now"] = True
        return block

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan,
            "social_notes": self.social_notes,
            "reflection": self.reflection,
            "landmark_count": len(self.landmarks),
            "known_agents": list(sorted(self.last_seen_agents.keys())),
            "episode_count": len(self.episodes),
            "plan_updates": self.plan_updates,
            "reflection_count": self.reflection_count,
            "social_note_updates": self.social_note_updates,
        }
