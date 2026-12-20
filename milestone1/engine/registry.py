from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Registry:
    materials: dict[str, dict[str, Any]]
    interactions: list[dict[str, Any]]
    climate: dict[str, Any]

    def prop(self, material: str | None, key: str, default: Any = None) -> Any:
        if not material or material not in self.materials:
            return default
        return self.materials[material].get(key, default)

    def find_interaction(self, item_a: str, item_b: str) -> dict[str, Any] | None:
        pair = sorted((item_a, item_b))
        for rule in self.interactions:
            if sorted(rule.get("inputs", [])) == pair:
                return rule
        return None


def load_registry(data_dir: Path | None = None) -> Registry:
    base = data_dir or (Path(__file__).resolve().parents[1] / "data")
    materials = json.loads((base / "materials.json").read_text(encoding="utf-8"))
    interactions = json.loads((base / "interactions.json").read_text(encoding="utf-8"))
    climate = json.loads((base / "climate.json").read_text(encoding="utf-8"))
    return Registry(materials=materials, interactions=interactions, climate=climate)
