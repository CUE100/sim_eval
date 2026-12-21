from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True, slots=True)
class WorldRegistry:
    """Data-driven catalog of natural items, recipes, and structures."""

    items: dict[str, dict[str, Any]]
    recipes: list[dict[str, Any]]
    structures: dict[str, dict[str, Any]]

    def item(self, name: str) -> dict[str, Any] | None:
        return self.items.get(name)

    def item_prop(self, name: str, key: str, default: Any = None) -> Any:
        entry = self.items.get(name)
        return default if entry is None else entry.get(key, default)

    def item_weight(self, name: str) -> float:
        return float(self.item_prop(name, "weight", 1.0))

    def valid_items(self) -> tuple[str, ...]:
        return tuple(self.items.keys())

    def structure(self, kind: str) -> dict[str, Any] | None:
        return self.structures.get(kind)

    def structure_prop(self, kind: str, key: str, default: Any = None) -> Any:
        entry = self.structures.get(kind)
        return default if entry is None else entry.get(key, default)

    def valid_structures(self) -> tuple[str, ...]:
        return tuple(self.structures.keys())

    def find_recipe(self, recipe_id: str) -> dict[str, Any] | None:
        target = recipe_id.strip().lower()
        for r in self.recipes:
            if str(r.get("id", "")).lower() == target:
                return r
        return None

    def gatherable_items_for(self, feature_value: str, terrain_value: str) -> list[tuple[str, int]]:
        """Return (item_name, default_yield) pairs gatherable from a feature or terrain."""
        found: list[tuple[str, int]] = []
        for item_name, spec in self.items.items():
            gf = spec.get("gather_from") or []
            if feature_value in gf:
                dy_map = spec.get("default_yield") or {}
                found.append((item_name, int(dy_map.get(feature_value, 1))))
        if not found:
            for item_name, spec in self.items.items():
                gt = spec.get("gather_from_terrain") or []
                if terrain_value in gt:
                    found.append((item_name, int(spec.get("default_terrain_yield", 1))))
        return found

    def item_map_char(self, name: str) -> str:
        return str(self.item_prop(name, "map_char", "*"))

    def structure_map_char(self, kind: str) -> str:
        return str(self.structure_prop(kind, "map_char", "H"))


def _validate_registry(
    items: dict[str, dict[str, Any]],
    recipes: list[dict[str, Any]],
    structures: dict[str, dict[str, Any]],
) -> None:
    for r in recipes:
        rid = r.get("id")
        if not rid:
            raise ValueError(f"Recipe missing 'id': {r}")
        for k in (r.get("inputs") or {}):
            if k not in items:
                raise ValueError(f"Recipe '{rid}' references unknown input item '{k}'.")
        for k in (r.get("outputs") or {}):
            if k not in items:
                raise ValueError(f"Recipe '{rid}' references unknown output item '{k}'.")
    for kind, spec in structures.items():
        for k in (spec.get("cost") or {}):
            if k not in items:
                raise ValueError(f"Structure '{kind}' cost references unknown item '{k}'.")


_DEFAULT_CACHE: WorldRegistry | None = None


def load_registry(data_dir: Path | None = None) -> WorldRegistry:
    global _DEFAULT_CACHE
    if data_dir is None and _DEFAULT_CACHE is not None:
        return _DEFAULT_CACHE
    base = data_dir or DEFAULT_DATA_DIR
    items = json.loads((base / "items.json").read_text(encoding="utf-8"))
    recipes = json.loads((base / "recipes.json").read_text(encoding="utf-8"))
    structures = json.loads((base / "structures.json").read_text(encoding="utf-8"))
    _validate_registry(items, recipes, structures)
    reg = WorldRegistry(items=items, recipes=recipes, structures=structures)
    if data_dir is None:
        _DEFAULT_CACHE = reg
    return reg
