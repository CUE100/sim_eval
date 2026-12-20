"""Property-based physical materials and composite objects (zero hardcoded crafting recipes)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class MaterialProps:
    name: str
    mass: float  # kg
    buoyancy: float  # kg of total weight supported in water (including its own mass)
    hardness: float  # 1-10
    bindable: bool = False  # True for vines/fibers that can bind parts together

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mass": self.mass,
            "buoyancy": self.buoyancy,
            "hardness": self.hardness,
            "bindable": self.bindable,
        }


MATERIALS: dict[str, MaterialProps] = {
    "wood_log": MaterialProps("wood_log", mass=10.0, buoyancy=24.0, hardness=4.0),
    "branch": MaterialProps("branch", mass=3.0, buoyancy=7.0, hardness=2.0),
    "vine": MaterialProps("vine", mass=0.5, buoyancy=0.6, hardness=1.0, bindable=True),
    "stone": MaterialProps("stone", mass=25.0, buoyancy=4.0, hardness=9.0),
}


@dataclass(slots=True)
class PhysicalObject:
    """A physical item or composite structure defined purely by its constituent materials."""

    obj_id: str
    parts: list[str] = field(default_factory=list)
    x: int | None = None
    y: int | None = None

    @property
    def total_mass(self) -> float:
        return round(sum(MATERIALS[p].mass for p in self.parts if p in MATERIALS), 2)

    @property
    def total_buoyancy(self) -> float:
        return round(sum(MATERIALS[p].buoyancy for p in self.parts if p in MATERIALS), 2)

    @property
    def net_lift(self) -> float:
        """Extra load (kg) this object can float on water without sinking."""
        return round(self.total_buoyancy - self.total_mass, 2)

    @property
    def has_bindable(self) -> bool:
        return any(MATERIALS[p].bindable for p in self.parts if p in MATERIALS)

    def can_float(self, extra_load: float = 0.0) -> bool:
        """Emergent flotation check: buoyancy must support total mass + any load on top."""
        return self.total_buoyancy >= (self.total_mass + extra_load)

    def supports_shallow_crossing(self) -> bool:
        """Dense heavy material resting in shallow water can form a walkable footing."""
        return self.total_mass >= 25.0 and self.total_buoyancy < self.total_mass

    def attach(self, other: PhysicalObject, *, new_id: str, binder_parts: list[str] | None = None) -> PhysicalObject:
        """Combine two objects (and optional binder material) into one composite structure."""
        combined = list(self.parts) + list(other.parts) + list(binder_parts or [])
        return PhysicalObject(obj_id=new_id, parts=combined, x=self.x, y=self.y)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.obj_id,
            "parts": list(self.parts),
            "mass": self.total_mass,
            "buoyancy": self.total_buoyancy,
            "net_lift": self.net_lift,
            "x": self.x,
            "y": self.y,
        }
