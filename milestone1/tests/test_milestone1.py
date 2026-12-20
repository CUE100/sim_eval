from __future__ import annotations

import unittest

from milestone1.engine.physics import compute_heat_field, compute_weather, effective_temp_at
from milestone1.engine.registry import load_registry
from milestone1.engine.sim import Simulation
from milestone1.engine.world import Cell, create_world


class Milestone1Tests(unittest.TestCase):
    def test_global_clock_and_identical_temp_at_same_spot(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=16, height=16, seed=42, agent_count=2, start_hour=22.0)
        sim = Simulation(world, reg)

        sim.step_all({"agent_1": {"verb": "rest"}, "agent_2": {"verb": "rest"}})
        obs1 = sim.build_observation("agent_1")
        obs2 = sim.build_observation("agent_2")
        self.assertEqual(obs1["clock"], obs2["clock"])
        self.assertEqual(obs1["weather"], obs2["weather"])
        self.assertNotIn("goal", obs1["self"])

        a1 = world.agents["agent_1"]
        a2 = world.agents["agent_2"]
        a2.x, a2.y = a1.x, a1.y
        obs1 = sim.build_observation("agent_1")
        obs2 = sim.build_observation("agent_2")
        self.assertEqual(obs1["local_temp_c"], obs2["local_temp_c"])
        self.assertEqual(obs1["wind_exposure"], obs2["wind_exposure"])

    def test_emergent_wind_blocking_from_placed_blocks(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=15, height=15, seed=7, agent_count=1, start_hour=2.0)
        for y in range(world.height):
            for x in range(world.width):
                world.grid[y][x] = Cell()
        ag = world.agents["agent_1"]
        ag.x, ag.y = 7, 7
        ag.inventory = {"wood": 4}
        sim = Simulation(world, reg)

        open_temp, open_exp = effective_temp_at(world, reg, sim.weather, sim.heat_field, 7, 7)
        self.assertAlmostEqual(open_exp, 1.0)

        for d in ("up", "down", "left", "right"):
            sim.step_all({"agent_1": {"verb": "place", "item": "wood", "dir": d}})

        enclosed_temp, enclosed_exp = effective_temp_at(world, reg, sim.weather, sim.heat_field, 7, 7)
        self.assertLess(enclosed_exp, open_exp)
        self.assertGreater(enclosed_temp, open_temp)

    def test_data_driven_combine_fire_radiates_heat(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=15, height=15, seed=9, agent_count=1, start_hour=2.0)
        for y in range(world.height):
            for x in range(world.width):
                world.grid[y][x] = Cell()
        ag = world.agents["agent_1"]
        ag.x, ag.y = 7, 7
        ag.inventory = {"stone": 1, "wood": 1}
        sim = Simulation(world, reg)
        sim.weather = compute_weather(2.0 * 3600.0, 9, reg)
        temp_before, _ = effective_temp_at(world, reg, sim.weather, sim.heat_field, 7, 7)

        if not sim.weather.wet:
            rec = sim.step_all({"agent_1": {"verb": "combine", "item": "stone", "item_b": "wood", "dir": "up"}})
            self.assertTrue(rec.outcomes["agent_1"]["ok"])
            self.assertEqual(world.cell(7, 6).material, "fire")
            heat = compute_heat_field(world, reg)
            self.assertGreater(heat[7][7], 5.0)
            temp_after, _ = effective_temp_at(world, reg, sim.weather, heat, 7, 7)
            self.assertGreater(temp_after, temp_before + 5.0)


if __name__ == "__main__":
    unittest.main()
