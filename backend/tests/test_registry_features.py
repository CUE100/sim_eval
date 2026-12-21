from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from city_eval.sim.agent import (
    ActionType,
    AgentState,
    SimulationEngine,
    Structure,
)
from city_eval.sim.gemini_policy import build_world_reference
from city_eval.world.climate import SECONDS_PER_HOUR
from city_eval.world.registry import load_registry
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState


def _flat_world(w: int = 16, h: int = 16, seed: int = 42, hour: float = 12.0) -> WorldState:
    tiles = [[Tile(x=x, y=y, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.6) for x in range(w)] for y in range(h)]
    return WorldState(config=WorldConfig(width=w, height=h, seed=seed), tiles=tiles, world_time_s=hour * SECONDS_PER_HOUR)


class RegistryFeaturesTests(unittest.TestCase):
    def test_registry_loads_and_validates_bad_recipe(self) -> None:
        reg = load_registry()
        self.assertIn("fiber", reg.valid_items())
        self.assertIn("clay_pot", reg.valid_items())
        self.assertIn("windbreak", reg.valid_structures())
        prompt = build_world_reference(registry=reg)
        self.assertIn("roasted_berries", prompt)
        self.assertIn("cache_pit", prompt)
        self.assertIn("marker", prompt)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "items.json").write_text(json.dumps({"wood": {"weight": 1.0}}), encoding="utf-8")
            (d / "recipes.json").write_text(
                json.dumps([{"id": "bad", "inputs": {"ghost": 1}, "outputs": {"wood": 1}}]), encoding="utf-8"
            )
            (d / "structures.json").write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_registry(d)

    def test_gather_natural_materials_and_tool_bonuses(self) -> None:
        world = _flat_world()
        world.tiles[4][5] = Tile(x=5, y=4, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.5, feature=FeatureType.BUSH)
        world.tiles[5][6] = Tile(x=6, y=5, terrain=TerrainType.SHORE, elevation=0.35, moisture=0.8)
        world.tiles[6][5] = Tile(x=5, y=6, terrain=TerrainType.ROCKY_GROUND, elevation=0.85, moisture=0.2)
        world.tiles[5][4] = Tile(x=4, y=5, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.6, feature=FeatureType.BERRY_BUSH)

        ag = AgentState(agent_id="a1", name="Agent-1", x=5, y=5)
        eng = SimulationEngine(world, ag)

        self.assertTrue(eng.step(ActionType.GATHER.value, direction="up", item="fiber").success)
        self.assertEqual(ag.get_item("fiber"), 1)
        self.assertTrue(eng.step(ActionType.GATHER.value, direction="right", item="clay").success)
        self.assertEqual(ag.get_item("clay"), 1)
        self.assertTrue(eng.step(ActionType.GATHER.value, direction="down", item="flint").success)
        self.assertEqual(ag.get_item("flint"), 1)
        self.assertTrue(eng.step(ActionType.GATHER.value, direction="left", item="berries").success)
        self.assertEqual(ag.get_item("berries"), 1)

        # Sharp flint boosts fiber yield (+1 -> 2 gathered in one action).
        ag.add_item("sharp_flint", 1)
        self.assertTrue(eng.step(ActionType.GATHER.value, direction="up", item="fiber").success)
        self.assertEqual(ag.get_item("fiber"), 3)

    def test_crafting_cord_bundle_sharp_flint_and_carry_bonus(self) -> None:
        world = _flat_world()
        ag = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, inventory={"fiber": 4, "flint": 1, "stone": 1})
        eng = SimulationEngine(world, ag)
        base_cap = ag.effective_max_carry(eng.registry)

        self.assertTrue(eng.step(ActionType.CRAFT.value, item="cord").success)
        self.assertEqual(ag.get_item("cord"), 1)
        self.assertTrue(eng.step(ActionType.CRAFT.value, item="bundle").success)
        self.assertEqual(ag.get_item("bundle"), 1)
        self.assertEqual(ag.effective_max_carry(eng.registry), base_cap + 12)

        # sharp_flint keeps stone!
        self.assertTrue(eng.step(ActionType.CRAFT.value, item="sharp_flint").success)
        self.assertEqual(ag.get_item("sharp_flint"), 1)
        self.assertEqual(ag.get_item("stone"), 1)

    def test_fire_and_water_recipes_torch_pot_poultice_and_refuel(self) -> None:
        world = _flat_world(hour=23.0)
        world.tiles[5][6] = Tile(x=6, y=5, terrain=TerrainType.SHALLOW_WATER, elevation=0.2, moisture=1.0)
        ag = AgentState(
            agent_id="a1",
            name="Agent-1",
            x=5,
            y=5,
            health=60.0,
            food=50.0,
            water=40.0,
            inventory={"wood": 2, "cord": 1, "berries": 2, "clay": 2, "herb": 1},
        )
        eng = SimulationEngine(world, ag)

        # Fails without campfire.
        self.assertEqual(eng.step(ActionType.CRAFT.value, item="torch").outcome, "failed_requires_nearby_campfire")

        eng.structures.append(Structure("campfire", 4, 5, "Agent-1", expires_at_s=world.world_time_s + 3600.0))
        env_before_torch = eng.current_environment("a1")
        self.assertTrue(eng.step(ActionType.CRAFT.value, item="torch").success)
        self.assertTrue(eng.step(ActionType.CRAFT.value, item="roasted_berries").success)
        self.assertTrue(eng.step(ActionType.CRAFT.value, item="clay_pot").success)
        self.assertTrue(eng.step(ActionType.CRAFT.value, item="filled_pot").success)
        self.assertTrue(eng.step(ActionType.CRAFT.value, item="poultice").success)

        # Torch adds portable warmth (+4C) even away from fire.
        ag.x, ag.y = 12, 12
        env_torch = eng.current_environment("a1")
        ag.remove_item("torch", 1)
        env_no_torch = eng.current_environment("a1")
        self.assertAlmostEqual(env_torch.temperature_c - env_no_torch.temperature_c, 4.0, places=1)
        self.assertGreater(env_torch.vision_radius, env_no_torch.vision_radius)
        self.assertIsNotNone(env_before_torch)

        # Use filled_pot -> returns empty clay_pot and raises water.
        water_before = ag.water
        self.assertTrue(eng.step(ActionType.USE.value, item="filled_pot").success)
        self.assertGreater(ag.water, water_before + 40.0)
        self.assertEqual(ag.get_item("clay_pot"), 1)

        # Use poultice -> heals health.
        hp_before = ag.health
        self.assertTrue(eng.step(ActionType.USE.value, item="poultice").success)
        self.assertGreater(ag.health, hp_before + 20.0)

        # Refuel campfire with wood.
        ag.x, ag.y = 4, 5
        exp_before = eng.structures[0].expires_at_s or 0.0
        self.assertTrue(eng.step(ActionType.USE.value, item="wood").success)
        self.assertGreater(eng.structures[0].expires_at_s or 0.0, exp_before + 3600.0)

    def test_windbreak_cache_pit_and_marker_structures(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, inventory={"wood": 5, "stone": 4, "fiber": 1})
        a2 = AgentState(agent_id="a2", name="Agent-2", x=6, y=5)
        eng = SimulationEngine(world, [a1, a2])

        # Solid windbreak blocks movement & line of sight.
        self.assertTrue(eng.step(ActionType.BUILD.value, agent_id="a1", structure="windbreak").success)
        a2.x, a2.y = 6, 5
        self.assertFalse(eng.step(ActionType.MOVE_LEFT.value, agent_id="a2").success)
        a1.x, a1.y = 4, 5
        obs_a1 = eng.build_observation("a1")
        self.assertEqual(obs_a1["nearby_agents"], [])

        # Shared cache_pit stash / take.
        a1.x, a1.y = 5, 7
        a2.x, a2.y = 5, 7
        self.assertTrue(eng.step(ActionType.BUILD.value, agent_id="a1", structure="cache_pit").success)
        self.assertTrue(eng.step(ActionType.STASH.value, agent_id="a1", item="stone").success)
        self.assertTrue(eng.step(ActionType.TAKE.value, agent_id="a2", item="stone").success)
        self.assertEqual(a2.stone, 1)

        # Persistent marker note readable by another agent.
        a1.x, a1.y = 8, 8
        a2.x, a2.y = 8, 9
        self.assertTrue(eng.step(ActionType.BUILD.value, agent_id="a1", structure="marker", note="water south").success)
        obs2 = eng.build_observation("a2")
        markers = [s for s in obs2["nearby_structures"] if s["kind"] == "marker"]
        self.assertEqual(len(markers), 1)
        self.assertEqual(markers[0]["note"], "water south")

    def test_v1_durability_burnout_dismantle_repair_glyphs_and_scenarios(self) -> None:
        from city_eval import ENV_VERSION
        from city_eval.sim.bench import format_benchmark_markdown, run_benchmark
        from city_eval.world.scenarios import build_scenario_world

        self.assertEqual(ENV_VERSION, "1.0.0")
        world = _flat_world()
        # Distinct readable map glyphs.
        world.tiles[4][5] = Tile(x=5, y=4, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.5, feature=FeatureType.OAK_TREE)
        world.tiles[6][5] = Tile(x=5, y=6, terrain=TerrainType.ROCKY_GROUND, elevation=0.8, moisture=0.2)
        world.tiles[5][6] = Tile(x=6, y=5, terrain=TerrainType.SHORE, elevation=0.35, moisture=0.8)
        world.tiles[5][4] = Tile(x=4, y=5, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.5, feature=FeatureType.BUSH)
        world.tiles[4][4] = Tile(x=4, y=4, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.5, feature=FeatureType.WILDFLOWERS)

        ag = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, inventory={"wood": 5, "stone": 2, "fiber": 1, "torch": 1})
        eng = SimulationEngine(world, ag)
        obs = eng.build_observation("a1")
        # Compact observation trims redundant legacy fields.
        self.assertNotIn("wood", obs["self"])
        self.assertNotIn("local_map_legend", obs)
        self.assertNotIn("valid_actions", obs)
        joined = "".join(obs["local_map"])
        for ch in ("T", "r", "n", "b", "v"):
            self.assertIn(ch, joined)

        # Torch burns out cleanly after its duration.
        ag.torch_burn_s = 100.0
        eng.step(ActionType.REST.value, agent_id="a1")
        self.assertEqual(ag.get_item("torch"), 0)
        self.assertEqual(eng.metrics["a1"].torches_burned_out, 1)

        # Sharp flint breaks after finite uses.
        ag.add_item("sharp_flint", 1)
        ag.item_durability["sharp_flint"] = 1
        res_g = eng.step(ActionType.GATHER.value, agent_id="a1", direction="left", item="fiber")
        self.assertIn("tool_broke_sharp_flint", res_g.outcome)
        self.assertEqual(ag.get_item("sharp_flint"), 0)

        # Dismantle cache_pit returns stored items to ground; shelter decays and can be repaired.
        self.assertTrue(eng.step(ActionType.BUILD.value, agent_id="a1", structure="shelter").success)
        sh = eng.structures[0]
        sh.durability = 40.0
        self.assertTrue(eng.step(ActionType.REPAIR.value, agent_id="a1", direction="here").success)
        self.assertGreater(sh.durability or 0.0, 70.0)
        self.assertTrue(eng.step(ActionType.DISMANTLE.value, agent_id="a1", direction="here").success)
        self.assertEqual(len(eng.structures), 0)

        # Scenarios & benchmark runner.
        sw, spawns = build_scenario_world("asymmetric", seed=42, agents=4)
        self.assertEqual(sw.width, 64)
        self.assertEqual(len(set(spawns)), 4)
        rows = run_benchmark(scenario="balanced", seeds=[42], policies=["random", "greedy"], agents=2, max_actions=10)
        self.assertEqual(len(rows), 2)
        self.assertIn("greedy", format_benchmark_markdown(rows))


if __name__ == "__main__":
    unittest.main()
