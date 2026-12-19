"""Unit tests verifying determinism, large world scaling, climate, and invariants."""

from __future__ import annotations

import json
import unittest

from city_eval.world.climate import DAYS_PER_SEASON, SECONDS_PER_DAY, Season, TimeOfDay, compute_environment
from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, WorldConfig


class WorldGeneratorTests(unittest.TestCase):
    def test_seed_determinism(self) -> None:
        cfg = WorldConfig(width=40, height=30, seed=1337)
        w1 = generate_world(cfg)
        w2 = generate_world(cfg)
        self.assertEqual(w1.to_dict(), w2.to_dict())

    def test_different_seeds_produce_distinct_worlds(self) -> None:
        w1 = generate_world(WorldConfig(width=32, height=24, seed=1))
        w2 = generate_world(WorldConfig(width=32, height=24, seed=2))
        self.assertNotEqual(w1.to_dict()["tiles"], w2.to_dict()["tiles"])

    def test_natural_biomes_resources_and_hazards_present(self) -> None:
        world = generate_world(WorldConfig(width=64, height=48, seed=42))
        summary = world.summary()
        self.assertEqual(summary["total_tiles"], 64 * 48)
        self.assertGreater(summary["walkable_ratio"], 0.45)
        self.assertLess(summary["walkable_ratio"], 0.95)

        tc = summary["terrain_counts"]
        self.assertGreater(tc[TerrainType.GRASS.value], 0)
        self.assertGreater(tc[TerrainType.FIELD.value], 0)
        self.assertGreater(
            tc[TerrainType.DEEP_WATER.value] + tc[TerrainType.SHALLOW_WATER.value], 0
        )

        fc = summary["feature_counts"]
        self.assertGreater(fc[FeatureType.OAK_TREE.value] + fc[FeatureType.PINE_TREE.value], 0)
        self.assertGreater(fc[FeatureType.BERRY_BUSH.value], 0)
        self.assertGreater(fc[FeatureType.THORN_BRAMBLE.value], 0)

    def test_water_and_trees_block_walkability(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        for row in world.tiles:
            for tile in row:
                if tile.terrain in (TerrainType.DEEP_WATER, TerrainType.SHALLOW_WATER):
                    self.assertFalse(tile.walkable)
                    self.assertIsNone(tile.move_cost)
                if tile.feature in (FeatureType.OAK_TREE, FeatureType.PINE_TREE, FeatureType.BOULDER):
                    self.assertFalse(tile.walkable)
                    self.assertTrue(tile.blocks_sight)
                if tile.feature is FeatureType.THORN_BRAMBLE:
                    self.assertTrue(tile.walkable)
                    self.assertGreater(tile.hazard_damage, 0.0)

    def test_large_default_world_has_continuous_time_and_no_tick(self) -> None:
        world = generate_world(WorldConfig(seed=42))
        payload = world.to_dict()
        self.assertNotIn("tick", payload)
        self.assertIn("world_time_s", payload)
        self.assertEqual(payload["agents"], [])
        self.assertEqual(world.width, 256)
        self.assertEqual(world.height, 192)
        summary = world.summary()
        self.assertGreater(summary["walkable_ratio"], 0.40)
        encoded = json.dumps(payload)
        self.assertEqual(json.loads(encoded)["config"]["seed"], 42)

    def test_climate_day_night_and_seasons_deterministic(self) -> None:
        day_env = compute_environment(12.0 * 3600.0, seed=42)
        night_env = compute_environment(23.0 * 3600.0, seed=42)
        self.assertEqual(day_env.time_of_day, TimeOfDay.DAY)
        self.assertEqual(night_env.time_of_day, TimeOfDay.NIGHT)
        self.assertLess(night_env.vision_radius, day_env.vision_radius)

        winter_t = (DAYS_PER_SEASON * 3 + 1) * SECONDS_PER_DAY + 12.0 * 3600.0
        summer_t = (DAYS_PER_SEASON * 1 + 1) * SECONDS_PER_DAY + 15.0 * 3600.0
        winter_env = compute_environment(winter_t, seed=42)
        summer_env = compute_environment(summer_t, seed=42)
        self.assertEqual(winter_env.season, Season.WINTER)
        self.assertEqual(summer_env.season, Season.SUMMER)
        self.assertLess(winter_env.temperature_c, summer_env.temperature_c)


if __name__ == "__main__":
    unittest.main()
