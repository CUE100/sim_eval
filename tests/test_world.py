"""Unit tests verifying determinism, invariants, and serialization of the natural world."""

from __future__ import annotations

import json
import unittest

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

    def test_natural_biomes_present_and_walkable_ratio_healthy(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        summary = world.summary()
        self.assertEqual(summary["total_tiles"], 48 * 36)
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

    def test_no_fake_agents_in_initial_world(self) -> None:
        world = generate_world(WorldConfig(seed=42))
        payload = world.to_dict()
        self.assertEqual(payload["tick"], 0)
        self.assertEqual(payload["agents"], [])
        self.assertEqual(world.width, 128)
        self.assertEqual(world.height, 96)
        summary = world.summary()
        self.assertGreater(summary["walkable_ratio"], 0.40)
        encoded = json.dumps(payload)
        self.assertEqual(json.loads(encoded)["config"]["seed"], 42)


if __name__ == "__main__":
    unittest.main()
