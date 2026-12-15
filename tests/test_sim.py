"""Unit tests for deterministic agent physics, eating/drinking, line-of-sight, and JSONL logging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from city_eval.sim.agent import ActionType, AgentState, SimulationEngine, find_spawn_position
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, GeminiPolicy, PolicyDecision
from city_eval.sim.logger import TrajectoryLogger, load_trajectory
from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, WorldConfig


class SimulationEngineTests(unittest.TestCase):
    def test_spawn_is_walkable_and_observation_structured(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        self.assertTrue(world.tile_at(sx, sy).walkable)

        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Explore")
        engine = SimulationEngine(world, agent)
        obs = engine.build_observation()

        self.assertEqual(obs["tick"], 0)
        self.assertEqual(obs["agent"]["x"], sx)
        self.assertEqual(obs["agent"]["y"], sy)
        self.assertIn("affordances", obs)
        self.assertIn("nearest_visible", obs)
        self.assertIn("local_map", obs)
        self.assertEqual(len(obs["local_map"]), 11)
        self.assertEqual(obs["local_map"][5][5], "@")
        self.assertEqual(obs["agent"]["recent_positions"], [[sx, sy]])
        self.assertGreater(obs["visible_tile_count"], 0)

    def test_invalid_action_recorded_as_real_failure(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Explore")
        engine = SimulationEngine(world, agent)

        res = engine.step("fly_to_moon")
        self.assertFalse(res.success)
        self.assertIn("invalid_action", res.outcome)

    def test_drink_water_when_adjacent_to_water(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        pos = None
        for y in range(world.height):
            for x in range(world.width):
                if not world.tile_at(x, y).walkable:
                    continue
                if any(
                    world.in_bounds(x + dx, y + dy)
                    and world.tile_at(x + dx, y + dy).terrain
                    in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER)
                    for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0))
                ):
                    pos = (x, y)
                    break
            if pos:
                break
        self.assertIsNotNone(pos)
        assert pos is not None

        agent = AgentState(agent_id="a1", name="Agent-1", x=pos[0], y=pos[1], goal="Drink", hydration=40.0)
        engine = SimulationEngine(world, agent)
        self.assertTrue(engine.build_observation()["affordances"]["can_drink_water"])

        res = engine.step(ActionType.DRINK_WATER.value)
        self.assertTrue(res.success)
        self.assertGreater(agent.hydration, 65.0)

    def test_gather_and_eat_berries_depletes_bush_and_restores_energy(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        pos = None
        for y in range(world.height):
            for x in range(world.width):
                if not world.tile_at(x, y).walkable:
                    continue
                if any(
                    world.in_bounds(x + dx, y + dy)
                    and world.tile_at(x + dx, y + dy).feature is FeatureType.BERRY_BUSH
                    for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0), (1, 1), (-1, -1))
                ):
                    pos = (x, y)
                    break
            if pos:
                break
        self.assertIsNotNone(pos)
        assert pos is not None

        agent = AgentState(agent_id="a1", name="Agent-1", x=pos[0], y=pos[1], goal="Forage", energy=40.0)
        engine = SimulationEngine(world, agent)
        self.assertTrue(engine.build_observation()["affordances"]["can_gather_berries"])

        g_res = engine.step(ActionType.GATHER_BERRIES.value)
        self.assertTrue(g_res.success)
        self.assertEqual(agent.berries, 2)
        self.assertIsNotNone(g_res.depleted_bush)

        e_res = engine.step(ActionType.EAT_BERRIES.value)
        self.assertTrue(e_res.success)
        self.assertEqual(agent.berries, 1)
        self.assertGreater(agent.energy, 55.0)

    def test_rest_restores_energy_and_logger_round_trips(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Rest", energy=50.0)
        engine = SimulationEngine(world, agent)
        obs = engine.build_observation()
        res = engine.step(ActionType.REST.value)

        self.assertTrue(res.success)
        self.assertGreater(agent.energy, 50.0)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "test_run.jsonl"
            decision = PolicyDecision(
                model="test-schema",
                action=ActionType.REST.value,
                reasoning="Recover energy.",
                latency_ms=12.3,
                prompt_tokens=100,
                output_tokens=20,
                parse_ok=True,
                raw_text='{"reasoning":"Recover energy.","action":"rest"}',
            )
            with TrajectoryLogger(log_path) as logger:
                logger.write_header(world, agent, "test-schema")
                logger.write_step(obs, decision, res)

            header, steps = load_trajectory(log_path)
            self.assertEqual(header["world"]["config"]["seed"], 42)
            self.assertEqual(len(steps), 1)
            self.assertEqual(steps[0]["result"]["action"], ActionType.REST.value)

    def test_policy_model_switching(self) -> None:
        policy = GeminiPolicy(model=AVAILABLE_MODELS[0], api_key="dummy-test-key")
        self.assertEqual(policy.model, AVAILABLE_MODELS[0])
        nxt = policy.cycle_model(1)
        self.assertEqual(nxt, AVAILABLE_MODELS[1])
        prev = policy.cycle_model(-1)
        self.assertEqual(prev, AVAILABLE_MODELS[0])
        policy.set_model("gemini-4-hydrogen")
        self.assertEqual(policy.model, "gemini-4-hydrogen")


if __name__ == "__main__":
    unittest.main()
