"""Unit tests for deterministic agent physics, line-of-sight, and JSONL trajectory logging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from city_eval.sim.agent import ActionType, AgentState, SimulationEngine, find_spawn_position
from city_eval.sim.gemini_policy import PolicyDecision
from city_eval.sim.logger import TrajectoryLogger, load_trajectory
from city_eval.world.generator import generate_world
from city_eval.world.types import WorldConfig


class SimulationEngineTests(unittest.TestCase):
    def test_spawn_is_walkable_and_observation_structured(self) -> None:
        world = generate_world(WorldConfig(seed=42))
        sx, sy = find_spawn_position(world)
        self.assertTrue(world.tile_at(sx, sy).walkable)

        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Explore")
        engine = SimulationEngine(world, agent)
        obs = engine.build_observation()

        self.assertEqual(obs["tick"], 0)
        self.assertEqual(obs["agent"]["x"], sx)
        self.assertEqual(obs["agent"]["y"], sy)
        self.assertIn("north", obs["adjacent"])
        self.assertGreater(obs["visible_tile_count"], 0)

    def test_invalid_action_recorded_as_real_failure(self) -> None:
        world = generate_world(WorldConfig(seed=42))
        sx, sy = find_spawn_position(world)
        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Explore")
        engine = SimulationEngine(world, agent)

        res = engine.step("fly_to_moon")
        self.assertFalse(res.success)
        self.assertIn("invalid_action", res.outcome)

    def test_rest_restores_energy_and_logger_round_trips(self) -> None:
        world = generate_world(WorldConfig(seed=42))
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


if __name__ == "__main__":
    unittest.main()
