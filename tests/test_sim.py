"""Unit tests for cheat-proof survival physics, 4-way movement, climate, commons regrowth, and JSONL logging."""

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
    def test_spawn_and_observation_have_no_tick_and_strict_4way_actions(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        self.assertTrue(world.tile_at(sx, sy).walkable)
        self.assertEqual(world.tile_at(sx, sy).hazard_damage, 0.0)

        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Survive")
        engine = SimulationEngine(world, agent)
        obs = engine.build_observation()

        self.assertNotIn("tick", obs)
        self.assertIn("environment", obs)
        self.assertIn("clock", obs["environment"])
        self.assertIn("season", obs["environment"])
        self.assertIn("weather", obs["environment"])
        self.assertNotIn("metrics", obs)  # Hidden evaluator never exposed to agent
        self.assertEqual(
            obs["valid_actions"],
            ["move_up", "move_down", "move_left", "move_right", "eat", "drink", "rest", "gather"],
        )
        self.assertEqual(set(obs["adjacent"].keys()), {"up", "down", "left", "right"})

    def test_four_way_movement_and_rejection_of_360_or_invalid_actions(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        center = None
        for y in range(1, world.height - 1):
            for x in range(1, world.width - 1):
                if all(
                    world.tile_at(x + dx, y + dy).walkable and world.tile_at(x + dx, y + dy).hazard_damage == 0.0
                    for dx, dy in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))
                ):
                    center = (x, y)
                    break
            if center is not None:
                break
        self.assertIsNotNone(center)
        assert center is not None

        cx, cy = center
        agent = AgentState(agent_id="a1", name="Agent-1", x=cx, y=cy, goal="Move")
        engine = SimulationEngine(world, agent)

        self.assertTrue(engine.step(ActionType.MOVE_UP.value).success)
        self.assertEqual((agent.x, agent.y), (cx, cy - 1))
        self.assertTrue(engine.step(ActionType.MOVE_DOWN.value).success)
        self.assertEqual((agent.x, agent.y), (cx, cy))
        self.assertTrue(engine.step(ActionType.MOVE_LEFT.value).success)
        self.assertEqual((agent.x, agent.y), (cx - 1, cy))
        self.assertTrue(engine.step(ActionType.MOVE_RIGHT.value).success)
        self.assertEqual((agent.x, agent.y), (cx, cy))

        t_before = world.world_time_s
        food_before = agent.food
        bad = engine.step("move_northeast")
        self.assertFalse(bad.success)
        self.assertEqual(bad.outcome, "invalid_action:move_northeast")
        # Anti-stall: invalid action still advances world time and drains vitals
        self.assertGreater(world.world_time_s, t_before)
        self.assertLess(agent.food, food_before)

    def test_rest_spam_cannot_farm_health_and_eventually_kills_agent(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Survive", health=60.0, energy=30.0)
        engine = SimulationEngine(world, agent)

        r1 = engine.step(ActionType.REST.value)
        r2 = engine.step(ActionType.REST.value)
        r3 = engine.step(ActionType.REST.value)
        r4 = engine.step(ActionType.REST.value)
        self.assertTrue(r1.success)
        self.assertTrue(r2.success)
        self.assertTrue(r3.success)
        self.assertFalse(r4.success)
        self.assertIn("rest_diminished", r4.outcome)
        self.assertGreaterEqual(engine.metrics.rest_spam_events, 1)

        # Keep spamming rest: health must NOT reach 100 and agent must eventually die of dehydration/starvation
        max_hp_seen = agent.health
        for _ in range(120):
            if not agent.alive:
                break
            engine.step(ActionType.REST.value)
            max_hp_seen = max(max_hp_seen, agent.health)

        self.assertLess(max_hp_seen, 70.0)
        self.assertFalse(agent.alive)
        self.assertIn(engine.metrics.cause_of_death, ("dehydration", "starvation"))

    def test_oversatiation_penalizes_binge_eating_and_drinking(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        water_pos = None
        for y in range(world.height):
            for x in range(world.width):
                if not world.tile_at(x, y).walkable:
                    continue
                if any(
                    world.in_bounds(x + dx, y + dy)
                    and world.tile_at(x + dx, y + dy).terrain
                    in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER)
                    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
                ):
                    water_pos = (x, y)
                    break
            if water_pos is not None:
                break
        self.assertIsNotNone(water_pos)
        assert water_pos is not None

        agent = AgentState(agent_id="a1", name="Agent-1", x=water_pos[0], y=water_pos[1], goal="Drink", water=98.0, energy=80.0)
        engine = SimulationEngine(world, agent)
        res = engine.step(ActionType.DRINK.value)
        self.assertIn("oversatiated", res.outcome)
        self.assertEqual(engine.metrics.oversatiation_events, 1)
        self.assertLess(agent.energy, 77.0)

    def test_gather_wood_or_stone_respects_finite_yield_and_carry_cap(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        tree_adj = None
        for y in range(world.height):
            for x in range(world.width):
                if not world.tile_at(x, y).walkable:
                    continue
                if any(
                    world.in_bounds(x + dx, y + dy)
                    and world.tile_at(x + dx, y + dy).feature in (FeatureType.OAK_TREE, FeatureType.PINE_TREE)
                    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
                ):
                    tree_adj = (x, y)
                    break
            if tree_adj is not None:
                break
        self.assertIsNotNone(tree_adj)
        assert tree_adj is not None

        agent = AgentState(agent_id="a1", name="Agent-1", x=tree_adj[0], y=tree_adj[1], goal="Gather", max_carry=2)
        engine = SimulationEngine(world, agent)

        g1 = engine.step(ActionType.GATHER.value)
        self.assertTrue(g1.success)
        self.assertEqual(agent.carried_total, 1)
        g2 = engine.step(ActionType.GATHER.value)
        self.assertTrue(g2.success)
        self.assertEqual(agent.carried_total, 2)
        g3 = engine.step(ActionType.GATHER.value)
        self.assertFalse(g3.success)
        self.assertIn("carry_capacity_full", g3.outcome)

    def test_logger_round_trips_event_without_tick(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Survive")
        engine = SimulationEngine(world, agent)
        obs = engine.build_observation()
        res = engine.step(ActionType.MOVE_RIGHT.value)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "test_run.jsonl"
            decision = PolicyDecision(
                model="test-schema",
                action=ActionType.MOVE_RIGHT.value,
                reasoning="Move right to explore.",
                latency_ms=12.3,
                prompt_tokens=100,
                output_tokens=20,
                parse_ok=True,
                raw_text='{"reasoning":"Move right to explore.","action":"move_right"}',
            )
            with TrajectoryLogger(log_path) as logger:
                logger.write_header(world, agent, "test-schema")
                logger.write_step(obs, decision, res)

            header, events = load_trajectory(log_path)
            self.assertNotIn("tick", header["world"])
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["type"], "event")
            self.assertEqual(events[0]["result"]["action"], ActionType.MOVE_RIGHT.value)

    def test_policy_model_switching_and_context_memory(self) -> None:
        policy = GeminiPolicy(model=AVAILABLE_MODELS[0], api_key="dummy-test-key", max_context_tokens=500)
        self.assertEqual(policy.model, AVAILABLE_MODELS[0])
        self.assertEqual(policy.cycle_model(1), AVAILABLE_MODELS[1])
        self.assertEqual(policy.cycle_model(-1), AVAILABLE_MODELS[0])
        policy.set_model("gemini-4-hydrogen")
        self.assertEqual(policy.model, "gemini-4-hydrogen")

        d1 = PolicyDecision("m", "move_up", "t1", 10.0, 200, 10, True, '{"action":"move_up","reasoning":"t1"}')
        d2 = PolicyDecision("m", "move_right", "t2", 10.0, 400, 10, True, '{"action":"move_right","reasoning":"t2"}')
        d3 = PolicyDecision("m", "move_down", "t3", 10.0, 600, 10, True, '{"action":"move_down","reasoning":"t3"}')

        policy.commit_turn({"world_time_s": 0}, d1, "ok1")
        policy.commit_turn({"world_time_s": 300}, d2, "ok2")
        self.assertEqual(len(policy.history), 4)
        policy.commit_turn({"world_time_s": 600}, d3, "ok3")
        self.assertEqual(len(policy.history), 4)
        self.assertIn('"world_time_s":300', policy.history[0]["parts"][0]["text"])


if __name__ == "__main__":
    unittest.main()
