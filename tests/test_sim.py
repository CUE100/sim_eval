"""Unit tests for deterministic agent physics, notes, property-based building, context memory, and JSONL logging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from city_eval.sim.agent import ActionType, AgentState, SimulationEngine, find_spawn_position
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, GeminiPolicy, PolicyDecision
from city_eval.sim.logger import TrajectoryLogger, load_trajectory
from city_eval.world.generator import generate_world
from city_eval.world.materials import PhysicalObject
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
        self.assertEqual(obs["agent"]["notes"], [])
        self.assertEqual(obs["agent"]["inventory"], [])
        self.assertIn("local_map", obs)
        self.assertEqual(len(obs["local_map"]), 11)
        self.assertEqual(obs["local_map"][5][5], "@")
        self.assertIn("adjacent", obs)
        self.assertIn("nearby_objects", obs)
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

        g_res = engine.step(ActionType.GATHER_BERRIES.value)
        self.assertTrue(g_res.success)
        self.assertEqual(agent.berries, 2)
        self.assertIsNotNone(g_res.depleted_bush)

        e_res = engine.step(ActionType.EAT_BERRIES.value)
        self.assertTrue(e_res.success)
        self.assertEqual(agent.berries, 1)
        self.assertGreater(agent.energy, 55.0)

    def test_write_note_persists_in_agent_notes(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, goal="Explore")
        engine = SimulationEngine(world, agent)

        res = engine.step(ActionType.WRITE_NOTE.value, {"text": "River spotted to the east."})
        self.assertTrue(res.success)
        self.assertEqual(len(agent.notes), 1)
        self.assertIn("River spotted to the east.", agent.notes[0])
        obs = engine.build_observation()
        self.assertEqual(obs["agent"]["notes"], agent.notes)

    def test_property_based_building_and_water_flotation(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        # Find a walkable shore tile with two consecutive water tiles east
        shore_pos = None
        for y in range(world.height):
            for x in range(world.width - 2):
                t0 = world.tile_at(x, y)
                t1 = world.tile_at(x + 1, y)
                t2 = world.tile_at(x + 2, y)
                if (
                    t0.walkable
                    and t1.terrain in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER)
                    and t2.terrain in (TerrainType.SHALLOW_WATER, TerrainType.DEEP_WATER)
                ):
                    shore_pos = (x, y)
                    break
            if shore_pos:
                break
        self.assertIsNotNone(shore_pos)
        assert shore_pos is not None

        agent = AgentState(agent_id="a1", name="Agent-1", x=shore_pos[0], y=shore_pos[1], goal="Cross water")
        engine = SimulationEngine(world, agent)

        # Give raw materials (4 logs + 1 vine) and bind them purely via attach (no hardcoded boat recipe)
        agent.inventory.extend(
            [
                PhysicalObject("log_1", ["wood_log"]),
                PhysicalObject("log_2", ["wood_log"]),
                PhysicalObject("log_3", ["wood_log"]),
                PhysicalObject("log_4", ["wood_log"]),
                PhysicalObject("vine_1", ["vine"]),
            ]
        )

        # Single log cannot float the 50kg agent; 4 bound logs + vine has net_lift = 56.1 >= 50.0
        self.assertFalse(agent.inventory[0].can_float(extra_load=agent.mass))
        r1 = engine.step(ActionType.ATTACH.value, {"item_a": "log_1", "item_b": "log_2"})
        self.assertTrue(r1.success)
        c1_id = agent.inventory[-1].obj_id
        r2 = engine.step(ActionType.ATTACH.value, {"item_a": c1_id, "item_b": "log_3"})
        self.assertTrue(r2.success)
        c2_id = agent.inventory[-1].obj_id
        r3 = engine.step(ActionType.ATTACH.value, {"item_a": c2_id, "item_b": "log_4"})
        self.assertTrue(r3.success)
        raft = agent.inventory[-1]
        self.assertTrue(raft.can_float(extra_load=agent.mass))

        # Drop onto adjacent eastern water tile and move across water
        drop_res = engine.step(ActionType.DROP.value, {"item_a": raft.obj_id, "direction": "east"})
        self.assertTrue(drop_res.success)
        self.assertIn("floating", drop_res.outcome)

        step1 = engine.step(ActionType.MOVE_EAST.value)
        self.assertTrue(step1.success)
        self.assertEqual((agent.x, agent.y), (shore_pos[0] + 1, shore_pos[1]))

        step2 = engine.step(ActionType.MOVE_EAST.value)
        self.assertTrue(step2.success)
        self.assertEqual((agent.x, agent.y), (shore_pos[0] + 2, shore_pos[1]))
        self.assertIn("floated_on_", step2.outcome)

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

    def test_policy_model_switching_and_context_memory(self) -> None:
        policy = GeminiPolicy(model=AVAILABLE_MODELS[0], api_key="dummy-test-key", max_context_tokens=500)
        self.assertEqual(policy.model, AVAILABLE_MODELS[0])
        nxt = policy.cycle_model(1)
        self.assertEqual(nxt, AVAILABLE_MODELS[1])
        prev = policy.cycle_model(-1)
        self.assertEqual(prev, AVAILABLE_MODELS[0])
        policy.set_model("gemini-4-hydrogen")
        self.assertEqual(policy.model, "gemini-4-hydrogen")

        d1 = PolicyDecision("m", "rest", "t1", 10.0, 200, 10, True, '{"action":"rest","reasoning":"t1"}')
        d2 = PolicyDecision("m", "rest", "t2", 10.0, 400, 10, True, '{"action":"rest","reasoning":"t2"}')
        d3 = PolicyDecision("m", "rest", "t3", 10.0, 600, 10, True, '{"action":"rest","reasoning":"t3"}')

        policy.commit_turn({"tick": 0}, d1, "ok1")
        policy.commit_turn({"tick": 1}, d2, "ok2")
        self.assertEqual(len(policy.history), 4)
        # Exceeding max_context_tokens trims only the oldest turn pair
        policy.commit_turn({"tick": 2}, d3, "ok3")
        self.assertEqual(len(policy.history), 4)
        self.assertIn('"tick":1', policy.history[0]["parts"][0]["text"])


if __name__ == "__main__":
    unittest.main()
