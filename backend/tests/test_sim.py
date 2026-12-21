from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from city_eval.sim.agent import (
    CROP_MATURE_S,
    FIRE_DURATION_S,
    FIRE_STONE_COST,
    FIRE_WOOD_COST,
    SHELTER_STONE_COST,
    SHELTER_WOOD_COST,
    ActionType,
    AgentState,
    SimulationEngine,
    Structure,
    find_spawn_position,
    find_spawn_positions,
)
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, GeminiPolicy, PolicyDecision
from city_eval.sim.logger import TrajectoryLogger, load_trajectory
from city_eval.world.climate import (
    DAYS_PER_SEASON,
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    EnvironmentSnapshot,
    Season,
    TimeOfDay,
    WeatherType,
)
from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, WorldConfig


class SimulationEngineTests(unittest.TestCase):
    def test_four_agent_clean_drop_empty_inventory_and_zero_goal(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        spawns = find_spawn_positions(world, count=4)
        self.assertEqual(len(spawns), 4)
        self.assertEqual(len(set(spawns)), 4)
        for sx, sy in spawns:
            self.assertTrue(world.tile_at(sx, sy).walkable)
            self.assertEqual(world.tile_at(sx, sy).hazard_damage, 0.0)

        agents = [AgentState(agent_id=f"agent_{i + 1}", name=f"Agent-{i + 1}", x=x, y=y) for i, (x, y) in enumerate(spawns)]
        for ag in agents:
            self.assertEqual((ag.wood, ag.stone, ag.seeds), (0, 0, 0))

        engine = SimulationEngine(world, agents, compact_obs=False)
        obs = engine.build_observation("agent_1")

        self.assertNotIn("tick", obs)
        self.assertNotIn("goal", obs["self"])
        self.assertNotIn("metrics", obs)
        self.assertIn("environment", obs)
        self.assertIn("heard_messages", obs)
        self.assertEqual(
            obs["valid_actions"],
            [
                "move_up",
                "move_down",
                "move_left",
                "move_right",
                "eat",
                "drink",
                "rest",
                "gather",
                "drop",
                "plant",
                "craft",
                "use",
                "build",
                "build_shelter",
                "build_fire",
                "dismantle",
                "repair",
                "stash",
                "take",
                "give",
            ],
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
        agent = AgentState(agent_id="a1", name="Agent-1", x=cx, y=cy)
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
        self.assertGreater(world.world_time_s, t_before)
        self.assertLess(agent.food, food_before)

    def test_rest_spam_cannot_farm_health_and_eventually_kills_agent(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        agent = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, health=60.0, energy=30.0)
        engine = SimulationEngine(world, agent)

        self.assertTrue(engine.step(ActionType.REST.value).success)
        self.assertTrue(engine.step(ActionType.REST.value).success)
        self.assertTrue(engine.step(ActionType.REST.value).success)
        r4 = engine.step(ActionType.REST.value)
        self.assertFalse(r4.success)
        self.assertIn("rest_diminished", r4.outcome)
        self.assertGreaterEqual(engine.metrics["a1"].rest_spam_events, 1)

        max_hp_seen = agent.health
        for _ in range(120):
            if not agent.alive:
                break
            engine.step(ActionType.REST.value)
            max_hp_seen = max(max_hp_seen, agent.health)

        self.assertLess(max_hp_seen, 70.0)
        self.assertFalse(agent.alive)
        self.assertIn(engine.metrics["a1"].cause_of_death, ("dehydration", "starvation"))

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

        agent = AgentState(agent_id="a1", name="Agent-1", x=water_pos[0], y=water_pos[1], water=98.0, energy=80.0)
        engine = SimulationEngine(world, agent)
        res = engine.step(ActionType.DRINK.value)
        self.assertIn("oversatiated", res.outcome)
        self.assertEqual(engine.metrics["a1"].oversatiation_events, 1)
        self.assertLess(agent.energy, 77.0)

    def test_gather_respects_finite_yield_and_carry_cap(self) -> None:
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

        agent = AgentState(agent_id="a1", name="Agent-1", x=tree_adj[0], y=tree_adj[1], max_carry=2)
        engine = SimulationEngine(world, agent)

        self.assertTrue(engine.step(ActionType.GATHER.value).success)
        self.assertEqual(agent.carried_total, 1)
        self.assertTrue(engine.step(ActionType.GATHER.value).success)
        self.assertEqual(agent.carried_total, 2)
        g3 = engine.step(ActionType.GATHER.value)
        self.assertFalse(g3.success)
        self.assertIn("carry_capacity_full", g3.outcome)

    def test_farming_plant_grow_and_harvest_and_winter_block(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        fertile = None
        for y in range(world.height):
            for x in range(world.width):
                t = world.tile_at(x, y)
                if t.walkable and t.terrain in (TerrainType.GRASS, TerrainType.FIELD) and t.moisture >= 0.35:
                    fertile = (x, y)
                    break
            if fertile is not None:
                break
        self.assertIsNotNone(fertile)
        assert fertile is not None

        agent = AgentState(agent_id="a1", name="Agent-1", x=fertile[0], y=fertile[1], food=40.0, seeds=2)
        engine = SimulationEngine(world, agent)

        self.assertTrue(engine.step(ActionType.PLANT.value).success)
        self.assertEqual(agent.seeds, 1)
        self.assertIn(fertile, engine.crops)
        self.assertFalse(engine.crops[fertile].ripe)

        engine.crops[fertile].growth_s = CROP_MATURE_S
        self.assertTrue(engine.crops[fertile].ripe)
        e = engine.step(ActionType.EAT.value)
        self.assertTrue(e.success)
        self.assertIn("ate_crop", e.outcome)
        self.assertGreater(agent.food, 75.0)
        self.assertGreaterEqual(agent.seeds, 2)
        self.assertNotIn(fertile, engine.crops)

        world.world_time_s = 3.0 * DAYS_PER_SEASON * SECONDS_PER_DAY + 3600.0
        w_res = engine.step(ActionType.PLANT.value)
        self.assertFalse(w_res.success)
        self.assertEqual(w_res.outcome, "failed_frozen_winter_soil")

    def test_building_shelter_and_campfire_costs_and_effects(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        spawns = find_spawn_positions(world, count=2)
        ax, ay = spawns[0]
        agent = AgentState(
            agent_id="a1",
            name="Agent-1",
            x=ax,
            y=ay,
            wood=SHELTER_WOOD_COST + FIRE_WOOD_COST,
            stone=SHELTER_STONE_COST + FIRE_STONE_COST,
        )
        engine = SimulationEngine(world, agent)

        base_temp = engine.current_environment().temperature_c
        self.assertTrue(engine.step(ActionType.BUILD_SHELTER.value).success)
        self.assertEqual(agent.wood, FIRE_WOOD_COST)
        self.assertEqual(agent.stone, FIRE_STONE_COST)
        self.assertGreaterEqual(engine.current_environment().temperature_c, base_temp + 3.0)

        agent.x, agent.y = spawns[1]
        temp_before_fire = engine.current_environment().temperature_c
        self.assertTrue(engine.step(ActionType.BUILD_FIRE.value).success)
        self.assertEqual(agent.wood, 0)
        self.assertEqual(agent.stone, 0)
        self.assertGreaterEqual(engine.current_environment().temperature_c, temp_before_fire + 10.0)

        world.world_time_s += FIRE_DURATION_S + 60.0
        self.assertFalse(engine._near_campfire(agent.x, agent.y))

    def test_give_resource_transfer_and_memory_persistence(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        a1 = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, wood=2)
        a2 = AgentState(agent_id="a2", name="Agent-2", x=sx, y=sy)
        engine = SimulationEngine(world, [a1, a2])

        res = engine.step(
            ActionType.GIVE.value,
            agent_id="a1",
            target="Agent-2",
            item="wood",
            say="Here is some wood.",
            memory="Shared 1 wood with Agent-2.",
        )
        self.assertTrue(res.success)
        self.assertEqual(a1.wood, 1)
        self.assertEqual(a2.wood, 1)
        self.assertEqual(a1.memory, "Shared 1 wood with Agent-2.")
        self.assertEqual(engine.metrics["a1"].items_given, 1)

        obs2 = engine.build_observation("a2")
        self.assertEqual(obs2["nearby_agents"][0]["carrying"]["wood"], 1)
        self.assertEqual(obs2["nearby_agents"][0]["last_action"], "give")

    def test_local_speech_radius_delivery(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        far_tile = None
        for y in range(world.height):
            for x in range(world.width):
                if world.tile_at(x, y).walkable and (x - sx) ** 2 + (y - sy) ** 2 > 12 * 12:
                    far_tile = (x, y)
                    break
            if far_tile is not None:
                break
        self.assertIsNotNone(far_tile)
        assert far_tile is not None

        a1 = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy)
        a2 = AgentState(agent_id="a2", name="Agent-2", x=sx, y=sy)
        a3 = AgentState(agent_id="a3", name="Agent-3", x=far_tile[0], y=far_tile[1])
        engine = SimulationEngine(world, [a1, a2, a3])

        res = engine.step(ActionType.REST.value, agent_id="a1", say="Water is to the north.")
        self.assertEqual(res.say, "Water is to the north.")

        obs2 = engine.build_observation("a2")
        obs3 = engine.build_observation("a3")
        self.assertEqual(len(obs2["heard_messages"]), 1)
        self.assertEqual(obs2["heard_messages"][0]["from"], "Agent-1")
        self.assertEqual(obs2["heard_messages"][0]["text"], "Water is to the north.")
        self.assertEqual(len(obs3["heard_messages"]), 0)

    def test_multi_agent_logger_round_trip(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        spawns = find_spawn_positions(world, count=2)
        agents = [
            AgentState(agent_id="agent_1", name="Agent-1", x=spawns[0][0], y=spawns[0][1]),
            AgentState(agent_id="agent_2", name="Agent-2", x=spawns[1][0], y=spawns[1][1]),
        ]
        engine = SimulationEngine(world, agents)
        obs = engine.build_observation("agent_1")
        res = engine.step(ActionType.REST.value, agent_id="agent_1", say="Hello!", memory="First turn")

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "test_run.jsonl"
            decision = PolicyDecision(
                model="test-schema",
                action=ActionType.REST.value,
                reasoning="Pausing briefly.",
                say="Hello!",
                memory="First turn",
                target="",
                item="",
                latency_ms=12.3,
                prompt_tokens=100,
                output_tokens=20,
                parse_ok=True,
                raw_text='{"reasoning":"Pausing briefly.","memory":"First turn","action":"rest","say":"Hello!"}',
            )
            with TrajectoryLogger(log_path) as logger:
                logger.write_header(world, agents, "test-schema")
                logger.write_step(obs, decision, res)

            header, events = load_trajectory(log_path)
            self.assertNotIn("tick", header["world"])
            self.assertEqual(len(header["agents_init"]), 2)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["agent_id"], "agent_1")
            self.assertEqual(events[0]["result"]["say"], "Hello!")

    def test_policy_model_switching_and_sliding_window_compaction(self) -> None:
        policy = GeminiPolicy(
            model=AVAILABLE_MODELS[0],
            api_key="dummy-test-key",
            max_full_turns=2,
            max_summary_lines=5,
            min_interval_s=0.0,
        )
        self.assertEqual(policy.model, AVAILABLE_MODELS[0])
        self.assertEqual(policy.cycle_model(1), AVAILABLE_MODELS[1])
        self.assertEqual(policy.cycle_model(-1), AVAILABLE_MODELS[0])
        policy.set_model("gemini-4-hydrogen")
        self.assertEqual(policy.model, "gemini-4-hydrogen")

        for i in range(4):
            dec = PolicyDecision(
                "m", "rest", f"t{i}", "", f"m{i}", "", "", 10.0, 200, 10, True, '{"action":"rest","reasoning":"t"}'
            )
            policy.commit_turn({"environment": {"clock": f"Day 1 08:0{i}"}}, dec, f"ok{i}")

        self.assertEqual(len(policy.history), 4)
        self.assertEqual(len(policy.past_summaries), 4)

    def test_possible_actions_lists_clear_executable_options_and_give(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        a1 = AgentState(
            agent_id="a1",
            name="Agent-1",
            x=sx,
            y=sy,
            wood=SHELTER_WOOD_COST,
            stone=SHELTER_STONE_COST,
            seeds=1,
        )
        a2 = AgentState(agent_id="a2", name="Agent-2", x=sx, y=sy)
        engine = SimulationEngine(world, [a1, a2])

        obs = engine.build_observation("a1")
        possible = obs["possible_actions"]
        build_structs = {entry["structure"] for entry in possible if entry["action"] == "build"}
        self.assertIn("shelter", build_structs)
        self.assertIn("campfire", build_structs)
        self.assertIn("rest", {entry["action"] for entry in possible})
        give_opts = [e for e in possible if e["action"] == "give"]
        self.assertIn({"action": "give", "target": "Agent-2", "item": "wood"}, give_opts)
        self.assertIn({"action": "give", "target": "Agent-2", "item": "stone"}, give_opts)
        self.assertIn({"action": "give", "target": "Agent-2", "item": "seeds"}, give_opts)

        a1.consecutive_rests = 3
        obs_after_rests = engine.build_observation("a1")
        self.assertNotIn("rest", {e["action"] for e in obs_after_rests["possible_actions"]})

    def test_shelter_and_fire_mitigate_night_and_rain_energy_and_health_loss(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)

        def run_exposure(tod: TimeOfDay, weather: WeatherType, *, shelter: bool, fire: bool) -> tuple[float, float]:
            ag = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, health=100.0, food=80.0, water=80.0, energy=80.0)
            eng = SimulationEngine(world, ag)
            if shelter:
                eng.structures.append(Structure("shelter", sx, sy, "Agent-1"))
            if fire:
                eng.structures.append(
                    Structure("campfire", sx, sy, "Agent-1", expires_at_s=world.world_time_s + FIRE_DURATION_S)
                )
            env = EnvironmentSnapshot(
                world_time_s=world.world_time_s,
                day=1,
                hour=23 if tod is TimeOfDay.NIGHT else 12,
                minute=0,
                clock="Day 1 23:00" if tod is TimeOfDay.NIGHT else "Day 1 12:00",
                time_of_day=tod,
                season=Season.SPRING,
                weather=weather,
                temperature_c=14.0,
                vision_radius=7,
            )
            eng._apply_metabolism_and_climate(
                ag,
                eng.metrics["a1"],
                SECONDS_PER_HOUR,
                env,
                exertion_energy=0.0,
                hazard_damage=0.0,
                is_rest=False,
            )
            return 80.0 - ag.energy, 100.0 - ag.health

        for tod, weather in (
            (TimeOfDay.NIGHT, WeatherType.CLEAR),
            (TimeOfDay.DAY, WeatherType.RAIN),
            (TimeOfDay.NIGHT, WeatherType.RAIN),
        ):
            open_en, open_hp = run_exposure(tod, weather, shelter=False, fire=False)
            sh_en, sh_hp = run_exposure(tod, weather, shelter=True, fire=False)
            fi_en, fi_hp = run_exposure(tod, weather, shelter=False, fire=True)
            both_en, both_hp = run_exposure(tod, weather, shelter=True, fire=True)

            self.assertGreater(open_hp, 0.0)
            self.assertLess(sh_en, open_en)
            self.assertLess(fi_en, open_en)
            self.assertLess(both_en, sh_en)
            self.assertLess(sh_hp, open_hp)
            self.assertLess(fi_hp, open_hp)
            self.assertEqual(both_hp, 0.0)

        night_en, night_hp = run_exposure(TimeOfDay.NIGHT, WeatherType.CLEAR, shelter=False, fire=False)
        rain_en, rain_hp = run_exposure(TimeOfDay.DAY, WeatherType.RAIN, shelter=False, fire=False)
        both_cond_en, both_cond_hp = run_exposure(TimeOfDay.NIGHT, WeatherType.RAIN, shelter=False, fire=False)
        self.assertGreater(both_cond_en, night_en + rain_en - 2.5)
        self.assertGreater(both_cond_hp, night_hp + rain_hp)


if __name__ == "__main__":
    unittest.main()
