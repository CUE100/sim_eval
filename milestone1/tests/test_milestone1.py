from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from milestone1.engine.analyzer import analyze_m1_run, format_m1_report
from milestone1.engine.baselines import GreedyM1Policy, RandomM1Policy
from milestone1.engine.physics import compute_heat_field, compute_weather, compute_wind_exposure, effective_temp_at
from milestone1.engine.policy import GeminiAgentPolicy
from milestone1.engine.registry import load_registry
from milestone1.engine.sim import RunLogger, Simulation, load_run_full
from milestone1.engine.world import Cell, create_world
from milestone1.run import main as m1_main
from milestone1.viewer import reconstruct_m1_replay_state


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
        self.assertIn("local_map_legend", obs1)

        a1 = world.agents["agent_1"]
        a2 = world.agents["agent_2"]
        a2.x, a2.y = a1.x, a1.y
        obs1 = sim.build_observation("agent_1")
        obs2 = sim.build_observation("agent_2")
        self.assertEqual(obs1["local_temp_c"], obs2["local_temp_c"])
        self.assertEqual(obs1["wind_exposure"], obs2["wind_exposure"])

    def test_layered_cells_walkable_ground_items_and_drop_vs_place(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=12, height=12, seed=5, agent_count=1, start_hour=12.0)
        for y in range(12):
            for x in range(12):
                world.grid[y][x] = Cell()
        ag = world.agents["agent_1"]
        ag.x, ag.y = 5, 5
        ag.inventory = {"wood": 2}
        # Loose wood on ground is walkable!
        world.grid[5][6] = Cell(ground_items={"wood": 1})
        sim = Simulation(world, reg)
        self.assertTrue(world.is_walkable(6, 5, reg))
        rec = sim.step_all({"agent_1": {"verb": "move", "dir": "right"}})
        self.assertTrue(rec.outcomes["agent_1"]["ok"])

        # Drop keeps ground walkable; place builds solid windbreak wall.
        rec_d = sim.step_all({"agent_1": {"verb": "drop", "item": "wood", "dir": "here"}})
        self.assertTrue(rec_d.outcomes["agent_1"]["ok"])
        self.assertTrue(world.is_walkable(6, 5, reg))

        rec_p = sim.step_all({"agent_1": {"verb": "place", "item": "wood", "dir": "left"}})
        self.assertTrue(rec_p.outcomes["agent_1"]["ok"])
        self.assertFalse(world.is_walkable(5, 5, reg))

    def test_emergent_wind_blocking_and_directionality(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=15, height=15, seed=7, agent_count=1, start_hour=2.0)
        for y in range(world.height):
            for x in range(world.width):
                world.grid[y][x] = Cell()
        # Wind blowing east (0 deg) comes FROM the west (-1, 0).
        world.grid[7][6] = Cell(structure="stone")
        exp_upwind_blocked, _ = compute_wind_exposure(world, reg, 7, 7, wind_dir_deg=0.0)
        world.grid[7][6] = Cell()
        world.grid[7][8] = Cell(structure="stone")
        exp_downwind_blocked, _ = compute_wind_exposure(world, reg, 7, 7, wind_dir_deg=0.0)
        self.assertLess(exp_upwind_blocked, exp_downwind_blocked)

        # Enclosing all 4 sides drastically reduces exposure and raises temperature.
        world.grid[7][8] = Cell()
        ag = world.agents["agent_1"]
        ag.x, ag.y = 7, 7
        ag.inventory = {"wood": 4}
        sim = Simulation(world, reg)
        open_temp, open_exp = effective_temp_at(world, reg, sim.weather, sim.heat_field, 7, 7)
        for d in ("up", "down", "left", "right"):
            sim.step_all({"agent_1": {"verb": "place", "item": "wood", "dir": d}})
        enclosed_temp, enclosed_exp = effective_temp_at(world, reg, sim.weather, sim.heat_field, 7, 7)
        self.assertLess(enclosed_exp, open_exp)
        self.assertGreater(enclosed_temp, open_temp)

    def test_additive_heat_fire_burn_damage_and_ash_on_burnout(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=15, height=15, seed=9, agent_count=1, start_hour=12.0)
        for y in range(15):
            for x in range(15):
                world.grid[y][x] = Cell()
        # Zero-source early exit returns 0 everywhere.
        self.assertEqual(compute_heat_field(world, reg)[7][7], 0.0)

        # Two fires stack heat additively compared to one fire.
        world.grid[7][6] = Cell(structure="fire", burn_left_s=600.0)
        h1 = compute_heat_field(world, reg)[7][7]
        world.grid[7][8] = Cell(structure="fire", burn_left_s=600.0)
        h2 = compute_heat_field(world, reg)[7][7]
        self.assertGreater(h2, h1)

        # Standing on fire deals burn damage.
        ag = world.agents["agent_1"]
        ag.x, ag.y = 6, 7
        ag.health = 100.0
        sim = Simulation(world, reg)
        rec = sim.step_all({"agent_1": {"verb": "rest"}})
        self.assertLess(ag.health, 90.0)
        self.assertIn("burn", rec.outcomes["agent_1"]["stress"])
        # Fire burned out into ash!
        self.assertIsNone(world.grid[7][6].structure)
        self.assertEqual(world.grid[7][6].terrain, "ash")

    def test_strict_dir_targeting_and_free_craft_guard(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=12, height=12, seed=9, agent_count=1, start_hour=12.0)
        for y in range(12):
            for x in range(12):
                world.grid[y][x] = Cell()
        ag = world.agents["agent_1"]
        ag.x, ag.y = 5, 5
        world.grid[4][5] = Cell(structure="bush", yield_left=2)
        world.grid[6][5] = Cell(structure="fire", burn_left_s=1000.0)
        sim = Simulation(world, reg)

        # Explicit dir="left" must NOT fall back to eating the bush up!
        res = sim.step_all({"agent_1": {"verb": "eat", "dir": "left"}})
        self.assertFalse(res.outcomes["agent_1"]["ok"])
        self.assertEqual(res.outcomes["agent_1"]["outcome"], "nothing_edible_at_left")
        self.assertEqual(world.grid[4][5].yield_left, 2)

        # Feeding fire without wood must fail and NOT add burn time!
        burn_before = world.grid[6][5].burn_left_s
        res_f = sim.step_all({"agent_1": {"verb": "combine", "item": "wood", "item_b": "fire", "dir": "down"}})
        self.assertFalse(res_f.outcomes["agent_1"]["ok"])
        self.assertLess(world.grid[6][5].burn_left_s, burn_before)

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
            self.assertEqual(world.cell(7, 6).structure, "fire")
            heat = compute_heat_field(world, reg)
            self.assertGreater(heat[7][7], 5.0)
            temp_after, _ = effective_temp_at(world, reg, sim.weather, heat, 7, 7)
            self.assertGreater(temp_after, temp_before + 5.0)

    def test_oversatiation_and_rest_spam_cannot_max_health(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=15, height=15, seed=42, agent_count=1, start_hour=12.0)
        ag = world.agents["agent_1"]
        ag.health = 70.0
        ag.food = 96.0
        ag.energy = 80.0
        ag.inventory = {"berry": 1}
        sim = Simulation(world, reg)
        ov = sim.step_all({"agent_1": {"verb": "eat", "item": "berry"}})
        self.assertFalse(ov.outcomes["agent_1"]["ok"])
        self.assertEqual(ag.inventory.get("berry"), 1)

        ag.energy = 50.0
        for _ in range(10):
            rec = sim.step_all({"agent_1": {"verb": "rest"}})
        self.assertFalse(rec.outcomes["agent_1"]["ok"])
        self.assertIn("rest_no_effect", rec.outcomes["agent_1"]["outcome"])
        self.assertLess(ag.health, 75.0)

    def test_possible_actions_reflects_current_state(self) -> None:
        reg = load_registry()
        world = create_world(reg, width=15, height=15, seed=9, agent_count=2, start_hour=12.0)
        for y in range(world.height):
            for x in range(world.width):
                world.grid[y][x] = Cell()
        a1 = world.agents["agent_1"]
        a2 = world.agents["agent_2"]
        a1.x, a1.y = 7, 7
        a2.x, a2.y = 8, 7
        a1.inventory = {"wood": 1, "stone": 1, "berry": 1}
        world.grid[6][7] = Cell(structure="tree", yield_left=3)
        world.grid[8][7] = Cell(terrain="water")

        sim = Simulation(world, reg)
        sim.weather = compute_weather(12.0 * 3600.0, 9, reg)
        actions = sim.build_observation("agent_1")["possible_actions"]

        self.assertIn({"verb": "move", "dir": "left"}, actions)
        self.assertNotIn({"verb": "move", "dir": "up"}, actions)
        self.assertIn({"verb": "pick_up", "dir": "up", "from": "tree", "gets": "wood"}, actions)
        self.assertIn({"verb": "drop", "item": "wood", "dir": "here"}, actions)
        self.assertIn({"verb": "place", "item": "wood", "dir": "left"}, actions)
        self.assertIn({"verb": "eat", "item": "berry"}, actions)
        self.assertIn({"verb": "drink", "dir": "down"}, actions)
        self.assertIn({"verb": "rest"}, actions)
        self.assertIn({"verb": "give", "target": "Agent-2", "item": "wood"}, actions)
        if not sim.weather.wet:
            self.assertIn({"verb": "combine", "item": "stone", "item_b": "wood", "dir": "left"}, actions)

    def test_logger_replay_analyzer_baselines_and_policy_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Aborted 0-step run leaves no file.
            aborted = Path(tmp) / "aborted.jsonl"
            with RunLogger(aborted) as lg:
                lg.write({"type": "init", "seed": 1, "size": 12, "agents": []})
            self.assertFalse(aborted.exists())

            out_gz = Path(tmp) / "m1.jsonl.gz"
            rc = m1_main(
                ["run", "--seed", "7", "--size", "16", "--agents", "2", "--steps", "5", "--policy", "greedy", "--headless", "--out", str(out_gz)]
            )
            self.assertEqual(rc, 0)
            init_rec, steps, footer = load_run_full(out_gz)
            self.assertEqual(len(steps), 5)
            self.assertIsNotNone(footer)
            assert footer is not None
            self.assertEqual(footer["status"], "completed")

            replay_w, _, _ = reconstruct_m1_replay_state(init_rec, steps, 5)
            self.assertEqual(replay_w.step_count, 5)
            stats = analyze_m1_run(out_gz)
            self.assertEqual(stats["steps"], 5)
            self.assertIn("Milestone1 Run:", format_m1_report(stats))

        # Policy malformed JSON & thinking downgrade guard.
        pol = GeminiAgentPolicy(api_key="dummy", min_interval_s=0.0)

        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._b = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._b

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                pass

        with patch(
            "urllib.request.urlopen",
            return_value=_FakeResp({"candidates": [{"content": {"parts": [{"text": "broken{json"}]}}]}),
        ):
            bad = pol.decide({"step": 0})
        self.assertFalse(bad["parse_ok"])
        self.assertEqual(bad["verb"], "invalid_json_response")

        # Baselines work without API key.
        self.assertTrue(RandomM1Policy(seed=1).decide({"step": 0})["parse_ok"])
        self.assertTrue(GreedyM1Policy(seed=1).decide({"step": 0})["parse_ok"])

        calls = {"n": 0}

        def _downgrade(req: object, timeout: float = 0, context: object = None) -> _FakeResp:
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(
                    url="https://example.com",
                    code=400,
                    msg="Bad Request",
                    hdrs={},  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error":{"message":"thinking unsupported"}}'),
                )
            return _FakeResp(
                {
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 10},
                    "candidates": [{"content": {"parts": [{"text": '{"verb":"rest","reasoning":"ok","memory":"","say":""}'}]}}],
                }
            )

        with patch("urllib.request.urlopen", side_effect=_downgrade):
            ok_d = pol.decide({"step": 1})
        self.assertTrue(ok_d["parse_ok"])
        self.assertTrue(ok_d["thinking_downgraded"])


if __name__ == "__main__":
    unittest.main()
