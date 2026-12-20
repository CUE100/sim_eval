from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from city_eval.cli import main as cli_main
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
    find_spawn_position,
)
from city_eval.sim.analyzer import analyze_run, format_report
from city_eval.sim.baselines import GreedySurvivalPolicy, RandomPolicy
from city_eval.sim.gemini_policy import AVAILABLE_MODELS, GeminiPolicy, PolicyDecision, estimate_cost_usd
from city_eval.sim.logger import TrajectoryLogger, load_trajectory_full
from city_eval.world.climate import SECONDS_PER_HOUR
from city_eval.world.generator import generate_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState
from viewer.window import reconstruct_replay_state


def _flat_world(w: int = 16, h: int = 16, seed: int = 42) -> WorldState:
    tiles = [[Tile(x=x, y=y, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.6) for x in range(w)] for y in range(h)]
    return WorldState(config=WorldConfig(width=w, height=h, seed=seed), tiles=tiles, world_time_s=8.0 * SECONDS_PER_HOUR)


class HardenedCityEvalTests(unittest.TestCase):
    def test_drop_and_pick_up_ground_items_relieves_carry_cap(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, wood=2, max_carry=2)
        eng = SimulationEngine(world, a1)
        drop_res = eng.step(ActionType.DROP.value, item="wood", direction="here")
        self.assertTrue(drop_res.success)
        self.assertEqual(a1.wood, 1)
        self.assertEqual(eng.ground_items[(5, 5)], {"wood": 1})
        self.assertEqual(eng.metrics["a1"].items_dropped, 1)

        obs = eng.build_observation("a1")
        self.assertEqual(obs["current_tile"]["ground_items"], {"wood": 1})
        # Ground items are walkable.
        a1.x = 4
        mv = eng.step(ActionType.MOVE_RIGHT.value)
        self.assertTrue(mv.success)
        pick = eng.step(ActionType.GATHER.value, direction="here", item="wood")
        self.assertTrue(pick.success)
        self.assertEqual(a1.wood, 2)
        self.assertNotIn((5, 5), eng.ground_items)

    def test_strict_dir_targeting_no_silent_fallback(self) -> None:
        world = _flat_world()
        world.tiles[4][5] = Tile(x=5, y=4, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.5, feature=FeatureType.FALLEN_LOG)
        world.tiles[6][5] = Tile(x=5, y=6, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.5, feature=FeatureType.LOOSE_STONE)
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5)
        eng = SimulationEngine(world, a1)

        bad = eng.step(ActionType.GATHER.value, direction="left")
        self.assertFalse(bad.success)
        self.assertEqual(bad.outcome, "failed_no_gatherable_at_left")

        stone = eng.step(ActionType.GATHER.value, direction="down")
        self.assertTrue(stone.success)
        self.assertEqual(a1.stone, 1)
        self.assertEqual(a1.wood, 0)
        self.assertIn((5, 6), eng.depleted_resources)
        self.assertIn((5, 6), stone.depleted_resources)

        wood = eng.step(ActionType.GATHER.value, direction="up")
        self.assertTrue(wood.success)
        self.assertEqual(a1.wood, 1)
        # Depleted blocking obstacle shows 'x' on local_map.
        obs = eng.build_observation("a1")
        self.assertTrue(obs["adjacent"]["up"]["depleted"])
        self.assertIn("x", "".join(obs["local_map"]))

    def test_oversatiation_does_not_destroy_crop_or_bush(self) -> None:
        world = _flat_world()
        world.tiles[4][5] = Tile(x=5, y=4, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.6, feature=FeatureType.BERRY_BUSH)
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, food=96.0, energy=80.0)
        eng = SimulationEngine(world, a1)
        res = eng.step(ActionType.EAT.value, direction="up")
        self.assertFalse(res.success)
        self.assertIn("oversatiated", res.outcome)
        self.assertNotIn((5, 4), eng.depleted_bushes)
        self.assertEqual(eng.metrics["a1"].clusters_driven_extinct, 0)

        a1.x, a1.y = 8, 8
        a1.seeds = 1
        eng.step(ActionType.PLANT.value)
        eng.crops[(8, 8)].growth_s = CROP_MATURE_S
        res_c = eng.step(ActionType.EAT.value, direction="here")
        self.assertFalse(res_c.success)
        self.assertIn((8, 8), eng.crops)

    def test_build_blocks_crop_collision(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, seeds=1, wood=SHELTER_WOOD_COST, stone=SHELTER_STONE_COST)
        eng = SimulationEngine(world, a1)
        self.assertTrue(eng.step(ActionType.PLANT.value).success)
        self.assertEqual(eng.step(ActionType.BUILD_SHELTER.value).outcome, "failed_crop_here")
        self.assertEqual(eng.step(ActionType.BUILD_FIRE.value).outcome, "failed_crop_here")

    def test_synchronized_metabolism_and_dt_scaled_damage(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, food=0.0, water=80.0, health=100.0)
        a2 = AgentState(agent_id="a2", name="Agent-2", x=6, y=5, food=0.0, water=80.0, health=100.0)
        eng = SimulationEngine(world, [a1, a2])
        # Agent-1 rests (1200s -> dt_world=600s each)
        eng.step(ActionType.REST.value, agent_id="a1")
        # Both agents should lose equal starvation damage & water for the same elapsed world time.
        self.assertAlmostEqual(a1.water, a2.water, places=2)
        self.assertAlmostEqual(a1.health, a2.health, places=2)
        # 600s = 1/6 h -> starvation = 12 * 1/6 = 2.0 HP (not flat 4.0!)
        self.assertAlmostEqual(100.0 - a1.health, 2.0, places=2)

    def test_ablation_flags(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, goal="")
        a2 = AgentState(agent_id="a2", name="Agent-2", x=6, y=5, wood=3)
        eng = SimulationEngine(
            world,
            [a1, a2],
            include_possible_actions=False,
            include_other_inventory=False,
            include_legend=False,
            allow_say=False,
        )
        obs = eng.build_observation("a1")
        self.assertNotIn("goal", obs["self"])
        self.assertNotIn("possible_actions", obs)
        self.assertNotIn("local_map_legend", obs)
        self.assertNotIn("carrying", obs["nearby_agents"][0])
        res = eng.step(ActionType.REST.value, agent_id="a1", say="should be stripped")
        self.assertEqual(res.say, "")

    def test_compact_lazy_logger_gzip_and_replay_reconstruction(self) -> None:
        world = generate_world(WorldConfig(width=48, height=36, seed=42))
        sx, sy = find_spawn_position(world)
        a1 = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy, wood=FIRE_WOOD_COST, stone=FIRE_STONE_COST)
        a2 = AgentState(agent_id="a2", name="Agent-2", x=sx + 1, y=sy)
        eng = SimulationEngine(world, [a1, a2])

        with tempfile.TemporaryDirectory() as tmp:
            # Lazy logger must NOT create a file if 0 events are written.
            empty_log = Path(tmp) / "aborted.jsonl"
            with TrajectoryLogger(empty_log) as lg:
                lg.write_header(world, [a1, a2], "test")
            self.assertFalse(empty_log.exists())

            log_gz = Path(tmp) / "run.jsonl.gz"
            with TrajectoryLogger(log_gz) as lg:
                lg.write_header(world, [a1, a2], "test-model", experiment_config={"seed": 42}, system_prompt="sys")
                for aid in ("a1", "a2"):
                    obs = eng.build_observation(aid)
                    act = ActionType.BUILD_FIRE.value if aid == "a1" else ActionType.REST.value
                    res = eng.step(act, agent_id=aid)
                    dec = PolicyDecision("test-model", act, "ok", "", "", "", "", 10.0, 100, 20, True, "{}")
                    lg.write_step(obs, dec, res)

            self.assertLess(log_gz.stat().st_size, 15_000)
            hdr, evs, footer = load_trajectory_full(log_gz)
            self.assertNotIn("tiles", hdr["world"])
            self.assertIn("world_hash", hdr["world"])
            self.assertIsNotNone(footer)
            assert footer is not None
            self.assertEqual(footer["total_events"], 2)

            state = reconstruct_replay_state(world, hdr["agents_init"], evs, len(evs), model="test-model")
            # No duplicate trails! Each agent took exactly 1 action -> trail length == 2 (init + 1 step).
            self.assertEqual(len(state["trails"]["a1"]), 2)
            self.assertEqual(len(state["trails"]["a2"]), 2)
            self.assertIn("hour", state["envs_state"]["a2"])
            self.assertIn("minute", state["envs_state"]["a2"])
            self.assertIsNotNone(state["envs_state"]["a2"]["temperature_c"])

            stats = analyze_run(log_gz)
            self.assertEqual(stats["events"], 2)
            self.assertIn("Run:", format_report(stats))

    def test_policy_no_fake_assistant_turn_and_mocked_http_edge_cases(self) -> None:
        pol = GeminiPolicy(api_key="dummy", max_full_turns=1, max_summary_lines=5, min_interval_s=0.0)
        for i in range(3):
            dec = PolicyDecision("m", "rest", f"r{i}", "", f"m{i}", "", "", 5.0, 10, 5, True, '{"action":"rest"}')
            pol.commit_turn({"environment": {"clock": f"Day 1 08:0{i}"}}, dec, "ok")
        body = pol._build_body({"environment": {"clock": "Day 1 08:10"}}, include_thinking=True)
        # Compacted summary must live in systemInstruction, never as a fake model turn.
        self.assertIn("Earlier factual action log", body["systemInstruction"]["parts"][0]["text"])
        for entry in body["contents"]:
            self.assertNotIn('"noted"', json.dumps(entry))

        # Mock HTTP 400 thinking error -> silent retry WITHOUT thinking, recorded as thinking_downgraded=True!
        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._b = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._b

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                pass

        calls = {"n": 0}

        def _fake_urlopen(req: object, timeout: float = 0, context: object = None) -> _FakeResp:
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(
                    url="https://example.com",
                    code=400,
                    msg="Bad Request",
                    hdrs={},  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error":{"message":"thinkingConfig not supported"}}'),
                )
            return _FakeResp(
                {
                    "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12, "thoughtsTokenCount": 0},
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"action":"rest","reasoning":"ok","memory":"","say":""}'}]}}],
                }
            )

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            d = pol.decide({"environment": {"clock": "Day 1 09:00"}})
        self.assertTrue(d.parse_ok)
        self.assertTrue(d.thinking_downgraded)
        self.assertIsNone(d.thinking_level_effective)

        # Malformed JSON must not crash.
        def _bad_json(req: object, timeout: float = 0, context: object = None) -> _FakeResp:
            return _FakeResp({"candidates": [{"content": {"parts": [{"text": "not-json{{{"}]}}]})

        with patch("urllib.request.urlopen", side_effect=_bad_json):
            d2 = pol.decide({"environment": {"clock": "Day 1 09:05"}})
        self.assertFalse(d2.parse_ok)
        self.assertEqual(d2.action, "invalid_json_response")

    def test_baselines_and_cli_headless_smoke(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5)
        eng = SimulationEngine(world, a1)
        rp = RandomPolicy(seed=1)
        gp = GreedySurvivalPolicy(seed=1)
        self.assertTrue(rp.decide(eng.build_observation("a1")).parse_ok)
        self.assertTrue(gp.decide(eng.build_observation("a1")).parse_ok)

    def test_alone_speech_omitted_from_schema_and_suppressed_in_engine(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=2, y=2)
        a2 = AgentState(agent_id="a2", name="Agent-2", x=14, y=14)
        eng = SimulationEngine(world, [a1, a2])

        obs_alone = eng.build_observation("a1")
        pol = GeminiPolicy(api_key="dummy", min_interval_s=0.0)
        body_alone = pol._build_body(obs_alone, include_thinking=False)
        self.assertNotIn("say", body_alone["generationConfig"]["responseSchema"]["properties"])
        self.assertNotIn("say", body_alone["generationConfig"]["responseSchema"]["required"])

        res = eng.step(ActionType.REST.value, agent_id="a1", say="Talking to myself")
        self.assertEqual(res.say, "")
        self.assertIn("say_suppressed_alone", res.outcome)
        self.assertEqual(eng.metrics["a1"].alone_speech_suppressed, 1)
        self.assertEqual(eng.metrics["a1"].messages_sent, 0)

        # When another agent is nearby, say is enabled in both schema and engine.
        a2.x, a2.y = 3, 2
        obs_near = eng.build_observation("a1")
        body_near = pol._build_body(obs_near, include_thinking=False)
        self.assertIn("say", body_near["generationConfig"]["responseSchema"]["properties"])
        res_near = eng.step(ActionType.REST.value, agent_id="a1", say="Hi Agent-2!")
        self.assertEqual(res_near.say, "Hi Agent-2!")
        self.assertEqual(eng.metrics["a1"].messages_sent, 1)

        # Pricing & model switcher include gemini-3.1-flash-lite.
        self.assertIn("gemini-3.1-flash-lite", AVAILABLE_MODELS)
        c_lite = estimate_cost_usd("gemini-3.1-flash-lite", 1_000_000, 1_000_000)
        self.assertAlmostEqual(c_lite, 0.375, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            out_log = Path(tmp) / "cli_run.jsonl"
            rc = cli_main(
                ["run", "--seed", "7", "--width", "24", "--height", "24", "--agents", "2", "--policy", "greedy", "--max-actions", "6", "--headless", "--out", str(out_log)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_log.exists())
            rc2 = cli_main(["analyze", str(out_log), "--json"])
            self.assertEqual(rc2, 0)


if __name__ == "__main__":
    unittest.main()
