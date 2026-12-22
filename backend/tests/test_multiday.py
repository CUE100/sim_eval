from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from city_eval.sim.agent import ActionType, AgentState, SimulationEngine, Structure
from city_eval.sim.checkpoint import load_checkpoint, save_checkpoint
from city_eval.sim.cognition import AgentMemory
from city_eval.sim.gemini_policy import GeminiPolicy, PolicyDecision
from city_eval.sim.heartbeat import HeartbeatWriter
from city_eval.sim.logger import TrajectoryLogger, load_trajectory_full
from city_eval.world.climate import SECONDS_PER_DAY, SECONDS_PER_HOUR, Season, compute_environment
from city_eval.world.scenarios import build_scenario_world
from city_eval.world.types import FeatureType, TerrainType, Tile
from viewer.window import ReplayCache, reconstruct_replay_state


class MultiDayTests(unittest.TestCase):
    def test_days_per_season_and_season_offset(self) -> None:
        e_spring = compute_environment(0.0, seed=42, days_per_season=2, season_offset=0)
        e_summer = compute_environment(2.0 * SECONDS_PER_DAY, seed=42, days_per_season=2, season_offset=0)
        e_winter = compute_environment(0.0, seed=42, days_per_season=2, season_offset=3)
        self.assertEqual(e_spring.season, Season.SPRING)
        self.assertEqual(e_summer.season, Season.SUMMER)
        self.assertEqual(e_winter.season, Season.WINTER)

    def test_daily_journal_consolidation_survives_episode_cap(self) -> None:
        mem = AgentMemory(max_episodes=4, max_daily_journals=10)
        obs1 = {"self": {"x": 5, "y": 5}, "environment": {"day": 1, "clock": "Day 1 10:00"}}
        mem.observe(obs1)
        mem.record_turn(obs1, action="build", outcome="built_campfire_at_(5,5)_8h", plan="survive winter", social_notes="Agent-2 shared wood")
        for i in range(10):
            mem.record_turn(obs1, action="craft", outcome=f"crafted_cord_{i}")
        # Day rollover consolidates Day 1 into daily_journals permanently.
        obs2 = {"self": {"x": 5, "y": 5}, "environment": {"day": 2, "clock": "Day 2 08:00"}}
        mem.observe(obs2)
        self.assertEqual(len(mem.daily_journals), 1)
        self.assertIn("Day 1:", mem.daily_journals[0])
        block = mem.to_observation_block(obs2)
        self.assertIn("daily_journal", block)

    def test_slow_ecological_regrowth_and_finite_boulders(self) -> None:
        world, spawns = build_scenario_world("balanced", seed=42, agents=1)
        sx, sy = spawns[0]
        ag = AgentState(agent_id="a1", name="Agent-1", x=sx, y=sy)
        eng = SimulationEngine(world, ag, enable_regrowth=True)
        # Deplete a tree, wildflowers, shore clay, and boulder.
        tree_pos = (10, 10)
        rock_pos = (11, 10)
        flower_pos = (12, 10)
        shore_pos = (13, 10)
        world.tiles[10][10] = Tile(10, 10, TerrainType.GRASS, 0.5, 0.6, FeatureType.OAK_TREE)
        world.tiles[10][11] = Tile(11, 10, TerrainType.ROCKY_GROUND, 0.85, 0.2, FeatureType.BOULDER)
        world.tiles[10][12] = Tile(12, 10, TerrainType.GRASS, 0.5, 0.6, FeatureType.WILDFLOWERS)
        world.tiles[10][13] = Tile(13, 10, TerrainType.SHORE, 0.35, 0.8, FeatureType.NONE)
        eng.depleted_resources.update((tree_pos, rock_pos, flower_pos))
        eng.resource_remaining[shore_pos] = 0
        # Advance 100 hours in spring.
        world.world_time_s += 100.0 * SECONDS_PER_HOUR
        env = eng.current_environment("a1")
        eng._advance_world_ecology(3600.0, env)
        # Trees/flowers should have regrown (with extremely high probability over 100h), boulders stay finite!
        self.assertNotIn(flower_pos, eng.depleted_resources)
        self.assertIn(rock_pos, eng.depleted_resources)

    def test_aging_and_generational_turnover_preserves_external_culture(self) -> None:
        world, spawns = build_scenario_world("balanced", seed=42, agents=2)
        a1 = AgentState(agent_id="agent_1", name="Agent-1", x=spawns[0][0], y=spawns[0][1], inventory={"wood": 3, "stone": 2})
        a2 = AgentState(agent_id="agent_2", name="Agent-2", x=spawns[1][0], y=spawns[1][1])
        eng = SimulationEngine(world, [a1, a2], max_lifespan_days=2.0, respawn_on_death=True)
        # Leave a marker and stockpile before dying of old age.
        eng.step(ActionType.BUILD.value, agent_id="agent_1", structure="marker", note="camp water east")
        world.world_time_s += 2.1 * SECONDS_PER_DAY
        eng.step(ActionType.REST.value, agent_id="agent_1")
        self.assertFalse(a1.alive)
        self.assertEqual(eng.metrics["agent_1"].cause_of_death, "old_age")

        respawned = eng.maybe_respawn_dead_agents()
        self.assertIn("agent_1", respawned)
        new_a1 = eng.get_agent("agent_1")
        self.assertTrue(new_a1.alive)
        self.assertEqual(new_a1.generation, 2)
        self.assertEqual(new_a1.carried_total, 0)
        self.assertEqual(new_a1.memory, "")
        # External marker survived for the next generation!
        self.assertTrue(any(s.kind == "marker" and s.note == "camp water east" for s in eng.structures))

    def test_atomic_checkpoint_round_trip_and_log_rotation_and_heartbeat(self) -> None:
        world, spawns = build_scenario_world("regional", seed=42, agents=4)
        self.assertEqual(world.width, 128)
        self.assertEqual(len(set(spawns)), 4)

        agents = [AgentState(agent_id=f"agent_{i + 1}", name=f"Agent-{i + 1}", x=sx, y=sy, wood=2, stone=2) for i, (sx, sy) in enumerate(spawns)]
        eng = SimulationEngine(world, agents, days_per_season=3, max_lifespan_days=6.0, respawn_on_death=True)
        mem = AgentMemory(reflect_every=5)
        mem.daily_journals.append("Day 1: built camp")
        pols = {ag.agent_id: GeminiPolicy(api_key="dummy", min_interval_s=0.0, cognition=mem if ag.agent_id == "agent_1" else None) for ag in agents}
        eng.step(ActionType.BUILD.value, agent_id="agent_1", structure="marker", note="hello gen2")
        eng.structures.append(Structure("shelter", spawns[1][0], spawns[1][1], "Agent-2", durability=65.0))
        eng._add_ground_item(spawns[0][0], spawns[0][1], "clay", 2)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.json"
            save_checkpoint(ckpt, eng, pols, scenario="regional", actions_done=12, turn_idx=3, total_cost_usd=0.042)
            eng2, pols2, meta = load_checkpoint(
                ckpt,
                policy_factory=lambda aid, pd: GeminiPolicy(api_key="dummy", min_interval_s=0.0),
            )
            self.assertEqual(meta["actions_done"], 12)
            self.assertAlmostEqual(meta["total_cost_usd"], 0.042)
            self.assertEqual(eng2.days_per_season, 3)
            self.assertTrue(eng2.respawn_on_death)
            self.assertEqual(eng2.ground_items[(spawns[0][0], spawns[0][1])], {"clay": 2})
            self.assertTrue(any(s.kind == "marker" and s.note == "hello gen2" for s in eng2.structures))
            self.assertIsNotNone(pols2["agent_1"].cognition)
            assert pols2["agent_1"].cognition is not None
            self.assertEqual(pols2["agent_1"].cognition.daily_journals, ["Day 1: built camp"])

            # Rotating gzip log chunks.
            base_log = Path(tmp) / "day3.jsonl.gz"
            with TrajectoryLogger(base_log, rotate_every=2) as lg:
                lg.write_header(world, agents, "test")
                for i in range(5):
                    obs = eng.build_observation("agent_1")
                    dec = PolicyDecision("test", "rest", "r", "", "", "", "", 1.0, 10, 5, True, "{}")
                    res = eng.step("rest", agent_id="agent_1")
                    lg.write_step(obs, dec, res)
            parts = sorted(Path(tmp).glob("day3_part*.jsonl.gz"))
            self.assertEqual(len(parts), 3)
            _, evs1, _ = load_trajectory_full(parts[0])
            self.assertEqual(len(evs1), 2)

            # Heartbeat atomic status.json.
            hb_path = Path(tmp) / "status.json"
            hb = HeartbeatWriter(hb_path)
            hb.write(
                status="running",
                actions_done=12,
                alive_count=4,
                total_agents=4,
                generation=4,
                world_clock="Day 1 16:00",
                season="spring",
                weather="clear",
                model="gemini-3.1-flash-lite",
                est_cost_usd=0.042,
            )
            status_obj = json.loads(hb_path.read_text(encoding="utf-8"))
            self.assertEqual(status_obj["status"], "running")
            self.assertEqual(status_obj["actions_done"], 12)

    def test_urlerror_retry_and_fallback_model_on_daily_quota(self) -> None:
        pol = GeminiPolicy(
            model="gemini-3.5-flash-lite",
            fallback_models=["gemini-3.1-flash-lite"],
            api_key="dummy",
            min_interval_s=0.0,
        )

        class _FakeResp:
            def read(self) -> bytes:
                return json.dumps(
                    {
                        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 5},
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"action":"rest","reasoning":"ok","memory":""}'}]}}],
                    }
                ).encode("utf-8")

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                pass

        calls: list[str] = []

        def _fake_open(req: object, timeout: float = 0, context: object = None) -> _FakeResp:
            calls.append(getattr(req, "full_url", ""))
            if len(calls) == 1:
                raise urllib.error.URLError("temporary DNS blip")
            if len(calls) == 2:
                raise urllib.error.HTTPError(
                    url="https://example.com",
                    code=429,
                    msg="Too Many Requests",
                    hdrs={},  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error":{"message":"Quota exceeded for metric: generate_content_free_tier_requests per day"}}'),
                )
            return _FakeResp()

        with patch("urllib.request.urlopen", side_effect=_fake_open), patch("time.sleep", return_value=None):
            dec = pol.decide({"environment": {"clock": "Day 1 10:00"}})
        self.assertTrue(dec.parse_ok)
        self.assertEqual(dec.model, "gemini-3.1-flash-lite")
        self.assertEqual(pol.model, "gemini-3.1-flash-lite")

    def test_replay_cache_matches_full_reconstruction(self) -> None:
        world, spawns = build_scenario_world("balanced", seed=42, agents=2)
        agents = [AgentState(agent_id=f"agent_{i + 1}", name=f"Agent-{i + 1}", x=sx, y=sy) for i, (sx, sy) in enumerate(spawns)]
        eng = SimulationEngine(world, agents)
        events = []
        for i in range(25):
            aid = eng.agent_order[i % 2]
            res = eng.step("move_right" if i % 3 == 0 else "rest", agent_id=aid)
            events.append({"agent_id": aid, "world_time_s": res.world_time_s, "decision": {"action": res.action, "reasoning": "ok"}, "result": res.to_dict()})
        init_agents = [{"agent_id": f"agent_{i + 1}", "name": f"Agent-{i + 1}", "x": sx, "y": sy} for i, (sx, sy) in enumerate(spawns)]
        cache = ReplayCache(world, init_agents, events, keyframe_every=10)
        st_full = reconstruct_replay_state(world, init_agents, events, 23)
        st_cached = cache.state_at(23)
        self.assertEqual(st_full["trails"], st_cached["trails"])
        self.assertEqual(st_full["agents_state"]["agent_1"]["x"], st_cached["agents_state"]["agent_1"]["x"])
        # Scrub backwards to test keyframe hit.
        st_back = cache.state_at(12)
        st_back_full = reconstruct_replay_state(world, init_agents, events, 12)
        self.assertEqual(st_back["agents_state"]["agent_2"]["y"], st_back_full["agents_state"]["agent_2"]["y"])

    def test_reload_api_key_picks_up_updated_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text("GEMINI_API_KEY=old_key\n", encoding="utf-8")
            pol = GeminiPolicy(api_key="old_key", min_interval_s=0.0)
            self.assertFalse(pol.reload_api_key(env_file))
            env_file.write_text("GEMINI_API_KEY=new_key_123\n", encoding="utf-8")
            self.assertTrue(pol.reload_api_key(env_file))
            self.assertEqual(pol.api_key, "new_key_123")

    def test_cli_pauses_retries_and_freezes_time_on_api_failure(self) -> None:
        from city_eval.cli import main as cli_main
        from city_eval.sim.gemini_policy import PolicyDecision

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_log = td_p / "run.jsonl"
            ckpt = td_p / "run.ckpt.json"
            status_f = td_p / "status.json"
            calls: list[str] = []
            reloaded: list[bool] = []
            fake_clock = [100.0]

            class _FlakyPolicy:
                def __init__(self) -> None:
                    self.model = "mock-flaky"

                def reload_api_key(self) -> bool:
                    reloaded.append(True)
                    return True

                def decide(self, obs: dict) -> PolicyDecision:
                    calls.append(obs["environment"]["clock"])
                    if len(calls) == 1:
                        raise RuntimeError("HTTP 401 API key expired")
                    return PolicyDecision(
                        model=self.model,
                        action="rest",
                        reasoning="ok",
                        say="",
                        memory="",
                        target="",
                        item="",
                        latency_ms=1.0,
                        prompt_tokens=1,
                        output_tokens=1,
                        parse_ok=True,
                        raw_text='{"action":"rest","reasoning":"ok","memory":""}',
                    )

                def commit_turn(self, obs: dict, dec: PolicyDecision, outcome: str | None = None) -> None:
                    pass

            def _fake_sleep(secs: float) -> None:
                # Simulate a full 60s wait; runtime timer must NOT advance!
                fake_clock[0] += secs

            with (
                patch("city_eval.cli.GeminiPolicy", side_effect=lambda **kw: _FlakyPolicy()),
                patch("city_eval.cli.time.sleep", side_effect=_fake_sleep),
                patch("city_eval.cli.time.monotonic", side_effect=lambda: fake_clock[0]),
            ):
                rc = cli_main(
                    [
                        "run",
                        "--scenario",
                        "balanced",
                        "--seed",
                        "42",
                        "--agents",
                        "1",
                        "--max-actions",
                        "2",
                        "--max-runtime-hours",
                        "0.01",  # 36s active limit; a 60s paused retry must NOT trip it!
                        "--retry-wait-s",
                        "60",
                        "--checkpoint",
                        str(ckpt),
                        "--status-file",
                        str(status_f),
                        "--out",
                        str(out_log),
                        "--headless",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(ckpt.exists())
            self.assertEqual(len(calls), 3)
            # Failed turn and its retry MUST see the exact same frozen in-game clock.
            self.assertEqual(calls[0], calls[1])
            self.assertNotEqual(calls[1], calls[2])
            self.assertTrue(reloaded)
            status_obj = json.loads(status_f.read_text(encoding="utf-8"))
            self.assertEqual(status_obj["status"], "completed")
            self.assertEqual(status_obj["actions_done"], 2)

    def test_cli_stops_cleanly_at_max_consecutive_failures(self) -> None:
        from city_eval.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_log = td_p / "fail.jsonl"
            status_f = td_p / "status.json"

            class _AlwaysFailPolicy:
                model = "mock-dead"

                def decide(self, obs: dict) -> None:
                    raise RuntimeError("HTTP 403 invalid key")

                def commit_turn(self, obs: dict, dec: object, outcome: str | None = None) -> None:
                    pass

            with (
                patch("city_eval.cli.GeminiPolicy", side_effect=lambda **kw: _AlwaysFailPolicy()),
                patch("city_eval.cli.time.sleep", return_value=None),
            ):
                with self.assertRaises(RuntimeError):
                    cli_main(
                        [
                            "run",
                            "--scenario",
                            "balanced",
                            "--seed",
                            "42",
                            "--agents",
                            "1",
                            "--max-actions",
                            "2",
                            "--retry-wait-s",
                            "60",
                            "--max-consecutive-failures",
                            "2",
                            "--status-file",
                            str(status_f),
                            "--out",
                            str(out_log),
                            "--headless",
                        ]
                    )
            status_obj = json.loads(status_f.read_text(encoding="utf-8"))
            self.assertEqual(status_obj["status"], "error")
            self.assertEqual(status_obj["actions_done"], 0)


if __name__ == "__main__":
    unittest.main()
