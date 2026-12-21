from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from city_eval.sim.agent import ActionType, AgentState, SimulationEngine
from city_eval.sim.cognition import AgentMemory
from city_eval.sim.gemini_policy import GeminiPolicy
from city_eval.world.scenarios import build_scenario_world
from city_eval.world.types import FeatureType, TerrainType, Tile, WorldConfig, WorldState


def _flat_world(w: int = 16, h: int = 16, seed: int = 42) -> WorldState:
    tiles = [[Tile(x=x, y=y, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.6) for x in range(w)] for y in range(h)]
    return WorldState(config=WorldConfig(width=w, height=h, seed=seed), tiles=tiles)


class CognitionTests(unittest.TestCase):
    def test_spatial_landmarks_marker_notes_and_agent_sightings(self) -> None:
        world = _flat_world()
        world.tiles[4][5] = Tile(x=5, y=4, terrain=TerrainType.SHORE, elevation=0.35, moisture=0.8)
        world.tiles[5][6] = Tile(x=6, y=5, terrain=TerrainType.ROCKY_GROUND, elevation=0.8, moisture=0.2)
        world.tiles[6][5] = Tile(x=5, y=6, terrain=TerrainType.GRASS, elevation=0.5, moisture=0.6, feature=FeatureType.BERRY_BUSH)

        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5, inventory={"wood": 1, "stone": 1})
        a2 = AgentState(agent_id="a2", name="Agent-2", x=6, y=6)
        eng = SimulationEngine(world, [a1, a2])
        eng.step(ActionType.BUILD.value, agent_id="a1", structure="marker", note="flint east")

        mem = AgentMemory(reflect_every=4)
        obs = eng.build_observation("a2")
        mem.observe(obs)
        block = mem.to_observation_block(obs)

        kinds = {p["kind"] for p in block["known_places"]}
        self.assertIn("shore", kinds)
        self.assertIn("rocky_ground", kinds)
        self.assertIn("berry_bush", kinds)
        self.assertIn("marker", kinds)
        marker_entry = next(p for p in block["known_places"] if p["kind"] == "marker")
        self.assertEqual(marker_entry["note"], "flint east")
        self.assertEqual(block["last_seen_agents"][0]["name"], "Agent-1")

    def test_episodic_retrieval_and_reflection_cadence(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5)
        eng = SimulationEngine(world, a1)
        obs = eng.build_observation("a1")
        mem = AgentMemory(reflect_every=2)

        self.assertFalse(mem.should_reflect())
        mem.record_turn(obs, action="craft", outcome="crafted_cord", plan="make bundle")
        self.assertEqual(mem.plan, "make bundle")
        self.assertEqual(mem.plan_updates, 1)
        self.assertFalse(mem.should_reflect())

        # Failure immediately triggers reflect_now=True.
        mem.record_turn(obs, action="build", outcome="failed_need_4wood_2stone", social_notes="Agent-2 has wood")
        self.assertTrue(mem.should_reflect())
        self.assertEqual(mem.social_notes, "Agent-2 has wood")

        eps = mem.retrieve_relevant_episodes(obs, limit=3)
        self.assertTrue(any("crafted_cord" in e for e in eps))
        self.assertTrue(any("failed_need_4wood_2stone" in e for e in eps))

        mem.record_turn(obs, action="rest", outcome="rested_20m_+18_energy", reflection="Need wood before shelter.")
        self.assertEqual(mem.reflection_count, 1)
        self.assertFalse(mem.should_reflect())

    def test_gemini_policy_injects_cognition_and_reflection_schema(self) -> None:
        world = _flat_world()
        a1 = AgentState(agent_id="a1", name="Agent-1", x=5, y=5)
        eng = SimulationEngine(world, a1)
        obs = eng.build_observation("a1")
        mem = AgentMemory(reflect_every=1)
        mem.turns_since_reflect = 1  # Trigger reflect_now
        pol = GeminiPolicy(api_key="dummy", min_interval_s=0.0, cognition=mem)

        body = pol._build_body(obs, include_thinking=False)
        props = body["generationConfig"]["responseSchema"]["properties"]
        self.assertIn("plan", props)
        self.assertIn("social_notes", props)
        self.assertIn("reflection", props)

        class _FakeResp:
            def read(self) -> bytes:
                return json.dumps(
                    {
                        "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 25},
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "parts": [
                                        {
                                            "text": json.dumps(
                                                {
                                                    "action": "rest",
                                                    "reasoning": "pause",
                                                    "memory": "calm",
                                                    "plan": "gather wood then build fire",
                                                    "social_notes": "no one seen yet",
                                                    "reflection": "start closer to trees",
                                                }
                                            )
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ).encode("utf-8")

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                pass

        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            dec = pol.decide(obs)
        self.assertTrue(dec.parse_ok)
        self.assertEqual(dec.plan, "gather wood then build fire")
        self.assertEqual(dec.reflection, "start closer to trees")
        pol.commit_turn(obs, dec, "rested_20m_+18_energy")
        self.assertEqual(mem.plan, "gather wood then build fire")
        self.assertEqual(mem.reflection_count, 1)

    def test_asymmetric_spawns_see_each_other_immediately(self) -> None:
        world, spawns = build_scenario_world("asymmetric", seed=42, agents=4)
        agents = [
            AgentState(agent_id=f"agent_{i + 1}", name=f"Agent-{i + 1}", x=sx, y=sy)
            for i, (sx, sy) in enumerate(spawns)
        ]
        eng = SimulationEngine(world, agents)
        for ag in agents:
            obs = eng.build_observation(ag.agent_id)
            self.assertGreaterEqual(len(obs["nearby_agents"]), 1, f"{ag.name} could not see any other agent at spawn!")


if __name__ == "__main__":
    unittest.main()
