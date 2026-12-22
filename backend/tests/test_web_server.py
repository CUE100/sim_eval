from __future__ import annotations

import gzip
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from city_eval.sim.web_server import DashboardStateStore, create_dashboard_server


class WebServerTests(unittest.TestCase):
    def _seed_runs_dir(self, td_p: Path) -> None:
        (td_p / "status.json").write_text(
            json.dumps(
                {
                    "status": "running",
                    "world_clock": "Day 1 15:08",
                    "season": "spring",
                    "weather": "clear",
                    "actions_done": 1,
                    "alive": "1/1",
                    "model": "gemini-3.1-flash-lite",
                    "est_cost_usd": 0.0012,
                }
            ),
            encoding="utf-8",
        )
        header = {
            "type": "run_header",
            "model": "gemini-3.1-flash-lite",
            "experiment_config": {"scenario": "balanced"},
            "world": {"config": {"width": 16, "height": 16, "seed": 42}},
            "agents_init": [{"agent_id": "agent_1", "name": "Agent-1", "x": 8, "y": 8, "alive": True}],
        }
        ev = {
            "type": "event",
            "agent_id": "agent_1",
            "world_time_s": 480.0,
            "clock": "Day 1 15:08",
            "decision": {
                "action": "move_right",
                "dir": "",
                "reasoning": "Scout east for wood.",
                "say": "Heading east!",
                "plan": "Find oak tree",
                "memory": "Near river.",
                "model": "gemini-3.1-flash-lite",
            },
            "result": {
                "agent_id": "agent_1",
                "action": "move_right",
                "success": True,
                "outcome": "moved_right",
                "clock": "Day 1 15:08",
                "world_time_s": 480.0,
                "environment": {"season": "spring", "weather": "clear", "temperature_c": 18.0},
                "agent_after": {
                    "agent_id": "agent_1",
                    "name": "Agent-1",
                    "generation": 1,
                    "alive": True,
                    "x": 9,
                    "y": 8,
                    "health": 100.0,
                    "food": 79.0,
                    "water": 78.5,
                    "energy": 80.0,
                    "inventory": {"wood": 2},
                },
                "crops": [],
                "structures": [{"kind": "campfire", "x": 8, "y": 8}],
                "ground_items": [],
            },
        }
        with gzip.open(td_p / "day3_part001.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps(header) + "\n")
            fh.write(json.dumps(ev) + "\n")
        (td_p / "secret.env").write_text("GEMINI_API_KEY=nope\n", encoding="utf-8")

    def test_dashboard_state_world_downloads_and_auth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td)
            self._seed_runs_dir(runs_dir)
            srv = create_dashboard_server(
                runs_dir=runs_dir,
                status_file=runs_dir / "status.json",
                host="127.0.0.1",
                port=0,
                auth_token="s3cr3t",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Missing token -> 401
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/state", timeout=5)
                self.assertEqual(ctx.exception.code, 401)
                ctx.exception.close()

                # 2. Query token on / returns HTML + sets cookie
                with urllib.request.urlopen(f"{base}/?token=s3cr3t", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("mapCanvas", html)
                    self.assertIn("city_eval_token=s3cr3t", resp.headers.get("Set-Cookie", ""))

                # 3. Bearer token on /api/state
                req = urllib.request.Request(f"{base}/api/state", headers={"Authorization": "Bearer s3cr3t"})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["heartbeat"]["status"], "running")
                self.assertEqual(st["events_in_file"], 1)
                self.assertEqual(st["agents"][0]["x"], 9)
                self.assertEqual(st["agents"][0]["say"], "Heading east!")
                self.assertEqual(st["structures"][0]["kind"], "campfire")
                self.assertEqual({f["name"] for f in st["files"]}, {"day3_part001.jsonl.gz", "status.json"})

                # 4. /api/world returns 16x16 palette-encoded grid
                wreq = urllib.request.Request(f"{base}/api/world", headers={"Authorization": "Bearer s3cr3t"})
                with urllib.request.urlopen(wreq, timeout=5) as resp:
                    w = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(w["width"], 16)
                self.assertEqual(w["height"], 16)
                self.assertEqual(len(w["tiles"]), 256)
                self.assertEqual(len(w["terrain"]), 256)
                self.assertEqual(len(w["feature"]), 256)

                # 5. Safe download works for .jsonl.gz and blocks disallowed files & traversal
                dreq = urllib.request.Request(
                    f"{base}/api/files/day3_part001.jsonl.gz",
                    headers={"Authorization": "Bearer s3cr3t"},
                )
                with urllib.request.urlopen(dreq, timeout=5) as resp:
                    data = resp.read()
                self.assertTrue(len(data) > 20)

                for bad_name in ("secret.env", "..%2Fsecret.env"):
                    breq = urllib.request.Request(
                        f"{base}/api/files/{bad_name}",
                        headers={"Authorization": "Bearer s3cr3t"},
                    )
                    with self.assertRaises(urllib.error.HTTPError) as bctx:
                        urllib.request.urlopen(breq, timeout=5)
                    self.assertIn(bctx.exception.code, (400, 404))
                    bctx.exception.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_dashboard_reads_gzip_log_still_being_written(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td)
            with gzip.open(runs_dir / "live.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "step", "agent_id": "agent_1"}) + "\n")
                fh.flush()  # no end-of-stream marker until close
                st = DashboardStateStore(runs_dir).get_state()
            self.assertEqual(st["events_in_file"], 1)


if __name__ == "__main__":
    unittest.main()
