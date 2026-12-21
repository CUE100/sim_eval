# sim_eval (`city_eval` v1.1.0)

Deterministic 2.5D natural-world simulation benchmark for empirical AI agent behavioral and interpretability evaluation — ready for both quick ablations and unattended multi-day runs.

## Features
- **Scenarios:** `balanced` (64×64, 15:00), `asymmetric` (64×64, 4 adjacent resource pockets within LOS), `regional` (128×128, 4 distant biome hubs connected by dirt trails for multi-day trade routes), `scarce` (48×48, dusk), `large` (256×192, 08:00).
- **Data-driven registries** (`backend/src/city_eval/data/`): `items.json`, `recipes.json`, `structures.json` with tool durability, torch burnout, shelter/windbreak weathering & repair, `dismantle`, shared `cache_pit` storage, and persistent `marker` notes.
- **Agent cognition** (`AgentMemory`): spatial landmark memory (`known_places`), `last_seen_agents`, episodic retrieval, **permanent daily journal consolidation**, `plan`, `social_notes`, and periodic `reflection` (`--no-cognition` to ablate).
- **Multi-day reliability (72h runs):**
  - Atomic checkpointing & `--resume` (preserves world diffs, structures, crops, cognition, daily journals, and policy history).
  - Rotating gzipped JSONL log chunks (`--rotate-every 500 --out runs/day3.jsonl.gz`).
  - `URLError` retries, `--fallback-models` failover on daily quota `429`, `--quota-sleep-s`, `--max-rpd`, and `--max-runtime-hours 72`.
  - Atomic `status.json` heartbeat (`--status-file`) + optional `--webhook-url` alerts.
  - Slow ecological regrowth (trees, wildflowers, bushes, shore clay; stone stays finite), `--days-per-season`, `--start-season`, optional aging (`--max-lifespan-days`) & generational turnover (`--respawn-on-death`).
  - Keyframe-cached replay (`ReplayCache`) and capped live trails.

## Setup

Requires **Python >= 3.11**.

```bash
pip install -e ".[all]"
```

Create `.env` in the repo root (gitignored) with `GEMINI_API_KEY=...`.

## Usage

```bash
# Quick live window run
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli run --scenario asymmetric --seed 42 --agents 4 --model gemini-3.1-flash-lite --max-actions 80 --max-budget-usd 0.25

# Unattended 3-day (72h) headless regional run with checkpoints, rotation, fallback models & heartbeat
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli run \
  --scenario regional --seed 42 --agents 8 --days-per-season 3 \
  --max-lifespan-days 6 --respawn-on-death \
  --model gemini-3.1-flash-lite --fallback-models gemini-3.5-flash --quota-sleep-s 1800 \
  --max-actions 0 --max-runtime-hours 72 --max-budget-usd 5.0 \
  --checkpoint runs/day3_ckpt.json --checkpoint-every 25 \
  --rotate-every 500 --status-file runs/status.json \
  --out runs/day3.jsonl.gz --headless

# Resume after any interruption
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli run --resume runs/day3_ckpt.json --max-actions 0 --max-runtime-hours 72 --headless

# Benchmark, replay, analyze, and test
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli bench --scenario asymmetric --seeds 42 7 --policies random greedy --max-actions 60
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli replay --log runs/<file>.jsonl.gz
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli analyze runs/<file>.jsonl.gz
PYTHONPATH=backend/src:frontend SDL_VIDEODRIVER=dummy /usr/local/bin/python3 -m unittest discover -s backend/tests -v
```
