# sim_eval (`city_eval` v1.1.0)

[![CI](https://github.com/CUE100/sim_eval/actions/workflows/ci.yml/badge.svg)](https://github.com/CUE100/sim_eval/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/CUE100/sim_eval)](https://github.com/CUE100/sim_eval/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

Deterministic 2.5D natural-world simulation and live web dashboard for empirical multi-agent LLM behavioral and interpretability evaluation — built for both quick ablations and unattended 72-hour runs.

## Highlights

- **Scenarios:** Five deterministic worlds ranging from fast 48×48 ablations to a 128×128 multi-day regional map with trade trails.
- **Data-driven simulation:** JSON registries for items, recipes, and structures (`backend/src/city_eval/data/`) featuring tool durability, torch burnout, shelter weathering & repair, `dismantle`, shared `cache_pit` storage, and persistent `marker` notes.
- **Agent cognition & ablation:** `AgentMemory` tracks spatial landmarks (`known_places`), `last_seen_agents`, episodic retrieval, daily journal consolidation, `plan`, `social_notes`, and periodic `reflection` (`--no-cognition` to ablate).
- **72-hour unattended reliability:**
  - Atomic checkpointing and `--resume` (world diffs, structures, crops, cognition, journals, policy history).
  - Rotating gzipped JSONL logs (`--rotate-every 500 --out runs/day3.jsonl.gz`).
  - API key hot-reload, `URLError` retries, pause-and-retry countdown on API failures (`--retry-wait-s 60`), `--fallback-models` failover on daily quota `429`, `--quota-sleep-s`, `--max-rpd`, and `--max-runtime-hours 72`.
  - Atomic `status.json` heartbeat (`--status-file`) plus optional `--webhook-url` alerts.
  - Slow ecological regrowth (trees, wildflowers, bushes, shore clay; stone remains finite), seasons, optional aging (`--max-lifespan-days`), and generational turnover (`--respawn-on-death`).
- **Live 2.5D web dashboard:** Built-in HTTP dashboard (`city-eval serve`) with 2.5D illustrated sprites, weather overlays, live gzipped log tailing, agent trails, downloadable run artifacts, and optional `DASHBOARD_TOKEN` auth.
- **Replay & analysis:** Keyframe-cached Pygame replay viewer (`ReplayCache`), CLI benchmark runner (`bench`), and JSON/text run analyzer (`analyze`).

## Scenarios

| Scenario | Size | Start | Purpose |
| :--- | :---: | :---: | :--- |
| `balanced` | 64×64 | 15:00 | Compact arena with guaranteed biome resources near spawn |
| `asymmetric` | 64×64 | 15:00 | Four distinct biome pockets (rock/flint, wood/berries, shore/clay, meadow/herb) |
| `regional` | 128×128 | 14:00 | Four distant biome hubs connected for multi-day trade routes |
| `scarce` | 48×48 | 16:30 | Tighter resource-scarce arena starting near dusk |
| `large` | 256×192 | 08:00 | Full-size natural world |

## Project Structure

```text
sim_eval/
├── backend/
│   ├── src/city_eval/
│   │   ├── cli.py          # Unified CLI: view, run, bench, models, replay, analyze, serve, export
│   │   ├── data/           # items.json, recipes.json, structures.json
│   │   ├── sim/            # Agent engine, cognition, Gemini policy, baselines, checkpointing, web server
│   │   └── world/          # Terrain/noise generator, climate, scenarios, registry
│   └── tests/              # 51 unit tests
├── frontend/viewer/        # Pygame-ce 2.5D live viewer & replay window
├── scripts/start_server.sh # Docker/cloud entrypoint running sim + dashboard together
├── Dockerfile              # Container image for 72h headless deployments
└── milestone1/             # Earlier prototype engine & tests (9 unit tests)
```

## Setup

Requires **Python >= 3.11**.

```bash
pip install -e ".[all]"
```

Optional extras: `.[viewer]` (`pygame-ce`), `.[http]` (`certifi`), or `.[all]`.

Create a `.env` file in the repository root (gitignored) with your API key:

```env
GEMINI_API_KEY=your_api_key_here
```

## Usage

If you installed in editable mode, use `city-eval` directly (or prefix `PYTHONPATH=backend/src:frontend python3 -m city_eval.cli`).

```bash
# Live viewer run
city-eval run --scenario asymmetric --seed 42 --agents 4 \
  --model gemini-3.1-flash-lite --max-actions 80 --max-budget-usd 0.25

# Unattended 72h headless regional run with checkpoints, rotation & fallback models
city-eval run \
  --scenario regional --seed 42 --agents 8 --days-per-season 3 \
  --max-lifespan-days 6 --respawn-on-death \
  --model gemini-3.1-flash-lite --fallback-models gemini-3.5-flash --quota-sleep-s 1800 \
  --max-actions 0 --max-runtime-hours 72 --max-budget-usd 5.0 \
  --checkpoint runs/day3_ckpt.json --checkpoint-every 25 \
  --rotate-every 500 --status-file runs/status.json \
  --out runs/day3.jsonl.gz --headless

# Resume from checkpoint
city-eval run --resume runs/day3_ckpt.json --max-actions 0 --max-runtime-hours 72 --headless

# Host live web dashboard for a running/saved simulation
city-eval serve --runs-dir runs --port 8080

# Benchmark baselines, replay, and analyze
city-eval bench --scenario asymmetric --seeds 42 7 --policies random greedy --max-actions 60
city-eval replay --log runs/<file>.jsonl.gz
city-eval analyze runs/<file>.jsonl.gz
city-eval models
```

### Dashboard API

When running `city-eval serve` (or Docker), the following endpoints are exposed:

- `GET /` — Live 2.5D web dashboard
- `GET /healthz` — Health check
- `GET /api/state` — Latest heartbeat, agent state, trails, and event feed
- `GET /api/world` — Encoded terrain and feature grid for the active run
- `GET /api/files/<name>` — Download `.jsonl`, `.gz`, or `.json` artifacts from `--runs-dir`

Set `DASHBOARD_TOKEN` to protect dashboard and API routes (accepted via `Authorization: Bearer <token>` or query parameter).

## Docker Deployment (72h Headless + Dashboard)

```bash
docker build -t sim-eval .
docker run -p 8080:8080 \
  -e GEMINI_API_KEY=your_api_key_here \
  -e DASHBOARD_TOKEN=optional_secret \
  -v "$(pwd)/runs:/app/runs" \
  sim-eval
```

Common environment overrides in `scripts/start_server.sh`: `SIM_SCENARIO` (`asymmetric`), `SIM_SEED` (`42`), `SIM_AGENTS` (`4`), `SIM_MODEL` (`gemini-3.1-flash-lite`), `SIM_FALLBACK_MODELS`, `SIM_MIN_INTERVAL` (`10`), `SIM_MAX_ACTIONS` (`0`), `SIM_MAX_RUNTIME_HOURS` (`72`), `SIM_MAX_BUDGET_USD` (`5.00`), `SIM_RETRY_WAIT_S` (`60`), `SIM_RESPAWN` (`1`), `WEBHOOK_URL`, and `PORT` (`8080`).

## Tests

```bash
PYTHONPATH=backend/src:frontend SDL_VIDEODRIVER=dummy python3 -m unittest discover -s backend/tests -v
SDL_VIDEODRIVER=dummy python3 -m unittest discover -s milestone1/tests -v
```
