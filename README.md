# sim_eval (`city_eval` v1.0.0)

Deterministic 2.5D natural-world simulation benchmark for empirical AI agent behavioral and interpretability evaluation.

## Features (v1.0.0)
- **Scenarios:** `balanced` (default 64×64, 15:00 start, guaranteed biome pockets), `asymmetric` (agents spawn in distinct resource pockets), `scarce` (48×48, dusk), `large` (256×192, 08:00).
- **Data-driven registries** (`backend/src/city_eval/data/`):
  - `items.json` — raw materials (`wood`, `stone`, `seeds`, `berries`, `fiber`, `clay`, `flint`, `herb`) and natural crafts (`cord`, `bundle`, `sharp_flint`, `digging_stick`, `torch`, `roasted_berries`, `clay_pot`, `filled_pot`, `poultice`) with tool durability and torch burnout.
  - `recipes.json` — 9 primitive recipes (some requiring nearby `campfire` or `water`).
  - `structures.json` — `shelter`, `campfire` (refuelable), `windbreak` (solid wall blocking movement & sight), `cache_pit` (shared storage), `marker` (carved note). Shelters/windbreaks weather in rain/storms and can be repaired or dismantled.
- **Interpretability rigor:** neutral default goal (`--goal` optional), compact lazy JSONL logs (`env_version="1.0.0"`, `world_hash`, `git_sha`, `prompt_hash`, `thoughts_tokens`, `run_footer`), no fabricated model turns in history compaction, alone-speech elimination at schema & engine levels, ablation flags (`--no-possible-actions`, `--no-other-inventory`, `--no-say`, `--verbose-obs`), exact replay deduplication, offline `analyze`, and `bench` matrix runner.

## Setup

Requires **Python >= 3.11**.

```bash
pip install -e ".[all]"
```

Create `.env` in the repo root (gitignored) when running live Gemini policies:

```bash
GEMINI_API_KEY=your_key_here
```

## Usage

```bash
# Live Gemini run with 2.5D viewer
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli run --scenario asymmetric --seed 42 --agents 4 --model gemini-3.1-flash-lite --max-actions 80 --max-budget-usd 0.25

# Headless baseline run
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli run --scenario balanced --policy greedy --max-actions 60 --headless

# Benchmark matrix (random vs greedy vs gemini)
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli bench --scenario asymmetric --seeds 42 7 --policies random greedy --max-actions 60

# Replay & analyze logs
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli replay --log runs/<file>.jsonl
PYTHONPATH=backend/src:frontend /usr/local/bin/python3 -m city_eval.cli analyze runs/<file>.jsonl

# Run unit tests
PYTHONPATH=backend/src:frontend SDL_VIDEODRIVER=dummy /usr/local/bin/python3 -m unittest discover -s backend/tests -v
```
