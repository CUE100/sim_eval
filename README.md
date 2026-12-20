# sim_eval

Deterministic 2D/2.5D simulation environments for empirical AI agent behavioral and interpretability experiments.

The repository keeps **two separate environments**:
- **`city_eval`** (`backend/` + `frontend/`): Large 256×192 natural world with continuous time, seasons, weather, farming, preset structures (`shelter`, `campfire`), Bresenham line-of-sight, walkable ground items (`drop`/`gather`), multi-agent LLM/baseline runner, live viewer, replay, and trajectory analyzer.
- **`milestone1/`**: Compact 24×24 layered, data-driven physics sandbox (`materials.json`, `interactions.json`, `climate.json`) with **no goal prompt**, directional wind exposure, additive heat diffusion, fire burn damage, ash remnants, `drop`/`place`/`combine` emergence, replay, and analyzer.

## Setup

Requires **Python >= 3.11**.

```bash
# Optional editable install with viewer + certifi extras
pip install -e ".[all]"
```

Create `.env` in the repo root (gitignored) when running live Gemini policies:

```bash
GEMINI_API_KEY=your_key_here
```

## Running Tests

```bash
PYTHONPATH=backend/src:frontend python3.11 -m unittest discover -s backend/tests -v
python3.11 -m unittest discover -s milestone1/tests -v
```

*(On macOS where default `python3` is 3.9, use `/usr/local/bin/python3` or your Python 3.11+ interpreter.)*

## `city_eval` CLI

```bash
# Static 2.5D world explorer
PYTHONPATH=backend/src:frontend python3.11 -m city_eval.cli view --seed 42

# Live multi-agent Gemini run (compact lazy logs saved to runs/*.jsonl)
PYTHONPATH=backend/src:frontend python3.11 -m city_eval.cli run --seed 42 --agents 4 --max-actions 100 --max-budget-usd 0.50

# Headless run with baseline policy & ablation flags
PYTHONPATH=backend/src:frontend python3.11 -m city_eval.cli run --seed 42 --policy greedy --no-goal --no-possible-actions --no-say --headless

# Replay any .jsonl or .jsonl.gz trajectory (supports legacy 0.2.0 and compact 0.3.0 logs)
PYTHONPATH=backend/src:frontend python3.11 -m city_eval.cli replay --log runs/<file>.jsonl

# Analyze one or more logs (success rates, alone-speech rate, tokens, latency p50/p95, cost)
PYTHONPATH=backend/src:frontend python3.11 -m city_eval.cli analyze runs/<file>.jsonl
```

Key flags for `city_eval run`: `--policy {gemini,random,greedy}`, `--max-actions` (`0` = unlimited, default `100`), `--max-budget-usd`, `--no-goal`, `--no-possible-actions`, `--no-other-inventory`, `--no-legend`, `--no-say`, `--log-prompts`, `--full-world-header`.

## `milestone1` CLI

```bash
# Run milestone1 with GUI (or add --headless --show-map)
python3.11 -m milestone1.run --seed 42 --size 24 --agents 2 --steps 40

# Run with baseline policy & ablations
python3.11 -m milestone1.run run --seed 42 --policy greedy --no-possible-actions --headless

# Replay a recorded milestone1 log
python3.11 -m milestone1.run replay --log milestone1/runs/<file>.jsonl

# Analyze milestone1 logs
python3.11 -m milestone1.run analyze milestone1/runs/<file>.jsonl
```
