# city_eval

Deterministic 2.5D natural-world simulation environment for empirical AI agent behavioral evaluation (no buildings, no city clutter, zero mocked or hardcoded agent runs).

## Architecture

- **World backend** (`src/city_eval/world/`): Seeded multi-octave fBm terrain with meandering water streams/ponds, shorelines, meadow grass, sunlit fields, natural dirt trails, rocky outcrops, and ecological features (oak & pine trees, bushes, berry bushes, boulders, fallen logs, wildflowers) with real walkability, movement costs, and line-of-sight occlusion.
- **Agent & eval backend** (`src/city_eval/sim/`): Deterministic physics & Bresenham line-of-sight observations (`agent.py`), live Gemini REST API policy with structured JSON output (`gemini_policy.py`), and structured JSONL trajectory logging (`logger.py`).
- **Native 2.5D desktop window** (`src/city_eval/viewer/window.py`): Direct Python/pygame-ce desktop window supporting static world inspection, live Gemini agent runs, and recorded trajectory replay.

## Setup

Create `.env` in the repo root (gitignored) with your Gemini API key:

```bash
GEMINI_API_KEY=your_key_here
```

## Usage

Run all unit tests:

```bash
PYTHONPATH=src /usr/local/bin/python3 -m unittest discover -s tests -v
```

Inspect the 2.5D natural world:

```bash
PYTHONPATH=src /usr/local/bin/python3 -m city_eval.cli view --seed 42
```

Run a real live Gemini agent in the 2.5D window (and log the trajectory to `runs/`):

```bash
PYTHONPATH=src /usr/local/bin/python3 -m city_eval.cli run --seed 42 --steps 15
```

Run headless in the terminal:

```bash
PYTHONPATH=src /usr/local/bin/python3 -m city_eval.cli run --seed 42 --steps 15 --headless
```

Replay any recorded real trajectory in the 2.5D window:

```bash
PYTHONPATH=src /usr/local/bin/python3 -m city_eval.cli replay --log runs/<file>.jsonl
```
