# city_eval

Deterministic 2.5D natural-world simulation environment for empirical AI agent behavioral evaluation (no buildings, no city clutter, zero mocked or hardcoded agent runs).

## Phase 1: Grounded Natural World + Native Window

- **World backend** (`src/city_eval/world/`): Seeded multi-octave fBm terrain with meandering water streams/ponds, shorelines, meadow grass, sunlit fields, natural dirt trails, rocky outcrops, and ecological features (oak & pine trees, bushes, berry bushes, boulders, fallen logs, wildflowers) with real walkability, movement costs, and line-of-sight occlusion.
- **Native 2.5D desktop window** (`src/city_eval/viewer/window.py`): Direct Python/pygame-ce desktop window (no browser or HTML) with depth-sorted 2.5D terrain & foliage, pan/zoom (`WASD`, drag, scroll), `[R]` random seed, `[G]` grid toggle, `[Space]` reset view, and live tile inspection.

## Usage

Run the test suite:

```bash
PYTHONPATH=src /usr/local/bin/python3 -m unittest discover -s tests -v
```

Launch the native 2.5D desktop window:

```bash
PYTHONPATH=src /usr/local/bin/python3 -m city_eval.cli view --seed 42
```

Export a deterministic world JSON snapshot:

```bash
PYTHONPATH=src /usr/local/bin/python3 -m city_eval.cli export --seed 42 --out runs/world_42.json
```
