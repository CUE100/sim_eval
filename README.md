# city_eval

Deterministic 2.5D natural-world simulation environment for empirical AI agent behavioral evaluation (no buildings, no city clutter, zero mocked or hardcoded agent runs).

## Phase 1: Grounded Natural World

- **Headless deterministic Python engine** (`src/city_eval/world/`): Seeded multi-octave fBm terrain with meandering water streams/ponds, shorelines, meadow grass, sunlit fields, natural dirt trails, rocky outcrops, and ecological features (oak & pine trees, bushes, berry bushes, boulders, fallen logs, wildflowers) with real walkability, movement costs, and line-of-sight occlusion.
- **Decoupled 2.5D visual viewer** (`src/city_eval/viewer/`): Local zero-dependency HTTP server + depth-sorted 2.5D top-down HTML5 Canvas renderer with pan/zoom, seed switching, grid toggle, and live tile inspection.

## Usage

Run the test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Launch the 2.5D world viewer in your browser:

```bash
PYTHONPATH=src python3 -m city_eval.cli view --seed 42
```

Export a deterministic world JSON snapshot:

```bash
PYTHONPATH=src python3 -m city_eval.cli export --seed 42 --out runs/world_42.json
```
