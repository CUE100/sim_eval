"""Command-line interface for city_eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from city_eval.viewer.server import serve_viewer
from city_eval.world.generator import generate_world
from city_eval.world.types import WorldConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="city-eval",
        description="Deterministic 2.5D natural world environment for empirical AI agent evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    view_cmd = subparsers.add_parser("view", help="Launch the local 2.5D world viewer in a browser.")
    view_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    view_cmd.add_argument("--width", type=int, default=48, help="World width in tiles.")
    view_cmd.add_argument("--height", type=int, default=36, help="World height in tiles.")
    view_cmd.add_argument("--port", type=int, default=8765, help="Local HTTP port.")
    view_cmd.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")

    export_cmd = subparsers.add_parser("export", help="Export a deterministic world snapshot to JSON.")
    export_cmd.add_argument("--seed", type=int, default=42, help="Deterministic world seed.")
    export_cmd.add_argument("--width", type=int, default=48, help="World width in tiles.")
    export_cmd.add_argument("--height", type=int, default=36, help="World height in tiles.")
    export_cmd.add_argument(
        "--out",
        type=Path,
        default=Path("world_snapshot.json"),
        help="Destination JSON file path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = WorldConfig(width=args.width, height=args.height, seed=args.seed)

    if args.command == "view":
        serve_viewer(cfg, port=args.port, open_browser=not args.no_browser)
        return 0

    if args.command == "export":
        world = generate_world(cfg)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(world.to_dict(), indent=2), encoding="utf-8")
        print(f"Exported deterministic world (seed={cfg.seed}, {cfg.width}x{cfg.height}) to {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
