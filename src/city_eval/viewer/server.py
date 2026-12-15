"""Zero-dependency HTTP server serving the 2.5D world viewer and live world JSON API."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from city_eval.world.generator import generate_world
from city_eval.world.types import WorldConfig

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_int(params: dict[str, list[str]], key: str, default: int, lo: int, hi: int) -> int:
    raw = params.get(key, [str(default)])[0]
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


def _make_handler(default_config: WorldConfig) -> type[BaseHTTPRequestHandler]:
    class ViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                self._send_bytes(html, "text/html; charset=utf-8")
                return

            if parsed.path == "/api/world":
                params = parse_qs(parsed.query)
                seed = _parse_int(params, "seed", default_config.seed, 0, 999_999_999)
                width = _parse_int(params, "width", default_config.width, 16, 96)
                height = _parse_int(params, "height", default_config.height, 16, 72)
                cfg = WorldConfig(
                    width=width,
                    height=height,
                    seed=seed,
                    water_level=default_config.water_level,
                    field_threshold=default_config.field_threshold,
                    tree_density=default_config.tree_density,
                    rock_density=default_config.rock_density,
                )
                world = generate_world(cfg)
                payload = json.dumps(world.to_dict()).encode("utf-8")
                self._send_bytes(payload, "application/json; charset=utf-8")
                return

            self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

    return ViewerHandler


def serve_viewer(
    config: WorldConfig | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start the local 2.5D world viewer HTTP server."""
    cfg = config or WorldConfig()
    server = ThreadingHTTPServer((host, port), _make_handler(cfg))
    url = f"http://{host}:{port}/?seed={cfg.seed}&width={cfg.width}&height={cfg.height}"
    print(f"city_eval 2.5D world viewer running at {url}")
    print("Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
