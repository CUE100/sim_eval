from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import mimetypes
import threading
import urllib.parse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any, Iterator

from city_eval.world.generator import generate_world
from city_eval.world.scenarios import SCENARIOS, build_scenario_world
from city_eval.world.types import FeatureType, TerrainType, WorldConfig, WorldState

_TERRAIN_COLORS: dict[str, str] = {
    TerrainType.DEEP_WATER.value: "#1b4462",
    TerrainType.SHALLOW_WATER.value: "#2b6e8f",
    TerrainType.SHORE.value: "#c8b37e",
    TerrainType.GRASS.value: "#4f7d47",
    TerrainType.FIELD.value: "#7c9449",
    TerrainType.DIRT_PATH.value: "#9f8054",
    TerrainType.ROCKY_GROUND.value: "#6e7378",
}

_FEATURE_COLORS: dict[str, str] = {
    FeatureType.OAK_TREE.value: "#2d5a2b",
    FeatureType.PINE_TREE.value: "#204731",
    FeatureType.BUSH.value: "#3c6b34",
    FeatureType.BERRY_BUSH.value: "#7d2f4e",
    FeatureType.BOULDER.value: "#8f9499",
    FeatureType.LOOSE_STONE.value: "#aab0b5",
    FeatureType.FALLEN_LOG.value: "#704d2c",
    FeatureType.THORN_BRAMBLE.value: "#5c3b2e",
    FeatureType.WILDFLOWERS.value: "#d4b74f",
}

_AGENT_COLORS: tuple[str, ...] = (
    "#f59e0b",
    "#38bdf8",
    "#f472b6",
    "#4ade80",
    "#a78bfa",
    "#fb7185",
    "#2dd4bf",
    "#facc15",
)

_ALLOWED_DOWNLOAD_SUFFIXES: frozenset[str] = frozenset({".jsonl", ".gz", ".json"})
_MAX_TRAIL_POINTS = 120
_MAX_FEED_ITEMS = 40


def _open_read(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


_TERRAIN_LIST: tuple[str, ...] = (
    TerrainType.DEEP_WATER.value,
    TerrainType.SHALLOW_WATER.value,
    TerrainType.SHORE.value,
    TerrainType.GRASS.value,
    TerrainType.FIELD.value,
    TerrainType.DIRT_PATH.value,
    TerrainType.ROCKY_GROUND.value,
)
_FEATURE_LIST: tuple[str, ...] = (
    FeatureType.NONE.value,
    FeatureType.OAK_TREE.value,
    FeatureType.PINE_TREE.value,
    FeatureType.BUSH.value,
    FeatureType.BERRY_BUSH.value,
    FeatureType.BOULDER.value,
    FeatureType.LOOSE_STONE.value,
    FeatureType.FALLEN_LOG.value,
    FeatureType.THORN_BRAMBLE.value,
    FeatureType.WILDFLOWERS.value,
)
_TERRAIN_ID: dict[str, int] = {k: i for i, k in enumerate(_TERRAIN_LIST)}
_FEATURE_ID: dict[str, int] = {k: i for i, k in enumerate(_FEATURE_LIST)}


def _encode_world_grid(world: WorldState) -> dict[str, Any]:
    palette: list[str] = []
    color_idx: dict[str, int] = {}
    tiles: list[int] = []
    terrain: list[int] = []
    feature: list[int] = []

    def _idx(col: str) -> int:
        i = color_idx.get(col)
        if i is None:
            i = len(palette)
            palette.append(col)
            color_idx[col] = i
        return i

    for y in range(world.config.height):
        for x in range(world.config.width):
            t = world.tile_at(x, y)
            terrain.append(_TERRAIN_ID.get(t.terrain.value, 3))
            feature.append(_FEATURE_ID.get(t.feature.value, 0))
            col = _FEATURE_COLORS.get(t.feature.value) if t.feature is not FeatureType.NONE else None
            if col is None:
                col = _TERRAIN_COLORS.get(t.terrain.value, "#4f7d47")
            tiles.append(_idx(col))

    return {
        "width": world.config.width,
        "height": world.config.height,
        "seed": world.config.seed,
        "palette": palette,
        "tiles": tiles,
        "terrain_names": list(_TERRAIN_LIST),
        "feature_names": list(_FEATURE_LIST),
        "terrain": terrain,
        "feature": feature,
    }


def _find_latest_log(runs_dir: Path) -> Path | None:
    if not runs_dir.exists():
        return None
    candidates = [
        p
        for p in runs_dir.iterdir()
        if p.is_file()
        and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"))
        and not p.name.endswith(".tmp")
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    return candidates[0]


def _list_downloadable_files(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in runs_dir.iterdir():
        if not p.is_file() or p.name.endswith(".tmp"):
            continue
        if p.suffix.lower() not in _ALLOWED_DOWNLOAD_SUFFIXES:
            continue
        st = p.stat()
        out.append({"name": p.name, "size_bytes": st.st_size, "mtime": round(st.st_mtime, 1)})
    out.sort(key=lambda r: (r["mtime"], r["name"]), reverse=True)
    return out[:40]


def _parse_hour_from_clock(clock: str) -> float:
    # Expected format: "Day 1 15:04"
    parts = clock.strip().split()
    if len(parts) >= 3 and ":" in parts[2]:
        hh, mm = parts[2].split(":", 1)
        try:
            return int(hh) + int(mm) / 60.0
        except ValueError:
            pass
    return 12.0


def _build_world_from_header(header: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    world_meta = header.get("world") or {}
    cfg = world_meta.get("config") or {}
    exp = header.get("experiment_config") or {}
    scenario = str(exp.get("scenario") or "balanced")
    seed = int(cfg.get("seed", 42))
    width = int(cfg.get("width", 64))
    height = int(cfg.get("height", 64))
    init_agents = header.get("agents_init") or []
    n_agents = max(1, len(init_agents))
    key = hashlib.sha256(f"{scenario}|{seed}|{width}|{height}|{n_agents}".encode("utf-8")).hexdigest()[:16]
    if scenario in SCENARIOS:
        world, _ = build_scenario_world(scenario, seed=seed, width=width, height=height, agents=n_agents)
    else:
        world = generate_world(WorldConfig(width=width, height=height, seed=seed))
    return key, _encode_world_grid(world)


def _iter_live_lines(fp: IO[str]) -> Iterator[str]:
    """Yield lines from a log that may still be being written (no gzip end marker yet)."""
    try:
        yield from fp
    except EOFError:
        return


class DashboardStateStore:
    """Thread-safe incremental cache over runs_dir logs and status.json."""

    def __init__(self, runs_dir: Path, status_file: Path | None = None) -> None:
        self.runs_dir = runs_dir
        self.status_file = status_file or (runs_dir / "status.json")
        self._lock = threading.Lock()
        self._cached_sig: tuple[str, int, int] | None = None
        self._cached_snapshot: dict[str, Any] = {}
        self._world_key: str = ""
        self._world_payload: dict[str, Any] | None = None

    def _read_heartbeat(self) -> dict[str, Any]:
        if not self.status_file.is_file():
            return {}
        try:
            obj = json.loads(self.status_file.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _parse_log(self, log_path: Path) -> dict[str, Any]:
        header: dict[str, Any] | None = None
        agents_state: dict[str, dict[str, Any]] = {}
        agent_order: list[str] = []
        trails: dict[str, list[list[int]]] = {}
        last_info: dict[str, dict[str, Any]] = {}
        crops: list[dict[str, Any]] = []
        structures: list[dict[str, Any]] = []
        ground_items: list[dict[str, Any]] = []
        depleted_bushes: set[tuple[int, int]] = set()
        depleted_resources: set[tuple[int, int]] = set()
        feed: list[dict[str, Any]] = []
        world_clock = ""
        world_time_s = 0.0
        season = ""
        weather = ""
        temp_c: float | None = None
        events_in_file = 0
        footer_status = ""

        with _open_read(log_path) as fp:
            for raw in _iter_live_lines(fp):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    # Tolerate a partially flushed final line during live gzip/text writes.
                    continue
                kind = obj.get("type")
                if kind == "run_header":
                    header = obj
                    for ag in obj.get("agents_init") or []:
                        aid = str(ag.get("agent_id", ""))
                        if not aid:
                            continue
                        agent_order.append(aid)
                        agents_state[aid] = dict(ag)
                        trails[aid] = [[int(ag.get("x", 0)), int(ag.get("y", 0))]]
                        last_info[aid] = {
                            "action": "",
                            "outcome": "waiting",
                            "say": "",
                            "plan": "",
                            "reasoning": "",
                            "memory": "",
                            "social_notes": "",
                            "latency_ms": None,
                            "model": obj.get("model", ""),
                        }
                elif kind in ("event", "step"):
                    events_in_file += 1
                    res = obj.get("result") or {}
                    dec = obj.get("decision") or {}
                    aid = str(obj.get("agent_id") or res.get("agent_id") or (agent_order[0] if agent_order else "agent_1"))
                    if aid not in agent_order:
                        agent_order.append(aid)
                        trails[aid] = []
                    after = res.get("agent_after")
                    if isinstance(after, dict):
                        agents_state[aid] = after
                        tr = trails.setdefault(aid, [])
                        pt = [int(after.get("x", 0)), int(after.get("y", 0))]
                        if not tr or tr[-1] != pt:
                            tr.append(pt)
                            if len(tr) > _MAX_TRAIL_POINTS:
                                del tr[: len(tr) - _MAX_TRAIL_POINTS]
                    env = res.get("environment") or (obj.get("observation") or {}).get("environment") or {}
                    world_clock = str(res.get("clock") or obj.get("clock") or env.get("clock") or world_clock)
                    world_time_s = float(res.get("world_time_s", obj.get("world_time_s", world_time_s)))
                    season = str(env.get("season") or season)
                    weather = str(env.get("weather") or weather)
                    if "temperature_c" in env:
                        temp_c = env.get("temperature_c")
                    act = str(dec.get("action") or res.get("action") or "")
                    d_str = str(dec.get("dir") or "")
                    act_label = f"{act}({d_str})" if d_str else act
                    say = str(dec.get("say") or res.get("say") or "")
                    outcome = str(res.get("outcome") or "")
                    last_info[aid] = {
                        "action": act_label,
                        "outcome": outcome,
                        "say": say,
                        "plan": str(dec.get("plan") or ""),
                        "reasoning": str(dec.get("reasoning") or ""),
                        "memory": str(dec.get("memory") or ""),
                        "social_notes": str(dec.get("social_notes") or ""),
                        "latency_ms": dec.get("latency_ms"),
                        "model": str(dec.get("model") or ""),
                    }
                    if "crops" in res:
                        crops = list(res.get("crops") or [])
                    if "structures" in res:
                        structures = list(res.get("structures") or [])
                    if "ground_items" in res:
                        ground_items = list(res.get("ground_items") or [])
                    d_bush = res.get("depleted_bush")
                    if d_bush is not None:
                        depleted_bushes.add((int(d_bush[0]), int(d_bush[1])))
                    for rg in res.get("regrown_bushes") or []:
                        depleted_bushes.discard((int(rg[0]), int(rg[1])))
                    for dr in res.get("depleted_resources") or []:
                        depleted_resources.add((int(dr[0]), int(dr[1])))
                    for pd in res.get("passive_deaths") or []:
                        pid = str(pd.get("agent_id", ""))
                        if pid in agents_state:
                            agents_state[pid] = {**agents_state[pid], "alive": False}
                            last_info.setdefault(pid, {})["outcome"] = f"died_of_{pd.get('cause', 'unknown')}"
                    ag_name = str(agents_state.get(aid, {}).get("name") or aid)
                    feed.append(
                        {
                            "clock": world_clock,
                            "agent_id": aid,
                            "name": ag_name,
                            "action": act_label,
                            "outcome": outcome,
                            "say": say,
                            "success": bool(res.get("success", True)),
                        }
                    )
                    if len(feed) > _MAX_FEED_ITEMS:
                        del feed[: len(feed) - _MAX_FEED_ITEMS]
                elif kind == "run_footer":
                    footer_status = str(obj.get("status") or "")

        world_key = ""
        if header is not None:
            world_key, world_payload = _build_world_from_header(header)
            if world_key != self._world_key:
                self._world_key = world_key
                self._world_payload = world_payload

        agents_out: list[dict[str, Any]] = []
        for idx, aid in enumerate(agent_order):
            ag = agents_state.get(aid, {})
            info = last_info.get(aid, {})
            agents_out.append(
                {
                    "agent_id": aid,
                    "name": str(ag.get("name") or aid),
                    "color": _AGENT_COLORS[idx % len(_AGENT_COLORS)],
                    "generation": int(ag.get("generation", 1)),
                    "alive": bool(ag.get("alive", True)),
                    "x": int(ag.get("x", 0)),
                    "y": int(ag.get("y", 0)),
                    "health": round(float(ag.get("health", 0.0)), 1),
                    "food": round(float(ag.get("food", 0.0)), 1),
                    "water": round(float(ag.get("water", 0.0)), 1),
                    "energy": round(float(ag.get("energy", 0.0)), 1),
                    "inventory": ag.get("inventory") or {},
                    "trail": trails.get(aid, []),
                    **info,
                }
            )

        return {
            "log_file": log_path.name,
            "events_in_file": events_in_file,
            "footer_status": footer_status,
            "world_key": world_key,
            "world_clock": world_clock,
            "hour": round(_parse_hour_from_clock(world_clock), 2),
            "world_time_s": world_time_s,
            "season": season,
            "weather": weather,
            "temperature_c": temp_c,
            "agents": agents_out,
            "crops": crops,
            "structures": structures,
            "ground_items": ground_items,
            "depleted_bushes": [[x, y] for x, y in sorted(depleted_bushes)],
            "depleted_resources": [[x, y] for x, y in sorted(depleted_resources)],
            "feed": list(reversed(feed)),
            "scenario": str((header or {}).get("experiment_config", {}).get("scenario") or ""),
            "model_header": str((header or {}).get("model") or ""),
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            hb = self._read_heartbeat()
            latest = _find_latest_log(self.runs_dir)
            if latest is not None:
                st = latest.stat()
                sig = (str(latest), st.st_size, st.st_mtime_ns)
                if sig != self._cached_sig:
                    self._cached_snapshot = self._parse_log(latest)
                    self._cached_sig = sig
            snap = dict(self._cached_snapshot)
            snap["heartbeat"] = hb
            snap["files"] = _list_downloadable_files(self.runs_dir)
            return snap

    def get_world(self) -> dict[str, Any] | None:
        with self._lock:
            latest = _find_latest_log(self.runs_dir)
            if latest is not None and self._world_payload is None:
                st = latest.stat()
                self._cached_snapshot = self._parse_log(latest)
                self._cached_sig = (str(latest), st.st_size, st.st_mtime_ns)
            return self._world_payload


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>city_eval — Live Monitor</title>
<style>
  :root {
    --bg: #0f1512; --panel: #161f1b; --border: #26352e; --text: #e6efe9;
    --muted: #8ea398; --ok: #4ade80; --warn: #fbbf24; --err: #f87171; --accent: #38bdf8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 12px 16px; border-bottom: 1px solid var(--border); background: #121a16; position: sticky; top: 0; z-index: 10; }
  .brand { font-weight: 700; letter-spacing: 0.3px; margin-right: 6px; }
  .pill { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--panel); border: 1px solid var(--border); color: var(--text); white-space: nowrap; }
  .pill.running { border-color: #1f6f43; color: var(--ok); }
  .pill.paused_retry { border-color: #8a6416; color: var(--warn); }
  .pill.error { border-color: #7f2929; color: var(--err); }
  .spacer { flex: 1; }
  button { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  #banner { display: none; padding: 10px 16px; background: #3b2809; border-bottom: 1px solid #8a6416; color: #fde68a; font-size: 13px; }
  main { display: grid; grid-template-columns: minmax(320px, 1.35fr) minmax(300px, 1fr); gap: 14px; padding: 14px; }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
  .card-head { display: flex; align-items: center; justify-content: space-between; padding: 10px 12px; border-bottom: 1px solid var(--border); font-size: 13px; font-weight: 600; }
  #mapWrap { position: relative; height: 520px; background: #0c1210; overflow: hidden; touch-action: none; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .map-tools { display: flex; gap: 6px; align-items: center; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; padding: 8px 12px; font-size: 11px; color: var(--muted); border-top: 1px solid var(--border); }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
  .agents { display: grid; gap: 10px; padding: 10px; }
  .agent { border: 1px solid var(--border); border-radius: 10px; padding: 10px; background: #121a16; cursor: pointer; }
  .agent.selected { border-color: var(--accent); }
  .agent-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 13px; }
  .bars { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 8px; }
  .bar-lbl { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
  .bar { height: 6px; background: #22302a; border-radius: 4px; overflow: hidden; margin-top: 2px; }
  .bar > div { height: 100%; }
  .meta { font-size: 12px; color: var(--muted); line-height: 1.4; margin-top: 4px; }
  .say { font-size: 12px; color: #fef08a; margin-top: 5px; }
  .inv { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
  .tag { font-size: 11px; padding: 2px 6px; border-radius: 5px; background: #1c2822; border: 1px solid var(--border); }
  details { margin-top: 6px; font-size: 11px; color: var(--muted); }
  details summary { cursor: pointer; color: #9fc5b2; }
  .bottom { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; padding: 0 14px 16px; }
  @media (max-width: 960px) { .bottom { grid-template-columns: 1fr; } }
  .feed { max-height: 300px; overflow-y: auto; padding: 8px 12px; font-size: 12px; }
  .feed-row { padding: 5px 0; border-bottom: 1px solid #1f2b25; }
  .files { padding: 8px 12px; max-height: 300px; overflow-y: auto; font-size: 12px; }
  .file-row { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid #1f2b25; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
</style>
</head>
<body>
<header>
  <span class="brand">city_eval Live</span>
  <span id="stPill" class="pill">loading…</span>
  <span id="clockPill" class="pill">--</span>
  <span id="envPill" class="pill">--</span>
  <span id="actPill" class="pill">0 actions</span>
  <span id="costPill" class="pill">$0.0000</span>
  <span id="modelPill" class="pill">--</span>
  <span class="spacer"></span>
  <button id="togglePollBtn">Auto: ON</button>
  <button id="refreshBtn">Refresh</button>
</header>
<div id="banner"></div>

<main>
  <section class="card">
    <div class="card-head">
      <span id="mapTitle">World Map</span>
      <div class="map-tools">
        <button id="zoomOutBtn">-</button>
        <button id="zoomInBtn">+</button>
        <button id="fitBtn">Fit</button>
      </div>
    </div>
    <div id="mapWrap"><canvas id="mapCanvas"></canvas></div>
    <div class="legend">
      <span><i class="dot" style="background:#f59e0b"></i>Agent</span>
      <span><i class="dot" style="background:#d97706"></i>Shelter</span>
      <span><i class="dot" style="background:#ff6b35"></i>Campfire</span>
      <span><i class="dot" style="background:#94a3b8"></i>Windbreak/Marker</span>
      <span><i class="dot" style="background:#84cc16"></i>Crop</span>
      <span><i class="dot" style="background:#e879f9"></i>Ground item</span>
    </div>
  </section>

  <section class="card">
    <div class="card-head"><span>Agents</span><span id="aliveTxt" style="color:var(--muted);font-weight:400"></span></div>
    <div id="agentsBox" class="agents"><div class="meta">Waiting for first logged event…</div></div>
  </section>
</main>

<section class="bottom">
  <div class="card">
    <div class="card-head"><span>Recent Activity</span></div>
    <div id="feedBox" class="feed"></div>
  </div>
  <div class="card">
    <div class="card-head"><span>Run Files (Read-Only Downloads)</span></div>
    <div id="filesBox" class="files"></div>
  </div>
</section>

<script>
const canvas = document.getElementById('mapCanvas');
const ctx = canvas.getContext('2d');
let world = null, worldKey = '', state = null, selectedId = '';
let offCanvas = document.createElement('canvas');
let zoom = 18, camX = 0, camY = 0, dragging = false, dragX = 0, dragY = 0;
let autoPoll = true, timer = null, animFrame = null;
let depletedBushSet = new Set(), depletedResSet = new Set();
let hasFitted = false;
const particles = Array.from({length: 65}, () => ({x: Math.random(), y: Math.random(), s: 0.4 + Math.random() * 0.8}));
const TERRAIN_BASE = ['#1c4d73', '#2e7ba3', '#d4be84', '#588c4b', '#87a34d', '#b08f5d', '#767c82'];
const TERRAIN_ALT  = ['#174263', '#266d91', '#c7b075', '#4e7f42', '#7b9644', '#a18050', '#696f75'];

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function hash2(x, y) {
  let h = (x * 374761393 + y * 668265263) ^ 0x5bd1e995;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function fmtSize(b) {
  if (b < 1024) return b + ' B';
  if (b < 1024 * 1024) return (b / 1024).toFixed(1) + ' KB';
  return (b / (1024 * 1024)).toFixed(2) + ' MB';
}

function resizeCanvas() {
  const wrap = document.getElementById('mapWrap');
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(100, Math.floor(wrap.clientWidth * dpr));
  canvas.height = Math.max(100, Math.floor(wrap.clientHeight * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawMap();
}

function fitMap() {
  if (!world) return;
  const wrap = document.getElementById('mapWrap');
  const cw = wrap.clientWidth, ch = wrap.clientHeight;
  // Default to a readable 2.5D view zoomed into the action if agents exist, else full map.
  const ags = state?.agents || [];
  if (ags.length) {
    let minX = world.width, maxX = 0, minY = world.height, maxY = 0;
    for (const a of ags) {
      minX = Math.min(minX, a.x); maxX = Math.max(maxX, a.x);
      minY = Math.min(minY, a.y); maxY = Math.max(maxY, a.y);
    }
    const spanX = Math.max(18, (maxX - minX) + 14);
    const spanY = Math.max(14, (maxY - minY) + 12);
    zoom = Math.max(4, Math.min(36, Math.min(cw / spanX, ch / spanY)));
    const cx = (minX + maxX + 1) * 0.5, cy = (minY + maxY + 1) * 0.5;
    camX = cw * 0.5 - cx * zoom;
    camY = ch * 0.5 - cy * zoom;
  } else {
    zoom = Math.max(3, Math.min(32, Math.min(cw / world.width, ch / world.height) * 0.96));
    camX = (cw - world.width * zoom) / 2;
    camY = (ch - world.height * zoom) / 2;
  }
  drawMap();
}

function buildWorldOffscreen(w) {
  offCanvas.width = w.width;
  offCanvas.height = w.height;
  const octx = offCanvas.getContext('2d');
  const img = octx.createImageData(w.width, w.height);
  const rgb = w.palette.map(hex => [parseInt(hex.slice(1,3),16), parseInt(hex.slice(3,5),16), parseInt(hex.slice(5,7),16)]);
  for (let i = 0; i < w.tiles.length; i++) {
    const c = rgb[w.tiles[i]] || [79, 125, 71];
    const p = i * 4;
    img.data[p] = c[0]; img.data[p+1] = c[1]; img.data[p+2] = c[2]; img.data[p+3] = 255;
  }
  octx.putImageData(img, 0, 0);
}

function drawRoundedRect(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawFeatureSprite(f, px, py, s, tx, ty, tSec, depleted) {
  const cx = px + s * 0.5, cy = py + s * 0.5;
  const n = hash2(tx, ty);
  if (depleted && (f === 1 || f === 2 || f === 5 || f === 7 || f === 9)) {
    // Stump / rubble remnant
    ctx.fillStyle = '#5c4632';
    ctx.beginPath(); ctx.ellipse(cx, cy + s * 0.12, s * 0.2, s * 0.12, 0, 0, Math.PI * 2); ctx.fill();
    return;
  }
  if (f === 1) { // oak_tree
    ctx.fillStyle = 'rgba(0,0,0,0.22)';
    ctx.beginPath(); ctx.ellipse(cx + s * 0.06, py + s * 0.84, s * 0.34, s * 0.14, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#6b4728';
    ctx.fillRect(cx - s * 0.1, py + s * 0.45, s * 0.2, s * 0.38);
    ctx.fillStyle = '#265c29';
    ctx.beginPath(); ctx.arc(cx, py + s * 0.34, s * 0.38, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#387d39';
    ctx.beginPath(); ctx.arc(cx - s * 0.12, py + s * 0.27, s * 0.25, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#4f9c4b';
    ctx.beginPath(); ctx.arc(cx + s * 0.12, py + s * 0.22, s * 0.18, 0, Math.PI * 2); ctx.fill();
  } else if (f === 2) { // pine_tree
    ctx.fillStyle = 'rgba(0,0,0,0.22)';
    ctx.beginPath(); ctx.ellipse(cx + s * 0.06, py + s * 0.86, s * 0.28, s * 0.12, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#5a3a21';
    ctx.fillRect(cx - s * 0.08, py + s * 0.58, s * 0.16, s * 0.28);
    const layers = [[0.72, 0.42, '#1b4730'], [0.54, 0.35, '#245d3f'], [0.38, 0.26, '#2f7852']];
    for (const [base, hw, col] of layers) {
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(cx, py + s * (base - 0.34));
      ctx.lineTo(cx - s * hw, py + s * base);
      ctx.lineTo(cx + s * hw, py + s * base);
      ctx.closePath(); ctx.fill();
    }
  } else if (f === 3 || f === 4) { // bush / berry_bush
    ctx.fillStyle = 'rgba(0,0,0,0.18)';
    ctx.beginPath(); ctx.ellipse(cx, py + s * 0.72, s * 0.32, s * 0.12, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#2f6331';
    ctx.beginPath(); ctx.arc(cx - s * 0.12, py + s * 0.54, s * 0.22, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(cx + s * 0.14, py + s * 0.54, s * 0.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#3f7f3e';
    ctx.beginPath(); ctx.arc(cx, py + s * 0.44, s * 0.24, 0, Math.PI * 2); ctx.fill();
    if (f === 4 && !depleted) {
      ctx.fillStyle = '#ef4444';
      for (const [bx, by] of [[-0.12, 0.48], [0.1, 0.42], [0.02, 0.56], [-0.02, 0.35]]) {
        ctx.beginPath(); ctx.arc(cx + s * bx, py + s * by, Math.max(1.5, s * 0.065), 0, Math.PI * 2); ctx.fill();
      }
    }
  } else if (f === 5) { // boulder
    ctx.fillStyle = 'rgba(0,0,0,0.22)';
    ctx.beginPath(); ctx.ellipse(cx + s * 0.04, py + s * 0.76, s * 0.35, s * 0.12, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#6c7278';
    drawRoundedRect(cx - s * 0.32, py + s * 0.28, s * 0.64, s * 0.48, s * 0.16); ctx.fill();
    ctx.fillStyle = '#9aa1a8';
    drawRoundedRect(cx - s * 0.26, py + s * 0.26, s * 0.44, s * 0.26, s * 0.12); ctx.fill();
  } else if (f === 6) { // loose_stone
    ctx.fillStyle = '#8b9299';
    ctx.beginPath(); ctx.ellipse(cx - s * 0.1, cy + s * 0.08, s * 0.15, s * 0.1, 0.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#b4bbc2';
    ctx.beginPath(); ctx.ellipse(cx + s * 0.12, cy + s * 0.02, s * 0.11, s * 0.08, -0.3, 0, Math.PI * 2); ctx.fill();
  } else if (f === 7) { // fallen_log
    ctx.fillStyle = 'rgba(0,0,0,0.18)';
    ctx.fillRect(px + s * 0.14, cy + s * 0.08, s * 0.72, s * 0.14);
    ctx.fillStyle = '#6f4c2b';
    drawRoundedRect(px + s * 0.12, cy - s * 0.12, s * 0.76, s * 0.24, s * 0.09); ctx.fill();
    ctx.fillStyle = '#9e7246';
    ctx.beginPath(); ctx.ellipse(px + s * 0.84, cy, s * 0.08, s * 0.11, 0, 0, Math.PI * 2); ctx.fill();
  } else if (f === 8) { // thorn_bramble
    ctx.strokeStyle = '#4c3226'; ctx.lineWidth = Math.max(1.2, s * 0.08);
    ctx.beginPath(); ctx.moveTo(px + s * 0.2, py + s * 0.75); ctx.lineTo(px + s * 0.8, py + s * 0.25);
    ctx.moveTo(px + s * 0.2, py + s * 0.3); ctx.lineTo(px + s * 0.8, py + s * 0.72); ctx.stroke();
  } else if (f === 9) { // wildflowers
    const cols = ['#fde047', '#f472b6', '#e0f2fe', '#fb923c'];
    for (let i = 0; i < 3; i++) {
      const ox = (hash2(tx + i, ty) - 0.5) * s * 0.55;
      const oy = (hash2(tx, ty + i) - 0.5) * s * 0.45;
      ctx.fillStyle = cols[(Math.floor(n * 10) + i) % cols.length];
      ctx.beginPath(); ctx.arc(cx + ox, cy + oy, Math.max(1.4, s * 0.075), 0, Math.PI * 2); ctx.fill();
    }
  }
}

function drawStructure(st, px, py, s, tSec) {
  const cx = px + s * 0.5, cy = py + s * 0.5;
  if (st.kind === 'campfire') {
    const flick = 0.88 + 0.12 * Math.sin(tSec * 9.0 + st.x * 3);
    const gr = Math.max(18, s * 3.1 * flick);
    const g = ctx.createRadialGradient(cx, cy, 1, cx, cy, gr);
    g.addColorStop(0, 'rgba(255,160,60,0.52)');
    g.addColorStop(0.5, 'rgba(255,105,30,0.18)');
    g.addColorStop(1, 'rgba(255,90,20,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(cx, cy, gr, 0, Math.PI * 2); ctx.fill();
    // Crossed logs
    ctx.strokeStyle = '#5b3a22'; ctx.lineWidth = Math.max(2, s * 0.14);
    ctx.beginPath(); ctx.moveTo(cx - s * 0.28, cy + s * 0.22); ctx.lineTo(cx + s * 0.28, cy - s * 0.02);
    ctx.moveTo(cx + s * 0.28, cy + s * 0.22); ctx.lineTo(cx - s * 0.28, cy - s * 0.02); ctx.stroke();
    // Flame
    ctx.fillStyle = '#ff6b24';
    ctx.beginPath();
    ctx.moveTo(cx, cy - s * 0.34 * flick);
    ctx.quadraticCurveTo(cx + s * 0.24, cy + s * 0.05, cx, cy + s * 0.16);
    ctx.quadraticCurveTo(cx - s * 0.24, cy + s * 0.05, cx, cy - s * 0.34 * flick);
    ctx.fill();
    ctx.fillStyle = '#fde047';
    ctx.beginPath(); ctx.arc(cx, cy + s * 0.02, Math.max(2, s * 0.11 * flick), 0, Math.PI * 2); ctx.fill();
  } else if (st.kind === 'shelter') {
    ctx.fillStyle = 'rgba(0,0,0,0.28)';
    ctx.beginPath(); ctx.ellipse(cx + s * 0.06, py + s * 0.88, s * 0.45, s * 0.15, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#925e32';
    ctx.fillRect(px + s * 0.14, py + s * 0.42, s * 0.72, s * 0.42);
    ctx.fillStyle = '#2d1c10';
    ctx.fillRect(cx - s * 0.12, py + s * 0.56, s * 0.24, s * 0.28);
    // Pitched roof
    ctx.fillStyle = '#c88a43';
    ctx.beginPath();
    ctx.moveTo(cx, py + s * 0.06);
    ctx.lineTo(px + s * 0.96, py + s * 0.48);
    ctx.lineTo(px + s * 0.04, py + s * 0.48);
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#6f451c'; ctx.lineWidth = Math.max(1, s * 0.05); ctx.stroke();
  } else if (st.kind === 'windbreak') {
    ctx.fillStyle = '#8b6a45';
    ctx.fillRect(px + s * 0.1, py + s * 0.32, s * 0.8, s * 0.38);
    ctx.strokeStyle = '#583e23'; ctx.lineWidth = Math.max(1, s * 0.06);
    ctx.strokeRect(px + s * 0.1, py + s * 0.32, s * 0.8, s * 0.38);
  } else if (st.kind === 'cache_pit') {
    ctx.fillStyle = '#4c3829';
    ctx.beginPath(); ctx.ellipse(cx, cy + s * 0.08, s * 0.34, s * 0.22, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#a855f7';
    drawRoundedRect(cx - s * 0.14, cy - s * 0.1, s * 0.28, s * 0.2, 3); ctx.fill();
  } else { // marker
    ctx.fillStyle = '#6e4e2e';
    ctx.fillRect(cx - s * 0.05, py + s * 0.18, s * 0.1, s * 0.68);
    ctx.fillStyle = '#38bdf8';
    ctx.fillRect(cx, py + s * 0.18, s * 0.34, s * 0.2);
  }
}

function drawMap() {
  const wrap = document.getElementById('mapWrap');
  const cw = wrap.clientWidth, ch = wrap.clientHeight;
  const tSec = performance.now() / 1000;
  ctx.fillStyle = '#0c1210';
  ctx.fillRect(0, 0, cw, ch);
  if (!world) {
    ctx.fillStyle = '#8ea398'; ctx.font = '13px system-ui';
    ctx.fillText('Waiting for run_header in logs…', 18, 30);
    return;
  }

  const detailed = zoom >= 9 && Array.isArray(world.terrain) && Array.isArray(world.feature);
  if (!detailed) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offCanvas, camX, camY, world.width * zoom, world.height * zoom);
  } else {
    const x0 = Math.max(0, Math.floor(-camX / zoom) - 1);
    const y0 = Math.max(0, Math.floor(-camY / zoom) - 1);
    const x1 = Math.min(world.width - 1, Math.ceil((cw - camX) / zoom) + 1);
    const y1 = Math.min(world.height - 1, Math.ceil((ch - camY) / zoom) + 1);
    const s = zoom;
    // Pass 1: Terrain tiles with subtle texture & waves
    for (let ty = y0; ty <= y1; ty++) {
      for (let tx = x0; tx <= x1; tx++) {
        const idx = ty * world.width + tx;
        const ter = world.terrain[idx];
        const px = camX + tx * s, py = camY + ty * s;
        ctx.fillStyle = ((tx + ty) & 1) ? TERRAIN_BASE[ter] : TERRAIN_ALT[ter];
        ctx.fillRect(px, py, s + 0.5, s + 0.5);
        if (ter === 0 || ter === 1) {
          const wv = Math.sin(tSec * 2.2 + tx * 0.9 + ty * 0.6);
          if (wv > 0.35) {
            ctx.fillStyle = 'rgba(200,235,255,0.20)';
            ctx.fillRect(px + s * 0.16, py + s * (0.45 + 0.08 * wv), s * 0.45, Math.max(1.2, s * 0.07));
          }
        } else if (ter === 3 && hash2(tx, ty) > 0.72) {
          ctx.fillStyle = 'rgba(42,88,36,0.45)';
          ctx.fillRect(px + s * 0.25, py + s * 0.62, Math.max(1.2, s * 0.06), s * 0.16);
          ctx.fillRect(px + s * 0.62, py + s * 0.32, Math.max(1.2, s * 0.06), s * 0.14);
        }
      }
    }
    // Pass 2: Crisp 2.5D feature sprites
    for (let ty = y0; ty <= y1; ty++) {
      for (let tx = x0; tx <= x1; tx++) {
        const f = world.feature[ty * world.width + tx];
        if (!f) continue;
        const k = tx + ',' + ty;
        const depleted = depletedBushSet.has(k) || depletedResSet.has(k);
        drawFeatureSprite(f, camX + tx * s, camY + ty * s, s, tx, ty, tSec, depleted);
      }
    }
  }

  if (state) {
    // Crops
    for (const c of (state.crops || [])) {
      const px = camX + c.x * zoom, py = camY + c.y * zoom;
      ctx.fillStyle = '#5c4028';
      ctx.fillRect(px + zoom * 0.15, py + zoom * 0.55, Math.max(3, zoom * 0.7), Math.max(2, zoom * 0.25));
      ctx.fillStyle = c.ripe ? '#facc15' : '#84cc16';
      ctx.beginPath(); ctx.arc(px + zoom * 0.35, py + zoom * 0.45, Math.max(2, zoom * 0.16), 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(px + zoom * 0.65, py + zoom * 0.42, Math.max(2, zoom * 0.16), 0, Math.PI * 2); ctx.fill();
    }
    // Ground items
    for (const g of (state.ground_items || [])) {
      const px = camX + (g.x + 0.5) * zoom, py = camY + (g.y + 0.55) * zoom;
      ctx.fillStyle = 'rgba(0,0,0,0.28)';
      ctx.beginPath(); ctx.ellipse(px, py + zoom * 0.18, Math.max(3, zoom * 0.22), Math.max(1.5, zoom * 0.08), 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#e879f9';
      drawRoundedRect(px - Math.max(3, zoom * 0.18), py - Math.max(3, zoom * 0.18), Math.max(6, zoom * 0.36), Math.max(6, zoom * 0.32), 3);
      ctx.fill();
    }
    // Structures
    for (const st of (state.structures || [])) {
      drawStructure(st, camX + st.x * zoom, camY + st.y * zoom, zoom, tSec);
    }
    // Trails
    for (const a of (state.agents || [])) {
      if (!a.trail || a.trail.length < 2) continue;
      ctx.strokeStyle = a.color + '88';
      ctx.lineWidth = Math.max(1.8, Math.min(3.5, zoom * 0.16));
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.beginPath();
      a.trail.forEach(([tx, ty], i) => {
        const px = camX + (tx + 0.5) * zoom, py = camY + (ty + 0.55) * zoom;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    // Stylized 2.5D agents
    for (const a of (state.agents || [])) {
      const px = camX + (a.x + 0.5) * zoom, py = camY + (a.y + 0.5) * zoom;
      const r = Math.max(6, Math.min(16, zoom * 0.42));
      const bob = a.alive ? Math.sin(tSec * 3.5 + px * 0.05) * (r * 0.08) : 0;
      if (a.agent_id === selectedId) {
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.ellipse(px, py + r * 0.72, r * 1.15, r * 0.45, 0, 0, Math.PI * 2); ctx.stroke();
      }
      // Ground shadow
      ctx.fillStyle = 'rgba(0,0,0,0.34)';
      ctx.beginPath(); ctx.ellipse(px, py + r * 0.72, r * 0.72, r * 0.28, 0, 0, Math.PI * 2); ctx.fill();
      if (a.alive) {
        // Tunic body
        ctx.fillStyle = a.color;
        drawRoundedRect(px - r * 0.56, py - r * 0.08 + bob, r * 1.12, r * 0.78, r * 0.34);
        ctx.fill();
        ctx.strokeStyle = '#0f1714'; ctx.lineWidth = 1.4; ctx.stroke();
        // Head
        ctx.fillStyle = '#f5d0a9';
        ctx.beginPath(); ctx.arc(px, py - r * 0.34 + bob, r * 0.46, 0, Math.PI * 2); ctx.fill();
        ctx.stroke();
        // Eyes
        ctx.fillStyle = '#1f2937';
        ctx.beginPath(); ctx.arc(px - r * 0.14, py - r * 0.36 + bob, Math.max(1, r * 0.08), 0, Math.PI * 2);
        ctx.arc(px + r * 0.14, py - r * 0.36 + bob, Math.max(1, r * 0.08), 0, Math.PI * 2); ctx.fill();
      } else {
        ctx.fillStyle = '#64748b';
        ctx.beginPath(); ctx.arc(px, py, r * 0.65, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#0c1210'; ctx.lineWidth = 1.5; ctx.stroke();
      }
      // Name badge
      ctx.font = '600 11px system-ui';
      const lbl = a.name + (a.alive ? '' : ' (dead)');
      const nw = ctx.measureText(lbl).width + 10;
      ctx.fillStyle = 'rgba(12,18,16,0.78)';
      drawRoundedRect(px - nw / 2, py + r * 0.88, nw, 17, 5); ctx.fill();
      ctx.fillStyle = a.alive ? '#f8fafc' : '#94a3b8';
      ctx.fillText(lbl, px - nw / 2 + 5, py + r * 0.88 + 12.5);
      // Speech bubble
      if (a.say && a.alive) {
        const txt = a.say.length > 44 ? a.say.slice(0, 42) + '…' : a.say;
        ctx.font = '11px system-ui';
        const tw = ctx.measureText(txt).width + 12;
        const bx = px - tw / 2, by = py - r * 1.1 - 24;
        ctx.fillStyle = 'rgba(15,23,20,0.92)'; ctx.strokeStyle = a.color; ctx.lineWidth = 1.2;
        drawRoundedRect(bx, by, tw, 20, 7); ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#fef08a'; ctx.fillText(txt, bx + 6, by + 14);
      }
    }
    // Weather & day/night overlay
    const hr = Number(state.hour ?? 12);
    if (hr < 6 || hr >= 19.5) {
      ctx.fillStyle = 'rgba(12, 22, 54, 0.30)';
      ctx.fillRect(0, 0, cw, ch);
    } else if (hr < 7.5 || hr >= 17.5) {
      ctx.fillStyle = 'rgba(135, 68, 22, 0.14)';
      ctx.fillRect(0, 0, cw, ch);
    }
    const wthr = String(state.weather || '').toLowerCase();
    if (wthr === 'rain' || wthr === 'storm') {
      ctx.strokeStyle = 'rgba(180,220,255,0.35)'; ctx.lineWidth = 1.2;
      for (const p of particles) {
        const rx = ((p.x * cw + tSec * 140 * p.s) % cw);
        const ry = ((p.y * ch + tSec * 420 * p.s) % ch);
        ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx - 4, ry + 11); ctx.stroke();
      }
    } else if (wthr === 'snow') {
      ctx.fillStyle = 'rgba(240,248,255,0.65)';
      for (const p of particles) {
        const sx = ((p.x * cw + Math.sin(tSec + p.y * 8) * 18) % cw);
        const sy = ((p.y * ch + tSec * 45 * p.s) % ch);
        ctx.beginPath(); ctx.arc(sx, sy, 2 * p.s, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
}

function tickAnim() {
  drawMap();
  animFrame = requestAnimationFrame(tickAnim);
}

function bar(label, val, color) {
  const pct = Math.max(0, Math.min(100, Number(val || 0)));
  return `<div><div class="bar-lbl"><span>${label}</span><span>${pct.toFixed(0)}</span></div><div class="bar"><div style="width:${pct}%;background:${color}"></div></div></div>`;
}

function renderState(s) {
  state = s;
  depletedBushSet = new Set((s.depleted_bushes || []).map(([x, y]) => x + ',' + y));
  depletedResSet = new Set((s.depleted_resources || []).map(([x, y]) => x + ',' + y));
  const hb = s.heartbeat || {};
  const status = hb.status || s.footer_status || (s.events_in_file ? 'running' : 'starting');
  const stPill = document.getElementById('stPill');
  stPill.textContent = status;
  stPill.className = 'pill ' + (status === 'running' ? 'running' : status === 'paused_retry' ? 'paused_retry' : status === 'error' ? 'error' : '');

  document.getElementById('clockPill').textContent = hb.world_clock || s.world_clock || '--';
  const tempTxt = (s.temperature_c !== null && s.temperature_c !== undefined) ? ` ${Number(s.temperature_c).toFixed(1)}°C` : '';
  document.getElementById('envPill').textContent = ((hb.season || s.season || '-') + '/' + (hb.weather || s.weather || '-') + tempTxt);
  document.getElementById('actPill').textContent = `${hb.actions_done ?? s.events_in_file ?? 0} actions` + (hb.actions_per_hour ? ` (${hb.actions_per_hour}/h)` : '');
  document.getElementById('costPill').textContent = '$' + Number(hb.est_cost_usd || 0).toFixed(4);
  document.getElementById('modelPill').textContent = hb.model || s.model_header || '--';

  const banner = document.getElementById('banner');
  if (hb.last_error || status === 'paused_retry' || status === 'error') {
    banner.style.display = 'block';
    banner.textContent = `[${status}] ${hb.last_error || 'Simulation paused waiting for API retry.'}`;
  } else {
    banner.style.display = 'none';
  }

  document.getElementById('mapTitle').textContent = `World Map ${s.scenario ? '(' + s.scenario + ')' : ''} — ${s.log_file || 'no log yet'}`;
  const agents = s.agents || [];
  const aliveCount = agents.filter(a => a.alive).length;
  document.getElementById('aliveTxt').textContent = hb.alive || (agents.length ? `${aliveCount}/${agents.length} alive` : '');

  if (agents.length) {
    document.getElementById('agentsBox').innerHTML = agents.map(a => {
      const invEntries = Object.entries(a.inventory || {}).filter(([,v]) => v > 0);
      const invHtml = invEntries.length ? invEntries.map(([k,v]) => `<span class="tag">${esc(k)}: ${v}</span>`).join('') : '<span class="tag">empty</span>';
      return `<div class="agent ${a.agent_id === selectedId ? 'selected' : ''}" onclick="focusAgent('${esc(a.agent_id)}')">
        <div class="agent-top">
          <span><i class="dot" style="background:${a.color};border-radius:50%"></i><strong>${esc(a.name)}</strong> <span style="color:var(--muted)">g${a.generation} (${a.x},${a.y})</span></span>
          <span style="color:${a.alive ? 'var(--ok)' : 'var(--err)'}">${a.alive ? 'alive' : 'dead'}</span>
        </div>
        <div class="bars">
          ${bar('HP', a.health, '#ef4444')}${bar('Food', a.food, '#f59e0b')}
          ${bar('Water', a.water, '#38bdf8')}${bar('Energy', a.energy, '#4ade80')}
        </div>
        <div class="meta"><strong>${esc(a.action || 'waiting')}</strong> → ${esc(a.outcome || '')}</div>
        ${a.plan ? `<div class="meta"><strong>plan:</strong> ${esc(a.plan)}</div>` : ''}
        ${a.say ? `<div class="say">"${esc(a.say)}"</div>` : ''}
        <div class="inv">${invHtml}</div>
        <details><summary>Private thought / memory</summary>
          ${a.reasoning ? `<div class="meta"><strong>reasoning:</strong> ${esc(a.reasoning)}</div>` : ''}
          ${a.social_notes ? `<div class="meta"><strong>social:</strong> ${esc(a.social_notes)}</div>` : ''}
          ${a.memory ? `<div class="meta"><strong>memory:</strong> ${esc(a.memory)}</div>` : ''}
        </details>
      </div>`;
    }).join('');
  }

  document.getElementById('feedBox').innerHTML = (s.feed || []).map(f =>
    `<div class="feed-row"><span style="color:var(--muted)">[${esc(f.clock)}]</span> <strong>${esc(f.name)}</strong> ${esc(f.action)} → <span style="color:${f.success ? 'var(--ok)' : 'var(--err)'}">${esc(f.outcome)}</span>${f.say ? ` <span style="color:#fef08a">"${esc(f.say)}"</span>` : ''}</div>`
  ).join('') || '<div class="meta">No events yet.</div>';

  document.getElementById('filesBox').innerHTML = (s.files || []).map(f =>
    `<div class="file-row"><a href="/api/files/${encodeURIComponent(f.name)}" download>${esc(f.name)}</a><span style="color:var(--muted)">${fmtSize(f.size_bytes)}</span></div>`
  ).join('') || '<div class="meta">No files yet.</div>';

  drawMap();
}

window.focusAgent = function(aid) {
  selectedId = aid;
  const a = (state?.agents || []).find(x => x.agent_id === aid);
  if (a && world) {
    const wrap = document.getElementById('mapWrap');
    camX = wrap.clientWidth / 2 - (a.x + 0.5) * zoom;
    camY = wrap.clientHeight / 2 - (a.y + 0.5) * zoom;
  }
  drawMap();
};

async function loadAll() {
  try {
    const res = await fetch('/api/state', {cache: 'no-store'});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const s = await res.json();
    if (s.world_key && s.world_key !== worldKey) {
      const wres = await fetch('/api/world', {cache: 'no-store'});
      if (wres.ok) {
        world = await wres.json();
        worldKey = s.world_key;
        buildWorldOffscreen(world);
        fitMap();
      }
    }
    renderState(s);
    if (world && !hasFitted && (s.agents || []).length) {
      hasFitted = true;
      fitMap();
    }
  } catch (e) {
    document.getElementById('stPill').textContent = 'offline';
    document.getElementById('stPill').className = 'pill error';
  }
}

document.getElementById('zoomInBtn').onclick = () => { zoom = Math.min(48, zoom * 1.25); drawMap(); };
document.getElementById('zoomOutBtn').onclick = () => { zoom = Math.max(2, zoom / 1.25); drawMap(); };
document.getElementById('fitBtn').onclick = fitMap;
document.getElementById('refreshBtn').onclick = loadAll;
document.getElementById('togglePollBtn').onclick = (e) => {
  autoPoll = !autoPoll;
  e.target.textContent = 'Auto: ' + (autoPoll ? 'ON' : 'OFF');
};
canvas.addEventListener('pointerdown', e => { dragging = true; dragX = e.clientX; dragY = e.clientY; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', e => { if (!dragging) return; camX += e.clientX - dragX; camY += e.clientY - dragY; dragX = e.clientX; dragY = e.clientY; drawMap(); });
canvas.addEventListener('pointerup', () => dragging = false);
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const next = Math.max(2, Math.min(48, zoom * (e.deltaY < 0 ? 1.15 : 0.87)));
  camX = mx - ((mx - camX) / zoom) * next;
  camY = my - ((my - camY) / zoom) * next;
  zoom = next; drawMap();
}, {passive: false});
window.addEventListener('resize', resizeCanvas);
resizeCanvas();
loadAll();
tickAnim();
timer = setInterval(() => { if (autoPoll) loadAll(); }, 3000);
</script>
</body>
</html>
"""


def create_dashboard_server(
    *,
    runs_dir: Path,
    status_file: Path | None = None,
    host: str = "0.0.0.0",
    port: int = 8080,
    auth_token: str = "",
) -> ThreadingHTTPServer:
    store = DashboardStateStore(runs_dir, status_file=status_file)
    token_clean = auth_token.strip()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _extract_token(self, query: dict[str, list[str]]) -> str:
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            hdr = self.headers.get("X-Dashboard-Token", "").strip()
            if hdr:
                return hdr
            qtok = (query.get("token") or [""])[0].strip()
            if qtok:
                return qtok
            raw_cookie = self.headers.get("Cookie", "")
            if raw_cookie:
                jar = SimpleCookie()
                try:
                    jar.load(raw_cookie)
                    if "city_eval_token" in jar:
                        return jar["city_eval_token"].value
                except Exception:
                    pass
            return ""

        def _check_auth(self, query: dict[str, list[str]]) -> tuple[bool, bool]:
            if not token_clean:
                return True, False
            provided = self._extract_token(query)
            ok = bool(provided) and hmac.compare_digest(provided, token_clean)
            set_cookie = ok and bool((query.get("token") or [""])[0].strip())
            return ok, set_cookie

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            ok, set_cookie = self._check_auth(query)
            if not ok:
                self._send_json({"error": "Unauthorized. Pass ?token=... or Authorization: Bearer <token>."}, HTTPStatus.UNAUTHORIZED)
                return

            path = parsed.path
            if path == "/" or path == "/index.html":
                body = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                if set_cookie:
                    self.send_header("Set-Cookie", f"city_eval_token={token_clean}; HttpOnly; SameSite=Lax; Path=/")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/healthz":
                self._send_json({"ok": True})
                return

            if path == "/api/state":
                self._send_json(store.get_state())
                return

            if path == "/api/world":
                w = store.get_world()
                if w is None:
                    self._send_json({"error": "No world header found yet."}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(w)
                return

            if path.startswith("/api/files/"):
                name = urllib.parse.unquote(path[len("/api/files/") :])
                if not name or "/" in name or "\\" in name or Path(name).name != name:
                    self._send_json({"error": "Invalid filename."}, HTTPStatus.BAD_REQUEST)
                    return
                target = (runs_dir / name).resolve()
                base = runs_dir.resolve()
                if target.parent != base or not target.is_file() or target.suffix.lower() not in _ALLOWED_DOWNLOAD_SUFFIXES:
                    self._send_json({"error": "File not found."}, HTTPStatus.NOT_FOUND)
                    return
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                size = target.stat().st_size
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with target.open("rb") as fp:
                    while True:
                        chunk = fp.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_dashboard(
    *,
    runs_dir: Path,
    status_file: Path | None = None,
    host: str = "0.0.0.0",
    port: int = 8080,
    auth_token: str = "",
) -> None:
    server = create_dashboard_server(
        runs_dir=runs_dir,
        status_file=status_file,
        host=host,
        port=port,
        auth_token=auth_token,
    )
    print(f"city_eval live dashboard listening on http://{host}:{port} (runs_dir={runs_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()
