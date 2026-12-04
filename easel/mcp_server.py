#!/usr/bin/env python3
"""easel MCP server (stdio): the AI painting studio as typed MCP tools (ops, look, check, export, history).

Run with the MCP SDK venv that anim-toolkit already uses (official MCP Python SDK):
  <TOOLS_DIR>/anim/mcp/.venv/bin/python <TOOLS_DIR>/easel/mcp_server.py
Registration is NOT applied by this repo (Mitch approves it). The CLI itself runs under the shared venv
(_tools/.venv: numpy, scipy, shapely, skimage, Pillow, psd-tools); override with EASEL_PYTHON.

Every tool runs `easel.py` as a subprocess with an argument LIST (never a shell string), stdin closed, a timeout, and
the working directory inside the Games folder; the CLI's JSON verdict (result, problems, next_actions, png paths...) is
returned unchanged up to a size limit: beyond RESULT_LIMIT characters schema.compact keeps every FAIL and the first of each
code, shrinks the largest other fields, and writes the whole verdict to `full_result`. If the CLI printed no JSON, the tool
returns {"result": "ERROR", ...}.

GUARDRAILS (do not remove)
- Paths: every path argument (doc, out, ref, bible) AND every path inside an op ("path", "from_bible") must resolve
  inside GAMES_ROOT (symlinks resolved); a path may not start with "-".
- Secrets: api.env, *.env, *.p8, play-service-account*.json, *.jks, *.keystore, keystore.properties are refused
  anywhere in the arguments or the op JSON, and this server never reads them.
- No paid calls exist in easel (Claude draws; nothing generates images), so there is no budget to guard.
"""
from __future__ import annotations

import asyncio, json, os, re, sys, tempfile
from typing import Any, Literal, Optional

from mcp.server.mcpserver import MCPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import schema as SC  # noqa: E402   schema.py imports only the standard library until a tool asks it for the index
TOOLS = os.path.dirname(HERE)
GAMES_ROOT = os.path.realpath(os.environ.get("EASEL_GAMES_ROOT", os.path.dirname(TOOLS)))
EASEL = os.path.join(HERE, "easel.py")
CLI_PY = os.environ.get("EASEL_PYTHON") or os.path.join(TOOLS, ".venv", "bin", "python")
MAX_TIMEOUT = 1800
RESULT_LIMIT = 24000       # characters of a tool result returned inline (compact results, spec section 38)
SELFTEST_TIMEOUT = 1800    # the full selftest runs every tests/test_*.py: about 15 minutes
SECRET_RE = re.compile(r"(^api\.env$|\.env$|^\.env|\.p8$|^play-service-account.*\.json$|\.jks$|\.keystore$|"
                       r"^keystore\.properties$)", re.I)
PATH_KEYS = ("path", "from_bible", "bible", "ref")


class Refused(Exception):
    pass


def _inside(p: str) -> bool:
    return p == GAMES_ROOT or p.startswith(GAMES_ROOT + os.sep)


def _check_secret(p: str):
    for part in str(p).replace("\\", "/").split("/"):
        if part and SECRET_RE.search(part):
            raise Refused(f"refusing {p!r}: key/secret files are never passed to tools")


def _workdir(game: Optional[str]) -> str:
    if not game:
        return GAMES_ROOT
    d = os.path.realpath(game if os.path.isabs(game) else os.path.join(GAMES_ROOT, game))
    if not _inside(d):
        raise Refused(f"game folder {game!r} is outside {GAMES_ROOT}")
    if not os.path.isdir(d):
        raise Refused(f"game folder {game!r} does not exist")
    return d


def _path(p: Optional[str], cwd: str, what: str) -> Optional[str]:
    if p is None or p == "":
        return None
    if str(p).startswith("-"):
        raise Refused(f"{what} {p!r} starts with '-' (looks like a flag, not a path)")
    _check_secret(p)
    full = os.path.realpath(p if os.path.isabs(p) else os.path.join(cwd, p))
    if not _inside(full):
        raise Refused(f"{what} {p!r} resolves to {full}, outside {GAMES_ROOT}")
    _check_secret(full)
    return full


def _scan_op(o: Any, cwd: str):
    """refuse secrets anywhere in an op; confine file paths inside an op to Games (relative = Games root, like the CLI)"""
    if isinstance(o, dict):
        for k, v in o.items():
            if k in PATH_KEYS and isinstance(v, str):
                _path(v, GAMES_ROOT, f"op field {k}")
            _scan_op(v, cwd)
    elif isinstance(o, list):
        for v in o:
            _scan_op(v, cwd)
    elif isinstance(o, str):
        if len(o) < 300 and ("/" in o or "." in o):
            _check_secret(o)


def _env() -> dict[str, str]:
    env = dict(os.environ)
    path = env.get("PATH", "")
    for extra in ("/opt/homebrew/bin", "/usr/local/bin"):
        if extra not in path.split(":"):
            path = f"{path}:{extra}" if path else extra
    env["PATH"] = path; env["PYTHONUNBUFFERED"] = "1"
    return env


def _err(problems, next_actions, **extra) -> dict[str, Any]:
    return {"result": "ERROR", "problems": problems, "next_actions": next_actions, **extra}


async def _run(args: list[str], cwd: str, timeout: float = 600) -> dict[str, Any]:
    timeout = max(5.0, min(float(timeout), MAX_TIMEOUT))
    argv = [CLI_PY, EASEL, *[str(a) for a in args]]
    try:
        proc = await asyncio.create_subprocess_exec(*argv, cwd=cwd, env=_env(), stdin=asyncio.subprocess.DEVNULL,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except OSError as e:
        return _err([f"could not start {argv[0]}: {e}"], ["call easel_doctor", "set EASEL_PYTHON to the shared venv python"])
    try:
        out, errb = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill(); await proc.wait()
        return _err([f"easel {args[0]} timed out after {timeout:.0f}s"], ["rerun with a larger timeout_s; the op log is append-only, nothing is half-written"])
    text = out.decode("utf-8", "replace").strip()
    try:
        data = json.loads(text) if text else None
    except ValueError:
        i = text.find("{"); data = None
        if i >= 0:
            try: data = json.loads(text[i:])
            except ValueError: data = None
    if isinstance(data, dict):
        return SC.compact(data, RESULT_LIMIT)
    return _err([f"easel {args[0]} exited {proc.returncode} without a JSON object"], ["read stderr_tail"],
                exit_code=proc.returncode, stdout_tail=text[-1200:], stderr_tail=errb.decode("utf-8", "replace")[-1200:])


async def _guarded(fn):
    try:
        return await fn()
    except Refused as e:
        return {"result": "REFUSED", "problems": [str(e)],
                "next_actions": [f"use paths inside {GAMES_ROOT} (relative to the `game` folder), never key files"]}


INSTRUCTIONS = (
    "Use easel for objects, weapons, props and retouching. Since 2026-11-09 it is not the route for character art: read _tools/ART_PROCESS.md. "
    "easel: a painting studio for an AI. A document (NAME.easel folder) is a deterministic op log. Ask easel_find first "
    "('how do I change a neckline'): it searches every op, recipe, check, command, gesture and view and returns a runnable example; "
    "easel_schema gives an op's typed parameters, easel_validate checks ops without committing. Edit with easel_op / "
    "easel_batch (atomic; call easel_docs topic='ops' for the vocabulary, 'gestures' for stroke intents), change existing work with easel_update "
    "(easel_preview / dry_run show the effect first), query the scene with easel_query, SEE with easel_look "
    "(returns PNG paths: Read them), get graded by easel_check, fix problems (each has where/fix and often an `at` point), "
    "then easel_export (png/svg/psd/strokes/frames; frames can run onion.py). Pass `game` = a game folder (paths relative "
    "to it). Always Read the PNGs yourself before anyone else sees the art.")
mcp = MCPServer("easel", instructions=INSTRUCTIONS, version="1.0.0")
GAME_DOC = "Game folder inside Games (e.g. 'Grimwood Manors'); paths are relative to it. Empty = Games root."


@mcp.tool()
async def easel_new(doc: str, w: float, h: float, game: str = "", ppu: float = 2.0, seed: int = 1, note: str = "") -> dict[str, Any]:
    """Create a document folder DOC.easel (canvas w x h drawing units, ppu raster pixels per unit)."""
    async def go():
        cwd = _workdir(game)
        a = ["new", _path(doc, cwd, "doc"), "--w", str(w), "--h", str(h), "--ppu", str(ppu), "--seed", str(seed)]
        return await _run(a + (["--note", note] if note else []), cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_op(doc: str, op: dict[str, Any], game: str = "", preview: bool = True, timeout_s: int = 600) -> dict[str, Any]:
    """Apply ONE op (e.g. {"op": "stroke", "layer": "ink", "gesture": {"g": "arc", ...}}) -> {result, op_id, info,
    problems[{code, where, detail, fix}], next_actions, preview_png}. Bad ops are not written (result FAIL, exit 2)."""
    async def go():
        cwd = _workdir(game); _scan_op(op, cwd)
        a = ["op", _path(doc, cwd, "doc"), json.dumps(op)]
        return await _run(a + ([] if preview else ["--no-preview"]), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_batch(doc: str, ops: list[dict[str, Any]], game: str = "", preview: bool = True, timeout_s: int = 900) -> dict[str, Any]:
    """Apply many ops in order (one replay), atomically: a bad op leaves the log exactly as it was. Each op is validated before
    anything is logged (see easel_validate); problems name the op, entity and parameter and carry that op's documentation."""
    async def go():
        cwd = _workdir(game); _scan_op(ops, cwd)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for o in ops: f.write(json.dumps(o) + "\n")
            tmp = f.name
        try:
            return await _run(["batch", _path(doc, cwd, "doc"), tmp] + ([] if preview else ["--no-preview"]), cwd, timeout_s)
        finally:
            os.unlink(tmp)
    return await _guarded(go)


@mcp.tool()
async def easel_history(doc: str, action: Literal["log", "layers", "undo", "redo", "branch", "checkout", "replay", "drop"],
                        game: str = "", target: Optional[str] = None, name: Optional[str] = None,
                        from_op: Optional[str] = None, fresh: bool = False) -> dict[str, Any]:
    """History and state: log (ops on the branch), layers (layer/item/region table), undo [target] (default last op),
    redo target, branch name [from_op], checkout name, replay [fresh] (canvas hash = determinism check), drop target
    (remove an earlier op; later ops replay on top; old tip kept as a backup branch)."""
    async def go():
        cwd = _workdir(game); d = _path(doc, cwd, "doc"); a = [action, d]
        if action in ("undo",) and target: a.append(target)
        elif action in ("redo", "drop"):
            if not target: raise Refused(f"{action} needs target")
            a.append(target)
        elif action in ("branch", "checkout"):
            if not name: raise Refused(f"{action} needs name")
            a.append(name)
            if action == "branch" and from_op: a += ["--from", from_op]
        elif action == "replay":
            if target: a += ["--to", target]
            if fresh: a.append("--fresh")
        for x in (target, name, from_op):
            if x and str(x).startswith("-"): raise Refused("refs may not start with '-'")
        return await _run(a, cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_amend(doc: str, target: str, game: str = "", op: Optional[dict[str, Any]] = None, merge: bool = True,
                      insert_before: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """Rewrite history: replace op `target` (id/label) with `op` (merge=True deep-merges into the old op), or insert ops
    before it. Every later op is re-applied on top; the old tip stays as branch '<branch>@<target>'."""
    async def go():
        cwd = _workdir(game); d = _path(doc, cwd, "doc")
        if str(target).startswith("-"): raise Refused("target may not start with '-'")
        if insert_before:
            _scan_op(insert_before, cwd)
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
                for o in insert_before: f.write(json.dumps(o) + "\n")
                tmp = f.name
            try: return await _run(["insert", d, target, tmp], cwd)
            finally: os.unlink(tmp)
        if op is None: raise Refused("give op (to amend) or insert_before")
        _scan_op(op, cwd)
        return await _run(["amend", d, target, json.dumps(op)] + (["--merge"] if merge else []), cwd)
    return await _guarded(go)


View = Literal["full", "crop", "value", "silhouette", "flip", "squint", "weights", "palette", "focal", "diff", "onion", "layers", "sheet", "turnaround", "masses", "rhythm", "weight",
               "construction", "composition", "inspect", "crops", "ids", "actual", "contour", "fill", "lighting", "alpha", "change", "why", "cross"]


@mcp.tool()
async def easel_look(doc: str, view: View = "sheet", game: str = "", crop: Optional[list[float]] = None, zoom: Optional[float] = None,
                     frame: Optional[int] = None, target_px: int = 96, bg: Optional[str] = None, vs: Optional[str] = None,
                     guides: bool = False, out: Optional[str] = None) -> dict[str, Any]:
    """The AI's eyes: render a PNG view and return its path + numbers. Read the PNG. sheet = full, flipped, value,
    3 value groups, silhouette + at game size, squint in one image. crop = [x, y, w, h] drawing units. bg = room colour
    (#hex) to judge against. vs = op id / HEAD~1 / branch for view=diff. frame for timelines (view=onion)."""
    async def go():
        cwd = _workdir(game); a = ["look", _path(doc, cwd, "doc"), view, "--target-px", str(target_px)]
        if crop: a += ["--crop", ",".join(str(float(v)) for v in crop)]
        if zoom: a += ["--zoom", str(zoom)]
        if frame is not None: a += ["--frame", str(int(frame))]
        if bg:
            if not re.fullmatch(r"#[0-9a-fA-F]{3,6}", bg): raise Refused("bg must be #hex")
            a += ["--bg", bg]
        if vs:
            if vs.startswith("-"): raise Refused("vs may not start with '-'")
            a += ["--vs", vs]
        if guides: a.append("--guides")
        o = _path(out, cwd, "out")
        if o: a += ["--out", o]
        return await _run(a, cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_check(doc: str, game: str = "", ref: Optional[str] = None, bible: Optional[str] = None, target_px: int = 96,
                      room: Optional[str] = None, focal: Optional[list[float]] = None, ignore: Optional[list[str]] = None,
                      frame: Optional[int] = None) -> dict[str, Any]:
    """Grade the drawing: pen lint (line hierarchy, near-misses, tangents, palette, compatibility), fill leftovers,
    value range/grouping, focal point (focal=[x,y] = intended), silhouette readability at target_px, silhouette contrast
    against the room colour (whole and per part), critique vs a reference PNG, bible palette coverage."""
    async def go():
        cwd = _workdir(game); a = ["check", _path(doc, cwd, "doc"), "--target-px", str(target_px)]
        for flag, v, what in (("--ref", ref, "ref"), ("--bible", bible, "bible")):
            p = _path(v, cwd, what)
            if p: a += [flag, p]
        if room:
            if not re.fullmatch(r"#[0-9a-fA-F]{3,6}", room): raise Refused("room must be #hex")
            a += ["--room", room]
        if focal: a += ["--focal", ",".join(str(float(v)) for v in focal[:2])]
        if ignore: a += ["--ignore", ",".join(re.sub(r"[^A-Z_]", "", i.upper()) for i in ignore)]
        if frame is not None: a += ["--frame", str(int(frame))]
        return await _run(a, cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_export(doc: str, format: Literal["png", "tiff", "jpeg", "pdf", "svg", "psd", "strokes", "frames", "ops", "sizes", "edges"], out: str, game: str = "",
                       scale: float = 1.0, frame: Optional[int] = None, vector_only: bool = False, onion: bool = False,
                       layers: Optional[list[str]] = None, frame_format: Literal["svg", "png"] = "svg",
                       name: Optional[str] = None, timeout_s: int = 900) -> dict[str, Any]:
    """Export: png (any scale), svg (layered; vector_only = pen/Illustrator/onion-clean paths, linted), psd (layers,
    blend modes, clipping; verified with psd-tools), strokes (toonz-compatible strokes.json), frames (timeline -> DIR of
    SVG/PNG + xsheet.json; onion=True runs anim/onion.py and returns its verdict)."""
    async def go():
        cwd = _workdir(game)
        a = ["export", _path(doc, cwd, "doc"), format, "--out", _path(out, cwd, "out"), "--scale", str(scale),
             "--frame-format", frame_format]
        if frame is not None: a += ["--frame", str(int(frame))]
        if vector_only: a.append("--vector-only")
        if onion: a.append("--onion")
        if layers:
            if any(l.startswith("-") or "," in l for l in layers): raise Refused("bad layer name")
            a += ["--layers", ",".join(layers)]
        if name:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name): raise Refused("name must be [A-Za-z0-9_.-]")
            a += ["--name", name]
        return await _run(a, cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_docs(topic: Literal["ops", "gestures", "brushes"] = "ops") -> dict[str, Any]:
    """The op vocabulary (ops), stroke gestures (gestures) or brush presets (brushes: pen vector presets + raster)."""
    if topic == "brushes":
        return await _run(["brushes"], GAMES_ROOT)
    proc = await asyncio.create_subprocess_exec(CLI_PY, EASEL, topic, cwd=GAMES_ROOT, env=_env(), stdin=asyncio.subprocess.DEVNULL,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, _ = await asyncio.wait_for(proc.communicate(), 60)
    return {"result": "PASS", "topic": topic, "text": out.decode("utf-8", "replace"), "problems": [], "next_actions": []}


@mcp.tool()
async def easel_doctor(selftest: bool = False, timeout_s: int = 600) -> dict[str, Any]:
    """Health: the CLI interpreter + deps (numpy, scipy, shapely, skimage, Pillow, psd-tools), resvg, pen, onion.
    selftest=True also runs the full easel selftest (every tests/test_*.py, planted bad drawings must FAIL; about 15 minutes, free)."""
    r = await _run(["doctor"], GAMES_ROOT, timeout_s)
    r["server"] = {"games_root": GAMES_ROOT, "cli_python": CLI_PY, "server_python": sys.executable}
    if selftest:
        r["selftest"] = {k: v for k, v in (await _run(["selftest"], GAMES_ROOT, max(timeout_s, SELFTEST_TIMEOUT))).items() if k != "cases"}
    return r


def _ref(v: Optional[str], what: str) -> Optional[str]:
    """an id, label or branch passed to the CLI: never a flag"""
    if v is None or v == "": return None
    if str(v).startswith("-"): raise Refused(f"{what} may not start with '-'")
    return str(v)


def _ops_file(ops: list[dict[str, Any]]) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for o in ops: f.write(json.dumps(o) + "\n")
        return f.name


def _opt_flags(a: list[str], **flags) -> list[str]:
    """--name value for each value that is set; True adds a bare flag"""
    for k, v in flags.items():
        if v in (None, "", False): continue
        flag = "--" + k.replace("_", "-")
        a += [flag] if v is True else [flag, str(v)]
    return a


@mcp.tool()
async def easel_find(query: str, kind: Optional[Literal["op", "recipe", "check", "command", "gesture", "view"]] = None, n: int = 5, run: bool = False) -> dict[str, Any]:
    """Search what easel can do, in words ('how do I change a neckline', 'which op draws hair'): every op, recipe, check, command,
    gesture and view, generated from the source, so it cannot be out of date. Each hit has its example; run=True runs each example
    on a throwaway document. When the question is about changing something, `how_to_change` gives the update call."""
    if query.startswith("-"): return _err(["query may not start with '-'"], [])
    a = _opt_flags(["find", query], kind=kind, n=n if n != 5 else None, run=run)
    return await _run(a, GAMES_ROOT, 120)


@mcp.tool()
async def easel_schema(op: Optional[str] = None) -> dict[str, Any]:
    """The typed schema of one op (parameters, types, required keys, documented values, evidence, example); no op lists them all."""
    return await _run(["schema", op] if op and not op.startswith("-") else ["schema", "--list"], GAMES_ROOT, 60)


@mcp.tool()
async def easel_example(name: str, run: bool = False) -> dict[str, Any]:
    """A small runnable example of an op, recipe, gesture or command; run=True really runs it on a throwaway document."""
    if name.startswith("-"): return _err(["name may not start with '-'"], [])
    return await _run(["example", name] + (["--run"] if run else []), GAMES_ROOT, 180)


@mcp.tool()
async def easel_validate(ops: list[dict[str, Any]], doc: Optional[str] = None, game: str = "", strict: bool = False) -> dict[str, Any]:
    """Check ops WITHOUT committing: unknown ops, missing required keys, values that cannot convert (FAIL); misspelt or unknown
    keys, wrong types, values outside a documented set, raw polygons bypassing a recipe (WARN). doc also dry-runs them on that document."""
    async def go():
        cwd = _workdir(game); _scan_op(ops, cwd); tmp = _ops_file(ops)
        a = ["validate", tmp]
        if doc: a += ["--doc", _path(doc, cwd, "doc")]
        if strict: a.append("--strict")
        try: return await _run(a, cwd, 300)
        finally: os.unlink(tmp)
    return await _guarded(go)


@mcp.tool()
async def easel_update(doc: str, target: str, set: dict[str, Any], game: str = "", dry_run: bool = False, force: bool = False, timeout_s: int = 900) -> dict[str, Any]:
    """The propagating edit: change an item or op and re-run only what depends on it, verified, on a temporary branch; on any failure the
    document stays exactly as it was. dry_run reports the impact and writes nothing. Example: target 'dress1', set {'neckline': {'depth': 0.6}}."""
    async def go():
        cwd = _workdir(game); _scan_op(set, cwd); _ref(target, "target")
        a = ["update", _path(doc, cwd, "doc"), target, json.dumps(set)]
        return await _run(a + (["--dry-run"] if dry_run else []) + (["--force"] if force else []), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_preview(doc: str, ops: list[dict[str, Any]], game: str = "", timeout_s: int = 600) -> dict[str, Any]:
    """Dry run of ops or one update: exactly what would change, written nowhere."""
    async def go():
        cwd = _workdir(game); _scan_op(ops, cwd); tmp = _ops_file(ops)
        try: return await _run(["preview", _path(doc, cwd, "doc"), tmp], cwd, timeout_s)
        finally: os.unlink(tmp)
    return await _guarded(go)


@mcp.tool()
async def easel_semantic(doc: str, command: Optional[dict[str, Any]] = None, text: Optional[str] = None, game: str = "", dry_run: bool = False, timeout_s: int = 600) -> dict[str, Any]:
    """A meaningful edit compiled to ordinary updates ({"command": "thicken_arm", "side": "r"} or text = "thicken the right arm"): reports assumptions, affected entities and alternatives; dry_run writes nothing."""
    async def go():
        cwd = _workdir(game)
        if bool(command) == bool(text): raise ValueError("pass exactly one of command or text")
        a = ["semantic", _path(doc, cwd, "doc")] + ([json.dumps(command)] if command else ["--text", text])
        return await _run(a + (["--dry-run"] if dry_run else []), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_recover(doc: str, pin: bool = False, game: str = "") -> dict[str, Any]:
    """What a crash left behind: orphan op chains and torn lines. pin = true pins each lost chain to a branch recovered@ID. Nothing is ever deleted."""
    async def go():
        cwd = _workdir(game)
        return await _run(["recover", _path(doc, cwd, "doc")] + (["--pin"] if pin else []), cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_deps(doc: str, game: str = "", op: Optional[str] = None, item: Optional[str] = None) -> dict[str, Any]:
    """The observed dependency graph: an op's or item's reads and writes, and every cycle and broken reference in the document."""
    async def go():
        cwd = _workdir(game)
        return await _run(_opt_flags(["deps", _path(doc, cwd, "doc")], op=_ref(op, "op"), item=_ref(item, "item")), cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_scene(doc: str, game: str = "", query: Optional[str] = None, entity: Optional[str] = None) -> dict[str, Any]:
    """The semantic model: the entity tree, or query = tree|parts|items|shades|landmarks|attachments|relations|material|occluders|protected|ancestors|owner|entity_of with entity = ID."""
    async def go():
        cwd = _workdir(game)
        return await _run(_opt_flags(["scene", _path(doc, cwd, "doc")], query=_ref(query, "query"), entity=_ref(entity, "entity")), cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_query(doc: str, what: str, game: str = "", entity: Optional[str] = None, item: Optional[str] = None, layer: Optional[str] = None) -> dict[str, Any]:
    """Semantic query by name: what = landmarks|bounds|materials|attachments (or any scene query) for an entity, or for every entity when none is given; bounds also takes item or layer."""
    async def go():
        cwd = _workdir(game)
        return await _run(_opt_flags(["query", _path(doc, cwd, "doc"), _ref(what, "what")], entity=_ref(entity, "entity"), item=_ref(item, "item"), layer=_ref(layer, "layer")), cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_explain(doc: str, game: str = "", at: Optional[list[float]] = None, box: Optional[list[float]] = None, region: Optional[str] = None, item: Optional[str] = None, op: Optional[str] = None, frame: Optional[int] = None, hidden: bool = False) -> dict[str, Any]:
    """What a point, box, region or item depicts and which op drew it; or what an op produced. at = [x, y], box = [x, y, w, h]."""
    async def go():
        cwd = _workdir(game); a = ["explain", _path(doc, cwd, "doc")]
        if at: a += ["--at", ",".join(str(float(v)) for v in at[:2])]
        if box: a += ["--box", ",".join(str(float(v)) for v in box[:4])]
        return await _run(_opt_flags(a, region=_ref(region, "region"), item=_ref(item, "item"), op=_ref(op, "op"), frame=frame, hidden=hidden), cwd)
    return await _guarded(go)


@mcp.tool()
async def easel_critique(doc: str, game: str = "", out: Optional[str] = None, brief: Optional[str] = None, direction: Optional[str] = None, model: Optional[str] = None, refs: Optional[str] = None,
                         vs: Optional[str] = None, case: Optional[str] = None, focal: Optional[list[float]] = None, room: Optional[str] = None, mood: Optional[str] = None, target_px: int = 96, budget: int = 14, no_review: bool = False, timeout_s: int = 600) -> dict[str, Any]:
    """Ranked findings by visual consequence, definite errors apart from taste, with evidence and a next-correction report; ends with a review request naming the pages to Read."""
    async def go():
        cwd = _workdir(game); a = ["critique", _path(doc, cwd, "doc"), "--target-px", str(target_px), "--budget", str(budget)]
        for flag, v, what in (("--out", out, "out"), ("--brief", brief, "brief"), ("--direction", direction, "direction"), ("--model", model, "model"), ("--refs", refs, "refs")):
            p = _path(v, cwd, what)
            if p: a += [flag, p]
        if focal: a += ["--focal", ",".join(str(float(v)) for v in focal[:2])]
        if room:
            if not re.fullmatch(r"#[0-9a-fA-F]{3,6}", room): raise Refused("room must be #hex")
            a += ["--room", room]
        return await _run(_opt_flags(a, vs=_ref(vs, "vs"), case=_ref(case, "case"), mood=_ref(mood, "mood"), no_review=no_review), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_correct(doc: str, game: str = "", finding: str = "top", dry_run: bool = False, fix: Optional[str] = None, max_attempts: int = 4, reconstruct: bool = False, out: Optional[str] = None, timeout_s: int = 900) -> dict[str, Any]:
    """Diagnose a finding, try the smallest fix in a transaction, verify, then commit, roll back or escalate. Never paints over a problem."""
    async def go():
        cwd = _workdir(game); a = ["correct", _path(doc, cwd, "doc"), "--finding", _ref(finding, "finding"), "--max-attempts", str(int(max_attempts))]
        for flag, v, what in (("--fix", fix, "fix"), ("--out", out, "out")):
            p = _path(v, cwd, what)
            if p: a += [flag, p]
        return await _run(_opt_flags(a, dry_run=dry_run, reconstruct=reconstruct), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_package(doc: str, out: str, game: str = "", scale: float = 1.0, dpi: Optional[float] = None, print_size: Optional[str] = None, bg: Optional[str] = None, quality: int = 92, aa: int = 1,
                        formats: Optional[list[str]] = None, no_engine: bool = False, no_onion: bool = False, force: bool = False, timeout_s: int = 900) -> dict[str, Any]:
    """A portable working-file folder (.easel, ops, exports, previews, resources, rebuild.py), proved by rebuilding it elsewhere."""
    async def go():
        cwd = _workdir(game); a = ["package", _path(doc, cwd, "doc"), "--out", _path(out, cwd, "out"), "--scale", str(scale), "--quality", str(int(quality)), "--aa", str(int(aa))]
        if formats:
            if any(not re.fullmatch(r"[a-z0-9]+", f) for f in formats): raise Refused("bad format name")
            a += ["--formats", ",".join(formats)]
        if bg:
            if not re.fullmatch(r"#[0-9a-fA-F]{3,6}", bg): raise Refused("bg must be #hex")
            a += ["--bg", bg]
        return await _run(_opt_flags(a, dpi=dpi, print_size=_ref(print_size, "print_size"), no_engine=no_engine, no_onion=no_onion, force=force), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_inspect(doc: str, game: str = "", out: Optional[str] = None, budget: int = 16, ids: bool = False, case: Optional[str] = None, vs: Optional[str] = None, frame: Optional[int] = None, target_px: int = 96, bg: Optional[str] = None, guides: bool = False, timeout_s: int = 600) -> dict[str, Any]:
    """An inspection package: overview, semantic close-ups, sizes, values, passes, construction, alpha and change pages, each with what to look for. Read the listed pages."""
    async def go():
        cwd = _workdir(game); a = ["inspect", _path(doc, cwd, "doc"), "--budget", str(int(budget)), "--target-px", str(int(target_px))]
        o = _path(out, cwd, "out")
        if o: a += ["--out", o]
        if bg:
            if not re.fullmatch(r"#[0-9a-fA-F]{3,6}", bg): raise Refused("bg must be #hex")
            a += ["--bg", bg]
        return await _run(_opt_flags(a, ids=ids, case=_ref(case, "case"), vs=_ref(vs, "vs"), frame=frame, guides=guides), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_refs(action: Literal["compare", "overlay"], set: str, drawing: str, game: str = "", id: Optional[str] = None, out: Optional[str] = None, mode: str = "onion", opacity: float = 0.5,
                     ops: Optional[str] = None, canvas: Optional[list[float]] = None, figure: Optional[str] = None, view: Optional[str] = None, yaw: Optional[float] = None,
                     subject_class: Optional[str] = None, subject_name: Optional[str] = None, timeout_s: int = 300) -> dict[str, Any]:
    """Reference comparison scoped by role (a palette reference says nothing about shape), or an aligned overlay of one reference (id) on a drawing PNG. References guide; they never become artwork."""
    async def go():
        cwd = _workdir(game); a = ["refs", action, _path(set, cwd, "set")]
        if action == "overlay":
            if not id: raise Refused("overlay needs id")
            a.append(_ref(id, "id"))
        a.append(_path(drawing, cwd, "drawing"))
        p = _path(ops, cwd, "ops")
        if p: a += ["--ops", p]
        if canvas: a += ["--canvas", ",".join(str(float(v)) for v in canvas[:2])]
        if action == "overlay":
            a += ["--mode", _ref(mode, "mode"), "--opacity", str(float(opacity))]
            o = _path(out, cwd, "out")
            if o: a += ["--out", o]
        return await _run(_opt_flags(a, figure=_ref(figure, "figure"), view=_ref(view, "view"), yaw=yaw, subject_class=_ref(subject_class, "subject_class"), subject_name=_ref(subject_name, "subject_name")), cwd, timeout_s)
    return await _guarded(go)


@mcp.tool()
async def easel_explore(action: Literal["run", "study", "branch", "sheet", "looked", "select", "reconsider", "rollback", "list", "show"], doc: str, game: str = "", brief: Optional[str] = None, direction: Optional[str] = None, n: int = 6, out: Optional[str] = None, loosen: Optional[str] = None,
                        base: Optional[str] = None, knob: Optional[str] = None, values: Optional[str] = None, domain: Optional[str] = None, value: Optional[str] = None, ids: Optional[str] = None, sheet: Optional[str] = None, saw: Optional[str] = None,
                        candidate: Optional[str] = None, rationale: Optional[str] = None, timeout_s: int = 1800) -> dict[str, Any]:
    """Composition exploration: run a brief into comparable candidates, study a knob, branch a domain, make a comparison sheet, record what you saw, select, reconsider, roll back, list, show."""
    async def go():
        cwd = _workdir(game); d = _path(doc, cwd, "doc")
        if action == "run":
            if not brief: raise Refused("run needs brief")
            a = ["explore", "run", _path(brief, cwd, "brief"), "--doc", d, "--n", str(int(n))]
            for flag, v, what in (("--direction", direction, "direction"), ("--out", out, "out")):
                p = _path(v, cwd, what)
                if p: a += [flag, p]
            if loosen: a += ["--loosen", _ref(loosen, "loosen")]
            return await _run(a, cwd, timeout_s)
        a = ["explore", action, d]
        if action in ("select", "reconsider", "show"):
            if not candidate: raise Refused(f"{action} needs candidate")
            a.append(_ref(candidate, "candidate"))
        return await _run(_opt_flags(a, base=_ref(base, "base"), knob=_ref(knob, "knob"), values=_ref(values, "values"), domain=_ref(domain, "domain"), value=_ref(value, "value"), ids=_ref(ids, "ids"),
                                     sheet=_path(sheet, cwd, "sheet"), saw=saw, rationale=rationale), cwd, timeout_s)
    return await _guarded(go)


if __name__ == "__main__":
    mcp.run("stdio")
