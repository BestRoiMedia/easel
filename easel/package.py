"""easel package: one command turns a document into a portable working-file folder, then proves it by rebuilding it elsewhere.

  easel.py package DOC --out DIR [--scale S] [--dpi D] [--print-size 8x10in] [--aa N] [--bg #hex] [--quality Q]
                       [--formats png,tiff,jpeg,pdf,svg,psd,strokes] [--no-engine] [--no-onion] [--force]

DIR/
  manifest.json           what is here: canvas, head, engine version, library versions, canvas hashes, sha256 of every file,
                          each export's readback, the limitations, and the rebuild proof
  REBUILD.txt             how to rebuild, in words
  rebuild.py              python3 rebuild.py [--out WHERE]   rebuilds both sources below and compares pixels with the hashes here
  NAME.easel/             the native document, whole history and branches (cache dropped), with resources/ + resources.json
  ops/NAME.ops.jsonl      effective history as a replayable op list with a #!easel-canvas header
  resources/              palettes.json, brushes.json, recipes/ (the construction templates)
  engine/                 the easel and pen code that made this (unless --no-engine)
  exports/                NAME.png .tif .jpg .pdf .svg .psd .strokes.json, frames/ for timeline documents, sidecars/ when present
  previews/               working.png (1:1 intended pixels), on_*.png backgrounds, sizes/ at output sizes

Bundled images are looked up by the ORIGINAL op path through resources.json, so op bytes (and their seeds) never change.
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np
from PIL import Image
import core
from core import BadOp, Doc
import render as R
import export as EX

PACKAGE_FORMAT = 1
RESOURCE_OPS = {"reference": ("path",), "palette": ("from_bible",)}          # a missing file here cannot replay
GENERIC_KEYS = ("path", "from_bible", "image", "file", "src", "bible")      # any future op that names an existing file this way is bundled too
DEFAULT_FORMATS = ("png", "tiff", "jpeg", "pdf", "svg", "psd", "strokes")
SKIP_DOC_ITEMS = ("cache", "previews", "looks", "resources", "resources.json", ".DS_Store")
ON_BACKGROUNDS = (("white", "#ffffff"), ("black", "#000000"), ("mid", "#808080"), ("magenta", "#ff00ff"))
REBUILD_PY = '''#!/usr/bin/env python3
"""Rebuild this easel package. Needs Python with numpy, scipy, shapely, pillow, scikit-image (requirements.txt) and resvg on PATH."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
engine = os.path.join(HERE, "engine", "easel")
if not os.path.isfile(os.path.join(engine, "package.py")):
    engine = os.environ.get("EASEL_HOME") or json.load(open(os.path.join(HERE, "manifest.json")))["engine_hint"]
sys.path.insert(0, engine)
import package
raise SystemExit(package.rebuild_main(HERE, sys.argv[1:]))
'''


def problem(code, where, detail, fix="", severity="WARN"):
    return {"code": code, "where": where, "detail": detail, "fix": fix, "severity": severity}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def hash_pm(pm):
    """the same 8-bit premultiplied hash as `easel.py replay`"""
    return hashlib.sha1(np.round(pm * 255).astype(np.uint8).tobytes()).hexdigest()[:16]


def canvas_hashes(st):
    """{"still": h} plus one hash per timeline frame"""
    out = {"still": hash_pm(R.composite(st))}
    if st.timeline: out["frames"] = [hash_pm(R.composite(st, k)) for k in range(st.timeline["frames"])]
    return out


# ===================================================================== resources
def _strings(obj, key=None):
    if isinstance(obj, dict):
        for k, v in obj.items(): yield from _strings(v, k)
    elif isinstance(obj, list):
        for v in obj: yield from _strings(v, key)
    elif isinstance(obj, str): yield key, obj


def scan_resources(doc):
    """every external file named by any op on any branch -> (resources {original string: real path}, problems).
    A file the effective branch needs and cannot be found or read is a FAIL naming the op; on another branch it is a WARN."""
    import ops as O
    needed = {r["id"] for r in doc.effective()[0]}
    found = {}; probs = []
    for rid in doc.order:
        r = doc.records[rid]; op = r["op"]; kind = op.get("op")
        known = RESOURCE_OPS.get(kind, ())
        for key, val in _strings(op):
            if key not in GENERIC_KEYS: continue
            if val in found: continue
            try: full = O.safe_path(val)
            except BadOp as e:
                probs.append(problem("RESOURCE_REFUSED", f"op {rid} ({kind}).{key}", f"{val!r}: {e}", e.fix, "FAIL")); continue
            if os.path.isfile(full): found[val] = full
            elif key in known:
                probs.append(problem("RESOURCE_MISSING", f"op {rid} ({kind}).{key}", f"{val!r} resolves to {full}, which does not exist",
                                     "restore the file, or amend the op to a file that exists", "FAIL" if rid in needed else "WARN"))
    return found, probs


def install_resolver(doc_path):
    """make a packaged document find its bundled files: ops.safe_path consults DOC/resources.json first, by the op's original string"""
    f = os.path.join(doc_path, "resources.json")
    if not os.path.isfile(f): return False
    table = json.load(open(f)).get("map", {}); root = os.path.realpath(doc_path)
    import ops as O
    orig = getattr(O, "_unpackaged_safe_path", O.safe_path); O._unpackaged_safe_path = orig
    def safe_path(p):
        rel = table.get(p)
        if rel:
            full = os.path.realpath(os.path.join(root, rel))
            if full.startswith(root + os.sep) and os.path.isfile(full): return full
        return orig(p)
    O.safe_path = safe_path
    return True


def _bundle_resources(found, doc_dir):
    os.makedirs(os.path.join(doc_dir, "resources"), exist_ok=True)
    table = {}; listing = []
    for original, full in sorted(found.items()):
        name = f"{sha256(full)[:12]}_{os.path.basename(full)}"
        dst = os.path.join(doc_dir, "resources", name)
        if not os.path.exists(dst): shutil.copy2(full, dst)
        table[original] = f"resources/{name}"; listing.append({"original": original, "bundled": f"{os.path.basename(doc_dir)}/resources/{name}", "bytes": os.path.getsize(full)})
    json.dump({"map": table}, open(os.path.join(doc_dir, "resources.json"), "w"), indent=1)
    return listing


def _copy_doc(doc, dest):
    os.makedirs(dest)
    for name in os.listdir(doc.path):
        if name in SKIP_DOC_ITEMS: continue
        s = os.path.join(doc.path, name)
        if os.path.isdir(s): shutil.copytree(s, os.path.join(dest, name))
        else: shutil.copy2(s, os.path.join(dest, name))


def _copy_engine(root):
    """the code that made this file: same set core.engine_version() hashes, plus the CLI"""
    src = core.HERE; dst = os.path.join(root, "engine", "easel"); tools = core.TOOLS; n = 0
    for rel in core.engine_files() + ["easel.py"]:
        os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True); shutil.copy2(os.path.join(src, rel), os.path.join(dst, rel)); n += 1
    pdst = os.path.join(root, "engine", "pen"); os.makedirs(pdst)
    for f in ("pen.py", "brushes.py"): shutil.copy2(os.path.join(tools, "pen", f), os.path.join(pdst, f)); n += 1
    if os.path.isdir(os.path.join(tools, "pen", "brushes")):
        shutil.copytree(os.path.join(tools, "pen", "brushes"), os.path.join(pdst, "brushes"), ignore=shutil.ignore_patterns("__pycache__")); n += 1
    return n


# ===================================================================== palettes / brushes / recipes
def _brushes_used(records):
    used = set()
    for r in records:
        for k, v in _strings(r["op"]):
            if k == "brush": used.add(v)
    return sorted(used)


def _write_resources(st, doc, res):
    import rbrush
    os.makedirs(res, exist_ok=True)
    json.dump({"colors": st.pal.colors()}, open(os.path.join(res, "palettes.json"), "w"), indent=1, sort_keys=True)
    used = _brushes_used(doc.effective()[0]); legacy = set(core.pen.LEGACY_BRUSHES)
    table = {}
    import brushes as PB
    for b in used:
        if b in rbrush.RASTER_PRESETS: table[b] = {"kind": "raster", "preset": rbrush.RASTER_PRESETS[b]}
        elif b in legacy: table[b] = {"kind": "vector_legacy"}
        else:
            try: table[b] = {"kind": "vector_preset", "preset": PB.load(b)}
            except Exception as e: table[b] = {"kind": "unknown", "error": str(e)[:120]}
    json.dump({"used": table}, open(os.path.join(res, "brushes.json"), "w"), indent=1, sort_keys=True)
    t = os.path.join(core.HERE, "templates")
    if os.path.isdir(t):
        shutil.copytree(t, os.path.join(res, "recipes"), ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    return {"palettes": len(st.pal.colors()), "brushes": sorted(table)}


# ===================================================================== ops file
def _write_ops(doc, path):
    eff, _ = doc.effective()
    canvas = {"w": doc.meta["w"], "h": doc.meta["h"], "ppu": doc.meta.get("ppu", 2), "seed": doc.meta.get("seed", 1), "engine_level": doc.engine_level, "format": doc.format}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# easel ops from {os.path.basename(doc.path)} @ {doc.head}: rebuild with rebuild.py, or easel.py new DOC --w {canvas['w']} --h {canvas['h']} "
                f"--ppu {canvas['ppu']} --seed {canvas['seed']}; easel.py batch DOC THIS_FILE\n")
        f.write("#!easel-canvas " + json.dumps(canvas, separators=(",", ":")) + "\n")
        for r in eff: f.write(json.dumps(r["op"], separators=(",", ":")) + "\n")
    return len(eff)


def read_canvas_header(path):
    for line in open(path):
        if line.startswith("#!easel-canvas "): return json.loads(line[len("#!easel-canvas "):])
    return None


def _read_ops(path):
    out = []
    for line in open(path):
        s = line.strip()
        if s and not s.startswith("#"): out.append(json.loads(s))
    return out


# ===================================================================== rebuild (runs from the package; uses only what is in it)
def rebuild(root, out):
    """rebuild the package at root into out -> result. Native document and ops file are rebuilt separately and each compared."""
    m = json.load(open(os.path.join(root, "manifest.json")))
    name = m["doc_name"]; os.makedirs(out, exist_ok=True); probs = []
    native_src = os.path.join(root, name + ".easel"); install_resolver(native_src)
    versions_now = core.versions()
    for k, v in (m.get("versions") or {}).items():
        if versions_now.get(k) != v: probs.append(problem("ENV_DRIFT", k, f"{k} is {versions_now.get(k)}; this package was made with {v}", "install the pinned version (requirements.txt) if a hash differs"))
    native = os.path.join(out, "native", name + ".easel"); shutil.rmtree(os.path.join(out, "native"), ignore_errors=True)
    shutil.copytree(native_src, native, ignore=shutil.ignore_patterns("cache"))
    d = Doc(native); st = d.state(keep=False); h_native = canvas_hashes(st)
    R.to_image(R.composite(st)).save(os.path.join(out, "rebuilt_native.png"))
    ops_path = os.path.join(root, m["ops_file"]); hdr = read_canvas_header(ops_path)
    if hdr is None: raise BadOp(f"{ops_path} has no #!easel-canvas header", "the ops file was edited; use the native document")
    from_ops = os.path.join(out, "from_ops", name + ".easel"); shutil.rmtree(os.path.join(out, "from_ops"), ignore_errors=True)
    os.makedirs(os.path.dirname(from_ops))
    d2 = Doc.create(from_ops, hdr["w"], hdr["h"], hdr["ppu"], hdr["seed"], "rebuilt from package", hdr.get("engine_level"))
    shutil.copy2(os.path.join(native_src, "resources.json"), os.path.join(from_ops, "resources.json"))
    shutil.copytree(os.path.join(native_src, "resources"), os.path.join(from_ops, "resources"))
    install_resolver(from_ops)
    for op in _read_ops(ops_path): d2.append(op)
    st2 = d2.state(keep=False); h_ops = canvas_hashes(st2)
    R.to_image(R.composite(st2)).save(os.path.join(out, "rebuilt_ops.png"))
    expected = m["canvas_hashes"]
    for label, got in (("native", h_native), ("ops", h_ops)):
        if got != expected:
            probs.append(problem("REBUILD_MISMATCH", label, f"{label} rebuild {got} != package {expected}",
                                 "the engine or a resource differs; compare with the package's bundled engine", "FAIL"))
    eng = os.path.realpath(core.HERE)
    result = {"tool": "easel.rebuild", "out": out, "native": h_native, "from_ops": h_ops, "expected": expected,
              "engine": eng, "engine_bundled": eng.startswith(os.path.realpath(root) + os.sep), "engine_version": core.engine_version(), "problems": probs}
    sev = [p["severity"] for p in probs]
    result["result"] = "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS"
    return result


def rebuild_main(root, argv):
    import argparse
    ap = argparse.ArgumentParser(prog="rebuild.py", description="rebuild this easel package and compare pixels with its hashes")
    ap.add_argument("--out", default=os.path.join(root, "rebuilt"))
    a = ap.parse_args(argv)
    r = rebuild(root, os.path.abspath(a.out))
    print(json.dumps(r, indent=1))
    return 1 if r["result"] == "FAIL" else 0


# ===================================================================== build
def _pixel_diff(a_path, b_path):
    a = np.asarray(Image.open(a_path).convert("RGBA"), np.uint8); b = np.asarray(Image.open(b_path).convert("RGBA"), np.uint8)
    return EX.diff_stats(a, b)


def _verify_in_fresh_location(root):
    """copy the finished package somewhere unrelated, run its own rebuild.py with a clean environment, compare its pixels"""
    probs = []
    base = tempfile.mkdtemp(prefix="easel_pkg_verify_")
    try:
        copy = os.path.join(base, "moved here", os.path.basename(root))   # a space in the path on purpose
        shutil.copytree(root, copy, symlinks=False)
        out = os.path.join(base, "rebuilt")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "EASEL_HOME")}
        env["EASEL_HOME"] = core.HERE
        r = subprocess.run([sys.executable, os.path.join(copy, "rebuild.py"), "--out", out], cwd=base, env=env, capture_output=True, text=True, timeout=1800)
        try: v = json.loads(r.stdout)
        except ValueError:
            return {"result": "FAIL", "stderr": r.stderr[-800:]}, [problem("REBUILD_FAILED", copy, f"rebuild.py exit {r.returncode}: {r.stderr[-500:]}", "see stderr", "FAIL")]
        working = os.path.join(copy, "previews", "working.png")
        pix = {k: _pixel_diff(working, os.path.join(out, f"rebuilt_{k}.png")) for k in ("native", "ops")}
        res = {"result": v["result"], "location": copy, "native": v["native"], "from_ops": v["from_ops"], "engine_bundled": v["engine_bundled"],
               "pixels_vs_package": pix, "problems": v["problems"]}
        probs += v["problems"]
        for k, d in pix.items():
            if not d.get("size_match") or d["diff_px"]:
                res["result"] = "FAIL"; probs.append(problem("REBUILD_PIXELS", k, f"rebuilt {k} differs from previews/working.png: {d}", "rebuild is not reproducing this artwork", "FAIL"))
        return res, probs
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _write_rebuild_txt(root, name, canvas, has_engine):
    t = f"""easel package: {name}
Canvas: {canvas['w']:g} x {canvas['h']:g} units at {canvas['ppu']:g} px per unit (seed {canvas['seed']}, engine level {canvas['engine_level']})

Rebuild from this folder, anywhere:
  python3 rebuild.py --out /some/empty/folder

It rebuilds {name}.easel (the full document with history) and ops/{name}.ops.jsonl (the effective history) separately,
renders every frame and compares 8-bit pixels with the hashes in manifest.json. Exit 0 means identical.

Needs: Python 3 with the versions in requirements.txt, and resvg on PATH (version in manifest.json).
{"The engine that made this is in engine/, so rebuild.py needs no other easel install." if has_engine else "No engine bundled (--no-engine). Set EASEL_HOME to an easel folder, or rebuild.py uses the path recorded in manifest.json."}

To keep working on the document: copy {name}.easel somewhere and run easel.py on it. Bundled images are found through its resources.json.
To rebuild by hand: easel.py new NEW --w {canvas['w']:g} --h {canvas['h']:g} --ppu {canvas['ppu']:g} --seed {canvas['seed']}; easel.py batch NEW ops/{name}.ops.jsonl
(the ops route needs the resources.json and resources/ next to the new log; rebuild.py does that).

Limitations of each file are in manifest.json under exports.<format>.limitations.
"""
    open(os.path.join(root, "REBUILD.txt"), "w").write(t)


def _requirements(root, versions):
    lines = [f"{k}=={v}" for k, v in sorted(versions.items()) if v and k not in ("geos", "resvg")]
    lines.append("psd-tools  # optional, PSD readback")
    open(os.path.join(root, "requirements.txt"), "w").write("\n".join(lines) + "\n")


def build(path, out, scale=1.0, dpi=None, print_size=None, bg=None, quality=92, aa=1, formats=None, engine=True, onion=True, force=False):
    """-> result dict with problems. Writes to a sibling temp folder, moved into place only when complete."""
    doc = Doc(path); probs = []
    install_resolver(doc.path)        # packaging a document that came out of a package
    if doc.torn: probs.append(problem("LOG_TORN_TAIL", doc.p("log.jsonl"), "the last log line was torn by a crash and is not in this package", "nothing is needed"))
    out = os.path.abspath(out.rstrip("/"))
    if os.path.exists(out):
        if not force: raise BadOp(f"{out} exists", "pick a new --out, or pass --force to replace an earlier package")
        if not os.path.isfile(os.path.join(out, "manifest.json")) or json.load(open(os.path.join(out, "manifest.json"))).get("easel_package") is None:
            raise BadOp(f"{out} is not an easel package; --force only replaces packages", "pick a new --out")
    found, rp = scan_resources(doc); probs += rp
    if any(p["severity"] == "FAIL" for p in rp):
        return {"tool": "easel.package", "result": "FAIL", "problems": probs, "next_actions": ["fix each named op, then package again"]}
    name = os.path.basename(doc.path)[:-len(".easel")]
    build_dir = f"{out}.building-{os.getpid()}"
    shutil.rmtree(build_dir, ignore_errors=True); os.makedirs(build_dir)
    try:
        res = _build_into(doc, build_dir, name, found, probs, scale, dpi, print_size, bg, quality, aa, formats, engine, onion)
    except BaseException:
        shutil.rmtree(build_dir, ignore_errors=True); raise
    if force and os.path.exists(out): shutil.rmtree(out)
    os.rename(build_dir, out)
    res["package"] = out
    m = json.load(open(os.path.join(out, "manifest.json")))
    res["next_actions"] = [f"Read {os.path.join(out, 'previews', 'working.png')}", f"python3 {os.path.join(out, 'rebuild.py')} --out NEW_DIR   # rebuild anywhere"] + res.get("next_actions", [])
    res["manifest"] = os.path.join(out, "manifest.json"); res["files"] = len(m["files"]); res["bytes"] = sum(f["bytes"] for f in m["files"])
    return res


def _build_into(doc, root, name, found, probs, scale, dpi, print_size, bg, quality, aa, formats, engine, onion):
    # the native document + its files
    doc_dir = os.path.join(root, name + ".easel"); _copy_doc(doc, doc_dir)
    res_list = _bundle_resources(found, doc_dir)
    st = doc.state()
    resources = _write_resources(st, doc, os.path.join(root, "resources"))
    resources["references"] = res_list
    ops_rel = os.path.join("ops", name + ".ops.jsonl")
    n_ops = _write_ops(doc, os.path.join(root, ops_rel))
    canvas = {"w": doc.meta["w"], "h": doc.meta["h"], "ppu": doc.meta.get("ppu", 2), "seed": doc.meta.get("seed", 1), "engine_level": doc.engine_level}
    if engine: _copy_engine(root)
    open(os.path.join(root, "rebuild.py"), "w").write(REBUILD_PY)
    # exports
    exp_dir = os.path.join(root, "exports"); os.makedirs(exp_dir)
    want = list(formats or DEFAULT_FORMATS); exports = {}
    EXT = {"png": "png", "tiff": "tif", "jpeg": "jpg", "pdf": "pdf", "svg": "svg", "psd": "psd"}
    vector = [L for L in EX.exported(st) if L.kind == "vector"]
    for fmt in want:
        if fmt == "strokes":
            if not vector: exports[fmt] = {"skipped": "no vector line layers"}; continue
            p = os.path.join(exp_dir, name + ".strokes.json"); r = EX.strokes(st, p); exports[fmt] = {"path": p, "strokes": r["strokes"],
                "limitations": ["centre lines of vector line layers only (no fills, no raster)", "sampled points, not Bezier handles (curves connect after phase 6)"]}
            continue
        if fmt not in EXT: raise BadOp(f"unknown format {fmt}", f"one of {', '.join(list(EXT) + ['strokes'])}")
        p = os.path.join(exp_dir, f"{name}.{EXT[fmt]}")
        r = EX.deliver(st, fmt, p, scale=scale, dpi=dpi, print_size=print_size, bg=bg, quality=quality, aa=aa)
        for q in r.pop("problems", []):
            if q["code"].startswith("PRINT_") and any(x["code"] == q["code"] and x["detail"] == q["detail"] for x in probs): continue   # same print finding for every format
            probs.append(dict(q, where=f"{fmt}: {q['where']}"))
        exports[fmt] = r
    # previews
    prev = os.path.join(root, "previews"); os.makedirs(prev)
    pm = R.composite(st); R.to_image(pm).save(os.path.join(prev, "working.png"))
    transparent = EX.has_alpha(pm); previews = {"working": "previews/working.png", "transparent": transparent}
    if transparent:
        for nm, hx in ON_BACKGROUNDS:
            R.to_image(pm, hx).save(os.path.join(prev, f"on_{nm}.png")); previews[f"on_{nm}"] = f"previews/on_{nm}.png"
    sz = EX.size_previews(st, os.path.join(prev, "sizes")); previews["sizes"] = [s["size"] for s in sz["sizes"]]; previews["sizes_sheet"] = "previews/sizes/sizes_sheet.png"
    aa_r = EX.aa_report(st)
    if aa_r["result"] == "WARN": probs.append(problem("AA_ROUGH", "render", f"edges differ from a {aa_r['reference_aa']}x reference: {aa_r}", "export with --aa 4"))
    # timeline
    frames_info = None
    if st.timeline:
        fd = os.path.join(exp_dir, "frames")
        fr_png = EX.frames(st, os.path.join(fd, "png"), "png", scale=max(scale, 1e-6))
        vec = bool(vector) or any(L.kind in core.VECTOR_KINDS for L in EX.exported(st))
        fr_svg = EX.frames(st, os.path.join(fd, "svg"), "svg", onion=onion and vec, name=name) if vec else None
        frames_info = {"frames": st.timeline["frames"], "fps": st.timeline.get("fps"), "png_dir": "exports/frames/png", "svg_dir": "exports/frames/svg" if vec else None,
                       "xsheet": fr_png.get("xsheet"), "limitations": ["PNG frames are the full composite; SVG frames are vector layers only"]}
        cleared = None
        if fr_svg and fr_svg.get("onion"):
            cleared = fr_svg["onion"].get("result") == "PASS"
            frames_info["onion"] = fr_svg["onion"]
            if not cleared:
                probs.append(problem("ONION_NOT_PASS", "exports/frames/svg", f"onion says {fr_svg['onion'].get('result')}: {json.dumps(fr_svg['onion'].get('issues', []))[:400]}",
                                     "animation is not cleared for delivery: fix each onion issue, then package again"))
        frames_info["animation_cleared"] = cleared
        # strip of every frame, on the artwork's own background (checker when transparent)
        strip = _timeline_strip(fd, st)
        if strip: previews["timeline_strip"] = os.path.relpath(strip, root)
        exports["frames"] = frames_info
    # sidecars (phases 3 and 6 add to these)
    side = {}
    for nm, data in EX.sidecars(st).items():
        d = os.path.join(exp_dir, "sidecars"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{name}.{nm}.json"); json.dump(data, open(p, "w"), indent=1, default=str); side[nm] = os.path.relpath(p, root)
    hashes = canvas_hashes(st); versions = core.versions()
    _requirements(root, versions); _write_rebuild_txt(root, name, canvas, engine)
    manifest = {"easel_package": PACKAGE_FORMAT, "doc_name": name, "source": doc.path, "head": doc.head, "branch": doc.branch, "branches": sorted(doc.refs["branches"]),
                "created": time.strftime("%Y-%m-%d %H:%M"), "canvas": canvas, "ops": n_ops, "ops_file": ops_rel, "engine_version": core.engine_version(), "engine_bundled": bool(engine), "engine_hint": core.HERE,
                "versions": versions, "canvas_hashes": hashes, "exports": exports, "resources": resources, "previews": previews, "sidecars": side, "aa": aa_r,
                "curves_and_entities": {"status": "exported" if side else "none in this document yet", "extension": "export.register_sidecar, export.set_item_markup"}, "output": {"scale": scale, "dpi": dpi, "print_size": print_size, "bg": bg, "quality": quality, "aa": aa},
                "limitations_common": ["reference and guide layers are never in exports (they are in the .easel document)", "sRGB output only: no CMYK or wide-gamut conversion", "print: sizing and dpi only, no bleed or trim marks",
                                       "fully transparent pixels store RGB 0: engines that filter straight alpha should dilate colour first"]}
    def write_manifest():
        files = []
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d != "__pycache__"]
            for f in fn:
                full = os.path.join(dp, f); rel = os.path.relpath(full, root)
                if rel != "manifest.json": files.append({"path": rel, "bytes": os.path.getsize(full), "sha256": sha256(full)})
        manifest["files"] = sorted(files, key=lambda f: f["path"])
        json.dump(manifest, open(os.path.join(root, "manifest.json"), "w"), indent=1, default=str)
    write_manifest()
    verification, vp = _verify_in_fresh_location(root); probs += vp
    manifest["rebuild_verification"] = verification
    manifest["problems"] = probs
    write_manifest()
    sev = [p["severity"] for p in probs]
    return {"tool": "easel.package", "result": "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS", "doc": doc.path, "canvas": canvas, "ops": n_ops,
            "exports": {k: {"path": v.get("path"), "size": v.get("size"), "readback": (v.get("verification") or {}).get("match"), "limitations": v.get("limitations")} if "path" in v else v for k, v in exports.items()},
            "rebuild_verification": verification, "problems": probs, "next_actions": []}


def _timeline_strip(frames_dir, st):
    d = os.path.join(frames_dir, "png"); n = st.timeline["frames"]
    if n == 0 or not os.path.isdir(d): return None
    ims = [Image.open(os.path.join(d, f"{k:03d}.png")).convert("RGBA") for k in range(n)]
    h = max(i.height for i in ims); scale = min(1.0, 240 / h)
    ims = [i.resize((max(1, round(i.width * scale)), max(1, round(i.height * scale))), Image.LANCZOS) for i in ims]
    W = sum(i.width + 6 for i in ims) + 6; H = max(i.height for i in ims) + 12
    sheet = Image.new("RGBA", (W, H), (128, 128, 128, 255)); x = 6
    for i in ims: sheet.alpha_composite(i, (x, 6)); x += i.width + 6
    p = os.path.join(frames_dir, "strip.png"); sheet.convert("RGB").save(p); return p
