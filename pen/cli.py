#!/usr/bin/env python3
"""pen CLI: Claude draws vector art with code. One JSON object on stdout; exit 0 PASS/WARN, 1 FAIL, 2 bad input.

  pen/cli.py draw SCENE.json --out OUT.svg [--png OUT.png --scales 1,2 --bg paper]   # scene -> SVG (+ previews)
  pen/cli.py render DRAWING.svg --out DIR [--scales 1,2,4] [--bg none|paper|white|checker|#hex]
  pen/cli.py check DRAWING.svg|SCENE.json [--palette SCENE.json] [--ignore NEAR_MISS]   # no-ref lint (compat, palette,
                                                                  line-weight hierarchy, near-misses, tangents)
  pen/cli.py critique DRAWING.svg --ref REF.png [--out OVERLAY.png] [--no-align]  # draw-over feedback vs a reference
  pen/cli.py brushes | brush-schema                 # parametric brush presets (CSP-style effectors), JSON schema
  pen/cli.py cleanup STROKES.json --ops '[{"op":"dust"},{"op":"simplify"},{"op":"connect","dist":2}]' --out O.json
  pen/cli.py schema | example | doctor | selftest
Run with the shared venv: ../_tools/.venv/bin/python
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pen  # noqa: E402

RESVG = shutil.which("resvg") or "/opt/homebrew/bin/resvg"
BGS = {"paper": "#f3ead8", "white": "#ffffff"}


def emit(obj, code=None):
    probs = obj.setdefault("problems", [])
    if "result" not in obj:
        sev = [p.get("severity", "FAIL") for p in probs]
        obj["result"] = "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS"
    obj.setdefault("next_actions", [])
    print(json.dumps(obj, indent=1))
    sys.exit(code if code is not None else (1 if obj["result"] == "FAIL" else 0))


def bad(msg, fix=""):
    emit({"result": "FAIL", "problems": [{"code": "BAD_INPUT", "where": "args", "detail": msg, "fix": fix, "severity": "FAIL"}]}, 2)


def render_png(svg_path, out_png, scale=1.0, bg=None):
    """resvg -> PNG at a zoom factor, optionally composited on a background"""
    from PIL import Image
    tmp = out_png if not bg or bg == "none" else out_png + ".tmp.png"
    r = subprocess.run([RESVG, "--zoom", str(scale), svg_path, tmp], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError("resvg failed: " + r.stderr.strip()[:300])
    if bg and bg != "none":
        im = Image.open(tmp).convert("RGBA")
        if bg == "checker":
            base = Image.new("RGBA", im.size, (255, 255, 255, 255)); s = max(8, int(8 * scale))
            px = base.load()
            for y in range(im.height):
                for x in range(im.width):
                    if ((x // s) + (y // s)) % 2: px[x, y] = (214, 214, 214, 255)
        else:
            h = pen._hex(BGS.get(bg, bg)); base = Image.new("RGBA", im.size, tuple(round(v * 255) for v in h) + (255,))
        base.alpha_composite(im); base.convert("RGB").save(out_png); os.remove(tmp)
    return out_png


def cmd_draw(a):
    try: sc = json.load(open(a.scene))
    except Exception as e: bad(f"cannot read scene: {e}", "pass a pen scene JSON (see `cli.py schema`)")
    d = pen.scene_to_drawing(sc)
    svg = d.svg(sc.get("background"))
    out = a.out or os.path.splitext(a.scene)[0] + ".svg"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w").write(svg)
    probs = [dict(p, severity=p.get("severity", "FAIL")) for p in d.problems]
    res = {"tool": "pen.draw", "svg": out, "bytes": len(svg), "paths": svg.count("<path"),
           "palette_locked": d.pal.colors(), "line_weights": d.weights, "parts": list(d.parts), "problems": probs}
    pngs = []
    if a.png:
        for s in [float(x) for x in a.scales.split(",")]:
            p = a.png if len(a.scales.split(",")) == 1 else a.png.replace(".png", f"@{s:g}x.png")
            pngs.append(render_png(out, p, s, a.bg))
    res["png"] = pngs
    lint = lint_svg(out, d.pal.colors())
    ign = set(sc.get("lint_ignore", []))
    res["problems"] += [p for p in lint["problems"] if p["code"] not in ign]; res["lint"] = lint["stats"]
    if ign: res["lint_ignored"] = sorted(ign)
    res["next_actions"] = ([f"Read {pngs[-1]} and judge it by eye (shape, weight, shading) before anyone else sees it"] if pngs else
                           [f"cli.py render {out} --out DIR --scales 1,2 --bg paper, then Read the PNG"])
    emit(res)


def cmd_render(a):
    if not os.path.exists(a.svg): bad(f"no such file {a.svg}")
    os.makedirs(a.out, exist_ok=True); base = os.path.splitext(os.path.basename(a.svg))[0]; outs = []
    for s in [float(x) for x in a.scales.split(",")]:
        outs.append(render_png(a.svg, os.path.join(a.out, f"{base}@{s:g}x.png"), s, a.bg))
    emit({"tool": "pen.render", "png": outs, "problems": [], "next_actions": [f"Read {outs[-1]}"]})


def lint_svg(svg_path, palette=None):
    import critique
    return critique.lint(svg_path, palette)


def cmd_check(a):
    pal = None; path = a.target
    if a.target.endswith(".json"):
        sc = json.load(open(a.target)); d = pen.scene_to_drawing(sc); pal = d.pal.colors()
        path = os.path.join(tempfile.mkdtemp(prefix="pen_check_"), "scene.svg"); open(path, "w").write(d.svg(sc.get("background")))
    if a.palette:
        sc = json.load(open(a.palette)); pal = pen.Palette(sc.get("palette", sc)).colors()
    r = lint_svg(path, pal)
    ign = set(filter(None, (a.ignore or "").split(",")))
    r["problems"] = [p for p in r["problems"] if p["code"] not in ign]
    emit({"tool": "pen.check", "svg": path, **r, "ignored": sorted(ign)})


def cmd_critique(a):
    import critique
    if not os.path.exists(a.drawing) or not os.path.exists(a.ref): bad("drawing or ref missing")
    out = a.out or os.path.splitext(a.drawing)[0] + "_critique.png"
    emit(critique.critique(a.drawing, a.ref, out, align=not a.no_align, work=a.work))


def cmd_doctor(a):
    probs = []; info = {}
    for mod in ("numpy", "shapely", "PIL", "scipy", "skimage", "cv2"):
        try: m = __import__(mod); info[mod] = getattr(m, "__version__", "ok")
        except Exception as e:
            probs.append({"code": "MISSING_DEP", "where": mod, "detail": str(e), "severity": "FAIL",
                          "fix": f"uv pip install --python {sys.executable} {mod}"})
    info["resvg"] = RESVG if os.path.exists(RESVG) else None
    if not info["resvg"]: probs.append({"code": "MISSING_DEP", "where": "resvg", "detail": "resvg not found", "fix": "brew install resvg", "severity": "FAIL"})
    info["python"] = sys.executable
    emit({"tool": "pen.doctor", "deps": info, "problems": probs})


EXAMPLE = {"pen": 1, "w": 200, "h": 200, "seed": 1, "light": [-0.6, -0.8],
           "palette": {"ink": "#1d1520", "plum": "#8a4f9e", "cream": "#f2e3c4"},
           "parts": [
               {"id": "shadow", "flat": {"type": "ellipse", "c": [100, 178], "r": [52, 8]}, "color": "ink", "opacity": 0.22},
               {"id": "body", "shape": {"type": "blob", "points": [[60, 70], [140, 62], [158, 150], [100, 176], [46, 146]], "wobble": 1.2},
                "fill": "plum", "shade": {"cel": 0.3, "deep": 0.12, "rim": 0.04, "highlight": "spec"},
                "hatch": {"where": "deep", "angle": 55, "spacing": 4.5}},
               {"id": "belly", "shape": {"type": "ellipse", "c": [98, 132], "r": [30, 26]}, "fill": "cream",
                "shade": {"cel": 0.25}, "line": "detail"},
               {"id": "ao", "occlusion": {"behind": "body", "front": "belly", "radius": 5}},
               {"id": "brow", "stroke": {"points": [[78, 92], [96, 86], [116, 90]], "weight": "inner", "pressure": [0.5, 1, 0.6]}}]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd")
    p = sp.add_parser("draw"); p.add_argument("scene"); p.add_argument("--out"); p.add_argument("--png")
    p.add_argument("--scales", default="2"); p.add_argument("--bg", default="paper")
    p = sp.add_parser("render"); p.add_argument("svg"); p.add_argument("--out", required=True)
    p.add_argument("--scales", default="1,2,4"); p.add_argument("--bg", default="none")
    p = sp.add_parser("check"); p.add_argument("target"); p.add_argument("--palette"); p.add_argument("--ignore", help="codes, e.g. NEAR_MISS")
    p = sp.add_parser("critique"); p.add_argument("drawing"); p.add_argument("--ref", required=True)
    p.add_argument("--out"); p.add_argument("--no-align", action="store_true"); p.add_argument("--work", type=int, default=512)
    sp.add_parser("schema"); sp.add_parser("example"); sp.add_parser("doctor"); sp.add_parser("selftest")
    sp.add_parser("brush-schema"); sp.add_parser("brushes")
    p = sp.add_parser("cleanup"); p.add_argument("strokes"); p.add_argument("--ops", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "draw": cmd_draw(a)
    elif a.cmd == "render": cmd_render(a)
    elif a.cmd == "check": cmd_check(a)
    elif a.cmd == "critique": cmd_critique(a)
    elif a.cmd == "schema": print(pen.SCENE_DOC)
    elif a.cmd == "brush-schema":
        import brushes; print(brushes.PRESET_DOC)
    elif a.cmd == "brushes":
        import brushes
        emit({"tool": "pen.brushes", "builtins": {n: brushes.load(n).get("name") for n in brushes.builtins()}, "problems": []})
    elif a.cmd == "cleanup":
        import brushes
        data = json.load(open(a.strokes)); strokes = data["strokes"] if isinstance(data, dict) else data
        ops = json.load(open(a.ops)) if os.path.exists(a.ops) else json.loads(a.ops)
        out = brushes.cleanup(strokes, ops); json.dump({"strokes": out}, open(a.out, "w"))
        emit({"tool": "pen.cleanup", "in": len(strokes), "out": len(out), "path": a.out, "problems": []})
    elif a.cmd == "example": print(json.dumps(EXAMPLE, indent=1))
    elif a.cmd == "doctor": cmd_doctor(a)
    elif a.cmd == "selftest":
        import selftest; emit(selftest.run())
    else: ap.print_help(); sys.exit(2)


if __name__ == "__main__":
    main()
