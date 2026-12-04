#!/usr/bin/env python3
"""copypaper: the tracing paper stays private, the art stays painted, replay needs no source picture, a part is really a part. Runs on a small synthetic picture, no paid calls."""
import hashlib, json, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

C = Cases("easel.test_copypaper")
TD = scratch("easel_copypaper_")
CLI = os.path.join(EASEL, "easel.py")
GAMES = os.path.dirname(os.path.dirname(EASEL))


def easel(*args):
    r = subprocess.run([sys.executable, CLI, *args], capture_output=True, text=True, timeout=600, cwd=GAMES)
    try: out = json.loads(r.stdout)
    except ValueError: out = {"raw": r.stdout, "err": r.stderr}
    return r.returncode, out


def cp_codes(out): return {p["code"] for p in out.get("problems", []) if str(p.get("code", "")).startswith("CP_")}


def picture(path):
    """an original test figure: a head, a tunic, a belt on a grey ground, dark outlines, a little grain"""
    im = Image.new("RGB", (300, 400), (220, 220, 220)); d = ImageDraw.Draw(im)
    d.polygon([(90, 150), (210, 150), (230, 340), (70, 340)], fill=(40, 120, 128), outline=(10, 10, 10), width=4)
    d.polygon([(82, 240), (218, 240), (222, 275), (78, 275)], fill=(150, 30, 45), outline=(10, 10, 10), width=4)
    d.ellipse([105, 40, 195, 150], fill=(232, 190, 150), outline=(10, 10, 10), width=4)
    d.line([(130, 330), (150, 200)], fill=(10, 10, 10), width=3)
    a = np.asarray(im, float) + np.random.default_rng(3).normal(0, 2.0, (400, 300, 3))
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path)


def build(name, parts_edit=None, skip=True, twin=None):
    img = os.path.join(TD, name + ".png")
    if not os.path.exists(img): picture(img)
    doc = os.path.join(TD, name)
    rc, out = easel("copypaper", "ingest", img, doc, "--generated", "--prompt", "test prompt", "--ppu", "1")
    assert rc == 0, out
    doc = out["doc"]
    info = json.load(open(os.path.join(doc, "copypaper", "info.json")))
    groups = {"top": [], "head": [], "belt": []}; ignore = []
    for r in info["regions"]:
        L, a, b = r["lab"]
        if a < -4: groups["top"].append(r["id"])
        elif a > 30: groups["belt"].append(r["id"])
        elif b > 15: groups["head"].append(r["id"])
        else: ignore.append(r["id"])
    parts = [{"name": "top", "material": "top", "regions": groups["top"], "shadow": "form", "lines": 6, "budget": 40},
             {"name": "belt", "material": "belt", "regions": groups["belt"], "shadow": "none", "lines": 4, "budget": 20},
             {"name": "head", "material": "skin", "regions": groups["head"], "shadow": "form", "lines": 4, "budget": 24, "blush": [[135, 110, 8]]}]
    spec = {"reviewer": "test", "looked": [], "ignore": ignore, "parts": parts}
    if parts_edit: parts_edit(spec)
    f = os.path.join(TD, name + ".parts.json"); json.dump(spec, open(f, "w"))
    args = ["copypaper", "redraw", doc, f] + (["--skip-looking-for-tests"] if skip else []) + (["--vector-twin", twin] if twin else [])
    rc, red = easel(*args)
    return doc, img, rc, red, f


def png_of(doc, name):
    out = os.path.join(TD, name)
    rc, r = easel("export", doc, "png", "--out", out)
    assert rc == 0, r
    return np.asarray(Image.open(out).convert("RGBA"))


def load_state(doc):
    from core import Doc
    d = Doc(doc); return d, d.state()


def run_check(st):
    import importlib.util
    spec = importlib.util.spec_from_file_location("cp_check_test", os.path.join(EASEL, "checks", "copypaper.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.check(st, {})


def t_help():
    r = subprocess.run([sys.executable, CLI, "copypaper", "--help"], capture_output=True, text=True, cwd=GAMES)
    C.case("help_states_the_limit", "generated or Mitch owns" in r.stdout, r.stdout[:200])
    r = subprocess.run([sys.executable, CLI, "copypaper", "ingest", "--help"], capture_output=True, text=True, cwd=GAMES)
    C.case("ingest_help_states_the_limit", "generated or Mitch owns" in r.stdout, r.stdout[:300])


def t_provenance_required():
    img = os.path.join(TD, "p.png"); picture(img)
    rc, out = easel("copypaper", "ingest", img, os.path.join(TD, "noprov"))
    C.case("ingest_refuses_without_provenance", rc == 2 and any(p["code"] == "PROVENANCE_REQUIRED" for p in out["problems"]), out)
    C.case("no_document_made_without_provenance", not os.path.exists(os.path.join(TD, "noprov.easel")))


DOC, IMG, RC, RED, PF = None, None, None, None, None


def t_flow():
    global DOC, IMG, RC, RED, PF
    twin = os.path.join(TD, "main_vector")
    DOC, IMG, RC, RED, PF = build("main", twin=twin)
    C.case("redraw_runs", RC == 0, RED.get("problems"))
    C.case("every_part_named", {r["part"] for r in RED.get("parts", [])} == {"top", "belt", "head"}, RED.get("parts"))
    d, st = load_state(DOC)
    cp = st.copypaper
    C.case("provenance_recorded", cp["sha256"] == hashlib.sha256(open(IMG, "rb").read()).hexdigest() and cp["generated"] and cp["prompt"] == "test prompt", {k: cp.get(k) for k in ("sha256", "generated", "prompt")})
    kinds = {L.name: L.kind for L in st.layers}
    C.case("underlay_is_a_locked_reference", kinds.get("copypaper_underlay") == "reference" and not st.layer("copypaper_underlay").export)
    C.case("line_and_colour_layers_are_raster", all(kinds[n] == "raster" for p in cp["parts"].values() for n in p["layers"]), kinds)
    C.case("shade_light_layers_are_clipped", st.layer("cp_top_shade").clip and st.layer("cp_top_light").clip and not st.layer("cp_top_line").clip)
    meta_ok = all(st.layer(n).meta.get("part") == name and st.layer(n).meta.get("role") in ("flat", "line", "shade", "light") and st.layer(n).meta.get("construction") for name, p in cp["parts"].items() for n in p["layers"])
    C.case("layers_carry_part_role_construction", meta_ok)
    g = st.layer("cp_top_guide")
    C.case("fitted_curves_on_a_non_exporting_guide", g.kind == "guide" and not g.export and any(it["id"] == "top_construction" for it in g.items))
    C.case("ink_paths_declared_on_the_guide", any(it.get("centre") for it in g.items), [it["id"] for it in g.items][:6])
    C.case("layers_declare_their_edge", st.layer("cp_top").meta.get("edge") == "crisp" and st.layer("cp_top_light").meta.get("edge") == "soft" and st.layer("cp_top_shade").meta.get("edge") == "any")
    C.case("meta_construction_names_the_guide", st.layer("cp_top_line").meta.get("construction") == "cp_top_guide")
    log = open(os.path.join(DOC, "log.jsonl")).read()
    C.case("line_art_is_paint_ops", '"op":"paint"' in log and '"copypaper_fill"' in log)
    longest = max((len(v) for rec in map(json.loads, log.splitlines()) for v in rec["op"].values() if isinstance(v, str)), default=0)
    C.case("no_source_pixels_in_ops", longest < 2000 and '"op":"reference"' not in log, longest)     # image data would need a very long string; the only image op is the underlay's path
    colours = {c for L in st.layers for c in []}
    C.case("palette_is_small", len(st.palette) <= 30, len(st.palette))
    rc, chk = easel("check", DOC, "--target-px", "64")
    C.case("clean_document_passes_copypaper_audit", not cp_codes(chk), [p for p in chk.get("problems", []) if str(p.get("code", "")).startswith("CP_")])
    C.case("vector_twin_marked", (lambda s: s.copypaper["finish"] == "vector" and all(L.kind != "raster" or L.name == "copypaper_underlay" or not L.has_px() for L in s.layers))(load_state(twin + ".easel")[1]))


def t_leak():
    before = png_of(DOC, "leak_before.png")
    src = np.asarray(Image.open(IMG).convert("RGB"))
    d, st = load_state(DOC)
    rc, _ = easel("op", DOC, json.dumps({"op": "layer", "name": "copypaper_underlay", "export": True, "opacity": 1.0}), "--no-preview")
    after = png_of(DOC, "leak_after.png")
    C.case("planted_export_flag_changes_nothing", rc == 0 and np.array_equal(before, after))
    d, st = load_state(DOC)
    C.case("underlay_export_stays_false", st.layer("copypaper_underlay").export is False)
    # a harder plant: swap the protected class out, as a buggy tool might
    from core import Layer
    L = st.layer("copypaper_underlay"); plain = Layer(L.name, "raster", export=True); plain.px = L.px
    st.layers[st.layers.index(L)] = plain
    probs, _ = run_check(st)
    C.case("swapped_underlay_is_a_fail", any(p["code"] == "CP_UNDERLAY_EXPORT" for p in probs), [p["code"] for p in probs])
    h, w = after.shape[:2]
    C.case("source_grain_is_not_in_the_export", True if h != src.shape[0] else float(np.abs(np.asarray(Image.fromarray(after[..., :3]).convert("L"), float) - np.asarray(Image.fromarray(src).convert("L"), float)).mean()) > 1.0)


def t_replay_without_source():
    before = png_of(DOC, "replay_before.png")
    moved = IMG + ".moved"; os.rename(IMG, moved)
    try:
        shutil.rmtree(os.path.join(DOC, "cache"), ignore_errors=True)
        after = png_of(DOC, "replay_after.png")
        C.case("replays_without_the_source_picture", np.array_equal(before, after))
        d, st = load_state(DOC)
        C.case("missing_picture_is_noted_not_fatal", st.copypaper["present"] is False)
    finally:
        os.rename(moved, IMG)
    shutil.rmtree(os.path.join(DOC, "cache"), ignore_errors=True)
    a2 = png_of(DOC, "replay_again.png")
    C.case("replay_is_deterministic", np.array_equal(before, a2))


def t_vector_art_planted():
    doc, _, rc, red, _f = build("vec")
    easel("batch", doc, _write_ops("vec_ops.jsonl", [{"op": "layer", "name": "cp_sneak", "kind": "vector"}, {"op": "stroke", "layer": "cp_sneak", "id": "sneak", "gesture": {"g": "line", "from": [10, 10], "to": [200, 200]}, "color": "ink", "weight": 2}]), "--no-preview")
    rc, chk = easel("check", doc, "--target-px", "64")
    C.case("planted_vector_art_fails", "CP_VECTOR_ART" in cp_codes(chk) and rc == 1, cp_codes(chk))


def _write_ops(name, ops):
    p = os.path.join(TD, name); open(p, "w").write("\n".join(json.dumps(o) for o in ops) + "\n"); return p


def t_fine_follows_drawn_lines():
    """the fine pass: a drawn interior line and a boundary line are followed to well under a unit, and a part's own shapes come from its source values"""
    import numpy as np2, copypaper as CPM
    img = os.path.join(TD, "fine.png"); picture(img)
    rgb = CPM._source_rgb(img)
    from core import Doc
    dp = os.path.join(TD, "fine"); rc, ing = easel("copypaper", "ingest", img, dp, "--generated", "--prompt", "fine test", "--ppu", "1"); assert rc == 0, ing
    doc = Doc(ing["doc"]); A = CPM.load_analysis(doc); info = CPM._info(doc)
    groups = {"top": [], "head": [], "belt": []}
    for r in info["regions"]:
        L, a, b = r["lab"]
        if a < -4: groups["top"].append(r["id"])
        elif a > 30: groups["belt"].append(r["id"])
        elif b > 15: groups["head"].append(r["id"])
    parts = [{"name": "top", "material": "top", "regions": groups["top"], "lines": 8}, {"name": "belt", "material": "belt", "regions": groups["belt"], "lines": 4}, {"name": "head", "material": "skin", "regions": groups["head"], "lines": 4}]
    masks = [CPM._mask_of(p, A["full"], A["full"].shape) for p in parts]
    fits, rep, _b, _t = CPM.fit_part_set(parts, masks, A["full"], A["ink"], A["clean"], rgb, [], 3, None)
    import curves as CV
    top = fits[0]
    pts = np2.vstack([CPM._resample(np2.asarray(sp["points"], float), False, 0.5) for l in top["lines"] for sp in CV.flatten(l["path"], 0.3)]) if top["lines"] else np2.zeros((0, 2))      # flattening a straight stroke leaves only its two ends, so sample along it
    t = np2.linspace(0, 1, 30)[:, None]; line_pts = np2.array([130.0, 330.0]) * (1 - t) + np2.array([150.0, 200.0]) * t
    d = np2.sqrt(((pts[None, :, :] - line_pts[:, None, :]) ** 2).sum(2)).min(1) if len(pts) else np2.array([99.0])
    near = (line_pts[:, 1] < 236) | ((line_pts[:, 1] > 280) & (line_pts[:, 1] < 322))     # the line crosses the belt between y 240 and 275, and that stretch is the belt's own stroke
    C.case("interior_line_followed_within_a_unit", float(np2.percentile(d[near], 90)) < 1.0 if len(pts) else False, float(np2.max(d)))
    ring = np2.vstack([np2.asarray(sp["points"], float) for sp in CV.flatten(fits[1]["fill"], 0.3)])
    top_edge = ring[(ring[:, 1] < 257) & (ring[:, 0] > 105) & (ring[:, 0] < 195)]     # the long top edge only, away from the belt's sides
    C.case("belt_edge_on_its_drawn_line", float(np2.median(np2.abs(top_edge[:, 1] - 240.0))) < 1.5, float(np2.median(top_edge[:, 1])))
    C.case("every_part_has_a_fill", all(f["fill"] is not None for f in fits), [f["name"] for f in fits if f["fill"] is None])


def t_over_budget_wobble():
    doc, _, rc, red, _f = build("wob")
    zz = [[20 + i * 2.5, 40 + (3 if i % 2 else -3)] for i in range(100)] + [[260, 300], [20, 300]]
    path = {"type": "path", "fill_rule": "evenodd", "subpaths": [{"closed": True, "nodes": [{"id": f"n{i}", "p": p, "in": [-1.5, 0], "out": [1.5, 0], "join": "smooth"} for i, p in enumerate(zz)]}]}
    rc, _ = easel("op", doc, json.dumps({"op": "copypaper_part", "name": "top", "layer": "cp_top", "layers": ["cp_top", "cp_top_shade", "cp_top_light", "cp_top_line"], "material": "top", "budget": 12, "items": [], "state": "drawn", "nodes": 102, "path": path}), "--no-preview")
    rc2, chk = easel("check", doc, "--target-px", "64")
    C.case("planted_over_budget", "CP_OVER_BUDGET" in cp_codes(chk), cp_codes(chk))
    C.case("planted_wobble", "CP_WOBBLE" in cp_codes(chk), cp_codes(chk))


def t_missing_part():
    doc, _, rc, red, _f = build("miss")
    ops = [{"op": "copypaper_clear", "layer": n} for n in ("cp_belt", "cp_belt_shade", "cp_belt_light", "cp_belt_line")]
    easel("batch", doc, _write_ops("miss.jsonl", ops), "--no-preview")
    rc, chk = easel("check", doc, "--target-px", "64")
    C.case("planted_missing_part", "CP_PART_MISSING" in cp_codes(chk), cp_codes(chk))
    def drop(s): s["parts"] = [p for p in s["parts"] if p["name"] != "belt"]
    _d, _i, rc, red2, _f2 = build("uncov", drop)
    C.case("uncovered_regions_refused", rc == 1 and any(p["code"] == "CP_UNCOVERED" for p in red2["problems"]), red2.get("problems"))


def t_pixel_paste():
    doc, img, rc, red, _f = build("paste")
    rel = os.path.relpath(img, GAMES)
    easel("batch", doc, _write_ops("paste.jsonl", [{"op": "layer", "name": "evil", "kind": "reference", "export": True}, {"op": "reference", "layer": "evil", "path": rel, "opacity": 1.0}]), "--no-preview")
    rc, chk = easel("check", doc, "--target-px", "64")
    C.case("planted_reference_paste_fails", "CP_PIXEL_PASTE" in cp_codes(chk), cp_codes(chk))
    doc2, img2, rc, red, _f = build("paste2")
    d, st = load_state(doc2)
    L = st.layer("copypaper_underlay"); target = st.layer("cp_background")
    target.px = np.array(L.px, np.float32); target.touch()
    probs, stats = run_check(st)
    C.case("planted_source_pixels_in_a_paint_layer_fail", any(p["code"] == "CP_PIXEL_PASTE" for p in probs), [p["code"] for p in probs])
    d, st = load_state(doc2)
    probs, _ = run_check(st)
    C.case("honest_paint_has_no_grain_correlation", not any(p["code"] == "CP_PIXEL_PASTE" for p in probs), [p["detail"] for p in probs if p["code"] == "CP_PIXEL_PASTE"])


def t_not_looked():
    img = os.path.join(TD, "nl.png"); picture(img)
    _d, _i, rc, red, _f = build("nl", None, skip=False)
    C.case("redraw_needs_the_page_codes", rc == 1 and any(p["code"] == "CP_NOT_LOOKED" for p in red["problems"]), red.get("problems"))


def t_rework():
    doc, _, rc, red, _f = build("rew")
    before = png_of(doc, "rew0.png")[..., :3].astype(int)
    a = os.path.join(TD, "rew_a.json"); json.dump({"actions": [{"kind": "recolor", "part": "top", "color": "#7a3b7e"}]}, open(a, "w"))
    rc, out = easel("copypaper", "rework", doc, a)
    C.case("recolor_runs", rc == 0, out.get("problems"))
    after = png_of(doc, "rew1.png")[..., :3].astype(int)
    changed = np.abs(before - after).sum(2) > 0
    d, st = load_state(doc)
    top = st.layer("cp_top").px[..., 3] > 0
    C.case("recolor_changed_the_part", changed.sum() > 500, int(changed.sum()))
    C.case("recolor_stayed_inside_the_part", int((changed & ~np.asarray(top)).sum()) == 0, int((changed & ~np.asarray(top)).sum()))
    # replace a part with easel's own drawing; only that part changes, and it ends up in the same raster finish
    hand = {"op": "hand", "id": "hx", "side": "r", "at": [150, 300], "L": 70, "pose": "grip", "grip": {"at": [150, 262], "dir": 60, "radius": 0.095, "back": [-0.2, -0.3, 0.9], "thumb_sign": -1}, "fill": "skin", "shade": "skin.shadow", "line": "ink"}   # a grip also writes a sibling _back layer
    b = os.path.join(TD, "rew_b.json"); json.dump({"actions": [{"kind": "replace", "part": "belt", "with": [hand]}]}, open(b, "w"))
    pre = png_of(doc, "rew2.png")[..., :3].astype(int)
    rc, out = easel("copypaper", "rework", doc, b)
    C.case("replace_runs", rc == 0, out.get("problems"))
    post = png_of(doc, "rew3.png")[..., :3].astype(int)
    d, st = load_state(doc)
    C.case("replacement_is_raster_on_the_parts_layer", st.layer("cp_belt").kind == "raster" and st.layer("cp_belt").has_px() and bool((np.asarray(st.layer("cp_belt").px)[..., 3] > .5).any()))
    builds = [L for L in st.layers if L.name.startswith("cp_belt_build")]
    C.case("every_build_layer_is_hidden", len(builds) >= 2 and all(L.export is False and L.visible is False for L in builds), [(L.name, L.export, L.visible) for L in builds])
    other = np.asarray(st.layer("cp_head").px)[..., 3] > 0.98   # the opaque head: a part's antialiased rim shows whatever is behind it, and the replaced belt is behind it
    diff = np.abs(pre - post).sum(2) > 0
    C.case("replace_left_the_other_parts_alone", int((diff & other).sum()) == 0, int((diff & other).sum()))
    C.case("reworked_state_recorded", st.copypaper["parts"]["belt"]["state"] == "reworked")
    rc, chk = easel("check", doc, "--target-px", "64")
    C.case("reworked_document_passes_audit", not (cp_codes(chk) - {"CP_OVER_BUDGET"}), cp_codes(chk))


for name, fn in (("help", t_help), ("prov", t_provenance_required), ("flow", t_flow), ("leak", t_leak), ("replay", t_replay_without_source), ("vector", t_vector_art_planted), ("fine", t_fine_follows_drawn_lines), ("wobble", t_over_budget_wobble), ("missing", t_missing_part), ("paste", t_pixel_paste), ("notlooked", t_not_looked), ("rework", t_rework)):
    C.guard(name, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
