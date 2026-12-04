"""pen selftest: the good drawings must pass, every planted defect MUST FAIL with the right code."""
import json, math, os, re, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pen, critique  # noqa: E402

PAL = {"ink": "#1d1520", "plum": "#8a4f9e", "cream": "#f2e3c4"}


def scene(parts, weights=None, silhouette=True):
    return {"pen": 1, "w": 200, "h": 200, "seed": 2, "palette": PAL, "weights": weights or {}, "silhouette": silhouette, "parts": parts}


BODY = {"id": "body", "shape": {"type": "blob", "points": [[60, 60], [140, 55], [160, 140], [100, 172], [44, 140]], "wobble": 1.0},
        "fill": "plum", "shade": {"cel": 0.3, "deep": 0.1, "highlight": "spec"}, "hatch": {"where": "deep", "spacing": 4}}
BELLY = {"id": "belly", "shape": {"type": "ellipse", "c": [100, 125], "r": [30, 24]}, "fill": "cream", "shade": {"cel": 0.25}, "line": "detail"}
BROW = {"id": "brow", "stroke": {"points": [[78, 88], [96, 82], [116, 86]], "weight": "inner", "pressure": [0.5, 1, 0.6]}}


def write(td, name, sc):
    d = pen.scene_to_drawing(sc); p = os.path.join(td, name + ".svg"); open(p, "w").write(d.svg()); return p, d


def codes(r): return {p["code"] for p in r["problems"] if p.get("severity") == "FAIL"}


def run():
    td = tempfile.mkdtemp(prefix="pen_selftest_"); cases = []

    def case(name, ok, detail=""):
        cases.append({"case": name, "ok": bool(ok), "detail": str(detail)[:400]})

    # 1 brushes produce valid, non-empty geometry; tapers make the ends thinner than the middle
    for b in ("ink", "marker", "dry", "pencil"):
        g = pen.brush_stroke([(10, 10), (60, 30), (110, 12)], 6, b, seed=3)
        case(f"brush_{b}", g and all(x.is_valid and not x.is_empty for x, _ in g), f"{len(g)} pieces")
    w = pen.taper_profile([0, 0.5, 1])
    case("taper_profile", w[0] < 0.2 and w[2] < 0.2 and w[1] > 0.9, str(w))
    t, info = pen.tube([(0, 0), (40, 0), (40, 40)], [20, 16, 12])
    case("tube_bend", t.is_valid and info["bends"][0]["angle"] < 100, f"bend {info['bends'][0]['angle']:.0f}")
    pal = pen.Palette({"red": "#c03030"}); r = pal.c["red"]
    lum = lambda h: sum(pen._hex(h))
    case("ramp_order", lum(r["deep"]) < lum(r["shadow"]) < lum(r["base"]) < lum(r["light"]) < lum(r["highlight"]), json.dumps(r))

    # 2 a good drawing passes lint
    good, d = write(td, "good", scene([BODY, BELLY, {"id": "ao", "occlusion": {"behind": "body", "front": "belly", "radius": 5}}, BROW]))
    rg = critique.lint(good, d.pal.colors())
    case("good_lint_pass", not codes(rg), str(codes(rg)))
    txt = open(good).read()
    case("svg_plain_paths", not re.search(r"<(clipPath|mask|filter|linearGradient|radialGradient|text|use|image)\b", txt))

    # 3 planted: no line-weight hierarchy (every line the same weight)
    flat, d2 = write(td, "flat", scene([dict(BODY, line=2.6), dict(BELLY, line=2.6)], weights={"outer": 2.6, "inner": 2.6, "detail": 2.6}))
    case("planted_no_hierarchy_FAILS", "LINE_NO_HIERARCHY" in codes(critique.lint(flat, d2.pal.colors())))

    # 4 planted: off-palette colour
    off = os.path.join(td, "off.svg"); open(off, "w").write(txt.replace(d.pal.get("cream"), "#00ff00"))
    case("planted_palette_off_FAILS", "PALETTE_OFF" in codes(critique.lint(off, d.pal.colors())))
    r = pen.scene_to_drawing(scene([dict(BELLY, fill="#123456")]))
    case("planted_scene_palette_lock_FAILS", any(p["code"] == "PALETTE_OFF" for p in r.problems))

    # 5 planted: near-miss (a stroke stopping ~1 unit short of the body contour)
    nm, d3 = write(td, "nm", scene([BODY, {"id": "whisker", "stroke": {"points": [[18, 100], [31, 100], [43.5, 100]], "weight": 2.2, "taper": [0.0, 0.0]}}]))
    rn = critique.lint(nm, d3.pal.colors())
    case("planted_near_miss_FAILS", "NEAR_MISS" in codes(rn), str(rn["stats"].get("near_misses")))

    # 6 planted: tangent (two separate shapes just kissing)
    tg, d4 = write(td, "tg", scene([{"id": "a", "shape": {"type": "ellipse", "c": [70, 100], "r": 30}, "fill": "plum"},
                                    {"id": "b", "shape": {"type": "ellipse", "c": [130.6, 100], "r": 30}, "fill": "cream"}]))
    case("planted_tangent_FAILS", "TANGENT" in codes(critique.lint(tg, d4.pal.colors())))

    # 7 planted: Illustrator/onion-hostile markup
    cp = os.path.join(td, "clip.svg")
    open(cp, "w").write(txt.replace("</svg>", '<defs><clipPath id="c"><rect width="9" height="9"/></clipPath></defs></svg>'))
    case("planted_clip_path_FAILS", "COMPAT" in codes(critique.lint(cp)))

    # 8 critique: the drawing against its own render passes; distortions and recolours FAIL
    ref = os.path.join(td, "ref.png")
    subprocess.run([critique.RESVG, "--zoom", "2", good, ref], check=True, capture_output=True)
    same = critique.critique(good, ref, os.path.join(td, "same.png"))
    case("critique_self_PASS", same["iou"] > 0.96 and not codes(same), f"iou {same['iou']} {codes(same)}")
    case("critique_overlay_written", os.path.exists(os.path.join(td, "same.png")))
    b2 = json.loads(json.dumps(BODY)); b2["shape"]["scale"] = [1.0, 0.62]; b2["shape"]["origin"] = [100, 172]
    squash, _ = write(td, "squash", scene([b2, BELLY, BROW]))
    rs = critique.critique(squash, ref, os.path.join(td, "squash.png"))
    case("planted_squash_FAILS", rs["result"] == "FAIL" and ({"PROPORTION", "SILHOUETTE_IOU", "REGION_MASS"} & codes(rs)),
         f"iou {rs['iou']} {codes(rs)}")
    rec = os.path.join(td, "recol.svg"); open(rec, "w").write(txt.replace(d.pal.get("plum"), "#3f9a40"))
    rr = critique.critique(rec, ref, os.path.join(td, "recol.png"))
    case("planted_recolour_FAILS", "PALETTE_DEVIATION" in codes(rr), str(rr.get("palette"))[:200])

    # 9 parametric brush presets (CSP-style effectors) + vector cleanup
    import brushes
    for n in brushes.builtins():
        pre = brushes.load(n)
        g = brushes.paint(pre, [(10, 20), (60, 5), (120, 25), (170, 10)], pressure=[0.2, 1, 0.8, 0.3], seed=1, color="#1d1520")
        case(f"preset_{n}", not brushes.validate(pre) and g and all(x.is_valid and not x.is_empty for x, _, _ in g), f"{len(g)} pieces")
    lo = brushes.paint("g_pen", [(0, 0), (50, 0), (100, 0)], pressure=[0.2, 0.2, 0.2])[0][0].area
    hi = brushes.paint("g_pen", [(0, 0), (50, 0), (100, 0)], pressure=[1, 1, 1])[0][0].area
    case("pressure_effector_widens", hi > 1.5 * lo, f"{lo:.0f} -> {hi:.0f}")
    case("planted_bad_effector_FAILS", bool(brushes.validate({"size_effector": {"wind": [[0, 0], [1, 1]]}})))
    st = [{"points": [[0, 0], [10, 0.1], [20, 0], [20, 10]], "widths": [1, 1, 1, 1]}, {"points": [[21.5, 20], [40, 20]]}, {"points": [[50, 50], [50.5, 50]]}]
    cl = brushes.cleanup(st, [{"op": "dust", "min_length": 2}, {"op": "simplify"}, {"op": "connect", "dist": 2}])
    case("cleanup_dust_simplify_connect", len(cl) == 2 and [20, 10] in cl[0]["points"] and len(cl[0]["points"]) == 3, json.dumps(cl)[:160])
    pin = brushes.pinch({"points": [[0, 0], [10, 0], [20, 0]]}, [10, 6], 0.8, 8)
    case("cleanup_pinch", pin["points"][1][1] > 2 and pin["points"][1][1] > 3 * pin["points"][0][1], str(pin["points"]))

    # 10 MANUAL_SPEC P1 (CSP behaviour, our code). Each planted defect must be detected / fixed.
    import random as _r
    from shapely.geometry import LineString as _LS, Point as _Pt
    inp = {"pressure": np.array([0.1, 0.3]), "tilt": np.array([0.5, 0.5]), "velocity": np.array([0.5, 0.5])}
    fl = brushes.effector({"min": 0.4, "pressure": [[0, 0], [1, 1]]}, inp, _r.Random(1))
    cl = brushes.effector({"min": 0.4, "pressure": [[0, 0], [1, 1]], "min_mode": "clamp"}, inp, _r.Random(1))
    case("effector_min_is_floor_not_plateau", fl[1] - fl[0] > 0.1 and abs(cl[1] - cl[0]) < 1e-9, f"floor {fl} clamp(planted) {cl}")
    t = np.linspace(0, 1, 201)
    tm = brushes.taper_mults(t, 100, {"in": 10, "out": 20, "targets": ["size", "opacity"], "min": {"size": 0.05, "opacity": 0.3}}, 0.5)
    case("taper_per_target_minimums", abs(tm["size"][-1] - 0.05) < 0.02 and abs(tm["opacity"][-1] - 0.3) < 0.02, (tm["size"][-1], tm["opacity"][-1]))
    fd = brushes.taper_mults(t, 100, {"unit": "fade", "out": 40, "targets": ["size"], "min": {"size": 0.1}}, 0)["size"]
    case("taper_fade_falls_then_holds", fd[0] > 0.99 and np.all(np.diff(fd) <= 1e-9) and np.allclose(fd[100:], 0.1, atol=1e-3), fd[[0, 40, 80, 120]])
    slow = brushes.taper_mults(t, 100, {"out": 15, "by_speed": 1.5}, 0.1)["size"]; fast = brushes.taper_mults(t, 100, {"out": 15, "by_speed": 1.5}, 1.0)["size"]
    case("taper_longer_when_fast", fast[180] < slow[180] - 0.05, (slow[180], fast[180]))
    line = [(0, 0), (20, 0), (40, 0), (60, 0), (80, 0)]
    P1, pr1 = brushes.follow_through(line, [1, 1, 0.9, 0.6, 0.2], {"length": 10})
    P2, _ = brushes.follow_through(line, [1, 1, 1, 1, 1], {"length": 10})
    case("follow_through_only_when_pressure_falls", len(P1) > len(line) and P1[-1][0] > 85 and pr1[-1] < 0.05 and len(P2) == len(line), (len(P1), P1[-1]))
    circ = [(50 + 30 * math.cos(a), 50 + 30 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 60)]
    def rad(Q): Q = np.asarray(Q); return float(np.hypot(*(Q - [50, 50]).T)[5:-5].mean())
    lap = np.asarray(circ, float).copy()
    for _ in range(8): lap[1:-1] = lap[1:-1] + ((lap[:-2] + lap[2:]) / 2 - lap[1:-1]) * 0.5   # the OLD shrinking pass
    tau = brushes.stabilize(np.asarray(circ), 0.6, 0, np.zeros(60)); pc = brushes.post_correct(circ, 0.6, 35)
    case("planted_laplacian_shrinks_taubin_and_postcorrect_dont", rad(lap) < 29.6 and abs(rad(tau) - 30) < 0.25 and abs(rad(pc) - 30) < 0.3,
         (rad(lap), rad(tau), rad(pc)))
    sq = [(0, 0)] + [(x, 0) for x in range(5, 50, 5)] + [(50, 0)] + [(50, y) for y in range(5, 50, 5)] + [(50, 50)]
    pcs = brushes.post_correct(sq, 0.8, 35)
    case("post_correct_keeps_sharp_corner", min(np.hypot(*(np.asarray(pcs) - [50, 0]).T)) < 1e-6, "corner kept exactly")
    others = [[(0, 0), (40, 0)]]
    mp, info = brushes.magnet([(41.5, 1.5), (60, 30)], others, 2.5)
    case("magnet_snaps_end_to_existing_end", np.allclose(mp[0], [40, 0]) and info[0]["to"] == "end", info)
    mg = brushes.connect_ends([{"id": "a", "points": [[0, 0], [20, 0]], "widths": [1, 2]}, {"id": "b", "points": [[21, 0.3], [40, 0]], "widths": [2, 1]}], 2, merge=True)
    case("connect_merge_makes_one_stroke", len(mg) == 1 and len(mg[0]["points"]) == 4 and min(mg[0]["widths"][1:3]) >= 2, mg)
    cross = [{"points": [[0, 10], [42, 10]]}, {"points": [[40, 0], [40, 30]]}]
    tr = brushes.trim(cross, overshoot=3)
    case("trim_overshoot_cut_to_intersection", abs(tr[0]["points"][-1][0] - 40) < 1e-6 and tr[1]["points"] == cross[1]["points"], tr[0]["points"][-1])
    tr2 = brushes.trim([{"points": [[0, 10], [60, 10]]}, {"points": [[20, 0], [20, 20]]}, {"points": [[40, 0], [40, 20]]}], at=[30, 10])
    case("trim_at_removes_segment_between_crossings", len(tr2) == 4 and sorted(round(p[0]) for s in tr2[:2] for p in (s["points"][0], s["points"][-1])) == [0, 20, 40, 60], [s["points"] for s in tr2[:2]])
    st0 = {"points": [[x, 0] for x in range(0, 101, 5)], "widths": [2.0] * 21}
    pn = brushes.pinch(st0, grab=[50, 0], to=[50, 10], fix="both")
    case("pinch_is_grab_drag_with_fixed_ends", abs(pn["points"][10][1] - 10) < 1e-6 and pn["points"][0][1] == 0 and pn["points"][-1][1] == 0, pn["points"][10])
    tip = {"points": [[0, 0], [10, 0], [20, 0]], "widths": [0.0, 2.0, 0.0]}
    case("width_add_rounds_tips_scale_keeps_points", brushes.line_width(tip, "add", 1.0, 0)["widths"][0] == 1.0 and brushes.line_width(tip, "scale", 2.0, 0)["widths"][0] == 0.0)
    spn = brushes.line_width(st0, "scale", 2.0, 0, span=[0.0, 0.3])
    case("width_span_only_changes_span", spn["widths"][0] > 3.5 and abs(spn["widths"][-1] - 2) < 1e-6)
    op = brushes.render_centreline(brushes.set_opacity(st0, [[0, 1], [1, 0.1]]))
    case("per_point_opacity_renders_bands", len({round(o, 2) for _, _, o in op}) >= 4, len(op))
    pre = {"mode": "ribbon", "size": 10, "texture": {"density": 0.35, "scale": 1.5}}
    a = brushes.paint(pre, [(0, 20), (60, 20)], seed=1)[0][0]; b = brushes.paint(pre, [(20, 20), (80, 20)], seed=99)[0][0]
    ov = _Pt(40, 20).buffer(4)
    case("paper_grain_is_canvas_fixed", a.intersection(ov).symmetric_difference(b.intersection(ov)).area < 0.05, "shared holes in the overlap")
    prs = dict(pre, texture=dict(pre["texture"], space="stroke"))
    a2 = brushes.paint(prs, [(0, 20), (60, 20)], seed=1)[0][0]; b2 = brushes.paint(prs, [(20, 20), (80, 20)], seed=99)[0][0]
    case("planted_per_stroke_grain_differs", a2.intersection(ov).symmetric_difference(b2.intersection(ov)).area > 0.5)
    ed = brushes.paint(dict(pre, texture={"density": 0.6, "scale": 1.0, "mode": "edge", "edge_band": 2.0}), [(0, 20), (60, 20)], seed=1)[0][0]
    core = _LS([(5, 20), (55, 20)]).buffer(1.5)
    case("texture_edge_mode_keeps_core_solid", core.difference(ed).area < 0.05 and pen.variable_outline([(0, 20), (60, 20)], [10, 10]).area - ed.area > 1, core.difference(ed).area)
    stp = brushes.paint({"mode": "stamp", "size": 10, "interval": 0.6, "texture": {"density": 0.5, "space": "stamp"}}, [(0, 20), (60, 20)], seed=2)
    case("texture_per_stamp_moves_with_stamp", stp and stp[0][0].area > 0)

    fails = [c for c in cases if not c["ok"]]
    return {"tool": "pen.selftest", "result": "FAIL" if fails else "PASS", "cases": cases, "dir": td,
            "problems": [{"code": "SELFTEST", "where": c["case"], "detail": c["detail"], "fix": "pen regression", "severity": "FAIL"} for c in fails],
            "next_actions": []}


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
