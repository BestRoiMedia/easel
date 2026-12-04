#!/usr/bin/env python3
"""Phase 27: expressive marks (channels, ends, overshoot, local correction, stabilisation, family spread, resolution independence) and rough-to-clean inking
(correspondence, classes, weights by class/contact/light/material, selection, omissions, joins, duplicate and hidden edges, colours, output-size inspection,
lost-character detection). Planted defects: an over-cleaned drawing, a straightened line, a uniform line. Inputs are varied; a pass here says the rules ran, not that the picture is good."""
import hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, ink as INK, gestures as GS, cleanup as CL, render as R, ops as OPS  # noqa: E402
from core import BadOp, Doc, pen  # noqa: E402
from shapely.geometry import Polygon, Point  # noqa: E402

C = Cases("easel.test_cleanup"); TD = scratch("easel_clean_"); n = [0]
PAL = {"ink": "#1b1820", "red": "#b03030", "rough": "#7a6a5a"}


def mk(ops, w=240, h=240, ppu=2, engine_level=None):
    n[0] += 1; d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 7, engine_level=engine_level)
    for op in [{"op": "palette", "colors": PAL}] + ops: d.append(op)
    return d


def wave(n_k=12, L=240.0, amp=10.0):
    return [[20 + L * i / (n_k - 1), 100 + amp * math.sin(i * 1.3) + 3 * math.cos(i * 2.1)] for i in range(n_k)]


def retrace(pts, rnd, passes=3, scatter=1.0, over=(1.5, 4.0)):
    """sketchy passes over one intended line (the same recipe the rough drawings use)"""
    D = np.asarray(pen.catmull_rom([tuple(p) for p in pts], samples=14, tension=0.4) if len(pts) > 2 else pts, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(D, axis=0).T))]); u = np.arange(0, s[-1], 1.0)
    D = np.stack([np.interp(u, s, D[:, 0]), np.interp(u, s, D[:, 1])], 1); out = []
    for p in range(passes):
        d = np.gradient(D, axis=0); N = np.stack([-d[:, 1], d[:, 0]], 1); N /= np.hypot(*N.T)[:, None] + 1e-9
        t = np.arange(len(D)) / 10.0; a, ph = rnd.uniform(-scatter, scatter), rnd.uniform(0, 6.28)
        Q = D + N * (a * np.sin(t * .35 + ph) + .3 * np.sin(t * 1.7 + ph))[:, None]
        ov0, ov1 = rnd.uniform(*over), rnd.uniform(*over)
        Q = np.vstack([Q[0] - (Q[3] - Q[0]) / (np.hypot(*(Q[3] - Q[0])) or 1) * ov0, Q, Q[-1] + (Q[-1] - Q[-4]) / (np.hypot(*(Q[-1] - Q[-4])) or 1) * ov1])
        out.append(Q.tolist())
    return out


def rough_set(lines, seed=3, **kw):
    r = random.Random(seed); out = []
    for name, pts, extra in lines:
        for i, Q in enumerate(retrace(pts, r, **kw)):
            out.append(dict({"id": f"{name}_{i}", "points": Q}, **extra))
    return out


BOX = [("top", [[60, 50], [120, 44], [190, 52]], {}), ("right", [[192, 54], [200, 130], [194, 210]], {}), ("bottom", [[194, 212], [128, 218], [58, 210]], {}), ("left", [[58, 208], [50, 130], [60, 52]], {}),
       ("seam", [[124, 46], [130, 120], [126, 216]], {}), ("fold", [[70, 90], [100, 110], [118, 104]], {}), ("spot", [[150, 150], [158, 150]], {})]
POTS = [("rim", [[80, 60], [160, 52], [240, 60]], {}), ("rim2", [[80, 74], [160, 84], [240, 74]], {}), ("l", [[80, 60], [84, 160], [110, 250]], {}), ("r", [[240, 60], [236, 160], [210, 250]], {}),
        ("b", [[110, 250], [160, 262], [210, 250]], {}), ("crease", [[120, 100], [150, 150], [150, 200]], {})]


def channels():
    base = {"points": wave(), "family": "structural", "weight": 2.0, "accel": 0.0, "decel": 0.0, "irregular": 0.0, "speed_thin": 0.0, "start": "none", "end": "none"}
    def w(m): return np.asarray(GS.synth_mark(dict(base, **m), 5)["widths"], float)
    def o(m): return np.asarray(GS.synth_mark(dict(base, **m), 5)["opacity"], float)
    w0 = w({})
    C.case("width_is_the_authored_weight", abs(float(np.median(w0)) - 2.0) < 0.01, float(np.median(w0)))
    K = GS.mark_resolve(base)["knots"]; K2 = [dict(k, w=1.6 if i == 5 else 1.0) for i, k in enumerate(K)]
    C.case("knot_width_changes_only_its_neighbourhood", w({"knots": K2}).max() > 2.9 and abs(float(w({"knots": K2})[0]) - 2.0) < 0.01)
    C.case("tilt_widens_and_pales", w({"tilt": 1.0}).mean() > w0.mean() * 1.2 and o({"tilt": 1.0}).mean() < o({}).mean())
    C.case("rotation_changes_the_nib", abs(float(np.mean(w({"nib": 0.8, "rotation": 0}) - w({"nib": 0.8, "rotation": 90})))) > 0.05 or float(np.std(w({"nib": 0.8}))) > float(np.std(w0)) + 0.1)
    C.case("opacity_channel", o({"opacity": 0.4}).max() <= 0.41)
    C.case("accel_thickens_the_slow_start", w({"accel": 1.0, "speed_thin": 0.3})[:6].mean() > w({"accel": 0.0, "speed_thin": 0.3})[:6].mean() * 1.05)
    s = GS.synth_mark(dict(base, overshoot=[0, 5], follow={"len": 8, "turn": 40}), 5); P = np.asarray(s["points"]); end = P[-1]
    plain = np.asarray(GS.synth_mark(base, 5)["points"])[-1]
    C.case("overshoot_and_follow_extend_past_the_last_knot", float(np.hypot(*(end - plain))) > 6)
    C.case("all_channels_same_length", len({len(s[k]) for k in ("points", "widths", "opacity", "tilt", "rotation", "speed", "pressure", "on")}) == 1)
    fams = {f: GS.synth_mark({"points": wave(), "family": f}, 7) for f in GS.FAMILIES}
    wid = {f: float(np.median(v["widths"])) for f, v in fams.items()}
    C.case("four_mark_types_differ", wid["broad"] > wid["structural"] > wid["tentative"] > wid["accent"], wid)
    C.case("tentative_is_pale", float(np.mean(fams["tentative"]["opacity"])) < 0.6)


def ends():
    base = {"points": wave(), "family": "structural", "weight": 2.0, "irregular": 0.0, "accel": 0.0, "decel": 0.0, "speed_thin": 0.0, "taper": [10.0, 10.0]}
    def s(kind): return GS.synth_mark(dict(base, start=kind, end=kind), 3)
    w = {k: np.asarray(s(k)["widths"]) for k in ("taper", "blunt", "fade", "broken", "tuck", "hairline")}
    C.case("taper_comes_to_a_point", w["taper"][0] < 0.25 and w["taper"][-1] < 0.25, float(w["taper"][0]))
    C.case("blunt_keeps_most_of_the_width", 1.2 < w["blunt"][0] < 1.6, float(w["blunt"][0]))   # lines.json tip_over_median 0.68
    C.case("fade_is_opacity", np.asarray(s("fade")["opacity"])[0] < 0.1 and w["fade"][0] > 1.0)
    br = s("broken"); C.case("broken_has_gaps", not all(br["on"]) and len(GS.mark_centrelines(br)) >= 3, len(GS.mark_centrelines(br)))
    C.case("broken_gaps_differ_between_marks", GS.synth_mark(dict(base, start="broken", end="broken", seed=1), 0)["on"] != GS.synth_mark(dict(base, start="broken", end="broken", seed=2), 0)["on"])
    C.case("hairline_is_width_only", w["hairline"][0] < 0.25 and float(min(s("hairline")["opacity"])) > 0.95)
    C.case("tuck_narrows_into_the_join", w["tuck"][0] < 1.0 < w["tuck"][20])


def local():
    m = {"points": wave(14), "family": "contour", "weight": 2.0, "irregular": 0.3, "bow": 0.01, "seed": 11}
    a = GS.synth_mark(m); new, changed = GS.correct_mark(m, knots={"k6": {"dp": [3.0, -6.0], "w": 1.3}}); b = GS.synth_mark(new)
    sa, sb = np.asarray(a["span"]), np.asarray(b["span"])
    def part(s, key, j): return np.asarray(s[key])[np.asarray(s["span"]) == j]
    same_geo = all(np.array_equal(part(a, "points", j), part(b, "points", j)) for j in range(sa.max() + 1) if j not in changed)
    def guarded(key):   # width settles within 5 samples of the changed spans (the speed estimate looks 4 samples sideways)
        for j in range(sa.max() + 1):
            if j in changed: continue
            x, y = part(a, key, j), part(b, key, j); g = 5 if (j - 1 in changed or j + 1 in changed) else 0
            if not np.array_equal(x[g:-g or None], y[g:-g or None]): return False
        return True
    C.case("correct_changes_only_listed_spans", changed == [4, 5, 6, 7], changed)
    C.case("untouched_spans_geometry_identical", same_geo)
    C.case("untouched_spans_width_identical_outside_guard", guarded("widths"))
    C.case("edited_span_really_moved", not np.array_equal(part(a, "points", 5), part(b, "points", 5)))
    # the same through the op: only pixels near the correction change
    d = mk([{"op": "layer", "name": "ink", "kind": "vector"}, {"op": "mark", "id": "m", "layer": "ink", "points": wave(14), "family": "contour", "weight": 2.0, "irregular": 0.3, "seed": 11}], 300, 200, 3)
    st0 = d.state(keep=False); im0 = R.composite(st0)[..., 3].copy()
    d.append({"op": "mark_fix", "target": "m", "knots": {"k6": {"dp": [3, -6]}}}); st1 = d.state(keep=False); im1 = R.composite(st1)[..., 3]
    ys, xs = np.where(np.abs(im0 - im1) > 0.02); span = (xs.max() - xs.min()) / 3.0 if xs.size else 0
    C.case("op_change_is_local_in_pixels", xs.size > 0 and span < 110, f"changed x span {span:.1f} units of 300")
    # knot span replacement and local smoothing
    m2, ch = GS.correct_mark(m, span=[0.4, 0.6], points=[[110, 140], [130, 150], [150, 140]])
    C.case("span_replace_keeps_outer_knots", GS.mark_resolve(m2)["knots"][0]["p"] == GS.mark_resolve(m)["knots"][0]["p"] and len(GS.mark_resolve(m2)["knots"]) != 14)
    try: GS.correct_mark(m, knots={"nope": {"p": [0, 0]}}); ok = False
    except BadOp as e: ok = "no knot" in str(e)
    C.case("unknown_knot_refused", ok)


def stabilise():
    rnd = random.Random(2); L = []
    shapes = [[[20 + 6 * i, 100 + 40 * math.sin(i / 6.0)] for i in range(60)], [[100 + 70 * math.cos(i / 9.5), 100 + 50 * math.sin(i / 9.5)] for i in range(50)], [[20 + 7 * i, 80 + (i % 26) * 3.2] for i in range(48)]]   # third is a zig-zag: corners must survive
    for k, s in enumerate(shapes):
        P = np.asarray(s, float); N = np.stack([rnd.uniform(-1, 1) * .7 * np.sin(np.arange(len(P)) * 1.9) for _ in (0, 1)], 1); noisy = P + N
        S = GS.stabilize_gesture(noisy, 0.6)
        cmp = GS.gesture_compare(P, S); rough = float(np.hypot(*np.diff(noisy, 2, axis=0).T).mean()); smooth = float(np.hypot(*np.diff(S, 2, axis=0).T).mean())
        L.append((cmp["sim"], smooth < rough * 0.8, float(np.hypot(*(S[0] - noisy[0])) + np.hypot(*(S[-1] - noisy[-1])))))
    C.case("stabilise_keeps_gesture_on_three_strokes", all(a > 0.7 for a, _, _ in L), [round(a, 2) for a, _, _ in L])
    C.case("stabilise_removes_shake", all(b for _, b, _ in L))
    C.case("stabilise_pins_the_ends", all(c < 1e-6 for _, _, c in L))
    P = np.asarray(shapes[2], float); kink = int(np.argmax(np.diff(P[:, 1]) < -40))   # the first reset of the zig-zag
    S = GS.stabilize_gesture(P + 0.0, 0.9); drift = float(np.hypot(*(S[kink] - P[kink])))
    C.case("corner_survives_stabilise", drift < 1.0, drift)


def families():
    strokes = [{"points": wave()} for _ in range(50)]; ms = GS.family_marks(strokes, "structural", seed=9)
    wt = np.asarray([m["weight"] for m in ms]); taper = np.asarray([m["taper"][1] for m in ms]); ends_ = [m.get("end") for m in ms]
    syn = [GS.synth_mark(m) for m in ms]
    peak = np.asarray([int(np.argmax(np.asarray(s["widths"]))) / len(s["widths"]) for s in syn])
    C.case("family_spread_measured", 0.08 < wt.std() / wt.mean() < 0.3 and taper.std() > 0.2 and peak.std() > 0.08, f"weight cv {wt.std() / wt.mean():.3f}, taper sd {taper.std():.2f}, peak sd {peak.std():.3f}")
    share = ends_.count("taper") / 50
    C.case("taper_share_is_the_measured_mix", 0.3 <= share <= 0.45, share)   # lines.json 30-45%
    C.case("no_two_neighbours_equal", all((a["weight"], a["taper"]) != (b["weight"], b["taper"]) for a, b in zip(ms, ms[1:])))
    C.case("family_deterministic", json.dumps(GS.family_marks(strokes, "structural", seed=9), sort_keys=True) == json.dumps(ms, sort_keys=True))
    C.case("family_seed_changes", GS.family_marks(strokes, "structural", seed=10)[3]["weight"] != ms[3]["weight"])


def resolution():
    from PIL import Image
    m = {"op": "mark", "id": "m", "layer": "ink", "points": wave(10, 180, 12), "family": "broad", "weight": 3.0, "seed": 4}
    def render(ppu):
        d = mk([{"op": "layer", "name": "ink", "kind": "vector"}, m], 220, 200, ppu); return R.composite(d.state(keep=False))[..., 3]
    A = render(1); B = render(2); C4 = render(4)
    down = lambda X, k: np.asarray(Image.fromarray((X * 255).astype(np.uint8)).resize((X.shape[1] // k, X.shape[0] // k), Image.BOX), float) / 255.0
    d12 = float(np.abs(A - down(B, 2)).mean()); d24 = float(np.abs(down(B, 2) - down(C4, 4)).mean()); ink = float(A.mean())
    C.case("same_mark_at_ppu_1_2_4", d12 < 0.25 * ink and d24 < 0.15 * ink, f"ppu1-2 {d12:.4f}, ppu2-4 {d24:.4f}, ink {ink:.4f}")
    C.case("deterministic_mark", GS.synth_mark({"points": wave(), "family": "broad"}, 5) == GS.synth_mark({"points": wave(), "family": "broad"}, 5))


def local_contour():
    # one node of a path moves; the classic ring regenerates everywhere, the per-span contour only near the node
    nodes = [[60, 40], [120, 28], [190, 44], [228, 100], [222, 170], [170, 226], [100, 234], [46, 190], [30, 110]]
    def blob(pts): return Polygon(pen.catmull_rom([tuple(p) for p in pts], closed=True, samples=24, tension=0.4))
    g0 = blob(nodes); nodes2 = [list(p) for p in nodes]; nodes2[3] = [234, 112]; g1 = blob(nodes2)
    L0, r0 = INK.ink_outline_local(g0, 1.6, (-0.6, -0.8), 0.0, 17); L1, r1 = INK.ink_outline_local(g1, 1.6, (-0.6, -0.8), 0.0, 17)
    C.case("contour_span_cache_reuses_spans", r1["reused"] > r1["spans"] * 0.4, r1)   # a moved Catmull-Rom node changes 4 of the 9 spans of this ring
    P0 = pen.ink_outline(g0, 1.6, (-0.6, -0.8), 0.0, 17); P1 = pen.ink_outline(g1, 1.6, (-0.6, -0.8), 0.0, 17)
    node = Point(*nodes2[3]); far = g0.union(g1).buffer(4).difference(node.buffer(175))
    diff_local = L0.symmetric_difference(L1).intersection(far).area; diff_ring = P0.symmetric_difference(P1).intersection(far).area
    C.case("per_span_contour_leaves_far_ink_identical", diff_local < 1e-3, f"far diff {diff_local:.5f}")
    C.case("old_ring_outline_changes_everywhere", diff_ring > 0.3, f"far diff {diff_ring:.3f} units^2 (why the op exists)")
    # through a real op, on a real shape item: pixels
    S = lambda pts: {"op": "shape", "id": "b", "layer": "col", "shape": {"type": "poly", "points": pts}, "fill": "red"}
    def px(pts):
        d = mk([{"op": "layer", "name": "col", "kind": "vector"}, {"op": "layer", "name": "ink", "kind": "vector"}, S(pts), {"op": "ink_contour", "id": "c", "layer": "ink", "source": "b", "weight": 1.4}], 260, 260, 2)
        st = d.state(keep=False); return R.layer_buffer(st, st.layer("ink"))[..., 3].copy()
    P = list(np.asarray(g0.exterior.coords[:-1], float).tolist()); P2 = [list(p) for p in P]; P2[len(P2) // 2][0] += 5.0
    a, b = px(P), px(P2); ys, xs = np.where(np.abs(a - b) > 0.1)
    near = np.hypot(xs / 2.0 - P[len(P) // 2][0], ys / 2.0 - P[len(P) // 2][1]) < 30
    C.case("ink_contour_op_change_is_local", xs.size > 0 and float(np.mean(near)) > 0.9, f"{xs.size} changed px, {np.mean(near) if xs.size else 0:.2%} within 30 units of the moved vertex (a different ring start rasterises fractionally differently, so a small tolerance stays)")
    # the ring start must not matter: rotate the vertex list
    R0 = np.asarray(g0.exterior.coords[:-1], float); rot = np.roll(R0, 37, axis=0); A = INK.ring_anchors(R0); B = INK.ring_anchors(rot)
    C.case("anchors_ignore_ring_start", {tuple(np.round(R0[i], 2)) for i in A} == {tuple(np.round(rot[i], 2)) for i in B})
    # gated ink_forms: level 1 unchanged, level 2 per span
    d = mk([{"op": "layer", "name": "c", "kind": "vector"}, {"op": "shape", "id": "b", "layer": "c", "shape": {"type": "ellipse", "c": [120, 120], "r": [70, 60]}, "fill": "red"}, {"op": "ink_forms", "layer": "ink", "sources": ["c"]}], 240, 240, 2, engine_level=1)
    st = d.state(keep=False); before = hashlib.sha1(R.composite(st).tobytes()).hexdigest(); S1 = INK.ink_forms(st, ["c"])
    st.engine_level = 2; S2 = INK.ink_forms(st, ["c"])
    C.case("ink_forms_level_1_unchanged_path", len(S1) == 1 and len(S1[0][0]["points"]) != len(S2[0][0]["points"]) and before == hashlib.sha1(R.composite(st).tobytes()).hexdigest())


def correspondence_and_classes():
    rough = rough_set(BOX, scatter=0.9); res = CL.clean(rough, H=240.0, focal=[120, 120]); lines = res["lines"]
    byr = res["correspondence"]
    C.case("each_contour_owns_its_rough_passes", len({v for k, v in byr.items() if k.startswith("top_")}) == 1 and len({v for k, v in byr.items() if k.startswith("seam")}) == 1, byr)
    C.case("different_contours_do_not_merge", byr["top_0"] != byr["left_0"] and byr["seam_0"] != byr["fold_0"], byr)
    C.case("correspondence_table_lists_rough", all(m["clean"]["rough"] for m in res["marks"]))
    cl = {l["id"]: l["class"] for l in lines}
    def cls_of(prefix):
        lid = byr[prefix + "_0"]; return next(l["class"] for l in lines if l["id"] == lid or l["id"].startswith(lid + "_"))
    C.case("silhouette_found", all(cls_of(x) == "silhouette" for x in ("top", "right", "bottom", "left")), {x: cls_of(x) for x in ("top", "right", "bottom", "left")})
    C.case("seam_is_interior_line", cls_of("seam") in ("overlap", "structural"), cls_of("seam"))
    C.case("free_ended_interior_is_fold_or_decorative", cls_of("fold") in ("fold", "decorative"), cls_of("fold"))
    C.case("every_class_explains_itself", all(l["why"] for l in lines))
    hinted = [dict(r, hint="decorative") if r["id"].startswith("fold") else r for r in rough]
    r2 = CL.clean(hinted, H=240.0); lid = r2["correspondence"]["fold_0"]
    C.case("hint_overrides_rule", next(l["class"] for l in r2["lines"] if l["id"] == lid) == "decorative")
    # a different subject: a pot with a rim, and a seeded variation of the box
    res2 = CL.clean(rough_set(POTS, seed=8, scatter=0.8), H=280.0); c2 = res2["correspondence"]
    def cl2(p): lid = c2[p + "_0"]; return next(l["class"] for l in res2["lines"] if l["id"] == lid or l["id"].startswith(lid + "_"))
    C.case("pot_walls_silhouette", cl2("l") == "silhouette" and cl2("r") == "silhouette", (cl2("l"), cl2("r")))
    C.case("pot_crease_not_silhouette", cl2("crease") != "silhouette", cl2("crease"))


def weights():
    res = CL.clean(rough_set(BOX), H=240.0, light=(-0.7, -0.7))
    def row(p): lid = res["correspondence"][p + "_0"]; return next(m for m in res["marks"] if m["clean"]["id"] == lid or m["clean"]["id"].startswith(lid + "_"))
    C.case("class_ratio_from_the_book", row("top")["weight"] > row("seam")["weight"] > row("fold")["weight"], [row("top")["weight"], row("seam")["weight"], row("fold")["weight"]])
    C.case("base_is_thin_not_heavy", 1.0 < res["base_weight"] < 1.5, res["base_weight"])     # 0.5% of H (lines.json) on 240 units
    right = row("right"); left = row("left"); fr = np.mean([f["light"] for f in right["clean"]["weight_factors"]]); fl = np.mean([f["light"] for f in left["clean"]["weight_factors"]])
    C.case("shadow_side_heavier", fr > fl, f"right {fr:.2f} left {fl:.2f}")
    C.case("contact_adds_weight", max(f["contact"] for m in res["marks"] for f in m["clean"]["weight_factors"]) > 1.05)
    res2 = CL.clean([dict(r, material="hair") if r["id"].startswith("seam") else r for r in rough_set(BOX)], H=240.0)
    lid = res2["correspondence"]["seam_0"]; mm = next(m for m in res2["marks"] if m["clean"]["id"] == lid)
    C.case("material_changes_weight", mm["clean"]["weight_factors"][0]["material"] == CL.MATERIAL["hair"] and mm["weight"] < res["base_weight"] * CL.RATIO["overlap"])
    fm = [{"id": "front", "poly": [[40, 30], [210, 30], [210, 230], [40, 230]], "z": 1}]
    far = CL.clean(rough_set(BOX), H=240.0, forms=fm, depths={"front": 1.0}); near = CL.clean(rough_set(BOX), H=240.0, forms=fm, depths={"front": 0.0})
    a = np.mean([m["weight"] for m in far["marks"]]); b = np.mean([m["weight"] for m in near["marks"]])
    C.case("depth_thins_toward_far", abs(a / b - CL.DEPTH_FAR) < 0.02, f"{a / b:.3f}")
    C.case("colored_outlines", all(m["clean"].get("color") for m in CL.clean(rough_set(BOX), H=240.0, colors={"*": "red"})["marks"]))
    syn = [GS.synth_mark({k: v for k, v in m.items() if k != "clean"}) for m in res["marks"] if m["clean"]["class"] == "silhouette"]
    cv = [float(np.std(s["widths"]) / np.mean(s["widths"])) for s in syn]
    C.case("widths_are_varied", min(cv) > 0.06 and max(cv) < 0.6, [round(c, 3) for c in cv])


def joins_and_removal():
    # an overshoot past a crossing is trimmed, a stop-short end reaches the line
    rough = [{"id": "hline", "points": [[20, 100], [200, 100]]}, {"id": "over", "points": [[110, 30], [110, 106]]}, {"id": "short", "points": [[160, 30], [160, 97]]}]
    res = CL.clean(rough, H=240.0, radius=3.0, join_dist=6.0, omissions=False)
    def line(rid): lid = res["correspondence"][rid]; return next(GS.synth_mark({k: v for k, v in m.items() if k != "clean"}) for m in res["marks"] if m["clean"]["id"] == lid)
    C.case("overshoot_trimmed_at_the_crossing", abs(line("over")["points"][-1][1] - 100) < 1.2 and any(l["ends"][-1] == "T" for l in res["lines"]), line("over")["points"][-1])
    C.case("stop_short_reaches_the_line", abs(line("short")["points"][-1][1] - 100) < 1.2, line("short")["points"][-1])
    # duplicates merge, an accidental near-copy is one line
    dup = rough_set([("a", [[20, 60], [100, 40], [200, 66]], {})], passes=2, scatter=0.5); dup += [dict(r, id="copy_" + r["id"], points=(np.asarray(r["points"]) + [0.4, 0.4]).tolist()) for r in dup]
    res = CL.clean(dup, H=200.0, omissions=False); C.case("duplicates_become_one_line", len(res["lines"]) == 1, len(res["lines"]))
    # hidden edges without any forms: a line crossing a closed loop stops at it; a line wholly inside survives
    loop = [[100 + 40 * math.cos(a), 100 + 40 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 40)]
    rr = [{"id": "ring", "points": loop}, {"id": "ring2", "points": (np.asarray(loop) + [0.5, -0.4]).tolist()}, {"id": "cross", "points": [[20, 100], [100, 102], [190, 100]]}, {"id": "inside", "points": [[85, 95], [100, 106], [116, 96]]}]
    res = CL.clean(rr, H=200.0, omissions=False)
    C.case("hidden_edge_cut_at_a_closed_loop", any(d.get("reason") == "hidden" for d in res["dropped"]), res["dropped"])
    C.case("interior_detail_survives", "inside" in {r for m in res["marks"] for r in m["clean"]["rough"]})
    c = next(m for m in res["marks"] if "cross" in m["clean"]["rough"]); cp = GS.synth_mark({k: v for k, v in c.items() if k != "clean"})
    C.case("hidden_span_really_gone", min(abs(p[0] - 100) for p in cp["points"]) > 20, min(abs(p[0] - 100) for p in cp["points"]))
    rr2 = [dict(r, over=True) if r["id"] == "cross" else r for r in rr]
    res = CL.clean(rr2, H=200.0, omissions=False); C.case("over_flag_keeps_the_line", not any(d.get("reason") == "hidden" for d in res["dropped"]))
    # with forms, the nearer form hides
    f = [{"id": "front", "poly": [[80, 40], [140, 40], [140, 160], [80, 160]], "z": 2}, {"id": "back", "poly": [[20, 60], [220, 60], [220, 140], [20, 140]], "z": 0}]
    res = CL.clean([{"id": "backtop", "points": [[20, 60], [120, 60], [220, 60]]}, {"id": "backtop2", "points": [[22, 61], [120, 61], [220, 61]]}], H=240.0, forms=f, omissions=False)
    C.case("form_hides_what_it_covers", any(d.get("reason") == "hidden" and d.get("by") == "front" for d in res["dropped"]), res["dropped"])
    # construction and dust
    res = CL.clean(rough_set(BOX) + [{"id": "g", "points": [[0, 0], [240, 240]], "role": "guide"}, {"id": "dust", "points": [[150, 60], [151, 60.5]]}], H=240.0)
    why = {r: d["reason"] for d in res["dropped"] for r in d["rough"]}
    C.case("construction_and_dust_removed", why.get("g") == "construction" and "dust" in why.get("dust", ""), why)
    # deliberate omissions: a lit flat silhouette span, none in an unlit one
    C.case("lost_edge_listed_with_a_reason", all(g["reason"].startswith("lost edge") for g in CL.clean(rough_set(BOX), H=240.0, light=(0, -1))["omissions"]))
    C.case("omissions_can_be_off", not CL.clean(rough_set(BOX), H=240.0, omissions=False)["omissions"])
    # selection: a budget-pressed interior loses loose lines first and keeps the focal area
    many = rough_set(BOX) + rough_set([(f"far{i}", [[70 + i * 5, 165], [80 + i * 5, 180], [76 + i * 5, 200]], {}) for i in range(8)]) + rough_set([("keepme", [[116, 70], [124, 80], [120, 95]], {})])
    res = CL.clean(many, H=240.0, focal=[120, 80], interior_budget=0.5)
    gone = {r for d in res["dropped"] for r in d["rough"]}
    C.case("selection_drops_far_folds_first", any(r.startswith("far") for r in gone) and not any(r.startswith("keepme") or r.startswith("seam") for r in gone), sorted(gone)[:8])


def gesture_character():
    rough = rough_set(BOX); res = CL.clean(rough, H=240.0)
    C.case("clean_keeps_gesture", res["lost"]["mean_gesture"] > 0.6 and not res["lost"]["lost"], res["lost"]["mean_gesture"])
    # planted over-cleaning on a drawing with real curves: every clean line replaced by its straight chord, flat width. Same detector, same references.
    CURVES = [(f"c{i}", [[30 + 40 * i, 40], [62 + 40 * i, 90], [28 + 40 * i, 140], [60 + 40 * i, 190], [34 + 40 * i, 235]], {}) for i in range(5)]
    good = CL.clean(rough_set(CURVES, seed=5, scatter=0.8), H=240.0, omissions=False)
    planted = []
    for m in good["marks"]:
        K = GS.mark_resolve({k: v for k, v in m.items() if k != "clean"})["knots"]
        planted.append(dict(m, knots=[dict(K[0], w=1.0), dict(K[-1], w=1.0)], irregular=0.0, speed_thin=0.0, accel=0.0, decel=0.0, start="none", end="none"))
    over = CL.lost_character(good["refs"], planted)
    C.case("real_cleanup_of_curves_keeps_character", not good["lost"]["lost"] and good["lost"]["mean_gesture"] > 0.6, good["lost"]["mean_gesture"])
    C.case("over_cleaned_drawing_is_caught", over["lost"] and over["bad"] == over["of"], f"{over['bad']} of {over['of']}, mean {over['mean_gesture']}")
    # gesture_compare itself on a planted straightening and a planted uniform width
    Q = np.array([[10 + i, 100 + 12 * math.sin(i / 12.0)] for i in range(120)], float); S = np.stack([Q[:, 0], np.full(len(Q), 100.0)], 1)
    C.case("straightening_lowers_similarity", GS.gesture_compare(Q, S)["sim"] < 0.35 < GS.gesture_compare(Q, GS.stabilize_gesture(Q, 0.4))["sim"], (GS.gesture_compare(Q, S), GS.gesture_compare(Q, GS.stabilize_gesture(Q, 0.4))))
    uni = [dict(m, irregular=0.0, accel=0.0, decel=0.0, speed_thin=0.0) for m in res["marks"]]
    for m in uni: m["knots"] = [dict(k, w=1.0) for k in m["knots"]]; m["start"] = m["end"] = "none"
    rep = CL.lost_character([{"id": m["clean"]["id"], "rough": np.asarray(GS.synth_mark({k: v for k, v in m.items() if k != "clean"})["points"]), "class": m["clean"]["class"], "length": 60.0} for m in uni], uni)
    C.case("uniform_width_flagged", rep["bad"] > 0 and any("uniform" in x for r in rep["lines"] for x in r["flags"]), rep["bad"])
    C.case("clean_is_deterministic", json.dumps([m for m in CL.clean(rough, H=240.0, seed=3)["marks"]], default=str) == json.dumps([m for m in CL.clean(rough, H=240.0, seed=3)["marks"]], default=str))


def inspect_output():
    res = CL.clean(rough_set(BOX), H=240.0); big = CL.inspect_output(res["marks"], 2.0); tiny = CL.inspect_output(res["marks"], 0.08)
    C.case("output_inspection_measures_classes", "silhouette" in big["by_class"] and big["by_class"]["silhouette"]["px_width_median"] > 1.5, big["by_class"].get("silhouette"))
    C.case("thin_at_tiny_size_is_reported", any(p["code"] in ("INK_THIN_AT_SIZE", "INK_VANISHES_AT_SIZE") for p in tiny["problems"]), tiny["problems"])
    C.case("fine_at_large_size", not big["problems"], big["problems"])


def op_flow():
    rough = rough_set(BOX, scatter=0.9); ops = [{"op": "layer", "name": "sketch", "kind": "vector"}]
    for r in rough:
        P = np.asarray(r["points"]); sub = P[::4].tolist()
        ops.append({"op": "mark", "id": r["id"], "layer": "sketch", "family": "tentative", "points": sub, "color": "rough", "seed": zlib_seed(r["id"])})
    d = mk(ops + [{"op": "layer", "name": "ink", "kind": "vector"}, {"op": "ink_clean", "id": "c", "rough": "sketch", "layer": "ink", "H": 240, "output_scale": 2.0, "omissions": False}])
    st = d.state(keep=False); L = st.layer("ink")
    C.case("ink_clean_makes_editable_marks", len(L.items) >= 5 and all("mark" in it["spec"] and "clean" in it["spec"] for it in L.items), len(L.items))
    C.case("op_reports_lines_and_rough_links", all(it["spec"]["clean"]["rough"] for it in L.items))
    first = L.items[0]; k0 = first["spec"]["mark"]["knots"][1]["id"]; before = [list(p) for p in first["centre"][0]]
    d.append({"op": "mark_fix", "target": first["id"], "knots": {k0: {"dp": [2, -3]}}}); st2 = d.state(keep=False); after = st2.layer("ink").items[0]["centre"][0]
    C.case("ink_clean_marks_take_local_correction", before != after and before[-30:] == after[-30:])
    d2 = mk(ops[:1])
    try: d2.append({"op": "ink_clean", "rough": "sketch", "layer": "ink"}); d2.state(keep=False); ok = False
    except BadOp: ok = True
    C.case("ink_clean_needs_rough", ok)
    d3 = mk([{"op": "layer", "name": "ink", "kind": "vector"}, {"op": "mark_family", "id": "f", "layer": "ink", "family": "accent", "seed": 2, "strokes": [{"points": wave(6)} for _ in range(5)]}]); st3 = d3.state(keep=False)
    C.case("mark_family_op_varies", len({round(it["spec"]["mark"]["weight"], 3) for it in st3.layer("ink").items}) >= 4)
    C.case("mark_gesture_on_stroke_op", bool(mk([{"op": "layer", "name": "ink", "kind": "vector"}, {"op": "stroke", "layer": "ink", "brush": "ink", "gesture": {"g": "mark", "points": wave(6), "family": "broad"}, "weight": 2}]).state(keep=False).layer("ink").items))


def zlib_seed(s):
    import zlib
    return zlib.crc32(s.encode()) % 99991


for name, fn in (("channels", channels), ("ends", ends), ("local", local), ("stabilise", stabilise), ("families", families), ("resolution", resolution), ("local_contour", local_contour), ("correspondence_and_classes", correspondence_and_classes), ("weights", weights), ("joins_and_removal", joins_and_removal), ("gesture_character", gesture_character), ("inspect_output", inspect_output), ("op_flow", op_flow)):
    C.guard(name, fn)
C.finish()
