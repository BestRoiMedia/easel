#!/usr/bin/env python3
"""Phase 6: native Bezier paths in the drawing workflow. Two drawings: part of Vesna (examples/vesna/gen_authored.py, the same hand-written Bezier strings re-authored as
path ops) and a small banner. Planted defects: wrong node ids, a nudged boundary (the gap must show), a protected item, a see-through upper fill."""
import contextlib, io, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import core, curves as CV, depend, export as EX, gestures as GS, ops as OPS, render as R  # noqa: E402
from core import BadOp, Doc  # noqa: E402
import numpy as np  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

C = Cases("easel.test_paths")
TD = scratch("easel_paths_")
n = [0]


def mk(ops, w=300, h=400, ppu=2.0):
    n[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 3)
    for o in ops: d.append(o)
    return d


def update(d, target, setp, **spec): return depend.update(d, dict({"op": "update", "target": target, "set": setp}, **spec))
def item(st, iid): return st.find_item(iid)[1]
def cur(st, iid): return item(st, iid)["curve"]
def node(st, iid, nid): return CV.find_node(cur(st, iid), nid)[2]


def ok_raises(fn):
    """a bad op is refused either when it is appended or when the log replays"""
    try:
        d = fn()
        if isinstance(d, Doc): d.state()
        return False
    except BadOp: return True


# --------------------------------------------------------------------------- drawing 1: the banner
PAL = {"op": "palette", "colors": {"ink": "#20162a", "green": "#1fd13c", "red": "#c23a2e", "blue": "#274a9e", "gold": "#e8b64a", "pole": "#6b4a2a", "leaf": "#3f8f4d", "strap": "#7a2f4f"}}
EDGE = "M 80 60 C 110 90 60 130 120 170 C 150 192 140 230 120 260"
def LY(*names): return [{"op": "layer", "name": x, "kind": "vector"} for x in names]
PANELS = [{"op": "shape", "layer": "flag", "id": "panel_l", "shape": {"type": "path", "d": EDGE + " L 40 280 L 30 80 Z"}, "fill": "red", "line": None},
          {"op": "shape", "layer": "flag", "id": "panel_r", "shape": {"type": "path", "d": EDGE + " L 220 240 C 250 180 240 110 230 50 Z"}, "fill": "blue", "line": None}]
LINK = {"op": "relate", "a": "panel_l", "rel": "shares_boundary", "b": "panel_r", "params": {"a_nodes": ["n1", "n2", "n3"], "b_nodes": ["n1", "n2", "n3"]}}
BANNER = [PAL] + LY("back", "flag", "trim", "strap") + [
    {"op": "shape", "layer": "back", "id": "bg", "shape": {"type": "rect", "xywh": [0, 0, 300, 400]}, "fill": "green", "line": None},
    {"op": "shape", "layer": "back", "id": "pole", "shape": {"type": "path", "d": "M 26 40 L 34 40 Q 38 200 32 380 L 22 380 Q 18 200 26 40 Z"}, "fill": "pole", "line": 1.2}] + PANELS + [LINK,
    {"op": "shape", "layer": "trim", "id": "emblem", "shape": {"type": "path", "d": "M 170 120 C 195 120 205 140 205 150 C 205 175 190 190 170 190 C 150 190 135 175 135 150 C 135 130 150 120 170 120 Z "
                                                                                     "M 170 135 C 182 135 190 145 190 155 C 190 168 180 175 170 175 C 158 175 150 165 150 155 C 150 145 158 135 170 135 Z"}, "fill": "gold", "line": 0.8},
    {"op": "shape", "layer": "trim", "id": "leaf", "shape": {"type": "path", "d": "M 60 300 Q 90 270 130 300 Q 90 335 60 300 Z"}, "fill": "leaf", "line": 0.9},
    {"op": "relate", "a": "leaf", "rel": "constraint", "params": {"kind": "tangent", "node": "n2", "dir": [0.0, 1.0], "side": "both"}},
    {"op": "stroke", "layer": "strap", "id": "strap", "gesture": {"g": "path", "path": "M 18 90 C 70 130 150 110 200 150 C 240 182 260 260 240 330", "width": [[0, 2], [0.5, 14], [1, 1.5]]}, "color": "strap"},
    {"op": "stroke", "layer": "strap", "id": "tie", "gesture": {"g": "path", "width": 1.6, "path": {"subpaths": [{"closed": True, "nodes": [
        {"id": "t1", "p": [150, 300], "in": [-12, 0], "out": [12, 0], "join": "smooth"}, {"id": "t2", "p": [180, 320], "in": [0, -12], "out": [0, 12], "join": "symmetric"},
        {"id": "t3", "p": [150, 345], "in": [14, 0], "out": [-14, 0], "join": "smooth"}, {"id": "t4", "p": [120, 320], "in": [0, 14], "out": [0, -14], "join": "cusp"}]}]}}, "color": "ink"}]


# --------------------------------------------------------------------------- drawing 2: Vesna's figure and gown
SKIN = ("M 312 412 C 318 454 306 474 280 484 C 240 494 200 500 178 530 C 158 560 150 620 146 672 C 140 760 132 840 130 900 L 182 900 "
        "C 196 830 204 750 186 668 C 226 628 274 632 318 654 C 346 668 368 664 396 640 C 440 600 482 552 516 524 C 544 548 556 600 556 660 C 554 730 540 800 546 900 "
        "L 590 900 C 586 830 580 760 574 690 C 568 620 556 560 520 528 C 494 508 442 498 416 480 C 402 468 398 444 400 412 Z")


def vesna_ops():
    src = open(os.path.join(EASEL, "examples/vesna/gen_authored.py")).read()
    src = re.sub(r"def S\(i, d, c, line=None, w=1\.4, o=1\):.*\n",
                 'def S(i, d, c, line=None, w=1.4, o=1): op("shape", layer=L, id=i, shape={"type": "path", "d": d}, fill=c, line=w if line else None, line_color=line or "ink", opacity=o)\n', src, 1)
    src = re.sub(r"def K\(i, d, c, w=1\.2, o=1\):.*\n",
                 'def K(i, d, c, w=1.2, o=1): op("stroke", layer=L, id=i, gesture={"g": "path", "path": d, "tremor": 0, "pressure": "even"}, color=c, weight=w, taper=[.08, .15], opacity=o)\n', src, 1)
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "gen_authored_paths", "exec"), ns)
    keep = {"hair_behind", "figure", "gown", "jewelry"}; out = []
    for o in ns["ops"]:
        if not (o["op"] in ("palette", "weights") or (o["op"] == "layer" and o["name"] in keep) or o.get("layer") in keep): continue
        if o.get("id") == "neck_shoulders": o = dict(o, shape={"type": "path", "d": SKIN})   # the skin stops at the neckline: nothing lies under the shared edge
        if o.get("id") in ("gown_light", "gown_shadow"): o = dict(o, clip="gown")            # the gown's painted lights belong to the gown
        out.append(o)
    at = next(i for i, o in enumerate(out) if o.get("id") == "gown_trim_l") + 1
    links = [{"op": "relate", "a": "gown", "rel": "shares_boundary", "b": b, "params": {"auto": True}} for b in ("neck_shoulders", "gown_trim", "gown_trim_l")]
    return out[:at] + links + out[at:]


# --------------------------------------------------------------------------- cases
def authoring():
    d = mk([PAL] + LY("a") + [
        {"op": "shape", "layer": "a", "id": "s_d", "shape": {"type": "path", "d": "M 10 10 C 60 0 90 40 50 90 Q 20 100 10 10 Z"}, "fill": "red"},
        {"op": "shape", "layer": "a", "id": "s_p", "shape": CV.parse_svg("M 10 10 C 60 0 90 40 50 90 Q 20 100 10 10 Z"), "fill": "red"},
        {"op": "shape", "layer": "a", "id": "u", "shape": {"type": "union", "of": [{"type": "path", "d": "M 100 10 L 140 10 L 140 50 Z"}, {"type": "rect", "xywh": [130, 30, 30, 30]}]}, "fill": "blue", "line": None},
        {"op": "shape", "layer": "a", "id": "plain", "shape": {"type": "ellipse", "c": [200, 50], "r": 20}, "fill": "gold"},
        {"op": "shape", "layer": "a", "id": "clipped", "shape": {"type": "path", "d": "M 200 10 L 260 10 L 260 70 L 200 70 Z"}, "fill": "green", "line": None, "clip": "plain"}])
    st = d.state()
    a, b = item(st, "s_d"), item(st, "s_p")
    C.case("svg_string_and_path_dict_are_one_shape", a["geom"].equals(b["geom"]) and a["curve"] == b["curve"])
    q = [n_ for n_ in a["curve"]["subpaths"][0]["nodes"] if n_.get("seg") == "quad"]
    C.case("quadratic_keeps_its_kind_and_control_point", len(q) == 1 and q[0]["q"] == [-30.0, 10.0], q)
    C.case("flattened_within_tolerance", a["geom"].difference(CV.to_shapely(a["curve"], 0.005)).area < 2.0)
    C.case("nested_path_inside_a_csg_shape", item(st, "u")["geom"].area > 800 and "curve" not in item(st, "u"), item(st, "u")["geom"].area)
    C.case("old_shapes_carry_no_curve", "curve" not in item(st, "plain"))
    C.case("clipped_path_still_a_path", item(st, "clipped")["curve"] and item(st, "clipped")["pieces"][0][0].area < 3000)
    s2 = Doc(d.path).state(keep=False)
    C.case("curve_survives_replay", item(s2, "s_d")["curve"] == a["curve"] and item(s2, "s_d")["geom"].equals(a["geom"]))
    for ppu in (1.0, 4.0):
        d4 = mk([PAL] + LY("a") + [{"op": "shape", "layer": "a", "id": "s", "shape": {"type": "path", "d": "M 10 10 C 60 0 90 40 50 90 Q 20 100 10 10 Z"}, "fill": "red"}], ppu=ppu)
        C.case(f"tolerance_independent_of_ppu_{ppu:g}", item(d4.state(), "s")["geom"].equals(a["geom"]))
    # planted: refused cleanly, nothing half-drawn
    C.case("empty_path_refused", ok_raises(lambda: mk([PAL] + LY("a") + [{"op": "shape", "layer": "a", "id": "x", "shape": {"type": "path", "d": "M 1 1 L 5 5"}, "fill": "red"}])))
    C.case("arc_commands_refused", ok_raises(lambda: mk([PAL] + LY("a") + [{"op": "shape", "layer": "a", "id": "x", "shape": {"type": "path", "d": "M 1 1 A 5 5 0 0 1 9 9 Z"}, "fill": "red"}])))
    C.case("nodes_on_a_plain_shape_refused", ok_raises(lambda: mk([PAL] + LY("a") + [{"op": "shape", "layer": "a", "id": "x", "shape": {"type": "rect", "xywh": [1, 1, 5, 5]}, "fill": "red", "nodes": {"n1": {"p": [0, 0]}}}])))


def strokes():
    d = mk(BANNER, ppu=1.0); st = d.state()
    it = item(st, "strap")
    pts = np.array(it["centre"][0])
    fine = CV.flatten(it["curve"], 0.005)[0]["points"]
    line = LineString(fine); dist = max(line.distance(Point(float(p[0]), float(p[1]))) for p in pts)
    C.case("path_stroke_lies_on_its_curve", dist < 0.1, dist)
    W = it["widths"][0]
    C.case("width_stations_are_exact", abs(W[0] - 2) < 0.05 and abs(max(W) - 14) < 0.2 and abs(W[-1] - 1.5) < 0.05, (W[0], max(W), W[-1]))
    C.case("curve_width_retained", it["curve_width"] == [[0.0, 2.0], [0.5, 14.0], [1.0, 1.5]], it["curve_width"])
    tie = item(st, "tie")
    C.case("closed_path_stroke_is_closed", tie["closed"] == [True] and np.hypot(*(np.array(tie["centre"][0][0]) - tie["centre"][0][-1])) < 0.01)
    C.case("constant_width_number_accepted", max(tie["widths"][0]) == min(tie["widths"][0]) == 1.6)
    other = depend.item_hash(item(st, "emblem"))
    r = update(d, "strap", {"gesture": {"width": [[0, 2], [0.3, 30], [1, 1.5]]}})
    s2 = d.state()
    W2 = item(s2, "strap")["widths"][0]
    C.case("width_station_update_changes_the_ribbon", r["result"] == "PASS" and max(W2) > 28 and item(s2, "strap")["curve"] == it["curve"], r["result"])
    C.case("width_update_leaves_other_items", depend.item_hash(item(s2, "emblem")) == other and r["impact"]["items_changed"] == ["strap"], r["impact"]["items_changed"])
    d3 = mk([PAL] + LY("a") + [{"op": "stroke", "layer": "a", "id": "b", "brush": "ink", "weight": 4, "gesture": {"g": "path", "path": "M 10 10 C 40 40 60 -10 90 30"}}], ppu=1.0)
    s3 = d3.state(); it3 = item(s3, "b")
    C.case("path_stroke_without_profile_uses_the_brush", it3["curve"] and "curve_width" not in it3 and len(it3["pieces"]) > 0)
    d4 = mk([PAL] + LY("a") + [{"op": "stroke", "layer": "a", "id": "b", "brush": "ink", "weight": 4, "gesture": {"g": "path", "path": "M 10 10 C 40 40 60 -10 90 30", "tremor": 0.5}}], ppu=1.0)
    C.case("tremor_is_opt_in_and_deterministic", item(d4.state(), "b")["centre"] != it3["centre"] and item(Doc(d4.path).state(keep=False), "b")["centre"] == item(d4.state(), "b")["centre"])
    C.case("bad_width_profile_refused", ok_raises(lambda: mk([PAL] + LY("a") + [{"op": "stroke", "layer": "a", "id": "b", "gesture": {"g": "path", "path": "M 1 1 L 9 9", "width": [[2, 1]]}}])))


def node_edits():
    d = mk(BANNER, ppu=1.0); st0 = d.state()
    orig = item(st0, "emblem"); h_other = {i: depend.item_hash(item(st0, i)) for i in ("pole", "panel_l", "strap", "leaf")}
    before = node(st0, "emblem", "n2")
    r = update(d, "emblem", {"nodes": {"n3": {"p": [150, 195]}}})
    s1 = d.state(); it = item(s1, "emblem")
    C.case("update_node_by_id", r["result"] == "PASS" and CV.find_node(it["curve"], "n3")[2]["p"] == [150.0, 195.0], r.get("problems"))
    C.case("original_nodes_retained", CV.find_node(it["curve_base"], "n3")[2]["p"] == [170.0, 190.0] and it["spec"]["shape"]["d"].startswith("M 170 120") and it["spec"]["nodes"] == {"n3": {"p": [150, 195]}})
    C.case("other_nodes_untouched_by_a_node_edit", CV.find_node(it["curve"], "n2")[2] == before and it["curve"]["subpaths"][1] == orig["curve"]["subpaths"][1])
    C.case("edit_reports_only_that_item", r["impact"]["items_changed"] == ["emblem"], r["impact"]["items_changed"])
    C.case("unrelated_items_unchanged", all(depend.item_hash(item(s1, i)) == h for i, h in h_other.items()))
    C.case("partial_replay_matched_full_replay", r["replay"]["verified"].startswith("full replay matched"), r["replay"])
    C.case("compound_path_edit_keeps_its_hole", abs(it["geom"].area - CV.area(it["curve"])) < 3 and len(it["curve"]["subpaths"]) == 2)
    # handles and joins on a real contour
    d2 = mk(BANNER, ppu=1.0)
    r = update(d2, "tie", {"nodes": {"t1": {"out": [20, 6]}, "t2": {"in": [0, -25]}, "t4": {"out": [-3, -40]}}}); s = d2.state()
    t1, t2, t4 = node(s, "tie", "t1"), node(s, "tie", "t2"), node(s, "tie", "t4")
    def cross(u, v): return abs(u[0] * v[1] - u[1] * v[0])
    C.case("smooth_join_keeps_collinear_handles", r["result"] == "PASS" and cross(t1["in"], t1["out"]) < 1e-6 and t1["in"] != [-12, 0], t1)
    C.case("symmetric_join_equalizes", abs(np.hypot(*t2["in"]) - np.hypot(*t2["out"])) < 1e-6, t2)
    C.case("cusp_handles_independent", t4["in"] == [0.0, 14.0] and t4["out"] == [-3.0, -40.0], t4)
    r = update(d2, "tie", {"nodes": {"t4": {"join": "smooth"}}}); s = d2.state(); t4 = node(s, "tie", "t4")
    C.case("join_type_can_be_changed_by_id", r["result"] == "PASS" and t4["join"] == "smooth" and cross(t4["in"], t4["out"]) < 1e-6, t4)
    # quadratics stay quadratics through an edit
    r = update(d, "pole", {"nodes": {"n2": {"q": [8, 150]}}}); s = d.state(); n2 = node(s, "pole", "n2")
    C.case("quadratic_control_point_edit", r["result"] == "PASS" and n2.get("seg") == "quad" and n2["q"] == [8.0, 150.0], n2)
    nodes_before = len(CV.node_ids(cur(s, "pole")))
    C.case("quadratic_node_edit_keeps_kind", r["result"] == "PASS" and "L" not in CV.to_svg(cur(s, "pole")).split("Z")[0].replace("L 34 40", "").replace("L 22 380", ""), CV.to_svg(cur(s, "pole"))[:80])
    C.case("no_node_invented", nodes_before == 4, nodes_before)
    # planted
    r_bad = None
    try: r_bad = update(d, "emblem", {"nodes": {"nope": {"p": [1, 1]}}})
    except BadOp: r_bad = "refused"
    C.case("unknown_node_id_refused", r_bad == "refused" or (isinstance(r_bad, dict) and r_bad["result"] == "FAIL" and not r_bad.get("doc_changed")), r_bad if isinstance(r_bad, str) else r_bad.get("problems"))
    C.case("doc_unchanged_after_refusal", item(d.state(), "emblem")["geom"].equals(it["geom"]))
    try: rq = update(d, "panel_l", {"nodes": {"n2": {"q": [1, 1]}}})
    except BadOp: rq = "refused"
    C.case("q_edit_on_a_cubic_refused", rq == "refused" or rq["result"] == "FAIL", rq if isinstance(rq, str) else rq.get("problems"))


def links():
    d = mk(BANNER, ppu=1.0); st0 = d.state()
    C.case("relate_records_the_link", len(item(st0, "panel_l")["curve_links"]) == 1 and item(st0, "panel_r")["curve_links"] == item(st0, "panel_l")["curve_links"])
    gap0 = CV.link_gaps({"panel_l": cur(st0, "panel_l"), "panel_r": cur(st0, "panel_r")}, item(st0, "panel_l")["curve_links"])[0]["gap"]
    C.case("shared_boundary_starts_closed", gap0 == 0.0, gap0)
    r = update(d, "panel_l", {"nodes": {"n2": {"p": [135, 150]}}})
    s1 = d.state()
    C.case("edit_on_a_moves_b", r["result"] == "PASS" and node(s1, "panel_r", "n2")["p"] == [135.0, 150.0], r.get("problems"))
    lks = item(s1, "panel_l")["curve_links"]
    C.case("no_gap_after_edit", CV.link_gaps({"panel_l": cur(s1, "panel_l"), "panel_r": cur(s1, "panel_r")}, lks)[0]["gap"] == 0.0)
    C.case("relate_ran_in_the_closure", set(r["impact"]["items_changed"]) == {"panel_l", "panel_r"}, r["impact"]["items_changed"])
    C.case("items_keep_their_provenance", d.records[item(s1, "panel_r")["_mark"]["op"]]["op"].get("id") == "panel_r", item(s1, "panel_r")["_mark"])
    r = update(d, "panel_r", {"nodes": {"n3": {"p": [140, 270]}}})
    s2 = d.state()
    C.case("edit_on_b_moves_a", r["result"] == "PASS" and node(s2, "panel_l", "n3")["p"] == [140.0, 270.0] and node(s2, "panel_l", "n2")["p"] == [135.0, 150.0], r.get("problems"))
    # both sides edited, different nodes: every point survives
    d2 = mk(BANNER, ppu=1.0); update(d2, "panel_l", {"nodes": {"n2": {"p": [135, 150]}}}); update(d2, "panel_r", {"nodes": {"n3": {"p": [140, 270]}}})
    s3 = d2.state()
    C.case("edits_on_both_sides_merge", node(s3, "panel_l", "n3")["p"] == [140.0, 270.0] and node(s3, "panel_r", "n2")["p"] == [135.0, 150.0])
    # same node edited on both sides: a wins, and says so
    d3 = mk(BANNER, ppu=1.0); update(d3, "panel_l", {"nodes": {"n2": {"p": [135, 150]}}}); r = update(d3, "panel_r", {"nodes": {"n2": {"p": [90, 100]}}})
    s4 = d3.state()
    C.case("conflict_keeps_a_and_warns", node(s4, "panel_r", "n2")["p"] == [135.0, 150.0] and any(p["code"] == "CURVE_LINK_CONFLICT" for p in r["problems"]), r["problems"])
    # shared endpoint only
    d4 = mk([PAL] + LY("a") + [
        {"op": "shape", "layer": "a", "id": "x", "shape": {"type": "path", "d": "M 10 10 L 60 10 L 60 60 Z"}, "fill": "red", "line": None},
        {"op": "shape", "layer": "a", "id": "y", "shape": {"type": "path", "d": "M 60 60 L 100 60 L 100 100 Z"}, "fill": "blue", "line": None},
        {"op": "relate", "a": "x", "rel": "shares_node", "b": "y", "params": {"a_node": "n3", "b_node": "n1"}}])
    update(d4, "x", {"nodes": {"n3": {"p": [55, 70]}}}); s5 = d4.state()
    C.case("shared_endpoint_follows", node(s5, "y", "n1")["p"] == [55.0, 70.0] and node(s5, "y", "n2")["p"] == [100.0, 60.0])
    # auto discovery uses the authored curves, so it survives an edit
    d5 = mk([PAL] + LY("a", "flag") + PANELS + [{"op": "relate", "a": "panel_l", "rel": "shares_boundary", "b": "panel_r", "params": {"auto": True}}])
    s6 = d5.state(); lk = item(s6, "panel_l")["curve_links"]
    update(d5, "panel_l", {"nodes": {"n2": {"p": [100, 200]}}}); s7 = d5.state()
    C.case("auto_link_finds_the_boundary", lk and lk[0]["kind"] == "boundary" and len(lk[0]["a"][1]) == 3, lk)
    C.case("auto_link_survives_edit", node(s7, "panel_r", "n2")["p"] == [100.0, 200.0])
    # a group of three: an edit anywhere reaches everyone
    three = [PAL] + LY("a", "flag") + PANELS + [
        {"op": "stroke", "layer": "a", "id": "seam", "gesture": {"g": "path", "path": EDGE, "width": 2}, "color": "ink"},
        {"op": "relate", "a": "panel_l", "rel": "shares_boundary", "b": "panel_r", "params": {"auto": True}},
        {"op": "relate", "a": "panel_l", "rel": "shares_boundary", "b": "seam", "params": {"auto": True}}]
    d6 = mk(three); update(d6, "seam", {"nodes": {"n2": {"p": [125, 180]}}}); s8 = d6.state()
    C.case("group_edit_on_last_member_reaches_all", node(s8, "panel_l", "n2")["p"] == [125.0, 180.0] and node(s8, "panel_r", "n2")["p"] == [125.0, 180.0], node(s8, "panel_r", "n2")["p"])
    # planted: nonsense relations
    def rel(extra): return mk([PAL] + LY("a", "flag") + PANELS + [dict({"op": "relate", "a": "panel_l", "rel": "shares_boundary", "b": "panel_r"}, **extra)])
    C.case("non_adjacent_nodes_refused", ok_raises(lambda: rel({"params": {"a_nodes": ["n1", "n3"], "b_nodes": ["n1", "n3"]}})))
    C.case("unknown_link_node_refused", ok_raises(lambda: rel({"params": {"a_nodes": ["n1", "zz"], "b_nodes": ["n1", "n2"]}})))
    C.case("remove_is_undo_not_relate", ok_raises(lambda: rel({"remove": True, "params": {"auto": True}})))
    C.case("relate_needs_curve_items", ok_raises(lambda: mk([PAL] + LY("a") + [{"op": "shape", "layer": "a", "id": "p", "shape": {"type": "rect", "xywh": [1, 1, 9, 9]}, "fill": "red"},
                                                                                PANELS[0], {"op": "relate", "a": "panel_l", "rel": "shares_boundary", "b": "p", "params": {"auto": True}}])))
    C.case("scene_relations_still_work", item(mk([PAL] + LY("a", "flag") + PANELS + [{"op": "entity", "id": "e1", "kind": "object"}, {"op": "entity", "id": "e2", "kind": "object"}, {"op": "relate", "a": "e1", "rel": "contacts", "b": "e2"}]).state(), "panel_l") is not None)
    # protected item
    prot = [PAL] + LY("a", "flag") + PANELS + [{"op": "entity", "id": "r", "kind": "object", "protected": True}, {"op": "link", "entity": "r", "items": ["panel_r"]}, LINK]
    d7 = mk(prot, ppu=1.0); h = depend.item_hash(item(d7.state(), "panel_r"))
    res = update(d7, "panel_l", {"nodes": {"n2": {"p": [135, 150]}}})
    C.case("update_refused_when_link_would_move_a_protected_item", res["result"] == "FAIL" and not res.get("doc_changed") and depend.item_hash(item(d7.state(), "panel_r")) == h, res.get("problems"))


def constraints():
    d = mk(BANNER, ppu=1.0); st0 = d.state()
    res = CV.check_constraints(cur(st0, "leaf"), item(st0, "leaf")["curve_constraints"])
    C.case("constraint_applied", res[0]["ok"], res[0]["error"])
    r = update(d, "leaf", {"nodes": {"n1": {"p": [55, 306]}}}); s1 = d.state()
    res = CV.check_constraints(cur(s1, "leaf"), item(s1, "leaf")["curve_constraints"])
    C.case("tangent_survives_a_neighbouring_edit", r["result"] == "PASS" and res[0]["ok"], (r["result"], r.get("problems"), res[0]["error"]))
    C.case("constraint_persisted_in_the_log", any(rec["op"].get("rel") == "constraint" for rec in d.effective()[0]))
    C.case("unknown_constraint_refused", ok_raises(lambda: mk([PAL] + LY("a", "flag") + PANELS + [{"op": "relate", "a": "panel_l", "rel": "constraint", "params": {"kind": "wobbly"}}])))
    C.case("constraint_on_unknown_node_refused", ok_raises(lambda: mk([PAL] + LY("a", "flag") + PANELS + [{"op": "relate", "a": "panel_l", "rel": "constraint", "params": {"kind": "tangent", "node": "nope", "dir": [1, 0]}}])))


def transform():
    d = mk([PAL] + LY("a", "flag") + PANELS + [LINK, {"op": "transform", "target": "panel_l", "translate": [5, 3]}, {"op": "transform", "target": "panel_r", "translate": [5, 3]}], ppu=1.0)
    st = d.state(); it = item(st, "panel_l")
    C.case("curve_transforms_with_the_item", node(st, "panel_l", "n2")["p"] == [125.0, 173.0] and abs(it["geom"].area - CV.area(it["curve"])) < 3, node(st, "panel_l", "n2")["p"])
    C.case("base_curve_transforms_too", CV.find_node(it["curve_base"], "n2")[2]["p"] == [125.0, 173.0])
    # scale + rotate match the geometry
    d2 = mk([PAL] + LY("a") + [{"op": "shape", "layer": "a", "id": "s", "shape": {"type": "path", "d": "M 10 10 C 60 0 90 40 50 90 L 10 90 Z"}, "fill": "red", "line": None},
                                {"op": "transform", "target": "s", "rotate": 30, "scale": 1.5, "origin": [40, 40]}], ppu=1.0)
    s2 = d2.state(); it2 = item(s2, "s")
    C.case("curve_matches_geometry_after_rotate_and_scale", it2["geom"].symmetric_difference(CV.to_shapely(it2["curve"])).area < 8, it2["geom"].symmetric_difference(CV.to_shapely(it2["curve"])).area)
    d3 = mk([PAL] + LY("a", "flag") + PANELS + [{"op": "transform", "target": "panel_l", "translate": [0, 0.5]}, LINK], ppu=1.0)
    s3 = d3.state(); lks = item(s3, "panel_l")["curve_links"]
    C.case("transformed_items_link_in_world_space", CV.link_gaps({"panel_l": cur(s3, "panel_l"), "panel_r": cur(s3, "panel_r")}, lks)[0]["gap"] == 0.0)


def export():
    d = mk(BANNER, ppu=1.0); st = d.state()
    svg, _ = EX.vector_svg(st, rasters=False)
    C.case("layered_svg_writes_real_beziers", CV.to_svg(cur(st, "panel_l")) in svg and CV.to_svg(cur(st, "emblem")) in svg and ' Q ' in svg)
    C.case("evenodd_on_compound_fill", 'fill-rule="evenodd"' in svg)
    C.case("stroke_carries_its_centreline", 'data-easel-curve="' + CV.to_svg(cur(st, "strap")) + '"' in svg)
    svg2, _ = EX.vector_svg(st, layered=False, rasters=False)
    C.case("flat_svg_keeps_polygons", CV.to_svg(cur(st, "panel_l")) not in svg2 and "data-easel-curve" not in svg2)
    svg3, _ = EX.vector_svg(st, layered=False, rasters=False, curves=True)
    C.case("flat_svg_can_opt_in", CV.to_svg(cur(st, "panel_l")) in svg3)
    im = R.svg_to_premult(EX.vector_svg(st, layered=False, rasters=False, curves=True)[0], st.W, st.H, st.ppu)
    a = R.composite(st); diff = float(np.abs(im[..., :3] - a[..., :3]).mean())
    C.case("bezier_svg_matches_the_render", diff < 0.01, diff)
    sc = EX.sidecars(st)["curves"]
    C.case("sidecar_has_curves", set(sc["curves"]) >= {"panel_l", "panel_r", "strap", "tie", "leaf", "emblem", "pole"}, sorted(sc["curves"]))
    C.case("sidecar_has_widths_links_constraints", sc["widths"]["strap"] == [[0.0, 2.0], [0.5, 14.0], [1.0, 1.5]] and sc["links"] and sc["constraints"]["leaf"], list(sc))
    C.case("sidecar_round_trips", CV.to_svg(sc["curves"]["panel_r"]) == CV.to_svg(cur(st, "panel_r")) and sc["curves"]["pole"]["subpaths"][0]["nodes"][1]["seg"] == "quad")
    C.case("sidecar_is_json", __import__("json").dumps(sc) and True)
    # control points after edit, replay and export
    update(d, "pole", {"nodes": {"n1": {"p": [24, 44]}}}); s2 = Doc(d.path).state(keep=False)
    sc2 = EX.sidecars(s2)["curves"]
    C.case("control_points_intact_after_edit_replay_export", sc2["curves"]["pole"]["subpaths"][0]["nodes"][0]["p"] == [24.0, 44.0] and sc2["curves"]["pole"]["subpaths"][0]["nodes"][1]["q"] == sc["curves"]["pole"]["subpaths"][0]["nodes"][1]["q"])
    # a clipped fill must not export the unclipped curve
    d2 = mk([PAL] + LY("a") + [{"op": "shape", "layer": "a", "id": "m", "shape": {"type": "ellipse", "c": [60, 60], "r": 30}, "fill": "blue", "line": None},
                                {"op": "shape", "layer": "a", "id": "c", "shape": {"type": "path", "d": "M 10 10 L 110 10 L 110 110 L 10 110 Z"}, "fill": "red", "line": None, "clip": "m"}], ppu=1.0)
    s3 = d2.state(); svgc, _ = EX.vector_svg(s3, rasters=False)
    C.case("clipped_fill_falls_back_to_polygons", CV.to_svg(cur(s3, "c")) not in svgc)
    C.case("no_curves_no_sidecar", EX.sidecars(mk([PAL] + LY("a")).state()).get("curves") is None)


def seam():
    """a boundary with nothing else over it, on a bright background: a seam is green. The test must be able to fail."""
    def probe(d):
        st = d.state(); a = np.round(R.composite(st)[..., :3] * 255).astype(int); out = []
        for x, y in CV.flatten(cur(st, "panel_l"))[0]["points"]:
            if x <= 42 or y >= 255 or y <= 62: continue   # away from the outer corners
            i, j = int(y * st.ppu), int(x * st.ppu)
            out.append(a[i - 1:i + 2, j - 1:j + 2, 1].max())
        return int(max(out)), len(out)
    d = mk(BANNER, ppu=2.0); g, k = probe(d)
    C.case("no_seam_on_a_shared_boundary", g <= 80 and k > 20, (g, k))   # red G=58, blue G=74, green G=209
    r = update(d, "panel_l", {"nodes": {"n2": {"p": [100, 150]}, "n3": {"p": [110, 262]}}})
    g2, _ = probe(d)
    C.case("no_seam_after_a_boundary_edit", r["result"] == "PASS" and g2 <= 80, (g2, r["result"]))
    plain = [o for o in BANNER if o.get("op") != "relate" or o.get("rel") != "shares_boundary"]
    g3, _ = probe(mk(plain, ppu=2.0))
    C.case("planted_abutting_fills_do_show_a_seam", g3 > 90, g3)
    drift = [dict(o, shape={"type": "path", "d": EDGE.replace("120 170", "121 170") + " L 220 240 C 250 180 240 110 230 50 Z"}) if o.get("id") == "panel_r" else o for o in plain]
    g4, _ = probe(mk(drift, ppu=2.0))
    C.case("planted_drifted_boundary_shows_a_gap", g4 > g3, (g3, g4))
    # the trap stays out of the shape: clips and exported curves are exact
    st = d.state(); u = item(st, "panel_l")
    C.case("trap_is_a_piece_not_geometry", abs(u["geom"].area - CV.area(u["curve"])) < 3 and len(u["pieces"]) == 2 and u["pieces"][1][1] == u["pieces"][0][1], len(u["pieces"]))
    seethrough = [dict(o, opacity=0.5) if o.get("id") == "panel_r" else o for o in BANNER]
    C.case("no_trap_under_a_see_through_shape", len(item(mk(seethrough, ppu=1.0).state(), "panel_l")["pieces"]) == 1)
    d0 = mk([PAL] + LY("a", "flag") + PANELS + [dict(LINK, params=dict(LINK["params"], trap=0))], ppu=1.0)
    C.case("trap_can_be_turned_off", len(item(d0.state(), "panel_l")["pieces"]) == 1)


def vesna():
    d = mk(vesna_ops(), 720, 900, 1.0); st0 = d.state()
    expected = {"gown", "neck_shoulders", "gown_trim", "gown_trim_l", "gown_light", "gown_shadow"}
    others = {it["id"]: depend.item_hash(it) for L in st0.layers for it in L.items if it["id"] not in expected}
    a0 = R.composite(st0)
    C.case("vesna_authored_with_paths", cur(st0, "gown")["subpaths"][0]["nodes"][1].get("out") is not None and len(others) >= 15, len(others))
    r = update(d, "gown", {"nodes": {"n2": {"p": [318, 706]}, "n3": {"p": [396, 690]}}})
    st1 = d.state()
    C.case("vesna_neckline_update", r["result"] == "PASS" and set(r["impact"]["items_changed"]) == expected, r["impact"]["items_changed"])
    C.case("vesna_only_expected_items_change", all(depend.item_hash(item(st1, i)) == h for i, h in others.items()))
    for nm in ("neck_shoulders", "gown_trim", "gown_trim_l"):
        nid = {"neck_shoulders": "n8", "gown_trim": "n2", "gown_trim_l": "n2"}[nm]
        C.case(f"vesna_neckline_moves_{nm}", node(st1, nm, nid)["p"] == [318.0, 706.0], node(st1, nm, nid)["p"])
    lks = [l for l in item(st1, "gown")["curve_links"]]
    paths = {x: cur(st1, x) for x in ("gown", "neck_shoulders", "gown_trim", "gown_trim_l")}
    C.case("vesna_shared_boundary_no_gap", max(x["gap"] for x in CV.link_gaps(paths, lks)) == 0.0)
    # the hair behind must not be visible through the seam: along the neckline the pixels are skin, gown or trim
    a1 = np.round(R.composite(st1)[..., :3] * 255).astype(int)
    hair = np.array([0x7f, 0x26, 0x54]); gpts = np.array(CV.flatten(cur(st1, "gown"))[0]["points"])
    bad = 0
    for x, y in gpts:
        if not (190 < x < 512 and 640 < y < 720): continue
        p = a1[int(y), int(x)]; bad += np.abs(p - hair).sum() < 60
    C.case("vesna_no_hair_through_the_neckline", bad == 0, bad)
    C.case("vesna_gown_shadow_followed_the_clip", not item(st1, "gown_shadow")["pieces"][0][0].difference(item(st1, "gown")["geom"].buffer(0.01)).area > 1)
    # an edit on the skin side reaches the dress and the trim through the links
    r2 = update(d, "neck_shoulders", {"nodes": {"n10": {"p": [520, 540]}}}); st2 = d.state()
    C.case("vesna_skin_side_edit_reaches_dress_and_trim", r2["result"] == "PASS" and node(st2, "gown", "n4")["p"] == [520.0, 540.0] and node(st2, "gown_trim", "n4")["p"] == [520.0, 540.0], r2.get("problems"))
    C.case("vesna_replay_identical", np.array_equal(np.round(R.composite(Doc(d.path).state(keep=False)) * 255).astype(np.uint8), np.round(R.composite(st2) * 255).astype(np.uint8)))
    # bust seam, necklace, hair: no pixels moved far from the gown/skin
    a2 = R.composite(st0); D = np.abs(np.round(R.composite(st1)[..., :3] * 255) - np.round(a2[..., :3] * 255)).max(axis=2)
    C.case("vesna_nothing_moves_above_the_neck_except_outlines", (D[0:400, :] > 40).sum() < 400, int((D[0:400, :] > 40).sum()))
    return a0


for name, fn in (("authoring", authoring), ("strokes", strokes), ("node_edits", node_edits), ("links", links), ("constraints", constraints), ("transform", transform), ("export", export), ("seam", seam), ("vesna", vesna)):
    C.guard(name, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
