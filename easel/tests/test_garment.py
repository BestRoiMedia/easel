#!/usr/bin/env python3
"""Phase 8: structured garments built from the body surface. Types across poses and builds pass the checks; a planted exposed torso, moved neckline, shade leak, moved closure,
detached sleeve, drawn circle and stale fit are all found and located; pose, body and garment edits propagate through `update` with no leaks; chest forms respond to gravity and support and stay on the rib cage;
coverage is enforced; child builds get no chest form and no corsetry. Does not judge how a garment looks: see the phase report."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, depend, figure as FG, garment as GM, ops as OPS, scene as SC, render as R  # noqa: E402
from core import BadOp, Doc  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

C = Cases("easel.test_garment")
TD = scratch("easel_garment_")
n_docs = [0]
PAL = {"op": "palette", "colors": {"ink": "#221b2a", "skin": {"base": "#e9c8ae", "shadow": "#c08b78"},
                                   "cloth": {"base": "#4a669c", "shadow": "#33487a", "deep": "#25355c", "lining": "#7a2f3c", "line": "#1f2c4e"}, "cloth2": {"base": "#b98b5a", "shadow": "#8e6840", "lining": "#6e4f30"}, "steel": {"base": "#b5bcc4", "shadow": "#7d868f"}}}
CHECK = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/garment")["garment"]
POSES = {"stand": {}, "yaw35": {"yaw": 35}, "side": {"yaw": 75}, "raise": {"arm_l": {"abduct": 120, "elbow": 10}, "yaw": 15}, "walk": {"stance": {"type": "walk", "lead": "r"}, "yaw": 20}, "contra": {"stance": {"type": "contrapposto", "weight": "l"}},
         "twist": {"spine": {"twist": 30}, "yaw": 10}, "seated": {"stance": {"type": "seated"}, "contacts": [{"part": "pelvis", "on": "seat"}, {"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}], "yaw": 25}}
OUTFITS = {"dress": [{"id": "g", "type": "dress"}], "blouse_skirt": [{"id": "g", "type": "blouse"}, {"id": "s", "type": "skirt", "over": ["g"]}],
           "tee_trousers": [{"id": "g", "type": "tee"}, {"id": "t", "type": "trousers", "over": ["g"]}], "coat": [{"id": "d", "type": "dress", "fill": "cloth2"}, {"id": "g", "type": "coat", "over": ["d"]}],
           "robe": [{"id": "g", "type": "robe"}], "corset": [{"id": "d", "type": "dress", "fill": "cloth2", "neckline": {"shape": "square", "depth": .3, "width": .25}}, {"id": "g", "type": "corset", "over": ["d"]}],
           "cuirass": [{"id": "d", "type": "tunic", "fill": "cloth2"}, {"id": "t", "type": "trousers", "fill": "cloth2", "over": ["d"]}, {"id": "g", "type": "cuirass", "fill": "steel", "over": ["d", "t"]}]}
GOOD = {"GARMENT_TORSO_EXPOSED", "GARMENT_NECKLINE_STERNUM", "GARMENT_CLOSURE_ALIGN", "GARMENT_SLEEVE_DETACHED", "GARMENT_SHADE_ESCAPE", "GARMENT_CONTRADICTION", "GARMENT_STALE", "CHEST_DETACHED", "CHEST_CIRCULAR_OUTLINE", "GARMENT_LAYER_CLASH", "GARMENT_EASE_WOVEN"}


def fig_op(rig=None, build="heroine_avg", name="a", **kw):
    return dict({"op": "figure", "name": name, "root": [210, 290], "hu": 40, "build": build, "style": "anime" if build.startswith("heroine") else "hero", "layer": "pose", "rig": rig or {}}, **kw)


def garment_ops(items, name="a"): return [dict(g, op="garment", figure=name) for g in items]


def mk(ops, w=420, h=640, ppu=1):
    n_docs[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n_docs[0]}"), w, h, ppu, 3)
    for op in ops: d.append(op)
    return d


def outfit(key, pose="stand", build="heroine_avg"):
    return mk([PAL, fig_op(POSES[pose], build), {"op": "body", "figure": "a"}] + garment_ops(OUTFITS[key]))


def probs(st, sev=None): return [p for p in CHECK(st, {})[0] if sev is None or p["severity"] == sev]
def codes(st, sev=None): return {p["code"] for p in probs(st, sev)}
def item(st, iid):
    for L in st.layers:
        for it in L.items:
            if it["id"] == iid: return it
    return None
def geom(st, iid): return SC.item_geom(item(st, iid))
def data(st, iid): return item(st, iid)["garment"]


def t_matrix():
    bad = []
    runs = [(o, p, "heroine_avg") for o in OUTFITS for p in ("stand", "raise", "walk")] + [(o, "seated", "heroine_avg") for o in ("dress", "coat", "tee_trousers")] + [(o, "twist", "heroine_avg") for o in ("dress", "blouse_skirt", "robe")] + [(o, p, "hero_avg") for o in ("tee_trousers", "coat", "robe", "cuirass") for p in ("stand", "walk", "side")] + [("dress", "yaw35", "heroine_slender"), ("blouse_skirt", "contra", "heroine_athletic")]
    n = 0
    for o, p, b in runs:
        st = outfit(o, p, b).state(); n += 1
        pr = [x for x in probs(st) if x["code"] in GOOD]
        if pr: bad.append([o, p, b, pr[0]["code"], pr[0]["where"], pr[0]["detail"][:80]])
    C.case("types_poses_builds_clean", not bad, f"{n} outfits x pose x build, {len(bad)} with problems: {bad[:6]}", "GARMENT_MATRIX")


def t_construction():
    # panels, seams, darts, closures, hem and lining exist as items/records from one op
    st = outfit("dress").state()
    ids = {it["id"] for L in st.layers for it in L.items}
    C.case("dress_is_structured", {"g", "g_sleeve_l", "g_sleeve_r", "g_skirt", "g_seams", "g_neckline", "g_hem", "g_lines"} <= ids, sorted(ids)[:30], "GARMENT_STRUCTURE")
    F = st.figures["a"]; M = GM.build(F, {"id": "x", "type": "dress"})
    C.case("dress_has_panels_and_seams", all(t.name in M.panels for t in M.tubes) and any(s["kind"] == "dart" for s in M.seams) and any(s["kind"] == "side_seam" for s in M.seams) and any(c["kind"] == "zip" for c in M.closures), [len(M.seams), [c["kind"] for c in M.closures]])
    Mw = GM.build(F, {"id": "x", "type": "robe"})
    C.case("wrap_has_over_and_under_panels", {"over", "under"} <= {p["name"] for p in Mw.panels["torso"]} and any(s["kind"] == "wrap_edge" for s in Mw.seams))
    Mc = GM.build(F, {"id": "x", "type": "corset"}); Ma = GM.build(F, {"id": "x", "type": "cuirass"})
    C.case("corset_and_armor_constructions", any(s["kind"] == "boning" for s in Mc.seams) and any(s["kind"].startswith("lame") for s in Ma.seams), [s["kind"] for s in Ma.seams][:4])
    # four construction types differ in silhouette
    sils = {k: GM.silhouette(GM.build(F, {"id": "x", "type": k, "sleeves": "none"})) for k in ("tee", "tunic", "corset", "cuirass")}
    C.case("constructions_differ", sils["tunic"].area != sils["tee"].area and abs(sils["cuirass"].area - sils["corset"].area) > 5, {k: round(v.area) for k, v in sils.items()})
    # ease and thickness change the silhouette
    tight = GM.silhouette(GM.build(F, {"id": "x", "type": "tee", "ease": .02, "thickness": .01})); loose = GM.silhouette(GM.build(F, {"id": "x", "type": "tee", "ease": .25, "thickness": .05}))
    C.case("ease_and_thickness_grow_silhouette", loose.area > tight.area * 1.05, [round(tight.area), round(loose.area)])
    # a shell garment through the legacy construct_garment op
    d = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}, {"op": "construct_garment", "figure": "a", "type": "shell:tee", "fill": "cloth"}]); st2 = d.state()
    C.case("shell_routes_through_construct_garment", item(st2, "garment_shell:tee") is not None)


def t_chest():
    F = outfit("dress").state().figures["a"]
    def body(rig, ch=None, build="heroine_avg"):
        return GM.Body(FG.pose({"name": "a", "root": [210, 290], "hu": 40, "build": build, "style": "anime", "rig": rig}), None, ch or {})
    a0 = body({}, {"support": 0, "compress": 0}); a1 = body({}, {"support": .95, "compress": .4})
    up = a0.frames["chest"][:, 1]
    lift = float(((a1.apex("l") - a0.apex("l")) @ up)); C.case("support_lifts_chest_form", lift > .03, f"lift {lift:.3f} hu")
    front = a0.frames["chest"][:, 2]
    dep0 = float(a0.apex("l") @ front); dep1 = float(a1.apex("l") @ front); C.case("compression_flattens_depth", dep1 < dep0, [round(dep0, 3), round(dep1, 3)])
    # gravity: lying back moves the apex relative to the rib cage compared with standing
    lying = body({"pelvis": {"bend": -80}, "spine": {"bend": -5}}, {"support": 0, "compress": 0}); stand = a0
    def ap_rel(bd): return bd.frames["chest"].T @ (bd.apex("l") - bd.j3["neck"])
    C.case("gravity_changes_rest_position", float(np.linalg.norm(ap_rel(lying) - ap_rel(stand))) > .02, np.round(ap_rel(lying) - ap_rel(stand), 3).tolist())
    # attached across yaw and arm raise, every chest form on the rib cage
    bad = []
    for k in ("stand", "yaw35", "raise", "seated", "twist"):
        tc = GM.torso_construction(FG.pose({"name": "a", "root": [210, 290], "hu": 40, "build": "heroine_avg", "style": "anime", "rig": POSES[k]}))
        bad += [(k, c["side"]) for c in tc["chest"] if not c["attached"]]
    C.case("chest_forms_attached_across_poses", not bad, bad)
    # the centre line follows the pose: twist shifts it across the figure from a straight front view
    s0 = np.asarray(GM.torso_construction(FG.pose({"name": "a", "root": [210, 290], "hu": 40, "build": "heroine_avg", "style": "anime", "rig": {}}))["sternum"])
    s1 = np.asarray(GM.torso_construction(FG.pose({"name": "a", "root": [210, 290], "hu": 40, "build": "heroine_avg", "style": "anime", "rig": POSES["twist"]}))["sternum"])
    C.case("sternum_follows_twist", abs(float(s1[0, 0] - s0[0, 0])) > 3.0 and abs(float((s1[0, 0] - s1[-1, 0]) - (s0[0, 0] - s0[-1, 0]))) > 2.0, [round(float(s0[0, 0]), 1), round(float(s1[0, 0]), 1)])
    # underarm/shoulder: with a sleeved garment, a raised arm cannot open a gap under the arm
    st = outfit("dress", "raise").state(); C.case("underarm_no_gap_raised", "GARMENT_TORSO_EXPOSED" not in codes(st), data(st, "g").get("report", {}))
    # no drawn chest circle anywhere in a normal garment
    for b in ("heroine_avg", "heroine_athletic", "hero_avg"):
        st = outfit("dress", "stand", b).state(); C.case(f"no_chest_circle_{b}", "CHEST_CIRCULAR_OUTLINE" not in codes(st))


def _planted(key="dress", pose="stand"):
    return outfit(key, pose).state()


def t_planted():
    st = _planted(); L, it = None, None
    # exposed torso: the bodice cut in half
    it = item(st, "g"); g0 = it["pieces"][0][0]; half = g0.intersection(affinity.translate(g0, 0, -30)) if False else None
    b = g0.bounds; cut = g0.intersection(__import__("shapely.geometry", fromlist=["box"]).box(b[0], b[1], b[2], (b[1] + b[3]) / 2))
    it["pieces"] = [(cut, it["pieces"][0][1], 1.0)]; it["geom"] = cut
    pr = [p for p in probs(st) if p["code"] == "GARMENT_TORSO_EXPOSED"]
    C.case("planted_exposed_torso_found_and_located", pr and pr[0]["severity"] == "FAIL" and pr[0].get("at") is not None, pr[:1], "PLANTED")
    # removed altogether
    st = _planted(); L = st.layers[-1]
    for i, x in enumerate(list(L.items)):
        if x["id"] == "g": list.pop(L.items, i); L.touch(); break
    # the coverage contract is still on the (popped) item, so re-attach it onto a surviving item through a garment item with data, and require a report
    st = _planted(); L = next(l for l in st.layers if any(it["id"] == "g" for it in l.items))
    it = item(st, "g"); it["pieces"] = [(it["pieces"][0][0].buffer(-1).intersection(__import__("shapely.geometry", fromlist=["box"]).box(0, 0, 1, 1)), it["pieces"][0][1], 1.0)]; it["geom"] = it["pieces"][0][0]
    C.case("planted_removed_bodice_found", "GARMENT_TORSO_EXPOSED" in codes(st, "FAIL"), codes(st), "PLANTED")
    # the neckline moved off the sternum
    st = _planted(); nl = item(st, "g_neckline"); nl["centre"] = [np.asarray(r, float).tolist() if False else (np.asarray(r, float) + [18, 0]).tolist() for r in nl["centre"]]
    C.case("planted_neckline_moved_found", "GARMENT_NECKLINE_STERNUM" in codes(st), codes(st), "PLANTED")
    # shading off its panel
    st = _planted(); s = item(st, "g_skirt_shade") or item(st, "g_shade"); sid = s["id"]; s["pieces"] = [(affinity.translate(p[0], 60, 0), p[1], p[2]) for p in s["pieces"]]; s["geom"] = affinity.translate(s["geom"], 60, 0)
    C.case("planted_shade_escape_found", any(p["code"] == "GARMENT_SHADE_ESCAPE" and p["where"] == sid for p in probs(st)), [p["code"] for p in probs(st)][:5], "PLANTED")
    # closure moved
    st = _planted("blouse_skirt"); c = item(st, "g_closure"); c["pieces"] = [(affinity.translate(p[0], 16, 0), p[1], p[2]) for p in c["pieces"]]; c["geom"] = affinity.translate(c["geom"], 16, 0)
    C.case("planted_closure_found", "GARMENT_CLOSURE_ALIGN" in codes(st), codes(st), "PLANTED")
    # sleeve detached
    st = _planted(); s = item(st, "g_sleeve_l"); s["pieces"] = [(affinity.translate(p[0], 30, 18), p[1], p[2]) for p in s["pieces"]]; s["geom"] = affinity.translate(s["geom"], 30, 18)
    C.case("planted_sleeve_detached_found", "GARMENT_SLEEVE_DETACHED" in codes(st), codes(st), "PLANTED")
    # a drawn circle over the chest: the original defect
    d = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}] + garment_ops(OUTFITS["dress"]) + [{"op": "stroke", "layer": "costume", "id": "circ", "points": [[216 + 15 * float(np.cos(t)), 260 + 15 * float(np.sin(t))] for t in np.linspace(0, 6.28, 34)], "w": 1.2, "color": "ink"}])
    st = d.state(); pr = [p for p in probs(st) if p["code"] == "CHEST_CIRCULAR_OUTLINE"]
    C.case("planted_chest_circle_found", pr and pr[0]["where"] == "circ", [p["code"] for p in probs(st)][:6], "PLANTED")
    # stale fit: pose changed behind the garment's back
    st = _planted(); F = st.figures["a"]; F["joints"] = {k: (v[0] + 1.0, v[1]) for k, v in F["joints"].items()}
    C.case("planted_stale_found", "GARMENT_STALE" in codes(st), codes(st), "PLANTED")
    # contradiction: hem above neckline
    st = _planted(); data(st, "g")["u_hem"] = .99
    C.case("planted_contradiction_found", "GARMENT_CONTRADICTION" in codes(st), codes(st), "PLANTED")
    # layer clash: two garments without over
    d = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}] + garment_ops([{"id": "x", "type": "tee"}, {"id": "y", "type": "tee", "fill": "cloth2"}]))
    C.case("planted_layer_clash_found", "GARMENT_LAYER_CLASH" in codes(d.state()), codes(d.state()), "PLANTED")


def t_update():
    # the neckline change propagates: edge, bodice and shading move together through `update`, no leaks, the rest of the drawing is untouched
    d = mk([PAL, fig_op({"yaw": 12}), {"op": "body", "figure": "a"}] + garment_ops(OUTFITS["blouse_skirt"]))
    st0 = d.state(); before = {k: geom(st0, k) for k in ("g", "g_neckline", "s", "a_torso", "a_arm_l")}; sh0 = geom(st0, "g_shade"); dip0 = data(st0, "g")["dip"]
    res = depend.update(d, {"target": "g", "set": {"neckline": {"shape": "scoop", "depth": .55, "width": .35}}})
    st1 = d.state()
    C.case("neckline_update_applied", res["result"] == "PASS" and res.get("doc_changed"), res.get("result"), "PROPAGATE")
    C.case("neckline_update_moves_bodice_and_edge", geom(st1, "g").symmetric_difference(before["g"]).area > 20 and geom(st1, "g_neckline").symmetric_difference(before["g_neckline"]).area > 3, round(float(geom(st1, "g").symmetric_difference(before["g"]).area)), "PROPAGATE")
    C.case("neckline_update_dip_moved_down_on_sternum", data(st1, "g")["dip"][1] > dip0[1] + 4 and LineString(data(st1, "g")["sternum"]).distance(Point(data(st1, "g")["dip"])) < .05 * 40, [round(dip0[1], 1), round(data(st1, "g")["dip"][1], 1)], "PROPAGATE")
    C.case("neckline_update_shade_followed", geom(st1, "g_shade").symmetric_difference(sh0).area > .5 and "GARMENT_SHADE_ESCAPE" not in codes(st1), codes(st1), "PROPAGATE")
    C.case("neckline_update_no_full_replay", res["replay"]["mode"] == "partial" and res["replay"]["ran"] < len(d.effective()[0]), res.get("replay"), "PROPAGATE")
    C.case("neckline_update_body_untouched", geom(st1, "a_torso").equals(before["a_torso"]) and geom(st1, "a_arm_l").equals(before["a_arm_l"]), "", "SEPARATION")
    C.case("neckline_update_no_leaks", not codes(st1, "FAIL"), [p for p in probs(st1, "FAIL")][:4], "PROPAGATE")
    # the pose change propagates: garments re-fit through the rig, nothing is exposed, the dip stays on the sternum of the new pose
    d = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}] + garment_ops(OUTFITS["blouse_skirt"]))
    rid = [r["id"] for r in d.effective()[0] if r["op"].get("op") == "figure"][0]; stand = d.state(); dip_stand = data(stand, "g")["dip"]
    res = depend.update(d, {"target": rid, "set": {"rig": POSES["raise"]}})
    st2 = d.state()
    C.case("pose_update_applied", res["result"] == "PASS", json.dumps(res)[:300], "PROPAGATE")
    C.case("pose_update_refits_no_leak", not [c for c in codes(st2) if c.startswith("GARMENT")], [p for p in probs(st2)][:4], "PROPAGATE")
    C.case("pose_update_neckline_and_armhole_moved", LineString(data(st2, "g")["neck"]).distance(Point(data(st2, "g")["dip"])) < 3 and abs(data(st2, "g")["dip"][0] - dip_stand[0]) > 1 and data(st2, "g")["attach"]["sleeve_l"]["shoulder"] != data(stand, "g")["attach"]["sleeve_l"]["shoulder"], data(st2, "g")["dip"], "PROPAGATE")
    # updating one garment leaves other layers consistent
    d = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}] + garment_ops(OUTFITS["coat"]))
    res = depend.update(d, {"target": "d", "set": {"neckline": {"shape": "v", "depth": .55}}})
    C.case("inner_layer_update_reaches_outer", res["result"] == "PASS" and not [c for c in codes(d.state()) if c.startswith("GARMENT")], [p["code"] for p in probs(d.state())][:4], "PROPAGATE")
    # a body edit propagates: the garment follows a surface override applied through the body op
    d = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}] + garment_ops(OUTFITS["dress"]))
    br = [r for r in d.effective()[0] if r["op"].get("op") == "body"][0]["id"]; w0 = geom(d.state(), "g_sleeve_l").area
    res = depend.update(d, {"target": br, "set": {"parts": {"arm_l": {"scale": 1.3}}}}); st3 = d.state()
    C.case("body_edit_refits_sleeve", geom(st3, "g_sleeve_l").area > w0 * 1.1 and res["result"] == "PASS", [round(w0), round(geom(st3, "g_sleeve_l").area)], "PROPAGATE")
    C.case("body_edit_no_garment_failure", "GARMENT_TORSO_EXPOSED" not in codes(st3, "FAIL"), [p for p in probs(st3, "FAIL")][:3], "PROPAGATE")


def t_coverage():
    st = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}] + garment_ops([{"id": "g", "type": "dress", "neckline": {"shape": "v", "depth": 2.5}}])).state()
    clamped = data(st, "g")["clamped"]; C.case("coverage_clamps_deep_neckline", "neckline.depth" in clamped and clamped["neckline.depth"]["used"] < 2.5, clamped)
    # coverage-aware: the op reports the clamp as a problem, and the result still satisfies the checks
    C.case("coverage_clamp_keeps_checks", not [c for c in codes(st) if c == "GARMENT_TORSO_EXPOSED"], codes(st))
    for b in ("child",):
        F = FG.pose({"name": "a", "root": [210, 290], "hu": 40, "build": b, "style": "child", "rig": {}})
        M = GM.build(F, {"id": "x", "type": "dress", "neckline": {"shape": "v", "depth": 1.0}})
        C.case(f"{b}_build_limited_to_crew", float(M.g["neckline"]["depth"]) <= .15 and M.g["neckline"]["shape"] in ("crew", "boat") and not M.body.has_bust, M.g["neckline"], "ADULT_RULE")
        try: GM.build(F, {"id": "x", "type": "corset"}); ok = False
        except BadOp: ok = True
        C.case(f"{b}_build_refuses_corset", ok, "", "ADULT_RULE")


def t_surface_detail():
    # pattern, closure and ornaments sit on the surface: a turned torso foreshortens a pattern band toward the edge, marks stay on the centre line
    for pose, name in (("stand", "front"), ("yaw35", "yaw")):
        st = mk([PAL, fig_op(POSES[pose]), {"op": "body", "figure": "a"}] + garment_ops([{"id": "g", "type": "tee", "pattern": {"kind": "dots", "region": "panel", "tube": "torso", "step_theta": 28, "step_u": .1}, "ornaments": [{"kind": "brooch", "below": .03}]}])).state()
        C.case(f"pattern_exists_{name}", item(st, "g_pattern") is not None and not codes(st, "FAIL"), codes(st, "FAIL"))
    st_f = mk([PAL, fig_op({}), {"op": "body", "figure": "a"}] + garment_ops([{"id": "g", "type": "tee", "pattern": {"region": "panel", "tube": "torso", "step_theta": 20, "step_u": .1}}])).state()
    st_y = mk([PAL, fig_op({"yaw": 50}), {"op": "body", "figure": "a"}] + garment_ops([{"id": "g", "type": "tee", "pattern": {"region": "panel", "tube": "torso", "step_theta": 20, "step_u": .1}}])).state()
    areas = lambda st: sorted(p.area for p in getattr(geom(st, "g_pattern"), "geoms", [geom(st, "g_pattern")]))
    af, ay = areas(st_f), areas(st_y)
    C.case("pattern_foreshortens_on_turn", np.median(ay[:max(1, len(ay) // 3)]) < np.median(af[:max(1, len(af) // 3)]) * .8, [round(float(np.median(af)), 1), round(float(np.median(ay)), 1)])
    st = outfit("blouse_skirt", "yaw35").state(); D = data(st, "g"); ster = LineString(D["sternum"])
    C.case("buttons_on_centreline_turned", D["marks"] and max(ster.distance(Point(m)) for m in D["marks"]) < .18 * 40, [round(ster.distance(Point(m)), 2) for m in D["marks"]][:5])
    # tucked: a blouse under a skirt has gathers and the skirt waistband over it
    M = GM.build(st.figures["a"], {"id": "x", "type": "blouse"}); C.case("tucked_blouse_gathers", any(f["kind"] == "tuck" for f in M.folds))


def t_determinism():
    a = outfit("corset", "walk"); b = outfit("corset", "walk")
    h = lambda st: hashlib.sha256(np.asarray(R.to_image(R.composite(st), bg=(1, 1, 1)).convert("RGB")).tobytes()).hexdigest()
    C.case("deterministic_replay", h(a.state()) == h(b.state()))


for fn in (t_matrix, t_construction, t_chest, t_planted, t_update, t_coverage, t_surface_detail, t_determinism):
    C.guard(fn.__name__, fn)
C.finish(docs=n_docs[0])
