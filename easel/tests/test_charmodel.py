#!/usr/bin/env python3
"""Phase 15, character consistency: a versioned model file, the identity check across real head turns (three characters, off-grid yaws, pitches, rolls), planted breaks (eye colour, proportion drift, moved features, hairstyle loss, costume, body), corrections that persist, exaggeration and expression bounds, version choice, and model sheets. Tolerances are calibrated from sweeps of the same drawings; the demo script shows the pictures. Does not judge likeness."""
import copy, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import core, charmodel as CM, ops as OPS  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_charmodel")
TD = scratch("easel_charmodel_")
n = [0]
DIR = os.path.join(EASEL, "examples", "characters")
PAL = {"op": "palette", "colors": {"ink": "#221b2a", "skin": {"base": "#fbe2d0", "shadow": "#eab7a6", "line": "#a05a58"}}}
SHIPPED = {k: CM.load(os.path.join(DIR, f"{k}.model.json")) for k in ("vesna", "kai", "orrin")}
STORES = {k: dict(s, versions=s["versions"][:1]) for k, s in SHIPPED.items()}      # the cases below number versions from the first approval


def mk(ops, w=420, h=460, ppu=1):
    n[0] += 1; d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 3)
    for o in ops: d.append(o)
    return d


def draw(store, **k): return dict(k, op="char_draw", model=store["name"], id=k.pop("id", "h"), at=k.pop("at", [210, 200]), h=k.pop("h", 180))


def doc(store, *rest, version=None): return mk([PAL, CM.use_op(store, version)] + list(rest))
def rep(d, name="h", version=None):
    st = d.state(); mv = CM.model_version(st, st.char_instances[name]["model"], version) if version else None
    return CM.compare(st, name, mv=mv)
def codes(r, sev=None): return {p["code"] for p in r[1] if sev is None or p["severity"] == sev}


CHECK = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/charmodel")["charmodel"]


def t_store():
    s = STORES["vesna"]; v = CM.get_version(s)
    C.case("model_has_three_part_approval", all(k in v["approved"] for k in ("tables", "hair_silhouettes", "colours")) and v["approved"]["tables"]["yaw_grid"] == CM.YAW_GRID, sorted(v["approved"]))
    s2 = CM.new_store({"name": "x", "system": {"sex": "f"}}, approved={"tables": {}})
    s3 = CM.add_version(copy.deepcopy(s2), {"name": "x", "system": {"sex": "m"}}, "male"); same = CM.add_version(copy.deepcopy(s3), s3["versions"][-1]["def"], "noop")
    C.case("versions_append_and_noop_is_no_version", len(s3["versions"]) == 2 and len(same["versions"]) == 2 and s3["versions"][1]["parent"] == 1, len(same["versions"]))
    p = CM.save(s3, os.path.join(TD, "x.model.json")); C.case("roundtrip_save_load", CM.load(p)["versions"][-1]["sha"] == s3["versions"][-1]["sha"])
    raw = json.load(open(p)); raw["versions"][0]["def"]["system"]["sex"] = "m"; json.dump(raw, open(p, "w"))
    try: CM.load(p); C.case("tampered_model_refused", False, "loaded")
    except BadOp: C.case("tampered_model_refused", True)


def sweep_ok(name, cases):
    """every view in `cases` must have no FAIL and no proportion WARN against the model"""
    bad = []; ratios = {}
    s = STORES[name]
    ops = [PAL, CM.use_op(s)] + [dict(c, op="char_draw", model=name, id=f"t{i}", at=[210, 200], h=160, layer_prefix=f"t{i}.") for i, c in enumerate(cases)]
    st = mk(ops).state()
    for i, c in enumerate(cases):
        r, p = CM.compare(st, f"t{i}")
        if r["result"] == "FAIL" or any(x["code"] in ("CHAR_PROPORTION_DRIFT", "CHAR_FACE_SILHOUETTE") for x in p): bad.append((name, c, [(x["code"], x["detail"][:80]) for x in p]))
        for g, v in (r.get("group_ratio") or {}).items(): ratios[g] = max(ratios.get(g, 0), v)
    return bad, ratios


# held out from the calibration sweep in charmodel.py (which used +-5..85 by 10 and pitch +-10)
OFF_GRID = [dict(yaw=y) for y in (-87, -63, -42, -27, -12, -3, 3, 12, 27, 38, 42, 53, 67, 87)]
OFF_PITCH = [dict(yaw=y, pitch=p) for y, p in ((-40, -12), (-12, 7), (0, -7), (10, 14), (30, -14), (62, 12), (72, -8))]
ROLLED = [dict(yaw=y, pitch=p, roll=r) for y, p, r in ((14, -8, -12), (-30, 6, 9), (52, 10, 15), (-68, -4, -7))]


def t_head_turns():
    # the point of this phase: a real turn of the head is not drift. Yaws, pitches and rolls the model grid does not contain, three characters
    worst = {}
    for name in STORES:
        bad_all = []
        for cases, tag in ((OFF_GRID, "yaw"), (OFF_PITCH, "pitch"), (ROLLED, "roll")):
            bad, ratios = sweep_ok(name, cases); bad_all += bad
            for g, v in ratios.items(): worst[g] = max(worst.get(g, 0), v)
            C.case(f"head_turn_passes_{name}_{tag}", not bad, bad[:2])
    C.case("calibration_ratios_reported", max(worst.values()) < CM.FAIL_RATIO, worst)


def t_expressions_and_views():
    bad = []
    for name in STORES:
        sheet = CM.effective(CM.get_version(STORES[name])["def"])["expressions"]["sheet"]
        cases = [dict(expression=e, yaw=y, pitch=p) for e in sheet for y, p in ((0, 0), (28, -6), (-52, 8))]
        ops = [PAL, CM.use_op(STORES[name])] + [dict(c, op="char_draw", model=name, id=f"e{i}", at=[210, 200], h=160, layer_prefix=f"e{i}.") for i, c in enumerate(cases)]
        st = mk(ops).state()
        for i, c in enumerate(cases):
            r, p = CM.compare(st, f"e{i}")
            if r["result"] == "FAIL": bad.append((name, c["expression"], c["yaw"], [(x["code"], x["detail"][:90]) for x in p if x["severity"] == "FAIL"]))
    C.case("expressions_pass_identity_at_three_views", not bad, bad[:3])


def t_planted():
    s = STORES["vesna"]; base = draw(s, yaw=30, pitch=-5)
    r0 = rep(doc(s, base)); C.case("clean_drawing_passes", r0[0]["result"] == "PASS", r0[1][:2])
    # eye colour: the two iris items are repainted
    d = doc(s, base, {"op": "edit", "target": "h_iris_l", "set": {"fill": "#c8862a"}}, {"op": "edit", "target": "h_iris_r", "set": {"fill": "#c8862a"}})
    r = rep(d); C.case("eye_colour_change_flagged", "CHAR_COLOUR_DRIFT" in codes(r, "FAIL"), r[1][:2])
    # one eye only
    d = doc(s, base, {"op": "edit", "target": "h_iris_r", "set": {"fill": "#c8862a"}}); r = rep(d); C.case("one_iris_recoloured_flagged", "CHAR_COLOUR_DRIFT" in codes(r, "FAIL"), r[1][:2])
    # proportion drift in the drawing: an eye moved and enlarged
    for tid, tr, tag in (("h_eye_l", {"translate": [14, 0]}, "moved_eye"), ("h_eye_r", {"scale": 1.3, "origin": [260, 200]}, "enlarged_eye")):
        d = doc(s, base, dict(op="transform", target=tid, **tr)); r = rep(d)
        C.case(f"proportion_drift_item_{tag}", "CHAR_PROPORTION_DRIFT" in codes(r), r[1][:2])
    # a drifted definition: the model's own eyes and jaw changed without a new version
    bad = copy.deepcopy(CM.get_version(s)["def"]); bad["system"]["eye_w"] = bad["system"]["eye_w"] * 1.18; bad["system"]["jaw"] = 1.22
    st_b = CM.add_version(copy.deepcopy(s), bad, "drift"); d2 = mk([PAL, CM.use_op(st_b, 1), CM.use_op(st_b, 2), dict(base, version=2)]); r = CM.compare(d2.state(), "h", mv=CM.model_version(d2.state(), "vesna", 1), inst=None)
    C.case("proportion_drift_definition", "CHAR_PROPORTION_DRIFT" in codes(r, "FAIL"), r[1][:2])
    # the same drift, at three other views and for other characters, stays visible
    for name in ("kai", "orrin"):
        st2 = STORES[name]; b2 = copy.deepcopy(CM.get_version(st2)["def"]); b2["system"]["eye_w"] = b2["system"].get("eye_w", .2) * 1.2 if name == "kai" else .24
        s3 = CM.add_version(copy.deepcopy(st2), b2, "drift"); hits = 0
        for yaw in (-40, 10, 55):
            d3 = mk([PAL, CM.use_op(s3, 1), CM.use_op(s3, 2), dict(op="char_draw", model=name, version=2, id="h", at=[210, 200], h=170, yaw=yaw)])
            r3 = CM.compare(d3.state(), "h", mv=CM.model_version(d3.state(), name, 1)); hits += "CHAR_PROPORTION_DRIFT" in codes(r3)
        C.case(f"proportion_drift_all_views_{name}", hits == 3, hits)
    # hairstyle loss: masses deleted; a wrong style at the same view
    dh = doc(s, base); stdh = dh.state(); ids = [i.split("_", 1)[1] for L in stdh.layers for it in L.items for i in [it["id"]] if i.startswith("h_hm_") or i.startswith("h_lk_")]
    d = doc(s, base, *[{"op": "delete", "target": "h_" + i} for i in ids]); r = rep(d); C.case("hair_deleted_flagged", "CHAR_HAIRSTYLE_LOST" in codes(r, "FAIL"), r[1][:2])
    # a real hairstyle change that the model doesn't know, drawn through a rogue definition
    rog = copy.deepcopy(CM.get_version(s)["def"]); rog["hairstyles"]["default"] = {"style": "short", "part": -20}
    s4 = CM.add_version(copy.deepcopy(s), rog, "short hair"); d4 = mk([PAL, CM.use_op(s4, 1), CM.use_op(s4, 2), dict(base, version=2)]); r4 = CM.compare(d4.state(), "h", mv=CM.model_version(d4.state(), "vesna", 1))
    C.case("hairstyle_change_flagged", "CHAR_HAIR_SILHOUETTE" in codes(r4) or "CHAR_HAIRSTYLE_LOST" in codes(r4), r4[1][:2])
    # a declared variant is not a loss
    r5 = rep(doc(s, draw(s, yaw=30, hair="up"))); C.case("declared_hair_variant_passes", r5[0]["result"] == "PASS", r5[1][:3])
    # distinguishing feature: deleted, and a mirrored mole
    d = doc(s, base, {"op": "delete", "target": "h_cf_mole"}); r = rep(d); C.case("feature_deleted_flagged", "CHAR_FEATURE_MISSING" in codes(r, "FAIL"), r[1][:2])
    for mname, sid, fid in (("kai", "kai", "scar"), ("orrin", "orrin", "moustache")):
        d = doc(STORES[mname], draw(STORES[mname], yaw=15), {"op": "delete", "target": f"h_cf_{fid}"}); r = rep(d); C.case(f"feature_deleted_flagged_{mname}", "CHAR_FEATURE_MISSING" in codes(r, "FAIL"), r[1][:2])
    d = doc(s, base, {"op": "transform", "target": "h_cf_mole", "translate": [-70, 0]}); r = rep(d); C.case("mirrored_feature_flagged", "CHAR_FEATURE_MOVED" in codes(r, "FAIL"), r[1][:2])
    # feature hidden at the far side is not a miss
    r6 = rep(doc(s, draw(s, yaw=80))); C.case("mole_hidden_when_turned_away", not any(f["state"] == "missing" for f in r6[0]["features"]) and r6[0]["result"] != "FAIL", (r6[0]["features"], r6[1][:2]))
    # view mismatch: a head at 30 claims yaw -30: the spec's own view is contradicted (metadata only) -- the fit is independent of the claim
    st = doc(s, base).state(); inst = copy.deepcopy(st.char_instances["h"]); inst["yaw"] = -30.0
    r7 = CM.compare(st, "h", inst=inst); C.case("view_mismatch_flagged", any(p["code"] in ("CHAR_VIEW_MISMATCH", "CHAR_PROPORTION_DRIFT") for p in r7[1]), r7[1][:2])


def t_version_comparison():
    s = copy.deepcopy(STORES["kai"]); v1 = CM.get_version(s); d2 = copy.deepcopy(v1["def"]); d2["palette"]["iris"] = "#3c9a5a"     # a redesign: green eyes
    s2 = CM.reapprove(CM.add_version(s, d2, "new eyes"), yaw_grid=[0, 30], pitch_grid=[0], silh_yaws=[20])
    a = [PAL, CM.use_op(s2, 1), CM.use_op(s2, 2), dict(draw(s2, yaw=20, id="old"), version=1, at=[120, 200]), dict(draw(s2, yaw=20, id="new"), version=2, at=[310, 200], layer_prefix="n.")]
    st = mk(a, w=520).state()
    r_old = CM.compare(st, "old"); C.case("old_drawing_compared_with_its_own_version", r_old[0]["compared_version"] == 1 and r_old[0]["result"] != "FAIL" and "newer_version_exists" in r_old[0], r_old[1][:2])
    r_new = CM.compare(st, "new"); C.case("new_drawing_compared_with_its_own_version", r_new[0]["compared_version"] == 2 and "CHAR_COLOUR_DRIFT" not in codes(r_new), r_new[1][:2])
    r_forced = CM.compare(st, "old", mv=CM.model_version(st, "kai", 2)); C.case("forcing_the_wrong_version_shows_the_difference", "CHAR_COLOUR_DRIFT" in codes(r_forced), r_forced[1][:2])
    # a stale drawing keeps reporting it
    C.case("newer_version_reported", r_old[0]["newer_version_exists"] == 2, r_old[0].get("newer_version_exists"))


def t_corrections():
    s = copy.deepcopy(STORES["orrin"])
    s = CM.add_correction(s, "brow-scar-higher", "the brow scar sits higher on the brow than first drawn", set_={"features": [dict(f, path=[[.13, -.17], [.16, -.1], [.18, -.04]]) if f["id"] == "scar_brow" else f for f in CM.get_version(s)["def"]["features"]]}, verify={"feature": "scar_brow"})
    s = CM.add_correction(s, "cooler-eyes", "eyes read too green at reading size", set_={"palette": {"iris": "#5a6f92"}}, verify={"palette": "iris", "hex": "#5a6f92"})
    s = CM.reapprove(s, yaw_grid=[0, 30], pitch_grid=[0], silh_yaws=[30])
    p = CM.save(s, os.path.join(TD, "orrin.model.json")); s2 = CM.load(p)
    C.case("corrections_saved_as_versions", [v["version"] for v in s2["versions"]] == [1, 2, 3] and len(CM.get_version(s2)["def"]["corrections"]) == 2)
    d = mk([PAL, CM.use_op(s2), dict(draw(s2, yaw=25))]); st = d.state(); inst = st.char_instances["h"]; L, it = st.find_item("h_iris_l")
    C.case("correction_applied_on_redraw", it["spec"]["fill"].endswith("__iris") and inst["corrections_applied"] == ["brow-scar-higher", "cooler-eyes"], inst["corrections_applied"])
    r = CM.compare(st, "h"); C.case("corrected_redraw_passes", "CHAR_CORRECTION_LOST" not in codes(r), r[1][:3])
    d2 = mk([PAL, CM.use_op(s2), dict(draw(s2, yaw=25), ignore_corrections=["cooler-eyes"])]); r2 = rep(d2); C.case("dropping_a_correction_flagged", "CHAR_CORRECTION_LOST" in codes(r2, "FAIL"), r2[1][:2])
    d3 = mk([PAL, CM.use_op(s2), draw(s2, yaw=25), {"op": "edit", "target": "h_iris_l", "set": {"fill": "#2fa080"}}]); r3 = rep(d3); C.case("editing_against_a_correction_flagged", "CHAR_CORRECTION_LOST" in codes(r3, "FAIL"), r3[1][:3])


def t_shipped_corrections():
    # the review corrections stored on disk are applied by a new drawing made from the file
    for name, cid, fid in (("kai", "scar-visible", "scar"), ("orrin", "brow-scar-visible", "scar_brow")):
        s = SHIPPED[name]; last = CM.get_version(s)
        ok_rec = any(c["id"] == cid for c in last["def"]["corrections"]) and len(s["versions"]) >= 2
        st = mk([PAL, CM.use_op(s), dict(op="char_draw", model=name, id="h", at=[210, 200], h=170, yaw=-10)]).state(); r = CM.compare(st, "h")
        C.case(f"shipped_correction_redraws_{name}", ok_rec and cid in st.char_instances["h"]["corrections_applied"] and r[0]["result"] == "PASS" and st.find_item(f"h_cf_{fid}")[1]["spec"]["weight"] > 1.0 * 170 / 262, r[1][:2])


def t_bounds():
    s = STORES["orrin"]
    for label, extra in (("expression_not_in_range", {"expression": "laugh"}), ("control_outside_range", {"expression": "surprise"}), ("intensity_outside_range", {"expression": {"emotion": "anger", "intensity": 1.4}})):
        try: doc(s, draw(s, **extra)).state(); C.case(f"refused_{label}", False, "drew")
        except BadOp as e: C.case(f"refused_{label}", "range" in e.msg if hasattr(e, "msg") else True, str(e)[:80])
    r = rep(doc(s, dict(draw(s, expression="laugh"), exceed="one-off comic beat"))); C.case("logged_exception_reported", "CHAR_EXPRESSION_RANGE" in codes(r), r[1][:2])
    k = STORES["kai"]
    try: doc(k, draw(k, exaggerate={"eye_w": 1.5})).state(); C.case("exaggeration_refused", False, "drew")
    except BadOp: C.case("exaggeration_refused", True)
    rx = rep(doc(k, draw(k, yaw=15, exaggerate={"eye_w": 1.15}))); C.case("exaggeration_inside_bounds_ok", "CHAR_PROPORTION_DRIFT" not in codes(rx, "FAIL"), rx[1][:3])
    ro = rep(doc(k, dict(draw(k, yaw=15, exaggerate={"eye_w": 1.5}), exceed="dream sequence"))); C.case("exaggeration_over_logged", "CHAR_EXAGGERATION_OVER" in codes(ro), ro[1][:3])


def t_body_and_costume():
    k = STORES["kai"]
    op = dict(op="char_figure", model="kai", id="f", root=[200, 300], hu=52, yaw=20, costume="default", head_turn=-10)
    d = doc(k, op); st = d.state(); r = CM.compare(st, "f_head")
    C.case("figure_passes", r[0]["result"] == "PASS", r[1][:3])
    r_c = rep(doc(k, op, {"op": "recolor", "target": "f_top", "color": "#7a2f3c"}), "f_head"); C.case("costume_colour_change_flagged", "CHAR_COSTUME_COLOUR" in codes(r_c, "FAIL"), r_c[1][:2])
    r_d = rep(doc(k, op, {"op": "delete", "target": "f_sash_s"}), "f_head"); C.case("sash_loss_flagged", "CHAR_COSTUME_MISSING" in codes(r_d, "FAIL"), r_d[1][:2])
    # the body drawn with another build: drift
    d2 = doc(k, op); st2 = d2.state(); F = st2.figures["f_fig"]; import figure as FG; other = FG.pose({"name": "f_fig", "root": [200, 300], "hu": 52, "build": "hero_brawny", "style": "hero", "rig": {"yaw": 20}}); st2.figures["f_fig"] = other
    r_b = CM.compare(st2, "f_head"); C.case("body_build_drift_flagged", "CHAR_BODY_DRIFT" in codes(r_b), r_b[1][:2])
    # a declared costume variant passes with its own colours and the sash on the correct side
    r_v = rep(doc(k, dict(op, costume="coat", yaw=40)), "f_head"); C.case("costume_variant_passes", r_v[0]["result"] == "PASS", r_v[1][:3])
    # sash knot sits on the character's right hip (image left) from the front, on the image right from the back
    def knot_x(yaw):
        s = doc(k, dict(op, id="g", yaw=yaw)).state(); L, it = s.find_item("g_sash_s_knot"); import scene as SC; F = s.figures["g_fig"]; return SC.item_geom(it).centroid.x - F["joints"]["pelvis"][0]
    a, b = knot_x(0), knot_x(180); C.case("sash_knot_follows_the_hip_front_and_back", a * b < 0 and abs(a) > 4 and abs(b) > 4, (round(a, 1), round(b, 1)))
    # orrin: elder build, walking, checks pass
    o = STORES["orrin"]; r_o = rep(doc(o, dict(op="char_figure", model="orrin", id="f", root=[200, 300], hu=52, pose={"yaw": 25, "stance": {"type": "walk", "lead": "l"}})), "f_head"); C.case("orrin_walk_passes", r_o[0]["result"] == "PASS", r_o[1][:3])


def t_back_and_replay():
    s = STORES["kai"]; d = doc(s, draw(s, yaw=180)); st = d.state(); ids = {it["id"] for L in st.layers for it in L.items}
    C.case("back_view_has_no_face", not any(i in ids for i in ("h_face", "h_eye_l", "h_iris_l", "h_mouth_line", "h_brow_l")) and "h_back_skull" in ids and any(i.startswith("h_hm_") for i in ids), sorted(ids)[:6])
    r = rep(doc(s, draw(s, yaw=180))); C.case("back_view_identity_pass", r[0]["result"] == "PASS" and r[0]["back"], r[1][:3])
    # replay needs no model file: the op carries the definition. A second document built from a different store file loads the same model
    p = os.path.join(TD, "kai_hermetic.model.json"); CM.save(STORES["kai"], p)
    op_use = CM.use_op(CM.load(p)); d2 = mk([PAL, op_use, draw(s, yaw=20)])
    os.remove(p); st2 = d2.state(); C.case("replay_without_model_file", "h" in st2.char_instances)
    # the same doc rendered twice is the same
    import render as RR
    a1 = RR.composite(d2.state()); d2b = Doc.open(d2.path) if hasattr(Doc, "open") else d2; a2 = RR.composite(d2b.state()); C.case("replay_identical", (a1 == a2).all(), "")
    # the op-level path: a model file referenced by path gives the same tables
    p2 = os.path.join(TD, "kai2.model.json"); CM.save(STORES["kai"], p2)
    use = CM.use_op(CM.load(p2), path=p2); st3 = mk([PAL, use, draw(s, yaw=20)]).state(); r3 = CM.compare(st3, "h"); C.case("approved_read_from_path", r3[0]["result"] != "UNMEASURED", r3[1][:2])
    # the check plugin and the char_check op wiring
    ps, st_ = CHECK(st3, {}); C.case("check_plugin_runs", isinstance(ps, list) and "char_identity" in st_, st_)
    d4 = mk([PAL, use, draw(s, yaw=20), {"op": "char_check"}]); st4 = d4.state(); C.case("char_check_op_reports", st4.op_info["reports"]["h"]["result"] != "UNMEASURED" and "h" in st4.op_info["char_check"], st4.op_info["result"])
    # no approved tables reports UNMEASURED
    s0 = CM.new_store({"name": "z", "system": {"sex": "f"}, "hairstyles": {"default": {"style": "short"}}}); r0 = CM.compare(mk([PAL, CM.use_op(s0), dict(op="char_draw", model="z", id="h", at=[200, 200], h=120)]).state(), "h"); C.case("no_approved_is_unmeasured_not_pass", r0[0]["result"] == "UNMEASURED" and "CHAR_NO_APPROVED" in codes(r0), r0[0]["result"])


def t_sheet():
    # a model sheet is generated from the file, every cell compares with its model, and carries every row: figure front/3-4/side/back, head turnaround, expressions, costume and hair variants
    s = STORES["vesna"]; ops, cells, size = CM.sheet_ops(s)
    ids = [o.get("id") for o in ops if o.get("op") in ("char_draw", "char_figure")]
    labs = [c["label"] for c in cells]
    C.case("sheet_has_required_rows", all(any(x in l for l in labs) for x in ("figure front", "figure 3/4", "figure side", "figure back", "head front", "head side", "head back", "costume", "hair")) and len([l for l in labs if l in CM.effective(CM.get_version(s)["def"])["expressions"]["sheet"]]) >= 6, labs)
    out = os.path.join(TD, "sheet.png"); d, st, reports, probs = CM.draw_sheet(s, out, ppu=1)
    from PIL import Image
    im = Image.open(out); C.case("sheet_renders_full_size", im.size == size, im.size)
    C.case("sheet_cells_no_identity_fail", not [k for k, r in reports.items() if r["result"] == "FAIL"], {k: [p["code"] for p in r["problems"]] for k, r in reports.items() if r["result"] == "FAIL"})


C.guard("store", t_store); C.guard("head_turns", t_head_turns); C.guard("expressions", t_expressions_and_views); C.guard("planted", t_planted); C.guard("version", t_version_comparison); C.guard("corrections", t_corrections); C.guard("shipped", t_shipped_corrections); C.guard("bounds", t_bounds); C.guard("body", t_body_and_costume); C.guard("back_replay", t_back_and_replay); C.guard("sheet", t_sheet)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
