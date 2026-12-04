#!/usr/bin/env python3
"""Phase 9: drapery. Folds are editable structures with causes on garment surfaces; families and materials behave differently; large/medium/small hierarchy; density and style simplification; hem thickness; shadows and highlights follow a fold edit;
planted unsupported folds, bad crossings, convex-side folds, and a flat hem are found; a pose edit recomputes only the folds it touches. Seated drape covers the lap with a curved hem. Does not judge how drapery looks: see the phase report."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, depend, drapery as DR, figure as FG, garment as GM, ops as OPS  # noqa: E402
from core import Doc  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

C = Cases("easel.test_drapery")
TD = scratch("easel_drapery_")
n_docs = [0]
PAL = {"op": "palette", "colors": {"ink": "#221b2a", "skin": {"base": "#e9c8ae", "shadow": "#c08b78"}, "cloth": {"base": "#4a669c", "shadow": "#33487a", "deep": "#25355c", "lining": "#7a2f3c", "line": "#1f2c4e"}, "cloth2": {"base": "#b98b5a", "shadow": "#8e6840", "lining": "#6e4f30"}}}
SEAT = {"stance": {"type": "seated"}, "contacts": [{"part": "pelvis", "on": "seat"}, {"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}], "yaw": 25}
POSES = {"stand": {}, "seated": SEAT, "walk": {"stance": {"type": "walk", "lead": "r"}, "yaw": 20}, "bend": {"arm_l": {"abduct": 35, "elbow": 110}, "arm_r": {"abduct": 20, "elbow": 75}, "yaw": 20}, "raise": {"arm_l": {"abduct": 120, "elbow": 10}, "yaw": 15}}
CHECK = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/drapery")["drapery"]
GCHECK = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/garment")["garment"]
GOOD_G = {"GARMENT_TORSO_EXPOSED", "GARMENT_NECKLINE_STERNUM", "GARMENT_CLOSURE_ALIGN", "GARMENT_SLEEVE_DETACHED", "GARMENT_SHADE_ESCAPE", "GARMENT_CONTRADICTION", "GARMENT_STALE"}


def fig(rig=None): return {"op": "figure", "name": "a", "root": [210, 290], "hu": 40, "build": "heroine_avg", "style": "anime", "layer": "pose", "rig": rig or {}}
def garment(**k): return dict({"op": "garment", "figure": "a", "id": "g", "type": "dress", "drape": True}, **k)


def mk(ops):
    n_docs[0] += 1; d = Doc.create(os.path.join(TD, f"d{n_docs[0]}"), 420, 640, 1, 3)
    for op in ops: d.append(op)
    return d


def doc(pose="stand", gs=None):
    gs = gs or [garment()]
    ops = [PAL, fig(POSES[pose]), {"op": "body", "figure": "a"}]
    for g in gs: ops += [g, {"op": "drapery", "garment": g.get("id", "g")}]
    return mk(ops)


def item(st, iid): return next((i for L in st.layers for i in L.items if i["id"] == iid), None)
def plan(st, gid="g"): return item(st, f"{gid}_drape_ridges")["drape"]
def probs(st): return CHECK(st, {})[0]
def codes(st, sev=None): return {p["code"] for p in probs(st) if sev is None or p["severity"] == sev}
def folds(st, gid="g"): return plan(st, gid)["folds"]
def active(st, gid="g"):
    p = plan(st, gid); s = set(p["active"]); return [f for f in p["folds"] if f["id"] in s]


def t_causes():
    bad = []
    for pose in ("stand", "seated", "walk"):
        st = doc(pose).state()
        for f in folds(st):
            if f["cause"]["type"] not in DR.CAUSES or f["family"] not in DR.FAMILIES or f["rank"] not in DR.RANKS: bad.append(f["id"])
            if not f.get("support"): bad.append("no support " + f["id"])
    C.case("every_fold_has_a_cause_family_and_support", not bad, bad[:6], "DRAPE_CAUSE")
    st = doc("seated").state(); fam = {f["family"] for f in active(st)}
    C.case("seated_lap_families", "diaper" in fam and "pipe" in fam, fam, "DRAPE_SEATED")
    st = doc("walk").state(); causes = {f["cause"]["type"] for f in active(st)}
    C.case("walk_has_contact_cause", "contact" in causes, causes, "DRAPE_WALK")


def t_families_editable():
    a = doc("stand").state(); b = doc("stand", [garment(drape={"edits": [{"id": "skirt.pipe.1", "theta": 18, "depth": 1.6}]})]).state()
    fa = {f["id"]: f for f in folds(a)}; fb = {f["id"]: f for f in folds(b)}
    ok = fa["skirt.pipe.1"]["spine"] != fb["skirt.pipe.1"]["spine"] and fb["skirt.pipe.1"].get("edited")
    C.case("one_fold_edited", ok, str(fb["skirt.pipe.1"])[:200])
    same = all(fa[k]["spine"] == fb[k]["spine"] and fa[k]["depth"] == fb[k]["depth"] for k in fa if k != "skirt.pipe.1")
    C.case("others_unchanged_after_edit", same, "other spines identical")
    c = doc("stand", [garment(drape={"families": {"pipe": {"depth": 0.0}}})]).state()
    C.case("family_edit_all_of_a_family", all(f["depth"] == 0 for f in folds(c) if f["family"] == "pipe"), "pipe family depth 0")
    # the surface changes with the edit: the shadow and highlight shapes move with it
    sa = item(a, "g_drape_skirt_shadow"); sb = item(b, "g_drape_skirt_shadow"); la = item(a, "g_drape_skirt_light"); lb = item(b, "g_drape_skirt_light")
    moved = sa["pieces"][0][0].symmetric_difference(sb["pieces"][0][0]).area > 1
    C.case("shadow_follows_one_fold_edit", moved, "shadow shape changed")
    moved2 = la["pieces"][0][0].symmetric_difference(lb["pieces"][0][0]).area > .5
    C.case("highlight_follows_one_fold_edit", moved2, "highlight shape changed")


def t_material():
    out = {}
    for m in ("silk", "cotton", "linen", "wool", "leather", "stiff"):
        st = doc("stand", [garment(material=m)]).state(); p = plan(st); fs = active(st)
        large = [f for f in fs if f["rank"] == "large" and f["family"] == "pipe"]
        out[m] = {"cloth": p["cloth"], "n_large": len(large), "w": float(np.mean([f["width"] for f in large])) if large else 0, "depth": float(np.mean([f["depth"] for f in large])) if large else 0, "n_all": len(fs)}
    C.case("six_materials_resolve", all(out[m]["cloth"] == m for m in out), out)
    C.case("silk_many_narrow_wool_few_wide", out["silk"]["n_large"] > out["wool"]["n_large"] and out["silk"]["w"] < out["wool"]["w"] and out["wool"]["depth"] > out["silk"]["depth"], out)
    C.case("materials_differ_pairwise", len({(o["n_large"], round(o["w"], 3), round(o["depth"], 3)) for o in out.values()}) >= 5, out)
    leather = doc("bend", [garment(material="leather")]).state(); silk = doc("bend", [garment(material="silk")]).state()
    hl = sum(1 for f in active(leather) if f["family"] == "half_lock"); hs = sum(1 for f in active(silk) if f["family"] == "half_lock")
    C.case("stiff_cloth_fewer_joint_folds", hl <= hs, f"leather {hl} silk {hs}")


def t_direction():
    bad = []
    for pose in ("stand", "bend", "walk", "seated"):
        st = doc(pose).state(); bad += [(pose, p["code"], p["where"]) for p in probs(st) if p["severity"] == "FAIL"]
    C.case("no_fails_on_valid_poses", not bad, bad[:6], "DRAPE_VALID")
    st = doc("bend").state(); hl = [f for f in active(st) if f["family"] == "half_lock"]
    # DATA/costumes: below 100 deg about 2.3 folds; arm_r elbow 75 -> at least two; arm_l 110 -> one or two
    bad_count = []
    for tube in ("sleeve_r", "sleeve_l"):
        fs = [f for f in hl if tube in f["id"]]
        ang = fs[0]["cause"]["angle"] if fs else 180
        lo, hi = (1, 1) if ang >= 130 else ((1, 2) if ang >= 100 else (1, 4))
        if not (lo <= len(fs) <= hi): bad_count.append((tube, ang, len(fs)))
    C.case("fold_count_by_joint_angle", hl and not bad_count, f"{[(f['id'], round(f['cause']['angle'])) for f in hl]} bad {bad_count}", "DRAPE_COUNT_TABLE")
    pulls = [f for f in active(doc("bend", [garment(type="tee")]).state()) if f["family"] == "pull" and f["cause"].get("angle_off_axis") is not None]
    C.case("pull_angles_measured_range", pulls and all(4 < abs(f["cause"]["angle_off_axis"]) < 32 for f in pulls), [round(f["cause"]["angle_off_axis"], 1) for f in pulls][:8])
    fs = [f for f in active(doc("stand").state()) if f["family"] == "pipe" and f["rank"] == "large"]
    C.case("pipes_hang_downward", fs and all(f["spine"][-1][1] > f["spine"][0][1] for f in fs), "u increases to hem")


def t_hierarchy():
    st = doc("stand").state(); p = plan(st); r = p["ranks"].get("skirt", {})
    C.case("large_lines_longest", r.get("large") and r.get("medium") and np.median(r["large"]) > np.median(r["medium"]), {k: round(float(np.median(v)), 2) for k, v in r.items()})
    fs = active(st); wd = {k: np.mean([f["width"] for f in fs if f["rank"] == k and f["family"] == "pipe"]) for k in ("large", "medium") if any(f["rank"] == k and f["family"] == "pipe" for f in fs)}
    C.case("large_folds_widest", len(wd) == 2 and wd["large"] > wd["medium"], wd)


def t_density():
    st = doc("stand").state(); base = {f["id"] for f in active(st)}
    runs = {d: {f["id"] for f in active(doc("stand", [garment(drape={"density": d, "style": "painted"})]).state())} for d in (.25, .55, 1.0)}
    C.case("three_densities_nest", runs[.25] <= runs[.55] <= runs[1.0] and len(runs[.25]) < len(runs[1.0]), {k: len(v) for k, v in runs.items()})
    g2 = {f["id"] for f in active(doc("stand", [garment(drape={"style": "graphic"})]).state())}
    C.case("graphic_style_only_large", g2 and all(i.split(".")[1] in ("pipe", "pleat", "half_lock", "pull") for i in g2) and all(f["rank"] == "large" for f in active(doc("stand", [garment(drape={"style": "graphic"})]).state())), sorted(g2)[:5])


def t_hem_and_seat():
    for pose in ("stand", "seated"):
        st = doc(pose).state(); p = plan(st)
        hu = 40.0; bows = []
        for tube, runs in p["hems"].items():
            for r in runs:
                c = np.asarray(r); a, b = c[0], c[-1]; ln = float(np.hypot(*(b - a)))
                if ln > hu * .8: n = np.array([-(b - a)[1], (b - a)[0]]) / ln; bows.append(float(np.abs((c - a) @ n).max()) / hu)
        C.case(f"hem_bows_{pose}", bows and max(bows) > .06, bows, "DRAPE_HEM")
    flat = doc("stand", [garment(drape={"bow": 0.0, "families": {"pipe": {"depth": 0.0}}})]).state()
    # nothing planted: bow 0 plus no pipe depth gives a level hem; the check must see it
    C.case("planted_flat_hem_found", "DRAPE_HEM_FLAT" in codes(flat), sorted(codes(flat)))
    st = doc("seated").state(); g = item(st, "g_skirt")
    C.case("seated_skirt_exists_and_wide", g is not None and g["geom"].area > 2500, g["geom"].area if g else None)
    w = plan(st)["hem_widths"]; C.case("hem_band_consistent", w and max(w) - min(w) < .001, w[:4])
    w_w = plan(doc("stand", [garment(material="wool")]).state())["hem_widths"]; w_s = plan(doc("stand", [garment(material="silk")]).state())["hem_widths"]
    C.case("hem_thicker_for_wool", min(w_w) > max(w_s), f"wool {w_w[0]:.2f} silk {w_s[0]:.2f}")


def t_planted():
    bad_add = {"family": "pipe", "rank": "large", "tube": "skirt", "spine": [[90, .95], [92, .7]], "width": .1, "depth": .05, "cause": {"type": "gravity"}, "support": []}
    st = doc("stand", [garment(drape={"add": [bad_add]})]).state()
    C.case("unsupported_fold_found", "DRAPE_UNSUPPORTED" in codes(st, "FAIL"), sorted(codes(st)))
    up = {"family": "pipe", "rank": "large", "tube": "skirt", "spine": [[45, .9], [45, .3]], "width": .1, "depth": .05, "cause": {"type": "gravity"}, "support": [{"kind": "seam", "uv": [45, .9], "name": "waist"}]}
    st = doc("stand", [garment(drape={"add": [up]})]).state()
    C.case("upward_pipe_found", any(p["code"] == "DRAPE_UNSUPPORTED" and "downward" in p["detail"] for p in probs(st)), sorted(codes(st)))
    orphan = {"family": "pipe", "rank": "medium", "tube": "skirt", "spine": [[30, .6], [30, .9]], "width": .05, "depth": .03, "cause": {"type": "gravity"}, "support": [{"kind": "fold", "fold": "skirt.pipe.99"}]}
    st = doc("stand", [garment(drape={"add": [orphan]})]).state(); C.case("orphan_medium_found", "DRAPE_UNSUPPORTED" in codes(st, "FAIL"), sorted(codes(st)))
    pipes = [f for f in active(doc("stand").state()) if f["family"] == "pipe" and f["rank"] == "large"]
    pipes.sort(key=lambda f: f["spine"][-1][0]); a = pipes[0]; b = pipes[1]
    xa = {"family": "pipe", "rank": "large", "tube": "skirt", "spine": [[a["spine"][0][0], .05], [b["spine"][-1][0], 1.0]], "width": .08, "depth": .05, "cause": {"type": "gravity"}, "support": [{"kind": "seam", "uv": [a["spine"][0][0], .05], "name": "waist"}]}
    st = doc("stand", [garment(drape={"add": [xa]})]).state()
    C.case("bad_crossing_found", "DRAPE_CROSSING" in codes(st, "FAIL"), sorted(codes(st)))
    d = doc("bend"); st = d.state(); hl = [f for f in active(st) if f["family"] == "half_lock"]
    target = hl[0]["id"]
    st2 = doc("bend", [garment(drape={"edits": [{"id": target, "theta": 170}]})]).state()
    C.case("convex_side_found", "DRAPE_SIDE" in codes(st2, "FAIL"), sorted(codes(st2)))
    st3 = doc("stand").state(); it = item(st3, "g_drape_ridges"); it["drape"]["pose"] = "stale"
    C.case("stale_found", "DRAPE_STALE" in codes(st3), sorted(codes(st3)))


def t_local_recalc():
    pose = {"arm_r": {"abduct": 125, "elbow": 40}, "yaw": 10}
    d = mk([PAL, fig(pose), {"op": "body", "figure": "a"}, garment(sleeves="long"), {"op": "drapery", "garment": "g"}]); st0 = d.state(); before = {f["id"]: f["sig"] for f in folds(st0)}
    sk0 = item(st0, "g_drape_skirt_shadow")["pieces"][0][0]
    fig_id = next(r["id"] for r in d.records.values() if r["op"].get("op") == "figure")
    rig = dict(pose); rig["arm_r"] = {"abduct": 125, "elbow": 95}
    r = depend.update(d, {"op": "update", "target": fig_id, "set": {"rig": rig}})
    C.case("elbow_update_ok", r["result"] != "FAIL", {k: r.get(k) for k in ("result", "affected_ops")})
    st1 = d.state(); after = {f["id"]: f["sig"] for f in folds(st1)}
    changed = DR.diff_plans([{"id": k, "sig": v} for k, v in before.items()], [{"id": k, "sig": v} for k, v in after.items()])
    C.case("only_arm_folds_recomputed", changed and all("sleeve_r" in c for c in changed), changed[:8])
    sk1 = item(st1, "g_drape_skirt_shadow")["pieces"][0][0]
    C.case("skirt_shapes_untouched_by_elbow_edit", sk0.equals(sk1), sk0.symmetric_difference(sk1).area)
    sl0 = item(st0, "g_sleeve_r"); sl1 = item(st1, "g_sleeve_r")
    C.case("sleeve_moved", sl0["geom"].symmetric_difference(sl1["geom"]).area > 5)


def t_garment_integration():
    bad = []
    for pose in ("stand", "seated", "walk", "raise"):
        st = doc(pose).state(); pr, _ = GCHECK(st, {})
        bad += [(pose, p["code"], p["where"]) for p in pr if p["code"] in GOOD_G and p["severity"] == "FAIL"]
    C.case("garment_checks_clean_with_drape", not bad, bad[:6], "GARMENT_DRAPE")
    legacy = mk([PAL, fig({}), {"op": "body", "figure": "a"}, {"op": "garment", "figure": "a", "id": "g", "type": "dress"}]).state()
    C.case("no_drape_key_is_legacy", item(legacy, "g_drape_ridges") is None and item(legacy, "g_folds") is not None, "legacy folds only")


def t_all_families():
    fams = {}
    runs = [("stand", [garment()]), ("seated", [garment()]), ("bend", [garment(sleeves="long")]), ("stand", [garment(type="skirt", skirt={"pleats": {"n": 24}, "to": "knee", "flare": 14})]),
            ({"spine": {"twist": 30}, "yaw": 10}, [garment(type="blouse", waist=None)]), ("seated", [garment(type="tee"), {"op": "garment", "figure": "a", "id": "t", "type": "trousers", "over": ["g"], "drape": True}]),
            ({"arm_l": {"abduct": 120, "elbow": 15}, "yaw": 15}, [garment(type="coat", fit="loose", sleeves="long", material="wool", waist=None)]), ("stand", [{"op": "garment", "figure": "a", "id": "g", "type": "trousers", "drape": True}])]
    for pose, gs in runs:
        ops = [PAL, fig(POSES[pose] if isinstance(pose, str) else pose), {"op": "body", "figure": "a"}]
        for g in gs: ops += [g, {"op": "drapery", "garment": g.get("id", "g")}]
        st = mk(ops).state()
        for g in gs:
            for f in folds(st, g.get("id", "g")): fams[f["family"]] = fams.get(f["family"], 0) + 1
    missing = [f for f in ("pipe", "zigzag", "spiral", "half_lock", "diaper", "inert", "pull", "gather", "pleat") if f not in fams]
    C.case("every_family_produced", not missing, f"missing {missing}, counts {fams}", "DRAPE_FAMILIES")


def t_style_hook():
    st = doc("stand", [garment(material="silk")]).state(); it = item(st, "g_drape_ridges")
    C.case("materials_ridges_hook", it.get("centre") and len(it["centre"]) >= 2 and all(len(c) >= 2 for c in it["centre"]), len(it.get("centre") or []))
    cats = {f["family"] for f in folds(doc("seated", [garment(type="tee", material="cotton", drape=True), {"op": "garment", "figure": "a", "id": "t", "type": "trousers", "over": ["g"], "drape": True}]).state())}
    C.case("trousers_families", bool(cats), sorted(cats))


for name, fn in list(globals().items()):
    if name.startswith("t_") and callable(fn): C.guard(name, fn)
C.finish(docs=n_docs[0])
