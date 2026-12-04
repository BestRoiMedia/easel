#!/usr/bin/env python3
"""Phase 7, connected anatomy: a 3D rig drives the doll joints and the body forms. Bones stay rigid across poses and builds, the surface is independent of the
skeleton, joint limits and contacts catch planted defects, the action silhouette gate and depth order work, forms stay attached through update, and the
existing figure ops still accept a rigged doll. Joint limits are checked against the measured pose data. Does not judge how the drawing looks: see the phase report."""
import hashlib, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, depend, figure as FG, ops as OPS, render as R, portrait as PT, scene as SC  # noqa: E402
from core import BadOp, Doc  # noqa: E402
from shapely.geometry import Point  # noqa: E402

C = Cases("easel.test_anatomy")
TD = scratch("easel_anatomy_")
DATA = os.environ.get("ANATOMY_DATA_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../_research/How-to-draw-books/DATA")))
n_docs = [0]
PAL = {"op": "palette", "colors": {"ink": "#221b2a", "skin": {"base": "#e9c8ae", "shadow": "#c08b78"}, "cuff": "#3b5a7a"}}


def spec(rig, build="hero_avg", style="hero", **kw): return dict({"name": "a", "root": [200, 240], "hu": 40, "build": build, "style": style, "rig": rig}, **kw)
def doll(rig, build="hero_avg", style="hero", **kw): return FG.pose(spec(rig, build, style, **kw))


def mk(ops, w=420, h=560, ppu=1, seed=3):
    n_docs[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n_docs[0]}"), w, h, ppu, seed)
    for op in ops: d.append(op)
    return d


def fig_op(name="a", rig=None, build="hero_avg", style="hero", **kw): return dict({"op": "figure", "name": name, "root": [200, 240], "hu": 40, "build": build, "style": style, "layer": "pose", "rig": rig or {}}, **kw)
def body_doc(rig, build="hero_avg", style="hero", **kw):
    return mk([PAL, fig_op(rig=rig, build=build, style=style, **kw), {"op": "body", "figure": "a"}])


CHECKS = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/anatomy")["anatomy"]
def run_check(st): return CHECKS(st, {})[0]
def codes(st, sev=None): return [p["code"] for p in run_check(st) if sev is None or p["severity"] == sev]
def item(st, iid):
    for L in st.layers:
        for it in L.items:
            if it["id"] == iid: return it
    return None
def geom(st, iid): return SC.item_geom(item(st, iid))
def dist3(j, a, b): return float(np.linalg.norm(np.asarray(j[a]) - np.asarray(j[b])))


# ------------------------------------------------------------------- the poses used through the file
RIGS = {"stand": {}, "contra": {"stance": {"type": "contrapposto", "weight": "l"}}, "walk": {"stance": {"type": "walk", "lead": "r"}}, "run": {"stance": {"type": "run", "lead": "r"}},
        "crouch": {"stance": {"type": "crouch"}}, "leap": {"stance": {"type": "leap"}}, "lunge": {"stance": {"type": "lunge", "lead": "l"}},
        "seated": {"stance": {"type": "seated"}, "contacts": [{"part": "pelvis", "on": "seat"}, {"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}]},
        "recline": {"stance": {"type": "recline"}, "contacts": [{"part": "pelvis", "on": "ground"}, {"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}, {"part": "elbow_l", "on": "ground"}, {"part": "elbow_r", "on": "ground"}]},
        "reach": {"arm_r": {"flex": 88, "abduct": 6, "elbow": 6}, "yaw": 15}}


def t_bones():
    for build, style in (("hero_avg", "hero"), ("heroine_avg", "anime"), ("hero_brawny", "real"), ("child", "child")):
        L = FG.rig_lengths(spec({}, build, style)); bad = []
        for k, r in RIGS.items():
            for yaw in (0, 35, 90, -140):
                J = doll(dict(r, yaw=yaw), build, style)["meta"]["rig"]["joints3d"]
                for a, b, key in (("sh_l", "el_l", "upper_arm"), ("el_r", "wr_r", "forearm"), ("hip_l", "kn_l", "thigh"), ("kn_r", "an_r", "shin")):
                    if abs(dist3(J, a, b) - L[key]) > 2e-6 and abs(dist3(J, a, b) - L[key]) > 0.001: bad.append((k, yaw, a, dist3(J, a, b), L[key]))
        C.case(f"bone_lengths_fixed_across_poses_{build}", not bad, bad[:3], fix="pose_rig must only rotate bones")


def t_near_far_consistency():
    F0 = doll({"yaw": 30}); F1 = doll({"yaw": -30}); F2 = doll({"yaw": 0})
    C.case("near_side_follows_the_view", F0["meta"]["rig"]["near"] == "r" and F1["meta"]["rig"]["near"] == "l" and F2["meta"]["rig"]["near"] == "r", (F0["meta"]["rig"]["near"], F1["meta"]["rig"]["near"]))
    z_ = lambda F, k: F["meta"]["rig"]["depth"][k]
    C.case("near_hip_is_really_nearer", z_(F0, "hip_r") > z_(F0, "hip_l"))
    # back view: the character's right is image right and front cues should drop (segment yaw reports back)
    Fb = doll({"yaw": 170}); C.case("back_view_is_back", FG.is_back(Fb["meta"]["yaw"]["pelvis"]), Fb["meta"]["yaw"]["pelvis"])


def t_surface_vs_skeleton():
    a = doll(dict(RIGS["contra"], surface={"volume": 1.0})); b = doll(dict(RIGS["contra"], surface={"volume": 1.4, "muscle": .9}))
    bad = [k for k in a["joints"] if np.hypot(*(np.asarray(a["joints"][k]) - np.asarray(b["joints"][k]))) > 1e-6]
    C.case("surface_never_moves_a_bone", not bad, bad[:4])
    ar = FG.rig_parts(a); br = FG.rig_parts(b); C.case("surface_volume_changes_the_forms", br["parts"]["arm_r"]["poly"].area > 1.3 * ar["parts"]["arm_r"]["poly"].area, (ar["parts"]["arm_r"]["poly"].area, br["parts"]["arm_r"]["poly"].area))
    c = doll(dict(RIGS["contra"], skeleton={"scale": {"thigh": 1.2}}))
    C.case("skeleton_scale_moves_bones_not_widths", abs(dist3(c["meta"]["rig"]["joints3d"], "hip_l", "kn_l") / dist3(a["meta"]["rig"]["joints3d"], "hip_l", "kn_l") - 1.2) < .01 and c["meta"]["rig"]["surface"]["thigh"] == a["meta"]["rig"]["surface"]["thigh"])


def t_stance_contrapposto():
    F = doll({"stance": {"type": "contrapposto", "weight": "l"}})
    J = F["meta"]["rig"]["joints3d"]
    hipt = J["hip_l"][1] - J["hip_r"][1]; sht = J["sh_l"][1] - J["sh_r"][1]
    C.case("contrapposto_tilts_without_manual_angles", hipt > .04 and sht < -.02, (hipt, sht))
    C.case("contrapposto_weight_ankle_under_neck", abs(J["an_l"][0] - J["neck"][0]) < .3, (J["an_l"], J["neck"]))
    F2 = doll({"stance": {"type": "contrapposto", "weight": "r"}})
    J2 = F2["meta"]["rig"]["joints3d"]
    C.case("contrapposto_mirrors_with_the_weight_side", (J2["hip_r"][1] - J2["hip_l"][1]) > .04)
    st = body_doc({"stance": {"type": "contrapposto", "weight": "l"}}, ground_y=490).state(); C.case("contrapposto_check_passes", "RIG_CONTRAPPOSTO" not in codes(st))
    C.case("planted_flat_contrapposto_flagged", _planted_flat_contra(), "stance with amount 0.01 has no counter tilt")


def _planted_flat_contra():
    d = mk([PAL, fig_op(rig={"stance": {"type": "contrapposto", "amount": 0.01}}, ground_y=490), {"op": "body", "figure": "a"}])
    return "RIG_CONTRAPPOSTO" in codes(d.state())


def t_joint_limits():
    bad_el = {"arm_r": {"elbow": 170}}; bad_kn = {"leg_l": {"knee": 175}}; hyper = {"arm_l": {"elbow": -30}}
    for nm, rig, joint in (("impossible_elbow_flexion", bad_el, "elbow_r"), ("impossible_knee", bad_kn, "knee_l"), ("hyperextended_elbow", hyper, "elbow_l")):
        st = body_doc(rig).state(); p = [x for x in run_check(st) if x["code"] == "RIG_JOINT_LIMIT" and x["where"].endswith(joint)]
        C.case(f"planted_{nm}_is_flagged", any(x["severity"] == "FAIL" for x in p), p[:1])
    st = body_doc({"arm_r": {"elbow": 170}, "exceptions": ["elbow_r"]}).state()
    C.case("declared_exception_is_honoured", "RIG_JOINT_LIMIT" not in codes(st, "FAIL"), codes(st, "FAIL"))
    good = [k for k, r in RIGS.items() if "RIG_JOINT_LIMIT" in codes(body_doc(r).state(), "FAIL")]
    C.case("library_poses_are_inside_their_limits", not good, good)


def t_limits_calibration():
    """the joint limits flag only what is rare in the books' drawn and photographed poses"""
    def wrap(a): return (a + 180) % 360 - 180
    rec = json.load(open(os.path.join(DATA, "characters/poses.json")))["records"]
    els, kns = [], []
    for r in rec:
        d = (r.get("doll") or {}).get("angles") or {}
        for k, L_ in (("arm_near_lower", els), ("arm_far_lower", els), ("leg_near_lower", kns), ("leg_far_lower", kns)):
            if d.get(k) is not None: L_.append(abs(wrap(d[k])))
    com = json.load(open(os.path.join(DATA, "comics/poses.json")))["records"]
    for r in com:
        w = r.get("world_angles") or {}
        for a, b, L_ in (("arm_near_upper", "arm_near_lower", els), ("arm_far_upper", "arm_far_lower", els), ("leg_near_upper", "leg_near_lower", kns), ("leg_far_upper", "leg_far_lower", kns)):
            if w.get(a) is not None and w.get(b) is not None: L_.append(abs(wrap(w[b] - w[a])))
    hi_e = FG.RIG_LIMITS["elbow"][3]; hi_k = FG.RIG_LIMITS["knee"][3]
    fe = np.mean(np.asarray(els) > hi_e); fk = np.mean(np.asarray(kns) > hi_k)
    C.case("limit_calibration_elbow", fe <= .08 and len(els) > 150, f"{fe:.3f} of {len(els)} past {hi_e}")
    C.case("limit_calibration_knee", fk <= .08 and len(kns) > 150, f"{fk:.3f} of {len(kns)} past {hi_k}")


def t_girdle():
    res = []
    for ab, name in ((10, "down"), (100, "flat"), (170, "overhead")):
        F = doll({"arm_r": {"abduct": ab, "elbow": 5}, "yaw": 0}); res.append((name, F["meta"]["rig"]["girdle"]["r"], F["meta"]["rig"]["joints3d"]["sh_r"][1]))
    C.case("shoulder_girdle_lifts_with_the_arm", res[0][1] == 0 and res[2][1] > res[1][1] > 0 and res[2][2] > res[0][2], res)
    F = doll({"arm_r": {"flex": 80}}); C.case("girdle_protracts_on_forward_reach", F["meta"]["rig"]["joints3d"]["sh_r"][2] > doll({})["meta"]["rig"]["joints3d"]["sh_r"][2] + .02)
    F2 = doll({"arm_r": {"abduct": 170, "elbow": 5}, "girdle_r": {"elevate": 0.0}}); C.case("girdle_can_be_set_by_hand", abs(F2["meta"]["rig"]["girdle"]["r"]) < 1e-9)


def t_reach_and_lines():
    F = doll({"reach": {"hand_r": {"to": [-.3, .8, 1.2], "hint": [-1, .5, 1]}}})
    j = F["meta"]["rig"]["joints3d"]; C.case("reach_ik_lands_on_target", np.linalg.norm(np.asarray(j["wr_r"]) - np.array([-.3, .8, 1.2])) < .01, j["wr_r"])
    Rm = doll({"reach": {"hand_r": {"to": [-.3, .8, 8.0]}}})
    C.case("reach_too_far_is_reported", Rm["meta"]["rig"]["reach_gap"]["hand_r"] > 1, Rm["meta"]["rig"]["reach_gap"])
    # secondary line of action: an image-plane curve drives the arm
    base = doll({"yaw": 0}); b = base["joints"]
    tgt = [b["wr_n"][0] - 30, b["wr_n"][1] - 60]; F2 = doll({"secondary": [{"chain": "arm_r", "pts": [[b["el_n"][0] - 22, b["el_n"][1] - 16], tgt]}], "yaw": 0})
    wr = F2["joints"]["wr_n"]; C.case("secondary_line_drives_the_wrist", math.hypot(wr[0] - tgt[0], wr[1] - tgt[1]) < 3.0, (wr, tgt))
    C.case("secondary_line_keeps_the_other_arm", math.hypot(*(np.asarray(F2["joints"]["wr_f"]) - b["wr_f"])) < 1e-6)
    # gesture curve bends the spine: a C-curve leaning to image right
    F3 = doll({}, gesture={"pts": [[210, 90], [226, 200], [202, 330]]}); F0 = doll({})
    C.case("primary_line_bends_the_spine", F3["joints"]["neck"][0] > F0["joints"]["neck"][0] + 4 and F3["meta"]["gesture"] is not None, (F3["joints"]["neck"], F0["joints"]["neck"]))


def t_foreshorten():
    F = doll({"arm_r": {"flex": 90, "elbow": 2}}); fs = F["meta"]["foreshorten"]; arm_nf = "n" if F["meta"]["rig"]["near"] == "r" else "f"
    C.case("forward_arm_is_foreshortened", fs[f"upper_arm_{arm_nf}"] < .15 and fs[f"forearm_{arm_nf}"] < .15, fs)
    Fl = doll({"arm_r": {"flex": 90, "elbow": 2}, "lens": 6}); Fo = doll({"arm_r": {"flex": 90, "elbow": 2}})
    Pl = FG.rig_parts(Fl)["parts"]["arm_r"]["poly"]; Po = FG.rig_parts(Fo)["parts"]["arm_r"]["poly"]
    C.case("lens_enlarges_near_forms", Pl.area > Po.area * 1.1, (Pl.area, Po.area))
    st = body_doc({"arm_r": {"flex": 90, "elbow": 2}, "yaw": 0}).state()
    C.case("forward_arm_is_drawn_after_the_torso", item(st, "a_torso") is not None and _order(st, "a_torso") < _order(st, "a_arm_r"), None)


def _order(st, iid):
    for li, L in enumerate(st.layers):
        for i, it in enumerate(L.items):
            if it["id"] == iid: return (li, i)
    return (-1, -1)


def t_depth_order_defect():
    d = mk([PAL, fig_op(rig={"arm_r": {"flex": 70, "abduct": 8, "elbow": 20}, "yaw": 0}), {"op": "body", "figure": "a"}]); st = d.state()
    C.case("clean_depth_order_has_no_problem", "RIG_DEPTH_ORDER" not in codes(st), codes(st))
    # plant it: put the near arm first in the layer
    L = next(x for x in st.layers if any(it["id"] == "a_arm_r" for it in x.items))
    its = L.items; arm = next(it for it in its if it["id"] == "a_arm_r"); its.remove(arm); its.insert(0, arm)
    C.case("planted_wrong_depth_order_is_flagged", "RIG_DEPTH_ORDER" in codes(st), codes(st))


def t_attach():
    d = mk([PAL, fig_op(rig={"stance": {"type": "walk"}}), {"op": "body", "figure": "a"}]); st = d.state()
    C.case("clean_attachment", "RIG_ATTACH" not in codes(st), codes(st))
    from shapely import affinity
    arm = item(st, "a_arm_r"); arm["geom"] = affinity.translate(arm["geom"], 60, 0); arm["pieces"] = [(arm["geom"], arm["pieces"][0][1], 1.0)]
    C.case("planted_torn_arm_is_flagged", "RIG_ATTACH" in codes(st, "FAIL"), codes(st))


def t_balance_contact():
    Lean = {"pelvis": {"bend": 0}, "spine": {"bend": 0, "side": 0}, "leg_l": {"abduct": -2}, "leg_r": {"abduct": -2}}
    F = doll(dict(Lean, contacts=[{"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}]))
    fall = dict(Lean, spine={"bend": 55}, pelvis={"bend": 30})
    st = body_doc(fall, ground_y=490).state(); out = next(iter(CHECKS(st, {})[1]["anatomy"].values())).get("balance_out_hu", 0)
    C.case("planted_fallen_forward_is_flagged", any(p["code"] == "RIG_BALANCE" for p in run_check(st)), out)
    prop = dict(fall, contacts=[{"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}, {"part": "hand_r", "on": "table"}], reach={"hand_r": {"to": [-.4, -1.0, 2.2]}})
    st2 = body_doc(prop, ground_y=490).state(); out2 = next(iter(CHECKS(st2, {})[1]["anatomy"].values())).get("balance_out_hu", 9)
    C.case("hand_support_rescues_balance", not any(p["code"] == "RIG_BALANCE" and p["severity"] == "FAIL" for p in run_check(st2)) and out2 < out, (out, out2))
    st3 = body_doc(dict(RIGS["seated"], plant=True), ground_y=500).state()
    C.case("seated_passes_contact", "RIG_CONTACT" not in codes(st3, "FAIL"), codes(st3))
    st4 = body_doc(dict(RIGS["recline"], plant=True, yaw=70), ground_y=500).state()
    C.case("reclining_passes_contact", "RIG_CONTACT" not in codes(st4, "FAIL") and "RIG_BALANCE" not in codes(st4, "FAIL"), codes(st4))
    # planted: feet 40 px off the declared ground
    st5 = body_doc({"plant": False}, ground_y=490).state()
    C.case("planted_feet_off_ground_are_flagged", any(p["code"] == "RIG_CONTACT" for p in run_check(body_doc({"contacts": [{"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}], "plant": False}, ground_y=490).state())), codes(st5))
    Fs = doll(dict(RIGS["seated"], plant=True), ground_y=500)
    lows = [Fs["joints"][k][1] for k in ("heel_n", "heel_f", "ball_n", "ball_f")]; C.case("plant_puts_soles_on_ground", abs(max(lows) - 500) < 1.0, lows)


def t_compress_stretch():
    R0, Rc, Rs = doll({}), doll({"compress": .35}), doll({"stretch": .25})
    d = lambda F: dist3(F["meta"]["rig"]["joints3d"], "pelvis", "waist")
    C.case("compress_shortens_the_trunk", d(Rc) < d(R0) * .8); C.case("stretch_lengthens_the_trunk", d(Rs) > d(R0) * 1.15)
    leg = lambda F: dist3(F["meta"]["rig"]["joints3d"], "hip_l", "kn_l")
    C.case("compress_keeps_limb_bones", abs(leg(Rc) - leg(R0)) < 1e-6)
    wa = lambda F: FG.rig_parts(F)["parts"]["torso"]["poly"].bounds
    # the waist widens under compression: measured from the ring at the waist level
    def waist_w(F):
        M = FG.rig_parts(F)["parts"]["torso"]["meshes"][0]; z = np.array([np.ptp(M[i, :, 0]) for i in range(M.shape[0])]); return float(z[int(M.shape[0] * .4):int(M.shape[0] * .55)].min())
    C.case("volume_kept_compress_widens", waist_w(Rc) > waist_w(R0), (waist_w(R0), waist_w(Rc)))
    C.case("volume_kept_stretch_narrows", waist_w(Rs) < waist_w(R0), (waist_w(R0), waist_w(Rs)))
    st = doll({"stance": {"type": "crouch"}}); C.case("crouch_compresses", st["meta"]["rig"]["compress"] > 0)


def t_silhouette():
    clear = {"stance": {"type": "lunge", "lead": "l"}, "yaw": 60}
    hidden = {"stance": {"type": "walk"}, "arm_r": {"flex": 30, "abduct": -20, "elbow": 100, "rotate": -60}, "arm_l": {"flex": 30, "abduct": -20, "elbow": 100, "rotate": -60}, "yaw": 0}
    c1 = [p for p in run_check(body_doc(clear).state()) if p["code"] == "RIG_SILHOUETTE"]
    h1 = [p for p in run_check(body_doc(hidden).state()) if p["code"] == "RIG_SILHOUETTE"]
    C.case("action_silhouette_passes_on_a_clear_pose", not c1, c1[:2]); C.case("planted_hidden_limb_is_flagged", h1, h1[:1])


def t_builds():
    rigs = {b: FG.rig_parts(doll(RIGS["contra"], b, s)) for b, s in (("heroine_avg", "anime"), ("heroine_slender", "anime"), ("hero_avg", "hero"), ("hero_brawny", "real"), ("child", "child"), ("elder_m", "elder"), ("heavy_f", "hero"), ("heavy_m", "hero"))}
    widths = {b: round(float(R_["parts"]["torso"]["poly"].bounds[2] - R_["parts"]["torso"]["poly"].bounds[0]), 1) for b, R_ in rigs.items()}
    C.case("builds_change_the_torso", len(set(widths.values())) >= 6, widths)
    C.case("heavy_has_a_wider_waist_than_slender", _wx("heavy_f", rigs) > _wx("heroine_slender", rigs) * 1.3)
    st = body_doc(RIGS["contra"], "elder_f", "elder").state(); C.case("elder_build_draws", item(st, "a_torso") is not None and "RIG_ATTACH" not in codes(st))
    C.case("child_style_builds", abs(doll({}, "child", "child")["meta"]["heads"] - 5.0) < 1e-9)
    bones_a = doll(RIGS["contra"], "hero_avg", "hero")["meta"]["rig"]["joints3d"]; bones_b = doll(RIGS["contra"], "hero_brawny", "hero")["meta"]["rig"]["joints3d"]
    C.case("same_style_keeps_bone_length_across_builds", abs(dist3(bones_a, "hip_l", "kn_l") - dist3(bones_b, "hip_l", "kn_l")) < 1e-6)
    J = doll({}, "elder_m", "elder"); C.case("age_style_changes_head_count", J["meta"]["heads"] == 7.0)


def _wx(b, rigs): return float(rigs[b]["parts"]["torso"]["poly"].bounds[2] - rigs[b]["parts"]["torso"]["poly"].bounds[0])


def t_exceptions_listed():
    st = body_doc({"skeleton": {"scale": {"thigh": 1.4}}}).state(); warn = [p for p in run_check(st) if p["code"] == "RIG_PROPORTION"]
    C.case("undeclared_stylisation_warns", warn, warn[:1])
    st2 = body_doc({"skeleton": {"scale": {"thigh": 1.4}}, "exceptions": ["proportion.thigh"]}).state(); w2 = [p for p in run_check(st2) if p["code"] == "RIG_PROPORTION"]; s2 = CHECKS(st2, {})[1]["anatomy"]["a"]
    C.case("declared_stylisation_is_honoured_and_listed", not w2 and "proportion.thigh" in s2["exceptions"], s2)


def t_entities_update():
    d = mk([PAL, fig_op(rig={"stance": {"type": "contrapposto"}}), {"op": "body", "figure": "a", "extremities": False}, {"op": "shape", "id": "cuff", "layer": "body", "fill": "cuff", "shape": {"type": "intersection", "of": [{"type": "ref", "id": "a_arm_r"}, {"type": "rect", "xywh": [0, 268, 420, 44]}]}, "line": None}])
    st = d.state()
    C.case("body_registers_part_entities", {"a", "a.torso", "a.arm_r", "a.leg_l", "a.head", "a.neck"} <= set(st.entities), sorted(st.entities))
    C.case("attached_relations_exist", any(r["a"] == "a.arm_r" and r["rel"] == "attached_to" and r["b"] == "a.torso" for r in SC.relations(st, "a.arm_r")))
    C.case("arm_item_links_to_entity", any(x["item"] == "a_arm_r" for x in SC.items_of(st, "a.arm_r")), SC.items_of(st, "a.arm_r")[:1])
    cuff0 = geom(st, "cuff").centroid; arm0 = geom(st, "a_arm_r").bounds
    # 1 local edit: thicken one arm via the recipe's overrides (the joint stays at the joint)
    body_op = next(r["id"] for r in d.records.values() if r["op"].get("op") == "body")
    r1 = depend.update(d, {"target": body_op, "set": {"overrides": {"a_arm_r": {"scale": 1.35}}}}); C.case("thicken_arm_update_succeeds", r1["result"] != "FAIL", r1.get("problems"))
    st1 = d.state(); a1 = geom(st1, "a_arm_r"); C.case("thicken_arm_grew_volume_plausibly", 1.2 < a1.area / item(st, "a_arm_r")["geom"].area < 1.9, a1.area / item(st, "a_arm_r")["geom"].area)
    J = st1.figures["a"]["joints"]; C.case("thicken_arm_stays_attached", "RIG_ATTACH" not in codes(st1), codes(st1, "FAIL"))
    # 2 pose edit: the figure op changes, the arm and the cuff that clips it follow; other limbs do not
    fig_id = next(r["id"] for r in d.records.values() if r["op"].get("op") == "figure")
    before_leg = geom(st1, "a_leg_l").bounds
    r2 = depend.update(d, {"target": fig_id, "set": {"rig": {"arm_r": {"abduct": 70, "elbow": 40}}}}); C.case("pose_update_succeeds", r2["result"] != "FAIL", r2.get("problems"))
    st2 = d.state(); a2 = geom(st2, "a_arm_r"); C.case("raised_arm_moved_the_forms", abs(a2.bounds[1] - a1.bounds[1]) > 8, (a1.bounds, a2.bounds))
    C.case("pose_update_moved_the_attached_cuff", abs(geom(st2, "cuff").area - geom(st1, "cuff").area) > 1.0, (geom(st1, "cuff").area, geom(st2, "cuff").area))
    C.case("pose_update_left_the_leg_alone", abs(geom(st2, "a_leg_l").bounds[1] - before_leg[1]) < 1.0, (before_leg, geom(st2, "a_leg_l").bounds))
    C.case("raised_arm_stays_attached", "RIG_ATTACH" not in codes(st2), codes(st2, "FAIL"))


def t_cross_sections_match_contour():
    """the rings the surface is lofted from sit inside the form and their extreme points reach the contour (a turned torso reads by its rings)"""
    F = doll({"stance": {"type": "contrapposto"}, "yaw": 30, "spine": {"twist": 18}}); R_ = FG.rig_parts(F); T = R_["parts"]["torso"]
    M = T["meshes"][0]; xy, _ = FG._project_mesh(M, F["meta"]["rig"], F["meta"]["hu"])
    poly = T["poly"].buffer(1.5); inside = sum(poly.contains(Point(p)) for p in xy.reshape(-1, 2)) / xy.reshape(-1, 2).shape[0]
    far = max(T["poly"].exterior.distance(Point(p)) for p in xy.reshape(-1, 2)[:: 37]); near_edge = sum(T["poly"].exterior.distance(Point(p)) < 2.0 for p in xy[12]) > 0
    C.case("rings_lie_on_the_form", inside > .97, inside); C.case("rings_touch_the_contour", near_edge, far)
    d = mk([PAL, fig_op(rig={"yaw": 25}), {"op": "rig_guide", "figure": "a"}]); C.case("rig_guide_draws", len(item(d.state(), next(it["id"] for L in d.state().layers for it in L.items if it["id"].startswith("rig_")))["pieces"]) > 20)


def t_views_share_the_pose():
    """the same pose from different cameras is the same 3D pose: only the projection changes"""
    a = doll(dict(RIGS["contra"], yaw=0)); b = doll(dict(RIGS["contra"], yaw=50))
    Ra = FG._Ry(50); ja = a["meta"]["rig"]["joints3d"]; jb = b["meta"]["rig"]["joints3d"]
    err = max(np.linalg.norm(Ra @ np.asarray(ja[k]) - np.asarray(jb[k])) for k in ("el_r", "kn_l", "neck", "an_l"))
    C.case("yaw_is_a_rigid_view_change", err < 1e-6, err)
    Fz = doll(dict(RIGS["contra"], pitch=15, lens=12)); C.case("camera_pitch_and_lens_project", abs(Fz["meta"]["rig"]["camera"]["pitch"] - 15) < 1e-9)


def t_figure_ops_compat():
    """existing figure ops read a rigged doll the same way: limb, torso, face"""
    d = mk([PAL, fig_op(rig={"stance": {"type": "walk"}, "yaw": 25}), {"op": "limb", "figure": "a", "bone": "forearm_n", "id": "fa", "fill": "skin"}, {"op": "torso", "figure": "a", "id": "t", "fill": "skin"}, {"op": "foot", "figure": "a", "side": "n", "id": "ft", "fill": "skin"}])
    st = d.state(); C.case("legacy_limb_and_torso_ops_accept_a_rig", item(st, "fa") is not None and item(st, "t") is not None)
    ad = {"style": "anime", "build": "anime_heroine", "heads": 7.2, "crotch_frac": .4}
    F = FG.pose(dict({"name": "a", "root": [200, 240], "height": 300, "rig": {}}, **ad)); C.case("rig_takes_figure_spec_keys", F["meta"]["style"] == "anime" and abs(F["meta"]["heads"] - 7.2) < 1e-9)
    F2 = FG.pose({"name": "a", "root": [200, 240], "hu": 40, "build": "hero_m", "style": "hero"}); C.case("no_rig_key_is_the_legacy_path", F2["meta"].get("rig") is None and "arm_near_upper" in F2["meta"]["angles"])
    from importlib import import_module
    refs = import_module("refs"); D = refs.doll_from_figure(doll(RIGS["contra"])["joints"], 1); C.case("refs_doll_reads_a_rig", "sh_R" in D and "an_L" in D, list(D)[:6])
    res = FG.pose({"name": "b", "root": [100, 100], "hu": 20, "rig": {"stance": "kneel"}}); C.case("stance_can_be_a_bare_name", res["meta"]["rig"]["stance"] == "kneel")
    try: FG.pose({"name": "b", "root": [100, 100], "hu": 20, "rig": {"stance": {"type": "wobble"}}}); bad = True
    except BadOp: bad = False
    C.case("unknown_stance_is_refused", not bad)


def t_portrait_arm_width():
    base = {"name": "p", "at": [150, 200], "h": 220}
    a = json.dumps(PT.build(dict(base, arm_width=1.0))[0], sort_keys=True); b = json.dumps(PT.build(dict(base))[0], sort_keys=True)
    C.case("portrait_arm_width_absent_equals_1", a == b)
    ops0, m0 = PT.build(dict(base)); ops1, m1 = PT.build(dict(base, arm_width=1.3))
    C.case("portrait_arm_width_changes_the_arm", json.dumps(ops0, sort_keys=True) != json.dumps(ops1, sort_keys=True))
    def arm_area(ops):
        from shapely.geometry import Polygon as Pg
        o = next(x for x in ops if str(x.get("id", "")).endswith("arm_near") or str(x.get("id", "")).endswith("arm_far"))
        pts = o["shape"].get("pts") or o["shape"].get("points")
        return Pg(pts).area if pts else None
    a0, a1 = arm_area(ops0), arm_area(ops1)
    C.case("portrait_arm_width_scales_area", a0 is None or a1 > a0 * 1.15, (a0, a1))


def t_neck_and_head():
    F0 = doll({}); F1 = doll({"head": {"turn": 55}, "neck": {"turn": 15, "bend": 8}})
    p0, p1 = FG.rig_parts(F0)["parts"], FG.rig_parts(F1)["parts"]
    C.case("neck_meets_torso_under_a_head_turn", p1["neck"]["poly"].intersection(p1["torso"]["poly"]).area > 0.1 * p1["neck"]["poly"].area)
    C.case("head_meets_neck_under_a_head_turn", p1["head"]["poly"].intersection(p1["neck"]["poly"]).area > 0)
    st = body_doc({"head": {"turn": 55}}).state(); C.case("head_turn_stays_attached", "RIG_ATTACH" not in codes(st), codes(st, "FAIL"))
    C.case("head_turn_changes_the_head_yaw", abs(F1["meta"]["yaw"]["head"]) > 40, F1["meta"]["yaw"]["head"])
    F2 = doll({"head": {"turn": 100}}); lim = [L_ for L_ in F2["meta"]["rig"]["limits"] if L_["joint"] == "neck_turn"][0]; C.case("impossible_head_turn_is_outside_limits", lim["value"] > lim["hard"][1], lim)


def t_joints_and_muscle():
    # elbow and knee bent vs straight: the fold closes the inner side without the form tearing
    straight, bent = doll({"arm_r": {"flex": 6, "elbow": 4}}), doll({"arm_r": {"flex": 6, "elbow": 130}})
    ps, pb = FG.rig_parts(straight)["parts"]["arm_r"]["poly"], FG.rig_parts(bent)["parts"]["arm_r"]["poly"]
    C.case("bent_elbow_is_one_connected_form", pb.geom_type == "Polygon" and pb.is_valid); C.case("a_bent_arm_is_shorter_in_silhouette", (pb.bounds[3] - pb.bounds[1]) < (ps.bounds[3] - ps.bounds[1]) * .8)
    a = doll({"surface": {"parts": {"arm_r": {"flex": 0.0, "muscle": .9}}}, "arm_r": {"elbow": 80}, "yaw": 90}); b = doll({"surface": {"parts": {"arm_r": {"flex": 1.0, "muscle": .9}}}, "arm_r": {"elbow": 80}, "yaw": 90})
    Ma, Mb = FG.rig_parts(a)["parts"]["arm_r"]["poly"].area, FG.rig_parts(b)["parts"]["arm_r"]["poly"].area
    C.case("flexed_biceps_changes_the_arm", abs(Ma - Mb) > 1.0, (Ma, Mb))
    profile0 = FG.limb_profile("upper_arm", np.array([.46]), FG.RIG_SURFACE["hero_avg"], 0.0, 1.0, "ant")[0]; profile1 = FG.limb_profile("upper_arm", np.array([.46]), FG.RIG_SURFACE["hero_avg"], 1.0, 1.0, "ant")[0]
    C.case("biceps_profile_gains_when_flexed", profile1 > profile0)
    muscular = FG.limb_profile("calf", np.array([.3]), FG.RIG_SURFACE["hero_brawny"], 0, None, "post")[0]; slim = FG.limb_profile("calf", np.array([.3]), FG.RIG_SURFACE["hero_slim"], 0, None, "post")[0]
    C.case("muscle_definition_is_build_dependent", muscular > slim)
    fat = dict(FG.RIG_SURFACE["hero_avg"], fat=1.0); lean = dict(FG.RIG_SURFACE["hero_avg"], fat=0.0)
    C.case("fat_softens_the_bump_but_adds_volume", FG.limb_profile("thigh", np.array([.05]), fat, 0, None, "lat")[0] > FG.limb_profile("thigh", np.array([.05]), lean, 0, None, "lat")[0])


def t_volume_check():
    st = body_doc({"surface": {"parts": {"arm_r": {"scale": 2.6}}}}).state(); C.case("planted_implausible_volume_is_flagged", "RIG_VOLUME" in codes(st), codes(st))
    st2 = body_doc({"surface": {"parts": {"arm_r": {"scale": 2.6}}}, "exceptions": ["volume.arm_r"]}).state(); C.case("declared_volume_exception_is_honoured", "RIG_VOLUME" not in codes(st2), codes(st2))
    st3 = body_doc({"surface": {"parts": {"arm_r": {"scale": 1.25}}}}).state(); C.case("plausible_volume_is_not_flagged", "RIG_VOLUME" not in codes(st3), codes(st3))


def t_stability():
    def h(ops):
        d = mk(ops); return hashlib.sha1(R.composite(d.state(), None).tobytes()).hexdigest()[:16]
    ops = [PAL, fig_op(rig={"stance": {"type": "seated"}, "yaw": 20}), {"op": "body", "figure": "a"}]
    C.case("body_is_deterministic", h(ops) == h(ops))
    st = mk([PAL, {"op": "figure", "name": "z", "root": [100, 100], "hu": 20, "build": "hero_m", "style": "hero", "layer": "pose"}]).state()
    C.case("anatomy_check_silent_without_a_rig", not run_check(st))


for name, fn in sorted(list(globals().items())):
    if name.startswith("t_") and callable(fn): C.guard(name, fn)
C.finish()
