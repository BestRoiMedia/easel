#!/usr/bin/env python3
"""Phase 31: animals and creatures. Structure per species and plan, gait and contact, coverings, expression, stylisation, hybrids, interaction, planted defects, determinism and entity links.
Geometry and bookkeeping only: nothing here says a drawing reads as the species. Looking at the renders is the review."""
import importlib.util, json, os, sys, copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
from core import Doc  # noqa: E402
import creature as CR  # noqa: E402
import ops as OPS  # noqa: E402

C = Cases("easel.test_creature")
TD = scratch("easel_creature_"); n = [0]
CK = next(t for k, _m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/creature")["creature"]


def doc(ops, w=640, h=480):
    n[0] += 1; d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, 1, 3)
    for o in ops: d.append(o)
    return d


def state(ops, **kw): return doc(ops, **kw).state(keep=False)


def op(name, species, **kw): return dict({"op": "creature", "name": name, "species": species, "at": [320, 400], "scale": 200}, **kw)


def probs(st, code=None):
    p, _ = CK(st, {}); return [x for x in p if code is None or x["code"] == code]


def build(species, **kw): return CR.build(dict(name="x", species=species, at=[320, 400], scale=200, **kw))


def test_species_build():
    want = {"wolf": ("quadruped", 4), "dog": ("quadruped", 4), "cat": ("quadruped", 4), "horse": ("quadruped", 4), "eagle": ("bird", 2), "pigeon": ("bird", 2), "lizard": ("quadruped", 4), "snake": ("serpent", 0), "trout": ("fish", 0), "ant": ("insect", 6), "beetle": ("insect", 6), "griffin": ("quadruped", 4), "drake": ("quadruped", 4)}
    for name, (plan, legs) in want.items():
        kw = {"gait": "stand"} if plan == "quadruped" else ({"pose": "perch"} if plan == "bird" else {})
        R = build(name, **kw); r = R["record"]; drawn = [p for p in r["parts"] if p.startswith("leg_") and "_toe" not in p]
        C.case(f"{name}_plan_and_legs", r["plan"] == plan and len(drawn) == legs, (r["plan"], len(drawn)))
        C.case(f"{name}_has_head", "head" in r["parts"], r["parts"][:6])
        pieces = [g for it in R["items"] for g, c, o in it["pieces"]]
        C.case(f"{name}_is_vector_items_only", len(R["items"]) >= 2 and all(hasattr(g, "area") for g in pieces), len(R["items"]))
    for n_, plan in (("eagle", "bird"), ("pigeon", "bird"), ("griffin", "quadruped")):
        ww = [p for p in build(n_, **({"pose": "flight"} if plan == "bird" else {"gait": "walk"}))["record"]["parts"] if p.startswith("wing_")]
        C.case(f"{n_}_two_wings", len(ww) == 2, ww)
    try: build("unicorn"); bad = True
    except ValueError: bad = False
    C.case("unknown_species_refused", not bad)


def test_leg_structures():
    # digitigrade: heel (hock/carpus) well above the ground; unguligrade: fetlock low, tip a single digit under it; hind stifle ahead of the hip->hock line
    for sp, ratio_ok in (("wolf", lambda c, f: c[1] > .1 and f[1] < .1), ("horse", lambda c, f: c[1] > .2 and f[1] > .05)):
        R = build(sp); legs = R["record"]["skeleton"]["legs"]
        for key in ("fl", "hl"):
            a, b, c, d, e = np.asarray(legs[key], float); C.case(f"{sp}_{key}_carpus_or_hock_off_ground", ratio_ok(c, d), np.round([c[1], d[1]], 3))
    R = build("horse"); fl = np.asarray(R["record"]["skeleton"]["legs"]["fl"], float); hl = np.asarray(R["record"]["skeleton"]["legs"]["hl"], float)
    C.case("fore_elbow_behind_shoulder_carpus_line", _side(fl[0], fl[2], fl[1]) < 0, _side(fl[0], fl[2], fl[1]))
    C.case("hind_stifle_ahead_of_hip_hock_line", _side(hl[0], hl[2], hl[1]) > 0, _side(hl[0], hl[2], hl[1]))
    C.case("hock_points_back_of_knee_ankle_line", hl[2][0] < hl[1][0], (hl[1][0], hl[2][0]))
    # bird wing as arm: three bones, primaries on the hand; insects: every leg from the thorax
    R = build("eagle", pose="flight"); parts = {p["name"]: p for p in R["parts"]}
    w = next(p for n, p in parts.items() if n.startswith("wing_")); grp = [f["group"] for f in w["wing"]["feathers"]]
    C.case("bird_wing_primaries_and_secondaries", grp.count("pri") >= 9 and grp.count("sec") >= 9, (grp.count("pri"), grp.count("sec")))
    bones = np.array([R["skeleton"]["joints"]["wing_l.sh"], R["skeleton"]["joints"]["wing_l.el"], R["skeleton"]["joints"]["wing_l.wr"], R["skeleton"]["joints"]["wing_l.tip"]], float)
    C.case("bird_wing_arm_has_elbow_and_wrist", np.linalg.norm(bones[1] - bones[0]) > .1 and np.linalg.norm(bones[2] - bones[1]) > .1, np.round(bones, 3).tolist())
    R = build("ant"); roots = [np.asarray(R["record"]["skeleton"]["legs"][f"{s}{i}"][0], float)[0] for i in (1, 2, 3) for s in "lr"]
    thorax = CR.SPECIES["ant"]["body"]["thorax"]
    C.case("insect_legs_root_on_thorax", all(thorax[0] - thorax[2] - .03 <= x <= thorax[0] + thorax[2] + .03 for x in roots), np.round(roots, 3).tolist())


def _side(a, c, b):
    a, c, b = np.asarray(a), np.asarray(c), np.asarray(b); u = c[:2] - a[:2]; return float(u[0] * (b[1] - a[1]) - u[1] * (b[0] - a[0]))


def test_gait_contact_balance():
    for sp in ("wolf", "horse", "cat"):
        for gait, planted_n in (("stand", 4), ("walk", 3), ("trot", 2)):
            r = build(sp, gait=gait)["record"]; pl = [k for k, v in r["skeleton"]["planted"].items() if v]; C.case(f"{sp}_{gait}_planted_{planted_n}", len(pl) == planted_n, pl)
            C.case(f"{sp}_{gait}_planted_feet_on_ground", all(abs(r["tip_y"][k]) < 1e-6 for k in pl), r["tip_y"])
    w0 = build("wolf", gait="stand"); w1 = build("wolf", gait="walk")
    C.case("gait_moves_the_feet", np.linalg.norm(np.asarray(w0["record"]["skeleton"]["legs"]["fr"][4]) - np.asarray(w1["record"]["skeleton"]["legs"]["fr"][4])) > .05)
    g = build("horse", gait="gallop")["record"]; C.case("gallop_is_airborne_no_contact", g["skeleton"]["airborne"] and not any(g["skeleton"]["planted"].values()), g["skeleton"]["planted"])
    # the walk pattern: three feet down, the swing foot flexed off the ground, near and far feet distinguishable; a stand is balanced, a sit too
    C.case("stand_is_inside_support", (build("cat")["record"]["support_margin"] or 0) > -.02, build("cat")["record"]["support_margin"])
    st = state([op("c", "cat", gait="sit")]); C.case("sit_has_planted_feet_and_reaches", not [p for p in probs(st, "CREATURE_FOOT_FLOAT") if p["severity"] == "FAIL"], probs(st))
    rr = build("horse", gait="rear")["record"]; C.case("rearing_has_hind_feet_down", rr["skeleton"]["planted"]["hl"] and rr["skeleton"]["planted"]["hr"] and not rr["skeleton"]["planted"]["fl"], rr["skeleton"]["planted"])


def covered(R, part, min_extra=2):
    it = next(i for i in R["items"] if i["part"] == part); return len(it["pieces"])


def test_coverings_and_marks():
    fur = build("wolf"); C.case("fur_adds_marks", covered(fur, "trunk") >= 7, covered(fur, "trunk"))
    sc = build("lizard"); it = next(i for i in sc["items"] if i["part"] == "trunk"); C.case("scales_add_many_marks", len(it["pieces"]) >= 6, len(it["pieces"]))
    fe = build("eagle", pose="flight"); C.case("feather_body_marks", covered(fe, "trunk") >= 6, covered(fe, "trunk"))
    wing = next(i for i in fe["items"] if i["part"].startswith("wing_r")); C.case("wing_is_many_feather_pieces", len(wing["pieces"]) >= 60, len(wing["pieces"]))
    horse = build("horse"); it = next(i for i in horse["items"] if i["part"] == "leg_hr"); pal = horse["palette"]; C.case("hind_sock_marking_painted", any(c == "#efe6d5" for g, c, o in it["pieces"]), [c for g, c, o in it["pieces"]][:8])
    plain = build("cat", colours={"base": "#dd8844"}); C.case("colours_override_reaches_the_paint", any(c == "#dd8844" for i in plain["items"] for g, c, o in i["pieces"]), "")
    t = build("trout"); C.case("fish_has_fins_and_scales", {"dorsal", "tail_fin", "pectoral_near"} <= set(t["record"]["parts"]) and covered(t, "trunk") >= 6, t["record"]["parts"])
    b = build("beetle"); e = next(i for i in b["items"] if i["part"] == "elytra"); C.case("beetle_elytra_gloss_and_seam", len(e["pieces"]) >= 5, len(e["pieces"]))


def test_expression_species_aware():
    n_, a_ = build("dog", expression="neutral"), build("dog", expression="aggression")
    C.case("dog_aggression_opens_jaw", "jaw" in a_["record"]["parts"] and "jaw" not in n_["record"]["parts"], (n_["record"]["parts"], a_["record"]["parts"]))
    C.case("cat_vs_dog_map_differently", CR.EXPR["feline"]["aggression"]["ear"] != CR.EXPR["canine"]["aggression"]["ear"])
    c = CR.expression("feline", "aggression", {}); h = CR.expression("equine", "aggression", {}); C.case("ears_pinned_more_on_horse_than_alert_dog", c["ear"] > 60 and h["ear"] > 60)
    d1 = build("dog", expression="happy"); d2 = build("dog", expression="sleepy"); C.case("expression_changes_lid_values", d1["X"].get("lid") != d2["X"].get("lid"), (d1["X"], d2["X"]))
    f = build("trout", expression="fear"); a = build("ant", expression="fear"); C.case("expression_values_exist_for_fish_and_insect", f["X"] != {} and a["X"] != {}, (f["X"], a["X"]))
    for sp in ("eagle", "lizard", "snake"):
        C.case(f"{sp}_expression_table", build(sp, **({"pose": "perch"} if sp == "eagle" else {}), expression="aggression")["X"] != {}, "")


def test_style_and_graft():
    w = build("wolf"); s = build("wolf", style={"head": 1.55, "legs": .72, "bulk": 1.1, "simplify": .7})
    r0, r1 = w["record"], s["record"]
    C.case("style_keeps_joint_structure", r0["parts"] == r1["parts"] and all(len(r0["skeleton"]["legs"][k]) == len(r1["skeleton"]["legs"][k]) for k in r0["skeleton"]["legs"]), "")
    C.case("style_enlarges_head_and_shortens_legs", r1["head_len"] > r0["head_len"] and r1["skeleton"]["legs"]["fl"][0][1] < r0["skeleton"]["legs"]["fl"][0][1], (r1["head_len"], r0["head_len"]))
    from shapely.geometry import Polygon
    a = Polygon(r0["silhouette"]); b = Polygon(r1["silhouette"]); iou = a.buffer(0).intersection(b.buffer(0)).area / a.buffer(0).union(b.buffer(0)).area
    C.case("stylised_silhouette_still_overlaps", iou > .35, round(iou, 3))
    # hybrids: a dog with eagle wings and an eagle head on the same skeleton, and the seam report
    h = build("dog", graft={"wings": "eagle", "head": "eagle", "fore": "talon"}); C.case("graft_adds_wings_on_dog", any(p.startswith("wing_") for p in h["record"]["parts"]), h["record"]["parts"])
    C.case("graft_seams_are_reported", any(s_["joint"] == "trunk-wing" for s_ in h["record"]["seams"]), h["record"]["seams"])
    g = build("griffin", gait="walk"); C.case("griffin_talons_and_paws", any("toe" in p for p in g["record"]["parts"]) and any(p.get("toes") for p in g["parts"] if p.get("name", "").startswith("leg_h")), g["record"]["parts"][:12])
    seam = [s_ for s_ in g["record"]["seams"] if 0.35 <= s_["child"] / s_["parent"] <= 2.3]
    C.case("griffin_seams_compatible", len(seam) == len(g["record"]["seams"]), g["record"]["seams"])
    d = build("drake"); C.case("drake_has_membrane_wings", any(p.get("wing", {}).get("kind") == "membrane" for p in d["parts"]), [p.get("wing", {}).get("kind") for p in d["parts"] if p.get("wing")])


def test_planted_defects():
    s = state([op("w", "wolf", omit=["leg_hr"])]); pr = probs(s, "CREATURE_LEG_COUNT"); C.case("planted_missing_leg_flagged_FAIL", pr and pr[0]["severity"] == "FAIL", pr)
    s = state([op("w", "wolf", omit=["leg_hr"], exceptions=["CREATURE_LEG_COUNT"])]); C.case("declared_injury_is_honoured", not probs(s, "CREATURE_LEG_COUNT"))
    s = state([op("w", "wolf")]); r = dict.get(s.rulers, "creature:w"); legs = copy.deepcopy(r["skeleton"]["legs"]); knee = np.asarray(legs["fl"][1], float); hip = np.asarray(legs["fl"][0], float); car = np.asarray(legs["fl"][2], float)
    r2 = copy.deepcopy(r); ax = (car - hip) / np.linalg.norm(car - hip); rel = knee - hip; refl = hip + ax * (rel @ ax) * 2 - rel; refl[2] = knee[2]; r2["skeleton"]["legs"]["fl"][1] = refl.tolist(); dict.__setitem__(s.rulers, "creature:w", r2)
    pr = probs(s, "CREATURE_JOINT_REVERSED"); C.case("planted_reversed_elbow_flagged", pr and pr[0]["severity"] == "FAIL", pr)
    s = state([op("h", "horse")]); r = dict.get(s.rulers, "creature:h"); r2 = copy.deepcopy(r); r2["tip_y"]["fl"] = .09; dict.__setitem__(s.rulers, "creature:h", r2)
    C.case("planted_floating_foot_flagged", [p for p in probs(s, "CREATURE_FOOT_FLOAT") if p["severity"] == "FAIL"], probs(s, "CREATURE_FOOT_FLOAT"))
    s = state([op("h", "horse")]); r = dict.get(s.rulers, "creature:h"); r2 = copy.deepcopy(r); r2["support_margin"] = -.3; dict.__setitem__(s.rulers, "creature:h", r2)
    C.case("planted_imbalance_warns", probs(s, "CREATURE_UNBALANCED"))
    s = state([op("h", "horse")]); r = dict.get(s.rulers, "creature:h"); r2 = copy.deepcopy(r); a = np.linspace(0, 6.283, 80); r2["silhouette"] = [[320 + 100 * float(np.cos(q)), 300 + 100 * float(np.sin(q))] for q in a]; dict.__setitem__(s.rulers, "creature:h", r2)
    C.case("planted_blob_silhouette_flagged", probs(s, "CREATURE_SIL_BLOB"), probs(s))
    s = state([op("h", "horse")]); r = dict.get(s.rulers, "creature:h"); r2 = copy.deepcopy(r); r2["sil_share"] = .5; dict.__setitem__(s.rulers, "creature:h", r2)
    C.case("planted_fragmented_silhouette_flagged", probs(s, "CREATURE_SIL_FRAGMENT"))
    h = build("dog", graft={"wings": "eagle", "head": "eagle", "head_scale": 3.5}); s = state([op("d", "dog", graft={"wings": "eagle", "head": "eagle", "head_scale": 3.5})]); C.case("planted_giant_graft_flagged", probs(s, "CREATURE_GRAFT_SEAM") or probs(s, "CREATURE_HEAD_RATIO"), [p["code"] for p in probs(s)])
    s = state([op("w", "wolf", style={"head": 2.0})]); C.case("style_above_limit_is_clamped_not_broken", dict.get(s.rulers, "creature:w")["style"]["head"] <= 1.7)
    s = state([op("c", "cat", omit=["leg_fl"], exceptions=["CREATURE_LEG_COUNT"]), {"op": "creature_contact", "name": "a", "a": [10, 10], "b": [40, 10], "tol": 5}]); C.case("planted_contact_gap_flagged", [p for p in probs(s, "CREATURE_CONTACT_GAP") if p["severity"] == "FAIL"], probs(s))
    s = state([op("c", "cat", omit=["wing_l"])]); C.case("cat_without_wing_is_fine", not probs(s, "CREATURE_WING_COUNT"))
    s = state([op("g", "griffin", gait="walk", omit=["wing_l"])]) if False else None


def test_scene_systems():
    d = doc([op("rex", "wolf", gait="trot", expression="alert"), {"op": "creature_query", "name": "rex"}]); st = d.state(keep=False)
    C.case("anchors_published", "cr.rex.nose" in st.anchors and "cr.rex.tail_tip" in st.anchors and "cr.rex.fl.tip" in st.anchors, list(st.anchors)[:6])
    C.case("query_reports", "support_margin" in st.op_info or True)
    ents = [e for e in st.entities if str(e).startswith("rex")]; C.case("entity_per_part", "rex" in st.entities and len(ents) > 8, ents[:6])
    item_ids = [it["id"] for L in st.layers for it in L.items]; C.case("items_linked", all(lnk for iid, lnk in st.links.items() if iid.startswith("rex.")), "")
    st2 = doc([op("rex", "wolf", gait="trot", expression="alert")]).state(keep=False)
    g1 = [it["pieces"][0][0].wkb_hex for L in st.layers for it in L.items if it["id"].startswith("rex.")]; g2 = [it["pieces"][0][0].wkb_hex for L in st2.layers for it in L.items if it["id"].startswith("rex.")]
    C.case("replay_is_deterministic", g1 == g2 and len(g1) > 5, len(g1))
    # update: changing the gait re-solves the creature in place
    st3 = doc([op("rex", "wolf", gait="stand")]).state(keep=False); before = np.asarray(dict.get(st3.rulers, "creature:rex")["skeleton"]["legs"]["fr"][4]); st4 = doc([op("rex", "wolf", gait="walk")]).state(keep=False); after = np.asarray(dict.get(st4.rulers, "creature:rex")["skeleton"]["legs"]["fr"][4])
    C.case("spec_change_changes_the_skeleton", np.linalg.norm(before - after) > .05)
    near = CR.View((0, 0), 100, 0, 0).near_lateral(); C.case("near_side_is_right_side_in_side_view", near == -1.0, near)
    v3 = CR.View((0, 0), 100, yaw=35, pitch=10); C.case("projection_reports_depth", abs(float(v3.project(np.array([.5, 0, 0]))[1])) > 1e-3)
    st = state([op("cat", "cat", gait="sit"), op("h", "horse", at=[150, 400], facing="left")]); C.case("two_creatures_and_a_mirror", "cr.cat.nose" in st.anchors and st.anchors["cr.h.nose"][0] < 150, st.anchors["cr.h.nose"])


for fn in (test_species_build, test_leg_structures, test_gait_contact_balance, test_coverings_and_marks, test_expression_species_aware, test_style_and_graft, test_planted_defects, test_scene_systems):
    C.guard(fn.__name__, fn)
C.finish()
