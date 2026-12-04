#!/usr/bin/env python3
"""Phase 25: semantic drawing commands. Each command is proved on at least two different documents: a real commit, a dry run whose digest equals the commit's, the document intact after a dry run or a
refusal, and what the command must keep (joints, identity, coverage, construction) measured. Ambiguous requests must produce alternatives that themselves run; impossible ones are refused cleanly.
Checks say nothing about whether a result looks good: that was reviewed by reading before and after renders. Plants: a leak outside a named region, a command routed at a state where its invariant is already false."""
import hashlib, json, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, depend as DEP, ops as OPS, semantic as SM, scene as SC  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_semantic")
TD = scratch("easel_semantic_")
n = [0]
PAL = {"op": "palette", "colors": {"ink": "#221b2a", "skin": {"base": "#e9c8ae", "shadow": "#c08b78"}, "cloth": {"base": "#4a669c", "shadow": "#33487a", "deep": "#25355c", "lining": "#7a2f3c", "line": "#1f2c4e"},
                                   "cloth2": {"base": "#b98b5a", "shadow": "#8e6840", "lining": "#6e4f30"}, "wood": {"base": "#8a6642", "shadow": "#5e4429"}, "steel": {"base": "#b5bcc4", "shadow": "#7c848c"}, "bg": "#d8d3c8", "cream": "#f2e3c4", "red": "#b03a2e"}}


def mk(ops, w=420, h=640, ppu=1):
    n[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 3)
    for o in ops: d.append(o)
    return d


def bg(w, h): return [{"op": "layer", "name": "bg", "kind": "vector"}, {"op": "shape", "layer": "bg", "id": "bgfill", "shape": {"type": "rect", "xywh": [0, 0, w, h]}, "fill": "bg"}]


def doc_figure():
    rig = {"arm_r": {"abduct": 20, "elbow": 95}, "yaw": 10}
    return mk([PAL, {"op": "light", "dir": [-.6, -.8]}] + bg(420, 640) + [{"op": "figure", "name": "a", "root": [210, 290], "hu": 40, "build": "heroine_avg", "style": "anime", "layer": "pose", "rig": rig}, {"op": "body", "figure": "a", "id": "a"},
                                                                          {"op": "garment", "figure": "a", "id": "g", "type": "blouse", "sleeves": "long"}])


def doc_figure2():
    rig = {"arm_l": {"abduct": 30, "elbow": 100}, "arm_r": {"abduct": 70, "elbow": 40}, "stance": {"type": "walk", "lead": "l"}, "yaw": 25}
    return mk([PAL, {"op": "light", "dir": [.7, -.6]}] + bg(420, 640) + [{"op": "figure", "name": "m", "root": [210, 300], "hu": 44, "build": "hero_avg", "style": "hero", "layer": "pose", "rig": rig}, {"op": "body", "figure": "m", "id": "m"},
                                                                         {"op": "garment", "figure": "m", "id": "t", "type": "tee", "sleeves": {"kind": "long"}, "fill": "cloth2"}, {"op": "garment", "figure": "m", "id": "tr", "type": "trousers", "fill": "cloth", "over": ["t"]}])


def doc_legacy():
    return mk([PAL, {"op": "figure", "name": "a", "root": [200, 240], "hu": 40, "build": "hero_avg", "style": "hero", "layer": "pose"}] +
              [{"op": "limb", "figure": "a", "bone": b, "layer": "body", "id": b, "fill": "skin"} for b in ("upper_arm_n", "forearm_n", "upper_arm_f", "forearm_f")], w=400, h=400)


def doc_head(): return mk([PAL] + bg(400, 420) + [{"op": "head", "name": "h", "at": [200, 180], "h": 120, "hair": {"engine": "volume"}}, {"op": "anchor", "name": "bird", "at": [60, 60]}], w=400, h=420)
def doc_portrait(): return mk([PAL] + bg(400, 500) + [{"op": "portrait", "label": "v", "name": "v", "at": [200, 150], "h": 120, "hair": {"part": 15}}, {"op": "anchor", "name": "cup", "at": [60, 300]}], w=400, h=500)


def doc_hand_bar(): return mk([PAL] + bg(500, 500) + [{"op": "layer", "name": "handle", "kind": "vector"}, {"op": "shape", "layer": "handle", "id": "bar", "shape": {"type": "rect", "xywh": [240, 50, 22, 400]}, "fill": "wood"},
                                                      {"op": "hand", "id": "h1", "layer": "hands", "side": "r", "at": [150, 330], "L": 150, "pose": "relaxed"}], w=500, h=500)
def doc_hand_pipe(): return mk([PAL] + bg(500, 500) + [{"op": "layer", "name": "handle", "kind": "vector"}, {"op": "shape", "layer": "handle", "id": "pipe", "shape": {"type": "rect", "xywh": [80, 230, 340, 34]}, "fill": "steel"}, {"op": "transform", "target": "pipe", "rotate": -20},
                                                       {"op": "hand", "id": "h2", "layer": "hands", "side": "l", "at": [250, 260], "L": 140, "pose": "open", "view": "palm"}], w=500, h=500)


def doc_held():
    return mk([PAL, {"op": "figure", "name": "a", "root": [200, 240], "hu": 40, "build": "hero_avg", "style": "hero", "layer": "pose", "rig": {}},
               {"op": "hand", "id": "r", "figure": "a", "side": "r", "layer": "hands", "pose": "grip", "grip": {"at": [160, 280], "dir": 80}}, {"op": "hand", "id": "l", "figure": "a", "side": "l", "layer": "hands", "pose": "grip", "grip": {"at": [240, 280], "dir": 80}},
               {"op": "held_prop", "id": "staff", "hands": ["r", "l"], "layer": "prop", "fill": "wood"}], w=400, h=400)


CAM = {"op": "camera3d", "name": "cam", "eye": [0, 3, -6], "height": 3, "yaw": 0, "fov": 55, "horizon_frac": .58}
ENV = {"op": "land_env", "camera": "cam", "time": "day", "season": "summer"}
TER = {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 3, "base": 0, "hills": [{"at": [0, 90], "h": 14, "r": [50, 30]}], "noise": [{"amp": .4, "wl": 12}], "tufts": 0}


def doc_land(): return mk([CAM, ENV, {"op": "sky3d", "camera": "cam"}, TER, {"op": "tree3d", "camera": "cam", "name": "o1", "terrain": "land", "species": "oak", "at": [-6, 20], "h": 12, "seed": 1}, {"op": "tree3d", "camera": "cam", "name": "o2", "terrain": "land", "species": "birch", "at": [9, 36], "h": 14, "seed": 2}], w=640, h=420)
def doc_grove(): return mk([CAM, dict(ENV, time="evening", season="autumn"), {"op": "sky3d", "camera": "cam"}, TER, {"op": "scatter3d", "camera": "cam", "name": "grove", "terrain": "land", "kind": "tree", "species": {"pine": 3, "oak": 1}, "region": [[-30, 30], [30, 30], [30, 80], [-30, 80]], "count": 10, "seed": 4, "h": [10, 14]}], w=640, h=420)


def doc_lit():
    return mk([PAL, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "shape", "layer": "ink", "id": "bgf", "shape": {"type": "rect", "xywh": [0, 0, 400, 400]}, "fill": "cream"},
               {"op": "shape", "layer": "ink", "id": "a1", "shape": {"type": "ellipse", "c": [150, 200], "r": 60}, "fill": "skin", "line": "outer"}, {"op": "shape", "layer": "ink", "id": "a2", "shape": {"type": "ellipse", "c": [260, 200], "r": 60}, "fill": "red", "line": "outer"},
               {"op": "light_guide", "id": "key", "as": "key", "dir": [-.6, -.7]}, {"op": "light_pass", "id": "lp", "layers": ["ink"], "treatment": "cel", "skip": ["bgf"]},
               {"op": "material_pass", "id": "mp", "layers": ["ink"], "treatment": "cel", "surfaces": {"a1": {"material": "skin"}, "a2": {"material": "metal"}}, "skip": ["bgf"]}], w=400, h=400)


def doc_layers():
    return mk([PAL, {"op": "layer", "name": "far", "kind": "vector"}, {"op": "shape", "layer": "far", "id": "wall", "shape": {"type": "rect", "xywh": [0, 0, 400, 400]}, "fill": "cloth2"}, {"op": "shape", "layer": "far", "id": "hill", "shape": {"type": "ellipse", "c": [200, 380], "r": [260, 120]}, "fill": "cloth"},
               {"op": "layer", "name": "near", "kind": "vector"}, {"op": "shape", "layer": "near", "id": "post", "shape": {"type": "rect", "xywh": [170, 120, 60, 280]}, "fill": "wood"}], w=400, h=400)


def log_bytes(d):
    with open(d.p("log.jsonl"), "rb") as f: return f.read()


def state_key(d): return (d.head, dict(d.refs["branches"]), hashlib.sha1(log_bytes(d)).hexdigest())


def intact(name, d, before):
    C.case(f"{name}_doc_intact", state_key(d) == before, f"{before[0]} vs {d.head}")


def full_cycle(name, d, cmd):
    """dry run, then commit: the same digest; the dry run left the document alone; only ordinary ops logged"""
    before = state_key(d)
    r0 = SM.run(d, cmd, dry=True)
    C.case(f"{name}_preview_ok", r0["status"] == "preview", [r0["status"], [p.get("detail") for p in r0["problems"]][:2]])
    intact(f"{name}_preview", d, before)
    r1 = SM.run(d, cmd)
    C.case(f"{name}_applied", r1["status"] == "applied" and r1["doc_changed"], [r1["status"], [p.get("detail") for p in r1["problems"]][:2]])
    C.case(f"{name}_preview_matches_commit", r0.get("digest") == r1.get("digest") and r0.get("digest"), [r0.get("digest"), r1.get("digest")])
    C.case(f"{name}_compiled_is_ordinary", r1["compiled"] and all(s["op"] == "update" or s["op"] in OPS.HANDLERS for s in r1["compiled"]), r1["compiled"][:2])
    C.case(f"{name}_reports_what_it_touched", bool(r1["affected_entities"]) and isinstance(r1["assumptions"], list) and "ambiguities" in r1 and "alternatives" in r1, r1["affected_entities"])
    C.case(f"{name}_log_has_no_semantic_ops", all(rec["op"].get("op") != "semantic" for rec in d.chain()) and all(rec["op"].get("op") in OPS.HANDLERS or rec["op"].get("op") in ("undo", "redo", "update") for rec in d.chain()))
    replay = Doc(d.path).state(keep=False)
    C.case(f"{name}_replays_to_the_same_picture", SM.digest(replay) == r1.get("digest"), None)
    return r1


def t_thicken():
    a = doc_figure(); r = full_cycle("thicken_rig", a, {"command": "thicken_arm", "side": "r", "amount": 1.35})
    C.case("thicken_rig_joints_held", r["measures"]["max_joint_move"] == 0.0, r["measures"]); C.case("thicken_rig_area_up", r["measures"]["arm_area_ratio"]["a_arm_r"] > 1.15, r["measures"])
    C.case("thicken_compiles_to_update_of_the_limb_item", r["compiled"][0]["target"] == "a_arm_r" and r["compiled"][0]["set"]["scale"] == 1.35, r["compiled"])
    C.case("thicken_rig_other_arm_untouched", "a_arm_l" not in r["impact"]["items_changed"])
    b = doc_figure2(); r2 = full_cycle("thicken_both", b, {"command": "thicken_arm", "figure": "m", "side": "both", "amount": 1.3})
    C.case("thicken_both_joints_held", r2["measures"]["max_joint_move"] == 0.0)
    c = doc_legacy(); r3 = full_cycle("thicken_legacy", c, {"command": "thicken_arm", "side": "n"})
    C.case("thicken_legacy_joints_held", r3["measures"]["max_joint_move"] == 0.0); C.case("thicken_legacy_both_bones", set(r3["measures"]["arm_area_ratio"]) == {"upper_arm_n", "forearm_n"}, r3["measures"])
    # planted: asking again through the depend path, directly on the shade item, must reach the same op
    d = doc_figure(); r4 = DEP.update(d, {"op": "update", "target": "a_arm_r_shade", "set": {"scale": 1.25}})
    C.case("resolve_target_accepts_body_part", r4["result"] != "FAIL" and "a_arm_r" in r4["impact"]["items_changed"], r4["problems"][:2])
    C.case("resolve_target_body_part_addressed", r4.get("addressed_as") == "body_part", r4.get("addressed_as"))
    st = d.state(); C.case("resolve_target_body_part_edits_parts_table", next(rec["op"].get("parts") for rec in d.chain() if rec["op"].get("op") == "body") == {"arm_r": {"scale": 1.25}})


def t_turn_head():
    a = doc_head(); r = full_cycle("turn_head_op", a, {"command": "turn_head", "to": "right"})
    C.case("turn_head_op_identity_q", r["measures"].get("identity_q_equal") is True, r["measures"]); C.case("turn_head_op_ratio_held", r["measures"]["identity_ratio_change"] < .12, r["measures"])
    C.case("turn_head_op_only_pose_changed", r["measures"]["identity_pose_keys_changed"] == ["yaw"], r["measures"]["identity_pose_keys_changed"])
    b = doc_portrait(); r2 = full_cycle("turn_head_portrait", b, {"command": "turn_head", "by": -30})
    C.case("turn_head_portrait_body_held", r2["compiled"][0]["set"]["body_yaw"] == 0.0, r2["compiled"]); C.case("turn_head_portrait_only_pose_changed", set(r2["measures"]["identity_pose_keys_changed"]) <= {"yaw", "body_yaw"}, r2["measures"])
    C.case("turn_head_frame_alternative_offered", any("character" in a_["label"] for a_ in SM.run(doc_head(), {"command": "turn_head", "to": "left"}, dry=True)["alternatives"]))


def t_gaze():
    a = doc_head(); r = full_cycle("gaze_head", a, {"command": "gaze", "at": "@bird"})
    C.case("gaze_head_only_eyes", all(SM.EYE_RE.search(i) for i in r["impact"]["items_changed"]), r["impact"]["items_changed"][:5])
    b = doc_portrait(); r2 = full_cycle("gaze_portrait", b, {"command": "gaze", "at": [320, 90]})
    C.case("gaze_portrait_only_eyes", all(SM.EYE_RE.search(i) for i in r2["impact"]["items_changed"]), r2["impact"]["items_changed"][:5])
    v = doc_portrait(); r3 = SM.run(v, {"command": "gaze", "at": "viewer"})
    C.case("gaze_already_at_viewer_refused", r3["status"] == "refused" and r3["problems"][0]["code"] == "GAZE_UNCHANGED", r3["problems"][:1])     # a front-facing portrait with no gaze already looks out
    SM.run(v, {"command": "gaze", "at": [320, 90]}); r3b = SM.run(v, {"command": "gaze", "at": "viewer"})
    C.case("gaze_back_to_viewer", r3b["status"] == "applied", r3b["problems"][:1])
    e = doc_head(); ent = SM.run(e, {"command": "gaze", "at": "h.torso"}, dry=True); C.case("gaze_at_entity_resolves", ent["status"] == "preview", ent["problems"][:1])


def t_sleeve():
    a = doc_figure(); r = full_cycle("fit_sleeve", a, {"command": "fit_sleeve"})
    C.case("fit_sleeve_names_elbow", r["measures"]["elbow_deg"].get("r") == 85.0, r["measures"]); C.case("fit_sleeve_arm_not_more_exposed", r["measures"]["arm_uncovered_frac"]["r"] <= r["measures"]["arm_uncovered_frac_before"]["r"] + .05, r["measures"])
    C.case("fit_sleeve_eased", r["measures"]["sleeve_ease"][1] > r["measures"]["sleeve_ease"][0], r["measures"])
    b = doc_figure2(); r2 = full_cycle("fit_sleeve_tee", b, {"command": "fit_sleeve", "garment": "t", "side": "l"})
    C.case("fit_sleeve_tee_other_side_named", r2["measures"]["elbow_deg"].get("l") == 80.0, r2["measures"])
    c = doc_figure2(); r3 = SM.run(c, {"command": "fit_sleeve", "garment": "t", "side": "l", "drape": True}, dry=True)
    C.case("fit_sleeve_drape_option", r3["status"] == "preview" and any(s["op"] == "drapery" for s in r3["compiled"]), r3["compiled"])
    d = doc_figure(); both = SM.run(d, {"command": "fit_sleeve", "side": "l"}, dry=True); C.case("fit_sleeve_straight_elbow_refused", both["status"] == "refused", both["status"])


def t_neckline():
    a = doc_figure(); r = full_cycle("neckline_blouse", a, {"command": "reshape_neckline", "shape": "v", "depth": .55})
    C.case("neckline_coverage_kept", not r["measures"]["coverage_problems"], r["measures"])
    b = doc_figure2(); r2 = full_cycle("neckline_tee", b, {"command": "reshape_neckline", "garment": "t", "shape": "scoop", "depth": .45})
    C.case("neckline_tee_clean", not r2["measures"]["coverage_problems"], r2["measures"])
    p_ = doc_portrait(); r3 = full_cycle("neckline_portrait", p_, {"command": "reshape_neckline", "depth": .8})
    C.case("neckline_portrait_dip_follows", r3["compiled"][0]["set"]["garment"]["dip"] == .94, r3["compiled"])


def t_grip():
    a = doc_hand_bar(); r = full_cycle("grip_bar", a, {"command": "rebuild_grip", "handle": "bar"})
    C.case("grip_bar_closed", r["measures"]["fingers_in_contact"]["h1"] == 4, r["measures"]); C.case("grip_bar_on_axis", r["measures"]["grip_centre_gap"]["h1"] < 3, r["measures"])
    b = doc_hand_pipe(); r2 = full_cycle("grip_pipe", b, {"command": "rebuild_grip", "handle": "pipe"})
    C.case("grip_pipe_closed", r2["measures"]["fingers_in_contact"]["h2"] == 4, r2["measures"]); C.case("grip_pipe_radius_is_the_pipes", abs(r2["measures"]["radius_hl"]["h2"] - 17 / 140.0) < .02, r2["measures"])
    h = doc_held(); r3 = full_cycle("grip_held_prop", h, {"command": "rebuild_grip", "handle": "staff"})
    C.case("grip_held_prop_two_hands", set(r3["measures"]["fingers_in_contact"]) == {"r", "l"}, r3["measures"])


def t_prop_follows():
    # held_prop reads the grip anchors: updating a hand moves the prop through update
    h = doc_held(); st0 = h.state(); ax0 = st0.hand_reports["_held"]["staff"]["axis"]
    rid = next(r["id"] for r in h.effective()[0] if r["op"].get("op") == "hand" and r["op"].get("id") == "r")
    u = DEP.update(h, {"op": "update", "target": rid, "set": {"grip": {"dir": 40}}}); st1 = h.state(); ax1 = st1.hand_reports["_held"]["staff"]["axis"]
    C.case("held_prop_follows_hand_update", u["result"] != "FAIL" and ax0 != ax1, ax1)
    # a drawn prop bound with bind_prop follows through prop_follow
    d = mk([PAL, {"op": "figure", "name": "a", "root": [200, 240], "hu": 40, "build": "hero_avg", "style": "hero", "layer": "pose", "rig": {}}, {"op": "hand", "id": "r", "figure": "a", "side": "r", "layer": "hands", "pose": "grip", "grip": {"at": [160, 280], "dir": 80}},
            {"op": "layer", "name": "sw", "kind": "vector"}, {"op": "shape", "layer": "sw", "id": "sword", "shape": {"type": "rect", "xywh": [150, 180, 16, 120]}, "fill": "wood"}], w=400, h=400)
    g0 = d.state().find_item("sword")[1]["pieces"][0][0].centroid
    r = SM.run(d, {"command": "bind_prop", "hand": "r", "prop": "sword"})
    C.case("bind_prop_applied", r["status"] == "applied", r["problems"][:1])
    C.case("bind_prop_does_not_move_it", SM.DEP.item_hash(d.state().find_item("sword")[1]) is not None and d.state().find_item("sword")[1]["pieces"][0][0].centroid.distance(g0) < 1e-3)
    C.case("prop_follow_is_an_ordinary_logged_op", any(rec["op"].get("op") == "prop_follow" for rec in d.chain()), [rec["op"].get("op") for rec in d.chain()])
    rid = next(rec["id"] for rec in d.effective()[0] if rec["op"].get("op") == "hand")
    DEP.update(d, {"op": "update", "target": rid, "set": {"grip": {"dir": 40}}})
    g1 = d.state().find_item("sword")[1]["pieces"][0][0].centroid
    C.case("bound_prop_follows_hand_update", g1.distance(g0) > 3, (g0.x, g0.y, g1.x, g1.y))
    fig = next(rec["id"] for rec in d.effective()[0] if rec["op"].get("op") == "figure")
    DEP.update(d, {"op": "update", "target": fig, "set": {"rig": {"arm_r": {"abduct": 50}}}})
    g2 = d.state().find_item("sword")[1]["pieces"][0][0].centroid
    C.case("bound_prop_follows_figure_pose", g2.distance(g1) > 3, (g1.x, g1.y, g2.x, g2.y))


def t_foliage():
    a = doc_land(); r = full_cycle("foliage_oak", a, {"command": "simplify_foliage", "target": "o1"})
    C.case("foliage_oak_simpler", r["measures"]["o1"]["pieces"][1] < r["measures"]["o1"]["pieces"][0] / 2, r["measures"])
    b = doc_grove(); r2 = full_cycle("foliage_grove", b, {"command": "simplify_foliage"})
    C.case("foliage_grove_simpler", r2["measures"]["grove"]["pieces"][1] < r2["measures"]["grove"]["pieces"][0], r2["measures"])


def t_material():
    a = doc_lit(); r = full_cycle("material_pass", a, {"command": "change_material", "target": "a2", "material": "gold"})
    C.case("material_construction_kept", not r["measures"]["construction_items_changed"], r["measures"]); C.case("material_marks_changed", r["measures"]["material_marks_changed"] > 0, r["measures"])
    C.case("material_light_items_untouched", not any(i.startswith("lp_") for i in r["impact"]["items_changed"]), r["impact"]["items_changed"])
    b = doc_figure(); r2 = full_cycle("material_garment", b, {"command": "change_material", "target": "g", "material": "silk"})
    C.case("material_garment_tubes_kept", r2["measures"]["tubes_kept"], r2["measures"]); C.case("material_garment_read_back", r2["measures"]["material"] == "silk", r2["measures"])
    c = doc_figure2(); r3 = full_cycle("material_garment_recolour", c, {"command": "change_material", "target": "t", "material": "leather", "recolor": True})
    C.case("material_recolour_sets_fill", any(s["set"].get("fill") == "mat_leather" for s in r3["compiled"]), r3["compiled"])
    C.case("material_recolour_new_palette_colour", r3["compiled"][0].get("set", {}).get("colors", {}).get("mat_leather") is not None, r3["compiled"][:1])
    e = doc_lit(); r5 = full_cycle("material_pass_recolour", e, {"command": "change_material", "target": "a2", "material": "gold", "recolor": True})
    C.case("material_pass_recolour_changes_only_that_fill", "a2" in r5["impact"]["items_changed"] and "a1" not in r5["impact"]["items_changed"], r5["impact"]["items_changed"][:6])
    d = mk([PAL, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "shape", "layer": "ink", "id": "plain", "shape": {"type": "ellipse", "c": [200, 200], "r": 60}, "fill": "red"}], w=400, h=400)
    r4 = SM.run(d, {"command": "change_material", "target": "plain", "material": "gold"}); C.case("material_plain_adds_a_pass", r4["status"] == "applied" and r4["compiled"][0]["op"] == "material_pass", r4["compiled"])


def t_light():
    a = doc_lit(); r = full_cycle("light_guide", a, {"command": "move_light", "to": "upper right"})
    C.case("light_guide_shadows_moved", r["measures"]["shadow_items_changed"] >= 2 and max(r["measures"]["shadow_centroid_shift"].values()) > 5, r["measures"])
    C.case("light_is_the_guide", r["compiled"][0]["target"] == "key", r["compiled"])
    b = doc_figure(); r2 = full_cycle("light_global", b, {"command": "move_light", "dir": [.8, -.4]})
    C.case("light_global_shadows_moved", r2["measures"]["shadow_items_changed"] >= 4, r2["measures"])
    C.case("light_global_is_a_light_op", r2["compiled"][0]["set"]["dir"] == [.8, -.4], r2["compiled"])
    two = mk([PAL, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "shape", "layer": "ink", "id": "x", "shape": {"type": "ellipse", "c": [200, 200], "r": 60}, "fill": "red"}, {"op": "light_guide", "id": "k1", "as": "key", "dir": [-.6, -.7]}, {"op": "light_guide", "id": "k2", "as": "key", "dir": [.6, -.7]}, {"op": "light_pass", "id": "lp", "layers": ["ink"]}], w=400, h=400)
    r3 = SM.run(two, {"command": "move_light", "to": "left"}, dry=True)
    C.case("light_two_guides_asks", r3["status"] == "ambiguous" and len(r3["alternatives"]) >= 2, r3["status"])
    r4 = SM.run(two, r3["alternatives"][0]["command"], dry=True); C.case("light_alternative_runs", r4["status"] == "preview", r4["problems"][:1])
    # planted: a fill guide nothing's shadow reads. Moving it changes only its own marker, so the command must say so instead of claiming success
    fl = mk([PAL, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "shape", "layer": "ink", "id": "x", "shape": {"type": "ellipse", "c": [200, 200], "r": 60}, "fill": "red"}, {"op": "light_guide", "id": "f1", "as": "fill", "dir": [-.6, -.7]}, {"op": "light_pass", "id": "lp", "layers": ["ink"]}], w=400, h=400)
    before = state_key(fl); r5 = SM.run(fl, {"command": "move_light", "light": "f1", "to": "left"})
    C.case("light_nothing_reads_it_refused", r5["status"] == "refused" and r5["problems"][0]["code"] == "SHADOWS_UNCHANGED", r5["problems"][:1]); intact("light_nothing_reads_it", fl, before)


def t_depth():
    a = doc_land(); r = full_cycle("depth_land", a, {"command": "increase_depth", "amount": 2.0})
    m = r["measures"]; C.case("depth_land_far_toward_haze", m["after"]["far_to_haze"] < m["before"]["far_to_haze"], m)
    b = doc_grove(); r2 = full_cycle("depth_evening", b, {"command": "increase_depth", "amount": 1.8})
    m2 = r2["measures"]; C.case("depth_evening_far_toward_haze", m2["after"]["far_to_haze"] < m2["before"]["far_to_haze"], m2)
    c = doc_layers(); r3 = full_cycle("depth_layers", c, {"command": "increase_depth", "far": "far", "near": "near"})
    C.case("depth_layers_separation_up", r3["measures"]["after"]["separation"] > r3["measures"]["before"]["separation"], r3["measures"])
    C.case("depth_layers_near_untouched", all(i not in ("post",) for i in r3["impact"]["items_changed"]))


def t_preserve():
    # contained edit: zero pixels outside
    a = doc_head(); r = SM.run(a, {"command": "preserve", "region": [140, 150, 120, 60], "edit": {"command": "gaze", "at": [300, 60]}})
    C.case("preserve_contained_commits", r["status"] == "applied" and r["measures"]["preserve"]["outside_pixels"] == 0, r["measures"].get("preserve"))
    # planted: too small a region
    b = doc_head(); before = state_key(b); r2 = SM.run(b, {"command": "preserve", "region": "h.eye_l", "pad": 2, "edit": {"command": "gaze", "at": [300, 60]}})
    C.case("preserve_leak_refused", r2["status"] == "refused" and r2["problems"][0]["code"] == "OUTSIDE_REGION_CHANGED", r2["problems"][:1]); intact("preserve_leak", b, before)
    # the arm's sleeve and lines leave the arm: refused unless the region covers them
    c = doc_figure(); before = state_key(c); r3 = SM.run(c, {"command": "preserve", "region": "a.arm_r", "edit": {"command": "thicken_arm", "side": "r"}})
    C.case("preserve_arm_only_refused_names_box", r3["status"] == "refused" and r3["measures"]["preserve"]["outside_pixels"] > 0, r3["measures"].get("preserve")); intact("preserve_arm_refused", c, before)
    r4 = SM.run(c, {"command": "preserve", "region": "a", "pad": 8, "edit": {"command": "thicken_arm", "side": "r"}}); C.case("preserve_whole_figure_commits", r4["status"] == "applied" and r4["measures"]["preserve"]["outside_pixels"] == 0, r4["measures"].get("preserve"))
    # as a key on any command, and on another kind of document
    d = doc_lit(); r5 = SM.run(d, {"command": "change_material", "target": "a2", "material": "gold", "preserve": "a2"})
    C.case("preserve_key_on_command", r5["status"] == "applied" and r5["measures"]["preserve"]["outside_pixels"] == 0, r5["measures"].get("preserve"))
    e = doc_lit(); r6 = SM.run(e, {"command": "preserve", "region": "nowhere", "edit": {"command": "change_material", "target": "a2", "material": "gold"}}, dry=True)
    C.case("preserve_unknown_region_refused", r6["status"] == "refused", r6["problems"][:1])


def t_ambiguous():
    cases = [("arm_side", doc_figure, {"command": "thicken_arm"}, "side"), ("head_amount", doc_head, {"command": "turn_head"}, "to"), ("gaze_target", doc_head, {"command": "gaze"}, "at"), ("neckline_what", doc_figure, {"command": "reshape_neckline"}, "shape"),
             ("foliage_which", doc_land, {"command": "simplify_foliage"}, "target"), ("layers_which", doc_layers, {"command": "increase_depth"}, "far"), ("material_target", doc_lit, {"command": "change_material", "material": "gold"}, "target"),
             ("light_where", doc_lit, {"command": "move_light"}, "to"), ("handle_which", doc_hand_bar, {"command": "rebuild_grip"}, "handle")]
    for name, make, cmd, key in cases:
        d = make(); before = state_key(d); r = SM.run(d, cmd, dry=False)
        C.case(f"ambiguous_{name}", r["status"] == "ambiguous" and r["ambiguities"] and r["ambiguities"][0]["key"] == key and r["alternatives"], [r["status"], r["problems"][:1]])
        intact(f"ambiguous_{name}", d, before)
        for k, a_ in enumerate(r["alternatives"][:3]):      # an offered alternative is a complete command: it must not ask again, and it must really work
            ra = SM.run(d, a_["command"], dry=True)
            C.case(f"ambiguous_{name}_alternative_{k}_runs", ra["status"] == "preview", [a_["label"], ra["status"], [p.get("detail") for p in ra["problems"]][:1]])


def t_impossible():
    cases = [("arm_amount", doc_figure, {"command": "thicken_arm", "side": "r", "amount": 9}, "BAD_AMOUNT"), ("yaw", doc_head, {"command": "turn_head", "yaw": 170}, "OUT_OF_RANGE"), ("gaze_nowhere", doc_head, {"command": "gaze", "at": "@none"}, "UNKNOWN_TARGET"),
             ("neckline_coverage", doc_figure, {"command": "reshape_neckline", "shape": "scoop", "depth": 3.0, "width": .9}, "COVERAGE_LIMIT"), ("grip_giant", doc_hand_bar, {"command": "rebuild_grip", "handle": {"at": [250, 300], "dir": 90, "radius": 80}}, "GRIP_WONT_CLOSE"),
             ("grip_blob", doc_hand_bar, {"command": "rebuild_grip", "handle": "bgfill"}, "NOT_A_HANDLE"), ("material_unknown", doc_lit, {"command": "change_material", "target": "a2", "material": "unobtanium"}, "UNKNOWN_MATERIAL"),
             ("no_light", doc_legacy, {"command": "move_light", "to": "left"}, "NO_LIGHT"), ("no_foliage", doc_figure, {"command": "simplify_foliage"}, "NOTHING_TO_EDIT"), ("depth_single", lambda: mk([PAL, {"op": "layer", "name": "one", "kind": "vector"}, {"op": "shape", "layer": "one", "id": "x", "shape": {"type": "ellipse", "c": [100, 100], "r": 40}, "fill": "wood"}], w=400, h=400), {"command": "increase_depth"}, "NO_DEPTH"),
             ("no_sleeve", lambda: mk([PAL, {"op": "figure", "name": "a", "root": [210, 290], "hu": 40, "build": "heroine_avg", "style": "anime", "layer": "pose", "rig": {"arm_r": {"abduct": 20, "elbow": 95}}}, {"op": "body", "figure": "a"}, {"op": "garment", "figure": "a", "id": "g", "type": "corset"}]), {"command": "fit_sleeve"}, "NO_SLEEVE"),
             ("straight_elbow", doc_figure, {"command": "fit_sleeve", "side": "l"}, "NO_BENT_ELBOW"), ("unknown_command", doc_figure, {"command": "paint_a_masterpiece"}, "UNKNOWN_COMMAND"), ("foliage_already", doc_land, {"command": "simplify_foliage", "target": "o1", "level": 0}, "BAD_PARAM")]
    for name, make, cmd, code in cases:
        d = make(); before = state_key(d); r = SM.run(d, cmd)
        C.case(f"refused_{name}", r["status"] == "refused" and r["result"] == "FAIL" and any(p.get("code") == code for p in r["problems"]) and not r["doc_changed"], [r["status"], [p.get("code") for p in r["problems"]][:3]])
        intact(f"refused_{name}", d, before)
    # a refusal after the edit ran: rolled back with nothing on disk
    d = doc_figure(); before = state_key(d); r = SM.run(d, {"command": "reshape_neckline", "shape": "scoop", "depth": 3.0}); intact("refused_late_rollback", d, before)
    C.case("refused_late_rollback_offers_clamp", any(a_["label"].startswith("as deep") for a_ in r["alternatives"]), [a_["label"] for a_ in r["alternatives"]])
    ok = SM.run(d, {"command": "reshape_neckline", "shape": "scoop", "depth": 3.0, "accept_clamp": True}); C.case("accept_clamp_applies", ok["status"] == "applied", ok["problems"][:1])


def t_text():
    cases = [("thicken the right arm by 25%", doc_figure, "thicken_arm", {"side": "r"}), ("turn the head right", doc_head, "turn_head", {"to": "right"}), ("look at @bird", doc_head, "gaze", {"at": "@bird"}), ("change gown to gold", doc_lit, "change_material", {"material": "gold"}),
             ("move the light to upper right", doc_lit, "move_light", {"to": "upper right"}), ("simplify the foliage", doc_land, "simplify_foliage", {}), ("increase depth", doc_land, "increase_depth", {})]
    for text, make, want, kw in cases:
        d = make(); cmd, notes = SM.parse_text(text)
        C.case(f"text_{want}", cmd is not None and cmd.get("command") == want and all(cmd.get(k) == v for k, v in kw.items()), cmd)
        if want in ("gaze", "turn_head"):
            rt_ = SM.run(d, cmd, dry=True); C.case(f"text_{want}_runs", rt_["status"] == "preview", [rt_["status"], rt_["problems"][:1]])
    cmd, notes = SM.parse_text("make it pretty somehow")
    C.case("text_unparsed_is_none", cmd is None, notes)
    d = doc_head()
    r = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "semantic", d.path, "--text", "turn the head right", "--dry-run"], capture_output=True, text=True, timeout=300)
    v = json.loads(r.stdout); C.case("cli_text_dry_run", r.returncode == 0 and v["status"] == "preview", r.stderr[-200:])
    r2 = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "semantic", d.path, "--text", "paint me a masterpiece"], capture_output=True, text=True, timeout=300)
    v2 = json.loads(r2.stdout); C.case("cli_unparsed_refused_cleanly", r2.returncode == 1 and v2["status"] == "refused", v2.get("problems"))


def t_bad_cli():
    d = doc_figure(); r = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "semantic", d.path, "{not json"], capture_output=True, text=True, timeout=300)
    C.case("cli_bad_json_exit_2", r.returncode == 2, r.stdout[-200:])
    r2 = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "semantic", d.path, json.dumps({"command": "thicken_arm", "side": "r"}), "--dry-run"], capture_output=True, text=True, timeout=300)
    v = json.loads(r2.stdout); C.case("cli_structured_dry_run", r2.returncode == 0 and v["status"] == "preview" and v["doc_changed"] is False, v.get("result"))


def t_replay_without_module():
    """the claim that matters: with semantic.py unimportable, a document edited by commands still replays to the same content"""
    d = doc_figure(); SM.run(d, {"command": "thicken_arm", "side": "r"}); SM.run(d, {"command": "reshape_neckline", "shape": "v", "depth": .5})
    h = mk([PAL, {"op": "figure", "name": "a", "root": [200, 240], "hu": 40, "build": "hero_avg", "style": "hero", "layer": "pose", "rig": {}}, {"op": "hand", "id": "r", "figure": "a", "side": "r", "layer": "hands", "pose": "grip", "grip": {"at": [160, 280], "dir": 80}},
            {"op": "layer", "name": "sw", "kind": "vector"}, {"op": "shape", "layer": "sw", "id": "sword", "shape": {"type": "rect", "xywh": [150, 180, 16, 120]}, "fill": "wood"}], w=400, h=400); SM.run(h, {"command": "bind_prop", "hand": "r", "prop": "sword"})
    code = "import sys,json; sys.path.insert(0, sys.argv[1]); sys.modules['semantic'] = None\nimport core, depend\nprint(json.dumps(depend.fingerprint(core.Doc(sys.argv[2]).state(keep=False)), sort_keys=True))"
    for name, doc in (("figure", d), ("bound_prop", h)):
        r = subprocess.run([sys.executable, "-c", code, EASEL, doc.path], capture_output=True, text=True, timeout=300)
        want = json.dumps(DEP.fingerprint(Doc(doc.path).state(keep=False)), sort_keys=True)
        C.case(f"replay_without_semantic_module_{name}", r.returncode == 0 and r.stdout.strip() == want, r.stderr[-300:])


for name, fn in (("replay_without_module", t_replay_without_module), ("thicken", t_thicken), ("turn_head", t_turn_head), ("gaze", t_gaze), ("sleeve", t_sleeve), ("neckline", t_neckline), ("grip", t_grip), ("prop_follows", t_prop_follows), ("foliage", t_foliage), ("material", t_material), ("light", t_light), ("depth", t_depth), ("preserve", t_preserve), ("ambiguous", t_ambiguous), ("impossible", t_impossible), ("text", t_text), ("bad_cli", t_bad_cli)):
    C.guard(name, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
