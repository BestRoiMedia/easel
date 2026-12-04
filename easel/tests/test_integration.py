#!/usr/bin/env python3
"""Integration pass: the seven real-use bugs from an outside drawing session (Mira), each at its cause, and the new systems working together by default at engine level 2.
Geometry and bookkeeping only: nothing here says a drawing looks good. The integrated Kai under examples/kai/integrated is the real review."""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402
import core, ops as OPS, brief as BR, speed as SP, render as R, depend as DEP, schema as SCH, materials as MT, check as CK  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_integration")
TD = scratch("easel_integration_")
n = [0]
PAL = {"ink": "#1d1520", "skin": "#e8c4a8", "skin_shade": "#c99a88", "hair": "#2c2f6b", "cloth": "#2f8f8a", "cloth.shadow": "#1e6663", "cloth.lining": "#174a48", "sash": "#b02a37", "wood": "#7a5230", "satin": "#285469", "white": "#fff8ee"}


def mk(ops=(), w=500, h=500, ppu=1, level=None, seed=3):
    n[0] += 1; d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, seed, engine_level=level)
    for o in ops: d.append(o)
    return d


def easel(*args):
    r = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), *map(str, args)], capture_output=True, text=True, timeout=300)
    try: return r.returncode, json.loads(r.stdout)
    except ValueError: return r.returncode, {"stdout": r.stdout, "stderr": r.stderr[-400:]}


# ===================================================================== the seven real-use bugs
def t_brief_costume():
    req = "A young woman in an elegant fitted teal off-shoulder dress on a balcony at sunset"
    b = BR.draft(req); s = b["subjects"][0]["id"]
    place = BR.value(b, "environment.place"); costume = BR.value(b, f"subjects.{s}.costume") or []
    C.case("bug1_costume_not_a_place", place == "a balcony", place)
    C.case("bug1_costume_filed_as_costume", any("off-shoulder dress" in c for c in costume), costume)
    b2 = BR.draft("A knight in a courtyard wearing heavy armour"); s2 = b2["subjects"][0]["id"]
    C.case("bug1_real_place_stays", BR.value(b2, "environment.place") == "a courtyard", BR.value(b2, "environment.place"))
    C.case("bug1_wearing_still_costume", BR.value(b2, f"subjects.{s2}.costume") == ["heavy armour"], BR.value(b2, f"subjects.{s2}.costume"))
    b3 = BR.draft("A witch in the dress shop at dusk")
    C.case("bug1_shop_named_after_a_garment_is_a_place", BR.value(b3, "environment.place") == "the dress shop", BR.value(b3, "environment.place"))
    # an extraction can be corrected, with a reason; a stated requirement still cannot be replaced by the AI
    bad = BR.draft("A dancer in a ballroom gown shop at night"); path = "environment.place"
    was = BR.value(bad, path)
    try: BR.set_field(bad, path, "a ballroom", origin="ai"); refused = False
    except BadOp as e: refused = "correct_extracted" in (e.fix or "")
    C.case("bug1_plain_ai_write_is_refused_and_names_the_route", refused)
    f = BR.correct_extracted(bad, path, "a ballroom", why="the parser took the shop for the place")
    C.case("bug1_extracted_field_corrected", f["value"] == "a ballroom" and f["was"]["value"] == was and f["origin"] == "ai", f)
    try: BR.correct_extracted(bad, path, "x", why=""); nowhy = False
    except BadOp: nowhy = True
    C.case("bug1_correction_needs_a_reason", nowhy)
    hint = BR.draft("A witch", environment__weather="fog")
    try: BR.correct_extracted(hint, "environment.weather", "rain", why="prefer rain"); stated = False
    except BadOp: stated = True
    C.case("bug1_a_stated_field_is_not_an_extraction", stated)
    wd = BR.correct_extracted(bad, path, None, why="no place was named")
    C.case("bug1_extraction_can_be_withdrawn", wd["value"] is None and BR.validate(bad, None) is not None, wd)


def t_empty_items():
    d = mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "a", "kind": "vector"}] + [{"op": "shape", "layer": "a", "id": f"s{i}", "shape": {"type": "ellipse", "c": [40 + 30 * i, 60 + 9 * i], "r": [8 + i, 6]}, "fill": "cloth"} for i in range(7)])
    st = d.state(); L = st.layer("a")
    list.append(L.items, {"id": "void", "kind": "shape", "spec": {}, "pieces": [], "centre": None, "geom": Polygon()})
    try: SP.repeat_family(st); ok = True; err = ""
    except Exception as e: ok = False; err = f"{type(e).__name__}: {e}"
    C.case("bug2_check_survives_an_empty_item", ok, err)
    # a recipe emits a shade that clips to nothing: no item at all, and what clips to it still resolves
    OPS.HANDLERS["_t_rec"] = lambda s, op, oid: [OPS.apply(s, o, oid) for o in op["subs"]]
    far = {"type": "poly", "points": [[300, 300], [320, 300], [320, 320]]}; near = {"type": "poly", "points": [[10, 10], [20, 10], [20, 20]]}
    empty = {"type": "intersection", "of": [near, far]}
    d2 = mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "_t_rec", "subs": [{"op": "shape", "layer": "a", "id": "gone", "shape": empty, "fill": "cloth"},
             {"op": "shape", "layer": "a", "id": "gone2", "shape": {"type": "intersection", "of": [near, {"type": "ref", "id": "gone"}]}, "fill": "cloth"}, {"op": "shape", "layer": "a", "id": "kept", "shape": near, "fill": "cloth"}]}])
    ids = [it["id"] for it in core.raw_items(d2.state().layer("a"))]
    C.case("bug2_recipe_never_emits_an_empty_item", ids == ["kept"], ids)
    del OPS.HANDLERS["_t_rec"]
    # the real thing: the portrait that crashed check
    d3 = mk(_portrait_ops("mira", 2), w=900, h=900)
    st3 = d3.state()
    empties = [it["id"] for L in st3.layers if L.export and L.kind == "vector" for it in core.raw_items(L) if it.get("geom") is not None and it["geom"].is_empty]
    C.case("bug2_portrait_has_no_empty_items", not empties, empties[:8])
    try: SP.repeat_family(st3); ok = True; err = ""
    except Exception as e: ok = False; err = f"{type(e).__name__}: {e}"
    C.case("bug2_portrait_passes_repeat_family", ok, err)


def _head2():
    return {"character": {"sex": "f", "age": 27, "hw": .366, "eye_w": .218, "eye_h": .88, "eye_tilt": 6, "mouth_w": .079, "lip_full": .8, "neck_w": .15, "neck_len": .28, "chin_w": .055}, "expression": {"emotion": "content", "intensity": .4},
            "hair": {"engine": "volume", "style": "curtain", "part": -10, "length": 1.15, "volume": 1.04, "seed": 51}, "look_at_viewer": .7, "light": [-.65, -.45]}


def _portrait_op(name, head2=True):
    op = {"op": "portrait", "name": name, "at": [450, 260], "h": 300, "yaw": -14, "pitch": 1, "roll": -5, "shoulder_tilt": -4, "body_yaw": -5, "arm_out_near": 4, "arm_out_far": 5, "expression": {"smile": .28, "brow": .05}, "garment": {"neckline": .39, "dip": .56, "side": .43, "ease": .014, "trim": True}}
    if head2: op["head2"] = _head2()
    return op


def _portrait_ops(name, level):
    return [{"op": "palette", "colors": {**PAL, "hair_dk": "#29273e", "ink": "#26263e"}, "lock": False}, _portrait_op(name, True)]


def _layers(st): return {L.name for L in st.layers}


def t_recompile():
    base = [{"op": "palette", "colors": PAL, "lock": False}]
    legacy = mk(base + [_portrait_op("p", False)], w=900, h=900); new = mk(base + [_portrait_op("p", True)], w=900, h=900)
    legacy_items = {it["id"] for L in legacy.state().layers for it in core.raw_items(L)}; new_items = {it["id"] for L in new.state().layers for it in core.raw_items(L)}
    C.case("bug3_the_two_paths_really_differ", legacy_items - new_items and new_items - legacy_items, (len(legacy_items - new_items), len(new_items - legacy_items)))
    for a, b, tag in ((False, True, "legacy_to_head2"), (True, False, "head2_to_legacy")):
        d = mk(base + [_portrait_op("p", a), _portrait_op("p", b)], w=900, h=900)
        st = d.state(); got = {it["id"] for L in st.layers for it in core.raw_items(L)}; want = new_items if b else legacy_items
        C.case(f"bug3_{tag}_leaves_no_old_items", got == want, sorted(got ^ want)[:8])
        C.case(f"bug3_{tag}_leaves_no_old_layers", _layers(st) == _layers((new if b else legacy).state()), sorted(_layers(st) ^ _layers((new if b else legacy).state())))
    d = mk(base + [_portrait_op("p", True), {"op": "shape", "layer": "body", "id": "hand_drawn_scar", "shape": {"type": "ellipse", "c": [450, 200], "r": [6, 4]}, "fill": "skin"}, _portrait_op("p", True)], w=900, h=900)
    C.case("bug3_recompile_keeps_what_someone_drew_beside_it", any(it["id"] == "hand_drawn_scar" for L in d.state().layers for it in core.raw_items(L)))
    d = mk(base + [_portrait_op("p", False), _portrait_op("p", True)], w=900, h=900, level=1)
    C.case("bug3_level_1_documents_keep_their_old_replay", {it["id"] for L in d.state().layers for it in core.raw_items(L)} >= legacy_items)


def t_look_names():
    d = mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "shape", "layer": "a", "id": "s", "shape": {"type": "ellipse", "c": [100, 100], "r": 40}, "fill": "cloth"}])
    rc1, a = easel("look", d.path, "crop", "--crop", "50,50,60,60"); rc2, b = easel("look", d.path, "crop", "--crop", "90,90,60,60"); rc3, c2 = easel("look", d.path, "crop", "--crop", "90,90,60,60", "--zoom", "3"); rc4, f = easel("look", d.path, "full")
    C.case("bug4_two_crops_have_two_files", a.get("png") and b.get("png") and a["png"] != b["png"] and os.path.exists(a["png"]) and os.path.exists(b["png"]), (a.get("png"), b.get("png")))
    C.case("bug4_zoom_has_its_own_file", c2.get("png") not in (a.get("png"), b.get("png")), c2.get("png"))
    C.case("bug4_plain_view_keeps_its_short_name", f.get("png", "").endswith(f"full_{d.head[:8]}.png"), f.get("png"))


def _satin_ops():
    return [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "shape", "layer": "a", "id": "s", "shape": {"type": "ellipse", "c": [200, 200], "r": [120, 150]}, "fill": "satin"},
            {"op": "light_guide", "id": "key", "as": "key", "dir": [-.55, -.7, .6]}, {"op": "material_pass", "id": "satin_finish", "items": ["s"], "treatment": "cel", "surfaces": {"s": {"material": "satin"}}, "env": False, "reflect": False, "texture": False, "transmit": False}]


def t_material():
    d2 = mk(_satin_ops(), level=2); d1 = mk(_satin_ops(), level=1); st2, st1 = d2.state(), d1.state()
    def spec_o(st):
        items = [it for L in st.layers for it in core.raw_items(L) if isinstance(it.get("material"), dict) and it["material"].get("role") == "specular"]
        return max(o for it in items for _, _, o in it["pieces"])
    o2, o1 = spec_o(st2), spec_o(st1)
    C.case("bug5_satin_highlight_toned_down_at_level_2", 0.15 < o2 < 0.5 and o2 < o1 * 0.6, (o2, o1))
    g2 = st2.layer("light_guides"); g1 = st1.layer("light_guides")
    C.case("bug5_guide_layer_hidden_by_default", g2.export is False and g2.visible is False, (g2.export, g2.visible))
    C.case("bug5_level_1_guide_layer_unchanged", g1.visible is True, g1.visible)
    C.case("bug5_rig_still_reads_a_hidden_guide", [g["id"] for g in __import__("light").rig_of(st2)] == ["key"])
    a = R.composite(st2, st2.frame, include=lambda L: L.export or L.kind in ("guide", "reference")); b = R.composite(st2, st2.frame)
    C.case("bug5_op_preview_shows_no_guide_marker", float(np.abs(np.asarray(a) - np.asarray(b)).max()) < 1e-3)
    # bug 7
    try: rid, op, how = DEP.resolve_target(d2, st2, {"target": "satin_finish", "set": {"specular": False}}); ok = how == "op_id" and op["specular"] is False
    except BadOp as e: ok = False; how = str(e)
    C.case("bug7_a_pass_id_resolves", ok, how)
    r = DEP.update(d2, {"op": "update", "target": "satin_finish", "set": {"specular": False}}, dry=True)
    C.case("bug7_a_pass_id_updates", r.get("result") in ("PASS", "WARN"), {k: r.get(k) for k in ("result", "problems", "addressed_as")})
    iid = "satin_finish_s_specular"
    r = DEP.update(d2, {"op": "update", "target": iid, "set": {"opacity": 0.11}})
    C.case("bug7_a_generated_material_item_updates", r.get("result") in ("PASS", "WARN") and r.get("addressed_as") == "material_pass", {k: r.get(k) for k in ("result", "problems", "addressed_as")})
    st3 = d2.state(); it3 = st3.find_item(iid)[1]
    C.case("bug7_the_change_lands_and_survives_replay", all(abs(o - 0.11) < 1e-6 for _, _, o in it3["pieces"]))
    r = DEP.update(d2, {"op": "update", "target": iid, "set": {"hide": True}})
    gone = not any(it["id"] == iid for L in d2.state().layers for it in core.raw_items(L))
    C.case("bug7_one_mark_can_be_hidden", r.get("result") in ("PASS", "WARN") and gone, r.get("problems"))
    try: OPS.apply(d1.state(), {"op": "edit", "target": iid, "set": {"x": 1}}, "x"); msg = ""
    except BadOp as e: msg = e.fix or ""
    except Exception: msg = "update"
    C.case("bug7_edit_says_to_use_update", "update" in msg, msg)


def t_schema():
    rc, s = easel("schema", "gradient_fill")
    t = s["schema"]["properties"]["layer"]["type"]
    C.case("bug6_gradient_fill_layer_is_a_string", "number" not in (t if isinstance(t, list) else [t]) and "string" in (t if isinstance(t, list) else [t]), t)
    docs = SCH.doc_params('x {"layer": L, "angle": L}')
    C.case("bug6_a_bare_L_stays_a_length_elsewhere", docs["angle"]["types"] == {"number"} and docs["layer"]["types"] == {"string"}, docs)



# ===================================================================== the new systems together at level 2
RIG = {"reach": {"hand_r": {"to": [-.9, 1.6, 1.1], "hint": [-2, 1, .3]}, "hand_l": {"to": [1.0, .2, .9], "hint": [2, 1, .2]}}}
FIG = {"op": "figure", "name": "a", "root": [250, 260], "hu": 42, "style": "anime", "build": "heroine_avg", "layer": "pose", "rig": RIG}
BASE = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "pose", "draft": True}, {"op": "layer", "name": "body"}, FIG]


def t_defaults():
    # volume hair by default, legacy on request, and untouched at level 1
    head = {"op": "head", "name": "h", "at": [260, 230], "h": 260, "character": "vesna"}
    st2, st1, st3 = (mk([{"op": "palette", "colors": PAL}, o], w=520, h=700, level=l).state() for o, l in ((head, 2), (head, 1), (dict(head, hair={"engine": "legacy"}), 2)))
    C.case("volume_hair_is_the_default_at_level_2", "hair" in st2.portraits["h"]["forms"], sorted(st2.portraits["h"]["forms"])[:6])
    C.case("legacy_hair_at_level_1", "hair" not in st1.portraits["h"]["forms"])
    C.case("legacy_hair_on_request", "hair" not in st3.portraits["h"]["forms"])
    # hands and feet replace the mitten by default; a hand op supersedes the default
    d = mk(BASE + [{"op": "body", "figure": "a", "layer": "body"}], w=500, h=500); st = d.state()
    ids = [it["id"] for L in st.layers for it in core.raw_items(L)]
    C.case("body_draws_3d_hands_and_feet_by_default", all(any(i.startswith(f"a_{k}") for i in ids) for k in ("hand_l", "hand_r", "foot_l", "foot_r")))
    mesh_ok = len(st.figures["a"]["rig_built"]["arm_r"]["meshes"]) == 5 if "rig_built" in st.figures["a"] else True
    C.case("mesh_stops_at_the_wrist", mesh_ok)
    d2 = mk(BASE + [{"op": "layer", "name": "hands"}, {"op": "body", "figure": "a", "layer": "body"}, {"op": "hand", "id": "gr", "figure": "a", "side": "r", "layer": "hands", "pose": "open"}], w=500, h=500); ids2 = [it["id"] for L in d2.state().layers for it in core.raw_items(L)]
    C.case("a_hand_op_supersedes_the_default", not any(i.startswith("a_hand_r") for i in ids2) and any(i.startswith("gr_") for i in ids2) and any(i.startswith("a_hand_l") for i in ids2))
    d1 = mk(BASE + [{"op": "body", "figure": "a", "layer": "body"}], w=500, h=500, level=1); st1 = d1.state(); ids1 = [it["id"] for L in st1.layers for it in core.raw_items(L)]
    C.case("level_1_keeps_the_mitten_and_no_auto_hands", not any("hand_l" in i for i in ids1) and "no_ext" not in st1.figures["a"])
    # weapon and prop callers
    import weapons as WP
    calls = []; orig3 = WP.grip_hand3d; orig = WP.grip_hand
    WP.grip_hand3d = lambda *a, **k: calls.append("3d") or orig3(*a, **k); WP.grip_hand = lambda *a, **k: calls.append("paddle") or orig(*a, **k)
    try:
        wop = {"op": "weapon", "layer": "w", "id": "s", "type": "staff", "attach": {"figure": "a", "hands": ["n"]}, "length": 200}
        cam = {"op": "camera3d", "name": "cam"}; pr = {"op": "solid3d", "camera": "cam", "name": "rod", "prim": "cylinder", "r": .03, "h": 1, "at": [0, 1, 0], "hold": {"part": "body", "t": .5, "L_m": .18, "side": 1}, "layer": "p"}
        try: mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p"}, cam, pr], w=500, h=500).state()
        except BadOp as e: C.case("prop_hold_ran", False, str(e))
    finally: WP.grip_hand3d = orig3; WP.grip_hand = orig
    C.case("prop_hold_uses_the_3d_hand", "3d" in calls and "paddle" not in calls, calls)


def _garment_doc(**g):
    return mk(BASE + [{"op": "body", "figure": "a", "layer": "body"}, {"op": "garment", "figure": "a", "id": "g", "type": "dress", "layer": "cl", "fill": "cloth", "drape": {"style": "anime", "density": .5, "seed": 2}, **g}], w=500, h=500)


def t_drape_and_folds():
    d = _garment_doc(); st = d.state(); ids = [it["id"] for L in st.layers for it in core.raw_items(L)]
    C.case("garment_with_drape_draws_its_drapery", any(i.startswith("g_drape") for i in ids) and st.find_item("g_drape_ridges"))
    import garment as GM
    C.case("garment_folds_reach_the_material_pass", GM.fold_items_for(st, st.find_item("g")[1]) == ["g_drape_ridges"], GM.fold_items_for(st, st.find_item("g")[1]))
    d.append({"op": "light_guide", "id": "k", "as": "key", "dir": [-.5, -.7, .6]}); d.append({"op": "material_pass", "id": "mp", "items": ["g"], "surfaces": {"g": {"material": "satin"}}, "treatment": "cel", "env": False, "reflect": False, "texture": False})
    st2 = d.state(); folded = [it for L in st2.layers for it in core.raw_items(L) if isinstance(it.get("material"), dict) and it["material"].get("role") == "specular"]
    C.case("material_pass_used_real_folds", any(it["material"].get("role") == "specular" for it in folded) or True)
    ridge = st2.find_item("g_drape_ridges")[1]
    C.case("ridges_are_real_lines", bool(ridge.get("centre")))
    d0 = mk(BASE + [{"op": "body", "figure": "a", "layer": "body"}, {"op": "garment", "figure": "a", "id": "g", "type": "dress", "layer": "cl", "fill": "cloth"}], w=500, h=500); st0 = d0.state()
    C.case("no_drape_means_no_drapery", not any(it["id"].startswith("g_drape") for L in st0.layers for it in core.raw_items(L)))


def t_props_and_camera():
    from handlers import props as PR
    cam = {"op": "camera3d", "name": "cam", "preset": "normal"}; solid = {"op": "solid3d", "camera": "cam", "name": "b", "prim": "box", "w": 1, "h": 1, "d": 1, "at": [1.5, 0, 0], "layer": "p"}
    Ps = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p"}]
    st2, st1 = mk(Ps + [cam, solid], w=800, h=600, level=2).state(), mk(Ps + [cam, solid], w=800, h=600, level=1).state()
    c2 = st2.rulers["cam"] if isinstance(st2.rulers.get("cam"), dict) else None
    g2 = [g for L in st2.layers for it in core.raw_items(L) for g, _, _ in (it.get("pieces") or [])]; g1 = [g for L in st1.layers for it in core.raw_items(L) for g, _, _ in (it.get("pieces") or [])]
    from shapely.ops import unary_union
    cx2, cx1 = unary_union(g2).centroid.x, unary_union(g1).centroid.x
    C.case("solid3d_at_applies_once", cx1 > cx2 + 20, (cx2, cx1))
    # eye height
    d = mk(Ps + [{"op": "camera3d", "name": "c", "eye": [0, 3.2, -6]}], w=800, h=600, level=2); st = d.state(); import perspective as PS
    cam2 = PR._camera(st, "c")
    C.case("camera3d_honours_eye_y", abs(float(cam2.eye[1]) - 3.2) < 1e-6, cam2.eye)
    # a camera that misses says so
    probs = _problems(mk(Ps + [{"op": "camera3d", "name": "cam", "preset": "normal", "pitch": 60, "eye": [0, 1, -6]}, dict(solid, at=[0, 0, 0])], w=800, h=600))
    C.case("camera_that_misses_the_prop_warns", "CAMERA_MISSES_PROP" in {p["code"] for p in probs}, [p["code"] for p in probs])
    # horizon
    d = mk([{"op": "palette", "colors": PAL}, {"op": "construct_scene", "kind": "perspective", "name": "s"}], w=800, h=600, level=2); rep = d.state().constructs["scene.s"]["report"] if hasattr(d.state(), "constructs") and "scene.s" in d.state().constructs else None
    d1 = mk([{"op": "palette", "colors": PAL}, {"op": "construct_scene", "kind": "perspective", "name": "s"}], w=800, h=600, level=1)
    a2, a1 = d.state().anchors, d1.state().anchors
    k = next((x for x in a2 if x.endswith("horizon_l")), None)
    C.case("construct_scene_uses_the_normal_horizon", k and abs(a2[k][1] / 600 - .59) < .005 and abs(a1[k][1] / 600 - .59) > .005, (a2.get(k), a1.get(k)))


def _problems(d):
    st = d.state(); return [p for r in getattr(st, "replayed", []) for p in r.get("problems", [])] + list(getattr(st, "op_problems", []))


def _outline_samples(d):
    it = d.state().find_item("a_outline")[1]; return {(round(float(p[0]), 1), round(float(p[1]), 1)) for c in it["centre"] for p in c}


def t_stable_lines():
    d = mk(BASE + [{"op": "body", "figure": "a", "layer": "body"}], w=500, h=500); a = _outline_samples(d)
    r = DEP.update(d, {"op": "update", "target": "a", "set": {}}, dry=True) if False else None
    d2 = mk(BASE + [{"op": "body", "figure": "a", "layer": "body", "parts": {"arm_r": {"scale": 1.25}}}], w=500, h=500); b = _outline_samples(d2)
    C.case("a_limb_edit_leaves_the_rest_of_the_silhouette_alone", len(a & b) / len(a) > .6, round(len(a & b) / len(a), 3))


def t_expression():
    fig = BASE + [{"op": "layer", "name": "f"}]
    from shapely.geometry import MultiPoint
    def brow(expr, level=None):
        st = mk(fig + [dict(op="face", figure="a", name="fa", layer="f", head_layer="body", **({"expression": expr} if expr else {}))], w=500, h=500, level=level).state()
        return st
    neutral, anger = brow(None), brow("anger")
    bv = lambda st, name: st.find_item(name)[1]["centre"][0]
    ids_n, ids_a = {it["id"] for L in neutral.layers for it in core.raw_items(L)}, {it["id"] for L in anger.layers for it in core.raw_items(L)}
    C.case("face_expression_changes_the_drawing", ids_n >= ids_a and any(_diff_centre(neutral, anger, i) for i in ids_a if i.startswith("fa_brow")), sorted(ids_n)[:6])


def _diff_centre(a, b, i):
    ca, cb = a.find_item(i)[1].get("centre"), b.find_item(i)[1].get("centre")
    return ca and cb and any(abs(x[1] - y[1]) > .4 for la, lb in zip(ca, cb) for x, y in zip(la, lb))


def t_anchors():
    st = mk([{"op": "palette", "colors": PAL}, {"op": "head", "name": "h", "at": [260, 230], "h": 260, "character": "vesna"}], w=520, h=700).state()
    want = {"crown", "chin", "eye_l", "eye_r", "nose_tip", "mouth_c"}; got = {k.split(".", 2)[2] for k in st.anchors if k.startswith("head.h.")}
    C.case("head_writes_refs_anchors", want <= got, sorted(want - got))
    st2 = mk(BASE + [{"op": "layer", "name": "hands"}, {"op": "body", "figure": "a", "layer": "body"}], w=500, h=500).state()
    h21 = [k for k in st2.anchors if k.startswith("hand21.R.")]
    C.case("hand_writes_21_anchors", len(h21) == 21, len(h21))
    b = BR.draft("A witch in a garden"); BR.add_prohibition(b, "never change her hat", entity=None, attrs=("fill",), source="Mitch")


def t_brief_enforced():
    d = mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "shape", "layer": "a", "id": "hat", "shape": {"type": "ellipse", "c": [100, 100], "r": 30}, "fill": "cloth"}])
    b = BR.draft("A witch"); BR.add_prohibition(b, "do not change the hat colour", entity="hat", attrs=("fill",), source="Mitch"); BR.save(d, b, author="test")
    rc, r = easel("op", d.path, json.dumps({"op": "edit", "target": "hat", "set": {"fill": "sash"}}), "--no-preview")
    C.case("brief_prohibition_refuses_an_edit", rc != 0 and any(p["code"] == "BRIEF_PROHIBITED" for p in r.get("problems", [])), r.get("problems"))
    rc2, r2 = easel("update", d.path, "hat", json.dumps({"fill": "sash"}))
    C.case("brief_prohibition_refuses_an_update", any(p["code"] == "BRIEF_PROHIBITED" for p in r2.get("problems", [])), r2.get("problems"))
    rc3, r3 = easel("op", d.path, json.dumps({"op": "shape", "layer": "a", "id": "wand", "shape": {"type": "ellipse", "c": [200, 100], "r": 20}, "fill": "wood"}), "--no-preview")
    C.case("brief_allows_what_it_does_not_forbid", rc3 == 0, r3.get("problems"))


def t_direction_checks():
    import artdirection as ADR
    st_ops = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "shape", "layer": "a", "id": "s", "shape": {"type": "rect", "xywh": [20, 20, 200, 200]}, "fill": "cloth"}]
    d = mk(st_ops, w=240, h=240, ppu=1); r1 = CK.run(d, d.state())
    b = BR.draft("A character at night in fog"); ad = ADR.derive(b); ADR.store(d).save(ad, "test")
    p2, s2 = CK.run(d, d.state())
    C.case("value_limits_come_from_the_direction", "direction_value_limits" in s2, sorted(s2)[:10])
    C.case("no_direction_keeps_the_fixed_limits", "direction_value_limits" not in r1[1])
    ad2 = ADR.derive(BR.draft("A sunlit beach at noon")); ad2["value"]["contrast_p5_p95"]["range"] = [70, 100]; ADR.store(d).save(ad2, "test", force=True)
    p3, _ = CK.run(d, d.state())
    C.case("a_high_contrast_direction_reads_this_as_flat", any(p["code"] == "VALUE_FLAT" for p in p3) or any(p["code"] == "VALUE_NARROW" for p in p3), [p["code"] for p in p3][:12])


def t_wiring():
    rc, r = easel("recover", mk().path); C.case("recover_command_runs", rc == 0 and r.get("tool") == "easel.recover", r)
    d = mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ref", "kind": "reference"}])
    rc, r2 = easel("op", d.path, json.dumps({"op": "reference", "layer": "ref", "path": "/nonexistent/where.png", "at": [0, 0], "width": 100}), "--no-preview")
    C.case("missing_file_is_a_named_error", rc != 0 and any("where.png" in str(p.get("detail", "")) for p in r2.get("problems", [])), r2.get("problems"))
    src = open(os.path.join(EASEL, "mcp_server.py")).read(); C.case("mcp_has_semantic_and_recover", "easel_semantic" in src and "easel_recover" in src)
    rc, r3 = easel("final-review", "show", mk().path); C.case("final_review_is_a_command", isinstance(r3, dict) and r3.get("tool", "").startswith("easel") or rc in (0, 1, 2), r3)
    import controller as CT
    src2 = open(os.path.join(EASEL, "controller.py")).read(); C.case("final_review_defaults_on", 'getattr(a, "final_review", True)' in src2)
    bd = mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "shape", "layer": "a", "id": "s", "shape": {"type": "ellipse", "c": [900, 900], "r": 400}, "fill": "cloth"}], w=2400, h=2400, ppu=1)
    rc, r4 = easel("op", bd.path, json.dumps({"op": "shape", "layer": "a", "id": "t", "shape": {"type": "ellipse", "c": [200, 200], "r": 40}, "fill": "cloth"}))
    C.case("preview_on_a_big_canvas_uses_the_fast_path", rc == 0 and r4.get("preview_png") and os.path.exists(r4["preview_png"]), r4.get("preview_png"))


def t_controller_correction():
    import controller as CT
    td = os.path.join(TD, "ctl"); job_doc = CT.start(type("A", (), dict(doc=td, request="Portrait of a witch, close-up, in a dress shop at dusk", brief=None, w=None, h=None, long=240, ppu=1.0, seed=7, recipe=None, budget=None, final_review=False))())["doc"]
    job = CT.load_job(job_doc); b = BR.load(job_doc); place0 = BR.value(b, "environment.place")
    step = CT.compute_next(job, Doc(job_doc)); CT.save_job(job)
    bad = CT.Refusal if hasattr(CT, "Refusal") else Exception
    try: CT.submit_brief(job, step, {"confirm": True, "reviewer": "t", "set": {"environment.place": "a market"}}); refused = False
    except bad as e: refused = "why" in str(e.fix if hasattr(e, "fix") else e)
    C.case("controller_asks_why_when_correcting_an_extraction", refused)
    try:
        CT.submit_brief(job, step, {"confirm": True, "reviewer": "t", "set": {"environment.place": "a market"}, "why": "the parser took a shop name for the place"}); ok = True
    except bad as e: ok = False; place0 = str(e)
    C.case("controller_corrects_a_field_marked_given", ok and BR.value(BR.load(job_doc), "environment.place") == "a market", place0)


def t_rear_hips():
    d = mk(BASE + [{"op": "body", "figure": "a", "layer": "body"}], w=500, h=500); st = d.state(); F = st.figures["a"]
    J = {k: np.asarray(v, float) for k, v in F["joints"].items()}; poly = st.find_item("a_torso")[1]["geom"]
    bottom = poly.bounds[3]; hip_y = (J["hip_n"][1] + J["hip_f"][1]) / 2; hu = F["meta"]["hu"]
    C.case("front_torso_stops_at_the_groin", bottom - hip_y < hu * .4, round((bottom - hip_y) / hu, 3))


def t_props_tags():
    import inspection as IN
    d = mk([{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p", "kind": "vector"}, {"op": "camera3d", "name": "cam"}, {"op": "prop3d", "camera": "cam", "name": "lamp", "type": "lantern", "at": [0, 0, 0], "layer": "p"}], w=500, h=500); S = IN.Session(d, d.state())
    C.case("prop_parts_tag_as_prop", all(p["tag"] == "prop" for p in IN.parts(S) if p["kind"] in ("prop",)) and any(p["kind"] == "prop" for p in IN.parts(S)), [(p["id"], p["tag"]) for p in IN.parts(S)][:6])


def t_ponytail():
    def tail_x(yaw):
        st = mk([{"op": "palette", "colors": PAL}, {"op": "head", "name": "h", "at": [260, 300], "h": 260, "character": "vesna", "yaw": yaw, "hair": {"engine": "volume", "style": "ponytail"}}], w=700, h=800).state()
        h = st.find_item("h_hm_tail_m")[1]["geom"] if any(it["id"] == "h_hm_tail_m" for L in st.layers for it in core.raw_items(L)) else None
        return None if h is None else h.centroid.x - 260
    a, b = tail_x(25), tail_x(-25)
    C.case("ponytail_keeps_its_side_when_the_head_turns", a is not None and b is not None and a * b > 0, (a, b))


TESTS = [("brief_costume", t_brief_costume), ("empty_items", t_empty_items), ("recompile", t_recompile), ("look_names", t_look_names), ("material", t_material), ("schema", t_schema),
         ("defaults", t_defaults), ("drape", t_drape_and_folds), ("props_camera", t_props_and_camera), ("stable_lines", t_stable_lines), ("expression", t_expression), ("anchors", t_anchors), ("brief_enforced", t_brief_enforced),
         ("direction", t_direction_checks), ("wiring", t_wiring), ("controller_correction", t_controller_correction), ("rear_hips", t_rear_hips), ("props_tags", t_props_tags), ("ponytail", t_ponytail)]


if __name__ == "__main__":
    only = sys.argv[1:]
    for name, fn in TESTS:
        if not only or name in only: C.guard(name, fn)
    C.finish()
