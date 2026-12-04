#!/usr/bin/env python3
"""Phase 3, the semantic scene model: annotating never changes pixels, entities/links/relations query correctly on a
portrait, on Kai's ops file and on a built scene; ids persist through amend, undo and branches; protected entities refuse
edits while authoring and warn in replay; plugin folders isolate failures; planted defects are caught."""
import hashlib, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, copy_engine, run_json, run_py, scratch  # noqa: E402
import core, ops as OPS, render as R, scene as SC  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_scene")
TD = scratch("easel_scene_")
n_docs = [0]
CLI = os.path.join(EASEL, "easel.py")


def mk(ops, w=200, h=200, ppu=2, seed=3):
    n_docs[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n_docs[0]}"), w, h, ppu, seed)
    for op in ops: d.append(op)
    return d


def chash(st): return hashlib.sha1(R.composite(st, None).tobytes()).hexdigest()[:16]


def refused(st, op, needle=""):
    try: OPS.apply(st, op, "probe")
    except BadOp as e: return needle in str(e) + e.fix, str(e)
    return False, "accepted"


def portrait(name="v", **kw): return dict({"op": "portrait", "name": name, "at": [300, 250], "h": 300, "yaw": 28, "pitch": 2, "roll": -3}, **kw)


BASE = [{"op": "palette", "colors": {"ink": "#1d1520", "brass": "#c8963c", "plum": "#7a3a6a", "moss": "#51800e"}},
        {"op": "weights", "outer": 5, "inner": 2.6},
        {"op": "layer", "name": "forms", "kind": "vector"},
        {"op": "shape", "layer": "forms", "id": "arm", "shape": {"type": "ellipse", "c": [80, 90], "r": [50, 22]}, "fill": "brass", "texture": {"kind": "speckle", "density": 0.3}},
        {"op": "shape", "layer": "forms", "shape": {"type": "ellipse", "c": [120, 120], "r": [24, 24]}, "fill": "plum", "texture": {"kind": "speckle", "density": 0.4}},
        {"op": "shape", "layer": "forms", "id": "sleeve", "shape": {"type": "ellipse", "c": [70, 90], "r": [30, 18]}, "fill": "moss"},
        {"op": "shape", "layer": "forms", "id": "arm_sh", "shape": {"type": "intersection", "of": [{"type": "ellipse", "c": [90, 100], "r": [40, 16]}, {"type": "ref", "id": "arm"}]}, "fill": "plum", "opacity": 0.6},
        {"op": "layer", "name": "ink", "kind": "vector"},
        {"op": "stroke", "layer": "ink", "gesture": {"g": "line", "from": [20, 160], "to": [180, 170]}, "brush": "dry", "weight": 3}]
ANNOTATION = {"entity": "hero", "role": "base", "owner": "arm", "depends": ["hero"], "cause": "test"}


def annotations_never_change_pixels():
    plain = mk(BASE); hp = chash(plain.state(keep=False))
    ann = mk([dict(op, **ANNOTATION) for op in BASE]); st = ann.state(keep=False)
    C.case("annotated_every_op_same_canvas", chash(st) == hp, (chash(st), hp))
    C.case("annotation_keys_not_in_item_spec", all(k not in it["spec"] for L in st.layers for it in L.items for k in ANNOTATION), "")
    C.case("no_id_items_keep_their_seeded_ids", [it["id"] for it in st.layer("forms").items] == [it["id"] for it in plain.state(keep=False).layer("forms").items])
    ents = mk([{"op": "entity", "id": "hero", "kind": "character"}] + BASE + [{"op": "link", "entity": "hero", "items": ["arm"], "role": "base"}, {"op": "relate", "a": "hero", "rel": "holds", "b": "hero"}])
    C.case("entity_link_relate_ops_add_no_pixels", chash(ents.state(keep=False)) == hp)
    labelled = mk([dict(op, label=f"l{i}") for i, op in enumerate(BASE)])
    C.case("label_still_excluded", chash(labelled.state(keep=False)) == hp)
    C.case("weights_handler_never_sees_annotations", st.weights.get("entity") is None and st.weights.get("cause") is None, st.weights)
    changed = [dict(op) for op in BASE]; changed[3] = dict(changed[3], fill="plum")
    C.case("content_change_does_change_canvas", chash(mk(changed).state(keep=False)) != hp)   # the hash can see a real change


def kai():
    path = os.path.join(EASEL, "examples", "kai", "kai_anime_v7.ops.jsonl")
    ops = [json.loads(l) for l in open(path) if l.strip() and not l.startswith("#")]
    wh = dict(w=400, h=460, ppu=2, seed=31)
    plain = mk(ops, **wh); hp = chash(plain.state(keep=False))
    decl = [{"op": "entity", "id": "kai", "kind": "character", "landmarks": "fig.kai", "protected": False},
            {"op": "entity", "id": "kai.arm_far", "kind": "body_part", "parent": "kai", "material": "skin"},
            {"op": "entity", "id": "kai.sleeve_far", "kind": "garment", "parent": "kai.arm_far", "material": "linen"},
            {"op": "entity", "id": "kai.boot_far", "kind": "garment", "parent": "kai"},
            {"op": "entity", "id": "kai.boot_far.cuff", "kind": "garment_part", "parent": "kai.boot_far"},
            {"op": "entity", "id": "kai.vest", "kind": "garment", "parent": "kai", "material": "wool"},
            {"op": "entity", "id": "staff", "kind": "prop"}]
    annotated = decl + [dict(o, cause="kai test") if o.get("op") not in ("shape",) else
                        dict(o, entity={"wrap_f": "kai.sleeve_far", "cuff_f": "kai.boot_far.cuff", "boot_f": "kai.boot_far", "vest": "kai.vest", "arm_f": "kai.arm_far"}.get(o.get("id"), "kai"), role="base") for o in ops] + \
        [{"op": "link", "entity": "kai.arm_far", "items": ["uarm_f", "farm_f"], "role": "base"},
         {"op": "relate", "a": "kai.sleeve_far", "rel": "covers", "b": "kai.arm_far"},
         {"op": "relate", "a": "kai", "rel": "holds", "b": "staff", "params": {"hand": "n"}}]
    d = mk(annotated, **wh); st = d.state(keep=False)
    C.case("kai_annotated_same_canvas", chash(st) == hp, (chash(st), hp))
    probs = [p for r in st.replayed for p in r["problems"] if p["code"].startswith("SCENE")]
    C.case("kai_no_scene_problems", not probs, probs[:3])
    C.case("kai_walk_arm_sleeve", SC.walk(st, "kai.arm_far", "kai.sleeve_far") == ["kai.arm_far", "kai.sleeve_far"] and SC.walk(st, "kai", "kai.boot_far", "kai.boot_far.cuff"))
    its = SC.items_of(st, "kai.boot_far.cuff")
    C.case("kai_links_reach_flats_and_source", {e["layer"] for e in its} >= {"boots", "flats"}, its[:3])
    C.case("kai_landmarks_by_anchor_prefix", "pelvis" in SC.landmarks(st, "kai") and len(SC.landmarks(st, "kai")) > 5, list(SC.landmarks(st, "kai"))[:5])
    C.case("kai_material_inherited", SC.material_of(st, "kai.sleeve_far") == "linen" and SC.material_of(st, "kai.arm_far") == "skin" and SC.material_of(st, "kai.boot_far.cuff") is None)
    C.case("kai_holds_staff", SC.relations(st, a="kai", rel="holds", b="staff")[0]["params"] == {"hand": "n"})
    C.case("kai_attachments", SC.attachments(st, "staff")[0]["other"] == "kai" and SC.attachments(st, "staff")[0]["dir"] == "in")
    ex = SC.explain(st, region="cuff_f")
    C.case("kai_explain_region_names_entity_and_op", any(s["entity"] == "kai.boot_far.cuff" and s["produced_by"]["kind"] in ("shape", "forms_to_flats") for s in ex["subject"]), ex.get("subject"))
    g = SC.geometry_of(st, "kai.vest")
    C.case("kai_entity_to_pixels", g is not None and (R.geom_mask(g, st) > .5).sum() > 500, None if g is None else g.area)
    ch = d.chain(); tgt = next(r for r in ch if r["op"].get("id") == "cuff_f")
    d.rewrite(tgt["id"], dict(tgt["op"], fill="vest")); st2 = d.state(keep=False)
    C.case("kai_id_survives_amend", SC.entity_of(st2, "cuff_f")[0]["entity"] == "kai.boot_far.cuff" and chash(st2) != hp)
    last = d.head; d.append({"op": "undo", "target": last}); st3 = d.state(keep=False)
    C.case("kai_undo_removes_only_that_op", not SC.relations(st3, a="kai", rel="holds") and "kai.boot_far.cuff" in st3.entities)
    d.append({"op": "redo", "target": last})
    d.refs["branches"]["alt"] = d.head; d.refs["head"] = "alt"; d.save_refs()
    d.append({"op": "entity", "id": "kai.vest", "material": "leather"}); sa = d.state(keep=False)
    d.refs["head"] = "main"; d.save_refs(); sm = d.state(keep=False)
    C.case("kai_branch_switch_keeps_ids", SC.material_of(sa, "kai.vest") == "leather" and SC.material_of(sm, "kai.vest") == "wool" and SC.relations(sm, a="kai", rel="holds"))
    rc, out, r = run_json(CLI, "scene", d.path, "--query", "parts", "--entity", "kai")
    C.case("cli_scene_query", rc == 0 and "kai.boot_far.cuff" in out["answer"], (rc, r.stderr[-200:], str(out)[:200]))
    rc, out, r = run_json(CLI, "explain", d.path, "--item", "cuff_f")
    C.case("cli_explain_item", rc == 0 and any(i["entity"] == "kai.boot_far.cuff" for i in out["items"]), (rc, str(out)[:300]))


def portraits():
    d = mk([portrait("h")], w=600, h=700); ha = chash(d.state(keep=False))
    saved = OPS.HANDLERS.pop("entity")
    try:
        d2 = mk([portrait("h")], w=600, h=700); st_un = d2.state(keep=False)
        C.case("portrait_annotated_same_canvas_as_unannotated", chash(st_un) == ha and not st_un.links, (chash(st_un), ha, len(st_un.links)))
    finally: OPS.HANDLERS["entity"] = saved
    for name, kw in (("a", dict(yaw=28)), ("b", dict(yaw=-60, hair={"tuck": "far"})), ("c", dict(yaw=0, hair={"tuck": "none"})), ("d", dict(yaw=60, pitch=-8, roll=6, garment={"neckline": .3, "dip": .9}))):
        d = mk([portrait(name, **kw)], w=600, h=700); st = d.state(keep=False)
        items = [it["id"] for L in st.layers for it in L.items]
        un = [i for i in items if not st.links.get(i)]
        badent = [i for i in items if st.links.get(i) and st.links[i][0]["entity"] == name]
        C.case(f"portrait_{name}_every_item_linked", not un and len(items) > 150, un[:5])
        C.case(f"portrait_{name}_nothing_unclassified", not badent, badent[:5])
        shades = [i for i in items if st.links[i][0]["role"] in SC.SHADE_ROLES]
        C.case(f"portrait_{name}_shades_report_owner", shades and all(SC.owner_of(st, i)["item"] for i in shades), [i for i in shades if not SC.owner_of(st, i)["item"]][:3])
        ck = next(t["scene_integrity"] for _k, _m, t in OPS.load_plugins("checks", "CHECKS") if "scene_integrity" in t)(st, {})[0]
        C.case(f"portrait_{name}_scene_check_clean", not ck, [(p["code"], p["where"], p["detail"][:60]) for p in ck[:3]])
        e = SC.explain(st, at=[300, 250])
        C.case(f"portrait_{name}_explain_point", e["top"] is not None and e["top"]["produced_by"]["kind"] == "portrait" and e["top"]["entity"], e["top"])
        C.case(f"portrait_{name}_trees_named_after_it", set(SC.parts(st, name)) and all(x.startswith(name + ".") for x in SC.parts(st, name)))
    d = mk([portrait("x", at=[150, 200], h=220), portrait("y", at=[450, 200], h=200, yaw=-20)], w=620, h=620); st = d.state(keep=False)
    C.case("two_portraits_two_trees", SC.walk(st, "x.head", "x.face", "x.eye_r", "x.iris_r") and SC.walk(st, "y.head", "y.face", "y.iris_r") and not set(SC.parts(st, "x")) & set(SC.parts(st, "y")))
    C.case("portrait_arm_shadow_knows_its_arm", SC.owner_of(st, "x_arm_near_shade") == {"item": "x_arm_near", "entity": "x.arm_near", "role": "shade"}, SC.owner_of(st, "x_arm_near_shade"))
    C.case("portrait_neckline_follows_torso", SC.relations(st, a="x.dress.neckline", rel="follows") and SC.relations(st, a="x.dress.neckline", rel="follows")[0]["b"] == "x.torso")
    C.case("portrait_hair_mass_kinds", SC.parts(st, "x.hair", "hair_mass") and st.entities["x.dress"]["kind"] == "garment", SC.parts(st, "x.hair"))
    C.case("portrait_material_inherited_to_iris", SC.material_of(st, "x.iris_l") == "eye" and SC.material_of(st, "x.neck") == "skin")
    C.case("portrait_landmarks", "eye_l" in SC.landmarks(st, "x.head") and "sternal_notch" in SC.landmarks(st, "x.torso"))
    oc = SC.occluders(st, "x.face")
    C.case("portrait_occluders_name_hair", any(r["entity"] and r["entity"].startswith("x.hair") for r in oc["occluders"]) and 0.2 < oc["visible_share"] < 1, oc)
    n0 = [(e["item"]) for e in SC.items_of(st, "x.arm_near", SC.SHADE_ROLES)]
    C.case("portrait_shades_of_arm", n0 and all(i.startswith("x_arm_near_shade") for i in n0), n0[:3])
    cast = SC.entity_of(st, "x_bang_cast")[0]
    C.case("portrait_cast_shadow_records_caster", cast["role"] == "cast", cast)
    expl = SC.explain(st, item="x_bang_cast")["items"][0]["produced_by"]
    C.case("portrait_explain_records_depends_and_via", expl["via"] == "shape" and "x.hair.fringe" in expl["depends"] and expl["sub_index"] is not None, expl)


SCENE_OPS = [{"op": "entity", "id": "kid", "kind": "character", "material": "skin"}, {"op": "entity", "id": "kid.arm", "kind": "body_part", "parent": "kid"}, {"op": "entity", "id": "kid.sleeve", "kind": "garment", "parent": "kid.arm", "material": "wool"},
             {"op": "entity", "id": "bob", "kind": "character"}, {"op": "entity", "id": "bob.coat", "kind": "garment", "parent": "bob"}, {"op": "entity", "id": "cup", "kind": "prop"}, {"op": "entity", "id": "chair", "kind": "prop", "protected": True}]


def built_scene():
    ops = BASE + SCENE_OPS + [{"op": "link", "entity": "kid.arm", "items": ["arm"], "role": "base"}, {"op": "link", "entity": "kid.sleeve", "items": ["sleeve"], "role": "base"},
                              {"op": "link", "entity": "kid.arm", "items": "arm_sh", "role": "shade", "owner": "arm"},
                              {"op": "relate", "a": "kid.sleeve", "rel": "covers", "b": "kid.arm"}, {"op": "relate", "a": "kid", "rel": "supported_by", "b": "chair"}, {"op": "relate", "a": "kid", "rel": "holds", "b": "cup"},
                              {"op": "layer", "name": "props", "kind": "vector"}, {"op": "shape", "layer": "props", "id": "chair_seat", "shape": {"type": "ellipse", "c": [100, 170], "r": [40, 8]}, "fill": "brass", "entity": "chair", "role": "base"},
                              {"op": "stroke", "layer": "props", "id": "cup_line", "gesture": {"g": "line", "from": [120, 120], "to": [140, 110]}, "weight": 2, "entity": "cup", "role": "line"}]
    d = mk(ops); st = d.state(keep=False)
    C.case("one_tree_holds_characters_garment_prop", {"kid", "bob", "cup", "chair"} == {n["id"] for n in SC.tree(st)} and [c["id"] for c in SC.tree(st, "bob")["children"]] == ["bob.coat"])
    C.case("relations_figure_prop_chair", {("holds", "cup"), ("supported_by", "chair")} == {(a["rel"], a["other"]) for a in SC.attachments(st, "kid")}, SC.attachments(st, "kid"))
    C.case("coverage_relation_query", SC.relations(st, a="kid.sleeve", rel="covers")[0]["b"] == "kid.arm")
    C.case("items_deep_includes_parts", {"arm", "sleeve", "arm_sh"} == {e["item"] for e in SC.items_of(st, "kid.arm")} and {e["item"] for e in SC.items_of(st, "kid.arm", deep=False)} == {"arm", "arm_sh"})
    C.case("material_on_entity_and_inherited", SC.material_of(st, "kid.sleeve") == "wool" and SC.material_of(st, "kid.arm") == "skin")
    ex = SC.explain(st, at=[62, 82])
    C.case("explain_translucent_shade_leaves_form_visible", [(h["item"], h["visible"]) for h in SC.explain(st, at=[70, 95])["hits"]][:3] == [("arm_sh", True), ("sleeve", True), ("arm", False)])
    C.case("explain_top_is_the_mark_on_top", ex["top"]["item"] == "sleeve" and ex["top"]["entity"] == "kid.sleeve", ex["top"])
    C.case("explain_lists_what_is_under_it", [h["item"] for h in ex["hits"]][:2] == ["sleeve", "arm"] and ex["hits"][1]["visible"] is False, [(h["item"], h["visible"]) for h in ex["hits"]])
    rid = ex["top"]["produced_by"]["op"]
    C.case("explain_names_the_real_log_op", d.records[rid]["op"].get("id") == "sleeve", rid)
    box = SC.explain(st, box=[58, 77, 12, 6])
    C.case("explain_box_visible_area", box["hits"][0]["item"] == "sleeve" and box["hits"][0]["visible_area"] > 60 and all(h["visible_area"] < 1 for h in box["hits"] if h["item"] == "arm"), [(h["item"], h.get("visible_area")) for h in box["hits"]])
    byop = SC.explain(st, op=rid)
    C.case("explain_op_lists_products", [i["item"] for i in byop["items"]] == ["sleeve"], byop)
    out = SC.explain(st, region={"poly": [[58, 77], [70, 77], [70, 83], [58, 83]]})
    C.case("explain_arbitrary_region", out["top"]["item"] == "sleeve")

    # provenance follows later edits; an untouched item stays clean
    st2 = d.state(keep=False)
    OPS.apply(st2, {"op": "edit", "target": "sleeve", "set": {"fill": "plum"}}, "editop1")
    p = SC.explain(st2, item="sleeve")["items"][0]["produced_by"]
    C.case("edit_recorded_on_item", p["op"] == rid and p["changed"] == [{"op": "editop1", "kind": "edit"}], p)
    C.case("edit_keeps_entity_link", SC.entity_of(st2, "sleeve")[0]["entity"] == "kid.sleeve")
    OPS.apply(st2, {"op": "transform", "target": "arm", "translate": [3, 0]}, "xfop")
    C.case("transform_in_place_recorded", SC.explain(st2, item="arm")["items"][0]["produced_by"]["changed"][-1]["op"] == "xfop")
    C.case("other_item_unmarked", SC.explain(st2, item="arm_sh")["items"][0]["produced_by"]["changed"] == [])
    OPS.apply(st2, {"op": "transform", "layer": "ink", "translate": [1, 0]}, "xflayer")
    lay = SC.explain(st2, item=st2.layer("ink").items[0]["id"])["items"][0]["produced_by"]
    C.case("layer_wide_op_is_possibly_changed", [x["op"] for x in lay.get("possibly_changed_by", [])] == ["xflayer"], lay)
    OPS.apply(st2, {"op": "delete", "target": "cup_line"}, "delop")
    C.case("deleted_item_recorded_on_op", "cup_line" in st2.scene_state["ops"]["delop"]["gone"], st2.scene_state["ops"]["delop"])
    C.case("deleted_item_is_a_dangling_link_not_a_crash", any(l["item"] == "cup_line" for l in SC.dangling_links(st2)))

    # raster attribution
    d3 = mk(BASE[:1] + [{"op": "layer", "name": "p", "kind": "raster"}, {"op": "paint", "layer": "p", "brush": "round", "color": "brass", "size": 30, "gesture": {"g": "line", "from": [40, 40], "to": [160, 40]}, "entity": "wall", "role": "paint", "label": "wash"}])
    st3 = d3.state(keep=False); ex = SC.explain(st3, at=[100, 40]); h = next(x for x in ex["hits"] if x.get("raster"))
    C.case("raster_attributed_to_layer_ops", h["attribution"] == "layer" and h["produced_by"][0]["kind"] == "paint" and h["produced_by"][0]["entity"] == "wall", h)
    C.case("raster_outside_paint_not_reported", not [x for x in SC.explain(st3, at=[100, 180])["hits"] if x.get("raster")])
    C.case("stub_entity_warned_not_fatal", st3.entities["wall"]["stub"] is True, st3.entities["wall"])

    # masks and hidden layers
    d4 = mk(BASE + [{"op": "layer", "name": "forms", "visible": False}]); st4 = d4.state(keep=False)
    C.case("hidden_layer_ignored_by_default", not [h for h in SC.explain(st4, at=[70, 90])["hits"] if h.get("layer") == "forms"])
    C.case("hidden_layer_visible_on_request", [h for h in SC.explain(st4, at=[70, 90], include_hidden=True)["hits"] if h.get("layer") == "forms"])


def persistent_ids():
    ops = BASE + SCENE_OPS + [{"op": "link", "entity": "kid.arm", "items": ["arm"], "role": "base"}]
    d = mk(ops); st = d.state()
    head = d.head; ch = d.chain()
    C.case("entity_survives_snapshot_resume", "kid.arm" in d.state().entities and "kid.arm" in st.entities)
    # amend an earlier drawing op: the entity tree and the link come back on the rewritten history
    tgt = next(r["id"] for r in ch if r["op"].get("id") == "arm")
    d.rewrite(tgt, dict(ch[[r["id"] for r in ch].index(tgt)]["op"], fill="moss"))
    st2 = d.state()
    C.case("id_survives_amend", SC.entity_of(st2, "arm")[0]["entity"] == "kid.arm" and SC.walk(st2, "kid", "kid.arm", "kid.sleeve"))
    C.case("amend_really_changed_item", st2.find_item("arm")[1]["color"] == "moss")
    last = d.head
    d.append({"op": "undo", "target": last}); st3 = d.state()
    C.case("undo_of_link_removes_it_only", not st3.links.get("arm") and "kid.arm" in st3.entities, st3.links.get("arm"))
    d.append({"op": "redo", "target": last})
    C.case("redo_restores_link", SC.entity_of(d.state(), "arm")[0]["entity"] == "kid.arm")
    tip = d.head
    d.refs["branches"]["alt"] = tip; d.refs["head"] = "alt"; d.save_refs()
    d.append({"op": "entity", "id": "kid.arm", "name": "renamed", "material": "fur"})
    sa = d.state()
    d.refs["head"] = "main"; d.save_refs(); sm = d.state()
    C.case("branch_keeps_its_own_entity", sa.entities["kid.arm"]["name"] == "renamed" and sm.entities["kid.arm"]["name"] == "kid.arm", (sa.entities["kid.arm"]["name"], sm.entities["kid.arm"]["name"]))
    C.case("fresh_replay_agrees_with_cache", sorted(sm.entities) == sorted(d.state(keep=False).entities))


def protected():
    ops = BASE + SCENE_OPS + [{"op": "entity", "id": "chair.seat", "kind": "prop", "parent": "chair"},
                              {"op": "link", "entity": "chair", "items": ["sleeve"], "role": "base"}, {"op": "link", "entity": "chair.seat", "items": ["arm_sh"], "role": "shade", "owner": "arm"}]
    d = mk(ops); st = d.state(keep=False)
    ok, why = refused(st, {"op": "edit", "target": "sleeve", "set": {"fill": "plum"}}, "chair"); C.case("protected_edit_refused_with_entity_named", ok, why)
    ok, why = refused(st, {"op": "delete", "target": "arm_sh"}, "chair"); C.case("protection_inherited_by_parts", ok, why)
    ok, why = refused(st, {"op": "transform", "layer": "forms", "translate": [1, 1]}, "chair"); C.case("layer_wide_edit_refused", ok, why)
    ok, why = refused(st, {"op": "move_items", "targets": ["sleeve"], "to": "ink"}, "chair"); C.case("targets_list_refused", ok, why)
    try: OPS.apply(st, {"op": "edit", "target": "arm", "set": {"fill": "plum"}}, "ok"); C.case("unprotected_item_still_editable", True)
    except BadOp as e: C.case("unprotected_item_still_editable", False, e)
    OPS.apply(st, {"op": "entity", "id": "chair", "protected": False}, "unlock")
    try: OPS.apply(st, {"op": "edit", "target": "sleeve", "set": {"fill": "plum"}}, "ok2"); C.case("unprotect_allows_edit", True)
    except BadOp as e: C.case("unprotect_allows_edit", False, e)
    OPS.apply(st, {"op": "entity", "id": "chair.seat", "protected": True}, "lock_part")
    ok, why = refused(st, {"op": "delete", "target": "arm_sh"}, "chair.seat"); C.case("part_can_be_protected_alone", ok, why)
    d.append({"op": "edit", "target": "sleeve", "set": {"fill": "plum"}})
    st2 = d.state(keep=False)
    pr = [p for r in st2.replayed for p in r["problems"] if p["code"] == "PROTECTED_EDIT"]
    C.case("replay_warns_and_keeps_replaying", len(pr) == 1 and "chair" in pr[0]["detail"] and st2.find_item("sleeve")[1]["color"] == "plum", pr)


def planted_defects():
    st = mk(BASE + SCENE_OPS).state(keep=False)
    for name, op, needle in (("relation_typo_refused", {"op": "relate", "a": "kid", "rel": "atached_to", "b": "chair"}, "unknown relation"),
                             ("unknown_parent_refused", {"op": "entity", "id": "x", "parent": "nope"}, "nope"), ("parent_cycle_refused", {"op": "entity", "id": "kid", "parent": "kid.sleeve"}, "cycle"),
                             ("link_unknown_item_refused", {"op": "link", "entity": "kid", "items": ["zzz"]}, "zzz"), ("link_unknown_entity_refused", {"op": "link", "entity": "zzz", "items": ["arm"]}, "zzz"),
                             ("relate_unknown_entity_refused", {"op": "relate", "a": "kid", "rel": "holds", "b": "zzz"}, "zzz"), ("entity_needs_id", {"op": "entity", "kind": "prop"}, "id")):
        ok, why = refused(st, op, needle); C.case(name, ok, why)
    C.case("query_unknown_entity_is_bad_input", refused_q(lambda: SC.parts(st, "nope"), "nope"))
    d = mk(BASE + [{"op": "entity", "id": "kid", "kind": "character"}, {"op": "link", "entity": "kid", "items": ["sleeve"], "role": "base"}, {"op": "relate", "a": "kid", "rel": "holds", "b": "kid"}])
    sl_op = next(r["id"] for r in d.chain() if r["op"].get("id") == "sleeve")
    d.rewrite(sl_op, drop=True); st2 = d.state(keep=False)
    pr = [p["code"] for r in st2.replayed for p in r["problems"]]
    C.case("stale_link_after_drop_warns_in_replay", "SCENE_UNKNOWN_ITEM" in pr and not st2.links.get("sleeve"), pr)
    good = BASE + SCENE_OPS + [{"op": "link", "entity": "kid.arm", "items": ["arm"], "role": "base"}, {"op": "link", "entity": "kid.arm", "items": ["arm_sh"], "role": "shade", "owner": "arm"}]
    plugin = next(t["scene_integrity"] for _k, _m, t in OPS.load_plugins("checks", "CHECKS") if "scene_integrity" in t)
    C.case("clean_shade_passes", not [p for p in plugin(mk(good).state(keep=False), {})[0] if p["code"] == "SCENE_SHADE_ESCAPE"])
    bad = [dict(op) for op in good]
    bad[6] = {"op": "shape", "layer": "forms", "id": "arm_sh", "shape": {"type": "ellipse", "c": [160, 30], "r": [20, 20]}, "fill": "plum"}
    pr = plugin(mk(bad).state(keep=False), {})[0]
    C.case("planted_shade_escape_found", any(p["code"] == "SCENE_SHADE_ESCAPE" and p["where"] == "arm_sh" for p in pr), pr[:2])
    d4 = mk(good + [{"op": "delete", "target": "arm"}]); pr = plugin(d4.state(keep=False), {})[0]
    C.case("planted_dangling_link_found", any(p["code"] == "SCENE_DANGLING_LINK" for p in pr), pr[:2])
    d5 = mk(BASE[:3] + [dict(BASE[3], entity="ghost_entity", role="base")]); st5 = d5.state(keep=False); pr = plugin(st5, {})[0]
    C.case("undeclared_entity_stub_warned", st5.entities["ghost_entity"]["stub"] and any(p["code"] == "SCENE_STUB_ENTITY" for p in pr), pr[:2])


def refused_q(fn, needle):
    try: fn()
    except BadOp as e: return needle in str(e)
    return False


DRIVER = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
import ops as OPS, core
from core import Doc
d = Doc.create(os.path.join(sys.argv[2], "t"), 120, 120, 2, 3)
sts = {"entity_ok": False}
st = d.state()
ops = [{"op": "palette", "colors": {"ink": "#111111", "brass": "#c8963c"}}, {"op": "layer", "name": "ink", "kind": "vector"},
       {"op": "stroke", "layer": "ink", "id": "s", "gesture": {"g": "line", "from": [1, 1], "to": [90, 80]}, "entity": "e", "role": "line"}]
for i, op in enumerate(ops): OPS.apply(st, op, "o%d" % i)
sts["stroke_ok"] = bool(st.layer("ink").items)
try:
    OPS.apply(st, {"op": "entity", "id": "k", "kind": "prop"}, "e1"); sts["entity_ok"] = True
except core.BadOp as e: sts["entity_error"] = str(e)
if len(sys.argv) > 3:
    try: OPS.apply(st, json.loads(sys.argv[3]), "p1"); sts["plant_op_ok"] = True; sts["plant_info"] = st.op_info
    except core.BadOp as e: sts["plant_op_error"] = str(e)
sts["load_errors"] = OPS.LOAD_ERRORS
sts["doc"] = OPS.op_docs()[-400:]
sts["n_problems"] = [p["code"] for p in st.op_problems]
print(json.dumps(sts))
"""


def plugins():
    C.case("scene_ops_loaded_from_plugin_folder", {"entity", "link", "relate"} <= set(OPS.HANDLERS) and not OPS.LOAD_ERRORS, OPS.LOAD_ERRORS)
    C.case("op_docs_include_plugin_docs", "attached_to" in OPS.op_docs())
    C.case("engine_version_covers_plugin_files", any("handlers/scene_ops.py" in f for f in core.engine_files()) and any("checks/scene_integrity.py" in f for f in core.engine_files()) and "scene.py" in core.engine_files())
    root = os.path.join(TD, "pl"); os.makedirs(root); engine = copy_engine(root)
    os.symlink(os.path.join(os.path.dirname(EASEL), "anim"), os.path.join(os.path.dirname(engine), "anim"))   # pen's critique imports anim/vector
    drv = os.path.join(root, "driver.py"); open(drv, "w").write(DRIVER)
    def drive(*extra):
        w = os.path.join(root, f"w{os.urandom(3).hex()}"); os.makedirs(w)
        r = run_py(drv, engine, w, *extra); return json.loads(r.stdout), r
    clean, r = drive()
    C.case("baseline_copy_runs", clean.get("stroke_ok") and clean.get("entity_ok") and not clean.get("load_errors"), (clean, r.stderr[-200:]))
    plant = os.path.join(engine, "handlers", "zz_broken.py")
    open(plant, "w").write("def (:\n")
    res, r = drive()
    C.case("broken_handler_costs_only_itself", res["stroke_ok"] and res["entity_ok"] and any("handlers/zz_broken" in k for k in res["load_errors"]), (res, r.stderr[-300:]))
    C.case("broken_handler_reported_in_op_docs", "zz_broken" in res["doc"], res["doc"][-200:])
    os.remove(plant)
    open(plant, "w").write('from core import BadOp\ndef h_zap(st, op, oid): st.op_info["zapped"] = op.get("x")\nHANDLERS = {"zap": h_zap}\nOP_DOC = "ZAPDOC"\n')
    res, r = drive('{"op": "zap", "x": 7}')
    C.case("new_op_added_without_editing_ops_py", res.get("plant_op_ok") and res["plant_info"] == {"zapped": 7} and "ZAPDOC" in res["doc"], (res, r.stderr[-300:]))
    os.remove(plant)
    open(plant, "w").write('HANDLERS = {"stroke": lambda st, op, oid: None}\n')
    res, r = drive()
    C.case("plugin_cannot_replace_a_core_op", res["stroke_ok"] and any("already defined" in v for v in res["load_errors"].values()), res)
    os.remove(plant)
    sc = os.path.join(engine, "scene.py"); keep = open(sc).read()
    open(sc, "w").write("def (:\n")
    res, r = drive()
    C.case("broken_scene_module_does_not_stop_drawing", res["stroke_ok"] and "scene" in res["load_errors"] and "entity_error" in res, (res, r.stderr[-300:]))
    open(sc, "w").write(keep)
    pt = os.path.join(engine, "portrait.py"); keep = open(pt).read()
    open(pt, "w").write("def (:\n")
    res, r = drive()
    C.case("broken_portrait_does_not_stop_drawing", res["stroke_ok"] and "portrait" in res["load_errors"], (res, r.stderr[-300:]))
    w = os.path.join(root, "w_ck"); os.makedirs(w)
    doc = os.path.join(w, "ck")
    ball = os.path.join(w, "ball.jsonl")
    with open(ball, "w") as f:
        for op in BASE[:1] + BASE[7:]: f.write(json.dumps(dict(op, entity="ball", role="line")) + "\n")
    run_py(os.path.join(engine, "easel.py"), "new", doc, "--w", "120", "--h", "120")
    run_py(os.path.join(engine, "easel.py"), "batch", doc, ball, "--no-preview")
    r = run_py(os.path.join(engine, "easel.py"), "check", doc); out = json.loads(r.stdout)
    C.case("check_survives_broken_portrait", out.get("tool") == "easel.check" and any(p["code"] == "CHECK_SKIPPED" for p in out["problems"]), (r.returncode, str(out)[:300]))
    open(pt, "w").write(keep)
    ck = os.path.join(engine, "checks", "zz_broken.py"); open(ck, "w").write("def (:\n")
    r = run_py(os.path.join(engine, "easel.py"), "check", doc); out = json.loads(r.stdout)
    C.case("broken_check_plugin_reported", any(p["code"] == "CHECK_PLUGIN_ERROR" and "zz_broken" in p["where"] for p in out["problems"]), str(out["problems"])[:300])
    open(ck, "w").write('def f(st, ctx): raise RuntimeError("boom")\nCHECKS = {"boom": f}\n')
    r = run_py(os.path.join(engine, "easel.py"), "check", doc); out = json.loads(r.stdout)
    C.case("crashing_check_plugin_reported_others_run", any(p["code"] == "CHECK_PLUGIN_ERROR" and "boom" in p["detail"] for p in out["problems"]) and "value" in out.get("stats", {}), str(out["problems"])[:300])
    open(ck, "w").write('def f(st, ctx): return [dict(code="ZZ_PLANTED", where="w", detail="d", fix="f", severity="WARN")], {"zz": 1}\nCHECKS = {"zz": f}\n')
    r = run_py(os.path.join(engine, "easel.py"), "check", doc); out = json.loads(r.stdout)
    C.case("new_check_added_without_editing_check_py", any(p["code"] == "ZZ_PLANTED" for p in out["problems"]) and out["stats"].get("zz") == 1, str(out["problems"])[:300])


for fn in (annotations_never_change_pixels, kai, portraits, built_scene, persistent_ids, protected, planted_defects, plugins): C.guard(fn.__name__, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
