#!/usr/bin/env python3
"""Phase 5: observed dependencies, propagating `update`, dry runs, atomic batches, cycles and broken references.
Planted defects use throwaway documents; the portrait and Kai cases run the real recipes."""
import hashlib, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, run_json, scratch  # noqa: E402
import core, depend  # noqa: E402
from core import BadOp, Doc  # noqa: E402
import numpy as np  # noqa: E402
import render as R  # noqa: E402

C = Cases("easel.test_depend")
TD = scratch("easel_depend_")
CLI = os.path.join(EASEL, "easel.py")
PAL = {"op": "palette", "colors": {"ink": "#1d1520", "skin": "#e3b48c", "red": "#b03a2e", "blue": "#2e5ab0", "same_a": "#55aa66", "same_b": "#55aa66"}}
BASE = [PAL, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "layer", "name": "b", "kind": "vector"}, {"op": "layer", "name": "c", "kind": "vector"},
        {"op": "shape", "layer": "a", "id": "arm", "shape": {"type": "ellipse", "c": [60, 60], "r": 30}, "fill": "skin", "line": "outer"},
        {"op": "shape", "layer": "b", "id": "arm_shade", "owner": "arm", "depends": ["arm"], "shape": {"type": "intersection", "of": [{"type": "ref", "id": "arm"}, {"type": "rect", "xywh": [0, 60, 200, 100]}]}, "fill": "red", "line": None},
        {"op": "shape", "layer": "c", "id": "other", "shape": {"type": "rect", "xywh": [130, 130, 40, 40]}, "fill": "blue"},
        {"op": "note", "text": "done"}]
MOVE = {"shape": {"type": "ellipse", "c": [110, 70], "r": 36}}
n = [0]


def mk(ops=BASE, w=200, h=200, **kw):
    n[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, 2, 3, **kw)
    for o in ops: d.append(o)
    return d


def bytes_of(d): return open(d.p("log.jsonl"), "rb").read(), open(d.p("refs.json"), "rb").read()
def geom(st, iid): return st.find_item(iid)[1].get("geom")
def chash(st): return hashlib.sha1(np.round(R.composite(st) * 255).astype(np.uint8).tobytes()).hexdigest()[:16]


def update(d, target, setp, **kw): return depend.update(d, dict({"op": "update", "target": target, "set": setp}, **kw.get("spec", {})), dry=kw.get("dry", False), out_png=kw.get("png"))


# ---------------------------------------------------------------------------- the original defect
def propagation():
    d = mk()
    st0 = d.state(); b0 = geom(st0, "arm_shade").bounds
    r = update(d, "arm", MOVE)
    st1 = d.state(); b1 = geom(st1, "arm_shade").bounds
    C.case("ref_dependent_follows_after_update", r["result"] == "PASS" and b1 != b0 and abs(b1[2] - 146) < 1, (b0, b1))
    C.case("unrelated_item_unchanged", depend.item_hash(st0.find_item("other")[1]) == depend.item_hash(st1.find_item("other")[1]))
    C.case("impact_names_the_dependent", set(r["impact"]["items_changed"]) >= {"arm", "arm_shade"} and "other" not in r["impact"]["items_changed"], r["impact"]["items_changed"])
    C.case("affected_ops_listed", [a.get("item") for a in r["affected_ops"]] == ["arm", "arm_shade"], r["affected_ops"])
    C.case("unaffected_drawing_op_carried_over", r["replay"]["carried_over"] >= 1 and r["replay"]["verified"].startswith("full replay matched"), r["replay"])
    C.case("backup_branch_kept", r["backup_branch"] in d.refs["branches"], r["backup_branch"])
    C.case("log_replays_identically_after_update", chash(Doc(d.path).state(keep=False)) == chash(st1))
    # edit keeps its old, no-propagate behaviour
    d2 = mk(); st = d2.state(); b0 = geom(st, "arm_shade").bounds
    d2.append({"op": "edit", "target": "arm", "set": {"shape": {"type": "ellipse", "c": [110, 70], "r": 36}}}); st2 = d2.state()
    C.case("edit_still_does_not_propagate", geom(st2, "arm_shade").bounds == b0 and geom(st2, "arm").bounds != geom(st, "arm").bounds)
    # amend stays the coarse path and still works
    d3 = mk(); i = d3.chain()[4]["id"]
    bk, _ = d3.rewrite(i, dict(d3.records[i]["op"], **MOVE)); C.case("amend_path_still_rewrites", geom(d3.state(), "arm_shade").bounds != geom(mk().state(), "arm_shade").bounds, bk)


def observation():
    d = mk(); st = d.state(); ch = d.chain()
    rw = {r["op"].get("id") or r["op"].get("name") or r["op"]["op"]: depend.res_of(st, r["id"]) for r in ch}
    C.case("shape_read_recorded_through_ref", "item:arm" in rw["arm_shade"][0], sorted(rw["arm_shade"][0])[:8])
    C.case("shape_write_recorded", "item:arm_shade" in rw["arm_shade"][1])
    C.case("palette_name_read_recorded", "pal:red" in rw["arm_shade"][0])
    C.case("write_found_without_handler_help", "item:arm" in rw["arm"][1] and "content:a" in rw["arm"][1])
    d = mk(BASE[:-1] + [{"op": "transform", "target": "arm", "translate": [5, 0]}, {"op": "anchor", "name": "pivot", "at": [10, 10]},
                         {"op": "stroke", "layer": "c", "id": "st", "gesture": {"g": "line", "from": "@pivot", "to": [50, 50]}}])
    st = d.state(); ch = d.chain()
    C.case("transform_is_a_write_of_its_target", "item:arm" in depend.res_of(st, ch[7]["id"])[1])
    C.case("anchor_read_named", "anchor:pivot" in depend.res_of(st, ch[9]["id"])[0], sorted(depend.res_of(st, ch[9]["id"])[0]))


def partial_equals_full():
    docs = {"chain": (BASE + [{"op": "transform", "target": "arm_shade", "translate": [3, 0]}, {"op": "layer", "name": "r", "kind": "raster"},
                              {"op": "paint", "layer": "r", "gesture": {"g": "line", "from": [10, 10], "to": [190, 190]}, "brush": "round", "color": "blue", "size": 6},
                              {"op": "shape", "layer": "c", "id": "more", "shape": {"type": "ellipse", "c": [30, 150], "r": 12}, "fill": "red"}])}
    for name, ops in docs.items():
        d = mk(ops); r = update(d, "arm", MOVE)
        C.case(f"partial_matches_full_{name}", r["result"] == "PASS" and r["replay"]["verified"] == "full replay matched" and not any(p["code"] == "DEP_PARTIAL_DIVERGED" for p in r["problems"]), r)
    d = mk(docs["chain"]); st0 = d.state(); r = update(d, "arm", MOVE); st1 = d.state()
    i0 = {it["id"]: it for L in st0.layers for it in L.items}; i1 = {it["id"]: it for L in st1.layers for it in L.items}
    C.case("in_place_transform_replays_on_new_base", abs(geom(st1, "arm_shade").bounds[0] - (geom(st1, "arm").bounds[0] + 3)) < 1.5, (geom(st1, "arm_shade").bounds, geom(st1, "arm").bounds))
    C.case("raster_layer_survives_propagation", st1.layer("r").px is not None and st0.layer("r").px is not None and np.array_equal(st1.layer("r").px, st0.layer("r").px))
    # regression (lantern_process_v1): an item written twice, with a whole-layer reader between the writes, must not be grafted at its final value
    ops = [PAL, {"op": "layer", "name": "ink", "kind": "vector"},
           {"op": "stroke", "layer": "ink", "id": "ring", "gesture": {"g": "ellipse", "c": [100, 100], "r": [60, 60]}, "weight": 2},
           {"op": "stroke", "layer": "ink", "id": "bar", "gesture": {"g": "line", "from": [30, 100], "to": [170, 100]}, "weight": 2},
           {"op": "flats", "layer": "flats", "lineart": ["ink"], "seeds": [[100, 70, "skin", "top"], [100, 130, "red", "bottom"]], "below": "ink"},
           {"op": "edit", "target": "bar", "set": {"gesture": {"g": "line", "from": [30, 60], "to": [170, 60]}}}]
    d = mk(ops); r = update(d, "ring", {"gesture": {"g": "ellipse", "c": [100, 100], "r": [64, 64]}})
    C.case("twice_written_item_under_a_layer_reader", r["result"] == "PASS" and r["replay"]["verified"] == "full replay matched" and not any(p["code"] == "DEP_PARTIAL_DIVERGED" for p in r["problems"]), r.get("replay"))
    # a later op changing layer membership
    d = mk(BASE + [{"op": "layer_delete", "name": "c"}]); r = update(d, "arm", MOVE)
    C.case("layer_delete_in_window", r["result"] == "PASS" and d.state().layer("c", required=False) is None, r["problems"])


def undo_in_window():
    d = mk(BASE + [{"op": "shape", "layer": "c", "id": "x", "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"}])
    ch = d.chain(); d.append({"op": "undo", "target": ch[6]["id"]})
    r = update(d, "arm", MOVE); st = d.state()
    C.case("undone_op_stays_undone", r["result"] == "PASS" and st.layer("c").items and "other" not in [it["id"] for it in st.layer("c").items], r["problems"])
    C.case("undo_reaching_before_target_replays_right", r["replay"]["verified"] == "full replay matched", r["replay"])


def dry_runs():
    edits = [("arm", MOVE, BASE),
             ("other", {"fill": "red"}, BASE),
             ("arm_shade", {"opacity": 0.5}, BASE)]
    for k, (tgt, setp, ops) in enumerate(edits):
        d = mk(ops); before = bytes_of(d); h0 = chash(d.state())
        dry = update(d, tgt, setp, dry=True, png=os.path.join(TD, f"dry{k}.png"))
        C.case(f"dry_run_{k}_changes_nothing", bytes_of(d) == before and d.head == Doc(d.path).head and dry.get("doc_changed") is False and chash(Doc(d.path).state()) == h0, dry.get("problems"))
        real = update(d, tgt, setp, png=os.path.join(TD, f"real{k}.png"))
        from PIL import Image
        a = np.array(Image.open(os.path.join(TD, f"dry{k}.png"))); b = np.array(Image.open(os.path.join(TD, f"real{k}.png")))
        C.case(f"dry_run_{k}_predicts_the_real_mask", np.array_equal(a, b) and sorted(dry["impact"]["items_changed"]) == sorted(real["impact"]["items_changed"]) and dry["impact"]["pixels"] == real["impact"]["pixels"],
               (dry["impact"]["pixels"], real["impact"]["pixels"]))
    d = mk(); before = bytes_of(d)
    p = depend.preview(d, [{"op": "shape", "layer": "c", "id": "new", "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"}])
    C.case("preview_of_plain_op_reports_addition", p["result"] == "PASS" and p["impact"]["items_added"] == ["new"] and bytes_of(d) == before, p)
    p = depend.preview(d, [{"op": "stroke", "layer": "nope", "id": "z", "gesture": {"g": "line", "from": [1, 1], "to": [2, 2]}}])
    C.case("preview_of_bad_op_fails_cleanly", p["result"] == "FAIL" and bytes_of(d) == before, p["problems"][:1])


def atomic():
    d = mk(); before = bytes_of(d); h0 = chash(d.state())
    ops = [{"op": "shape", "layer": "c", "id": "x1", "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"},
           {"op": "shape", "layer": "c", "id": "x2", "shape": {"type": "rect", "xywh": [25, 5, 10, 10]}, "fill": "red"},
           {"op": "stroke", "layer": "nope", "gesture": {"g": "line", "from": [1, 1], "to": [2, 2]}}]
    f = os.path.join(TD, "bad.jsonl"); open(f, "w").write("\n".join(json.dumps(o) for o in ops))
    rc, j, _ = run_json(CLI, "batch", d.path, f, "--no-preview")
    C.case("failed_batch_changes_nothing", rc == 2 and j["committed"] == [] and bytes_of(Doc(d.path)) == before and chash(Doc(d.path).state()) == h0, j)
    ok = [dict(ops[0]), dict(ops[1])]
    open(f, "w").write("\n".join(json.dumps(o) for o in ok)); rc, j, _ = run_json(CLI, "batch", d.path, f, "--no-preview")
    C.case("good_batch_applies_everything", rc == 0 and len(j["ops"]) == 2 and Doc(d.path).state().find_item("x2"), j["ops"])
    d = mk(); before = bytes_of(d)
    bad = [{"op": "shape", "layer": "c", "id": "x1", "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"}, {"op": "update", "target": "arm", "set": {"id": "arm2"}}]
    f2 = os.path.join(TD, "bad2.jsonl"); open(f2, "w").write("\n".join(json.dumps(o) for o in bad))
    rc, j, _ = run_json(CLI, "batch", d.path, f2, "--no-preview")
    C.case("failed_update_in_batch_rolls_back_the_batch", rc == 1 and bytes_of(Doc(d.path)) == before, j["problems"][:1])
    good = [{"op": "update", "target": "arm", "set": MOVE}, {"op": "shape", "layer": "c", "id": "after", "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"}]
    open(f2, "w").write("\n".join(json.dumps(o) for o in good)); rc, j, _ = run_json(CLI, "batch", d.path, f2, "--no-preview")
    st = Doc(d.path).state()
    C.case("update_then_op_in_one_batch", rc == 0 and st.find_item("after") and geom(st, "arm_shade").bounds[2] > 140, j["ops"])
    d = mk(); before = bytes_of(d); h0 = chash(d.state())
    rc, j, _ = run_json(CLI, "amend", d.path, d.chain()[4]["id"], json.dumps({"op": "shape", "layer": "gone", "id": "arm", "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"}))
    C.case("failed_amend_changes_nothing", rc == 2 and bytes_of(Doc(d.path)) == before and chash(Doc(d.path).state()) == h0, j["problems"][:1])


def failures():
    d = mk(); before = bytes_of(d)
    r = update(d, "arm", {"id": "arm_renamed"})
    C.case("broken_ref_reported_with_path", r["result"] == "FAIL" and r["problems"][0]["code"] == "DEP_BROKEN_REF" and len(r["problems"][0]["path"]) >= 2 and "arm_shade" in r["problems"][0]["detail"], r["problems"][0])
    C.case("failed_update_changes_nothing", bytes_of(d) == before and r["doc_changed"] is False, r["problems"][0]["code"])
    r = update(d, "arm_shade", {"opacity": 0.5, "shape": {"type": "ref", "id": "not_there"}})
    C.case("unknown_ref_reported", r["result"] == "FAIL" and r["problems"][0]["code"] == "DEP_BROKEN_REF", r["problems"][0])
    d = mk(); before = bytes_of(d)
    r = update(d, "arm", {"shape": {"type": "ref", "id": "arm_shade"}})
    C.case("planted_cycle_detected_with_path", r["result"] == "FAIL" and r["problems"][0]["code"] == "DEP_CYCLE" and r["problems"][0]["path"][0] == r["problems"][0]["path"][-1] and len(r["problems"][0]["path"]) >= 3 and bytes_of(d) == before, r["problems"][0])
    d = mk(BASE + [{"op": "shape", "layer": "c", "id": "later", "shape": {"type": "rect", "xywh": [10, 10, 5, 5]}, "fill": "red"}])
    r = update(d, "arm", {"shape": {"type": "ref", "id": "later"}})
    C.case("forward_ref_without_cycle_named", r["result"] == "FAIL" and r["problems"][0]["code"] == "DEP_FORWARD_REF", r["problems"][0])
    for bad_target, setp, code in [("nope", {"fill": "red"}, "no item"), ("arm", {}, "set"), ("arm", None, "set")]:
        try: update(d, bad_target, setp); C.case(f"bad_args_refused_{code}", False, "accepted")
        except BadOp as e: C.case(f"bad_args_refused_{code}", code in str(e), str(e))
    d = mk(); r = update(d, "arm", {"shape": BASE[4]["shape"]})
    C.case("identical_set_is_a_no_op", r["result"] == "PASS" and r.get("doc_changed") is False and "nothing" in r["next_actions"][0], r)
    d = mk(); d.append({"op": "undo", "target": d.chain()[6]["id"]})
    r2 = None
    try: r2 = update(d, d.chain()[6]["id"], {"fill": "red"})
    except BadOp as e: C.case("undone_target_refused", "undone" in str(e), str(e))
    if r2 is not None: C.case("undone_target_refused", False, r2)
    d = mk([{"op": "entity", "id": "hero", "kind": "character", "protected": True}, PAL, {"op": "layer", "name": "a", "kind": "vector"},
            {"op": "shape", "layer": "a", "id": "p", "entity": "hero", "shape": {"type": "rect", "xywh": [5, 5, 40, 40]}, "fill": "red"}])
    b0 = bytes_of(d); r = update(d, "p", {"fill": "blue"})
    C.case("protected_entity_refused", r["result"] == "FAIL" and r["problems"][0]["code"] == "PROTECTED_EDIT" and bytes_of(d) == b0, r["problems"][0])
    r = update(d, "p", {"fill": "blue"}, spec={"force": True}); C.case("force_overrides_protection", r["result"] == "PASS" and d.state().find_item("p")[1]["pieces"][0][1] != "#b03a2e", r)


def graphs():
    d = mk([PAL, {"op": "layer", "name": "a", "kind": "vector"},
            {"op": "shape", "layer": "a", "id": "p", "depends": ["q"], "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"},
            {"op": "shape", "layer": "a", "id": "q", "depends": ["r"], "shape": {"type": "rect", "xywh": [25, 5, 10, 10]}, "fill": "red"},
            {"op": "shape", "layer": "a", "id": "r", "depends": ["p"], "shape": {"type": "rect", "xywh": [45, 5, 10, 10]}, "fill": "red"}])
    probs = depend.graph_report(d.state())
    cyc = [p for p in probs if p["code"] == "DEP_CYCLE"]
    C.case("declared_cycle_reported_with_path", cyc and cyc[0]["path"][0] == cyc[0]["path"][-1] and len(cyc[0]["path"]) == 4, probs)
    d = mk([PAL, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "shape", "layer": "a", "id": "p", "depends": ["missing_thing"], "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "red"}])
    probs = depend.graph_report(d.state())
    C.case("broken_declared_ref_reported_with_path", any(p["code"] == "DEP_BROKEN_REF" and p["path"] == ["p", "missing_thing"] for p in probs), probs)
    C.case("clean_doc_no_graph_problems", not depend.graph_report(mk().state()))
    # relation cycle between entities
    d = mk([{"op": "entity", "id": "a"}, {"op": "entity", "id": "b"}, {"op": "relate", "a": "a", "rel": "attached_to", "b": "b"}, {"op": "relate", "a": "b", "rel": "attached_to", "b": "a"}])
    probs = depend.graph_report(d.state()); C.case("relation_cycle_found", any(p["code"] == "DEP_CYCLE" for p in probs), probs)
    C.case("find_cycle_on_a_dag_is_none", depend.find_cycle({"a": ["b"], "b": ["c"]}) is None)


def palette_links():
    ops = [PAL, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "layer", "name": "r", "kind": "raster"},
           {"op": "shape", "layer": "a", "id": "one", "shape": {"type": "rect", "xywh": [5, 5, 30, 30]}, "fill": "same_a", "line": None},
           {"op": "shape", "layer": "a", "id": "two", "shape": {"type": "rect", "xywh": [45, 5, 30, 30]}, "fill": "same_b", "line": None},
           {"op": "paint", "layer": "r", "gesture": {"g": "line", "from": [10, 60], "to": [150, 60]}, "brush": "round", "color": "same_a", "size": 8},
           {"op": "paint", "layer": "r", "gesture": {"g": "line", "from": [10, 90], "to": [150, 90]}, "brush": "round", "color": "same_b", "size": 8}]
    d = mk(ops); st0 = d.state()
    pid = d.chain()[0]["id"]
    r = update(d, pid, {"colors": {"same_a": "#aa3355"}})
    st1 = d.state()
    c = lambda st, i: st.find_item(i)[1]["pieces"][0][1]
    px = lambda st, y: st.layer("r").px[int(y * st.ppu), int(80 * st.ppu)][:3]
    C.case("palette_update_recolours_linked_item", r["result"] == "PASS" and c(st1, "one") != c(st0, "one"), r["problems"])
    C.case("palette_update_does_not_cross_link_a_shared_hex", c(st1, "two") == c(st0, "two"), (c(st0, "two"), c(st1, "two")))
    C.case("palette_update_repaints_raster_stroke", not np.allclose(px(st1, 60), px(st0, 60)), (px(st0, 60).tolist(), px(st1, 60).tolist()))
    C.case("palette_update_leaves_other_raster_stroke", np.allclose(px(st1, 90), px(st0, 90)), (px(st0, 90).tolist(), px(st1, 90).tolist()))
    # a second palette op later in the log: its own remap still runs
    d = mk(ops + [{"op": "palette", "colors": {"red": "#993322"}}])
    r = update(d, d.chain()[0]["id"], {"colors": {"same_a": "#aa3355"}}); C.case("palette_update_with_later_palette_op", r["result"] == "PASS" and r["replay"]["verified"] == "full replay matched", r["replay"])


def light_and_stable_ids():
    ops = [PAL, {"op": "light", "dir": [-0.6, -0.8]}, {"op": "layer", "name": "ink", "kind": "vector"},
           {"op": "stroke", "layer": "ink", "id": "ball", "gesture": {"g": "ellipse", "c": [100, 100], "r": [60, 60]}, "weight": 2},
           {"op": "flats", "layer": "flats", "lineart": ["ink"], "seeds": [[100, 100, "skin", "ball"]], "below": "ink"},
           {"op": "shade", "source": "flats", "levels": [0.35]}]
    d = mk(ops); st0 = d.state(); ch = d.chain(); hit = None
    for r_ in ch:
        if r_["op"]["op"] == "light": hit = r_["id"]
    ids0 = sorted(it["id"] for L in st0.layers for it in L.items)
    r = update(d, hit, {"dir": [0.8, 0.6]}); st1 = d.state()
    C.case("moving_a_light_updates_shading", r["result"] == "PASS" and "shade" in [a["op"] for a in r["affected_ops"]], r["affected_ops"])
    ch_items = set(r["impact"]["items_changed"]); ink = {it["id"] for it in st0.layer("ink").items}
    C.case("moving_a_light_leaves_the_line_art", not (ch_items & ink), ch_items)
    C.case("stable_ids_survive_revision", sorted(it["id"] for L in st1.layers for it in L.items) == ids0, ids0[:5])
    # the id sweep: several ordinary shape revisions, the ids never move
    d = mk(); ids0 = sorted(it["id"] for L in d.state().layers for it in L.items)
    ok = True
    for rr in (20, 24, 28, 33):
        r = update(d, "arm", {"shape": {"type": "ellipse", "c": [60, 60], "r": rr}})
        ok = ok and r["result"] == "PASS" and sorted(it["id"] for L in d.state().layers for it in L.items) == ids0
    C.case("ids_stable_across_a_parameter_sweep", ok)


def portrait_recipe():
    from portrait import check as pcheck
    d = mk([{"op": "portrait", "name": "v", "at": [300, 250], "h": 300, "yaw": 28, "pitch": 2, "roll": -3}], w=600, h=700)
    st0 = d.state(); pid = d.chain()[0]["id"]
    dry = update(d, pid, {"garment": {"neckline": 0.42, "dip": 0.8}}, dry=True); r = update(d, pid, {"garment": {"neckline": 0.42, "dip": 0.8}})
    st1 = d.state()
    C.case("portrait_neckline_update_ok", r["result"] == "PASS" and r["replay"]["verified"] == "full replay matched" and not r["problems"], r["problems"])
    C.case("portrait_neckline_changes_trim_and_shade", {"v_dress_trim", "v_dress", "v_dress_shade"} <= set(r["impact"]["items_changed"]), r["impact"]["items_changed"][:10])
    C.case("portrait_neckline_impact_stays_on_the_dress", not any(i.startswith(("v_face", "v_iris", "v_lock", "v_eye")) for i in r["impact"]["items_changed"]), r["impact"]["items_changed"])
    C.case("portrait_dry_run_matches", sorted(dry["impact"]["items_changed"]) == sorted(r["impact"]["items_changed"]) and dry["impact"]["pixels"] == r["impact"]["pixels"])
    C.case("portrait_edit_entities_named", "v.dress" in r["impact"]["entities"], r["impact"]["entities"])
    C.case("portrait_relationship_checks_clean_after_edit", not [p for p in depend.verify_relationships(st0, st1)], [])
    C.case("portrait_dress_shade_clipped_to_dress", geom(st1, "v_dress_shade") is None or geom(st1, "v_dress_shade").difference(geom(st1, "v_dress").buffer(0.8)).area < 1.0)
    pc = [p for p in pcheck(st1)[0] if p["severity"] == "FAIL"]; C.case("portrait_own_checks_pass_after_edit", not pc, pc[:3])
    # move one item a recipe drew, through an override: only what depends on it follows
    d = mk([{"op": "portrait", "name": "v", "at": [300, 250], "h": 300, "yaw": 28, "pitch": 2, "roll": -3}], w=600, h=700); st0 = d.state()
    old = st0.find_item("v_arm_near")[1]["spec"]["shape"]
    widen = {"shape": {"type": "offset", "of": old, "d": 3.0}}
    r = update(d, "v_arm_near", widen); st1 = d.state()
    C.case("override_warns_about_its_limit", r["result"] == "WARN" and any(p["code"] == "DEP_OVERRIDE_PARTIAL" for p in r["problems"]), r["problems"])
    C.case("override_addresses_recipe_item", r.get("addressed_as") == "override" and geom(st1, "v_arm_near").area > geom(st0, "v_arm_near").area, r["problems"])
    C.case("override_shade_follows_owner", geom(st1, "v_arm_near_shade") is None or geom(st1, "v_arm_near_shade").difference(geom(st1, "v_arm_near").buffer(0.8)).area < 1.0, r["impact"]["items_changed"][:12])
    C.case("override_leaves_the_far_arm", depend.item_hash(st1.find_item("v_arm_far")[1]) == depend.item_hash(st0.find_item("v_arm_far")[1]))
    C.case("override_does_not_reseed_the_recipe", not (set(r["impact"]["items_changed"]) - {"v_arm_near"}) or all(i.startswith("v_arm_near") or i.startswith("v_armpit") or "dress" in i or i.startswith(("v_body_line", "v_shoulder")) for i in r["impact"]["items_changed"]), r["impact"]["items_changed"][:15])


def hair_and_texture():
    d = mk([{"op": "portrait", "name": "v", "at": [300, 250], "h": 300, "yaw": 28, "pitch": 2, "roll": -3}], w=600, h=700); st0 = d.state()
    r = update(d, d.chain()[0]["id"], {"hair": {"volume": 1.25}}); st1 = d.state()
    ic = {it["id"] for L in st1.layers for it in L.items if any(x["id"] == it["id"] and depend.item_hash(x) != depend.item_hash(it) for x in st0.layer(L.name).items)}   # the report caps its list at 40
    C.case("hair_mass_update_moves_highlights_and_divisions", r["result"] == "PASS" and {"v_hair_cap", "v_cap_ring"} <= ic and any(i.startswith("v_lock_") for i in ic), sorted(ic)[:12])
    C.case("hair_update_leaves_the_dress", "v_dress" not in ic, sorted(ic)[:12])
    ops = [PAL, {"op": "layer", "name": "ink", "kind": "vector"},
           {"op": "stroke", "layer": "ink", "id": "ball", "gesture": {"g": "ellipse", "c": [70, 70], "r": [40, 40]}, "weight": 2},
           {"op": "flats", "layer": "flats", "lineart": ["ink"], "seeds": [[70, 70, "skin", "ball"]], "below": "ink"},
           {"op": "shade", "source": "flats", "levels": [0.35]},
           {"op": "texture", "layer": "grain", "kind": "wood", "source": "flats", "id": "grain"}]
    d = mk(ops); st0 = d.state()
    r = update(d, "ball", {"gesture": {"g": "ellipse", "c": [84, 84], "r": [50, 50]}}); st1 = d.state()
    if r["result"] != "PASS": C.case("reshape_regenerates_flats_shade_texture", False, r["problems"][:2]); return
    ic = set(r["impact"]["items_changed"]) | set(r["impact"]["items_added"])
    C.case("reshape_regenerates_flats_shade_texture", r["result"] == "PASS" and "grain" in ic and len(ic) >= 3 and r["replay"]["verified"] == "full replay matched", (sorted(ic), r["problems"][:2]))
    tex = st1.find_item("grain")[1]; from shapely.ops import unary_union
    region = unary_union([it["geom"] for it in st1.layer("flats").items if it.get("geom") is not None])
    C.case("texture_has_no_stale_pieces_outside_new_form", unary_union([p[0] for p in tex["pieces"]]).difference(region.buffer(1.0)).area < 1.0, tex["id"])


def kai_and_cli():
    path = os.path.join(EASEL, "examples", "kai", "kai_anime_v7.ops.jsonl")
    ops = [json.loads(l) for l in open(path) if l.strip() and not l.startswith("#")]
    d = mk(ops, w=400, h=460); st0 = d.state()
    dry = update(d, "uarm_n", {"scale": 1.4}, dry=True); r = update(d, "uarm_n", {"scale": 1.4}); st1 = d.state()
    C.case("kai_arm_width_update_ok", r["result"] == "PASS" and r["replay"]["verified"] == "full replay matched", r["problems"][:2])
    ic = set(r["impact"]["items_changed"])
    C.case("kai_arm_contour_and_flats_follow", "arm_n" in ic and len(ic) >= 4, sorted(ic)[:14])
    C.case("kai_dry_run_predicts", sorted(dry["impact"]["items_changed"]) == sorted(r["impact"]["items_changed"]) and dry["impact"]["pixels"] == r["impact"]["pixels"], (dry["impact"]["pixels"], r["impact"]["pixels"]))
    C.case("kai_unrelated_hair_unchanged", depend.item_hash(st0.find_item("hair_back")[1]) == depend.item_hash(st1.find_item("hair_back")[1]) if any(it["id"] == "hair_back" for L in st0.layers for it in L.items) else True)
    d = mk(ops, w=400, h=460); st0 = d.state(); r = update(d, "farm_n", {"scale": 1.3}); st1 = d.state()
    C.case("kai_forearm_update_moves_the_cuff", r["result"] == "PASS" and depend.item_hash(st0.find_item("wrap_n")[1]) != depend.item_hash(st1.find_item("wrap_n")[1]), r["problems"][:2])
    d = mk(); rc, j, _ = run_json(CLI, "update", d.path, "arm", json.dumps(MOVE), "--dry-run"); C.case("cli_update_dry_run", rc == 0 and j["result"] == "PASS" and j["doc_changed"] is False and bytes_of(Doc(d.path)) == bytes_of(d), j.get("problems"))
    rc, j, _ = run_json(CLI, "update", d.path, "arm", json.dumps(MOVE)); C.case("cli_update_commits", rc == 0 and j["doc_changed"] and geom(Doc(d.path).state(), "arm_shade").bounds[2] > 140 and os.path.exists(j["preview_png"]), j.get("problems"))
    d2 = mk(); rc, j, _ = run_json(CLI, "op", d2.path, json.dumps({"op": "update", "target": "arm", "set": MOVE}), "--no-preview"); C.case("cli_op_accepts_update", rc == 0 and j["update"]["addressed_as"] == "item", j)
    d3 = mk(); rc, j, _ = run_json(CLI, "preview", d3.path, json.dumps({"op": "update", "target": "arm", "set": MOVE})); C.case("cli_preview_of_update", rc == 0 and j["result"] == "PASS", j.get("problems"))
    rc, j, _ = run_json(CLI, "preview", d3.path, json.dumps({"op": "shape", "layer": "c", "id": "n", "shape": {"type": "rect", "xywh": [5, 5, 9, 9]}, "fill": "red"})); C.case("cli_preview_of_op", rc == 0 and j["impact"]["items_added"] == ["n"], j.get("problems"))
    rc, j, _ = run_json(CLI, "deps", d3.path, "--item", "arm_shade"); C.case("cli_deps_reports_reads", rc == 0 and j["op"]["reads_from"] and "item:arm" in j["op"]["reads"], j)
    d4 = mk(); b0 = bytes_of(d4); rc, j, _ = run_json(CLI, "update", d4.path, "arm", json.dumps({"id": "gone"})); C.case("cli_failure_nonzero_and_unchanged", rc == 1 and bytes_of(Doc(d4.path)) == b0 and j["problems"][0]["code"] == "DEP_BROKEN_REF", j)


for fn in (propagation, observation, partial_equals_full, undo_in_window, dry_runs, atomic, failures, graphs, palette_links, light_and_stable_ids, portrait_recipe, hair_and_texture, kai_and_cli):
    C.guard(fn.__name__, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
