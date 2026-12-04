#!/usr/bin/env python3
"""Phase 24: capability discovery and typed schemas. The index must stay generated (planted ops show up by themselves), every op must
have documentation and an example that really runs, validation must catch bad ops before anything is logged, and failures must teach.
Planted defects run in a throwaway copy of the engine."""
import json, os, re, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, copy_engine, run_json, scratch  # noqa: E402
import core  # noqa: E402
from core import Doc  # noqa: E402
import schema as S  # noqa: E402

C = Cases("easel.test_schema")
TD = scratch("easel_schema_")
CLI = os.path.join(EASEL, "easel.py")


def easel(*args, env=None):
    e = dict(os.environ, **(env or {}))
    r = subprocess.run([sys.executable, CLI, *args], capture_output=True, text=True, timeout=600, env=e, cwd=os.path.dirname(os.path.dirname(EASEL)))
    return r.returncode, json.loads(r.stdout)


def log_bytes(d): return open(os.path.join(d, "log.jsonl"), "rb").read()


# --------------------------------------------------------------------- the index
def coverage():
    cov = S.coverage()
    C.case("every_op_documented", not cov["ops_undocumented"], cov["ops_undocumented"], fix="add the op to OP_DOC (or a docstring on its handler)")
    C.case("every_op_has_an_example", not cov["ops_without_example"], cov["ops_without_example"], fix="add it to schema.EXAMPLES")
    C.case("no_example_for_a_missing_op", not cov["examples_for_missing_ops"], cov["examples_for_missing_ops"])
    C.case("doc_supplement_not_stale", not cov["stale_supplement"], cov["stale_supplement"], fix="the op has documentation now: remove it from schema.DOC_SUPPLEMENT")
    C.case("every_gesture_has_an_example", not cov["gestures_without_example"], cov["gestures_without_example"])
    C.case("every_view_described", not cov["views_without_help"] and not cov["help_for_missing_views"], [cov["views_without_help"], cov["help_for_missing_views"]])
    C.case("recipe_table_points_at_live_ops", not S.recipe_targets_live(), S.recipe_targets_live())
    cmds = S.commands()
    missing = sorted(c for c in cmds if c not in S.COMMAND_EXAMPLES); extra = sorted(c for c in S.COMMAND_EXAMPLES if c not in cmds)
    C.case("every_command_has_an_example", not missing, missing, fix="add it to schema.COMMAND_EXAMPLES")
    C.case("no_example_for_a_missing_command", not extra, extra)
    idx = S.index()
    C.case("index_counts_are_real", len(idx["ops"]) >= 130 and len(idx["checks"]) >= 150 and len(idx["gestures"]) >= 12 and len(cmds) >= 40, {k: len(idx[k]) for k in ("ops", "checks", "gestures")})
    ek = S.schema_for("garment")
    C.case("garment_schema_documents_neckline_and_requires_figure", "neckline" in ek["schema"]["properties"] and "depth" in ek["schema"]["properties"] and "figure" in ek["schema"]["required"], ek["schema"]["required"])
    fig = S.schema_for("figure")["schema"]["properties"]
    C.case("nested_keys_read_from_the_handler", any("properties" in fig[k] for k in fig), [k for k in fig if "properties" in fig[k]][:6])
    st = S.schema_for("stroke")
    C.case("stroke_schema_types_and_enum", "number" in str(st["schema"]["properties"]["opacity"]["type"]) and "outer" in st["schema"]["properties"]["weight"].get("enum_doc", []), st["schema"]["properties"]["weight"])
    C.case("unknown_schema_is_none", S.schema_for("nope") is None)


C.guard("coverage", coverage)


def examples_run():
    bad = []; t = 0
    for name in sorted(S.EXAMPLES):
        r = S.run_example(name, td=TD)
        t += r.get("seconds", 0)
        if not r.get("ok"): bad.append((name, r.get("error"), r.get("fix")))
    C.case("all_op_examples_run", not bad, bad[:8], fix="the example or the op regressed; run `easel.py example NAME --run`")
    gbad = [(n, r.get("error")) for n in sorted(S.GESTURE_EXAMPLES) for r in [S.run_example(n, "gesture", td=TD)] if not r.get("ok")]
    C.case("all_gesture_examples_run", not gbad, gbad[:8])
    # an example is the canonical usage: the schema must accept it (a fail here means the schema or the example is wrong)
    clean = []
    idx = S.index()
    for name, ex in sorted(S.EXAMPLES.items()):
        ps = [p for p in S.validate_op(ex["op"], 0, idx) if p["code"] in ("UNKNOWN_OP", "UNKNOWN_PARAM", "MISSING_PARAM", "BAD_PARAM_TYPE") or p["severity"] == "FAIL"]
        clean += [(name, p["code"], p["param"]) for p in ps]
    C.case("examples_are_valid_against_their_schema", not clean, clean[:10])
    C.case("every_setup_is_defined", all(ex["setup"] in S.SETUPS for ex in list(S.EXAMPLES.values()) + list(S.GESTURE_EXAMPLES.values())))


C.guard("examples_run", examples_run)


def commands_run():
    fx = S._fixture(TD).path; bad = []; skipped = []
    for name in sorted(S.COMMAND_EXAMPLES):
        if name == "selftest": continue
        r = S.run_command_example(name, td=TD, fixture=fx)
        if r.get("skipped"): skipped.append(name); continue
        if not r.get("ok"): bad.append((name, r.get("exit"), str(r.get("error"))[:200]))
    C.case("every_command_example_runs", not bad, bad[:8], fix="the example or the command regressed")
    C.case("no_command_example_skipped_besides_selftest", not skipped, skipped)


C.guard("commands_run", commands_run)


QUESTIONS = [("how do I change a neckline", ["garment"]), ("which op draws hair", ["hair"]), ("how do I add a sword", ["weapon", "construct_prop", "prop3d"]),
             ("draw a tree in a landscape", ["tree3d", "scatter3d"]), ("how do I make the shadow softer", ["shade", "light_pass", "edge_pass"]), ("which view shows values", ["value", "masses"]),
             ("how do I export an svg", ["export"]), ("how do I undo the last op", ["undo"]), ("draw a fist", ["fist", "hand"]), ("lost and found edges", ["edges", "edge_pass"])]


def discovery():
    fx = S._fixture(TD).path
    for q, want in QUESTIONS:
        r = S.find(q, n=5)
        names = [h["name"] for h in r["results"]]
        C.case(f"find_{want[0]}", any(n in want for n in names[:3]), {"q": q, "got": names}, fix="the capability search stopped finding this")
        for h in r["results"][:3]:
            if h["kind"] in ("op", "recipe", "gesture"):
                ran = S.run_example(h["name"], h["kind"], td=TD)
                C.case(f"find_example_runs_{want[0]}_{h['name']}", ran.get("ok"), ran)
            elif h["kind"] == "command" and not S.COMMAND_EXAMPLES[h["name"]].get("skip"):
                ran = S.run_command_example(h["name"], td=TD, fixture=fx)
                C.case(f"find_example_runs_{want[0]}_{h['name']}", ran.get("ok"), ran)
    r = S.find("how do I change a neckline")
    C.case("neckline_top_hit_garment", r["results"][0]["name"] == "garment", r["results"][0]["name"])
    C.case("neckline_how_to_change_is_update", "how_to_change" in r and "neckline" in r["how_to_change"]["command"] and any(h["name"] == "update" for h in r["results"]), r.get("how_to_change"))
    rh = S.find("which op draws hair")
    C.case("hair_top_hit", rh["results"][0]["name"] == "hair", rh["results"][0]["name"])
    # the CLI answer carries the run and the example ran
    rc, v = easel("find", "how do I change a neckline", "--run", "--n", "2")
    ran = [h["ran"] for h in v["results"] if "ran" in h]
    C.case("cli_find_run_reports_each_example", rc == 0 and ran and all(x.get("ok") for x in ran) and any(h["kind"] in ("op", "recipe") and "ran" in h for h in v["results"]), ran)
    C.case("find_is_compact", len(json.dumps(r)) < 12000, len(json.dumps(r)))
    rc, ko = easel("find", "neckline", "--kind", "check")
    C.case("find_kind_filter", rc == 0 and all(h["kind"] == "check" for h in ko["results"]) and len(ko["results"]) >= 0, [h["name"] for h in ko["results"]])


C.guard("discovery", discovery)


# --------------------------------------------------------------------- validation before committing
def mk_doc(name="v", ops=None):
    d = Doc.create(os.path.join(TD, name), 400, 400, 1, 1)
    S._apply_all(d, ops if ops is not None else S._INK)
    return d


def validation():
    d = mk_doc("val")
    before = log_bytes(d.path)
    # class 1: unknown op, did you mean
    rc, v = easel("op", d.path, json.dumps({"op": "strok", "layer": "ink", "gesture": {"g": "line", "from": [1, 1], "to": [9, 9]}}))
    p = v["problems"][0]
    C.case("unknown_op_rejected_before_logging", rc == 2 and v["result"] == "FAIL" and log_bytes(d.path) == before and p["code"] == "UNKNOWN_OP" and "stroke" in p["suggestions"], p)
    C.case("unknown_op_carries_doc_of_nearest", p.get("doc") and "stroke" in p["doc"] and p.get("example"), {k: p.get(k) for k in ("doc", "example")})
    # class 2: required key missing, named
    rc, v = easel("op", d.path, json.dumps({"op": "garment", "id": "x", "type": "dress", "layer": "ink"}))
    p = v["problems"][0]
    C.case("missing_required_rejected", rc == 2 and p["code"] == "MISSING_PARAM" and p["param"] == "figure" and log_bytes(d.path) == before, p)
    C.case("missing_required_carries_doc", "garment" in p.get("doc", "") and p.get("example"), p.get("doc", "")[:100])
    # class 3: wrong value type that cannot convert
    rc, v = easel("op", d.path, json.dumps({"op": "armor_plate", "layer": "ink", "id": "p", "center": [50, 50], "half_w": "wide", "lame_h": 10}))
    p = v["problems"][0]
    C.case("bad_numeric_rejected", rc == 2 and p["code"] == "BAD_PARAM_TYPE" and p["param"] == "half_w" and log_bytes(d.path) == before, p)
    # class 4: misspelt field: WARN naming the field, still committed; --strict refuses it
    op = {"op": "stroke", "layer": "ink", "id": "s1", "weigth": 3, "gesture": {"g": "line", "from": [1, 1], "to": [9, 9]}}
    rc, v = easel("op", d.path, json.dumps(op), "--strict")
    p = v["problems"][0]
    C.case("misspelt_field_strict_fails", rc == 2 and v["result"] == "FAIL" and p["code"] == "UNKNOWN_PARAM" and p["param"] == "weigth" and "weight" in p.get("suggestions", []) and log_bytes(d.path) == before, p)
    rc, v = easel("op", d.path, json.dumps(op), "--no-preview")
    p = v["problems"][0]
    C.case("misspelt_field_warns_and_commits", rc == 0 and v["result"] == "WARN" and p["code"] == "UNKNOWN_PARAM" and log_bytes(d.path) != before and "op_id" in v, p)
    # class 5: documented values: a near-miss enum
    r = S.validate_op({"op": "layer", "name": "a", "kind": "vectr"}, 0)
    C.case("enum_near_miss_warned", any(x["code"] == "PARAM_VALUE" and x["param"] == "kind" and "vector" in x["suggestions"] for x in r), r)
    r = S.validate_op({"op": "layer", "name": "a", "kind": "vector", "blend": "multiply"}, 0)
    C.case("valid_values_are_quiet", not r, r)
    r = S.validate_op({"op": "shape", "layer": "ink", "id": "a", "shape": {"type": "rect", "xywh": [1, 1, 2, 2]}, "fill": "brass", "line": None, "light_source": True, "entity": "e", "role": "base"}, 0)
    C.case("item_spec_keys_and_annotations_are_known", not r, r)
    # not an object
    p0, fatal = S.validate_ops([5])
    C.case("non_object_is_fatal", fatal and p0[0]["code"] == "BAD_OP_SHAPE", p0)
    # batch: validated first, so one bad op means nothing runs
    d2 = mk_doc("val2")
    before = log_bytes(d2.path)
    f = os.path.join(TD, "bad.jsonl")
    open(f, "w").write(json.dumps({"op": "note", "text": "first"}) + "\n" + json.dumps({"op": "strok"}) + "\n")
    rc, v = easel("batch", d2.path, f)
    C.case("batch_rejected_whole_before_running", rc == 2 and v["result"] == "FAIL" and v["committed"] == [] and log_bytes(d2.path) == before, v["problems"][:1])
    # the validate command itself writes nothing
    rc, v = easel("validate", json.dumps({"op": "stroke", "layer": "ink", "gestur": {}}), "--doc", d2.path)
    C.case("validate_command_writes_nothing", v["committed"] is False and log_bytes(d2.path) == before and any("gesture" in x.get("suggestions", []) for x in v["problems"]), v["problems"][:2])
    # old logs replay even if they carry keys the schema rejects: replay never validates
    d3 = mk_doc("val3")
    with open(os.path.join(d3.path, "log.jsonl"), "a") as fh: fh.write(json.dumps({"id": "oldop", "parent": d3.head, "op": {"op": "stroke", "layer": "ink", "id": "o1", "weigth": 1, "gesture": {"g": "line", "from": [2, 2], "to": [9, 9]}}}) + "\n")
    refs = json.load(open(os.path.join(d3.path, "refs.json")))
    refs["branches"]["main"] = "oldop"; json.dump(refs, open(os.path.join(d3.path, "refs.json"), "w"))
    rc, v = easel("replay", d3.path)
    C.case("old_log_with_unknown_key_still_replays", rc == 0 and v["result"] != "FAIL" and not [p for p in v["problems"] if p.get("code") == "UNKNOWN_PARAM"], v["problems"][:2])


C.guard("validation", validation)


# --------------------------------------------------------------------- failures that teach
def failures():
    d = mk_doc("fail")
    rc, v = easel("op", d.path, json.dumps({"op": "stroke", "layer": "nosuch", "id": "x1", "entity": "kai.arm", "gesture": {"g": "line", "from": [1, 1], "to": [9, 9]}}))
    p = v["problems"][0]
    C.case("failure_names_entity_and_param", rc == 2 and p["code"] == "BAD_OP" and p["param"] == "layer" and p["entity"] == "kai.arm" and p["where"].startswith("op 0: stroke"), p)
    C.case("failure_carries_doc_and_example", "gesture" in p.get("doc", "") and p.get("example", {}).get("ops"), {k: p.get(k) for k in ("doc", "example")})
    C.case("failure_doc_is_short", len(p.get("doc", "")) <= S.DOC_LIMIT + 8, len(p.get("doc", "")))
    d2 = mk_doc("fail2", S._BALL)
    rc, v = easel("update", d2.path, "band", json.dumps({"gesture": {"g": "line", "from": "bad"}}))
    p = v["problems"][0] if v["problems"] else {}
    C.case("update_failure_carries_doc", rc != 0 and v["result"] == "FAIL" and p.get("doc") and p.get("op") == "stroke", p)
    rc, v = easel("update", d2.path, "band", json.dumps({"opcaity": 0.5}), "--dry-run")
    C.case("update_warns_on_misspelt_key", rc == 0 and any(x.get("code") == "UNKNOWN_PARAM" and "opacity" in x.get("suggestions", []) for x in v["problems"]), v["problems"][:2])


C.guard("failures", failures)


# --------------------------------------------------------------------- recipes before raw polygons
def recipes():
    poly = lambda **kw: dict({"op": "shape", "layer": "ink", "id": "hair_back", "shape": {"type": "poly", "points": [[10, 10], [80, 10], [80, 90], [10, 90]]}, "fill": "plum"}, **kw)
    hints = S.recipe_hints([poly()])
    C.case("raw_polygon_named_for_hair_warns", len(hints) == 1 and hints[0]["code"] == "RAW_POLY_BYPASSES_RECIPE" and hints[0]["recipe"] == "hair" and hints[0]["example"], hints)
    C.case("tied_to_model_is_quiet", not S.recipe_hints([poly(entity="kai.hair")]) and not S.recipe_hints([poly(owner="hat")]) and not S.recipe_hints([poly(depends=["x"])]))
    C.case("stated_cause_is_quiet", not S.recipe_hints([poly(cause="stylised flat for a poster")]))
    C.case("unrelated_polygon_is_quiet", not S.recipe_hints([poly(id="shard_3", layer="ink")]))
    C.case("rect_shape_is_not_a_polygon", not S.recipe_hints([{"op": "shape", "layer": "hair", "id": "hair_fill", "shape": {"type": "rect", "xywh": [0, 0, 5, 5]}}]))
    hs = S.recipe_hints([poly(id="sleeve_l"), poly(id="sleeve_r"), poly(id="neckline_trim"), poly(id="thumb_a")])
    garment = [h for h in hs if h["recipe"] == "garment"]
    C.case("grouped_by_recipe_with_all_ids", len(garment) == 1 and len(garment[0]["items"]) == 3 and {h["recipe"] for h in hs} == {"garment", "hand"}, hs)
    rc, v = (lambda d: easel("op", d.path, json.dumps(poly(id="hair_back")), "--no-preview"))(mk_doc("poly"))
    C.case("cli_warns_and_still_commits", rc == 0 and v["result"] == "WARN" and any(p["code"] == "RAW_POLY_BYPASSES_RECIPE" for p in v["problems"]) and "op_id" in v, v["problems"][:2])
    d = mk_doc("poly2")
    rc, v = easel("op", d.path, json.dumps(poly(id="hair_back")), "--strict")
    C.case("strict_refuses_the_bypass", rc == 2 and v["result"] == "FAIL", v["problems"][:1])


C.guard("recipes", recipes)


# --------------------------------------------------------------------- compact results
def compacting():
    fails = [{"code": f"C{i % 3}", "severity": "FAIL", "where": f"w{i}", "detail": "x" * 400, "fix": "y"} for i in range(60)]
    warns = [{"code": "W", "severity": "WARN", "where": f"w{i}", "detail": "x" * 400, "fix": "y"} for i in range(300)]
    big = {"tool": "t", "result": "FAIL", "problems": fails + warns, "stats": {"x": "z" * 90000}, "next_actions": ["a"]}
    out = S.compact(big, 8000)
    text = json.dumps(out)
    C.case("compact_under_limit", len(text) <= 8000, len(text))
    C.case("compact_keeps_result_and_counts", out["result"] == "FAIL" and out["compacted"]["problems"]["total"] == 360, out.get("compacted"))
    C.case("compact_keeps_a_fail_per_code", {p["code"] for p in out["problems"] if p["severity"] == "FAIL"} >= {"C0", "C1", "C2"})
    C.case("compact_spills_the_whole_thing", json.load(open(out["full_result"]))["stats"]["x"] == "z" * 90000)
    C.case("small_result_untouched", S.compact({"a": 1}, 8000) == {"a": 1})
    d = mk_doc("big", S._BALL)
    rc, v = easel("log", d.path, env={"EASEL_COMPACT": "200"})
    C.case("emit_honours_compact_limit", len(json.dumps(v)) <= 700 and "full_result" in v and len(json.load(open(v["full_result"]))["ops"]) >= 4, len(json.dumps(v)))


C.guard("compacting", compacting)


# --------------------------------------------------------------------- reproducible examples, planted in a copy of the engine
BOOM = 'OP_DOC = ""\n\ndef boom(st, op, oid):\n    raise RuntimeError("planted handler bug") if op.get("x") == 1 else ZeroDivisionError("math went wrong")\n\nHANDLERS = {"zz_boom": boom}\n'
FIXED = 'OP_DOC = ""\n\ndef boom(st, op, oid):\n    st.notes.append("fine")\n\nHANDLERS = {"zz_boom": boom}\n'


def repro():
    root = copy_engine(os.path.join(TD, "copy"))
    py = sys.executable
    planted = os.path.join(root, "handlers", "zz_planted.py")
    open(planted, "w").write(BOOM)
    d = Doc.create(os.path.join(TD, "rep"), 100, 100, 1, 1); S._apply_all(d, S._INK)
    cli = os.path.join(root, "easel.py")
    def run(*a):
        r = subprocess.run([py, cli, *a], capture_output=True, text=True, timeout=300)
        return r.returncode, json.loads(r.stdout)
    rc, v = run("op", d.path, json.dumps({"op": "zz_boom"}))
    p = v["problems"][0]
    C.case("unexpected_failure_is_contained", rc == 2 and v["result"] == "FAIL" and p["code"] == "UNEXPECTED_ERROR" and "ZeroDivisionError" in p["detail"], p)
    file = v.get("repro")
    C.case("unexpected_failure_writes_repro", bool(file) and os.path.exists(file), file)
    C.case("log_unchanged_after_unexpected", "zz_boom" not in log_bytes(d.path).decode(), None)
    rc, v2 = run("repro", "--run", file)
    C.case("repro_reproduces", rc == 0 and v2["reproduced"] is True and not v2["fixed"], v2)
    open(planted, "w").write(FIXED)
    rc, v3 = run("repro", "--run", file)
    C.case("repro_detects_the_fix", rc == 0 and v3["fixed"] is True and v3["reproduced"] is False, v3)
    # a report by hand
    rc, v4 = easel("repro", d.path, "--note", "the band looks wrong", "--out", os.path.join(TD, "hand.json"))
    C.case("repro_by_hand", rc == 0 and os.path.exists(v4["file"]), v4)
    rec = json.load(open(v4["file"]))
    C.case("repro_file_has_canvas_and_ops", rec["canvas"]["w"] == 100 and len(rec["ops"]) == len(S._INK) and rec["note"] == "the band looks wrong", rec["canvas"])
    # the generated index picks up a planted op without a doc or example: the coverage test would FAIL
    src = f"import schema as S, json; print(json.dumps(S.coverage()))"
    r = subprocess.run([py, "-c", src], capture_output=True, text=True, cwd=root, timeout=300)
    cov = json.loads(r.stdout.strip().splitlines()[-1])
    C.case("planted_op_lacking_docs_is_reported", "zz_boom" in cov["ops_without_example"] and "zz_boom" in cov["ops_undocumented"], cov)
    # a changed handler rebuilds the index by itself (fingerprint of the sources)
    open(planted, "w").write(FIXED.replace('HANDLERS = {"zz_boom": boom}', 'def boom2(st, op, oid):\n    st.notes.append("a zebra stripe")\n\nHANDLERS = {"zz_boom": boom, "zz_zebra": boom2}'))
    r2 = subprocess.run([py, "-c", 'import schema as S, json; print(json.dumps(sorted(k for k in S.index()["ops"] if k.startswith("zz_"))))'], capture_output=True, text=True, cwd=root, timeout=300)
    C.case("index_regenerates_when_source_changes", json.loads(r2.stdout.strip().splitlines()[-1]) == ["zz_boom", "zz_zebra"], r2.stdout[-200:])
    r3 = subprocess.run([py, cli, "find", "zz zebra stripe"], capture_output=True, text=True, cwd=root, timeout=300)
    C.case("find_sees_the_new_op_from_its_docstring_or_name", any(h["name"] == "zz_zebra" for h in json.loads(r3.stdout)["results"]), r3.stdout[:200])
    # a module that will not import does not stop the rest, and validation stays out of its way
    broken = os.path.join(root, "handlers", "zz_broken.py")
    open(broken, "w").write("def oops(:\n")
    r4 = subprocess.run([py, cli, "validate", json.dumps({"op": "note", "text": "ok"})], capture_output=True, text=True, timeout=300)
    v5 = json.loads(r4.stdout)
    C.case("broken_module_does_not_stop_validation", v5["valid"] is True, v5["problems"][:2])
    os.unlink(broken); os.unlink(planted)


C.guard("repro", repro)


# --------------------------------------------------------------------- semantic queries, atomicity, wiring
def semantic_queries():
    d = S._fixture(TD)
    rc, v = easel("query", d.path, "bounds", "--item", "band")
    C.case("query_item_bounds", rc == 0 and v["answer"]["w"] > 100, v.get("answer"))
    rc, v = easel("query", d.path, "bounds", "--entity", "ball")
    C.case("query_entity_bounds", rc == 0 and v["answer"]["items"] == 2 and abs(v["answer"]["centre"][0] - 200) < 8, v.get("answer"))
    rc, v = easel("query", d.path, "bounds", "--layer", "ink")
    C.case("query_layer_bounds", rc == 0 and v["answer"]["w"] > 100, v.get("answer"))
    rc, v = easel("query", d.path, "landmarks", "--entity", "ball")
    C.case("query_landmarks", rc == 0 and v["answer"].get("top") == [200, 144], v.get("answer"))
    rc, v = easel("query", d.path, "materials", "--entity", "ball")
    C.case("query_material", rc == 0 and v["answer"] == "brass", v.get("answer"))
    rc, v = easel("query", d.path, "attachments", "--entity", "ball")
    C.case("query_attachments", rc == 0 and v["answer"] == [], v.get("answer"))
    rc, v = easel("query", d.path, "bounds", "--entity", "bal")
    C.case("query_bad_entity_suggests", rc != 0 and v["result"] == "FAIL" and "ball" in v["problems"][0]["fix"], v["problems"][:1])
    d2 = mk_doc("sem", S._BALL + [{"op": "entity", "id": "a"}, {"op": "entity", "id": "b", "material": "wood"}, {"op": "relate", "a": "a", "rel": "attached_to", "b": "b"}])
    rc, v = easel("query", d2.path, "attachments", "--entity", "a")
    C.case("query_attachment_found", rc == 0 and v["answer"][0]["other"] == "b", v.get("answer"))
    rc, v = easel("query", d2.path, "materials")
    C.case("query_all_entities_materials", rc == 0 and v["answer"].get("b") == "wood" and "a" not in v["answer"], v.get("answer"))
    # dry run and atomic batch stay correct (their own phase tests them; the CLI promises them to the tools)
    before = log_bytes(d2.path)
    f = os.path.join(TD, "two.jsonl")
    open(f, "w").write(json.dumps({"op": "note", "text": "ok"}) + "\n" + json.dumps({"op": "stroke", "layer": "nosuch", "gesture": {"g": "line", "from": [1, 1], "to": [2, 2]}}) + "\n")
    rc, v = easel("batch", d2.path, f)
    C.case("failed_batch_leaves_log_untouched", rc == 2 and log_bytes(d2.path) == before and v["committed"] == [], v["problems"][:1])
    rc, v = easel("preview", d2.path, json.dumps({"op": "note", "text": "x"}))
    C.case("dry_run_preview_changes_nothing", rc == 0 and v.get("doc_changed") is False and log_bytes(d2.path) == before, v.get("result"))


C.guard("semantic_queries", semantic_queries)


def wiring():
    d = S._fixture(TD)
    rc, v = easel("brief", "draft", "a warm portrait of a knight")
    C.case("brief_forwarded", rc == 0 and v["tool"].startswith("easel.brief"), v.get("tool"))
    bf = os.path.join(TD, "b.json")
    rc, v = easel("brief", "draft", "a warm portrait of a knight", "--out", bf)
    rc, v = easel("artdirection", "derive", bf)
    C.case("artdirection_forwarded", rc in (0, 1) and v["tool"].startswith("easel.artdirection"), v.get("tool"))
    rc, v = easel("explore", "list", d.path)
    C.case("explore_forwarded", rc in (0, 1, 2) and "easel.explore" in v["tool"], v.get("tool"))
    out = os.path.join(TD, "ins")
    rc, v = easel("inspect", d.path, "--budget", "6", "--out", out)
    C.case("inspect_forwards_budget", rc == 0 and v["tool"] == "easel.inspect" and os.path.exists(v["manifest"]), v.get("manifest"))
    # refs: a set with a palette reference, forwarded and used by check --refs
    png = os.path.join(TD, "own.png")
    rc, v = easel("export", d.path, "png", "--out", png)
    setp = os.path.join(TD, "set.json")
    rc, v = easel("refs", "import", setp, png, "--role", "palette", "--source", "own", "--id", "r1", "--render-dir", os.path.join(TD, "renders"))
    C.case("refs_import_forwarded", rc in (0, 1) and v["tool"].startswith("easel.refs") and v["ref"]["id"] == "r1", v.get("tool"))
    rc, v = easel("refs", "compare", setp, png)
    C.case("refs_compare_forwarded", rc in (0, 1) and v["tool"].startswith("easel.refs"), v.get("result"))
    ov = os.path.join(TD, "ov.png")
    rc, v = easel("refs", "overlay", setp, "r1", png, "--out", ov)
    C.case("refs_overlay_forwarded", rc in (0, 1) and os.path.exists(ov), v.get("result"))
    rc, v = easel("check", d.path, "--refs", setp, "--target-px", "64")
    C.case("check_refs_reports_comparison", v["result"] in ("PASS", "WARN", "FAIL") and v["stats"]["refs"]["compared"] == 1, v["stats"].get("refs"))
    # export --vector-only keeps native curves
    d3 = mk_doc("vec", S._INK + [{"op": "shape", "layer": "ink", "id": "c1", "shape": {"type": "path", "d": "M 20 100 C 40 20 160 20 180 100 Z"}, "fill": "brass", "line": "outer"}])
    svg = os.path.join(TD, "v.svg")
    rc, v = easel("export", d3.path, "svg", "--out", svg, "--vector-only")
    text = open(svg).read()
    C.case("vector_only_keeps_curves", rc in (0, 1) and re.search(r'\bC\s*[\d.-]', text) is not None, text[:300])
    import export as EX, ops as OPS
    st = d3.state()
    legacy, _ = EX.vector_svg(st, None, layered=False, rasters=False)
    C.case("curves_were_lost_without_the_flag", re.search(r'\bC\s*[\d.-]', legacy) is None, legacy[:200])
    # look views are documented and known
    import look
    rc, v = easel("look", d.path, "masses")
    C.case("new_look_view_runs", rc == 0 and os.path.exists(v["png"]), v.get("png"))
    doc = open(CLI).read()
    C.case("view_docstring_lists_all_views", all(re.search(rf"\b{re.escape(n)}\b", doc[:4000]) for n in look.VIEWS + look.INSPECT_VIEWS), [n for n in look.VIEWS + look.INSPECT_VIEWS if n not in doc[:4000]])
    server = open(os.path.join(EASEL, "mcp_server.py")).read()
    missing = [n for n in look.VIEWS + look.INSPECT_VIEWS if f'"{n}"' not in server]
    C.case("mcp_view_literal_lists_all_views", not missing, missing)
    tools = re.findall(r"async def (easel_\w+)", server)
    want = ["easel_update", "easel_preview", "easel_deps", "easel_critique", "easel_correct", "easel_package", "easel_scene", "easel_explain", "easel_refs", "easel_explore", "easel_find", "easel_schema", "easel_validate"]
    C.case("mcp_exposes_the_new_commands", all(t in tools for t in want), sorted(set(want) - set(tools)))


C.guard("wiring", wiring)

shutil.rmtree(TD, ignore_errors=True)
C.finish()
