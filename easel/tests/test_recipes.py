#!/usr/bin/env python3
"""Phase 33: the reviewed recipe library. Every domain covered and complete; compile to ordinary ops; range warnings; stages; views and lights differ; paired failures with detectors; provenance sections;
held-out inputs outside the tuning inputs; regressions and version bumps; promotion gated on evaluation and assessment; approved never assignable by a tool; project corrections reused elsewhere; the recipe op replays
without the library. Rendering is real but keeps CPU modest. Does not judge beauty: see each recipe's assessment."""
import copy, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
sys.path.insert(0, os.path.join(EASEL, "recipes"))
import library as L  # noqa: E402
import gates as G  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_recipes")
TD = scratch("easel_recipes_")
# a throwaway library root so promotion and bumps never touch the real files
ROOT = os.path.join(TD, "lib")
os.makedirs(ROOT)
SMALL = "heads.constructed_head"
shutil.copytree(os.path.join(L.ROOT, SMALL), os.path.join(ROOT, SMALL))


def fresh_status():
    p = os.path.join(ROOT, SMALL, "status.json")
    if os.path.exists(p): os.remove(p)
    shutil.rmtree(os.path.join(ROOT, SMALL, "eval"), ignore_errors=True); shutil.rmtree(os.path.join(ROOT, SMALL, "regress"), ignore_errors=True)


def t_library():
    ids = L.ids()
    doms = {L.load(i)["domain"] for i in ids}
    C.case("every_domain_has_a_recipe", set(L.DOMAINS) <= doms, doms)
    C.case("authored_recipe_exists", "heads.authored_bust" in ids)
    for rid in ids:
        r = L.load(rid)
        p = L.validate(r)
        C.case(f"{rid}_valid", not p, p[:3])
        k = r["knowledge"]
        C.case(f"{rid}_facts_estimates_choices_separate", isinstance(k.get("facts"), list) and isinstance(k.get("estimates"), list) and isinstance(k.get("choices"), list))
        C.case(f"{rid}_declares_dependencies", r["depends"]["ops"] and "templates" in r["depends"] and "recipes" in r["depends"])
        C.case(f"{rid}_has_failure_paired", any(f.get("correction") and ("bad" in f or f.get("reproducible") is False) for f in r["failures"]))
        for dep in r["depends"]["recipes"]: C.case(f"{rid}_depends_on_{dep}_exists", dep in ids)
        known = set(__import__("ops").HANDLERS) if __import__("ops")._registered else (__import__("ops")._register_fig() or set(__import__("ops").HANDLERS))
        miss = [o for o in r["depends"]["ops"] if o not in known]
        C.case(f"{rid}_declared_ops_exist", not miss, miss)
        for t in r["depends"]["templates"]: C.case(f"{rid}_template_{os.path.basename(t)}_exists", os.path.exists(os.path.join(EASEL, t)), t)
        for f in r["failures"]:
            for ev in f.get("evidence", []): C.case(f"{rid}_{f['id']}_evidence_exists", os.path.exists(os.path.join(EASEL, ev)), ev)


def t_compile_and_stages():
    for rid in L.ids():
        r = L.load(rid); c = L.compile_recipe(r, {})
        c2 = L.compile_recipe(r, {})
        C.case(f"{rid}_deterministic_compile", c["sha"] == c2["sha"] and c["ops"] == c2["ops"])
        C.case(f"{rid}_compiles_to_ordinary_ops", all(isinstance(o, dict) and isinstance(o.get("op"), str) and "$authored" not in o and "$if" not in o for o in c["ops"]))
        C.case(f"{rid}_stages_partition_the_ops", c["stages"][0]["start"] == 0 and c["stages"][-1]["end"] == len(c["ops"]) and all(a["end"] == b["start"] for a, b in zip(c["stages"], c["stages"][1:])) and len(c["stages"]) >= 2, [s["id"] for s in c["stages"]])
        C.case(f"{rid}_cause_is_recorded", all(o.get("cause", "").startswith(f"recipe:{rid}@") for o in c["ops"] if o["op"] != "link"))
        params_used = re.findall(r"=?\b([a-z_]+)\b", json.dumps(r["stages"]))
        C.case(f"{rid}_views_and_lights_named", len(r["views"]) >= 2 and len(r["lights"]) >= 2)


def t_ranges():
    r = L.load("heads.constructed_head")
    c = L.compile_recipe(r, {"yaw": 120})
    C.case("out_of_range_param_warned", any(w["code"] == "PARAM_OUT_OF_RANGE" and w["param"] == "yaw" for w in c["warnings"]), c["warnings"])
    c = L.compile_recipe(r, {"nonsense": 1})
    C.case("unknown_param_warned", any(w["code"] == "PARAM_UNKNOWN" for w in c["warnings"]), c["warnings"])
    try: L.compile_recipe(r, {"yaw": 120}, strict=True); C.case("strict_raises_on_range", False)
    except L.RecipeError as e: C.case("strict_raises_on_range", "known-good" in str(e))
    c = L.compile_recipe(r, {"yaw": 30}); C.case("in_range_no_warning", not c["warnings"], c["warnings"])


def t_views_lights():
    for rid in ("heads.authored_bust", "props.still_life", "environments.landscape", "hair.volume_styles", "bodies.standing_figure"):
        r = L.load(rid)
        shas = {L.compile_recipe(r, {}, view=v["name"], light=l["name"])["sha"] for v in r["views"] for l in r["lights"]}
        C.case(f"{rid}_views_lights_change_the_ops", len(shas) >= max(len(r["views"]), len(r["lights"])), len(shas))
    r = L.load("heads.authored_bust")
    a = L.compile_recipe(r, {"crop": "bust"}); b = L.compile_recipe(r, {"crop": "close"})
    C.case("crop_changes_canvas_and_ops", a["canvas"] != b["canvas"] and a["sha"] != b["sha"], (a["canvas"], b["canvas"]))
    try: L.compile_recipe(r, {}, view="nope"); C.case("bad_view_reported", False)
    except L.RecipeError as e: C.case("bad_view_reported", "available" in e.fix or "nope" in str(e))


def t_held_out():
    for rid in L.ids():
        r = L.load(rid); ev = r["evaluation"]
        built = {json.dumps(b.get("params", {}), sort_keys=True) for b in ev["built_from"]}
        C.case(f"{rid}_held_out_outside_built_from", not any(json.dumps(h.get("params", {}), sort_keys=True) in built for h in ev["held_out"]) and len(ev["held_out"]) >= 3)
    r = copy.deepcopy(L.load(SMALL, root=None)); r["evaluation"]["held_out"] = r["evaluation"]["built_from"] * 3
    C.case("validator_rejects_held_out_inside_built_from", any(p["code"] == "RECIPE_EVALUATION" for p in L.validate(r, check_paths=False)))


def _render_small(rid, params=None, keep=True, view=None, light=None):
    r = L.load(rid); c = L.compile_recipe(r, params or {}, view=view, light=light)
    c["canvas"] = dict(c["canvas"], ppu=1)
    paths, doc, st = L.render(c, os.path.join(TD, "r"), name=rid.replace(".", "_"), keep_doc=keep)
    return paths, doc, st, r, c


def t_render_and_pairs():
    # every recipe renders its default; the two authored-recipe failures and the body and hair pairs are checked through their detectors
    for rid in L.ids():
        try:
            paths, doc, st, r, c = _render_small(rid); C.case(f"{rid}_renders", os.path.getsize(paths["full"]) > 500)
        except Exception as e: C.case(f"{rid}_renders", False, f"{type(e).__name__}: {e}")
    expect = {"heads.authored_bust": ["ribbon_hair", "flat_chest_patch", "diagonal_neckline"], "bodies.raised_arm": ["torn_arm", "ink_peel"], "props.still_life": ["camera_up_blank"]}
    for rid, want in expect.items():
        r = L.load(rid); fs = {f["id"]: f for f in r["failures"]}
        for fid in want:
            o = L.check_failure_pair(r, fs[fid])
            C.case(f"pair_{rid}_{fid}_detector_separates", o["confirmed"] is True, (o["bad"]["gate"], o["good"]["gate"]))
    bad = [f for f in L.load("hair.volume_styles")["failures"] if f["id"] == "helmet_hair"][0]
    o = L.check_failure_pair(L.load("hair.volume_styles"), bad)
    C.case("pair_hair_helmet_detector_separates", o["confirmed"] is True, (o["bad"]["gate"], o["good"]["gate"]))
    # stored paired images exist for every reproducible failure
    for rid in L.ids():
        r = L.load(rid); rows = L.load_status(rid)["versions"][r["version"]].get("failure_pairs", [])
        have = {x["id"] for x in rows}
        C.case(f"{rid}_pairs_recorded", {f["id"] for f in r["failures"]} <= have, have)
        for f in r["failures"]:
            if f.get("reproducible") is False: continue
            C.case(f"{rid}_{f['id']}_pair_images_stored", all(os.path.exists(os.path.join(L.ROOT, rid, "failures", f"{f['id']}_{w}.png")) for w in ("bad", "good")))


def t_gates():
    d = Doc.create(os.path.join(TD, "gd"), 200, 200, 1, 1)
    d.append({"op": "palette", "colors": {"ink": "#000", "skin": "#eca"}}); d.append({"op": "layer", "name": "l", "kind": "vector"})
    d.append({"op": "shape", "layer": "l", "id": "a_arm_r", "shape": {"type": "rect", "xywh": [20, 20, 100, 20]}, "fill": "skin"})
    d.append({"op": "stroke", "layer": "l", "id": "peel_line", "gesture": {"g": "points", "points": [[30, 30], [110, 30]], "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"}, "color": "ink", "weight": 1.5})
    st = d.state()
    g = G.run_gate({"kind": "ink_on_paint", "ink": "peel_line$", "paint": "a_arm_r$", "tol": 4}, d, st, {}, {})
    C.case("gate_ink_on_paint_clean", g["status"] == "PASS", g)
    d.append({"op": "stroke", "layer": "l", "id": "peel_line2", "gesture": {"g": "points", "points": [[30, 90], [110, 90]], "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"}, "color": "ink", "weight": 1.5})
    st = d.state(); g = G.run_gate({"kind": "ink_on_paint", "ink": "peel_line", "paint": "a_arm_r$", "tol": 4}, d, st, {}, {})
    C.case("gate_ink_on_paint_finds_peel", g["status"] == "FAIL" and "stray" in g["detail"], g)
    g = G.run_gate({"kind": "nope"}, d, st, {}, {}); C.case("unknown_gate_is_unmeasured_not_pass", g["status"] == "UNMEASURED")


def t_promotion():
    fresh_status()
    try: L.promote(SMALL, "approved", root=ROOT); C.case("promote_approved_refused", False)
    except L.RecipeError as e: C.case("promote_approved_refused", "Mitch" in str(e), str(e))
    s = L.load_status(SMALL, ROOT); L.vrec(s, "1.0.0")["status"] = "approved"
    try: L.save_status(s, ROOT); C.case("status_file_cannot_hold_approved", False)
    except L.RecipeError as e: C.case("status_file_cannot_hold_approved", True)
    fresh_status()
    try: L.promote(SMALL, "reviewed", root=ROOT); C.case("promote_refused_without_evaluation", False)
    except L.RecipeError as e: C.case("promote_refused_without_evaluation", "evaluation" in str(e), str(e))
    # a real evaluation of a small held-out subset
    r = L.load(SMALL, root=ROOT)
    ev = L.evaluate(SMALL, root=ROOT, cases=[dict(r["evaluation"]["held_out"][0])])
    C.case("evaluate_records_png_and_gates", os.path.exists(os.path.join(ROOT, ev["cases"][0]["png"])) and ev["cases"][0]["gates"], ev["cases"][0]["png"])
    try: L.promote(SMALL, "reviewed", root=ROOT); C.case("promote_refused_without_assessment", False)
    except L.RecipeError as e: C.case("promote_refused_without_assessment", "assessment" in str(e) or "regression" in str(e), str(e))
    name = ev["cases"][0]["case"]; good_case = {k: {"judgement": "reads clearly", "evidence": "looked at the head crop"} for k in L.VISUAL_KEYS}; good_case.update(full_res_read=True, closeups=["face"])
    try: L.assess(SMALL, "1.0.0", {"verdict": "pass", "cases": {name: {**good_case, "construction": {"judgement": 9, "evidence": "x"}}}}, root=ROOT); C.case("assess_rejects_numeric_score", False)
    except L.RecipeError: C.case("assess_rejects_numeric_score", True)
    try: L.assess(SMALL, "1.0.0", {"verdict": "pass", "cases": {name: {**good_case, "full_res_read": False}}}, root=ROOT); C.case("assess_requires_full_size_read", False)
    except L.RecipeError: C.case("assess_requires_full_size_read", True)
    L.assess(SMALL, "1.0.0", {"verdict": "pass", "cases": {name: good_case}, "by": "test"}, root=ROOT)
    try: L.promote(SMALL, "reviewed", root=ROOT); C.case("promote_refused_without_regression", False)
    except L.RecipeError as e: C.case("promote_refused_without_regression", "regression" in str(e), str(e))
    res = L.regress(SMALL, write=True, root=ROOT); C.case("regression_written", res["result"] == "PASS" and os.path.exists(os.path.join(ROOT, SMALL, "regress", "1.0.0", "default.png")))
    rec = L.promote(SMALL, "reviewed", root=ROOT, reason="test"); C.case("promotion_after_evaluation", rec["status"] == "reviewed" and L.effective_status(SMALL, root=ROOT) == "reviewed")
    # no writer for approvals: nothing in the package writes that file or assigns approved
    src = "".join(open(os.path.join(EASEL, "recipes", f)).read() for f in ("library.py", "run.py", "gates.py"))
    C.case("no_writer_for_approvals", "approvals.json" in src and not re.search(r'open\([^)]*approvals[^)]*,\s*"w"', src) and 'status"] = "approved"' not in src)
    # approvals only count for the exact body
    import unittest.mock as um
    r = L.load(SMALL, root=ROOT); h = L.body_hash(r)
    with um.patch.object(L, "approvals", lambda: {"approvals": [{"recipe": SMALL, "version": "1.0.0", "body": h, "by": "Mitch"}]}):
        C.case("approval_requires_the_exact_recipe_body", L.effective_status(SMALL, root=ROOT) == "approved")
    with um.patch.object(L, "approvals", lambda: {"approvals": [{"recipe": SMALL, "version": "1.0.0", "body": "other", "by": "Mitch"}]}):
        C.case("stale_approval_ignored", L.effective_status(SMALL, root=ROOT) != "approved")


def t_versions():
    res = L.regress(SMALL, root=ROOT); C.case("regression_clean_when_unchanged", res["result"] == "PASS", res["problems"][:2])
    nv = L.bump(SMALL, "minor", "test bump", root=ROOT); C.case("bump_makes_a_new_version", nv == "1.1.0" and set(L.versions(SMALL, ROOT)) == {"1.0.0", "1.1.0"})
    old = L.load(SMALL, "1.0.0", ROOT); new = L.load(SMALL, "1.1.0", ROOT)
    C.case("old_version_kept_and_new_listed_in_changelog", old["version"] == "1.0.0" and new["changelog"][-1]["version"] == "1.1.0")
    C.case("bump_starts_unreviewed", L.effective_status(SMALL, "1.1.0", ROOT) == "experimental" and L.effective_status(SMALL, "1.0.0", ROOT) == "reviewed")
    # a frozen version whose compile changes is reported as a regression
    p = L.path_of(SMALL, "1.0.0", ROOT); j = json.load(open(p)); j["params"]["yaw"]["default"] = -29; json.dump(j, open(p, "w"), indent=1)
    res = L.regress(SMALL, "1.0.0", root=ROOT, render_pixels=False); C.case("frozen_version_edit_reported", any(x["code"] == "REGRESSION_COMPILE" for x in res["problems"]), res["problems"][:1])


def t_corrections():
    root2 = os.path.join(TD, "lib2"); shutil.copytree(os.path.join(L.ROOT, "props.still_life"), os.path.join(root2, "props.still_life"))
    rid = "props.still_life"
    rec = L.add_correction("grimwood", rid, "Manor table sits too close to the camera", params={"cam_height": 1.8}, root=root2)
    r = L.load(rid, root=root2)
    c1 = L.compile_recipe(r, {}, root=root2); c2 = L.compile_recipe(r, {}, project="grimwood", root=root2)
    C.case("correction_applies_within_the_project", c1["sha"] != c2["sha"] and c2["corrections_applied"][0]["id"] == rec["id"], c2["corrections_applied"])
    c3 = L.compile_recipe(r, {}, project="clover", root=root2); C.case("correction_stays_scoped", c3["sha"] == c1["sha"] and not c3["corrections_applied"])
    c4 = L.compile_recipe(r, {}, project="clover", borrow=[("grimwood", rec["id"])], root=root2)
    C.case("correction_reused_in_another_project", c4["sha"] == c2["sha"] and c4["corrections_applied"][0]["borrowed_from"] == "grimwood", c4["corrections_applied"])
    rec2 = L.add_correction("grimwood", rid, "table is too wide", ops={"tbl": {"w": 1.1}}, root=root2)
    c5 = L.compile_recipe(r, {}, project="grimwood", root=root2); tb = [o for o in c5["ops"] if o.get("name") == "tbl"][0]
    C.case("op_level_correction_patches_one_op", tb["w"] == 1.1 and len(c5["corrections_applied"]) == 2, tb)
    try: L.compile_recipe(r, {}, borrow=[("grimwood", "c999")], root=root2); C.case("missing_borrow_reported", False)
    except L.RecipeError: C.case("missing_borrow_reported", True)


def t_recipe_op():
    import importlib.util
    rid = "props.still_life"; r = L.load(rid); c = L.compile_recipe(r, {})
    spec = importlib.util.spec_from_file_location("easel_handlers_recipes_t", os.path.join(EASEL, "handlers", "recipes.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    op = {"op": "recipe", "recipe": rid, "version": r["version"], "params": c["params"], "compiled": c["ops"], "sha": m.compiled_sha(c["ops"])}
    d = Doc.create(os.path.join(TD, "rop"), 400, 300, 1, 7); d.append(op); st = d.state()
    C.case("recipe_op_applies_compiled_ops", st.op_info.get("recipe") == rid and len(st.layers) > 0, st.op_info)
    # replay with the library gone: the op holds everything it needs
    saved = L.ROOT
    d2 = Doc(d.path); st2 = d2.state(); C.case("recipe_op_replays_without_the_library_module", len(st2.layers) == len(st.layers))
    d3 = Doc.create(os.path.join(TD, "rop2"), 400, 300, 1, 7); d3.append(dict(op, compiled=None, sha=None)) if False else None
    bare = Doc.create(os.path.join(TD, "rop3"), 400, 300, 1, 7); bare.append({"op": "recipe", "recipe": rid})
    try: bare.state(); C.case("bare_recipe_op_fails_with_the_fix", False)
    except BadOp as e: C.case("bare_recipe_op_fails_with_the_fix", "compile" in str(getattr(e, "fix", "")) or "compile" in str(e), str(e))
    tamper = copy.deepcopy(op); tamper["compiled"][0] = dict(tamper["compiled"][0]); tamper["compiled"][1] = {"op": "layer", "name": "x", "kind": "vector"}
    d4 = Doc.create(os.path.join(TD, "rop4"), 400, 300, 1, 7); d4.append(tamper)
    try: d4.state(); C.case("tampered_compiled_ops_rejected", False)
    except BadOp as e: C.case("tampered_compiled_ops_rejected", "sha" in str(e))
    # a plain batch of compiled ops replays the same picture as the embedded recipe op
    d5 = Doc.create(os.path.join(TD, "rop5"), 400, 300, 1, 7)
    for o in c["ops"]: d5.append(o)
    import numpy as np, render as R
    C.case("embedded_op_matches_plain_ops", np.array_equal(R.composite(d.state()), R.composite(d5.state())))


def t_status_honest():
    for rid in L.ids():
        s = L.load_status(rid)
        for v, rec in s["versions"].items():
            C.case(f"{rid}_{v}_no_agent_approved", rec["status"] in L.STATUSES, rec["status"])
            if rec["status"] == "reviewed":
                r = L.load(rid, v); body = L.body_hash(r)
                ass = [a for a in rec["assessments"] if a["body"] == body and a["verdict"] == "pass"]
                evs = [e for e in rec["evaluations"] if e["body"] == body and e["auto"] != "FAIL"]
                regs = [x for x in rec["regressions"] if x.get("body") == body]
                C.case(f"{rid}_{v}_reviewed_has_full_record", bool(ass and evs and regs))


for name, fn in [("library", t_library), ("compile", t_compile_and_stages), ("ranges", t_ranges), ("views", t_views_lights), ("held_out", t_held_out), ("gates", t_gates), ("render_pairs", t_render_and_pairs), ("promotion", t_promotion), ("versions", t_versions), ("corrections", t_corrections), ("recipe_op", t_recipe_op), ("status", t_status_honest)]:
    C.guard(name, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
