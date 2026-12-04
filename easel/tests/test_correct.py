#!/usr/bin/env python3
"""Phase 12: critique ranking and the correction planner. Planted faults on Vesna's portrait and small built documents, plus the benchmark's real cases.
One JSON verdict. Portrait cases use ppu 1 so a run stays near a few minutes."""
import hashlib, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, run_json, scratch  # noqa: E402
import core, depend  # noqa: E402
from core import Doc  # noqa: E402
import numpy as np  # noqa: E402
import render as R  # noqa: E402
import critique as CR, correct as CC  # noqa: E402

C = Cases("easel.test_correct")
TD = scratch("easel_correct_")
EX = os.path.join(EASEL, "examples")
CLI = os.path.join(EASEL, "easel.py")
HERO = os.path.join(EX, "vesna", "portrait", "vesna_hero_3q_right.ops.jsonl")
counter = [0]


def build(ops_path, w, h, ppu, seed):
    counter[0] += 1
    d = Doc.create(os.path.join(TD, f"b{counter[0]}"), w, h, ppu, seed)
    for line in open(ops_path):
        line = line.strip()
        if line and not line.startswith("#"): d.append(json.loads(line))
    return d


def copy_doc(d):
    counter[0] += 1
    p = os.path.join(TD, f"c{counter[0]}.easel"); shutil.copytree(d.path, p)
    return Doc(p)


def log_bytes(d): return open(d.p("log.jsonl"), "rb").read(), open(d.p("refs.json"), "rb").read()


def rid_of(d, kind="portrait"): return next(r["id"] for r in reversed(d.effective()[0]) if r["op"].get("op") == kind)


def plant(d, setp, force=False): return depend.update(d, dict({"op": "update", "target": rid_of(d), "set": setp}, **({"force": True} if force else {})))


def by_code(findings): return {f["code"]: f for f in findings}


def crop_hash(st, box):
    pm = R.composite(st); x, y, w, h = [int(v * st.ppu) for v in box]
    return hashlib.sha1(np.round(pm[y:y + h, x:x + w] * 255).astype(np.uint8).tobytes()).hexdigest()


FAST = os.environ.get("EASEL_TEST_FAST") == "1"   # selftest --fast: only the small-document critique and repair pipeline (the portrait cases build Vesna, which is the slow part)
BASE = None if FAST else build(HERO, 800, 1000, 1.0, 7)
MODEL = None if FAST else CR.build_model(BASE, BASE.state())
BRIEF = json.load(open(os.path.join(EX, "briefs", "vesna.brief.json")))
FACE_BOX = (290, 180, 260, 320)
CTX = {"model": MODEL, "brief": BRIEF}


# ---------------------------------------------------------------------------- ranking and classes
def ranking_by_consequence():
    leaves = [CR.finding("ORPHAN_FRAGMENT", "t", f"leaf {i}", item=f"leaf_{i}", region="detail", cls=CR.DEFINITE, magnitude=1.0, confidence=1.0, where=f"leaf_{i}") for i in range(200)]
    face = CR.finding("PORTRAIT_BROW_HIDDEN", "t", "small", item="face_x", region="face", cls=CR.AESTHETIC, magnitude=0.0, confidence=0.0, where="face_x")
    r = CR.rank(leaves + [face])
    C.case("face_outranks_two_hundred_perfectly_loud_leaves", r[0]["code"] == "PORTRAIT_BROW_HIDDEN", [f["code"] for f in r[:3]])
    C.case("repeats_do_not_add_rank", len([f for f in r if f["code"] == "ORPHAN_FRAGMENT"]) == 200 and CR.rank([CR.finding("ORPHAN_FRAGMENT", "t", "x", item="same", region="detail", magnitude=1.0, confidence=1.0, where="same") for _ in range(50)])[0]["instances"] == 50, "merged per signature")
    worst_bg = CR.consequence({"region": "background", "magnitude": 1.0, "confidence": 1.0, "class": CR.DEFINITE})
    best_face = CR.consequence({"region": "face", "magnitude": 0.0, "confidence": 0.0, "class": CR.AESTHETIC})
    C.case("tier_floors_guarantee_face_above_background", best_face > worst_bg, (best_face, worst_bg))
    d = copy_doc(BASE)
    plant(d, {"overrides": {"vesna_iris_l": {"shape": {"type": "ellipse", "c": [486, 345], "r": 42}}}}, force=True)
    d2 = copy_doc(d)
    for i in range(30):
        d2.append({"op": "layer", "name": "foliage", "kind": "vector"} if i == 0 else {"op": "shape", "layer": "foliage", "id": f"leaf_{i}", "shape": {"type": "ellipse", "c": [30 + i * 24, 960], "r": [10, 6]}, "fill": "#c0ff30", "line": None})
    rr = CR.run(d2, os.path.join(TD, "leaf_r"), model=MODEL, request_review=False)
    top = rr["findings"][0]
    C.case("end_to_end_iris_error_ranks_above_loud_foliage", top["region"] == "face" and top["class"] == CR.DEFINITE, f"top {top['code']} {top['region']}")
    C.case("each_finding_has_evidence_confidence_class", all(f["evidence"] is not None and 0 <= f["confidence"] <= 1 and f["class"] in (CR.DEFINITE, CR.SUSPECT, CR.AESTHETIC) and f["confidence_basis"] for f in rr["findings"]), len(rr["findings"]))
    C.case("next_correction_has_top_three_with_crops", len(rr["next_correction"]["top"]) == 3 and all(os.path.exists(os.path.join(os.path.join(TD, "leaf_r"), t["crop"])) for t in rr["next_correction"]["top"] if t.get("crop")) and rr["next_correction"]["top"][0]["crop"], rr["next_correction"]["top"][0])
    vp = build(os.path.join(EX, "vesna", "vesna_portrait_v1.ops.jsonl"), 720, 900, 1.5, 7)
    r3 = CR.run(vp, os.path.join(TD, "vp_r"), request_review=False, sources=("engine",), save_as_latest=False)
    cls = {f["code"]: f["class"] for f in r3["findings"]}
    C.case("tool_severity_does_not_decide_class_LINE_NO_HIERARCHY_is_aesthetic", cls.get("LINE_NO_HIERARCHY") == CR.AESTHETIC or "LINE_NO_HIERARCHY" not in cls, cls.get("LINE_NO_HIERARCHY"))


def clean_documents_stay_quiet():
    f0, cov, _, _ = CR.evaluate(BASE, BASE.state(), {"model": MODEL}, sources=CR.FAST)
    conf = [x for x in f0 if x["class"] == CR.DEFINITE and x["confidence"] >= .6]
    C.case("clean_hero_no_confident_definite_errors", not conf, [(x["code"], x["where"]) for x in conf])
    for name, w, h in (("vesna_front", 800, 1000), ("vesna_3q_left", 800, 1000)):
        d = build(os.path.join(EX, "vesna", "portrait", name + ".ops.jsonl"), w, h, 1.0, 7)
        f, cov, _, _ = CR.evaluate(d, d.state(), {"model": CR.build_model(d, d.state())}, sources=CR.FAST)
        conf = [x for x in f if x["class"] == CR.DEFINITE and x["confidence"] >= .6]
        C.case(f"clean_{name}_no_confident_definite_errors", not conf, [(x["code"], x["where"]) for x in conf])
    C.case("coverage_says_what_did_not_run", cov["brief"]["status"] == "UNMEASURED", cov["brief"])


# ---------------------------------------------------------------------------- brief, model, previous, review
def brief_model_previous():
    d = copy_doc(BASE); plant(d, {"palette": {"iris": "#7a4a1a"}})
    r = CR.run(d, os.path.join(TD, "br"), model=MODEL, brief=BRIEF, vs=BASE.head, request_review=False)
    codes = by_code(r["findings"])
    C.case("brief_wrong_eye_colour_found", "BRIEF_COLOUR" in codes, list(codes)[:8])
    C.case("model_colour_drift_found", "MODEL_COLOUR" in codes, list(codes)[:8])
    C.case("brief_table_item_by_item", len(r["brief"]) >= 5 and any(x["status"] == "unverified" for x in r["brief"]) and any(x["status"] in ("present", "met") for x in r["brief"]), r["brief"][:4])
    C.case("worse_than_before_detected", r["previous"]["worse_than_before"] and r["previous"]["new_definite"] >= 1, {k: r["previous"][k] for k in ("new_definite", "resolved_definite", "worse_than_before")})
    d2 = copy_doc(BASE); plant(d2, {"palette": {"hair": "#ff5fa8"}})
    f2, _, _, _ = CR.evaluate(d2, d2.state(), {"brief": BRIEF}, sources=("brief",))
    C.case("prohibited_bright_pink_hair_found", "BRIEF_PROHIBITED" in by_code(f2), list(by_code(f2)))
    missing = dict(MODEL, parts=dict(MODEL["parts"], extra_part={"c": [0, 0], "size": [.1, .1], "area": .01, "colour": None}))
    f3, _, _, _ = CR.evaluate(BASE, BASE.state(), {"model": missing}, sources=("model",))
    C.case("model_missing_part_found", "MODEL_PART_MISSING" in by_code(f3), list(by_code(f3)))
    good = dict(MODEL); shifted = copy_doc(BASE); plant(shifted, {"neck_len": 1.0})
    f4, _, _, _ = CR.evaluate(shifted, shifted.state(), {"model": good}, sources=("model",))
    C.case("model_finds_body_drift_portrait_checks_miss", "MODEL_PART_MOVED" in by_code(f4), [(x["code"], x["where"]) for x in f4][:6])


def review_loop():
    d = copy_doc(BASE)
    out = os.path.join(TD, "review")
    r = CR.run(d, out, model=MODEL, budget=9)
    req = json.load(open(os.path.join(out, "review_request.json")))
    C.case("request_names_pages_and_section44_questions", len(req["questions"]) == len(CR.QUESTIONS) and all(os.path.exists(os.path.join(out, p)) for p in req["read_order"]) and "Read, in order" in req["prompt"], req["prompt"][:200])
    page = req["read_order"][1]
    good = {"reviewer": "test", "head": d.head, "answers": [{"question": "reads", "answer": "yes", "pages": [page], "note": "reads at thumbnail"}],
            "findings": [{"code": "VR_HAND_FUSED", "class": "definite", "region": "hand", "detail": "the fingers merge", "confidence": .7, "evidence": "fingers overlap in the crop", "page": page, "at": [400, 600], "suggested_correction": "redraw the grip"}]}
    v = CR.accept_review(d, good)
    C.case("review_stored", v["result"] in ("PASS", "WARN") and v["stored"], v)
    C.case("unanswered_questions_are_listed", "anatomy" in v["unanswered"], v["unanswered"])
    r2 = CR.run(d, out + "2", model=MODEL, request_review=False)
    C.case("reviewed_finding_joins_ranking_near_top", "VR_HAND_FUSED" in [f["code"] for f in r2["findings"][:3]], [f["code"] for f in r2["findings"][:5]])
    bad = json.loads(json.dumps(good)); bad["findings"][0]["score"] = 8
    C.case("numeric_score_refused", CR.accept_review(d, bad)["result"] == "FAIL")
    bad2 = json.loads(json.dumps(good)); bad2["findings"][0]["page"] = "pages/invented.png"
    C.case("page_not_in_the_request_refused", CR.accept_review(d, bad2)["result"] == "FAIL")
    bad3 = json.loads(json.dumps(good)); del bad3["findings"][0]["evidence"]
    C.case("finding_without_evidence_refused", CR.accept_review(d, bad3)["result"] == "FAIL")
    d3 = copy_doc(d); plant(d3, {"expression": {"smile": .1}})
    st = CR.accept_review(d3, good)
    C.case("stale_review_flagged", any(p["code"] == "REVIEW_STALE" for p in st["problems"]), st["problems"])


# ---------------------------------------------------------------------------- correction: planted root causes on Vesna
def run_case(d, name, **kw):
    return CC.run(d, kw.pop("fid", "top"), out_dir=os.path.join(TD, "fix_" + name), ctx=dict(CTX), **kw)


def repairs():
    # 1 neckline, with an intended dip change that must survive
    d = copy_doc(BASE); plant(d, {"garment": {"side": .95, "dip": .7}})
    logs = log_bytes(d); st_b = d.state(); facehash = crop_hash(st_b, FACE_BOX)
    r = run_case(d, "side")
    C.case("neckline_cause_not_symptom", r["outcome"] == "repaired" and r["root_cause"]["code"] == "RECIPE_PARAM" and "garment.side" in r["root_cause"]["root"], r.get("root_cause"))
    spec = next(x["op"] for x in reversed(d.effective()[0]) if x["op"].get("op") == "portrait")
    C.case("smallest_fix_only_the_causing_parameter_changed", spec["garment"].get("side") == .5 and spec["garment"].get("dip") == .7, spec.get("garment"))
    a = r["attempts"][-1]
    C.case("closure_matches_pixels_and_face_preserved", a["containment"]["outside_px"] == 0 and crop_hash(d.state(), FACE_BOX) == facehash and "face" not in a["changed_by_tier"], (a["containment"], a["changed_by_tier"]))
    C.case("crop_and_full_rendered", os.path.exists(a["images"]["crop"]) and os.path.exists(a["images"]["full"]), a["images"])
    C.case("ledger_stores_the_correction_and_it_holds", CC.status(d)["corrections"] and all(x["holds"] for x in CC.status(d)["corrections"]))
    C.case("original_finding_gone_from_critique", "PORTRAIT_NECKLINE_STERNUM" not in by_code(CR.evaluate(d, d.state(), CTX, sources=CR.FAST)[0]))
    # 2 garment too tight: torso exposed
    d = copy_doc(BASE); plant(d, {"garment": {"ease": -.25}})
    r = run_case(d, "ease")
    C.case("torso_exposed_traced_to_ease", r["outcome"] == "repaired" and "garment.ease" in r["root_cause"]["root"] and r["finding"]["code"] in ("PORTRAIT_TORSO_EXPOSED", "MODEL_PART_MOVED", "MODEL_PART_SIZE", "GARMENT_CLIP"), r.get("finding"))
    # 3 per-item override dragged the iris out of the eye
    d = copy_doc(BASE); plant(d, {"overrides": {"vesna_iris_l": {"shape": {"type": "ellipse", "c": [486, 345], "r": 42}}}}, force=True)
    r = run_case(d, "iris")
    C.case("iris_traced_to_the_override", r["outcome"] == "repaired" and r["root_cause"]["code"] == "RECIPE_OVERRIDE", (r.get("finding"), r.get("root_cause")))
    C.case("override_really_gone", not next(x["op"] for x in reversed(d.effective()[0]) if x["op"].get("op") == "portrait").get("overrides"), "overrides cleared")
    # 4 palette: every iris mark follows one entry
    d = copy_doc(BASE); plant(d, {"palette": {"iris": "#7a4a1a"}})
    r = run_case(d, "palette")
    C.case("eye_colour_traced_to_palette_entry", r["outcome"] == "repaired" and r["root_cause"]["code"] == "RECIPE_PALETTE", r.get("root_cause"))
    # 5 neck length moves everything below it
    d = copy_doc(BASE); plant(d, {"neck_len": 1.0})
    r = run_case(d, "neck")
    C.case("body_drift_traced_to_neck_length_not_each_part", r["outcome"] == "repaired" and "neck_len" in r["root_cause"]["root"], r.get("root_cause"))


def transactions_and_guards():
    d = copy_doc(BASE); plant(d, {"garment": {"side": .95}})
    logs = log_bytes(d); head = d.head
    breaking = {"label": "fixes the neckline, breaks the bodice", "updates": [{"recipe": "portrait", "name": "vesna", "set": {"garment": {"side": .5, "ease": -.25}}}]}
    r = CC.run(d, "top", out_dir=os.path.join(TD, "fix_break"), ctx=dict(CTX), fix=breaking, max_attempts=1)
    C.case("regression_causes_rollback", r["attempts"][0]["decision"] == "rollback" and any("new definite" in x for x in r["attempts"][0]["reasons"]), r["attempts"][0].get("reasons"))
    C.case("rollback_leaves_log_and_head_byte_identical", log_bytes(d) == logs and d.head == head and r["head_after"] == head, r["head_after"])
    C.case("failed_local_patch_escalates", r["outcome"] == "escalated" and r["escalation"]["action"] == "reconstruct", r.get("outcome"))
    # partial improvement kept on a branch
    d = copy_doc(BASE); plant(d, {"garment": {"side": .95}})
    half = {"label": "halfway", "updates": [{"recipe": "portrait", "name": "vesna", "set": {"garment": {"side": .72}}}]}
    r = CC.run(d, "top", out_dir=os.path.join(TD, "fix_half"), ctx=dict(CTX), fix=half, max_attempts=1)
    a = r["attempts"][0]
    C.case("partial_improvement_rolled_back_and_kept_on_a_branch", a["decision"] == "partial" and a.get("kept_on_branch") and a["kept_on_branch"] in d.refs["branches"] and d.refs["head"] == "main", a)
    if a.get("kept_on_branch"):
        C.case("branch_holds_the_alternative", d.state(d.refs["branches"][a["kept_on_branch"]]).portraits["vesna"]["spec"]["garment"]["side"] == .72)
    # masking is refused
    for name, fix in (("new_polygon", {"ops": [{"op": "shape", "layer": "dress", "id": "patch", "shape": {"type": "poly", "points": [[300, 800], [500, 800], [500, 900], [300, 900]]}, "fill": "#232042"}]}),
                      ("free_clip_polygon", {"updates": [{"target": "vesna_dress", "set": {"clip": {"poly": [[0, 0], [10, 0], [10, 10]]}}}]})):
        d2 = copy_doc(BASE); plant(d2, {"garment": {"side": .95}}); logs2 = log_bytes(d2)
        r = CC.run(d2, "top", out_dir=os.path.join(TD, "fix_mask"), ctx=dict(CTX), fix=fix)
        C.case(f"masking_refused_{name}", r["outcome"] == "refused" and r["problems"][0]["code"] == "CORRECTION_MASK_REFUSED" and log_bytes(d2) == logs2, r["problems"][0]["detail"])
    # patches piled up: the planner stops patching
    d3 = copy_doc(BASE)
    plant(d3, {"overrides": {"vesna_iris_l": {"shape": {"type": "ellipse", "c": [486, 345], "r": 42}}, "vesna_arm_near": {"fill": "#fbe2d0"}, "vesna_arm_far": {"fill": "#fbe2d0"}, "vesna_lip_upper": {"fill": "#c9506b"}}}, force=True)
    r = run_case(d3, "pile")
    C.case("patch_pile_escalates_before_patching", r["outcome"] == "escalated" and not r["attempts"] and r["escalation"]["executable"], (r.get("escalation") or {}).get("why"))
    r = run_case(d3, "pile2", reconstruct=True)
    C.case("reconstruct_rebuilds_from_the_recipe_and_verifies", r["outcome"] == "reconstructed" and not next(x["op"] for x in reversed(d3.effective()[0]) if x["op"].get("op") == "portrait").get("overrides"), r.get("attempts"))
    # the same fix repeated without holding
    d4 = copy_doc(BASE); plant(d4, {"garment": {"side": .95}})
    live = CR.evaluate(d4, d4.state(), CTX, sources=CR.FAST)[0]
    top = next(f for f in live if f["class"] == CR.DEFINITE)
    CR.save_ledger(d4, [{"signature": top["signature"], "head_after": "x"}, {"signature": top["signature"], "head_after": "y"}])
    r = run_case(d4, "rep")
    C.case("problem_that_keeps_coming_back_escalates", r["outcome"] == "escalated", r.get("outcome"))
    # a later edit undoes a correction
    d5 = copy_doc(BASE); plant(d5, {"garment": {"side": .95}})
    run_case(d5, "lost")
    plant(d5, {"garment": {"side": .96}})
    rr = CR.run(d5, os.path.join(TD, "lost_r"), model=MODEL, request_review=False)
    C.case("later_edit_that_undoes_a_correction_is_reported", "CORRECTION_LOST" in by_code(rr["findings"]), list(by_code(rr["findings"]))[:8])


# ---------------------------------------------------------------------------- small built documents: contact, shading, garment, light, material
def simple_doc():
    counter[0] += 1
    d = Doc.create(os.path.join(TD, f"s{counter[0]}"), 300, 300, 2, 3)
    ops = [{"op": "palette", "colors": {"ink": "#1d1520", "skin": "#e3b48c", "skin2": "#a0602c", "shade": "#b07a5a", "cloth": "#334488", "paper": "#ffffff"}}]
    for L in ("bg", "body", "shade", "cloth", "arm"): ops.append({"op": "layer", "name": L, "kind": "vector"})
    ops += [{"op": "entity", "id": "c", "kind": "character"}, {"op": "entity", "id": "c.torso", "kind": "body_part", "parent": "c", "material": "skin"}, {"op": "entity", "id": "c.head", "kind": "body_part", "parent": "c", "material": "skin"},
            {"op": "entity", "id": "c.arm", "kind": "body_part", "parent": "c", "material": "skin"}, {"op": "entity", "id": "c.dress", "kind": "garment", "parent": "c"}, {"op": "entity", "id": "c.face", "kind": "feature", "parent": "c.head"},
            {"op": "relate", "a": "c.arm", "rel": "attached_to", "b": "c.torso"}, {"op": "relate", "a": "c.head", "rel": "attached_to", "b": "c.torso"}, {"op": "relate", "a": "c.dress", "rel": "covers", "b": "c.torso"}]
    ops += [{"op": "shape", "layer": "bg", "id": "paper", "shape": {"type": "rect", "xywh": [0, 0, 300, 300]}, "fill": "paper", "line": None},
            {"op": "shape", "layer": "body", "id": "torso", "entity": "c.torso", "role": "base", "shape": {"type": "rect", "xywh": [100, 120, 100, 150]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "body", "id": "head", "entity": "c.head", "role": "base", "shape": {"type": "ellipse", "c": [150, 80], "r": 42}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "body", "id": "face", "entity": "c.face", "role": "base", "shape": {"type": "ellipse", "c": [150, 82], "r": 18}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "arm", "id": "arm", "entity": "c.arm", "role": "base", "shape": {"type": "poly", "points": [[60, 130], [96, 130], [96, 230], [60, 230]]}, "fill": "skin", "line": None}]
    for o in ops: d.append(o)
    return d


def small_builds():
    d = simple_doc(); s0 = d.state()
    f, cov, _, _ = CR.evaluate(d, s0, {}, sources=("geometry", "lighting"))
    gaps = [x for x in f if x["code"] == "CONTACT_GAP"]
    C.case("contact_gap_between_declared_attached_parts_found", gaps and gaps[0]["entity"] == "c.arm", [(x["code"], x["where"]) for x in f])
    r = CC.run(d, "CONTACT_GAP", out_dir=os.path.join(TD, "fix_gap"), ctx={})
    C.case("contact_gap_repaired_by_moving_the_part", r["outcome"] == "repaired" and r["root_cause"]["code"] == "PLACEMENT" and r["attempts"][-1]["containment"]["outside_px"] == 0, (r.get("root_cause"), r.get("outcome")))
    # shade that left its form: bound to the owner, not hidden
    d = simple_doc(); d.append({"op": "shape", "layer": "shade", "id": "arm_shade", "entity": "c.arm", "role": "shade", "owner": "arm", "shape": {"type": "rect", "xywh": [55, 180, 100, 60]}, "fill": "shade", "line": None})
    r = CC.run(d, "SCENE_SHADE_ESCAPE", out_dir=os.path.join(TD, "fix_shade"), ctx={})
    C.case("shade_spill_bound_to_owner_by_clip", r["outcome"] == "repaired" and r["root_cause"]["code"] == "SHADE_UNBOUND" and d.state().find_item("arm_shade")[1]["spec"].get("clip") == "arm", (r.get("outcome"), r.get("finding", {}).get("code"), r.get("attempts", [{}])[-1].get("reasons")))
    # garment wider than its body
    d = simple_doc(); d.append({"op": "shape", "layer": "cloth", "id": "dress", "entity": "c.dress", "role": "base", "shape": {"type": "rect", "xywh": [0, 150, 300, 150]}, "fill": "cloth", "line": None})
    f = by_code(CR.evaluate(d, d.state(), {}, sources=("geometry",))[0])
    C.case("planted_garment_clip_found", "GARMENT_CLIP" in f, list(f))
    # body painted over the garment
    d = simple_doc(); d.append({"op": "shape", "layer": "cloth", "id": "dress", "entity": "c.dress", "role": "base", "shape": {"type": "rect", "xywh": [95, 150, 110, 60]}, "fill": "cloth", "line": None})
    d.append({"op": "shape", "layer": "arm", "id": "torso_patch", "entity": "c.torso", "role": "base", "shape": {"type": "rect", "xywh": [95, 150, 110, 60]}, "fill": "skin", "line": None})
    f = by_code(CR.evaluate(d, d.state(), {}, sources=("geometry",))[0])
    C.case("body_painted_over_its_garment_found", "GARMENT_UNDER_BODY" in f, list(f))
    # shading on the wrong side of one form
    d = simple_doc()
    shades = [("torso_s", "c.torso", "torso", [100, 200, 100, 70]), ("head_s", "c.head", "head", [108, 88, 84, 34]), ("arm_s", "c.arm", "arm", [60, 190, 36, 40])]
    for iid, e, o, xywh in shades:
        d.append({"op": "shape", "layer": "shade", "id": iid, "entity": e, "role": "shade", "owner": o, "shape": {"type": "rect", "xywh": xywh}, "fill": "shade", "line": None})
    f0 = by_code(CR.evaluate(d, d.state(), {}, sources=("lighting",))[0])
    C.case("consistent_shading_is_quiet", "LIGHT_CONTRADICTION" not in f0, list(f0))
    d.append({"op": "entity", "id": "c.leg", "kind": "body_part", "parent": "c"}); d.append({"op": "shape", "layer": "body", "id": "leg", "entity": "c.leg", "role": "base", "shape": {"type": "rect", "xywh": [210, 150, 40, 120]}, "fill": "skin", "line": None})
    d.append({"op": "shape", "layer": "shade", "id": "leg_s", "entity": "c.leg", "role": "shade", "owner": "leg", "shape": {"type": "rect", "xywh": [210, 150, 40, 20]}, "fill": "shade", "line": None})
    f1 = by_code(CR.evaluate(d, d.state(), {}, sources=("lighting",))[0])
    C.case("planted_light_contradiction_found", "LIGHT_CONTRADICTION" in f1 and f1["LIGHT_CONTRADICTION"]["entity"] == "c.leg", list(f1))
    d = simple_doc(); depend.update(d, {"op": "update", "target": "arm", "set": {"fill": "#a0602c"}})
    r = CC.run(d, "MATERIAL_MISMATCH", out_dir=os.path.join(TD, "fix_mat"), ctx={})
    C.case("one_material_two_colours_found_and_repainted", r["outcome"] == "repaired" and r["finding"]["code"] == "MATERIAL_MISMATCH", (r.get("outcome"), r.get("finding")))


# ---------------------------------------------------------------------------- real benchmark cases
def benchmark_cases():
    kai = build(os.path.join(EX, "kai", "kai_anime_v3.ops.jsonl"), 320, 420, 2, 31)
    r = CR.run(kai, os.path.join(TD, "kai_r"), case="R01", request_review=False)
    C.case("R01_rear_hips_found", r["findings"][0]["code"] == "FACING_MISMATCH", r["findings"][0]["code"])
    fx = CC.run(kai, "top", out_dir=os.path.join(TD, "kai_fix"), report=r)
    C.case("R01_repaired_by_declaring_facing", fx["outcome"] == "repaired" and fx["root_cause"]["code"] == "FACING_UNDECLARED", (fx.get("outcome"), fx.get("attempts", [{}])[-1].get("reasons")))
    C.case("R01_facing_mismatch_gone_after", "FACING_MISMATCH" not in by_code(CR.evaluate(kai, kai.state(), {}, sources=("engine",))[0]))
    C.case("R01_feet_keep_their_direction", all(abs(kai.state().figures["kai"]["meta"]["yaw"][k]) > 40 for k in ("foot_n", "foot_f")), kai.state().figures["kai"]["meta"]["yaw"])
    authored = build(os.path.join(EX, "vesna", "vesna_authored_v1.ops.jsonl"), 720, 900, 1.5, 7)
    r = CR.run(authored, os.path.join(TD, "aut_r"), case="R06", request_review=False)
    C.case("R06_neckline_flagged_by_case_check_not_engine", any(f["code"].startswith("CASE_R06") for f in r["findings"]), [f["code"] for f in r["findings"][:6]])
    logs = log_bytes(authored)
    fx = CC.run(authored, "CASE_R06_NECKLINE_SHAPE", out_dir=os.path.join(TD, "aut_fix"), report=r)
    C.case("R06_handplaced_gown_escalates_and_nothing_is_painted", fx["outcome"] in ("escalated", "no_plan") and fx.get("escalation") and fx["escalation"]["action"] == "reconstruct" and "hand-placed" in " ".join(fx["escalation"]["steps"]) and log_bytes(authored) == logs and "gown" in " ".join(fx["escalation"]["steps"]), fx.get("escalation"))
    # R05: the blob body is a known blind spot; the honest result is that nothing confident is claimed
    v1 = build(os.path.join(EX, "vesna", "vesna_v1.ops.jsonl"), 320, 520, 2, 7)
    r = CR.run(v1, os.path.join(TD, "v1_r"), case="R05", request_review=False)
    C.case("R05_blob_body_not_claimed_as_found_automatically_blind_spot_recorded", not [f for f in r["findings"] if f["class"] == CR.DEFINITE and f["confidence"] >= .6] and all(s["status"] == "PASS" for s in r["case"]), r["case"])


def cli_and_compat():
    d = copy_doc(BASE); plant(d, {"garment": {"side": .95}})
    with open(os.path.join(TD, "m.json"), "w") as f: json.dump(MODEL, f)
    rc, out, _ = run_json(CLI, "critique", d.path, "--out", os.path.join(TD, "cli"), "--no-review", "--model", os.path.join(TD, "m.json"))
    C.case("cli_critique_compact", out["counts"]["definite"] >= 1 and out["findings"][0]["id"] == "F1" and out["next_correction"]["sheet"], out.get("counts"))
    rc, out, _ = run_json(CLI, "correct", d.path, "--finding", "F1", "--dry-run", "--out", os.path.join(TD, "cli2"))
    C.case("cli_correct_dry_run_changes_nothing", out["outcome"] == "planned" and out["doc_changed"] is False and out["preview"]["affected_ops"], out.get("preview"))
    rc, out, _ = run_json(CLI, "correct", d.path, "--finding", "F1", "--out", os.path.join(TD, "cli3"))
    C.case("cli_correct_repairs", out["outcome"] == "repaired", out.get("outcome"))
    rc, out, _ = run_json(CLI, "corrections", d.path)
    C.case("cli_corrections_lists_it", out["corrections"] and out["corrections"][0]["holds"], out.get("corrections"))
    svg = os.path.join(TD, "x.svg")
    open(svg, "w").write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M1 1 L9 1 L9 9 Z" fill="#000"/></svg>')
    C.case("pen_critique_lint_still_reachable_through_easel_critique", "stats" in CR.lint(svg, {"#000000"}) or "problems" in CR.lint(svg, {"#000000"}))
    import check as CK
    probs, _ = CK.run(BASE, BASE.state())
    C.case("check_still_runs_with_easel_critique_on_the_path", isinstance(probs, list))


for name, fn in (("ranking_by_consequence", ranking_by_consequence), ("clean_documents_stay_quiet", clean_documents_stay_quiet), ("brief_model_previous", brief_model_previous), ("review_loop", review_loop),
                 ("repairs", repairs), ("transactions_and_guards", transactions_and_guards), ("small_builds", small_builds), ("benchmark_cases", benchmark_cases), ("cli_and_compat", cli_and_compat)):
    if FAST and name != "small_builds": continue
    C.guard(name, fn)
C.finish()
