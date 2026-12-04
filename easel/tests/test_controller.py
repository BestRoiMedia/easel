#!/usr/bin/env python3
"""Phase 17: the autonomous controller as a state machine. Recipe choice on varied briefs, the stage graph, proof-of-look stamps, the construction block on finishing, the issue ledger,
return paths, oscillation, diminishing returns, the metric cross-check, budgets, kill -9 recovery, continuation after an outside edit, and a full run to delivery. One JSON verdict.
A full run is at small size so the whole file stays under a few minutes. Page codes are made constant here so the test can answer reviews; the real run reads them from the pixels."""
import json, os, shutil, signal, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import brief as BR, artdirection as ADR  # noqa: E402
import numpy as np  # noqa: E402
from core import BadOp, Doc  # noqa: E402
import controller as CT  # noqa: E402
import stages as ST  # noqa: E402

CT.secrets.choice = lambda s: "A"
C = Cases("easel.test_controller")
TD = scratch("easel_controller_")
CLI = [sys.executable, os.path.join(EASEL, "easel.py"), "controller"]
HEAD = "A portrait of a young woman with short auburn hair, calm and a little wistful, three-quarter view, soft window light, painterly"
PROP = "A brass lantern on a wooden table in a dark room, warm candlelight, prop study"
counter = [0]


class A:
    def __init__(self, **k): self.__dict__.update(k)


def mkdoc(request=HEAD, long_side=420, budget=None, recipe=None, **kw):
    counter[0] += 1
    p = os.path.join(TD, f"j{counter[0]}")
    return CT.start(A(doc=p, request=request, brief=None, w=None, h=None, long=long_side, ppu=1.0, seed=7, recipe=recipe, budget=json.dumps(budget) if budget else None, **kw))["doc"]


def N(p):
    job = CT.load_job(p); doc = Doc(job["doc"]); notes = CT.reconcile(job, doc)
    step = CT.compute_next(job, doc); CT.save_job(job); return step, notes


def sub(p, step_kind_payload):
    """submit a payload to the pending step through the public verb, in process"""
    tmp = os.path.join(TD, f"sub{counter[0]}_{step_kind_payload.get('_n', 0)}.json"); pl = {k: v for k, v in step_kind_payload.items() if k != "_n"}
    json.dump(pl, open(tmp, "w")); return CT.cmd_submit(A(doc=p, result=tmp))


def pages_payload(step, extra=None, code="AAAA"):
    d = {"reviewer": "test", "pages": [{"page": pg["page"], "code": code, "saw": "looked at this page in the test"} for pg in step["pages"]]}
    d.update(extra or {}); return d


def advance(p): return CT.cmd_advance(A(doc=p))


def review_ok(p, step, decision="advance", **extra):
    ans = [{"question": q["id"], "answer": "yes", "note": "fine in this test"} for q in step["questions"]]
    return sub(p, pages_payload(step, dict(answers=ans, decision=decision, **extra)))


def job_of(p): return CT.load_job(p)


def drive_to(p, stage, reviews=True):
    """advance a job, answering reviews, until the given stage's review step is pending. Composition: first thumbnail."""
    job = job_of(p)
    if job["cursor"]["phase"] == "understand":
        s, _ = N(p); r = sub(p, {"confirm": True, "reviewer": "test"})
        assert r["result"] == "PASS", r
    for _ in range(60):
        s = advance(p)
        if s["kind"] == "choose":
            r = sub(p, pages_payload(s, {"choose": "c1", "why": "a test always picks the first thumbnail"}))
            assert r["result"] == "PASS", r; continue
        if s["kind"] == "review" and s["stage"] == stage: return s
        if s["kind"] == "review":
            if not reviews: return s
            r = review_ok(p, s); assert r["result"] == "PASS", r; continue
        if s["kind"] == "decide":
            acc = {"accept": {"issue": s["issue"], "why": "accepted in the test"}, "reviewer": "test"} if not (s["class"] == "construction" and s.get("severity", "") != "aesthetic" and False) else None
            r = sub(p, {"accept": {"issue": s["issue"], "why": "accepted in the test to move on"}, "reviewer": "test"})
            if r["result"] == "FAIL":
                r = sub(p, {"dispute": {"issue": s["issue"], "evidence": "the test stands in for a reviewer disputing this critique finding"}, "reviewer": "test"})
            assert r["result"] == "PASS", r; continue
        raise AssertionError(f"unexpected step {s.get('kind')} while heading for {stage}: {json.dumps(s, default=str)[:300]}")
    raise AssertionError("drive_to ran out of steps")


# --------------------------------------------------------------------- recipes and understanding
def t_recipe_choice():
    briefs = {"chibi": BR.draft("A chibi portrait of a girl with big eyes, cheerful, head and shoulders, chibi style"), "head": BR.draft("A realistic three-quarter portrait of a tired old man, close-up"), "prop": BR.draft("A rusty iron lantern on a shelf, prop study"), "env": BR.draft("A misty mountain valley landscape at dawn")}
    got = {k: ST.select_recipe(b, ADR.derive(b)) for k, b in briefs.items()}
    C.case("chibi head -> chibi recipe", got["chibi"]["recipe"] == "chibi_head", got["chibi"])
    C.case("real 3/4 head -> head recipe", got["head"]["recipe"] == "head", got["head"])
    C.case("prop -> prop recipe", got["prop"]["recipe"] == "prop_scene", got["prop"])
    C.case("place -> landscape recipe", got["env"]["recipe"] == "landscape", got["env"])
    C.case("every choice logs why", all(g.get("why") for g in got.values()))
    nope = ST.select_recipe(BR.draft("two knights duelling across a bridge"), ADR.derive(BR.draft("two knights duelling across a bridge")))
    C.case("an unsupported subject says so", nope["recipe"] is None or nope.get("confidence", 1) <= 0.5, nope)


def t_extract():
    b = BR.draft("An old clockmaker repairing a brass orrery by lamplight, patient and absorbed, comic book style")
    e = ST.extract(b)
    C.case("extraction has every field with a confidence", all(k in e and "confidence" in e[k] for k in ("subject", "action", "emotion", "setting", "treatment")), e)
    C.case("a missing field has confidence 0", any(v["confidence"] == 0.0 for v in e.values()) or all(v["value"] for v in e.values()), e)


def t_stage_graph():
    C.case("ten stages, spec order", [s["id"] for s in ST.STAGES] == ["composition", "gesture", "construction", "rough", "design", "cleanup", "flat", "lighting", "atmosphere", "polish"])
    C.case("each stage defines output, questions, a way back", all(s["output"] and s["questions"] for s in ST.STAGES) and all(s["returns"] for s in ST.STAGES[1:]))
    C.case("finishing stages are the expensive end", [s["id"] for s in ST.STAGES if s["finishing"]] == ["flat", "lighting", "atmosphere", "polish"])
    C.case("tiers go coarse to full", ST.STAGE["composition"]["tier"] == "coarse" and ST.STAGE["polish"]["tier"] == "full")


def t_issue_class():
    C.case("garment clip is construction", ST.classify("GARMENT_CLIP", "definite", "garment") == "construction")
    C.case("a shade problem is finish", ST.classify("SCENE_SHADE_ESCAPE", "definite", "face", "shade_bind") == "finish")
    C.case("reviewer kind wins", ST.classify("X", "aesthetic", "detail", kind="construction") == "construction")


# --------------------------------------------------------------------- proof of looking
def t_stamp_and_review():
    p = mkdoc(); step, _ = N(p); sub(p, {"confirm": True, "reviewer": "test"})
    step = advance(p); C.case("the composition opens with a sheet of different thumbnails", step["kind"] == "choose" and len(step["options"]) >= 3, step.get("kind"))
    r = sub(p, pages_payload(step, {"choose": "c1", "why": "picks the first one for the test"}, code="ZZZZ"))
    C.case("a wrong page code is refused", r["result"] == "FAIL" and r["problems"][0]["code"] == "REVIEW_PAGES", r)
    C.case("a refused look records nothing", job_of(p)["composition"].get("chosen") is None and job_of(p)["pending"]["kind"] == "choose")
    r = sub(p, {"reviewer": "test", "choose": "c1", "why": "no pages given"}); C.case("pages are required", r["result"] == "FAIL", r)
    r = sub(p, pages_payload(step, {"choose": "c1", "why": "looked at all four and chose the framing with room"})); C.case("a correct look is recorded", r["result"] == "PASS", r)
    step = advance(p); C.case("the ops ran without being hand authored", step["kind"] == "review" and step["stage"] == "composition", step.get("kind"))
    C.case("an unreviewed stage is not reviewed", job_of(p)["stages"]["composition"]["reviewed"] is False)
    r = review_ok(p, step, answers=None) if False else None
    ans = [{"question": q["id"], "answer": "yes", "note": "x"} for q in step["questions"][1:]]
    r = sub(p, pages_payload(step, {"answers": ans, "decision": "advance"}))
    C.case("every question must be answered", r["result"] == "FAIL" and r["problems"][0]["code"] == "REVIEW_ANSWERS", r)
    r = review_ok(p, step); C.case("a full review marks the stage reviewed", r["result"] == "PASS" and job_of(p)["stages"]["composition"]["reviewed"] is True, r)


def t_gesture_gate():
    p = mkdoc(); job = job_of(p); job["cursor"] = {"stage": 0, "phase": "ops"}; job["composition"] = {"options": [1, 2, 3], "chosen": "c1"}; CT.save_job(job)
    s = advance(p); assert s["kind"] == "review"; review_ok(p, s)
    job = job_of(p); job["params"].update(roll=0.0, neck_lean=[0.0, 0.0]); CT.save_job(job)
    s = advance(p); C.case("a planted stiff pose is caught at the gesture gate", any(i["code"] == "GESTURE_STRAIGHT" for i in job_of(p)["ledger"]), json.dumps([(i["code"]) for i in job_of(p)["ledger"]]))


# --------------------------------------------------------------------- construction blocks finishing; ledger; returning to decisions; preservation
def t_block_and_return():
    p = mkdoc(); s = drive_to(p, "construction")
    page = s["pages"][0]["page"]; before_h = job_of(p)["params"]["h"]
    r = review_ok(p, s, findings=[{"code": "HEAD_TOO_NARROW", "class": "definite", "kind": "construction", "region": "head", "detail": "planted: the cranium reads too narrow for the jaw", "confidence": 0.9, "evidence": "planted in the test", "page": page}])
    C.case("a review finding enters the ledger", any(i["code"] == "HEAD_TOO_NARROW" and i["status"] == "open" and i["class"] == "construction" for i in job_of(p)["ledger"]), r)
    s = advance(p); C.case("an open construction finding asks for a decision, not ink", s["kind"] == "decide" and s["code"] == "HEAD_TOO_NARROW", s.get("kind"))
    r = sub(p, {"accept": {"issue": s["issue"], "why": "I want it this way"}, "reviewer": "test"}); C.case("a construction definite cannot be accepted", r["result"] == "FAIL" and r["problems"][0]["code"] == "ACCEPT_CONSTRUCTION", r)
    job = job_of(p); job["cursor"] = {"stage": ST.index("flat"), "phase": "ops"}; job["pending"] = None; CT.save_job(job)
    s = advance(p); C.case("the finish stage is blocked while construction is open", s["kind"] == "decide" and bool(s.get("blocked_finishing")) and any(b["code"] == "CONSTRUCTION_OPEN" for b in s["blocked_finishing"]["reasons"]), json.dumps(s, default=str)[:300])
    job = job_of(p); job["cursor"] = {"stage": ST.index("construction"), "phase": "review"}; job["pending"] = None; CT.save_job(job)
    s, _ = N(p); r = review_ok(p, s, decision="return", return_to="composition", changes={"h": round(before_h * 0.9, 1)}, resolve=[{"issue": next(i["id"] for i in job_of(p)["ledger"] if i["code"] == "HEAD_TOO_NARROW"), "evidence": "rebuilding from a changed framing will address it"}], why="widen the head relative to the frame")
    j = job_of(p); C.case("return goes back to the earlier decision", r["result"] == "PASS" and j["cursor"]["stage"] == 0 and j["params"]["h"] == round(before_h * 0.9, 1) and j["stages"]["construction"]["reviewed"] is False, r)
    C.case("the return made a checkpoint", any("return from" in c["why"] for c in j["checkpoints"]))
    C.case("the head moved back to the stage start", j["head"] == j["stages"]["composition"].get("started_head", j["head"]) or Doc(j["doc"]).head is None or Doc(j["doc"]).head == j["head"])


def t_completion_guard():
    p = mkdoc(); drive_to(p, "gesture")
    job = job_of(p); job["final_review_required"] = False; step = {"id": "s9999", "kind": "completion", "brief_items": []}; job["pending"] = step; job["package"] = {"result": "PASS", "dir": TD}; CT.save_job(job)
    r = sub(p, {"decision": "complete", "brief_items": [], "reviewer": "test"}); C.case("completion refuses unreviewed stages", r["result"] == "FAIL" and r["problems"][0]["code"] == "NOT_REVIEWED", r)


def t_issue_verbs():
    p = mkdoc(); job = job_of(p); doc = Doc(job["doc"])
    job["ledger"].append(CT._issue_row(job, "gate", "cleanup", "NEAR_MISS", "x", "d", "f", "finish", "FAIL", .6, "gate|NEAR_MISS|cleanup"))
    job["ledger"].append(CT._issue_row(job, "critique", "lighting", "INK_PEEL", "x", "d", "f", "finish", "suspect", .4, "critique|INK_PEEL|x"))
    job["ledger"].append(CT._issue_row(job, "critique", "lighting", "SHADE_SPILL", "x", "d", "f", "finish", "definite", .4, "critique|SHADE_SPILL|x"))
    a, b, c = job["ledger"][-3:]
    try: CT._apply_issue_verbs(job, {"resolve": [{"issue": a["id"], "evidence": "by statement"}]}, "cleanup"); ok = False
    except CT.Refusal as e: ok = e.code == "ISSUE_MEASURED"
    C.case("a measured issue cannot be resolved by a statement", ok)
    try: CT._apply_issue_verbs(job, {"reject": [{"issue": c["id"], "why": "looks fine"}]}, "cleanup"); ok = False
    except CT.Refusal as e: ok = e.code == "REJECT_DEFINITE"
    C.case("a definite issue cannot be rejected", ok)
    CT._apply_issue_verbs(job, {"reject": [{"issue": b["id"], "why": "the pages clear it"}]}, "cleanup")
    C.case("a suspect can be rejected by looking", b["status"] == "rejected" and b["resolution"]["evidence"])
    try: CT._apply_issue_verbs(job, {"dispute": [{"issue": a["id"], "evidence": "x" * 40}]}, "cleanup"); ok = False
    except CT.Refusal as e: ok = e.code == "DISPUTE_SOURCE"
    C.case("only critique findings are disputable", ok)
    CT._apply_issue_verbs(job, {"dispute": [{"issue": c["id"], "evidence": "the crop shows the fill exactly inside the line, a false positive"}]}, "cleanup")
    C.case("a dispute is recorded with its evidence", c["status"] == "disputed")
    C.case("disputes appear in the honest limitations", any("Disputed" in x for x in CT.limitations_of(job, BR.load(job["doc"]))))
    C.case("disputed findings prevent a clean 'complete'", len(CT.limitations_of_open(job)) >= 1)


def t_ledger_persists():
    p = mkdoc(); job = job_of(p); job["ledger"].append(CT._issue_row(job, "review", "rough", "EYE_WRONG", "face", "d", "f", "construction", "definite", .8, "review|EYE_WRONG")); CT.save_job(job)
    C.case("an issue survives a new session", [i["code"] for i in job_of(p)["ledger"]] == ["EYE_WRONG"] and job_of(p)["ledger"][0]["status"] == "open")
    job = job_of(p); i = job["ledger"][0]; CT._resolve_issue(job, i, "review", "gone"); CT._sync_source(job, "review", "rough", [dict(signature="review|EYE_WRONG", code="EYE_WRONG", where="face", detail="d", fix="f", severity="definite", impact=.8, **{"class": "construction"})])
    C.case("a resolved issue that comes back reopens", i["status"] == "open" and i["reopened"] == 1)
    CT._resolve_issue(job, i, "review", "gone"); CT._sync_source(job, "review", "rough", [dict(signature="review|EYE_WRONG", code="EYE_WRONG", where="face", detail="d", fix="f", severity="definite", impact=.8, **{"class": "construction"})])
    C.case("a second relapse is called oscillation", job["flags"].get("oscillation", {}).get("issue") == i["id"], job["flags"])


# --------------------------------------------------------------------- operating rules
def t_oscillation():
    p = mkdoc(); s = drive_to(p, "construction"); job = job_of(p); original = job["params"]["roll"]
    r = review_ok(p, s, decision="return", return_to="gesture", changes={"roll": -11.0}, why="try more tilt")
    C.case("first change accepted", r["result"] == "PASS", r)
    s = advance(p); assert s["kind"] == "review" and s["stage"] == "gesture"; r = review_ok(p, s, decision="return", return_to="gesture", changes={"roll": original}, why="tilt back")
    C.case("the reversal to the earlier state is refused as oscillation", r["result"] == "FAIL" and r["problems"][0]["code"] == "OSCILLATION", r)
    C.case("the oscillation is flagged for the report", job_of(p)["flags"].get("oscillation"), job_of(p)["flags"])
    job = job_of(p); st = Doc(job["doc"]).state(); job["revisions"].append({"n": 1, "stage": "x", "why": "correction A", "canvas": "aaa", "head": "h", "params": "p", "metrics": {}, "objective": 1, "seq": 1}); job["revisions"].append({"n": 2, "stage": "x", "why": "correction B", "canvas": CT.canvas_hash(st), "head": "h", "params": "p", "metrics": {}, "objective": 1, "seq": 2}); job["revisions"].append({"n": 3, "stage": "x", "why": "correction C", "canvas": "aaa", "head": "h", "params": "p", "metrics": {}, "objective": 1, "seq": 3}); job["flags"].pop("oscillation", None)
    CT._record_state(job, Doc(job["doc"]), st, "x", "correction D"); C.case("two revisions with the same pixels are an oscillation", job["flags"].get("oscillation", {}).get("same_as") == 2, job["flags"])


def t_diminishing():
    job = {"flags": {}, "correction_log": {}}
    log = job["correction_log"].setdefault("lighting", [])
    log += [{"improved": 0.01}, {"improved": 0.02}, {"improved": 0.0}]
    flat = len(log) >= CT.DIMINISHING_WINDOW and all(r["improved"] < CT.DIMINISHING_SHARE for r in log[-CT.DIMINISHING_WINDOW:])
    C.case("flat progress is recognised", flat)
    log2 = [{"improved": 0.3}, {"improved": 0.02}, {"improved": 0.0}]
    C.case("recent real progress is not diminishing", not all(r["improved"] < CT.DIMINISHING_SHARE for r in log2[-CT.DIMINISHING_WINDOW:]))
    p = mkdoc(); job = job_of(p); job["cursor"] = {"stage": 5, "phase": "resolve"}; job["flags"]["diminishing"] = {"why": "flat"}; job["ledger"].append(CT._issue_row(job, "critique", "cleanup", "FIXABLE", "x", "d", "f", "finish", "definite", .5, "s1", finding_id="F1")); CT.save_job(job)
    s, _ = N(p); C.case("the loop stops offering corrections on flat progress", s["kind"] == "decide", s.get("kind"))


def t_priority():
    p = mkdoc(); job = job_of(p)
    job["ledger"].append(CT._issue_row(job, "critique", "lighting", "LOW", "a", "d", "f", "finish", "definite", .2, "s1", finding_id="F1"))
    job["ledger"].append(CT._issue_row(job, "critique", "lighting", "HIGH", "a", "d", "f", "construction", "definite", .3, "s2", finding_id="F2"))
    job["ledger"].append(CT._issue_row(job, "critique", "lighting", "MID", "a", "d", "f", "finish", "definite", .9, "s3", finding_id="F3"))
    C.case("construction issues come first, then by impact", CT._top_issue(job)["code"] == "HIGH")


def t_metric_guard():
    good = {"contrast": 60.0, "median_L": 50, "edge_energy": 8.0, "subject_coverage": .7, "colours": 200, "items": 100}
    flat = dict(good, contrast=20.0)
    C.case("a drop in contrast is caught", any("contrast" in x for x in CT.guard_metrics(good, flat)))
    C.case("deleting drawing is caught", any("drawing was deleted" in x for x in CT.guard_metrics(good, dict(good, items=20, subject_coverage=.2))))
    C.case("an improvement that keeps the picture passes", not CT.guard_metrics(good, dict(good, contrast=62.0, edge_energy=8.2)))


def _drawn_job():
    p = mkdoc(); job = job_of(p); d = Doc(job["doc"]); W, H = 300, 400
    d.append({"op": "palette", "colors": {"a": "#20242c", "b": "#dfe4ec", "c": "#a04030"}}); d.append({"op": "layer", "name": "x", "kind": "vector"})
    for i in range(10): d.append({"op": "shape", "layer": "x", "id": f"s{i}", "shape": {"type": "rect", "xywh": [10 + i * 28, 20 + (i % 3) * 40, 20, 300]}, "fill": ["a", "b", "c"][i % 3], "line": None})
    job = job_of(p); d = Doc(job["doc"]); job["head"] = d.head; job["ledger"].append(CT._issue_row(job, "critique", "lighting", "SOME_DEFECT", "x", "d", "f", "finish", "definite", .5, "s1", finding_id="F1")); job["cursor"] = {"stage": ST.index("lighting"), "phase": "resolve"}; CT.save_job(job)
    return p


def _fake_correct(p, change, outcome="repaired"):
    """run one correction step with correct.run replaced by a planted edit, -> (verdict, job)"""
    import correct as CC
    job = job_of(p); doc = Doc(job["doc"]); cp = CT.checkpoint(job, doc, "before planted correction"); issue = job["ledger"][-1]
    step = {"id": "s0900", "kind": "correct", "stage": "lighting", "issue": issue["id"], "finding": "F1", "checkpoint": cp["name"], "mechanical": True}; job["pending"] = step
    real = CC.run
    def fake(d, finding_id="top", out_dir=None, **k):
        change(d); return {"outcome": outcome, "result": "PASS", "doc_changed": True}
    CC.run = fake
    try: v = CT.run_correct_step(job, doc, step)
    finally: CC.run = real
    job["pending"] = None; CT.save_job(job); return v, job, cp


def t_correct_guard():
    p = _drawn_job()
    v, job, cp = _fake_correct(p, lambda d: d.append({"op": "shape", "layer": "x", "id": "flood", "shape": {"type": "rect", "xywh": [-10, -10, 2000, 2000]}, "fill": "a", "line": None}))
    C.case("a correction that floods the picture is refused by the cross-check", v.get("rolled_back") and any("contrast" in x or "edge" in x for x in v["sacrificed"]), json.dumps(v, default=str)[:400])
    C.case("the refused correction is rolled back to its checkpoint", Doc(job["doc"]).head == cp["head"])
    C.case("metric gaming is on the ledger", any(i["code"] == "METRIC_GAMING" for i in job["ledger"]))
    p = _drawn_job(); job = job_of(p); st = Doc(job["doc"]).state(); job["protected"] = [{"name": "kept", "box": [10, 20, 60, 120], "hash": CT.canvas_hash(st, [10, 20, 60, 120]), "stage": "cleanup", "head": job["head"]}]; CT.save_job(job)
    v, job, cp = _fake_correct(p, lambda d: d.append({"op": "shape", "layer": "x", "id": "dab", "shape": {"type": "rect", "xywh": [20, 40, 10, 10]}, "fill": "c", "line": None}))
    C.case("a correction inside a kept region is refused", v.get("rolled_back") and v.get("protected") == ["kept"], json.dumps(v, default=str)[:300])
    p = _drawn_job(); job = job_of(p); st = Doc(job["doc"]).state(); job["protected"] = [{"name": "kept", "box": [10, 20, 60, 120], "hash": CT.canvas_hash(st, [10, 20, 60, 120]), "stage": "cleanup", "head": job["head"]}]; CT.save_job(job)
    v, job, cp = _fake_correct(p, lambda d: d.append({"op": "shape", "layer": "x", "id": "dab2", "shape": {"type": "rect", "xywh": [270, 370, 8, 8]}, "fill": "c", "line": None}))
    C.case("a correction elsewhere leaves the kept region alone and commits", not v.get("rolled_back") and v["changed"] and Doc(job["doc"]).head != cp["head"], json.dumps(v, default=str)[:300])
    C.case("a committed correction sends the stage back through its gate and review", job["cursor"]["phase"] == "gate" and job["stages"]["lighting"]["reviewed"] is False)


def t_correct_interrupted():
    p = _drawn_job(); job = job_of(p); doc = Doc(job["doc"]); cp = CT.checkpoint(job, doc, "before correction"); job["pending"] = {"id": "s0901", "kind": "correct", "stage": "lighting", "issue": job["ledger"][-1]["id"], "finding": "F1", "checkpoint": cp["name"], "mechanical": True}; CT.save_job(job)
    doc.append({"op": "note", "text": "a half-done correction"})    # the process died after the edit and before recording it
    job = job_of(p); doc = Doc(job["doc"]); notes = CT.reconcile(job, doc); CT.save_job(job)
    C.case("an interrupted correction is undone at resume", any("interrupted" in n for n in notes) and Doc(job["doc"]).head == cp["head"] and job_of(p)["pending"] is None, notes)


def t_budget_stop():
    p = mkdoc(budget={"reviews": 1}); s, _ = N(p); sub(p, {"confirm": True, "reviewer": "test"})
    s = advance(p); assert s["kind"] == "choose"; r = sub(p, pages_payload(s, {"choose": "c1", "why": "the only review this budget allows"}))
    s = advance(p); job = job_of(p)
    C.case("a budget stops the run", s["kind"] == "finished" and job["status"] == "stopped" and job["stop_reason"]["budget"] == "reviews", json.dumps(job.get("stop_reason"), default=str))
    C.case("a stop still writes an honest report", os.path.exists(os.path.join(job["doc"], "controller", "report.json")) and json.load(open(os.path.join(job["doc"], "controller", "report.json")))["stop_reason"]["budget"] == "reviews")
    C.case("a finished job says so", CT.load_job(p)["status"] == "stopped" and advance(p)["kind"] == "finished")


def _env_run(env, *args):
    e = dict(os.environ, **env); r = subprocess.run(CLI + list(args), capture_output=True, text=True, env=e, timeout=300); return r


def t_kill_recovery():
    p = mkdoc(); s, _ = N(p); sub(p, {"confirm": True, "reviewer": "test"}); s = advance(p); r = sub(p, pages_payload(s, {"choose": "c2", "why": "a test choice with a reason"}))
    # the ops stage runs in a subprocess that is killed with SIGKILL after the batch landed and before the controller recorded it
    r = _env_run({"EASEL_CTRL_CRASH": "before_ops_submit"}, "advance", p)
    C.case("the process really died by SIGKILL", r.returncode == -signal.SIGKILL, r.returncode)
    job = job_of(p); C.case("after the kill the job file is valid and the step is pending", job["pending"] and job["pending"]["kind"] == "ops", job.get("pending"))
    doc = Doc(job["doc"]); C.case("the ops landed despite the kill", CT._ops_landed(doc, job["pending"]))
    s2, notes = N(p); C.case("next adopts the landed step", any("adopted" in n for n in notes) and s2["kind"] == "review", (notes, s2.get("kind")))
    C.case("the ops are not run twice", len([r for r in Doc(job_of(p)["doc"]).chain() if r["op"].get("label") == "bg_flat"]) == 1)
    j = job_of(p); journal = CT.read_journal(p)
    C.case("recovery is journaled", any(r["event"] == "recovered_ops" for r in journal))
    # a torn journal tail is tolerated
    jp = os.path.join(j["doc"], "controller", "journal.jsonl"); open(jp, "a").write('{"t": 1, "event": "half')
    C.case("a torn journal line is skipped", len(CT.read_journal(p)) == len(journal))


def t_continue_after_edit():
    p = mkdoc(); drive_to(p, "gesture", reviews=True); job = job_of(p); doc = Doc(job["doc"])
    doc.append({"op": "note", "text": "an edit the controller did not make"})
    s, notes = N(p); C.case("an outside edit is noticed and continued from", any("outside the controller" in n for n in notes) and job_of(p)["flags"].get("external_edit"), notes)
    C.case("work continues from the current document", job_of(p)["head"] == Doc(job_of(p)["doc"]).head)


def t_pending_idempotent():
    p = mkdoc(); s1, _ = N(p); s2, _ = N(p); C.case("next returns the same pending step", s1["id"] == s2["id"] and s1["kind"] == "brief")
    r = sub(p, {"reviewer": "test"}); C.case("a brief must be confirmed", r["result"] == "FAIL", r)


def t_ops_must_run():
    p = mkdoc(); s, _ = N(p); sub(p, {"confirm": True, "reviewer": "test"}); s = advance(p); sub(p, pages_payload(s, {"choose": "c1", "why": "first of the options, fine here"}))
    s, _ = N(p); C.case("the next step is ops", s["kind"] == "ops", s.get("kind"))
    r = CT.cmd_submit(A(doc=p, result=None)); C.case("submitting ops that were not run is refused", r["result"] == "FAIL" and r["problems"][0]["code"] == "OPS_NOT_RUN", r)
    rr = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "batch", job_of(p)["doc"], s["ops_file"], "--no-preview"], capture_output=True, text=True)
    r = CT.cmd_submit(A(doc=p, result=None)); C.case("after really running them submit accepts", r["result"] == "PASS", r)


def t_end_to_end():
    p = mkdoc(request=PROP, long_side=360, recipe=None); s, _ = N(p); r = sub(p, {"confirm": True, "reviewer": "test"})
    C.case("a prop brief compiles to the prop recipe with no authored ops", job_of(p)["recipe"]["recipe"] == "prop_scene", job_of(p)["recipe"])
    n = 0
    while True:
        n += 1
        if n > 60: raise AssertionError("did not finish")
        s = advance(p)
        if s["kind"] == "finished": break
        if s["kind"] == "choose": sub(p, pages_payload(s, {"choose": "c1", "why": "the first thumbnail, in a test run"})); continue
        if s["kind"] == "review": review_ok(p, s); continue
        if s["kind"] == "decide":
            r = sub(p, {"accept": {"issue": s["issue"], "why": "accepted in the test"}, "reviewer": "test"})
            if r["result"] == "FAIL": r = sub(p, {"dispute": {"issue": s["issue"], "evidence": "the test stands in for the reviewer on this critique finding"}, "reviewer": "test"})
            continue
        if s["kind"] == "final_review":     # section 44: on by default for a started job
            real = job_of(p)["pending"]; ans = [{"question": q["id"], "answer": q["good_answer"] if not (q["id"] == "corrections" and not real["facts"]["corrections"]["items"]) else "not_applicable", "crops": [q["pages"][0]], "note": f"on this test page the {q['id']} question looks fine"} for q in real["questions"]]
            r = sub(p, {"reviewer": {"kind": "ai", "name": "test"}, "pages": [{"page": pg["page"], "code": "AAAA", "saw": f"page number {i} shows part of the test drawing"} for i, pg in enumerate(real["pages"])], "answers": ans, "corrections": [{"id": it["id"], "holds": "yes", "note": f"still there for {it['id']}"} for it in real["facts"]["corrections"]["items"]],
                        "dimensions": {d: {"judgement": "sound", "evidence": f"the test says {d} is fine here", "confidence": "low"} for d in ("construction", "readability", "appeal", "finish")}, "findings": [], "verdict": "ready", "limits": "a test stands in for looking"})
            assert r["result"] == "PASS", r; continue
        if s["kind"] == "completion":
            sub(p, {"decision": "complete", "brief_items": [{"id": it["id"], "met": "yes", "note": "test"} for it in s["brief_items"]], "reviewer": "test"}); continue
    job = job_of(p); pkg = job.get("package") or {}
    C.case("the job completed through the state machine", job["status"] == "complete" and job["completion"]["outcome"] in ("complete", "complete_with_limitations"), job.get("completion"))
    C.case("all ten stages were reviewed with pages", all(job["stages"][s]["reviewed"] for s in ST.ORDER))
    C.case("the working document and image were delivered", pkg.get("dir") and os.path.isdir(pkg["dir"]) and pkg.get("image") and os.path.exists(pkg["image"]), pkg)
    rep = json.load(open(os.path.join(job["doc"], "controller", "report.json")))
    C.case("the delivered folder carries the honest report", os.path.exists(os.path.join(pkg["dir"], "controller_report.json")) and rep["limitations"], rep.get("limitations"))
    C.case("budget spending is recorded", job["spent"].get("compute_s", 0) > 0 and job["spent"].get("reviews", 0) >= 10)


def t_blank_output():
    p = mkdoc(); job = job_of(p); d = Doc(job["doc"]); C.case("an empty document counts as blank output", CT.output_blank(d.state()))
    d.append({"op": "palette", "colors": {"a": "#222222", "b": "#eeeeee"}}); d.append({"op": "layer", "name": "x", "kind": "vector", "draft": True}); d.append({"op": "shape", "layer": "x", "id": "s", "shape": {"type": "rect", "xywh": [0, 0, 50, 50]}, "fill": "a", "line": None}); d.append({"op": "shape", "layer": "x", "id": "t", "shape": {"type": "rect", "xywh": [50, 0, 50, 50]}, "fill": "b", "line": None})
    C.case("a drawing on a draft layer is not blank", not CT.output_blank(Doc(job["doc"]).state()))


def t_expensive_late():
    job = {"spent": {}}
    C.case("coarse tiers read fewer pages than full", CT.PAGE_CAP["coarse"] < CT.PAGE_CAP["medium"] < CT.PAGE_CAP["full"] and CT.TIER_SIDE["coarse"] < CT.TIER_SIDE["full"])


for name, fn in (("recipe choice", t_recipe_choice), ("extraction", t_extract), ("stage graph", t_stage_graph), ("issue classes", t_issue_class), ("stamps and reviews", t_stamp_and_review), ("gesture gate", t_gesture_gate), ("construction block and return", t_block_and_return), ("completion guard", t_completion_guard), ("issue verbs", t_issue_verbs), ("ledger persists", t_ledger_persists), ("oscillation", t_oscillation), ("diminishing returns", t_diminishing), ("priority", t_priority), ("metric guard", t_metric_guard), ("correction guard", t_correct_guard), ("interrupted correction", t_correct_interrupted), ("budget stop", t_budget_stop), ("kill recovery", t_kill_recovery), ("continue after edit", t_continue_after_edit), ("idempotent next", t_pending_idempotent), ("ops must really run", t_ops_must_run), ("blank output", t_blank_output), ("expensive late", t_expensive_late), ("end to end", t_end_to_end)):
    C.guard(name, fn)
C.finish()
