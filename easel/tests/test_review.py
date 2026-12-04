#!/usr/bin/env python3
"""Phase 23: the explicit final-art review (section 44). Thirteen questions, each answered from pages somebody read. Planted failures: a missing page code, an unanswered question, an export that
does not match the working document, a correction a later edit undid, numeric scores, and the controller refusing to complete without a current review. The real reviews on finished drawings live in
the phase report: reading pages is what this test cannot do. Page codes are made constant here so the test can answer; a real run reads them from the pixels. One JSON verdict."""
import json, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402
from core import Doc  # noqa: E402
import brief as BR  # noqa: E402
import controller as CT  # noqa: E402
import critique as CR  # noqa: E402
import package as PK  # noqa: E402
import review as RV  # noqa: E402
import stages as ST  # noqa: E402

CT.secrets.choice = lambda s: "A"
C = Cases("easel.test_review")
TD = scratch("easel_review_")
BENCH = os.path.join(EASEL, "benchmark", "run.py")
counter = [0]


class A:
    def __init__(self, **k): self.__dict__.update(k)


def simple_doc(name):
    counter[0] += 1
    d = Doc.create(os.path.join(TD, f"{name}{counter[0]}"), 300, 300, 2, 3)
    ops = [{"op": "palette", "colors": {"ink": "#1d1520", "skin": "#e3b48c", "cloth": "#334488", "paper": "#ffffff"}}]
    for L in ("bg", "body", "arm"): ops.append({"op": "layer", "name": L, "kind": "vector"})
    ops += [{"op": "entity", "id": "c", "kind": "character"}, {"op": "entity", "id": "c.torso", "kind": "body_part", "parent": "c", "material": "skin"}, {"op": "entity", "id": "c.arm", "kind": "body_part", "parent": "c", "material": "skin"},
            {"op": "relate", "a": "c.arm", "rel": "attached_to", "b": "c.torso"},
            {"op": "shape", "layer": "bg", "id": "paper", "shape": {"type": "rect", "xywh": [0, 0, 300, 300]}, "fill": "paper", "line": None},
            {"op": "shape", "layer": "body", "id": "torso", "entity": "c.torso", "role": "base", "shape": {"type": "rect", "xywh": [100, 120, 100, 150]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "arm", "id": "arm", "entity": "c.arm", "role": "base", "shape": {"type": "poly", "points": [[60, 130], [96, 130], [96, 230], [60, 230]]}, "fill": "skin", "line": None}]
    for o in ops: d.append(o)
    return d


def packaged(name):
    d = simple_doc(name); out = d.path[:-len(".easel")] + ".delivery"
    PK.build(d.path, out, formats=("png",), engine=False, onion=False)
    return d, out


def request(d, out=None, **kw):
    return RV.prepare(d, out, **kw)


def good(req, verdict="ready", **over):
    """a review that answers everything well: distinct words, real page citations"""
    ans = []
    for q in req["questions"]:
        a = q["good_answer"] if not (q["id"] == "corrections" and not req["facts"]["corrections"]["items"]) else "not_applicable"
        ans.append({"question": q["id"], "answer": a, "crops": [q["pages"][0]], "note": f"on this test page the {q['id']} question looks fine to me"})
    p = {"reviewer": {"kind": "ai", "name": "test"}, "pages": [{"page": pg["page"], "code": "AAAA", "saw": f"page number {i} shows part of the test drawing"} for i, pg in enumerate(req["pages"])], "answers": ans,
         "corrections": [{"id": it["id"], "holds": "yes", "note": f"still there on the corrections page for {it['id']}"} for it in req["facts"]["corrections"]["items"]],
         "dimensions": {d: {"judgement": "sound", "evidence": f"the test says {d} is fine on these pages", "confidence": "low"} for d in RV.DIMENSIONS}, "findings": [], "verdict": verdict, "limits": "a test stands in for looking"}
    p.update(over); return p


def answer(p, q, **kw):
    for a in p["answers"]:
        if a["question"] == q: a.update(kw)
    return p


def refused(fn, code):
    try: fn(); return False, "accepted"
    except RV.Refused as r: return r.code == code, f"{r.code}: {r.detail}"


# ------------------------------------------------------------------------------------- the questions and the benchmark's format
def t_vocabulary():
    r = subprocess.run([sys.executable, BENCH, "record-format"], capture_output=True, text=True); f = json.loads(r.stdout)
    C.case("the thirteen questions are the benchmark's section 44 questions in order", [q["question"] for q in RV.questions()] == f["section44_questions"], len(RV.questions()))
    C.case("vocabulary matches the benchmark exactly", list(RV.DIMENSIONS) == f["dimensions"] and list(RV.JUDGEMENTS) == f["judgements"] and list(RV.CONFIDENCE) == f["confidence"] and list(RV.ANSWERS) == f["section44_answers"], f)


def t_review(d, out, req):
    p = good(req)
    C.case("every question is offered at least one page", len(req["questions"]) == 13 and all(q["pages"] for q in req["questions"]), [q["id"] for q in req["questions"] if not q["pages"]])
    C.case("the exports question has its own comparison page", any(p2["kind"] == "exports" for p2 in req["pages"]))
    stored = lambda: len([f for f in os.listdir(d.p("review")) if f.endswith(".json")]) if os.path.isdir(d.p("review")) else 0
    n0 = stored()
    pq = good(req); pq["pages"] = [x for x in pq["pages"] if x["page"] != req["pages"][2]["page"]]
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_PAGES"); C.case("a missing page code is refused", ok, why)
    pq = good(req); pq["pages"][1]["code"] = "WXYZ"
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_PAGES"); C.case("a wrong page code is refused", ok, why)
    C.case("a refused review records nothing", stored() == n0, stored())
    for qid in ("hands", "exports", "corrections"):
        pq = good(req); pq["answers"] = [a for a in pq["answers"] if a["question"] != qid]
        ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_UNANSWERED"); C.case(f"unanswered question '{qid}' is refused", ok, why)
    pq = answer(good(req), "reads", crops=[])
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_CROPS"); C.case("an answer with no supporting crops is refused", ok, why)
    pq = answer(good(req), "reads", crops=["/somewhere/else.png"])
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_PAGE"); C.case("a crop that is not part of this review is refused", ok, why)
    pq = answer(good(req), "size", crops=[next(pg["page"] for pg in req["pages"] if pg["kind"] == "exports")])
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_CROPS"); C.case("an answer citing only another question's page is refused", ok, why)
    for path, over in (("overall", {"overall": 7}), ("nested beauty", {"dimensions": dict(good(req)["dimensions"], appeal={"judgement": "sound", "evidence": "the test says appeal is fine", "confidence": "low", "beauty": 9})}), ("answer score", {"answers": [dict(a, score=4) for a in good(req)["answers"]]})):
        pq = good(req, **over)
        ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_SCORE"); C.case(f"numeric score refused: {path}", ok, why)
    pq = good(req)
    for a in pq["answers"]: a["note"] = "looks fine to me on these pages"
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_BOILERPLATE"); C.case("the same note on every question is refused", ok, why)
    pq = good(req); pq["reviewer"] = "someone"
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_FIELD"); C.case("a reviewer must be {kind, name}, as the benchmark records it", ok, why)
    pq = answer(good(req), "request", answer="not_applicable")
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_FIELD"); C.case("not_applicable is refused where every picture has an answer", ok, why)
    # verdicts follow from the answers
    pq = answer(good(req), "hands", answer="no")
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_VERDICT"); C.case("a 'no' cannot be signed off as ready", ok, why)
    pq = answer(good(req, verdict="ready"), "gaps", answer="yes")
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_VERDICT"); C.case("gaps visible (yes is the bad answer here) cannot be ready", ok, why)
    pq = answer(good(req, verdict="ready"), "light", answer="partly")
    ok, why = refused(lambda: RV.accept(d, req, pq), "REVIEW_VERDICT"); C.case("'partly' caps the verdict at ready_with_limitations", ok, why)
    rec = RV.accept(d, req, answer(good(req, verdict="ready_with_limitations"), "light", answer="partly"))
    C.case("a partly answer records a limitation with the reviewer's words", rec["verdict"] == "ready_with_limitations" and any("light" in x for x in rec["limitations"]), rec["limitations"])
    rec = RV.accept(d, req, good(req, verdict="ready"))
    C.case("a clean review is recorded as ready", rec["verdict"] == "ready" and rec["floor"] == "ready" and os.path.exists(rec["file"]), rec.get("verdict"))
    C.case("the review is copied to the delivery folder", os.path.exists(os.path.join(out, "final_review.json")))
    rec = RV.accept(d, req, good(req, verdict="not_ready", findings=[{"code": "BAD_HAND", "class": "definite", "kind": "construction", "region": "hand", "detail": "the arm is wrong in the test", "confidence": 0.9, "evidence": "seen on the page", "page": req["pages"][0]["page"], "at": [80, 180]}]))
    C.case("a review may be stricter than its answers require", rec["verdict"] == "not_ready" and rec["blocking"], rec["blocking"])
    C.case("no combined number anywhere in the record", not RV._scan_numeric({k: v for k, v in rec.items() if k != "facts"}), RV._scan_numeric(rec))
    # benchmark format through its real validator
    a = RV.assessment(rec, case="X"); bench = os.path.join(TD, "bench"); shutil.rmtree(bench, ignore_errors=True); os.makedirs(bench)
    must = [os.path.basename(p["page"]) for p in rec["pages"]][:3]
    json.dump({"case": "X", "case_kind": "brief", "crops": [{"path": m} for m in must]}, open(os.path.join(bench, "package.json"), "w"))
    json.dump({"must_look_at": must, "regression": None}, open(os.path.join(bench, "assessment.json"), "w")); rp = os.path.join(TD, "assess.json"); json.dump(a, open(rp, "w"))
    r = subprocess.run([sys.executable, BENCH, "assess", bench, "--from", rp], capture_output=True, text=True)
    C.case("the recorded review is accepted by benchmark/run.py assess", r.returncode == 0, (r.stdout + r.stderr)[-500:])
    a2 = dict(a, overall=8); json.dump(a2, open(rp, "w"))
    json.dump({"must_look_at": must, "regression": None}, open(os.path.join(bench, "assessment.json"), "w"))
    r = subprocess.run([sys.executable, BENCH, "assess", bench, "--from", rp], capture_output=True, text=True)
    C.case("a numeric field added to the assessment is refused by the benchmark", r.returncode != 0, r.stdout[-300:])


def t_exports():
    d, out = packaged("exports"); req = request(d, out)
    C.case("an intact package is measured as a match", req["facts"]["exports"]["status"] == "match", req["facts"]["exports"])
    png = os.path.join(out, "exports", os.path.basename(d.path)[:-len(".easel")] + ".png"); original = open(png, "rb").read()
    im = np.asarray(Image.open(png).convert("RGBA")).copy(); im[:40, :40] = (255, 0, 255, 255); Image.fromarray(im, "RGBA").save(png)
    facts = RV.export_facts(d, d.state(), out)
    C.case("a planted export difference is found by the pixel comparison and the manifest", facts["status"] == "mismatch" and any("packaged" in p for p in facts["problems"]) and any("differs" in p for p in facts["problems"]), facts["problems"])
    ok, why = refused(lambda: RV.accept(d, req, good(req)), "REVIEW_CONTRADICTS_EVIDENCE"); C.case("'exports match' is refused when they do not", ok, why)
    p = answer(good(req), "exports", answer="no"); ok, why = refused(lambda: RV.accept(d, req, p), "REVIEW_VERDICT"); C.case("a mismatch cannot be ready even if the answer is honest", ok, why)
    rec = RV.accept(d, req, answer(good(req, verdict="not_ready"), "exports", answer="no"))
    C.case("an export mismatch makes a not_ready review", rec["verdict"] == "not_ready" and any(b.startswith("exports") for b in rec["blocking"]), rec["blocking"])
    open(png, "wb").write(original)
    C.case("a restored export matches again", RV.export_facts(d, d.state(), out)["status"] == "match")
    mpath = os.path.join(out, "manifest.json"); m0 = open(mpath).read(); m = json.loads(m0); m["exports"]["png"]["verification"]["match"] = False; json.dump(m, open(mpath, "w"))
    C.case("a failed readback in the package is a mismatch", RV.export_facts(d, d.state(), out)["status"] == "mismatch")
    open(mpath, "w").write(m0)
    C.case("no package at all is not a pass", RV.export_facts(d, d.state(), None)["status"] == "no_package")
    C.case("a package of an older head is stale", (d.append({"op": "shape", "layer": "body", "id": "later", "entity": "c.torso", "role": "base", "shape": {"type": "rect", "xywh": [120, 140, 20, 20]}, "fill": "cloth", "line": None}), RV.export_facts(Doc(d.path), Doc(d.path).state(), out)["status"] == "stale")[1])
    d2 = Doc(d.path); ok, why = refused(lambda: RV.accept(d2, req, good(req)), "REVIEW_STALE"); C.case("a review of an older version is refused", ok, why)
    C.case("the export question is never excused as not_applicable", "exports" in RV.NEVER_NOT_APPLICABLE)


def t_corrections():
    d, out = packaged("corr"); report = CR.run(d, os.path.join(TD, f"corr_r{counter[0]}"), request_review=False, save_as_latest=False)
    C.case("the planted drawing has a real finding to correct", bool(report["findings"]), report["counts"])
    sig = report["findings"][0]["signature"]; CR.save_ledger(d, [{"signature": sig, "code": report["findings"][0]["code"], "where": report["findings"][0]["where"], "head_after": "an-earlier-head"}])
    req = request(d, out)
    item = next(i for i in req["facts"]["corrections"]["items"] if i["source"] == "ledger")
    C.case("a stored correction whose problem is back is flagged by software", item["holds_by_software"] is False, item)
    C.case("the corrections page exists for it", any(pg["kind"] == "corrections" for pg in req["pages"]))
    p = good(req); p["corrections"] = []
    ok, why = refused(lambda: RV.accept(d, req, p), "REVIEW_CORRECTIONS"); C.case("every stored correction must be answered", ok, why)
    ok, why = refused(lambda: RV.accept(d, req, good(req)), "REVIEW_CONTRADICTS_EVIDENCE"); C.case("'corrections preserved' is refused when one came back", ok, why)
    p = answer(good(req, verdict="ready"), "corrections", answer="no", note="the correction is gone from the page"); p["corrections"] = [{"id": item["id"], "holds": "no", "note": "the problem it fixed is back on the page"}]
    ok, why = refused(lambda: RV.accept(d, req, p), "REVIEW_VERDICT"); C.case("a regressed correction cannot be ready", ok, why)
    p = answer(good(req, verdict="not_ready"), "corrections", answer="no", note="the correction is gone from the page"); p["corrections"] = [{"id": item["id"], "holds": "no", "note": "the problem it fixed is back on the page"}]
    rec = RV.accept(d, req, p); C.case("a regressed correction records not_ready", rec["verdict"] == "not_ready" and any(b.startswith("corrections") for b in rec["blocking"]), rec["blocking"])
    # a held brief correction is judged by the reviewer; the page shows when-corrected against now
    d3, out3 = packaged("briefcorr"); b = BR.normalize(BR.draft("A figure drawn for the test")); BR.add_correction(b, "c.arm", "the arm must stay attached", doc_head=d3.head); BR.save(d3, b, author="test", note="planted")
    d3 = Doc(d3.path); PK.build(d3.path, out3, formats=("png",), engine=False, onion=False, force=True)
    req3 = request(d3, out3)
    it3 = req3["facts"]["corrections"]["items"]
    C.case("brief.corrections are listed for the reviewer", any(i["source"] == "brief" and i["id"] == "c1" for i in it3), it3)
    p3 = good(req3); p3["corrections"] = [{"id": "c1", "holds": "no", "note": "the page shows the arm detached from the body"}]
    answer(p3, "corrections", answer="no", note="the arm correction has gone"); p3["verdict"] = "not_ready"
    rec3 = RV.accept(d3, req3, p3); C.case("a brief correction seen not to hold makes not_ready", rec3["verdict"] == "not_ready", rec3["blocking"])
    p3 = good(req3); p3["corrections"] = [{"id": "c1", "holds": "no", "note": "the page shows the arm detached from the body"}]
    ok, why = refused(lambda: RV.accept(d3, req3, p3), "REVIEW_CONTRADICTS_EVIDENCE"); C.case("a correction marked not holding contradicts 'all preserved'", ok, why)
    p3 = good(req3); p3["corrections"] = [{"id": "c1", "holds": "unsure", "note": "the crop is too small to be sure about it"}]; p3["verdict"] = "ready_with_limitations"
    rec3 = RV.accept(d3, req3, p3); C.case("an unsure correction is a limitation, not a pass", rec3["verdict"] == "ready_with_limitations" and any("c1" in x for x in rec3["limitations"]), rec3["limitations"])


# ------------------------------------------------------------------------------------- the controller hook
def mkjob(name, flag=True):
    counter[0] += 1; p = os.path.join(TD, f"{name}{counter[0]}")
    kw = dict(doc=p, request="A brass lantern on a wooden table in a dark room, warm candlelight, prop study", brief=None, w=None, h=None, long=240, ppu=1.0, seed=7, recipe=None, budget=None)
    kw["final_review"] = bool(flag)
    r = CT.start(A(**kw)); path = r["doc"]; job = CT.load_job(path); d = Doc(job["doc"])
    for o in ({"op": "palette", "colors": {"ink": "#1d1520", "a": "#c8a050", "paper": "#ffffff"}}, {"op": "layer", "name": "bg", "kind": "vector"}, {"op": "layer", "name": "prop", "kind": "vector"},
              {"op": "shape", "layer": "bg", "id": "paper", "shape": {"type": "rect", "xywh": [0, 0, job["canvas"]["w"], job["canvas"]["h"]]}, "fill": "paper", "line": None},
              {"op": "shape", "layer": "prop", "id": "lamp", "shape": {"type": "ellipse", "c": [120, 120], "r": 50}, "fill": "a", "line": None}):
        d.append(o)
    d = Doc(job["doc"]); job["head"] = d.head; out = path[:-len(".easel")] + ".delivery"
    pk = PK.build(d.path, out, formats=("png",), engine=False, onion=False)
    job["package"] = {"result": pk["result"], "dir": out, "image": None}
    for s in ST.ORDER: job["stages"][s].update(reviewed=True, review_head=d.head)
    job["cursor"] = {"stage": len(ST.ORDER) - 1, "phase": "decide"}; CT.save_job(job)
    return path


def nextstep(p):
    job = CT.load_job(p); d = Doc(job["doc"]); s = CT.compute_next(job, d); CT.save_job(job); return s


def sub(p, payload):
    t = os.path.join(TD, f"sub{counter[0]}.json"); json.dump(payload, open(t, "w")); return CT.cmd_submit(A(doc=p, result=t))


def complete_payload(s): return {"decision": "complete", "brief_items": [{"id": i["id"], "met": "yes", "note": "test"} for i in s["brief_items"]], "reviewer": "test"}


def t_controller():
    p = mkjob("job"); s = nextstep(p)
    C.case("a job started with the final review asks for it before completion", s["kind"] == "final_review" and len(s["questions"]) == 13, s.get("kind"))
    C.case("next shows the pages but not the code hashes", all("code_sha" not in pg for pg in CT._public(s)["pages"]) and "salt" not in CT._public(s))
    bad = good(s); bad["pages"] = bad["pages"][1:]
    r = sub(p, bad); C.case("controller refuses a review without the page codes", r["result"] == "FAIL" and r["problems"][0]["code"] == "REVIEW_PAGES" and CT.load_job(p).get("final_review") is None, r["problems"])
    bad = good(s); bad["answers"] = bad["answers"][:-1]
    r = sub(p, bad); C.case("controller refuses an unanswered question", r["result"] == "FAIL" and r["problems"][0]["code"] == "REVIEW_UNANSWERED", r["problems"])
    r = sub(p, good(s, verdict="not_ready", findings=[{"code": "SEEN_IN_TEST", "class": "definite", "kind": "finish", "region": "picture", "detail": "the test says this is not ready", "confidence": 0.9, "evidence": "planted", "page": s["pages"][0]["page"], "at": [10, 10]}]))
    C.case("a not_ready review is recorded", r["result"] == "PASS" and r["outcome"]["verdict"] == "not_ready", r)
    c = nextstep(p); C.case("the completion step carries the review", c["kind"] == "completion" and c["final_review"]["verdict"] == "not_ready", c.get("kind"))
    r = sub(p, complete_payload(c)); C.case("a not_ready picture cannot be completed", r["result"] == "FAIL" and r["problems"][0]["code"] == "NOT_READY", r["problems"])
    C.case("a not_ready finding is open work in the ledger", any(i["code"] == "SEEN_IN_TEST" and i["status"] == "open" for i in CT.load_job(p)["ledger"]))
    r = sub(p, {"decision": "stop", "reviewer": "test"}); j = CT.load_job(p)
    C.case("stop ends the job honestly as not complete", r["result"] == "PASS" and j["status"] == "stopped" and j["stop_reason"]["final_review"] == "not_ready" and j.get("completion") is None, j.get("stop_reason"))
    rep = json.load(open(os.path.join(j["doc"], "controller", "report.json")))
    C.case("the report records the final review", rep.get("final_review", {}).get("verdict") == "not_ready", rep.get("final_review"))

    p = mkjob("ok"); s = nextstep(p); r = sub(p, answer(good(s, verdict="ready_with_limitations"), "light", answer="partly"))
    c = nextstep(p); r = sub(p, complete_payload(c)); j = CT.load_job(p)
    C.case("ready_with_limitations completes as complete_with_limitations and carries the limitation", r["result"] == "PASS" and j["status"] == "complete" and j["completion"]["outcome"] == "complete_with_limitations" and any("Final review" in x for x in j["completion"]["limitations"]), j.get("completion"))

    p = mkjob("stale"); s = nextstep(p); r = sub(p, good(s)); c = nextstep(p); j = CT.load_job(p); d = Doc(j["doc"]); d.append({"op": "shape", "layer": "prop", "id": "later", "shape": {"type": "ellipse", "c": [60, 60], "r": 10}, "fill": "a", "line": None})
    job = CT.load_job(p); d = Doc(job["doc"]); CT.reconcile(job, d); job["pending"] = None; CT.save_job(job); s2 = nextstep(p)
    C.case("an edit after the review means a new review of the new version", s2["kind"] == "final_review" and s2["head"] == d.head, s2.get("kind"))
    job = CT.load_job(p); d = Doc(job["doc"]); d.append({"op": "shape", "layer": "prop", "id": "later2", "shape": {"type": "ellipse", "c": [70, 60], "r": 10}, "fill": "a", "line": None}); d = Doc(job["doc"])
    notes = CT.reconcile(job, d); CT.save_job(job)
    C.case("an edit while the review is pending discards the stale request", job.get("pending") is None and any("final review" in n for n in notes), notes)
    s3 = nextstep(p); C.case("the package from before the edit is reported stale, not a match", s3["kind"] == "final_review" and s3["facts"]["exports"]["status"] == "stale", s3.get("facts", {}).get("exports", {}).get("status"))

    p = mkjob("cont"); s = nextstep(p); sub(p, good(s, verdict="not_ready", findings=[{"code": "SEEN_IN_TEST", "class": "aesthetic", "kind": "finish", "region": "picture", "detail": "test", "confidence": 0.9, "evidence": "planted", "page": s["pages"][0]["page"]}]))
    c = nextstep(p); r = sub(p, {"decision": "continue", "reviewer": "test", "why": "fix it"}); j = CT.load_job(p)
    C.case("continue clears the review so a new one is required", r["result"] == "PASS" and j.get("final_review") is None and j["stages"][ST.ORDER[-1]]["reviewed"] is False, j["cursor"])

    p = mkjob("legacy", flag=False); s = nextstep(p)
    C.case("a job that never asked for it keeps the old path", s["kind"] == "completion" and s.get("final_review") is None, s.get("kind"))
    src = open(os.path.join(EASEL, "controller.py")).read()
    C.case("the command line always asks for the final review and offers no way to skip it", "p.set_defaults(final_review=True)" in src and "--no-final-review" not in src)


def t_end_to_end():
    """the real state machine, with the review answered on the delivered package"""
    counter[0] += 1; path = os.path.join(TD, f"e2e{counter[0]}")
    p = CT.start(A(doc=path, request="A brass lantern on a wooden table in a dark room, warm candlelight, prop study", brief=None, w=None, h=None, long=320, ppu=1.0, seed=7, recipe=None, budget=None, final_review=True))["doc"]
    job = CT.load_job(p); d = Doc(job["doc"]); step = CT.compute_next(job, d); CT.save_job(job); sub(p, {"confirm": True, "reviewer": "test"})
    seen = []
    def ps(s, extra=None):
        out = {"reviewer": "test", "pages": [{"page": pg["page"], "code": "AAAA", "saw": "looked at this page in the test"} for pg in s["pages"]]}
        out.update(extra or {}); return out
    for n in range(80):
        s = CT.cmd_advance(A(doc=p))
        seen.append(s["kind"])
        if s["kind"] == "finished": break
        if s["kind"] == "choose": sub(p, ps(s, {"choose": "c1", "why": "the first thumbnail, in a test run"}))
        elif s["kind"] == "review": sub(p, ps(s, {"answers": [{"question": q["id"], "answer": "yes", "note": "fine in this test"} for q in s["questions"]], "decision": "advance"}))
        elif s["kind"] == "decide":
            r = sub(p, {"accept": {"issue": s["issue"], "why": "accepted in the test"}, "reviewer": "test"})
            if r["result"] == "FAIL": sub(p, {"dispute": {"issue": s["issue"], "evidence": "the test stands in for the reviewer on this critique finding"}, "reviewer": "test"})
        elif s["kind"] == "final_review":
            real = CT.load_job(p)["pending"]
            C.case("the delivered package is what is reviewed", real["facts"]["exports"]["status"] == "match" and os.path.isdir(real["package_dir"]), real["facts"]["exports"])
            r = sub(p, good(real, verdict="ready_with_limitations", findings=[{"code": "TEST_LOOK", "class": "aesthetic", "kind": "finish", "region": "picture", "detail": "a test run", "confidence": 0.2, "evidence": "planted", "page": real["pages"][0]["page"]}]))
            assert r["result"] == "PASS", r
        elif s["kind"] == "completion": sub(p, complete_payload(s))
    j = CT.load_job(p)
    C.case("the whole machine runs package, then final review, then completion", seen[-3:] == ["final_review", "completion", "finished"] and j["status"] == "complete", seen[-6:])
    C.case("the completion record is honest about the review", j["completion"]["outcome"] == "complete_with_limitations" and j["final_review"]["verdict"] == "ready_with_limitations", j.get("final_review"))


t_vocabulary()
_d, _out = packaged("base")
_req = request(_d, _out)
for name, fn in (("review", lambda: t_review(_d, _out, _req)), ("exports", t_exports), ("corrections", t_corrections), ("controller", t_controller), ("end to end", t_end_to_end)):
    C.guard(name, fn)
C.finish()
