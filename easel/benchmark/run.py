#!/usr/bin/env python3
"""easel quality benchmark: repeatable evidence that development improves drawing (SPEC section 42).

Cases are regressions from mistakes Mitch actually caught, and fixed briefs of increasing difficulty. Automatic checks can
only find some things; each case says what is automatic and what has to be seen. There is no single score, and a case stays
`unreviewed` until someone records a visual assessment.

  run.py list [--kind regression|brief] [--tier N]
  run.py show CASE
  run.py score CASE --doc DOC.easel --out DIR [--marks MARKS.json] [--external VERDICT.json]
        automatic checks + required close-up crops + an unreviewed assessment.json in DIR
  run.py assess DIR --from ASSESSMENT.json     record a visual assessment (see `run.py record-format`)
  run.py assess DIR --mark-unreviewed          reset a package to unreviewed
  run.py record-format                         the assessment schema, printed
  run.py report DIR [DIR...]                   per-package rows, deliberately no aggregate
  run.py selftest

One JSON object on stdout. Exit 0 PASS/WARN, 1 FAIL, 2 bad input. `score` is never PASS: an unreviewed package is at best WARN.
MARKS.json (optional): {"head_px": N, "points": {"sternum": [x, y]}, "crops": {"NAME": [x, y, w, h]}, "asymmetric_neckline": bool}
in canvas units; use it when a hand-placed drawing has no anchors.
Run with <TOOLS_DIR>/.venv/bin/python
"""
import argparse, glob, json, os, re, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
EASEL = os.path.dirname(HERE)
sys.path.insert(0, EASEL); sys.path.insert(0, HERE)

TOOL = "easel.benchmark"
DIMENSIONS = ("construction", "readability", "appeal", "finish")
JUDGEMENTS = ("sound", "mostly_sound", "flawed", "broken", "not_assessable")
CONFIDENCE = ("low", "medium", "high")
ANSWERS = ("yes", "partly", "no", "unsure", "not_applicable")
DEFECT = ("absent", "present", "unsure")
SECTION44 = ("Does it satisfy the request?", "Does the character read clearly?", "Are the pose and expression convincing?",
             "Are anatomy and perspective coherent?", "Are clothing fit and coverage correct?", "Are hands and contacts believable?",
             "Do hair and fabric describe volume?", "Are light, shadow, and materials consistent?", "Does the scene have a clear hierarchy?",
             "Are unintended gaps, tangencies, or clipping errors visible?", "Does it work at the intended viewing size?",
             "Do the exports match the working document?", "Have later edits preserved earlier corrections?")
UNCERTAINTY = ("Automatic checks here find only what they name. Heuristics are calibrated on a handful of our own drawings. Passing proves "
               "nothing about appeal, and an UNMEASURED check is not a pass. Construction, readability, appeal and finish are separate "
               "visual judgements, there is no combined score, and a case is unreviewed until someone has looked at the crops.")
SCORE_KEY = re.compile(r"(score|rating|beauty|overall|total|grade|points)", re.I)

CASE_REQUIRED = {"regression": ("id", "kind", "title", "brief", "failure", "source", "evidence", "expected", "automatic", "requires_looking", "required_crops"),
                 "brief": ("id", "kind", "title", "tier", "category", "brief", "content", "required_crops", "automatic", "requires_looking", "held_out")}
AUTO_REQUIRED = ("id", "kind", "what", "confidence", "calibration_n", "limits")


class Bad(Exception):
    def __init__(self, detail, fix="", where="args"):
        super().__init__(detail); self.detail = detail; self.fix = fix; self.where = where


def P(code, where, detail, fix, severity="WARN", **kw):
    return dict(code=code, where=where, detail=detail, fix=fix, severity=severity, **kw)


def emit(obj, code=None):
    probs = obj.setdefault("problems", [])
    for p in probs: p.setdefault("severity", "WARN")
    if "result" not in obj:
        sev = [p["severity"] for p in probs]
        obj["result"] = "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS"
    obj.setdefault("next_actions", []); obj.setdefault("tool", TOOL)
    print(json.dumps(obj, indent=1, default=str))
    sys.exit(code if code is not None else (1 if obj["result"] == "FAIL" else 0))


# ---------------------------------------------------------------------- cases
def validate_case(c):
    """list of schema errors for one case"""
    errs = []
    kind = c.get("kind")
    if kind not in CASE_REQUIRED: return [f"kind must be regression or brief, got {kind!r}"]
    errs += [f"missing field {f}" for f in CASE_REQUIRED[kind] if f not in c]
    for a in c.get("automatic", []) or []:
        errs += [f"automatic check {a.get('id')}: missing {f}" for f in AUTO_REQUIRED if f not in a]
        if a.get("confidence") not in CONFIDENCE: errs.append(f"automatic check {a.get('id')}: confidence must be one of {CONFIDENCE}")
    for cr in c.get("required_crops", []) or []:
        errs += [f"crop {cr.get('name')}: missing {f}" for f in ("name", "why", "fallback_frac") if f not in cr]
    if kind == "regression":
        if not c.get("evidence"): errs.append("regression needs at least one evidence image")
        if not c.get("requires_looking"): errs.append("requires_looking must say what software cannot settle")
    if kind == "brief":
        if c.get("tier") not in (1, 2, 3, 4): errs.append("tier must be 1 to 4")
        if not isinstance(c.get("held_out"), bool): errs.append("held_out must be true or false")
        if not c.get("content"): errs.append("content requirements are empty")
    if not c.get("required_crops"): errs.append("required_crops is empty: nothing would get looked at closely")
    return errs


def load_cases():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "cases", "*.json"))):
        data = json.load(open(f))
        for c in (data if isinstance(data, list) else [data]):
            c["_file"] = os.path.relpath(f, EASEL)
            errs = validate_case(c)
            if errs: raise Bad(f"{os.path.basename(f)} {c.get('id')}: " + "; ".join(errs), "fix the case file", f)
            if c["id"] in out: raise Bad(f"duplicate case id {c['id']}", "ids are unique", f)
            out[c["id"]] = c
    return out


def get_case(cid):
    cases = load_cases()
    if cid not in cases: raise Bad(f"no case named {cid}", "see `run.py list`", cid)
    return cases[cid]


def evidence_path(p):
    return p if os.path.isabs(p) else os.path.join(EASEL, p)


def cmd_list(a):
    rows = []
    for c in load_cases().values():
        if a.kind and c["kind"] != a.kind: continue
        if a.tier and c.get("tier") != a.tier: continue
        rows.append({"id": c["id"], "kind": c["kind"], "tier": c.get("tier"), "category": c.get("category"), "title": c["title"], "held_out": c.get("held_out")})
    emit({"command": "list", "cases": rows, "count": len(rows), "next_actions": ["run.py show CASE", "run.py score CASE --doc DOC.easel --out DIR"]})


def cmd_show(a):
    c = get_case(a.case)
    miss = [e["path"] for e in c.get("evidence", []) if not os.path.exists(evidence_path(e["path"]))]
    probs = [P("EVIDENCE_MISSING", c["id"], f"missing evidence file {m}", "restore it, or copy it under benchmark/evidence", "FAIL") for m in miss]
    emit({"command": "show", "case": c, "problems": probs, "next_actions": [f"Read {evidence_path(e['path'])}" for e in c.get("evidence", []) if e["path"].endswith(".png")]})


# ---------------------------------------------------------------------- scoring
def scale_for(st):
    """export scale multiplies st.W/st.H (canvas x ppu), not the canvas size"""
    return min(3.0, max(1.0, 1800.0 / max(st.W, st.H)))


def locate(crop, ctx_anchors, hu, marks, canvas):
    """(x, y, w, h, how): marks > anchors > a declared fallback fraction (flagged, because it may miss)"""
    if (marks.get("crops") or {}).get(crop["name"]):
        x, y, w, h = marks["crops"][crop["name"]]; return x, y, w, h, "marks"
    pt = ctx_anchors(crop["anchors"]) if crop.get("anchors") else None
    if pt is not None and hu and crop.get("box_heads"):
        bw, bh = crop["box_heads"]; dx, dy = crop.get("offset_heads", (0, 0))
        w, h = bw * hu, bh * hu; return pt[0] + dx * hu - w / 2, pt[1] + dy * hu - h / 2, w, h, "anchor"
    fx, fy, fw, fh = crop["fallback_frac"]
    return fx * canvas[0], fy * canvas[1], fw * canvas[0], fh * canvas[1], "fallback_frac"


def make_crops(case, st, ctx, full_png, scale, out):
    from PIL import Image
    im = Image.open(full_png).convert("RGB"); W, H = im.size; crops = []; problems = []
    scale = W / float(st.w)   # output pixels per canvas unit (export scale x ppu)
    os.makedirs(os.path.join(out, "crops"), exist_ok=True)
    for cr in case["required_crops"]:
        x, y, w, h, how = locate(cr, ctx.anchor, ctx.hu, ctx.marks, (st.w, st.h))
        x0 = max(0, int(x * scale)); y0 = max(0, int(y * scale)); x1 = min(W, int((x + w) * scale)); y1 = min(H, int((y + h) * scale))
        if x1 - x0 < 8 or y1 - y0 < 8:
            problems.append(P("CROP_EMPTY", cr["name"], f"crop '{cr['name']}' falls outside the canvas", "pass --marks with a box for it", "FAIL")); continue
        c = im.crop((x0, y0, x1, y1)); z = max(1.0, 640.0 / max(c.size))
        if z > 1: c = c.resize((int(c.width * z), int(c.height * z)), Image.LANCZOS)
        p = os.path.join("crops", cr["name"] + ".png"); c.save(os.path.join(out, p))
        crops.append({"name": cr["name"], "path": p, "why": cr["why"], "located_by": how, "box_canvas": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)], "zoom": round(z * scale, 2)})
        if how == "fallback_frac":
            problems.append(P("CROP_LOCATION_GUESSED", cr["name"], f"crop '{cr['name']}' uses a fixed canvas fraction because the document has no matching anchor; it may miss the subject", "view the crop; pass --marks with the box if it missed"))
    return crops, problems


def assessment_template(case, crops):
    return {"schema": "easel.benchmark.assessment/1", "case": case["id"], "status": "unreviewed", "reviewer": None, "looked_at": [],
            "dimensions": {d: {"judgement": None, "evidence": None, "confidence": None} for d in DIMENSIONS},
            "regression": {"defect": None, "note": None} if case["kind"] == "regression" else None,
            "section44": {q: {"answer": None, "note": None} for q in SECTION44},
            "limits": None, "must_look_at": ["full.png"] + [c["path"] for c in crops]}


def cmd_score(a):
    import core
    case = get_case(a.case)
    if not os.path.isdir(a.doc): raise Bad(f"no easel document at {a.doc}", "pass an existing DOC.easel folder", "--doc")
    marks = json.load(open(a.marks)) if a.marks else {}
    external = json.load(open(a.external)) if a.external else None
    out = os.path.abspath(a.out)
    if os.path.exists(os.path.join(out, "assessment.json")):
        prev = json.load(open(os.path.join(out, "assessment.json")))
        if prev.get("status") == "reviewed": raise Bad(f"{out} holds a reviewed assessment; scoring would overwrite it", "pick a new --out, or run assess --mark-unreviewed first", "--out")
    os.makedirs(out, exist_ok=True)
    try:
        doc = core.Doc(a.doc); st = doc.state()
    except Exception as e:
        raise Bad(f"could not replay {a.doc}: {e}", "the document must replay under the current engine", "--doc")
    import export as EX, checks as K
    scale = scale_for(st); full = os.path.join(out, "full.png")
    EX.png(st, full, scale, None, "#f3ead8")
    engine, eng_err = None, None
    finished = os.path.join(out, ".finished_for_hip_arc.png")   # rasterfacing was calibrated on transparent 2x exports; other renders move its numbers
    try:
        import check as C
        EX.png(st, finished, 2.0)
        engine, _ = C.run(doc, st, None, None, 96, None, None, set(), None, finished=finished, construction=bool(case.get("engine_construction")))
    except Exception as e:
        eng_err = str(e)
    finally:
        if os.path.exists(finished): os.remove(finished)
    ctx = K.Ctx.from_state(st, engine, marks, external)
    probs = []; results = []
    if eng_err: probs.append(P("ENGINE_CHECK_ERROR", "easel check", eng_err, "see `easel.py check`; engine-based checks are UNMEASURED"))
    for spec in case["automatic"]:
        fn = K.KINDS.get(spec["kind"])
        if fn is None: raise Bad(f"{case['id']}: unknown check kind {spec['kind']}", f"one of {sorted(K.KINDS)}", case["_file"])
        try: r = fn(ctx, spec)
        except Exception as e: r = K.result("UNMEASURED", f"check crashed: {e}", "report this as a benchmark bug")
        results.append(dict(r, id=spec["id"], kind=spec["kind"], what=spec["what"], confidence=spec["confidence"], calibration_n=spec["calibration_n"], limits=spec["limits"]))
        st_ = r["status"]; where = f"{case['id']}.{spec['id']}"
        if st_ == "FAIL": probs.append(P(spec["id"].upper(), where, r["detail"], r["fix"], "FAIL", confidence=spec["confidence"]))
        elif st_ == "WARN": probs.append(P(spec["id"].upper(), where, r["detail"], r["fix"], "WARN", confidence=spec["confidence"], calibration_n=spec["calibration_n"]))
        elif st_ == "UNMEASURED": probs.append(P("UNMEASURED_" + spec["id"].upper(), where, r["detail"], r["fix"], "WARN"))
    crops, cprob = make_crops(case, st, ctx, full, scale, out); probs += cprob
    probs.append(P("VISUAL_REVIEW_PENDING", case["id"], "automatic checks cannot judge this drawing; no assessment is recorded yet", "look at full.png and every crop, then record an assessment with `run.py assess`"))
    tmpl = assessment_template(case, crops)
    json.dump(tmpl, open(os.path.join(out, "assessment.json"), "w"), indent=1)
    package = {"schema": "easel.benchmark.package/1", "case": case["id"], "case_kind": case["kind"], "title": case["title"], "doc": os.path.abspath(a.doc),
               "head": doc.head, "ops": len(doc.effective()[0]), "canvas": [st.w, st.h], "generated": time.strftime("%Y-%m-%d %H:%M"),
               "automatic": results, "crops": crops, "full": "full.png", "review_status": "unreviewed", "requires_looking": case["requires_looking"],
               "expected": case.get("expected") or case.get("content"), "uncertainty": UNCERTAINTY}
    json.dump(package, open(os.path.join(out, "package.json"), "w"), indent=1, default=str)
    emit({"command": "score", "case": case["id"], "package": out, "review_status": "unreviewed", "automatic": [{k: r[k] for k in ("id", "status", "detail", "confidence", "calibration_n")} for r in results],
          "crops": [c["path"] for c in crops], "uncertainty": UNCERTAINTY, "problems": probs,
          "next_actions": [f"Read {os.path.join(out, 'full.png')}"] + [f"Read {os.path.join(out, c['path'])}" for c in crops] + [f"run.py assess {out} --from ASSESSMENT.json"]})


# ---------------------------------------------------------------------- assessments
def validate_assessment(rec, tmpl):
    """schema errors for a recorded visual assessment; no combined number may enter the record"""
    errs = []
    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if SCORE_KEY.search(str(k)) and isinstance(v, (int, float)) and not isinstance(v, bool): errs.append(f"{path}{k}: numeric score fields are not allowed (no single beauty score)")
                walk(v, f"{path}{k}.")
        elif isinstance(o, list):
            for i, v in enumerate(o): walk(v, f"{path}[{i}].")
    walk(rec)
    if rec.get("status") not in ("reviewed", "unreviewed"): errs.append("status must be reviewed or unreviewed")
    if rec.get("status") == "unreviewed": return errs
    rv = rec.get("reviewer") or {}
    if rv.get("kind") not in ("ai", "person") or not rv.get("name"): errs.append("reviewer needs kind (ai or person) and name")
    miss = [p for p in tmpl.get("must_look_at", []) if p not in (rec.get("looked_at") or [])]
    if miss: errs.append("looked_at is missing " + ", ".join(miss))
    dims = rec.get("dimensions") or {}
    for d in DIMENSIONS:
        v = dims.get(d) or {}
        if v.get("judgement") not in JUDGEMENTS: errs.append(f"dimensions.{d}.judgement must be one of {JUDGEMENTS}")
        if v.get("confidence") not in CONFIDENCE: errs.append(f"dimensions.{d}.confidence must be one of {CONFIDENCE}")
        if not v.get("evidence"): errs.append(f"dimensions.{d}.evidence must say what was seen")
    if tmpl.get("regression") is not None and (rec.get("regression") or {}).get("defect") not in DEFECT:
        errs.append(f"regression.defect must be one of {DEFECT}")
    s44 = rec.get("section44") or {}
    for q in SECTION44:
        if (s44.get(q) or {}).get("answer") not in ANSWERS: errs.append(f"section44 {q!r}: answer must be one of {ANSWERS}")
    if not rec.get("limits"): errs.append("limits must state what this review could not settle")
    return errs


def cmd_assess(a):
    out = os.path.abspath(a.dir); pk = os.path.join(out, "package.json"); am = os.path.join(out, "assessment.json")
    if not os.path.exists(pk): raise Bad(f"{out} is not a benchmark package", "run `run.py score` first", a.dir)
    package = json.load(open(pk))
    tmpl = json.load(open(am)) if os.path.exists(am) else {"must_look_at": ["full.png"] + [c["path"] for c in package["crops"]]}
    tmpl.setdefault("regression", {} if package.get("case_kind") == "regression" else None)
    if a.mark_unreviewed:
        rec = assessment_template({"id": package["case"], "kind": package.get("case_kind", "brief")}, package["crops"])
    else:
        if not a.frm: raise Bad("pass --from ASSESSMENT.json or --mark-unreviewed", "see run.py record-format", "assess")
        rec = json.load(open(a.frm))
        rec.setdefault("must_look_at", tmpl.get("must_look_at", []))
        errs = validate_assessment(rec, tmpl)
        if errs: raise Bad("invalid assessment: " + "; ".join(errs), "see `run.py record-format`", a.frm)
    json.dump(rec, open(am, "w"), indent=1)
    package["review_status"] = rec["status"]; json.dump(package, open(pk, "w"), indent=1, default=str)
    probs = []
    defect = (rec.get("regression") or {}).get("defect")
    if defect == "present": probs.append(P("REGRESSION_DEFECT_SEEN", package["case"], "the reviewer saw the original defect in this drawing", "fix the cause and rescore", "FAIL"))
    if rec["status"] == "unreviewed": probs.append(P("VISUAL_REVIEW_PENDING", package["case"], "marked unreviewed", "record a visual assessment"))
    emit({"command": "assess", "package": out, "review_status": rec["status"], "problems": probs, "next_actions": [f"run.py report {out}"]})


def cmd_record_format(a):
    emit({"command": "record-format", "schema": "easel.benchmark.assessment/1", "dimensions": list(DIMENSIONS), "judgements": list(JUDGEMENTS), "confidence": list(CONFIDENCE),
          "regression_defect": list(DEFECT), "section44_answers": list(ANSWERS), "section44_questions": list(SECTION44),
          "rules": ["status is 'unreviewed' or 'reviewed'; score writes an unreviewed template", "a reviewed record must list every file in must_look_at under looked_at",
                    "each dimension is judged separately, with evidence and confidence; nothing combines them", "numeric fields named score, rating, beauty, overall, total, grade or points are rejected",
                    "limits must state what the review could not settle"],
          "example": {"status": "reviewed", "reviewer": {"kind": "ai", "name": "claude"}, "looked_at": ["full.png", "crops/hips.png"],
                      "dimensions": {"construction": {"judgement": "mostly_sound", "evidence": "pelvis creases meet at the centre, far thigh still short", "confidence": "medium"}},
                      "regression": {"defect": "absent", "note": "no arc below the hips"}, "limits": "single static view; cannot speak to the pose in motion"}})


def cmd_report(a):
    rows = []
    for d in a.dirs:
        pk = os.path.join(d, "package.json")
        if not os.path.exists(pk): raise Bad(f"{d} is not a benchmark package", "run `run.py score` first", d)
        p = json.load(open(pk)); rec = json.load(open(os.path.join(d, "assessment.json")))
        counts = {}
        for r in p["automatic"]: counts[r["status"]] = counts.get(r["status"], 0) + 1
        rows.append({"package": d, "case": p["case"], "generated": p.get("generated"), "doc": p.get("doc"), "review_status": rec.get("status"), "automatic_counts": counts,
                     "regression_defect": (rec.get("regression") or {}).get("defect"),
                     "dimensions": {k: (rec.get("dimensions") or {}).get(k, {}).get("judgement") for k in DIMENSIONS}})
    probs = [P("VISUAL_REVIEW_PENDING", r["package"], f"{r['case']} is unreviewed", "look at the package and record an assessment") for r in rows if r["review_status"] != "reviewed"]
    emit({"command": "report", "rows": rows, "uncertainty": UNCERTAINTY, "note": "no aggregate is computed on purpose; read each row", "problems": probs})


def main():
    ap = argparse.ArgumentParser(prog="run.py"); sp = ap.add_subparsers(dest="cmd")
    p = sp.add_parser("list"); p.add_argument("--kind", choices=("regression", "brief")); p.add_argument("--tier", type=int)
    p = sp.add_parser("show"); p.add_argument("case")
    p = sp.add_parser("score"); p.add_argument("case"); p.add_argument("--doc", required=True); p.add_argument("--out", required=True); p.add_argument("--marks"); p.add_argument("--external")
    p = sp.add_parser("assess"); p.add_argument("dir"); p.add_argument("--from", dest="frm"); p.add_argument("--mark-unreviewed", action="store_true")
    sp.add_parser("record-format")
    p = sp.add_parser("report"); p.add_argument("dirs", nargs="+")
    sp.add_parser("selftest")
    if len(sys.argv) < 2:
        emit({"command": "help", "result": "FAIL", "problems": [P("BAD_INPUT", "args", "no command given", "run.py list|show|score|assess|record-format|report|selftest", "FAIL")]}, 2)
    try:
        a = ap.parse_args()
    except SystemExit:
        emit({"command": "help", "result": "FAIL", "problems": [P("BAD_INPUT", "args", "could not parse arguments", "run.py -h", "FAIL")]}, 2)
    try:
        if a.cmd == "selftest":
            import selftest as T
            T.main(run_script=os.path.abspath(__file__))
            return
        {"list": cmd_list, "show": cmd_show, "score": cmd_score, "assess": cmd_assess, "record-format": cmd_record_format, "report": cmd_report}[a.cmd](a)
    except Bad as e:
        emit({"command": a.cmd, "result": "FAIL", "problems": [P("BAD_INPUT", e.where, e.detail, e.fix, "FAIL")]}, 2)
    except (OSError, json.JSONDecodeError) as e:
        emit({"command": a.cmd, "result": "FAIL", "problems": [P("BAD_INPUT", "args", str(e), "check the file paths and JSON", "FAIL")]}, 2)


if __name__ == "__main__":
    main()
