#!/usr/bin/env python3
"""The explicit final-art review before delivery (SPEC section 44, phase 23): thirteen questions, each answered from pages somebody actually read.

The controller's proof of looking is reused: every page carries a code printed in its pixels and a review without the codes is refused. Software results are inputs:
they are listed beside each question, they can stop an answer of "yes" when they contradict it (a failed export readback, a correction that was undone), and they can never answer a question.
There is no combined number anywhere in the record. Construction, readability, appeal and finish stay four separate judgements, the same format the benchmark records.

  review.py prepare DOC [--package DIR] [--target-px N] [--budget N]     render and stamp the pages; prints what to read and what to answer
  review.py submit DOC RESULT.json                                        record the review; refused unless every page code, question and crop is there
  review.py show DOC                                                      the latest review and whether it still describes the document
  review.py assessment DOC [--case ID] [--out FILE]                       the latest review in the benchmark's assessment format

Inside a controller job the same two halves are the `final_review` step, between packaging and the completion decision.
One JSON verdict on stdout. Exit 0 PASS or WARN, 1 FAIL (refused, or the verdict is not_ready), 2 bad input.
"""
import argparse, hashlib, json, os, re, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
import brief as BR
import controller as CT
import critique as CR
import export as EX
import inspection as IN
import render as R
from core import BadOp, Doc

SCHEMA = "easel.final_review/1"
BENCHMARK_SCHEMA = "easel.benchmark.assessment/1"
# the benchmark's vocabulary (benchmark/run.py). Not imported, because that module puts benchmark/ first on sys.path and its checks.py would shadow easel's checks/ package; tests/test_review.py compares them.
DIMENSIONS = ("construction", "readability", "appeal", "finish")
JUDGEMENTS = ("sound", "mostly_sound", "flawed", "broken", "not_assessable")
CONFIDENCE = ("low", "medium", "high")
ANSWERS = ("yes", "partly", "no", "unsure", "not_applicable")
HOLDS = ("yes", "no", "unsure")
VERDICTS = ("not_ready", "ready_with_limitations", "ready")     # worst first
SCORE_KEY = re.compile(r"(score|rating|beauty|overall|total|grade|points)", re.I)     # same rule as benchmark/run.py

# id, text, page kinds, the answer that means all is well, whether "not_applicable" can be true of a picture. The first eleven are critique.QUESTIONS.
EXTRA_QUESTIONS = (("exports", "Do the exports match the working document?", ("exports",)), ("corrections", "Have later edits preserved earlier corrections?", ("corrections",)))
GOOD_ANSWER = {"gaps": "no"}                                    # the only question where yes is the bad answer
NEVER_NOT_APPLICABLE = ("request", "hierarchy", "light", "gaps", "size", "exports")      # every picture answers these. Characters, clothing, hands and hair may be absent from a prop or a landscape.
INPUT_CODES = {"reads": r"SILHOUETTE|READ|SUBJECT", "pose_expression": r"POSE|GESTURE|EXPRESSION|FACING|GAZE|BALANCE", "anatomy": r"PROPORTION|ANATOMY|CAMERA|HORIZON|FACING|HEAD_|PERSPECTIVE|LIMB|SYMMETR|VANISH",
               "clothing": r"GARMENT|COVER|TORSO_EXPOSED|FABRIC|NECKLINE|STRAP|DRESS", "hands": r"GRIP|HAND|CONTACT|FINGER|FOOT|FEET", "volume": r"HAIR|FOLD|DRAPE|FLAT|VOLUME", "light": r"LIGHT|SHADOW|SHADE|MATERIAL|MUD|RIM|GLOW",
               "hierarchy": r"FOCAL|VALUE|COMPOSITION|HIERARCHY|CONTRAST", "gaps": r"FILL_|TANGENT|NEAR_MISS|GAP|CLIP|HOLE|PEEL|LOOSE|ESCAPE|SPILL|FRINGE", "size": r"SILHOUETTE_READ|SIZE|SMALL|TARGET"}
MIN_NOTE = 15                # characters; a sentence is expected, this only stops an empty gesture
BOILERPLATE_REPEATS = 3      # the same words on this many answers or pages is not a review of them (estimated)
FULL_SIDE = 1400             # longest side of the plain full view (inspection.MAX_PAGE allows 1500; the stamp bar adds 36)
ROWS_PER_PAGE = 4            # corrections shown on one page, so each pair stays large enough to judge
PAIR_SIDE = 380              # one side of a before/after crop (estimated: two across inside the page limit)
FAILING_CONFIDENCE = CR.FAILING_CONFIDENCE
MAX_EXPORT_SIDE = 640        # one panel of the three-panel export comparison


class Refused(Exception):
    """this review is not recorded. Same fields as controller.Refusal, which this module cannot raise when the controller runs as __main__ (it would be a different class)."""
    def __init__(self, code, detail, fix=""): super().__init__(detail); self.code = code; self.detail = detail; self.fix = fix


def questions():
    return [{"id": q, "question": t, "kinds": tuple(k)} for q, t, k in tuple(CR.QUESTIONS) + EXTRA_QUESTIONS]


def good_answer(qid): return GOOD_ANSWER.get(qid, "yes")
def bad_answer(qid): return "yes" if good_answer(qid) == "no" else "no"
def review_dir(doc): return doc.p("review")


# =========================================================================== facts: what software can establish about the delivery
def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def export_facts(doc, st, package_dir):
    """the package's own readback results, the files as they are now, and one pixel comparison made here against the working document. `status`: match | mismatch | stale | no_package"""
    out = {"package": package_dir, "status": "no_package", "problems": [], "formats": {}, "rebuild": None, "pixels": None, "primary": None, "head": None, "doc_head": doc.head}
    manifest_path = os.path.join(package_dir, "manifest.json") if package_dir else None
    if not manifest_path or not os.path.isfile(manifest_path):
        out["problems"].append("no packaged delivery to compare with the working document"); return out
    try: m = json.load(open(manifest_path))
    except ValueError:
        out["status"] = "mismatch"; out["problems"].append("the package manifest cannot be read"); return out
    out["head"] = m.get("head"); bad = []
    out["manifest_sha256"] = _file_sha(manifest_path)
    if m.get("head") != doc.head:
        out["status"] = "stale"; out["problems"].append(f"the package was built from {m.get('head')}, the document is at {doc.head}"); return out
    files = {f["path"]: f for f in m.get("files", [])}
    for rel, f in files.items():                     # the delivered files must still be the ones the manifest records
        if not (rel.startswith("exports/") or rel == "previews/working.png"): continue
        full = os.path.join(package_dir, rel)
        if not os.path.exists(full): bad.append(f"{rel} is missing")
        elif _file_sha(full) != f["sha256"]: bad.append(f"{rel} is not the file that was packaged and read back")
    for fmt, e in (m.get("exports") or {}).items():
        if not isinstance(e, dict) or fmt == "frames" or "skipped" in e: continue
        v = e.get("verification") or {}
        row = {"readback_match": v.get("match"), "reader": v.get("reader"), "limitations": e.get("limitations")}
        if "pixels" in v: row["pixels"] = v["pixels"]
        out["formats"][fmt] = row
        if fmt != "strokes" and v.get("match") is not True: bad.append(f"{fmt}: the readback did not match the artwork ({v.get('reader') or 'no reader'})")
    rb = m.get("rebuild_verification") or {}
    out["rebuild"] = {k: rb.get(k) for k in ("result", "native", "from_ops")}
    if rb.get("result") not in ("PASS", "WARN"): bad.append(f"the rebuild proof says {rb.get('result')}")
    for p in m.get("problems") or []:
        if p.get("severity") == "FAIL" and str(p.get("code", "")).startswith(("EXPORT", "REBUILD", "EDGE")): bad.append(f"{p['code']}: {str(p.get('detail'))[:200]}")
    # our own comparison: the primary raster export against the working document at this head, rendered with the settings the package recorded
    prim = _primary_export(m, package_dir)
    if prim is None: bad.append("no raster export to compare with the working document")
    else:
        o = m.get("output") or {}
        pm, _s2, _aa = EX.render_output(st, float(o.get("scale") or 1.0), None, o.get("aa") or 1)
        flatten = o.get("bg") or ("#ffffff" if prim.lower().endswith((".jpg", ".jpeg")) else None)
        want = np.asarray(R.to_image(pm, flatten).convert("RGBA"), np.uint8)
        try:
            got = np.asarray(Image.open(prim).convert("RGBA"), np.uint8)
            d = EX.diff_stats(want, got); lossy = prim.lower().endswith((".jpg", ".jpeg"))
        except Exception as e:      # a damaged export is a mismatch
            d = {"size_match": False, "unreadable": f"{type(e).__name__}: {e}"}; lossy = False
        out["pixels"] = d; out["primary"] = os.path.relpath(prim, package_dir)
        if not d.get("size_match"): bad.append(f"{out['primary']} is not the working document's size, or cannot be read: {d}")
        elif (d.get("big_diff_px") if lossy else d.get("diff_px")): bad.append(f"{out['primary']} differs from the working document: {d}")
    out["problems"] += bad; out["status"] = "mismatch" if bad else "match"
    return out


def _primary_export(m, package_dir):
    name = m.get("doc_name") or ""
    for ext in ("png", "tif", "jpg"):
        p = os.path.join(package_dir, "exports", f"{name}.{ext}")
        if os.path.isfile(p): return p
    return None


def correction_items(doc, report):
    """every stored correction and every active brief correction, with what software knows about each. Each item must be answered by the reviewer."""
    items = []; lost_sig = {}
    for f in (report or {}).get("findings", []):
        if f["code"] == "CORRECTION_LOST": lost_sig[f["evidence"]["correction"]["signature"]] = f
    rows = (report or {}).get("ledger") or []
    stored = {r["signature"]: r for r in CR.load_ledger(doc)}
    for i, row in enumerate(rows):
        sig = row["signature"]; full = stored.get(sig, {})
        back = lost_sig.get(sig)
        items.append({"id": f"ledger{i + 1}", "source": "ledger", "signature": sig, "code": full.get("code"), "where": full.get("where"), "applied_at": row.get("applied_at"), "text": f"{full.get('code') or sig} on {full.get('where')}", "holds_by_software": bool(row.get("holds")),
                      "at": (back or {}).get("at"), "box": (back or {}).get("box"), "entity": (back or {}).get("entity"), "item": (back or {}).get("item")})
    try: b = BR.load(doc) if os.path.exists(doc.p("brief.json")) else None
    except Exception: b = None
    for c in BR.corrections_for(b) if b else []:
        items.append({"id": c["id"], "source": "brief", "where": c.get("entity"), "entity": c.get("entity"), "applied_at": c.get("doc_head"), "text": c.get("text"), "instruction": c.get("instruction"), "holds_by_software": None})
    return items


# =========================================================================== pages
def _full_page(S, st, path):
    mag = min(st.ppu, FULL_SIDE / max(st.w, st.h)); pm, _ = IN.render(S, None, mag)
    R.save_png(IN.stack_v([IN.on_bg(pm, S.bg), IN.text_strip(["FULL PICTURE, unmarked. Does it satisfy the request? Is the subject and hierarchy clear?"], 1000)]), path)
    return path


def _exports_page(doc, st, facts, path):
    """working | export | difference x8, or a statement that there is nothing to compare"""
    pm, _s2, _aa = EX.render_output(st, 1.0, None, 1); lines = [f"EXPORTS against the working document at {doc.head}. Status: {facts['status']}. Package: {facts.get('package')}."]
    for fmt, row in facts["formats"].items(): lines.append(f"{fmt}: readback match = {row['readback_match']} ({row.get('reader')})")
    if facts.get("rebuild"): lines.append(f"rebuild elsewhere: {facts['rebuild'].get('result')}")
    lines += [f"PROBLEM: {p}"[:200] for p in facts["problems"][:8]]
    working = R.to_image(pm).convert("RGBA"); panels = []
    def shrink(im):
        k = MAX_EXPORT_SIDE / max(im.size)
        return im if k >= 1 else im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    paper = lambda im: Image.alpha_composite(Image.new("RGBA", im.size, (243, 234, 216, 255)), im).convert("RGB")
    panels.append(IN.LK.label(shrink(paper(working)), "working document", 12))
    prim = os.path.join(facts["package"], facts["primary"]) if facts.get("primary") and facts.get("package") else None
    if prim and os.path.isfile(prim):
        try:
            ex = Image.open(prim).convert("RGBA")
            panels.append(IN.LK.label(shrink(paper(ex)), f"exported file as read back: {facts['primary']}", 12))
            a = np.asarray(paper(working.resize(ex.size, Image.LANCZOS) if ex.size != working.size else working), float); b = np.asarray(paper(ex), float)
            diff = np.clip(np.abs(a - b) * 8, 0, 255).astype(np.uint8)
            panels.append(IN.LK.label(shrink(Image.fromarray(diff, "RGB")), "difference x8 (black means identical)", 12))
        except Exception as e: lines.append(f"PROBLEM: the export cannot be read: {type(e).__name__}: {e}")
    else: lines.append("no raster export to show")
    page = IN.side_by_side(panels)
    R.save_png(IN.fit_page(IN.stack_v([page, IN.text_strip(lines, page.width)])), path)
    return path


def _sem_or_none(doc, head):
    try:
        return CR.Sem(doc, doc.state(doc.resolve(head)) if head else doc.state())
    except Exception:
        return None


def _crop_of(sem, f, side):
    try:
        im, _mag, _bu = CR.render_crop(sem, CR.crop_box(sem, f), side)
        im.thumbnail((side, side), Image.LANCZOS); return im
    except Exception:
        return None


def _correction_pages(doc, st, items, out_dir):
    """one row per correction: the picture when the correction was made beside the picture now, at the same crop"""
    now = CR.Sem(doc, st); paths = []
    def placeholder(text):
        blank = Image.new("RGB", (PAIR_SIDE, 28), (24, 22, 28))      # the panel's label sits on top of this row
        return IN.stack_v([blank, IN.text_strip([text], PAIR_SIDE), Image.new("RGB", (PAIR_SIDE, PAIR_SIDE // 2), (24, 22, 28))])
    for page_no, start in enumerate(range(0, len(items), ROWS_PER_PAGE)):
        rows = []
        for it in items[start:start + ROWS_PER_PAGE]:
            f = {k: it[k] for k in ("at", "box", "entity", "item") if it.get(k)}
            located = any(f.get(k) for k in ("at", "box", "item")) or (f.get("entity") and now.bounds_of(None, f["entity"]) is not None)
            box = CR.crop_box(now, f if located else {}); then_sem = _sem_or_none(doc, it.get("applied_at")) if it.get("applied_at") else None
            right = _crop_of(now, {"box": list(box)}, PAIR_SIDE)
            left = _crop_of(then_sem, {"box": list(box)}, PAIR_SIDE) if then_sem is not None else None
            changed = None
            if left is not None and right is not None and left.size == right.size:
                changed = float(np.mean(np.abs(np.asarray(left.convert("RGB"), float) - np.asarray(right.convert("RGB"), float))))
                it["crop_mean_change"] = round(changed, 2)
            panes = [IN.LK.label(left if left is not None else placeholder("no recorded version of the document for this correction" if not it.get("applied_at") else "the document at that point could not be replayed"), f"when corrected ({it.get('applied_at')})", 11),
                     IN.LK.label(right if right is not None else placeholder("not shown"), f"now ({doc.head})", 11)]
            software = {True: "the check that found it stays quiet", False: "THE CHECK THAT FOUND IT IS BACK", None: "no automatic check for this one"}[it.get("holds_by_software")]
            rows.append(IN.stack_v([IN.side_by_side(panes), IN.text_strip([f"{it['id']}: {it.get('text') or ''}"[:170], f"where: {it.get('where')}" + ("" if located else " (not found in the drawing: whole picture shown, use the close-up pages)") + f"   software: {software}" + (f"   crop mean change {changed:.1f}" if changed is not None else "")], 2 * PAIR_SIDE + 6)]))
        path = os.path.join(out_dir, f"corrections_{page_no + 1}.png")
        R.save_png(IN.fit_page(IN.stack_v(rows)), path); paths.append(path)
    return paths


def _inputs_for(qid, report):
    rx = INPUT_CODES.get(qid)
    if not rx: return []
    return [{k: f.get(k) for k in ("id", "code", "where", "class", "confidence")} | {"detail": str(f.get("detail"))[:180]} for f in (report or {}).get("findings", []) if re.search(rx, f["code"])][:8]


def _target_px(doc, target_px):
    if target_px: return int(target_px)
    try:
        if os.path.exists(doc.p("brief.json")):
            tp = BR.value(BR.load(doc), "output.target_px")
            if tp: return int(tp)
    except Exception: pass
    return 96       # the inspection default


def prepare(doc, package_dir=None, job=None, step_id=None, target_px=None, budget=14):
    """render and stamp the pages. -> the request (a controller step, or the file review.py submit answers). The request keeps only salted hashes of the codes."""
    st = doc.state(); job = job or {"doc": os.path.abspath(doc.path)}; step_id = step_id or f"final_{doc.head}"
    tp = _target_px(doc, target_px)
    work = doc.p("review", "work", step_id); shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    shutil.rmtree(os.path.join(CT.ctl_dir(job["doc"]), "pages", step_id), ignore_errors=True)
    try:
        report = CR.run(doc, os.path.join(work, "critique"), request_review=False, save_as_latest=False, target_px=tp); critique_error = None
    except Exception as e:      # a broken evaluator leaves the corrections unmeasured; it must not stop the review, which is where a person or model looks anyway
        report = None; critique_error = f"{type(e).__name__}: {e}"
    man = IN.build_package(doc, st, os.path.join(work, "inspect"), budget=budget, target_px=tp); S = IN.Session(doc, st)
    rows = [(_full_page(S, st, os.path.join(work, "full.png")), "the finished picture, unmarked", "Compare with the request. Then read every page after this one.", "full")]
    for p in man["pages"]: rows.append((os.path.join(work, "inspect", p["file"]), p.get("why") or p["type"], p.get("look_for") or "", p.get("kind") or p["type"]))
    facts = export_facts(doc, st, package_dir)
    rows.append((_exports_page(doc, st, facts, os.path.join(work, "exports.png")), "export readback against the working document", "Is the exported picture the working picture? Is the difference panel black?", "exports"))
    items = correction_items(doc, report)
    for p in _correction_pages(doc, st, items, work) if items else []:
        rows.append((p, "each correction, when it was made and now", "Is each correction still there in the right-hand crop?", "corrections"))
    pages, salt = CT._pages_from(job, step_id, [r[:3] for r in rows])
    for pg, r in zip(pages, rows): pg["kind"] = r[3]; pg["name"] = os.path.basename(pg["page"])
    qs = []
    for q in questions():
        supporting = [p["page"] for p in pages if p["kind"] in q["kinds"]][:6] or [pages[0]["page"]]    # a question with no close-up of its own (hands in a landscape) is answered from the full picture
        qs.append({"id": q["id"], "question": q["question"], "good_answer": good_answer(q["id"]), "pages": supporting, "inputs": _inputs_for(q["id"], report)})
    req = {"schema": SCHEMA, "id": step_id, "kind": "final_review", "mechanical": False, "doc": os.path.abspath(doc.path), "head": doc.head, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "target_px": tp, "package_dir": package_dir, "pages": pages, "salt": salt, "questions": qs,
           "facts": {"exports": facts, "corrections": {"status": "unmeasured" if critique_error else ("none" if not items else "listed"), "items": items, "error": critique_error}},
           "critique_counts": (report or {}).get("counts"), "note": "Read every page and write down each page's code. A software result is an input: read the picture and say what you saw.",
           "answer": {"reviewer": {"kind": "ai|person", "name": "who looked"}, "pages": [{"page": pages[0]["page"], "code": "the code printed on the page", "saw": "what you saw (a sentence, different for each page)"}],
                      "answers": [{"question": qs[0]["id"], "answer": "|".join(ANSWERS), "crops": ["the pages that show it"], "note": "what you saw, in words"}], "corrections": [{"id": "each id in facts.corrections.items", "holds": "|".join(HOLDS), "note": "what the page shows"}],
                      "dimensions": {d: {"judgement": "|".join(JUDGEMENTS), "evidence": "what you saw", "confidence": "|".join(CONFIDENCE)} for d in DIMENSIONS},
                      "findings": [{"code": "SHORT_NAME", "class": "definite|aesthetic", "kind": "construction|finish", "region": "|".join(CR.TIERS), "detail": "...", "confidence": "0..1", "evidence": "what is visible", "page": "the page path", "at": "[x, y] drawing units"}],
                      "verdict": "|".join(VERDICTS), "limits": "what this review could not settle"}}
    return req


# =========================================================================== accepting a review
def _scan_numeric(payload):
    bad = []
    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if SCORE_KEY.search(str(k)) and isinstance(v, (int, float)) and not isinstance(v, bool): bad.append(f"{path}{k}")
                walk(v, f"{path}{k}.")
        elif isinstance(o, list):
            for i, v in enumerate(o): walk(v, f"{path}[{i}].")
    walk(payload); return bad


def _same_words(texts):
    seen = {}
    for t in texts: seen[re.sub(r"\W+", " ", str(t)).strip().lower()] = seen.get(re.sub(r"\W+", " ", str(t)).strip().lower(), 0) + 1
    return next((t for t, n in seen.items() if n >= BOILERPLATE_REPEATS and t), None)


def floor_of(answers, each, dims, findings, facts):
    """the best verdict these answers allow -> (verdict, blocking reasons, limitations). Nothing is averaged: one blocking reason decides."""
    block = []; limit = []
    for q in questions():
        a = answers[q["id"]]["answer"]; note = answers[q["id"]]["note"]
        if a == bad_answer(q["id"]): block.append(f"{q['id']}: {note}"[:300])
        elif a in ("partly", "unsure"): limit.append(f"{q['id']} ({a}): {note}"[:300])
    if facts["exports"]["status"] != "match": block.append("exports: " + ("; ".join(facts["exports"]["problems"]) or facts["exports"]["status"])[:300])
    for it in facts["corrections"]["items"]:
        if it.get("holds_by_software") is False: block.append(f"corrections: {it['id']} {it.get('text')} is undone")
        elif each.get(it["id"], {}).get("holds") == "no": block.append(f"corrections: {it['id']} {it.get('text')}: {each[it['id']].get('note')}"[:300])
        elif each.get(it["id"], {}).get("holds") == "unsure": limit.append(f"corrections: {it['id']} unsure: {each[it['id']].get('note')}"[:300])
    if facts["corrections"]["status"] == "unmeasured": limit.append(f"corrections could not be checked automatically: {facts['corrections'].get('error')}"[:300])
    for d in DIMENSIONS:
        j = dims[d]["judgement"]
        if j == "broken" or (j == "flawed" and d in ("construction", "readability")): block.append(f"{d} is {j}: {dims[d]['evidence']}"[:300])
        elif j in ("flawed", "not_assessable"): limit.append(f"{d} is {j}: {dims[d]['evidence']}"[:300])
    for f in findings:
        if f["class"] == "definite" and f["confidence"] >= FAILING_CONFIDENCE: block.append(f"finding {f['code']}: {f['detail']}"[:300])
        else: limit.append(f"finding {f['code']}: {f['detail']}"[:300])
    return ("not_ready" if block else "ready_with_limitations" if limit else "ready"), block, limit


def accept(doc, request, payload):
    """validate and store one review -> the record. Raises Refused and stores nothing when the review is not a real look at these pages."""
    if not isinstance(payload, dict): raise Refused("REVIEW_FIELD", "a review is a JSON object", "see the answer format in the request")
    numeric = _scan_numeric(payload)
    if numeric: raise Refused("REVIEW_SCORE", f"numeric scores are refused (no single beauty score): {numeric[:6]}", "say what is wrong and where; four separate judgements in words")
    if doc.head != request["head"]: raise Refused("REVIEW_STALE", f"this review was prepared at {request['head']}, the document is at {doc.head}", "prepare it again and look again")
    rv = payload.get("reviewer")
    if not isinstance(rv, dict) or rv.get("kind") not in ("ai", "person") or not str(rv.get("name") or "").strip(): raise Refused("REVIEW_FIELD", "reviewer is {kind: ai|person, name}", "reviewer")
    bad = CT.check_stamps(request, payload)
    if bad: raise Refused("REVIEW_PAGES", "this review is refused: " + "; ".join(bad[:5]), "read every page and copy its printed code")
    repeated = _same_words([p.get("saw") for p in payload.get("pages", []) if isinstance(p, dict)])
    if repeated: raise Refused("REVIEW_BOILERPLATE", f"the same words were given for {BOILERPLATE_REPEATS} or more pages: '{repeated[:80]}'", "say what is on each page")
    pages = {os.path.abspath(p["page"]) for p in request["pages"]}; by_base = {os.path.basename(p["page"]): os.path.abspath(p["page"]) for p in request["pages"]}
    def known(p): return os.path.abspath(p) if os.path.abspath(p) in pages else by_base.get(os.path.basename(str(p)))
    got = {}
    for i, a in enumerate(payload.get("answers") or []):
        if not isinstance(a, dict) or a.get("question") in got: raise Refused("REVIEW_FIELD", f"answers[{i}] is not an object or repeats a question", "one entry per question")
        got[a.get("question")] = a
    wanted = {q["id"]: q for q in request["questions"]}
    missing = [q for q in wanted if q not in got]
    if missing: raise Refused("REVIEW_UNANSWERED", f"unanswered: {missing}", "answer all thirteen questions")
    unknown = [q for q in got if q not in wanted]
    if unknown: raise Refused("REVIEW_FIELD", f"unknown questions: {unknown}", "use the ids in the request")
    items = request["facts"]["corrections"]["items"]
    answers = {}
    for qid, a in got.items():
        if a.get("answer") not in ANSWERS: raise Refused("REVIEW_FIELD", f"{qid}: answer is one of {ANSWERS}", "answers")
        note = str(a.get("note") or "").strip()
        if len(note) < MIN_NOTE: raise Refused("REVIEW_FIELD", f"{qid}: say what you saw (a sentence)", "note")
        if a["answer"] == "not_applicable" and (qid in NEVER_NOT_APPLICABLE or (qid == "corrections" and items)): raise Refused("REVIEW_FIELD", f"{qid}: not_applicable is not true of this picture", "answer it")
        cited = [known(c) for c in (a.get("crops") or [])]
        if not cited: raise Refused("REVIEW_CROPS", f"{qid}: name the pages that support this answer", "crops")
        if None in cited: raise Refused("REVIEW_PAGE", f"{qid}: a cited page is not one of this review's pages", "cite the pages you were given")
        own = {os.path.abspath(p) for p in wanted[qid]["pages"]}
        if not own & set(cited): raise Refused("REVIEW_CROPS", f"{qid}: cite at least one of this question's own pages: {sorted(os.path.basename(p) for p in own)}", "crops")
        answers[qid] = {"question": wanted[qid]["question"], "answer": a["answer"], "note": note, "crops": sorted(set(cited))}
    repeated = _same_words(a["note"] for a in answers.values())
    if repeated: raise Refused("REVIEW_BOILERPLATE", f"the same note was given for {BOILERPLATE_REPEATS} or more questions: '{repeated[:80]}'", "answer each question from what you saw")
    each = {}
    for c in payload.get("corrections") or []:
        if isinstance(c, dict) and c.get("id"):
            if c.get("holds") not in HOLDS: raise Refused("REVIEW_FIELD", f"correction {c['id']}: holds is one of {HOLDS}", "corrections")
            if len(str(c.get("note") or "").strip()) < MIN_NOTE: raise Refused("REVIEW_FIELD", f"correction {c['id']}: say what the page shows", "corrections")
            each[c["id"]] = c
    missed = [it["id"] for it in items if it["id"] not in each]
    if missed: raise Refused("REVIEW_CORRECTIONS", f"say whether each correction still holds: {missed}", "corrections")
    dims = {}
    for d in DIMENSIONS:
        v = (payload.get("dimensions") or {}).get(d) or {}
        if v.get("judgement") not in JUDGEMENTS: raise Refused("REVIEW_FIELD", f"dimensions.{d}.judgement is one of {JUDGEMENTS}", "dimensions")
        if v.get("confidence") not in CONFIDENCE: raise Refused("REVIEW_FIELD", f"dimensions.{d}.confidence is one of {CONFIDENCE}", "dimensions")
        if len(str(v.get("evidence") or "").strip()) < MIN_NOTE: raise Refused("REVIEW_FIELD", f"dimensions.{d}.evidence must say what was seen", "dimensions")
        dims[d] = {"judgement": v["judgement"], "evidence": v["evidence"], "confidence": v["confidence"]}
    if not str(payload.get("limits") or "").strip(): raise Refused("REVIEW_FIELD", "limits must state what this review could not settle", "limits")
    try: findings = CT._validate_findings(payload, request["pages"])
    except CT.Refusal as r: raise Refused(r.code, r.detail, r.fix)
    # re-measured now: a delivered file can change between preparing the review and answering it
    st = doc.state(); facts = {"exports": export_facts(doc, st, request.get("package_dir")), "corrections": request["facts"]["corrections"]}
    ex = facts["exports"]
    if ex["status"] != "match" and answers["exports"]["answer"] == "yes":
        raise Refused("REVIEW_CONTRADICTS_EVIDENCE", f"the exports do not match the working document ({ex['status']}): {'; '.join(ex['problems'])[:400]}", "look at the exports page and answer what it shows")
    undone = [it["id"] for it in items if it.get("holds_by_software") is False]
    if undone and answers["corrections"]["answer"] == "yes":
        raise Refused("REVIEW_CONTRADICTS_EVIDENCE", f"stored corrections are undone: {undone}", "look at the corrections page and answer what it shows")
    if undone and any(each[i]["holds"] == "yes" for i in undone):
        raise Refused("REVIEW_CONTRADICTS_EVIDENCE", f"the check that a correction fixed has fired again, so it cannot be said to hold: {undone}", "say no, or fix the later edit that undid it")
    if any(c["holds"] == "no" for c in each.values()) and answers["corrections"]["answer"] == "yes":
        raise Refused("REVIEW_CONTRADICTS_EVIDENCE", "an item is marked as not holding, but the answer says later edits preserved the corrections", "answer no or partly")
    floor, blocking, limitations = floor_of(answers, each, dims, findings, facts)
    verdict = payload.get("verdict")
    if verdict not in VERDICTS: raise Refused("REVIEW_FIELD", f"verdict is one of {VERDICTS}", "verdict")
    if VERDICTS.index(verdict) > VERDICTS.index(floor):
        raise Refused("REVIEW_VERDICT", f"the answers allow at most {floor}: {'; '.join((blocking or limitations)[:4])[:600]}", "the verdict follows from what was answered; change the drawing, or the answers if they were wrong")
    if verdict == "not_ready" and not (blocking or findings): raise Refused("REVIEW_FIELD", "a not_ready verdict must say what is wrong: a finding, or an answer that says so", "findings")
    rec = {"schema": SCHEMA, "status": "reviewed", "doc": os.path.abspath(doc.path), "head": doc.head, "step": request["id"], "created": time.strftime("%Y-%m-%d %H:%M:%S"), "reviewer": {"kind": rv["kind"], "name": rv["name"]},
           "pages": [{"page": p["page"], "kind": p.get("kind"), "saw": next(x.get("saw") for x in payload["pages"] if isinstance(x, dict) and os.path.abspath(x.get("page", "")) == os.path.abspath(p["page"]))} for p in request["pages"]],
           "answers": answers, "corrections": [{"id": it["id"], "source": it["source"], "text": it.get("text"), "holds_by_software": it.get("holds_by_software"), "holds": each[it["id"]]["holds"], "note": each[it["id"]]["note"]} for it in items],
           "dimensions": dims, "findings": findings, "facts": facts, "verdict": verdict, "floor": floor, "blocking": blocking, "limitations": limitations, "limits": payload["limits"], "software_results_are_inputs_only": True}
    os.makedirs(review_dir(doc), exist_ok=True)
    n = len([f for f in os.listdir(review_dir(doc)) if f.endswith(".json") and f != "request.json"])
    path = doc.p("review", f"{doc.head}_{n:03d}.json")
    CT._atomic_write(path, json.dumps(rec, indent=1, default=str)); rec["file"] = path
    if request.get("package_dir") and os.path.isdir(request["package_dir"]):
        shutil.copy2(path, os.path.join(request["package_dir"], "final_review.json"))
    if findings:        # the findings join the critique ranking too (same as the controller's stage reviews)
        try:
            CR.accept_review(doc, {"reviewer": rv["name"], "head": doc.head, "answers": [], "findings": [dict(f, page=os.path.basename(f["page"])) for f in findings]},
                             request={"read_order": [p["page"] for p in request["pages"]], "questions": [], "base": review_dir(doc)})
        except Exception as e: rec["critique_store_error"] = f"{type(e).__name__}: {e}"
    return rec


def summary(rec):
    """what the controller keeps and shows"""
    return {k: rec.get(k) for k in ("file", "head", "verdict", "floor", "blocking", "limitations", "limits")} | {"package": (rec["facts"]["exports"] or {}).get("package"), "exports": rec["facts"]["exports"]["status"], "dimensions": {d: rec["dimensions"][d]["judgement"] for d in DIMENSIONS}}


# =========================================================================== reading a recorded review
def latest(doc):
    d = review_dir(doc)
    if not os.path.isdir(d): return None
    names = sorted(f for f in os.listdir(d) if f.endswith(".json") and f != "request.json")
    if not names: return None
    names.sort(key=lambda n: os.path.getmtime(os.path.join(d, n)))
    rec = json.load(open(os.path.join(d, names[-1]))); rec["file"] = os.path.join(d, names[-1])
    return rec


def assessment(rec, case=None, regression=None):
    """the record in the benchmark's format (benchmark/run.py assess). No combined number exists to carry over; each answer stays in its own question."""
    return {"schema": BENCHMARK_SCHEMA, "case": case or os.path.basename(rec["doc"]), "status": "reviewed", "reviewer": rec["reviewer"], "looked_at": [os.path.basename(p["page"]) for p in rec["pages"]], "dimensions": rec["dimensions"], "regression": regression,
            "section44": {a["question"]: {"answer": a["answer"], "note": a["note"]} for a in rec["answers"].values()}, "limits": rec["limits"]}


# =========================================================================== command line
def emit(obj):
    print(json.dumps(obj, indent=1, default=str)); sys.stdout.flush()


def _public(req):
    out = {k: v for k, v in req.items() if k != "salt"}
    out["pages"] = [{k: v for k, v in p.items() if k != "code_sha"} for p in req["pages"]]
    return out


def cmd_prepare(a):
    doc = Doc(BR.doc_path(a.doc)); req = prepare(doc, a.package, target_px=a.target_px, budget=a.budget)
    os.makedirs(review_dir(doc), exist_ok=True); CT._atomic_write(doc.p("review", "request.json"), json.dumps(req, indent=1, default=str))
    emit(dict(_public(req), tool="easel.final_review", cmd="prepare", result="PASS", problems=[], next_actions=[f"Read each page, then: review.py submit {doc.path} RESULT.json"])); return 0


def cmd_submit(a):
    doc = Doc(BR.doc_path(a.doc)); rp = doc.p("review", "request.json")
    if not os.path.exists(rp): raise BadOp("nothing prepared", f"review.py prepare {doc.path} --package DIR")
    try: rec = accept(doc, json.load(open(rp)), json.load(sys.stdin) if a.result == "-" else json.load(open(a.result)))
    except Refused as r:
        emit({"tool": "easel.final_review", "cmd": "submit", "result": "FAIL", "problems": [{"code": r.code, "where": "review", "detail": r.detail, "fix": r.fix, "severity": "FAIL"}], "stored": False, "next_actions": ["nothing was recorded"]}); return 1
    os.remove(rp)
    verdict_fail = rec["verdict"] == "not_ready"
    emit({"tool": "easel.final_review", "cmd": "submit", "result": "FAIL" if verdict_fail else ("WARN" if rec["verdict"] != "ready" else "PASS"), "stored": rec["file"], "verdict": rec["verdict"], "floor": rec["floor"], "blocking": rec["blocking"], "limitations": rec["limitations"],
          "problems": [{"code": "NOT_READY", "where": "review", "detail": x, "fix": "change the drawing and review again", "severity": "FAIL"} for x in rec["blocking"]], "next_actions": ["fix what blocks it, package again, and review again"] if verdict_fail else []})
    return 1 if verdict_fail else 0


def cmd_show(a):
    doc = Doc(BR.doc_path(a.doc)); rec = latest(doc)
    if rec is None: emit({"tool": "easel.final_review", "cmd": "show", "result": "WARN", "review": None, "problems": [{"code": "NOT_REVIEWED", "where": doc.path, "detail": "no final review is recorded", "fix": f"review.py prepare {doc.path} --package DIR", "severity": "WARN"}], "next_actions": []}); return 0
    stale = rec["head"] != doc.head
    emit({"tool": "easel.final_review", "cmd": "show", "result": "WARN" if stale or rec["verdict"] != "ready" else "PASS", "stale": stale, "head": doc.head, "review": rec, "problems": [{"code": "REVIEW_STALE", "where": doc.path, "detail": f"reviewed {rec['head']}, now at {doc.head}", "fix": "review again", "severity": "WARN"}] if stale else [], "next_actions": []}); return 0


def cmd_assessment(a):
    doc = Doc(BR.doc_path(a.doc)); rec = latest(doc)
    if rec is None: raise BadOp("no final review is recorded", f"review.py prepare {doc.path} --package DIR")
    out = assessment(rec, a.case)
    if a.out: json.dump(out, open(a.out, "w"), indent=1)
    emit({"tool": "easel.final_review", "cmd": "assessment", "result": "PASS", "assessment": out, "problems": [], "next_actions": [f"benchmark/run.py assess PACKAGE --from {a.out}"] if a.out else []}); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="review.py", description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("doc"); p.add_argument("--package"); p.add_argument("--target-px", type=int); p.add_argument("--budget", type=int, default=14)
    p = sp.add_parser("submit"); p.add_argument("doc"); p.add_argument("result")
    p = sp.add_parser("show"); p.add_argument("doc")
    p = sp.add_parser("assessment"); p.add_argument("doc"); p.add_argument("--case"); p.add_argument("--out")
    a = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "submit": cmd_submit, "show": cmd_show, "assessment": cmd_assessment}[a.cmd](a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BadOp as e:
        emit({"tool": "easel.final_review", "result": "FAIL", "problems": [{"code": "BAD_INPUT", "where": "args", "detail": str(e), "fix": e.fix, "severity": "FAIL"}], "next_actions": [e.fix] if e.fix else []})
        sys.exit(2)
