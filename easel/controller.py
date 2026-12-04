#!/usr/bin/env python3
"""easel controller (phase 17): the autonomous drawing loop as a resumable state machine. SPEC sections 1, 5, 39 and the loop table.

The tool cannot look. The calling AI is the eyes: `next` returns exactly one step (ops to run, or pages to Read with questions), `submit` takes the
result and the structured findings, and every decision is recorded in DOC/controller/job.json (atomic, fsynced), so a kill or a new session continues
from the document as it is. Visual judgement is recorded here, never simulated: no review of real pages (their burned-in codes) means no reviewed stage.

  easel.py controller start DOC --request TEXT [--brief F] [--w W --h H | --long 800] [--ppu 1] [--recipe ID] [--budget '{"iterations": 10, ...}']
  easel.py controller next DOC                       # the single next step (idempotent until submitted)
  easel.py controller submit DOC [RESULT.json|-]     # the step's result: ops ran, findings, decisions (an ops step takes no payload)
  easel.py controller advance DOC                    # run mechanical steps until one needs eyes or a decision; prints that step
  easel.py controller status DOC                     # stages, issue ledger, budget, the pending step
One JSON object on stdout; exit 0 PASS/WARN, 1 FAIL, 2 bad input."""
import argparse, copy, hashlib, json, os, re, secrets, shutil, signal, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import brief as BR  # noqa: E402
import artdirection as ADR  # noqa: E402
import core  # noqa: E402
from core import BadOp, Doc  # noqa: E402
import stages as ST  # noqa: E402

SCHEMA = 1
DEFAULT_BUDGET = {"iterations": 14, "reviews": 30, "compute_s": 1500.0, "wall_s": 14400.0, "ops_steps": 70}   # estimated limits for one drawing; override with --budget
IDLE_GAP_S = 900.0        # estimated: a longer silence between commands is an interrupted session, not working time
DIMINISHING_WINDOW = 3    # corrections with less than this share of improvement in a row stop the loop (estimated)
DIMINISHING_SHARE = 0.05
GUARD = {"contrast_loss": 12.0, "edge_loss": 0.30, "subject_change": 0.25, "colour_collapse": 0.4}   # cross-check limits; all estimated (L* points and shares)
TIER_SIDE = {"coarse": 520, "medium": 760, "full": 1024}
PAGE_CAP = {"coarse": 2, "medium": 3, "full": 5}
CODE_ALPHABET = "ACDEFGHJKLMNPQRTUVWXY34679"


class Refusal(Exception):
    """a submission was refused: nothing was recorded"""
    def __init__(self, code, detail, fix=""): super().__init__(detail); self.code = code; self.detail = detail; self.fix = fix


def _crash_point(name):
    """test hook: EASEL_CTRL_CRASH=name dies with SIGKILL exactly here, to prove recovery"""
    if os.environ.get("EASEL_CTRL_CRASH") == name: os.kill(os.getpid(), signal.SIGKILL)


# =========================================================================== persistence
def ctl_dir(path): return os.path.join(path, "controller")


def job_path(path): return os.path.join(ctl_dir(path), "job.json")


def _atomic_write(path, text):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(os.path.dirname(path), os.O_RDONLY)
    try: os.fsync(dfd)
    finally: os.close(dfd)


def save_job(job):
    job["updated"] = time.time()
    _atomic_write(job_path(job["doc"]), json.dumps(job, indent=1, default=str))


def load_job(path):
    p = job_path(path)
    if not os.path.exists(p): raise BadOp(f"no controller job in {path}", "start one: easel.py controller start DOC --request '...'")
    return json.load(open(p))


def journal(job, _event, **kw):
    """an append-only record of what happened, fsynced; a torn last line is skipped by readers"""
    row = {"t": round(time.time(), 2), "event": _event, **kw}
    jp = os.path.join(ctl_dir(job["doc"]), "journal.jsonl")
    with open(jp, "a") as f:
        f.write(json.dumps(row, default=str) + "\n"); f.flush(); os.fsync(f.fileno())


def read_journal(path):
    jp = os.path.join(ctl_dir(path), "journal.jsonl")
    rows = []
    if os.path.exists(jp):
        for line in open(jp):
            try: rows.append(json.loads(line))
            except ValueError: pass
    return rows


def _now_step(job):
    job["seq"] += 1
    return f"s{job['seq']:04d}"


# =========================================================================== budgets and costs
def _spend(job, key, amount=1.0): job["spent"][key] = round(job["spent"].get(key, 0.0) + amount, 3)


def _touch_wall(job):
    """working time: gaps longer than IDLE_GAP_S between commands are not charged"""
    now = time.time(); last = job.get("last_command") or now; gap = now - last
    if gap <= IDLE_GAP_S: job["spent"]["wall_s"] = round(job["spent"].get("wall_s", 0.0) + max(0.0, gap), 2)
    job["last_command"] = now


def budget_exceeded(job):
    """the first budget that has run out, or None"""
    for k, limit in job["budget"].items():
        if job["spent"].get(k, 0.0) >= limit: return k
    return None


def _timed(job, fn, *a, **k):
    t0 = time.time()
    try: return fn(*a, **k)
    finally: _spend(job, "compute_s", time.time() - t0)


# =========================================================================== the picture: measures independent of any one finding
def _composite(st):
    import render as R
    return R.composite(st, include=lambda L: L.export)


def canvas_hash(st, box=None):
    """pixels rounded to 8 bits; identical pictures hash the same, the basis of oscillation and preservation checks"""
    pm = _composite(st)
    if box is not None:
        x, y, w, h = [int(round(v * st.ppu)) for v in box]; y0 = max(0, y); x0 = max(0, x); pm = pm[y0:max(y0 + 1, y + h), x0:max(x0 + 1, x + w)]
    return hashlib.sha1(np.round(np.clip(pm, 0, 1) * 255).astype(np.uint8).tobytes()).hexdigest()[:20]


def picture_metrics(st):
    """a bundle of independent measurements: if one improves while these get worse, the picture was not improved (SPEC 39)"""
    import look as LK
    pm = _composite(st); a = pm[..., 3]; L = LK.lstar(pm[..., :3])
    Lv = L[a > 0.5] if (a > 0.5).any() else L.ravel()
    edges = float(np.abs(np.diff(L, axis=0)).mean() + np.abs(np.diff(L, axis=1)).mean()) / 2
    rgb = (pm[..., :3][a > 0.5] * 255).astype(np.uint8)
    if len(rgb) > 40000: rgb = rgb[:: len(rgb) // 40000]
    colours = len(np.unique(rgb >> 3, axis=0)) if len(rgb) else 0
    return {"contrast": round(float(np.percentile(Lv, 95) - np.percentile(Lv, 5)), 2), "median_L": round(float(np.median(Lv)), 2), "edge_energy": round(edges, 4),
            "subject_coverage": round(float((a > 0.5).mean()), 4), "colours": colours, "items": int(sum(len(L2.items) for L2 in st.layers if L2.kind == "vector"))}


def output_blank(st):
    """is the drawing, draft layers included, just one flat tone?"""
    import render as R
    pm = R.composite(st, include=lambda L: (L.export or L.draft) and L.kind != "guide")
    return float(np.std(pm[..., :3][pm[..., 3] > 0.5])) < 0.01 if (pm[..., 3] > 0.5).any() else True


def guard_metrics(before, after, target_improved=True):
    """the cross-check: the targeted measure may improve, but not at the picture's expense. -> a list of what was sacrificed"""
    out = []
    if before["contrast"] - after["contrast"] > GUARD["contrast_loss"]: out.append(f"value contrast fell from {before['contrast']} to {after['contrast']}")
    if before["edge_energy"] > 0 and (before["edge_energy"] - after["edge_energy"]) / before["edge_energy"] > GUARD["edge_loss"]: out.append(f"edge energy (detail) fell from {before['edge_energy']} to {after['edge_energy']}")
    if before["subject_coverage"] > 0 and abs(before["subject_coverage"] - after["subject_coverage"]) / before["subject_coverage"] > GUARD["subject_change"]: out.append(f"the drawing's coverage changed from {before['subject_coverage']} to {after['subject_coverage']}")
    if before["colours"] > 8 and (before["colours"] - after["colours"]) / before["colours"] > GUARD["colour_collapse"]: out.append(f"distinct colours fell from {before['colours']} to {after['colours']}")
    if before.get("items") and after["items"] < before["items"] * 0.8: out.append(f"items fell from {before['items']} to {after['items']}: drawing was deleted")
    return out if target_improved else []


# =========================================================================== issue ledger
def _issue_row(job, source, stage, code, where, detail, fix, cls, severity, impact, signature, finding_id=None, region=None, evidence=None):
    job["issue_seq"] += 1
    return {"id": f"I{job['issue_seq']}", "source": source, "stage": stage, "code": code, "where": where, "detail": detail, "fix": fix, "class": cls, "severity": severity, "impact": round(float(impact), 3), "signature": signature, "finding_id": finding_id,
            "region": region, "evidence": evidence, "status": "open", "opened_at": job["seq"], "history": [{"event": "opened", "seq": job["seq"]}], "reopened": 0, "attempts": 0}


def _find_issue(job, signature): return next((i for i in job["ledger"] if i["signature"] == signature), None)


def open_issues(job, cls=None): return [i for i in job["ledger"] if i["status"] == "open" and (cls is None or i["class"] == cls)]


def open_here(job, sid):
    """open issues this stage answers for. An issue raised at a later stage waits while the job re-does earlier work after a return; it is due again when that stage comes back."""
    at = ST.index(sid)
    return [i for i in open_issues(job) if i["stage"] not in ST.ORDER or ST.index(i["stage"]) <= at]


def _reopen(job, issue, why):
    issue["status"] = "open"; issue["reopened"] += 1; issue["history"].append({"event": "reopened", "seq": job["seq"], "why": why}); journal(job, "issue_reopened", issue=issue["id"], why=why)
    if issue["reopened"] >= 2:
        job["flags"]["oscillation"] = {"issue": issue["id"], "code": issue["code"], "why": f"{issue['code']} on {issue['where']} has been fixed and has come back {issue['reopened']} times"}


def _resolve_issue(job, issue, how, evidence, status="resolved"):
    issue["status"] = status; issue["resolution"] = {"by": how, "evidence": evidence, "seq": job["seq"]}; issue["history"].append({"event": status, "seq": job["seq"], "by": how})
    journal(job, f"issue_{status}", issue=issue["id"], by=how)


def _sync_source(job, source, stage, rows, scoped=True):
    """rows = current findings of one source at this stage. Any open issue from this source no longer present is resolved (re-measured, evidence recorded); any resolved issue back again reopens.
    scoped: only compare against this stage's issues; False for checks that keep running at later stages (one issue per check, carried forward)."""
    seen = set()
    for r in rows:
        sig = r["signature"]; seen.add(sig)
        cur = _find_issue(job, sig)
        if cur is None:
            job["ledger"].append(_issue_row(job, source, stage, r["code"], r["where"], r["detail"], r.get("fix"), r["class"], r["severity"], r["impact"], sig, r.get("finding_id"), r.get("region"), r.get("evidence")))
            journal(job, "issue_opened", issue=job["ledger"][-1]["id"], code=r["code"], where=r["where"])
        elif cur["status"] in ("resolved",) and cur["source"] == source:
            _reopen(job, cur, f"{source} reports it again at stage {stage}")
        else:
            cur["finding_id"] = r.get("finding_id", cur.get("finding_id")); cur["detail"] = r["detail"]; cur["where"] = r["where"]    # a re-run renumbers findings and re-measures them
    for i in job["ledger"]:
        if i["source"] == source and (not scoped or i["stage"] == stage) and i["status"] == "open" and i["signature"] not in seen:
            _resolve_issue(job, i, source, f"no longer reported at {source} re-check, head {job.get('head')}")


def _objective(job):
    """the amount of open trouble: every open issue weighted by what it costs the picture"""
    return round(sum(i["impact"] for i in open_issues(job)), 3)


# =========================================================================== checkpoints and document state
def checkpoint(job, doc, why):
    """a named pointer at the current head, made before every risky edit; history is never overwritten"""
    job["cp_seq"] += 1; name = f"ctl/cp/{job['cp_seq']:04d}"
    if doc.head is not None:
        doc.refs["branches"][name] = doc.head; doc.save_refs()
    rec = {"name": name, "head": doc.head, "why": why, "seq": job["seq"]}
    job["checkpoints"].append(rec); journal(job, "checkpoint", **rec)
    return rec


def restore(job, doc, cp, why):
    """move the working branch back to a checkpoint"""
    if doc.head is not None:
        tag = f"ctl/old/{job['cp_seq']:04d}_{len(job['checkpoints'])}"; doc.refs["branches"][tag] = doc.head
    doc.refs["branches"][doc.branch] = cp["head"]; doc.save_refs(); job["head"] = cp["head"]
    journal(job, "restored", to=cp["name"], head=cp["head"], why=why)


def _doc(job): return Doc(job["doc"])


def _params_hash(p): return hashlib.sha1(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _protected_violations(job, st):
    """regions a review marked as successful must not change when a different one is being revised"""
    bad = []
    for reg in job.get("protected", []):
        if canvas_hash(st, reg["box"]) != reg["hash"]: bad.append(reg["name"])
    return bad


def _record_state(job, doc, st, stage, why):
    """one row of revision history; the canvas hash is the oscillation signal"""
    h = canvas_hash(st); mt = picture_metrics(st)
    last = job["revisions"][-1] if job["revisions"] else None     # a repeat of the very last state is no revision at all, not an oscillation
    earlier = None if last is None or last["canvas"] == h or not why.startswith("correction") else next(      # a stage output or a restored checkpoint repeating a picture is normal; a correction landing on an old picture is not
(r for r in reversed(job["revisions"][:-1]) if r["canvas"] == h), None)
    row = {"n": len(job["revisions"]) + 1, "stage": stage, "why": why, "head": doc.head, "canvas": h, "params": _params_hash(job["params"]), "metrics": mt, "objective": _objective(job), "seq": job["seq"]}
    job["revisions"].append(row)
    if earlier and why.startswith(("correction", "return", "revise")):
        job["flags"]["oscillation"] = {"revision": row["n"], "same_as": earlier["n"], "canvas": h, "why": f"revision {row['n']} is pixel-identical to revision {earlier['n']}: the job is going back and forth"}
        journal(job, "oscillation", **job["flags"]["oscillation"]); job.setdefault("oscillation_log", []).append(job["flags"]["oscillation"])
    return row, mt


# =========================================================================== start
def start(a):
    path = BR.doc_path(a.doc)
    if os.path.exists(job_path(path)): raise BadOp(f"{path} already has a controller job", "continue it: easel.py controller next DOC (or use a new document path)")
    if not (a.request or a.brief): raise BadOp("start needs --request or --brief", "--request 'a portrait of ...'")
    b = json.load(open(a.brief)) if a.brief else BR.draft(a.request)
    if a.brief: b = BR.normalize(b)
    ad = ADR.derive(b)
    spec = BR.output_spec(b)
    long_side = float(a.long or 800); k = long_side / max(spec["w"], spec["h"])
    W = float(a.w) if a.w else float(round(spec["w"] * k)); H = float(a.h) if a.h else float(round(spec["h"] * k))
    if not (a.w or a.h) and (BR.get(b, "output.w") or {}).get("origin") != "given":      # an unset output follows the subject: a scene wants landscape, a head portrait orientation
        rec0 = ST.select_recipe(b, ad, a.recipe)
        if rec0.get("recipe") in ("prop_scene", "landscape") and H > W: W, H = H, W
    d = Doc.create(path, W, H, ppu=float(a.ppu), seed=int(a.seed), note=(b.get("title") or "")[:80])
    os.makedirs(ctl_dir(d.path), exist_ok=True)
    b = BR.save(d, b, author="controller", note="drafted from the request"); ad = ADR.save(d, ad, author="controller", note="derived from the brief")
    rec = ST.select_recipe(b, ad, a.recipe)
    budget = dict(DEFAULT_BUDGET); budget.update({k: float(v) for k, v in json.loads(a.budget).items()} if a.budget else {})
    canvas = {"w": W, "h": H, "ppu": float(a.ppu)}
    params = ST.RECIPES[rec["recipe"]].params(b, ad, canvas) if rec["recipe"] else {}
    job = {"schema": SCHEMA, "job": hashlib.sha1(f"{path}{time.time()}".encode()).hexdigest()[:8], "doc": os.path.abspath(d.path), "request": b.get("request") or a.request, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running", "stop_reason": None, "canvas": canvas,
           "output": {"w": spec["w"], "h": spec["h"], "scale": round(spec["w"] / W, 3), "target_px": spec.get("target_px")}, "recipe": rec, "extract": ST.extract(b), "params": params, "budget": budget, "spent": {}, "seq": 0, "issue_seq": 0, "cp_seq": 0,
           "final_review_required": bool(getattr(a, "final_review", True)), "cursor": {"stage": -1, "phase": "understand"}, "stages": {s: {"status": "pending", "reviewed": False, "review_head": None} for s in ST.ORDER}, "pending": None, "ledger": [], "revisions": [], "checkpoints": [], "protected": [], "reviews": [], "flags": {}, "composition": {}, "fingerprints": {}, "head": d.head, "correction_log": {}, "param_history": [_params_hash(params)], "last_command": time.time(), "completion": None}
    save_job(job); journal(job, "started", recipe=rec.get("recipe"), canvas=canvas, budget=budget)
    return {"tool": "easel.controller", "cmd": "start", "result": "PASS" if rec["recipe"] else "WARN", "doc": job["doc"], "job": job["job"], "recipe": rec, "extract": job["extract"], "open_questions": BR.open_fields(b)[:20], "budget": budget, "canvas": canvas, "problems": [] if rec["recipe"] else [{"code": "NO_RECIPE", "where": "recipe", "detail": rec["why"], "fix": "see --recipe or extend stages.RECIPES", "severity": "WARN"}],
            "next_actions": [f"easel.py controller next {job['doc']}"]}


# =========================================================================== reconciling a job with its document (interrupted sessions, kills, outside edits)
def _subset(want, have):
    if isinstance(want, dict) and isinstance(have, dict): return all(k in have and _subset(v, have[k]) for k, v in want.items())
    return want == have


def _ops_landed(doc, step):
    """did this step's ops reach the document? Ordinary ops by their cause tag, updates by the value now in the target op."""
    cause = step["cause"]; chain = doc.chain()
    want = [o for o in step["ops"] if o.get("op") != "update"]
    have = sum(1 for r in chain if r["op"].get("cause") == cause)
    if have != len(want): return False
    for u in (o for o in step["ops"] if o.get("op") == "update"):
        rec = next((r for r in chain if r["op"].get("label") == u["target"]), None)
        if rec is None or not _subset(u["set"], rec["op"]): return False
    return True


def reconcile(job, doc):
    """on every command: finish steps that really ran, refuse ones that did not, and take the document as it now is"""
    notes = []
    if doc.head == job.get("head"): return notes
    step = job.get("pending")
    if step and step["kind"] == "ops" and _ops_landed(doc, step):
        notes.append(f"step {step['id']} ran but was never submitted; adopted"); journal(job, "recovered_ops", step=step["id"])
        _accept_ops(job, doc, step); return notes
    if step and step["kind"] == "correct":     # a correction interrupted before its result was recorded: the document moved, restore the safe point
        cp = next((c for c in reversed(job["checkpoints"]) if c["name"] == step.get("checkpoint")), None)
        if cp: restore(job, doc, cp, "interrupted correction"); job["pending"] = None; notes.append(f"correction {step['id']} was interrupted; document restored to its checkpoint"); return notes
    if step and step["kind"] == "final_review": job["pending"] = None; notes.append("the document moved while a final review was pending; it must be prepared again")
    # an edit the controller did not make: continue from the document as it is, and mark what has been judged as stale
    journal(job, "external_edit", was=job.get("head"), now=doc.head); notes.append(f"the document moved outside the controller ({job.get('head')} -> {doc.head}); continuing from it, stage reviews after the change are stale")
    job["head"] = doc.head
    for s in ST.ORDER:
        S = job["stages"][s]
        if S.get("review_head") and S["review_head"] != doc.head: S["reviewed"] = False
    job["flags"]["external_edit"] = doc.head
    return notes


# =========================================================================== page rendering (proof of looking: a code in the pixels of every page)
def _stamp(src, dst, code):
    import look as LK
    im = Image.open(src).convert("RGB")
    bar = Image.new("RGB", (im.width, 36), (24, 22, 28)); d = ImageDraw.Draw(bar)
    d.text((10, 7), f"EASEL REVIEW  page code: {code}", fill=(240, 220, 120), font=LK._font(18))
    out = Image.new("RGB", (im.width, im.height + 36), (24, 22, 28)); out.paste(im, (0, 0)); out.paste(bar, (0, im.height)); out.save(dst)


def _code_hash(salt, code): return hashlib.sha1(f"{salt}{code.upper().strip()}".encode()).hexdigest()[:16]


def _page_blank(path):
    im = np.asarray(Image.open(path).convert("L"), float)
    return float(im[24:].std()) < 1.0      # the top strip holds the view's label


def _pages_from(job, step_id, rows):
    """rows of (source png, why, look_for) -> stamped pages. The code is on the page only; the job keeps its salted hash."""
    d = os.path.join(ctl_dir(job["doc"]), "pages", step_id); os.makedirs(d, exist_ok=True); salt = secrets.token_hex(4); pages = []
    for i, (src, why, look_for) in enumerate(rows):
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(4))
        dst = os.path.join(d, f"p{i + 1:02d}_{os.path.basename(src)}"); _stamp(src, dst, code)
        pages.append({"page": dst, "why": why, "look_for": look_for, "code_sha": _code_hash(salt, code), "sha1": hashlib.sha1(open(dst, "rb").read()).hexdigest()[:16]})
    return pages, salt


def render_stage_pages(job, doc, sid, step_id):
    """coarse early, expensive late: the tier decides how much is rendered and read"""
    import look as LK, inspection as IN, render as R
    st = doc.state(); tier = ST.STAGE[sid]["tier"]; side = TIER_SIDE[tier]
    drafts = [L for L in st.layers if L.draft and L.kind != "guide" and not L.export]    # draft layers never export, and the views draw only what exports: a rough must still be seen by its reviewer
    for L in drafts: L.export = True
    try: return _render_stage_pages(job, doc, st, sid, step_id, tier, side)
    finally:
        for L in drafts: L.export = False


def _render_stage_pages(job, doc, st, sid, step_id, tier, side):
    import look as LK, inspection as IN
    tmp = os.path.join(ctl_dir(job["doc"]), "render", step_id); os.makedirs(tmp, exist_ok=True); rows = []
    if sid == "composition":      # the chosen framing, drawn as masses at reading size; the real document holds only guides and a flat ground at this stage
        import explore as EX
        rec = ST.RECIPES[job["recipe"]["recipe"]]; W, H = job["params"]["canvas"]; ppu = 520.0 / max(W, H); big = os.path.join(tmp, "chosen.easel"); shutil.rmtree(big, ignore_errors=True)
        td = Doc.create(big, W, H, ppu=ppu, seed=1, note="chosen composition"); bst = EX._apply(td, "main", rec.thumb(job["params"]))
        for v, why, look in (("full", "the chosen framing as masses", "does the placement read? any awkward crop?"), ("value", "the same masses in value", "does the value plan hold?")):
            out = os.path.join(tmp, f"{v}.png"); LK.render_view(td, bst, v, out, side=520); rows.append((out, why, look))
        return _pages_from(job, step_id, rows)
    def view(v, why, look_for, guides=False, sd=None):
        out = os.path.join(tmp, f"{v}.png"); LK.render_view(doc, st, v, out, side=sd or side, include_guides=guides)
        rows.append((out, why, look_for))
    if tier == "coarse":
        view("full", "the stage result with its guides", "does the placement or line of action read?", guides=True)
        if sid == "composition": view("value", "the masses in value", "does the value plan hold?")
    elif tier == "medium":
        if sid == "construction":
            try: view("construction", "construction guides over the forms", "do the forms and landmarks agree?")
            except BadOp: pass
            view("full", "the construction as drawn", "is this sound enough to build on?", guides=True)
        else:
            view("full", "the stage result, full picture", "does this stage's output do its job?", guides=sid in ("rough", "design"))
            view("value", "value structure", "are the value groups clear?")
        if sid == "cleanup":
            view("contour", "contour pass only", "clean lines: gaps, tangents, wobble?")
    else:
        pk = os.path.join(tmp, "inspect"); man = IN.build_package(doc, st, pk, budget=PAGE_CAP["full"] + 3, target_px=job["output"].get("target_px") or 96)
        order = man["reading_order"]; cropped = [p for p in man["pages"] if p["file"] in order]
        keep = [p for p in cropped if p["type"] in ("overview", "sizes", "values", "passes")] + [p for p in cropped if p["type"] not in ("overview", "sizes", "values", "passes", "alpha")]
        for p in keep[:PAGE_CAP["full"]]:
            rows.append((os.path.join(pk, p["file"]), f"{p['type']}: {p.get('why') or ''}", p.get("look_for") or "see the caption"))
    rows = [r for r in rows if not _page_blank(r[0])] or rows     # a pass view with nothing in it (no line items classified, say) is not a page to review
    return _pages_from(job, step_id, rows)


# =========================================================================== stage work
def _finish_blocked(job, sid):
    """finishing waits for sound construction: reasons this finishing stage may not start"""
    if not ST.STAGE[sid]["finishing"]: return []
    out = []
    unreviewed = [s for s in ST.ORDER[:ST.index(sid)] if ST.STAGE[s]["structural"] and not job["stages"][s]["reviewed"]]
    if unreviewed: out.append({"code": "NOT_REVIEWED", "detail": f"structural stage(s) not reviewed with real pages: {', '.join(unreviewed)}"})
    opened = [i for i in open_issues(job, "construction")]
    if opened: out.append({"code": "CONSTRUCTION_OPEN", "detail": f"open construction issues: {', '.join(i['id'] + ' ' + i['code'] for i in opened[:6])}"})
    return out


def _subject_centre(job, name):
    """where the built subject really is on the canvas (recorded item bounds), once construction has drawn it"""
    doc = Doc(job["doc"]); st = doc.state(); rec = st.rulers.get(f"solid:cam:{name}") or {}
    want = set(rec.get("items") or [])
    if not want: return None
    bx = []
    for L in st.layers:
        for it in L.items:
            if it.get("id") in want and it.get("geom") is not None and not it["geom"].is_empty: bx.append(it["geom"].bounds)
    if not bx: return None
    a = np.array(bx); return [round(float((a[:, 0].min() + a[:, 2].max()) / 2), 1), round(float((a[:, 1].min() + a[:, 3].max()) / 2), 1)]


def _ctx(job):
    rid = job["recipe"]["recipe"]; focal = ST.focal_of(rid, job["params"])
    if rid == "prop_scene":
        real = _subject_centre(job, job["params"]["name"])
        if real: focal = real
    return {"chosen": (job.get("composition") or {}).get("chosen"), "focal": focal, "style": "realistic"}


def _compile(job, sid):
    rec = ST.RECIPES[job["recipe"]["recipe"]]; ops = rec.compile(sid, job["params"], _ctx(job))
    return ops


def _write_ops(job, step_id, ops):
    d = os.path.join(ctl_dir(job["doc"]), "steps"); os.makedirs(d, exist_ok=True); p = os.path.join(d, f"{step_id}.ops.jsonl")
    with open(p, "w") as f:
        for o in ops: f.write(json.dumps(o) + "\n")
    return p


def _step_ops(job, doc, sid, ops):
    sid_idx = ST.index(sid); step_id = _now_step(job); cause = f"controller:{job['job']}:{step_id}"
    tagged = []
    for o in ops:
        o = dict(o)
        if o.get("op") != "update": o.setdefault("cause", cause)
        tagged.append(o)
    risky = any(o.get("op") == "update" for o in tagged) or sid_idx > 0
    cp = checkpoint(job, doc, f"before {sid} ops") if risky else None
    path = _write_ops(job, step_id, tagged)
    step = {"id": step_id, "kind": "ops", "stage": sid, "ops": tagged, "ops_file": path, "cause": cause, "count": len(tagged), "checkpoint": cp["name"] if cp else None, "head_before": doc.head,
            "run": f"easel.py batch {job['doc']} {path}", "then": f"easel.py controller submit {job['doc']}  # no payload needed; the controller verifies the ops landed", "mechanical": True}
    job["pending"] = step; job["stages"][sid].setdefault("started_head", doc.head)
    journal(job, "step", id=step_id, kind="ops", stage=sid, count=len(tagged))
    return step


def _accept_ops(job, doc, step):
    """the ops are in the document: run the stage's gates (a render that fails is reported as such and retried)"""
    sid = step["stage"]
    job["head"] = doc.head; job["pending"] = None; _spend(job, "ops_steps")
    job["cursor"]["phase"] = "gate"; S = job["stages"][sid]; S["status"] = "ops_done"
    journal(job, "ops_landed", step=step["id"], head=doc.head)


def _check_fn(doc, st, tier):
    """the document's own checks, once per construction flag; coarse tiers skip them"""
    import check as CK
    cache = {}
    def fn(construction=False):
        if construction not in cache:
            probs, _stats = CK.run(doc, st, construction=construction, out_dir=os.path.join(doc.path, "looks"), ignore=("PALETTE_OFF",))      # recipes derive shade colours in code; an unregistered tint is not a defect here
            cache[construction] = probs
        return cache[construction]
    return fn


def run_gate(job, doc, sid):
    """deterministic gates plus, at the full tier, the critique; findings become ledger issues"""
    stage = ST.STAGE[sid]; st = doc.state(); S = job["stages"][sid]; fn = _check_fn(doc, st, stage["tier"])
    probs = _timed(job, ST.gate, sid, doc, st, job, fn)
    if ST.index(sid) >= ST.index("rough") and output_blank(st):
        probs.append(ST.P("STAGE_OUTPUT_BLANK", sid, "nothing but a flat tone is visible at this stage, so a review could only look at an empty page", "the stage's ops or layer flags hid the drawing", cls="construction"))
    gate_rows = []; grouped = {}
    for p in probs:
        if p.get("severity") != "FAIL": continue
        grouped.setdefault(p.get("code"), []).append(p)
    for code, group in grouped.items():         # one issue per check code: a dozen NEAR_MISS lines are one thing to decide about
        p = group[0]; cls = p.get("cls") or ST.classify(code); where = p.get("where") or sid
        if len(group) > 1: where = f"{where} (+{len(group) - 1} more)"
        gate_rows.append({"signature": f"gate|{code}|{'check' if sid in ST.CHECK_STAGES and not code.startswith('VALUE_') else sid}", "code": code, "where": where, "detail": (p.get("detail") or "") + (f"; {len(group)} instances" if len(group) > 1 else ""), "fix": p.get("fix"), "class": cls, "severity": "FAIL", "impact": 0.85 if cls == "construction" else 0.6})
    _sync_source(job, "gate", sid, gate_rows, scoped=sid not in ST.CHECK_STAGES)
    S["gates"] = [{"code": p.get("code"), "where": p.get("where"), "detail": p.get("detail"), "severity": p.get("severity")} for p in probs]
    # fingerprint of the construction, kept from the moment that stage is done
    if sid == "construction": job["fingerprints"]["construction"] = ST.construction_fingerprint(st)
    if stage["tier"] == "full":
        import critique as CR
        report = _timed(job, CR.run, doc, out_dir=os.path.join(ctl_dir(job["doc"]), "critique", sid), request_review=False)
        S["critique"] = {"file": os.path.join(ctl_dir(job["doc"]), "critique", sid, "critique.json"), "counts": report["counts"], "head": doc.head, "unmeasured": [k for k, v in report["coverage"].items() if v.get("status") == "UNMEASURED"], "limits": report.get("limits")}
        keep = [f for f in report["findings"] if f["class"] != "aesthetic" and not (f["class"] == "suspect" and f["confidence"] < 0.5)]
        by_code = {}
        for f in keep: by_code.setdefault(f["code"], []).append(f)
        rows = []
        for code, group in by_code.items():
            if len(group) > 3:      # many instances of one code (a palette lint over a gradient, say) are one thing to decide about
                f = max(group, key=lambda g: g.get("consequence", 0)); cls = ST.classify(code, f["class"], f.get("region"), f.get("cause_family"))
                rows.append({"signature": f"critique|{code}|many", "code": code, "where": f"{f.get('where') or ''} (+{len(group) - 1} more)", "detail": f"{f.get('detail', '')}; {len(group)} instances", "fix": f.get("fix"), "class": cls, "severity": f["class"], "impact": f.get("consequence", 0.3), "finding_id": None, "region": f.get("region")})
                continue
            for f in group:
                cls = ST.classify(f["code"], f["class"], f.get("region"), f.get("cause_family"))
                rows.append({"signature": f"critique|{f['signature']}", "code": f["code"], "where": f.get("where") or "", "detail": f.get("detail", ""), "fix": f.get("fix"), "class": cls, "severity": f["class"], "impact": f.get("consequence", 0.3), "finding_id": f.get("id"), "region": f.get("region")})
        _sync_source(job, "critique", sid, rows, scoped=False)
    row, _mt = _timed(job, _record_state, job, doc, st, sid, f"stage {sid} output")
    S["status"] = "gated"; S["head"] = doc.head; S["canvas"] = row["canvas"]; S["metrics"] = row["metrics"]
    job["cursor"]["phase"] = "review"
    journal(job, "gated", stage=sid, head=doc.head, fails=sum(1 for p in probs if p.get("severity") == "FAIL"), open=len(open_issues(job)))


def _top_issue(job, sid=None):
    op = open_issues(job) if sid is None else open_here(job, sid); op.sort(key=lambda i: (i["class"] != "construction", -i["impact"]))
    return op[0] if op else None


def _correctable(i): return i["source"] == "critique" and i["class"] != "process" and i["finding_id"] and i["attempts"] < 2


def _resolve_step(job, doc, sid):
    """highest-impact open issue first; a mechanical correction where one exists, a decision where none does"""
    i = _top_issue(job, sid)
    if i is None: return None
    diminish = job["flags"].get("diminishing"); osc = job["flags"].get("oscillation")
    if _correctable(i) and not diminish and not osc:
        step_id = _now_step(job); cp = checkpoint(job, doc, f"before correcting {i['id']} {i['code']}")
        step = {"id": step_id, "kind": "correct", "stage": sid, "issue": i["id"], "finding": i["finding_id"], "checkpoint": cp["name"], "mechanical": True, "run": f"easel.py correct {job['doc']} --finding {i['finding_id']}",
                "then": f"easel.py controller advance {job['doc']}", "detail": i["detail"], "note": "highest-impact open issue first; the correction runs in a transaction and is cross-checked against the whole picture"}
        job["pending"] = step; return step
    step_id = _now_step(job)
    held_back = _correctable(i)    # a correction exists but a loop guard is holding it back; otherwise there was never one to offer
    why = "no mechanical correction exists for this issue, or it was tried and did not hold" if not held_back else (osc or {}).get("why") if osc else "the correction loop has flat progress (diminishing returns)"
    step = {"id": step_id, "kind": "decide", "stage": sid, "issue": i["id"], "code": i["code"], "where": i["where"], "class": i["class"], "detail": i["detail"], "fix": i.get("fix"), "why_asked": why, "impact": i["impact"], "mechanical": False,
            "answer": {"accept": {"issue": i["id"], "why": "why this is an artistic choice (construction definite issues cannot be accepted)"}, "or_dispute": {"issue": i["id"], "evidence": "only for a critique finding the pages show is a false positive: what is visible, where"}, "or_reject": {"issue": i["id"], "why": "only for a suspect the pages clear"}, "or_return": {"return_to": "stage id", "changes": {"recipe decision": "new value"}, "why": "..."}, "reviewer": "who decided"}}
    if i["class"] == "construction" and i["severity"] in ("definite", "FAIL"): step["note"] = "this issue blocks finishing; the only route forward is a change or returning to an earlier stage"
    job["pending"] = step
    return step


def next_stage(job, doc, sid):
    """the current stage is done: record it, move on, or deliver"""
    S = job["stages"][sid]; S["status"] = "done"; S["done_head"] = doc.head
    i = ST.index(sid) + 1
    if i >= len(ST.ORDER): job["cursor"] = {"stage": i, "phase": "deliver"}
    else: job["cursor"] = {"stage": i, "phase": "options" if ST.ORDER[i] == "composition" else "ops"}
    journal(job, "stage_done", stage=sid, head=doc.head)


# =========================================================================== next
def build_options(job, doc, step_id):
    """the composition stage opens by drawing several materially different thumbnails from the recipe, as ordinary ops in a throwaway document"""
    import explore as EX, look as LK, render as R
    rec = ST.RECIPES[job["recipe"]["recipe"]]; W, H = job["params"]["canvas"]; opts = rec.candidates(job["params"]); d = os.path.join(ctl_dir(job["doc"]), "thumbs", step_id); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); panels = []; rows = []
    for o in opts:
        p = dict(job["params"]); p.update(o["delta"]); ppu = 240.0 / max(W, H)
        tdoc_path = os.path.join(d, f"{o['id']}.easel")
        td = Doc.create(tdoc_path, W, H, ppu=ppu, seed=1, note="composition thumbnail")
        st = EX._apply(td, "main", rec.thumb(p)); pm = R.composite(st); img = R.to_image(pm, "#c8c4bc").convert("RGB")
        panels.append(LK.label(img.copy(), f"{o['id']}: {o['label']}"[:34], 11)); rows.append({"id": o["id"], "label": o["label"], "delta": o["delta"]})
    sheet = LK.grid(panels, cols=min(len(panels), 4), pad=8); out = os.path.join(d, "options.png"); sheet.save(out)
    return out, rows


def compute_next(job, doc):
    """exactly one step: reuse a pending one, or advance the machine as far as it can go on its own"""
    while True:
        if job["status"] != "running": return terminal(job)
        if job.get("pending"): return job["pending"]
        why = budget_exceeded(job)
        if why:
            stop_budget(job, doc, why); return terminal(job)
        cur = job["cursor"]; phase = cur["phase"]
        if phase == "understand": return step_brief(job)
        if phase == "deliver": return step_package(job, doc)
        if phase == "decide": return step_final_review(job, doc) if _final_review_due(job, doc) else step_completion(job, doc)
        sid = ST.ORDER[cur["stage"]]; S = job["stages"][sid]
        if phase == "options":
            return step_options(job, doc, sid)
        if phase == "ops":
            blocked = _finish_blocked(job, sid)
            if blocked:
                step = step_blocked(job, doc, sid, blocked)
                if step: return step
                continue
            ops = _timed(job, _compile, job, sid)
            if not ops:
                cur["phase"] = "gate"; continue
            return _step_ops(job, doc, sid, ops)
        if phase == "gate":
            try:
                run_gate(job, doc, sid)
            except Exception as e:
                journal(job, "gate_exception", stage=sid, error=f"{type(e).__name__}: {e}")
                S["gate_fail"] = S.get("gate_fail", 0) + 1
                if S["gate_fail"] >= 2:
                    journal(job, "gate_error", stage=sid, error=str(e))
                    job["ledger"].append(_issue_row(job, "process", sid, "RENDER_FAILED", sid, f"the stage's gates or render failed twice: {type(e).__name__}: {e}", "see the journal; fix the step or return to the stage before", "construction", "FAIL", 0.9, f"process|render|{sid}"))
                    S["gate_fail"] = 0; cur["phase"] = "resolve"
                continue
            save_job(job); continue
        if phase == "review":
            if S.get("reviewed") and S.get("review_head") == doc.head and not open_here(job, sid):
                next_stage(job, doc, sid); save_job(job); continue
            return step_review(job, doc, sid)
        if phase == "resolve":
            step = _resolve_step(job, doc, sid)
            if step: return step
            if S.get("reviewed") and S.get("review_head") == doc.head:
                next_stage(job, doc, sid); save_job(job); continue
            cur["phase"] = "review"; continue
        raise RuntimeError(f"unknown phase {phase}")


def step_brief(job):
    step_id = _now_step(job); b = BR.load(job["doc"]); rec = job["recipe"]
    step = {"id": step_id, "kind": "brief", "mechanical": False, "request": job["request"], "extract": job["extract"], "open_fields": BR.open_fields(b)[:25], "recipe": rec, "params": job["params"], "questions": "Is this the right reading of the request? Fill anything the draft could not find.",
            "answer": {"confirm": True, "set": {"brief.path": "value (optional: subject description, expression, lighting.key, ...)"}, "recipe": "optional override", "params": {"name": "optional override of any recipe decision"}, "reviewer": "who decided"}}
    job["pending"] = step; return step


def step_options(job, doc, sid):
    step_id = _now_step(job); out, rows = _timed(job, build_options, job, doc, step_id)
    pages, salt = _pages_from(job, step_id, [(out, f"{len(rows)} composition thumbnails, same scale", "pick the framing that serves the brief; is any composition stronger than the first?")])
    job["composition"] = {"options": rows, "sheet": pages[0]["page"]}
    step = {"id": step_id, "kind": "choose", "stage": sid, "mechanical": False, "pages": pages, "salt": salt, "options": rows, "questions": ["Which composition serves the brief best, and why?"],
            "answer": {"choose": "c1", "why": "at least a sentence", "pages": [{"page": pages[0]["page"], "code": "the 4-character code printed on the page", "saw": "what you saw (a sentence)"}], "reviewer": "who looked"}}
    job["pending"] = step; job["stages"][sid]["started_head"] = doc.head; journal(job, "step", id=step_id, kind="choose")
    return step


def step_review(job, doc, sid):
    step_id = _now_step(job)
    pages, salt = _timed(job, render_stage_pages, job, doc, sid, step_id)
    stage = ST.STAGE[sid]
    opened = [{k: i[k] for k in ("id", "code", "where", "detail", "class", "severity", "impact")} for i in sorted(open_issues(job), key=lambda x: -x["impact"])[:12]]
    questions = [{"id": q, "question": t} for q, t in stage["questions"]]
    step = {"id": step_id, "kind": "review", "stage": sid, "mechanical": False, "tier": stage["tier"], "head": doc.head, "pages": pages, "salt": salt, "questions": questions, "open_issues": opened,
            "answer": {"pages": [{"page": pages[0]["page"], "code": "the code printed on the page", "saw": "what you saw"}], "answers": [{"question": questions[0]["id"], "answer": "yes|no|unclear", "note": "what you saw"}],
                       "findings": [{"code": "SHORT_NAME", "class": "definite|aesthetic", "kind": "construction|finish", "region": "|".join(("face", "hand", "head", "body", "garment", "character", "picture", "prop", "background", "detail")), "detail": "...", "at": "[x, y] drawing units", "confidence": "0..1", "evidence": "what is visible", "page": "the page path", "fix": "optional"}],
                       "resolve": [{"issue": "I1", "evidence": "seen fixed on page ..."}], "accept": [{"issue": "I2", "why": "artistic choice because ..."}], "reject": [{"issue": "I3", "why": "a suspect that the pages show is not a problem"}],
                       "keep": [{"name": "face", "box": "[x,y,w,h] of a region that succeeded and must not change"}], "decision": "advance|return", "return_to": "optional stage id", "changes": {"recipe decision": "new value"}, "why": "why", "reviewer": "who looked"},
            "note": "Read every page and write down each page's code. Without them this review is refused and the stage stays unreviewed."}
    job["pending"] = step
    return step


def step_blocked(job, doc, sid, blocked):
    """finishing is not allowed yet: send the job to the earliest structural work, or ask for a decision"""
    first_unrev = next((s for s in ST.ORDER if ST.STAGE[s]["structural"] and not job["stages"][s]["reviewed"]), None)
    if first_unrev and not open_issues(job, "construction"):
        job["cursor"] = {"stage": ST.index(first_unrev), "phase": "review"}; journal(job, "blocked_return", stage=sid, to=first_unrev); return None
    job["cursor"]["phase"] = "resolve"; journal(job, "finish_blocked", stage=sid, reasons=blocked)
    step = _resolve_step(job, doc, sid)
    if step is not None:
        step["blocked_finishing"] = {"stage": sid, "reasons": blocked}
        return step
    # nothing resolvable yet still blocks: it must be reviewed
    job["cursor"] = {"stage": ST.index(sid), "phase": "ops"}
    return None


def step_package(job, doc):
    step_id = _now_step(job); cp = checkpoint(job, doc, "before packaging")
    step = {"id": step_id, "kind": "package", "mechanical": True, "out": job["doc"].rsplit(".easel", 1)[0] + ".delivery", "checkpoint": cp["name"], "run": "delivered by the controller", "then": f"easel.py controller advance {job['doc']}"}
    job["pending"] = step; return step


def _final_review_due(job, doc):
    """section 44: a job started with the final review needs one of this head before anything can be called complete"""
    if not job.get("final_review_required"): return False
    fr = job.get("final_review") or {}
    return fr.get("head") != doc.head or fr.get("package") != (job.get("package") or {}).get("dir")


def step_final_review(job, doc):
    import review as RV
    step_id = _now_step(job); pkg = job.get("package") or {}
    step = _timed(job, RV.prepare, doc, pkg.get("dir"), job, step_id, (job.get("output") or {}).get("target_px"))
    job["pending"] = step; journal(job, "step", id=step_id, kind="final_review")
    return step


def step_completion(job, doc):
    step_id = _now_step(job); b = BR.load(job["doc"]); reqs = [{"id": r["id"], "text": r["text"], "source": r.get("source")} for r in b.get("requirements", [])]
    step = {"id": step_id, "kind": "completion", "mechanical": False, "brief_items": reqs, "open_issues": [{k: i[k] for k in ("id", "code", "where", "class", "severity", "detail")} for i in open_issues(job)], "accepted": [{k: i[k] for k in ("id", "code", "where")} for i in job["ledger"] if i["status"] == "accepted"], "package": job.get("package"),
            "final_review": job.get("final_review"), "questions": ["Is the picture complete against the brief, the unresolved issues and what you saw at output size?"], "answer": {"decision": "complete|continue" + ("|stop" if (job.get("final_review") or {}).get("verdict") == "not_ready" else ""), "brief_items": [{"id": "r1", "met": "yes|partly|no", "note": "..."}], "limitations": ["anything still weak, in your own words"], "reviewer": "who decided"}}
    job["pending"] = step; return step


# =========================================================================== mechanical execution (what `advance` runs on its own)
def run_ops_step(job, step):
    py = sys.executable; easel = os.path.join(HERE, "easel.py")
    t0 = time.time()
    r = subprocess.run([py, easel, "batch", job["doc"], step["ops_file"], "--no-preview"], capture_output=True, text=True, timeout=600)
    _spend(job, "compute_s", time.time() - t0)
    try: res = json.loads(r.stdout)
    except ValueError: res = {"result": "FAIL", "problems": [{"code": "BATCH_OUTPUT", "detail": (r.stderr or r.stdout)[-800:]}]}
    return res


def run_correct_step(job, doc, step):
    """one correction, verified against the whole picture and against what is protected"""
    import correct as CC
    t0 = time.time()
    issue = next(i for i in job["ledger"] if i["id"] == step["issue"]); issue["attempts"] += 1
    st0 = doc.state(); m0 = picture_metrics(st0); h0 = doc.head; objective_before = _objective(job)
    crit = os.path.join(ctl_dir(job["doc"]), "corrections", step["id"])
    # the critique ranking that chose this finding must describe the current document
    res = CC.run(doc, finding_id=step["finding"], out_dir=crit)
    _crash_point("after_correct")
    d2 = Doc(job["doc"]); st1 = d2.state(); m1 = picture_metrics(st1); changed = d2.head != h0
    verdict = {"step": step["id"], "issue": issue["id"], "code": issue["code"], "outcome": res.get("outcome"), "changed": changed, "before": m0, "after": m1, "correct": {k: res.get(k) for k in ("result", "outcome", "root_cause", "applied", "doc_changed")}}
    if changed:
        sacrificed = guard_metrics(m0, m1)
        spoiled = _protected_violations(job, st1)
        if sacrificed or spoiled:
            cp = next(c for c in reversed(job["checkpoints"]) if c["name"] == step["checkpoint"]); restore(job, d2, cp, "guard refused a correction")
            issue["history"].append({"event": "correction_rolled_back", "seq": job["seq"], "sacrificed": sacrificed, "protected": spoiled})
            verdict.update(rolled_back=True, sacrificed=sacrificed, protected=spoiled)
            code = "METRIC_GAMING" if sacrificed else "PROTECTED_REGION"
            _sync_source_process(job, step["stage"], code, issue, sacrificed or spoiled)
            job["correction_log"].setdefault(step["stage"], []).append({"objective": objective_before, "improved": 0.0, "rolled_back": True})
            _spend(job, "iterations"); _spend(job, "compute_s", time.time() - t0)
            return verdict
        job["head"] = d2.head
    else:
        job["head"] = d2.head
    obj_after = objective_before - (issue["impact"] if res.get("outcome") in ("repaired", "reconstructed") else 0)
    improved = (objective_before - obj_after) / objective_before if objective_before > 0 else 0.0
    log = job["correction_log"].setdefault(step["stage"], [])
    if res.get("outcome") != "no_plan": log.append({"objective": objective_before, "improved": round(improved, 3), "issue": issue["id"], "outcome": res.get("outcome")})     # no mechanical correction exists: that is not a correction that failed to help
    if len(log) >= DIMINISHING_WINDOW and all(row["improved"] < DIMINISHING_SHARE for row in log[-DIMINISHING_WINDOW:]):
        job["flags"]["diminishing"] = {"stage": step["stage"], "last": log[-DIMINISHING_WINDOW:], "why": f"the last {DIMINISHING_WINDOW} corrections at {step['stage']} each improved the open trouble by under {int(DIMINISHING_SHARE * 100)} percent"}
        journal(job, "diminishing_returns", **job["flags"]["diminishing"])
    if res.get("outcome") not in ("repaired", "reconstructed") and issue["attempts"] >= 2:
        issue["no_mechanical_fix"] = res.get("outcome"); issue["history"].append({"event": "no_mechanical_fix", "seq": job["seq"], "why": (res.get("problems") or [{}])[0].get("detail", "")[:200]})
    if changed:     # corrections change pixels: the stage must be re-evaluated and looked at again
        _record_state(job, d2, st1, step["stage"], f"correction {issue['id']} {res.get('outcome')}")
        S = job["stages"][step["stage"]]; S["reviewed"] = False
        job["cursor"]["phase"] = "gate"
    else: job["cursor"]["phase"] = "resolve"
    _spend(job, "iterations"); _spend(job, "compute_s", time.time() - t0)
    return verdict


def _sync_source_process(job, stage, code, issue, detail):
    sig = f"process|{code}|{issue['id']}"
    if _find_issue(job, sig) is None:
        job["ledger"].append(_issue_row(job, "process", stage, code, issue["where"], f"a correction for {issue['id']} ({issue['code']}) was refused and rolled back: {detail}", "choose a different fix, return to an earlier stage, or accept the original issue as a choice", "process", "FAIL", 0.5, sig))


def run_package_step(job, doc, step):
    import package as PK
    t0 = time.time(); out = step["out"]; scale = job["output"].get("scale") or 1.0
    res = PK.build(doc.path, out, scale=max(1.0, min(4.0, scale)), force=True)
    _spend(job, "compute_s", time.time() - t0)
    return res


def do_mechanical(job, doc, step):
    """execute one mechanical step in process, the same operation the caller would run"""
    if step["kind"] == "ops":
        r = run_ops_step(job, step)
        if r.get("result") == "FAIL":
            job["pending"] = None; _spend(job, "ops_steps"); job["ledger"].append(_issue_row(job, "process", step["stage"], "OPS_FAILED", step["stage"], f"step {step['id']} was refused by the document: {(r.get('problems') or [{}])[0].get('detail', '')}", "the recipe compiled ops the engine refused: choose other recipe decisions or report the limit", "construction", "FAIL", 0.9, f"process|opsfail|{step['id']}"))
            job["cursor"]["phase"] = "resolve"
            return {"step": step["id"], "ops_failed": True, "problems": r.get("problems", [])[:4]}
        d2 = Doc(job["doc"])
        _crash_point("before_ops_submit")
        submit_ops(job, d2, step)
        return {"step": step["id"], "ran": step["count"], "head": job["head"], "result": r.get("result"), "warnings": [p.get("code") for p in r.get("problems", [])][:6]}
    if step["kind"] == "correct":
        v = run_correct_step(job, doc, step); job["pending"] = None; return v
    if step["kind"] == "package":
        res = run_package_step(job, doc, step); return submit_package(job, doc, step, res)
    raise RuntimeError(f"not mechanical: {step['kind']}")


def submit_ops(job, doc, step):
    if not _ops_landed(doc, step): raise Refusal("OPS_NOT_RUN", f"step {step['id']}'s ops are not all in the document", f"run: {step['run']}")
    if doc.head == step.get("head_before") and any(o.get("op") != "update" for o in step["ops"]): raise Refusal("OPS_NOT_RUN", "the document head did not change", f"run: {step['run']}")
    _accept_ops(job, doc, step)


# =========================================================================== submit
def check_stamps(step, payload):
    """every page's printed code must come back: a review has to have looked at the real pages"""
    pages = step["pages"]; given = {os.path.abspath(p.get("page", "")): p for p in payload.get("pages", []) if isinstance(p, dict)}
    bad = []
    for pg in pages:
        ans = given.get(os.path.abspath(pg["page"]))
        if ans is None: bad.append(f"page not reported: {pg['page']}"); continue
        if _code_hash(step["salt"], str(ans.get("code", ""))) != pg["code_sha"]: bad.append(f"wrong code for {os.path.basename(pg['page'])}")
        if len(str(ans.get("saw", "")).strip()) < 12: bad.append(f"say what you saw on {os.path.basename(pg['page'])} (a sentence)")
    return bad


def _reviewer(payload):
    who = str(payload.get("reviewer") or "").strip()
    if not who: raise Refusal("REVIEW_FIELD", "say who looked: reviewer", "reviewer: 'the AI model that read the pages'")
    return who


def _validate_findings(payload, stage_pages):
    import critique as CR
    out = []
    for i, f in enumerate(payload.get("findings", [])):
        w = f"findings[{i}]"
        for k in ("code", "class", "region", "detail", "confidence", "evidence", "page"):
            if f.get(k) in (None, ""): raise Refusal("REVIEW_FIELD", f"{w} needs {k}", "see answer format")
        if f["class"] not in ("definite", "aesthetic"): raise Refusal("REVIEW_FIELD", f"{w}: class is definite or aesthetic", "see answer format")
        if f["region"] not in CR.TIERS: raise Refusal("REVIEW_FIELD", f"{w}: region must be one of {list(CR.TIERS)}", "see answer format")
        if not isinstance(f["confidence"], (int, float)) or not 0 <= f["confidence"] <= 1: raise Refusal("REVIEW_FIELD", f"{w}: confidence is 0..1", "see answer format")
        if not any(os.path.abspath(f["page"]) == os.path.abspath(p["page"]) or os.path.basename(f["page"]) == os.path.basename(p["page"]) for p in stage_pages): raise Refusal("REVIEW_PAGE", f"{w}: page is not one of this review's pages", "cite a page you were given")
        out.append(f)
    return out


def _add_review_findings(job, sid, findings):
    import critique as CR
    for f in findings:
        cls = ST.classify(f["code"], f["class"], f["region"], kind=f.get("kind"))
        impact = CR.TIERS.get(f["region"], 0.3) * (1.0 if f["class"] == "definite" else 0.5) * float(f["confidence"])
        sig = f"review|{f['code']}|{f['region']}|{json.dumps(f.get('at'))}"
        cur = _find_issue(job, sig)
        if cur is None:
            job["ledger"].append(_issue_row(job, "review", sid, f["code"], f["region"] + (f" at {f.get('at')}" if f.get("at") else ""), f["detail"], f.get("fix"), cls, f["class"], impact, sig, region=f["region"], evidence=f["evidence"]))
            journal(job, "issue_opened", issue=job["ledger"][-1]["id"], code=f["code"], source="review")
        elif cur["status"] != "open": _reopen(job, cur, "seen again in review")


def _apply_issue_verbs(job, payload, sid):
    """resolve / accept / reject, each needs a reason; a construction definite cannot be accepted as a choice"""
    by_id = {i["id"]: i for i in job["ledger"]}
    for r in payload.get("resolve", []):
        i = by_id.get(r.get("issue"))
        if i is None or i["status"] != "open": continue
        if not str(r.get("evidence", "")).strip(): raise Refusal("ISSUE_EVIDENCE", f"resolve {r.get('issue')} needs evidence", "evidence: what you saw")
        if i["source"] in ("gate", "critique"): raise Refusal("ISSUE_MEASURED", f"{i['id']} is measured by a {i['source']} check; it resolves when the check stops reporting it, not by a statement", "fix it or return to an earlier stage")
        _resolve_issue(job, i, "review", r["evidence"])
    for r in payload.get("accept", []):
        i = by_id.get(r.get("issue"))
        if i is None or i["status"] != "open": continue
        if not str(r.get("why", "")).strip(): raise Refusal("ISSUE_ACCEPT", f"accept {r.get('issue')} needs a reason", "why")
        if i["class"] == "construction" and i["severity"] in ("definite", "FAIL"): raise Refusal("ACCEPT_CONSTRUCTION", f"{i['id']} ({i['code']}) is a construction error, and finishing must wait on it; it cannot be accepted as an artistic choice", "return to an earlier stage")
        _resolve_issue(job, i, "accepted", r["why"], status="accepted")
    for r in payload.get("dispute", []):       # a measured finding the pages show to be a false positive of the evaluator: never hidden, always in the report
        i = by_id.get(r.get("issue"))
        if i is None or i["status"] != "open": continue
        if i["source"] != "critique": raise Refusal("DISPUTE_SOURCE", f"{i['id']} comes from {i['source']}: only critique findings are disputable", "fix it, or return to an earlier stage")
        if len(str(r.get("evidence", "")).strip()) < 30: raise Refusal("DISPUTE_EVIDENCE", f"dispute {i['id']} needs evidence from the pages (what is visible, where)", "evidence")
        _resolve_issue(job, i, "disputed", r["evidence"], status="disputed")
    for r in payload.get("reject", []):
        i = by_id.get(r.get("issue"))
        if i is None or i["status"] != "open": continue
        if i["severity"] not in ("suspect", "aesthetic"): raise Refusal("REJECT_DEFINITE", f"{i['id']} is {i['severity']}; only suspects can be rejected by looking", "fix it or return to an earlier stage")
        if not str(r.get("why", "")).strip(): raise Refusal("ISSUE_REJECT", f"reject {r.get('issue')} needs a reason", "why")
        _resolve_issue(job, i, "rejected", r["why"], status="rejected")


def return_to(job, doc, target, changes, why, source_stage):
    """go back to an earlier decision: checkpoint, restore that stage's start, change the recipe decision, recompile from there"""
    if target not in ST.ORDER: raise Refusal("RETURN_TARGET", f"no stage {target}", f"stages: {', '.join(ST.ORDER)}")
    if ST.index(target) > ST.index(source_stage): raise Refusal("RETURN_TARGET", f"{target} is not earlier than {source_stage}", "only earlier stages")
    rec = ST.RECIPES[job["recipe"]["recipe"]]
    for k in changes:
        if k not in job["params"]: raise Refusal("RETURN_PARAM", f"'{k}' is not a recipe decision", f"decisions: {', '.join(sorted(job['params']))}")
    new_params = copy.deepcopy(job["params"]); new_params.update(changes); ph = _params_hash(new_params)
    if ph in job["param_history"][:-1]:      # going back to a set of decisions already tried and left
        job["flags"]["oscillation"] = {"why": f"returning to {target} with these decisions would restore a state tried earlier (revision of {ph}); the job is going back and forth", "params": ph}
        journal(job, "oscillation", **job["flags"]["oscillation"]); job.setdefault("oscillation_log", []).append(job["flags"]["oscillation"])
        raise Refusal("OSCILLATION", job["flags"]["oscillation"]["why"], "accept what exists, or choose a third option; recorded in the ledger")
    if not changes and target == source_stage:
        raise Refusal("RETURN_CHANGES", "a return needs changes, or a stage earlier than this one", "changes: {param: value}")
    cp0 = checkpoint(job, doc, f"return from {source_stage} to {target}: {why}")
    target_S = job["stages"][target]
    start_head = target_S.get("started_head") or None
    # restore the head at the start of the target stage (the head recorded when the stage began)
    restore(job, doc, {"name": cp0["name"], "head": start_head}, f"return to {target}")
    job["params"] = new_params; job["param_history"].append(ph)
    for s in ST.ORDER[ST.index(target):]:
        S = job["stages"][s]; S["status"] = "stale"; S["reviewed"] = False; S.pop("review_head", None); S.pop("started_head", None)
    job["cursor"] = {"stage": ST.index(target), "phase": "options" if target == "composition" and False else "ops"}
    _spend(job, "iterations"); journal(job, "returned", to=target, changes=changes, why=why, head=doc.head)
    _record_state(job, doc, doc.state(), target, f"return to {target}")


def submit_review(job, doc, step, payload):
    who = _reviewer(payload); bad = check_stamps(step, payload)
    if bad: raise Refusal("REVIEW_PAGES", "this review is refused: " + "; ".join(bad[:5]), "read every page and copy its printed code; the stage stays unreviewed")
    sid = step["stage"]; S = job["stages"][sid]
    findings = _validate_findings(payload, step["pages"])
    answers = payload.get("answers") or []
    asked = [q["id"] for q in step["questions"]]
    missing = [q for q in asked if q not in {a.get("question") for a in answers}]
    if missing: raise Refusal("REVIEW_ANSWERS", f"unanswered: {missing}", "answer every question")
    if any(a.get("answer") == "no" for a in answers) and not findings and payload.get("decision") == "advance":
        raise Refusal("REVIEW_CONTRADICTION", "an answer says no but there is no finding and the decision is advance", "say what is wrong as a finding, or return")
    for a in answers:
        if not a.get("note"): raise Refusal("REVIEW_FIELD", f"answer {a.get('question')}: say what you saw", "note")
    _spend(job, "reviews")
    decision = payload.get("decision", "advance")
    _add_review_findings(job, sid, findings); _apply_issue_verbs(job, payload, sid)
    for k in payload.get("keep", []):
        box = k.get("box")
        if isinstance(box, list) and len(box) == 4:
            st = doc.state(); job.setdefault("protected", []).append({"name": k.get("name", "region"), "box": box, "hash": canvas_hash(st, box), "stage": sid, "head": doc.head})
    review = {"stage": sid, "step": step["id"], "reviewer": who, "head": doc.head, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "pages": [p["page"] for p in step["pages"]], "answers": answers, "findings": findings, "decision": decision, "why": payload.get("why"), "saw": {os.path.basename(p["page"]): next((x.get("saw") for x in payload["pages"] if os.path.abspath(x.get("page", "")) == os.path.abspath(p["page"])), None) for p in step["pages"]}}
    job["reviews"].append(review); job["pending"] = None
    journal(job, "reviewed", stage=sid, step=step["id"], reviewer=who, findings=len(findings), decision=decision)
    # the critique store sees the findings too
    try:
        import critique as CR
        CR.accept_review(doc, {"reviewer": who, "head": doc.head, "answers": [], "findings": [dict(f, page=os.path.basename(f["page"])) for f in findings]}, request={"read_order": [p["page"] for p in step["pages"]], "questions": [], "base": ctl_dir(job["doc"])})
    except Exception as e:  # the critique store is an extra reader; the controller's own record already holds it
        journal(job, "critique_store_error", error=str(e))
    S["reviewed"] = True; S["review_head"] = doc.head; S["review_pages_canvas"] = S.get("canvas")
    if decision == "return":
        target = payload.get("return_to") or sid; return_to(job, doc, target, payload.get("changes") or {}, payload.get("why") or "return", sid); S2 = job["stages"][sid]; S2["reviewed"] = False; S2.pop("review_head", None)
        return {"returned_to": target}
    if decision not in ("advance",): raise Refusal("REVIEW_DECISION", f"unknown decision {decision!r}", "advance or return")
    if open_here(job, sid):
        job["cursor"]["phase"] = "resolve"; return {"open_issues": len(open_here(job, sid))}
    next_stage(job, doc, sid)
    return {"advanced_from": sid}


def submit_brief(job, step, payload):
    who = _reviewer(payload)
    if not payload.get("confirm"): raise Refusal("BRIEF_CONFIRM", "confirm the reading or set fields", "confirm: true")
    b = BR.load(job["doc"]); changed = []
    for path, val in (payload.get("set") or {}).items():
        try:
            cur = BR.get(b, path)
            if cur is not None and cur.get("extracted") and cur.get("binding") == "required" and cur.get("value") != val:     # draft()'s reading of the request, not the person's own word for this field
                BR.correct_extracted(b, path, val, payload.get("why") or "", evidence=payload.get("evidence"))
            else: BR.set_field(b, path, val, origin="ai", why="set by the controller's brief step")
            changed.append(path)
        except Exception as e: raise Refusal("BRIEF_FIELD", f"{path}: {e}", "correcting a field read from the request also needs \"why\" in the brief step's answer: what the parser misread")
    if changed: b = BR.save(job["doc"], b, author=who, note="filled by the brief step"); job["extract"] = ST.extract(b)
    ad = ADR.load(job["doc"])
    if changed:
        ad = ADR.save(job["doc"], ADR.derive(b, ad), author="controller", note="re-derived after the brief step")
    if payload.get("recipe") or payload.get("params") or changed:
        rec = ST.select_recipe(b, ad, payload.get("recipe") or job["recipe"]["recipe"] if job["recipe"].get("recipe") else None)
        if rec.get("recipe") is None and not payload.get("recipe"): raise Refusal("NO_RECIPE", rec["why"], "name a recipe from stages.RECIPES or refuse the brief")
        job["recipe"] = rec
        job["params"] = ST.RECIPES[rec["recipe"]].params(b, ad, job["canvas"])
        job["params"].update(payload.get("params") or {})
    if not job["recipe"].get("recipe"): raise Refusal("NO_RECIPE", job["recipe"]["why"], "no recipe in this build fits; report the brief as out of scope or name one")
    job["pending"] = None; job["cursor"] = {"stage": 0, "phase": "options"}
    journal(job, "understood", reviewer=who, changed=changed, recipe=job["recipe"]["recipe"])
    return {"recipe": job["recipe"]["recipe"], "params": job["params"]}


def submit_choose(job, doc, step, payload):
    who = _reviewer(payload); bad = check_stamps(step, payload)
    if bad: raise Refusal("REVIEW_PAGES", "this look is refused: " + "; ".join(bad), "read the sheet and copy its printed code")
    choice = payload.get("choose"); opt = next((o for o in step["options"] if o["id"] == choice), None)
    if opt is None: raise Refusal("CHOOSE", f"no option {choice!r}", f"options: {[o['id'] for o in step['options']]}")
    if len(str(payload.get("why", "")).strip()) < 12: raise Refusal("CHOOSE", "say why this composition", "why")
    job["params"].update(opt["delta"]); job["composition"]["chosen"] = choice; job["composition"]["why"] = payload["why"]; job["param_history"].append(_params_hash(job["params"]))
    job["pending"] = None; job["cursor"]["phase"] = "ops"; job["stages"]["composition"]["reviewed_choice"] = True
    _spend(job, "reviews"); journal(job, "chose", composition=choice, why=payload["why"], reviewer=who)
    job["reviews"].append({"stage": "composition_choice", "step": step["id"], "reviewer": who, "head": doc.head, "choice": choice, "why": payload["why"], "pages": [step["pages"][0]["page"]], "saw": payload["pages"][0].get("saw")})
    return {"chosen": choice}


def submit_decide(job, doc, step, payload):
    who = _reviewer(payload)
    issue = next((i for i in job["ledger"] if i["id"] == step.get("issue")), None)
    if payload.get("retry"):       # a failed render or refused ops: the document is untouched, so running the stage's work again is safe
        if not issue or issue["source"] != "process": raise Refusal("RETRY", "retry applies only to a failed render or refused ops step", "accept or return_to")
        _resolve_issue(job, issue, "retry", payload.get("why") or "retried"); job["pending"] = None; job["cursor"]["phase"] = "gate" if issue["code"] == "RENDER_FAILED" else "ops"
        return {"retrying": job["cursor"]["phase"]}
    if payload.get("accept") or payload.get("resolve") or payload.get("reject") or payload.get("dispute"):
        lst = lambda v: v if isinstance(v, list) else [v] if v else []
        _apply_issue_verbs(job, {"accept": lst(payload.get("accept")), "resolve": lst(payload.get("resolve")), "reject": lst(payload.get("reject")), "dispute": lst(payload.get("dispute"))}, step["stage"])
        job["flags"].pop("oscillation", None)
        job["pending"] = None; job["cursor"]["phase"] = "resolve"
        journal(job, "decided", step=step["id"], reviewer=who)
        return {"open_issues": len(open_issues(job))}
    if payload.get("return_to"):
        return_to(job, doc, payload["return_to"], payload.get("changes") or {}, payload.get("why") or "decide", step["stage"])
        job["pending"] = None; job["flags"].pop("oscillation", None); journal(job, "decided", step=step["id"], reviewer=who, return_to=payload["return_to"])
        return {"returned_to": payload["return_to"]}
    raise Refusal("DECIDE", "decide means accept, resolve, reject, or return_to", "see the step's answer format")


def submit_package(job, doc, step, res):
    job["pending"] = None; job["package"] = {k: res.get(k) for k in ("result", "package", "manifest", "files", "bytes", "problems")} if isinstance(res, dict) else {"result": "FAIL"}
    job["package"]["dir"] = step["out"]; job["package"]["image"] = _find_image(step["out"])
    job["cursor"]["phase"] = "decide"
    journal(job, "packaged", out=step["out"], result=job["package"].get("result"), image=job["package"].get("image"))
    return job["package"]


def _find_image(out):
    if not os.path.isdir(out): return None
    pngs = []
    for root, _d, files in os.walk(out):
        for f in files:
            if f.lower().endswith(".png") and not root.endswith(("previews", "looks", "explore")): pngs.append(os.path.join(root, f))
    pngs.sort(key=lambda p: ("export" not in p, len(p)))
    return pngs[0] if pngs else None


def submit_final_review(job, doc, step, payload):
    import review as RV
    try: rec = RV.accept(doc, step, payload)
    except RV.Refused as r: raise Refusal(r.code, r.detail, r.fix)
    _spend(job, "reviews"); job["pending"] = None; job["final_review"] = RV.summary(rec)
    _add_review_findings(job, ST.ORDER[-1], rec["findings"])       # what the reviewer found is work a `continue` has to resolve
    journal(job, "final_review", step=step["id"], verdict=rec["verdict"], floor=rec["floor"], reviewer=rec["reviewer"]["name"], file=rec["file"])
    return {"verdict": rec["verdict"], "blocking": rec["blocking"], "limitations": rec["limitations"], "file": rec["file"]}


def submit_completion(job, doc, step, payload):
    who = _reviewer(payload); decision = payload.get("decision"); fr = job.get("final_review")
    if decision not in ("complete", "continue", "stop"): raise Refusal("COMPLETION", "complete, continue or stop", "decision")
    if decision == "stop":
        if (fr or {}).get("verdict") != "not_ready": raise Refusal("COMPLETION", "stop is only for a picture the final review found not ready", "decision")
        job["pending"] = None; job["status"] = "stopped"; job["stop_reason"] = {"final_review": "not_ready", "blocking": fr["blocking"], "file": fr["file"], "decided_by": who}
        write_report(job, doc); journal(job, "stopped_not_ready", decided_by=who, file=fr["file"]); return {"stopped": "not_ready"}
    if decision == "continue":
        job.pop("final_review", None); job["pending"] = None; last = len(ST.ORDER) - 1; job["cursor"] = {"stage": last, "phase": "review"}; job["stages"][ST.ORDER[last]]["reviewed"] = False
        journal(job, "continued", reviewer=who, why=payload.get("why")); return {"continuing_at": ST.ORDER[last]}
    if job.get("final_review_required"):
        if not fr or fr.get("head") != doc.head: raise Refusal("FINAL_REVIEW_MISSING", "no final review of this version of the picture is recorded", "answer the final_review step")
        if fr["verdict"] == "not_ready": raise Refusal("NOT_READY", f"the final review found this picture not ready: {fr['blocking'][:4]}", "decision continue (fix it) or stop")
    unrev = [s for s in ST.ORDER if not job["stages"][s]["reviewed"]]
    if unrev: raise Refusal("NOT_REVIEWED", f"stages without a recorded review of their pages: {unrev}", "review them; nothing else marks a stage reviewed")
    blocked = [i for i in open_issues(job) if i["class"] == "construction" or i["severity"] in ("definite", "FAIL")]
    if blocked: raise Refusal("OPEN_ISSUES", f"unresolved blocking issues: {[i['id'] + ' ' + i['code'] for i in blocked[:6]]}", "resolve them or return to an earlier stage")
    pkg = job.get("package") or {}
    if pkg.get("result") == "FAIL" or not pkg.get("dir") or not os.path.isdir(pkg.get("dir", "")): raise Refusal("NOT_DELIVERED", "the package was not built or failed its proof", f"package: {pkg}")
    b = BR.load(job["doc"]); items = payload.get("brief_items") or []; reqs = [r["id"] for r in b.get("requirements", [])]
    answered = {it.get("id") for it in items}
    if any(r not in answered for r in reqs): raise Refusal("BRIEF_ITEMS", f"answer every brief requirement: {sorted(set(reqs) - answered)}", "brief_items")
    if any(it.get("met") not in ("yes", "partly", "no") for it in items): raise Refusal("BRIEF_ITEMS", "met is yes, partly or no", "brief_items")
    unmet = [it for it in items if it.get("met") == "no"]
    limitations = limitations_of(job, b) + [str(x) for x in payload.get("limitations") or []] + _final_review_limits(fr)
    outcome = "complete" if not unmet and not limitations_of_open(job) and not any(it.get("met") == "partly" for it in items) and (not fr or fr["verdict"] == "ready") else "complete_with_limitations"
    job["completion"] = {"outcome": outcome, "decided_by": who, "brief_items": items, "open": [i["id"] for i in open_issues(job)], "accepted": [i["id"] for i in job["ledger"] if i["status"] == "accepted"], "head": doc.head, "package": pkg, "limitations": limitations, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    job["pending"] = None; job["status"] = "complete"
    write_report(job, doc)
    journal(job, "complete", outcome=outcome, decided_by=who)
    return {"outcome": outcome}


def _final_review_limits(fr):
    return ([f"Final review: {x}" for x in fr.get("limitations") or []] + [f"Final review could not settle: {fr['limits']}"]) if fr else []


def limitations_of_open(job):
    return [i for i in open_issues(job)] + [i for i in job["ledger"] if i["status"] in ("accepted", "disputed")]


def limitations_of(job, b):
    """what the picture and the process cannot honestly claim"""
    out = []; rec = ST.RECIPES.get((job["recipe"] or {}).get("recipe") or ""); p = job.get("params") or {}
    if rec: out += rec.limits(b, p)
    cov = [s for s, S in job["stages"].items() if S.get("critique")]
    if cov:
        un = sorted({u for s in cov for u in job["stages"][s]["critique"].get("unmeasured", [])})
        if un: out.append("Critique evaluators not run on this picture: " + ", ".join(un))
    for i in job["ledger"]:
        if i["status"] == "disputed": out.append(f"Disputed by the reviewer as a false positive: {i['code']} on {i['where']}: {i.get('resolution', {}).get('evidence', '')[:200]}")
        if i["status"] == "accepted": out.append(f"Accepted as an artistic choice: {i['code']} on {i['where']} ({i.get('resolution', {}).get('evidence', '')})")
        if i["status"] == "open": out.append(f"Unresolved: {i['code']} on {i['where']}: {i['detail'][:160]}")
    out.append("Visual judgement in this job was made by the calling AI reading the pages; the deterministic gates test constraints, not quality.")
    return out


def write_report(job, doc):
    b = BR.load(job["doc"])
    rep = {"tool": "easel.controller.report", "schema": SCHEMA, "job": job["job"], "doc": job["doc"], "request": job["request"], "extract": job.get("extract"), "recipe": job["recipe"], "params": job.get("params"), "status": job["status"], "stop_reason": job.get("stop_reason"), "completion": job.get("completion"), "budget": job["budget"], "spent": job["spent"],
           "stages": {s: {"status": S.get("status"), "reviewed": S.get("reviewed"), "review_head": S.get("review_head"), "gates": S.get("gates"), "critique": (S.get("critique") or {}).get("counts")} for s, S in job["stages"].items()}, "reviews": [{k: r.get(k) for k in ("stage", "reviewer", "head", "decision")} for r in job["reviews"]],
           "issues": job["ledger"], "revisions": job["revisions"], "checkpoints": len(job["checkpoints"]), "flags": job["flags"], "oscillations": job.get("oscillation_log", []), "limitations": limitations_of(job, b) + _final_review_limits(job.get("final_review")), "package": job.get("package"), "final_review": job.get("final_review")}
    out = os.path.join(ctl_dir(job["doc"]), "report.json")
    _atomic_write(out, json.dumps(rep, indent=1, default=str))
    pkg = (job.get("package") or {}).get("dir")
    if pkg and os.path.isdir(pkg): shutil.copy2(out, os.path.join(pkg, "controller_report.json"))
    job["report"] = out
    return out


def stop_budget(job, doc, why):
    job["status"] = "stopped"; job["stop_reason"] = {"budget": why, "limit": job["budget"][why], "spent": job["spent"].get(why)}
    job["pending"] = None
    write_report(job, doc); journal(job, "budget_stop", **job["stop_reason"])


def terminal(job):
    return {"id": None, "kind": "finished", "status": job["status"], "stop_reason": job.get("stop_reason"), "completion": job.get("completion"), "report": job.get("report"), "package": job.get("package")}


# =========================================================================== verbs
def _open(path):
    path = BR.doc_path(path); job = load_job(path); doc = Doc(job["doc"]); _touch_wall(job); return job, doc


def cmd_next(a):
    job, doc = _open(a.doc); notes = reconcile(job, doc)
    step = compute_next(job, doc)
    save_job(job)
    return dict(_public(step), tool="easel.controller", cmd="next", result="WARN" if step.get("kind") in ("decide",) else "PASS", problems=[], notes=notes, budget_left=_budget_left(job))


def cmd_submit(a):
    job, doc = _open(a.doc); was = job.get("pending"); notes = reconcile(job, doc)
    step = job.get("pending")
    if step is None and was and was["kind"] == "ops":      # the batch ran and reconcile adopted it: that is what submit was going to say
        save_job(job); return {"tool": "easel.controller", "cmd": "submit", "result": "PASS", "step": was["id"], "outcome": {"landed": was["count"], "head": job["head"]}, "problems": [], "notes": notes, "next_actions": [f"easel.py controller next {a.doc}"], "status": job["status"]}
    if step is None: raise BadOp("no pending step", f"easel.py controller next {a.doc}")
    payload = {}
    if a.result: payload = json.load(sys.stdin) if a.result == "-" else json.load(open(a.result))
    if payload.get("step") not in (None, step["id"]): raise BadOp(f"this result is for step {payload['step']}; the pending step is {step['id']}", "submit the result of the current step, or run next again")
    before = copy.deepcopy(job)      # a refusal records nothing but the safety flags it raised
    try:
        if step["kind"] == "ops":
            submit_ops(job, doc, step); result = {"landed": step["count"], "head": job["head"]}
        elif step["kind"] == "brief": result = submit_brief(job, step, payload)
        elif step["kind"] == "choose": result = submit_choose(job, doc, step, payload)
        elif step["kind"] == "review": result = submit_review(job, doc, step, payload)
        elif step["kind"] == "decide": result = submit_decide(job, doc, step, payload)
        elif step["kind"] == "final_review": result = submit_final_review(job, doc, step, payload)
        elif step["kind"] == "completion": result = submit_completion(job, doc, step, payload)
        elif step.get("mechanical"): raise Refusal("MECHANICAL", f"step {step['id']} ({step['kind']}) is mechanical", f"easel.py controller advance {a.doc}")
        else: raise Refusal("UNKNOWN", step["kind"])
    except Refusal as r:
        flags, osc = job["flags"], job.get("oscillation_log", [])
        job = before; job["flags"] = flags; job["oscillation_log"] = osc
        save_job(job); journal(job, "refused", step=step["id"], code=r.code, detail=r.detail)
        return {"tool": "easel.controller", "cmd": "submit", "result": "FAIL", "step": step["id"], "problems": [{"code": r.code, "where": step["kind"], "detail": r.detail, "fix": r.fix, "severity": "FAIL"}], "notes": notes, "next_actions": ["nothing was recorded; the step is still pending"]}
    save_job(job)
    if job["status"] == "complete": write_report(job, doc)
    return {"tool": "easel.controller", "cmd": "submit", "result": "PASS", "step": step["id"], "outcome": result, "problems": [], "notes": notes, "next_actions": [f"easel.py controller next {a.doc}"], "status": job["status"]}


MECH = ("ops", "correct", "package")


def cmd_advance(a):
    job, doc = _open(a.doc); notes = reconcile(job, doc); done = []
    n = 0
    while True:
        step = compute_next(job, doc); doc = Doc(job["doc"])
        save_job(job)
        if step.get("kind") not in MECH: break
        v = do_mechanical(job, doc, step); doc = Doc(job["doc"]); save_job(job); done.append({"kind": step["kind"], "id": step["id"], "stage": step.get("stage"), "result": v if not isinstance(v, dict) else {k: v[k] for k in ("step", "ran", "head", "result", "warnings", "outcome", "code", "changed", "rolled_back", "sacrificed", "protected", "problems", "ops_failed", "dir", "image") if k in v}})
        n += 1
        if n > 40: raise BadOp("advance ran 40 steps without stopping", "a logic loop in the controller; check status")
    return dict(_public(step), tool="easel.controller", cmd="advance", result="WARN" if step.get("kind") == "decide" else "PASS", executed=done, problems=[], notes=notes, budget_left=_budget_left(job))


def _budget_left(job): return {k: round(v - job["spent"].get(k, 0), 2) for k, v in job["budget"].items()}


def _public(step):
    step = dict(step or {}); step.pop("salt", None); step.pop("ops", None)
    if step.get("pages"): step["pages"] = [{k: v for k, v in p.items() if k != "code_sha"} for p in step["pages"]]
    return step


def cmd_status(a):
    path = BR.doc_path(a.doc); job = load_job(path)
    out = {"tool": "easel.controller", "cmd": "status", "result": "PASS", "problems": [], "job": job["job"], "doc": job["doc"], "status": job["status"], "stop_reason": job.get("stop_reason"), "recipe": job["recipe"]["recipe"], "cursor": job["cursor"], "pending": _public(job.get("pending")) if job.get("pending") else None,
           "stages": [{"id": s, "status": job["stages"][s]["status"], "reviewed": job["stages"][s]["reviewed"], "tier": ST.STAGE[s]["tier"]} for s in ST.ORDER], "issues": {"open": [{k: i[k] for k in ("id", "code", "where", "class", "severity", "impact")} for i in open_issues(job)], "resolved": [i["id"] for i in job["ledger"] if i["status"] == "resolved"], "accepted": [i["id"] for i in job["ledger"] if i["status"] == "accepted"], "rejected": [i["id"] for i in job["ledger"] if i["status"] == "rejected"], "disputed": [i["id"] for i in job["ledger"] if i["status"] == "disputed"]},
           "budget": job["budget"], "spent": job["spent"], "flags": job["flags"], "completion": job.get("completion"), "report": job.get("report"), "package": job.get("package"), "revisions": len(job["revisions"]), "checkpoints": len(job["checkpoints"]), "next_actions": [f"easel.py controller next {job['doc']}"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="easel.py controller", description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("start"); p.add_argument("doc"); p.add_argument("--request"); p.add_argument("--brief"); p.add_argument("--w", type=float); p.add_argument("--h", type=float); p.add_argument("--long", type=float, default=800); p.add_argument("--ppu", type=float, default=1.0); p.add_argument("--seed", type=int, default=7); p.add_argument("--recipe"); p.add_argument("--budget")
    p.set_defaults(final_review=True)      # section 44: every job started from the command line ends in the final-art review; there is deliberately no flag to skip it
    p = sp.add_parser("next"); p.add_argument("doc")
    p = sp.add_parser("submit"); p.add_argument("doc"); p.add_argument("result", nargs="?")
    p = sp.add_parser("advance"); p.add_argument("doc")
    p = sp.add_parser("status"); p.add_argument("doc")
    a = ap.parse_args(argv)
    fn = {"start": start, "next": cmd_next, "submit": cmd_submit, "advance": cmd_advance, "status": cmd_status}[a.cmd]
    res = fn(a)
    print(json.dumps(res, indent=1, default=str))
    return 1 if res.get("result") == "FAIL" else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BadOp as e:
        print(json.dumps({"tool": "easel.controller", "result": "FAIL", "problems": [{"code": "BAD_INPUT", "where": "args", "detail": str(e), "fix": e.fix, "severity": "FAIL"}], "next_actions": [e.fix] if e.fix else []}))
        sys.exit(2)
