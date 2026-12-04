#!/usr/bin/env python3
"""easel: a painting/illustration studio made for an AI (Claude), not for a hand, a mouse and a screen.

The document is a deterministic op log; Claude edits by intent (ops), sees through `look` (PNG views to Read), and
is graded by `check`. One JSON object on stdout per command; exit 0 PASS/WARN, 1 FAIL, 2 bad input.

  easel.py new DOC --w 256 --h 256 [--ppu 2] [--seed 1]         # DOC = path/NAME(.easel)
  easel.py op DOC '{"op": "stroke", ...}' [--no-preview]          # one op -> {result, op_id, info, problems, preview_png}
  easel.py batch DOC OPS.jsonl|-                                  # many ops (one per line; '#' comments ok), one replay
  easel.py undo DOC [OP] | redo DOC OP                             # undo by id (default: last op); history is kept
  easel.py amend DOC OP '{...}' [--merge] | insert DOC OP OPS.jsonl | drop DOC OP
                                                                  # rewrite an earlier op; later ops replay on top
                                                                  # (old tip kept as branch BRANCH@OP)
  easel.py update DOC TARGET '{"param": value}' [--dry-run] [--force] [--mask PATH]   # the propagating edit: only what depends on it re-runs
  easel.py semantic DOC '{"command": "thicken_arm", "side": "r"}' | --text 'thicken the right arm' [--dry-run] [--out DIR]   # a meaningful edit: compiles to updates, reports assumptions, entities, ambiguities, alternatives; fails leaving the document intact
  easel.py preview DOC OP_JSON|OPS.jsonl [--mask PATH]             # dry run: exactly what an op or update would change; nothing is written
  easel.py deps DOC [--op OP|--item ID]                            # observed reads/writes; every cycle and broken reference
  easel.py branch DOC NAME [--from OP] | checkout DOC NAME | branches DOC
  easel.py log DOC | layers DOC | replay DOC [--to OP] [--fresh]
  easel.py look DOC VIEW [--crop x,y,w,h] [--zoom Z] [--frame K] [--target-px 96] [--bg #hex] [--vs OP] [--guides]
        VIEW = full crop value silhouette flip squint weights palette focal diff onion layers sheet masses rhythm weight construction composition turnaround
               inspect crops ids actual contour fill lighting alpha change why cross   (the last row is inspection.py; see `inspect` for the package)
  easel.py check DOC [--ref PNG] [--refs SET] [--bible JSON] [--target-px 96] [--room #hex] [--focal x,y] [--ignore CODES]
        [--mood cute|normal|dramatic|horror]   (horror adds the scary-vs-dark scorecard)
  easel.py export DOC png|tiff|jpeg|pdf|svg|psd|strokes|frames|ops --out PATH [--scale 2] [--frame K] [--vector-only] [--onion]
        [--dpi 300] [--print-size 8x10in] [--quality 92] [--aa 4] [--verify]    (tiff/jpeg/pdf always read back; sRGB tagged)
        ops = the effective history squashed to a replayable OPS.jsonl (rebuild anywhere with new + batch)
  easel.py export DOC sizes|edges --out DIR                       # output-size previews; transparent-edge and AA report
  easel.py package DOC --out DIR [--scale S] [--dpi D] [--print-size 8x10in] [--formats png,tiff,...] [--no-engine] [--no-onion] [--force]
        portable working-file folder: .easel + ops + exports + previews + resources + rebuild.py, proved by rebuilding it elsewhere
  easel.py scene DOC [--query NAME] [--entity ID] | explain DOC --at x,y|--box x,y,w,h|--region REF|--item ID|--op OP   # what marks depict; what made them
  easel.py critique DOC [--out DIR] [--brief F] [--direction F] [--model F] [--vs REF] [--refs SET] [--case R06] [--focal x,y] [--no-review] | critique DOC --save-model F
        ranked findings by visual consequence, definite errors apart from taste, next-correction crops, and a review request naming the pages to Read
  easel.py review DOC --findings F.json                           # record what you saw (structured findings)
  easel.py correct DOC [--finding F1|top] [--dry-run] [--fix F.json] [--max-attempts 4] [--reconstruct] [--out DIR] | corrections DOC
        diagnose a cause, try the smallest fix in a transaction, verify crop and full picture, commit, roll back or escalate. Never paints over a problem.
  easel.py find 'how do I change a neckline' [--kind op|recipe|check|command|gesture|view] [--n 5] [--run]   # search every capability; --run really runs each example
  easel.py schema OP [--list] | example NAME [--run] | validate OP_JSON|OPS.jsonl [--doc DOC] [--strict]   # typed schema, a runnable example, checks without committing
  easel.py op|batch ... [--strict]                                 # validation runs before anything is logged; --strict turns its warnings into failures
  easel.py query DOC landmarks|bounds|materials|attachments [--entity ID] [--item ID] [--layer NAME]   # or any scene query
  easel.py repro DOC [--ops F] [--note TEXT] [--out F] | repro --run FILE    # a replayable bug report; written automatically on an unexpected failure
  easel.py brief draft|validate|show|history ... | artdirection derive|validate|compare|check ... | refs import|intent|extract|compare|align|overlay|guide|perspective|judge ...
  easel.py explore run|study|branch|sheet|looked|select|reconsider|rollback|list|show ... | inspect DOC [--budget N] [--ids] [--case R03] [--out DIR] [--why x,y] [--vs REF]
  easel.py controller start DOC --request TEXT | next DOC | submit DOC RESULT.json | advance DOC | status DOC   # the staged autonomous loop; `next` returns one step at a time
  easel.py ops | gestures | brushes | doctor | selftest          (selftest runs every tests/test_*.py too: about 15 minutes)
Run with the shared venv: <TOOLS_DIR>/.venv/bin/python
"""
import argparse, hashlib, json, os, re, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402
from core import BadOp, Doc  # noqa: E402

PREVIEW_BG = "#f3ead8"


LOAD_PROBLEMS = []   # raised while opening the document (torn log tail): reported in the command's one JSON object


def _module_problems():
    ops = sys.modules.get("ops")   # only commands that ran ops have loaded it
    return [{"code": "MODULE_IMPORT_FAILED", "where": m, "detail": f"optional module {m} would not import; its ops are unavailable: {err}",
             "fix": f"fix {m}.py; every other op still runs", "severity": "WARN"} for m, err in (getattr(ops, "LOAD_ERRORS", {}) or {}).items()]


def emit(obj, code=None):
    probs = obj.setdefault("problems", [])
    probs.extend(LOAD_PROBLEMS); probs.extend(_module_problems())
    for p in probs:
        if isinstance(p, dict): p.setdefault("severity", "WARN")
    if "result" not in obj:
        sev = [p.get("severity") if isinstance(p, dict) else "WARN" for p in probs]
        obj["result"] = "FAIL" if "FAIL" in sev else "WARN" if sev else "PASS"
    obj.setdefault("next_actions", [])
    limit = os.environ.get("EASEL_COMPACT")   # set by the MCP server: a tool result stays under this many characters; the full object goes to full_result
    if limit:
        import schema as SC
        obj = SC.compact(obj, int(limit))
    print(json.dumps(obj, indent=1, default=str))
    sys.exit(code if code is not None else (1 if obj["result"] == "FAIL" else 0))


def bad(msg, fix="", tool="easel"):
    emit({"tool": tool, "result": "FAIL", "problems": [{"code": "BAD_INPUT", "where": "args", "detail": msg, "fix": fix, "severity": "FAIL"}]}, 2)


def preview(doc, st, rid):
    import render as R
    p = doc.p("previews", f"{rid}.png")
    inc = lambda L: L.export or L.kind in ("guide", "reference")
    px_long = max(st.w, st.h) * st.ppu
    if px_long > 1600: pm, _k = R.preview(st, st.frame, include=inc, scale=max(.25, 1000.0 / px_long))    # the preview PNG is 640 long at most: a big canvas needs no full composite for it
    else: pm = R.composite(st, st.frame, include=inc)
    R.save_png(R.to_image(pm, PREVIEW_BG), p, max_side=640)
    return p


def next_for(doc, probs, info=None):
    acts = []
    for p in probs:
        at = p.get("at")
        if at and len(acts) < 4:
            acts.append(f"easel.py look {doc.path} crop --crop {at[0] - 20:g},{at[1] - 20:g},40,40   # {p['code']}")
    return acts


def cmd_new(a):
    try: d = Doc.create(a.doc, a.w, a.h, a.ppu, a.seed, a.note or "")
    except BadOp as e: bad(str(e), e.fix)
    emit({"tool": "easel.new", "doc": d.path, "canvas": [a.w, a.h], "ppu": a.ppu, "format": d.format, "engine_level": d.engine_level, "problems": [],
          "next_actions": [f"easel.py op {d.path} '{{\"op\": \"palette\", \"colors\": {{...}}}}'", "easel.py ops   # the op vocabulary"]})


def _load(path):
    try: d = Doc(path)
    except BadOp as e: bad(str(e), e.fix)
    if os.path.exists(d.p("resources.json")):   # a packaged document: bundled images resolve through it, wherever it now lives
        import package; package.install_resolver(d.path)
    if d.torn:
        LOAD_PROBLEMS.append({"code": "LOG_TORN_TAIL", "where": f"{d.p('log.jsonl')} line {d.torn['line']}",
                              "detail": f"the last log line ({d.torn['bytes']} bytes, starts {d.torn['text']!r}) is incomplete, a crash during append; it was never applied and is ignored",
                              "fix": "nothing is needed; the next write moves it to log.torn", "severity": "WARN"})
    return d


def validate_new(ops, strict, tool, head):
    """schema validation before anything is logged (old logs are replayed without it). Exits with a FAIL when the batch cannot work, returns the warnings otherwise"""
    import ops as OPS, schema as SC
    if not OPS._registered: OPS._register_fig()
    try:
        probs, fatal = SC.validate_ops(ops, strict)
    except Exception as e:      # the index is a help, never a gate on drawing: a half-saved source file must not stop an op
        return [{"code": "SCHEMA_UNAVAILABLE", "where": "schema.py", "detail": f"{type(e).__name__}: {e}", "fix": "ops were not validated; see `easel.py doctor`", "severity": "WARN"}]
    if OPS.LOAD_ERRORS:         # an op from a module that would not import is not `unknown`; the op's own failure says what to fix
        probs = [p for p in probs if p["code"] != "UNKNOWN_OP"]; fatal = any(p["severity"] == "FAIL" for p in probs)
    if not fatal: return probs
    for p in probs:
        if p["severity"] == "FAIL" and p.get("code") != "UNKNOWN_OP":
            m = re.match(r"op \d+: (\w+)", p["where"])
            if m: SC.attach_docs(p, m.group(1))
        elif p["severity"] == "FAIL" and p.get("suggestions"): SC.attach_docs(p, p["suggestions"][0])
    emit({"tool": tool, "result": "FAIL", "committed": [], "head": head, "problems": probs, "next_actions": ["nothing was applied: this whole batch was rejected before running; fix the named parameter and send the batch again"]}, 2)


def apply_ops(doc, ops, want_preview=True, tool="easel.op", strict=False):
    """apply the ops to the replayed state, in one transaction: a batch is atomic, so if any op fails the log is exactly as it was"""
    import ops as OPS
    import depend, schema as SC
    import brief as BR_
    brief_cache = {}
    vprobs = validate_new(ops, strict, tool, doc.head)
    doc.begin()
    try:
        st = doc.state()
        done = []; probs = []; updates = []
        for i, op in enumerate(ops):
            if isinstance(op, dict) and op.get("op") == "update":
                r = depend.update(doc, op)
                if r["result"] == "FAIL":
                    doc.rollback()
                    r["tool"] = tool; r["next_actions"] = ["nothing was applied: this whole batch was rolled back"]
                    r["problems"] = [dict(p, where=f"op {i}: update {op.get('target')}: {p.get('where')}") for p in r["problems"]]
                    _doc_update_failure(doc, op.get("target"), r)
                    emit(r, 1)
                updates.append(r); probs += r["problems"]
                done.append({"id": doc.head, "op": "update", "info": {"target": op.get("target"), "replay": r.get("replay"), "impact": r.get("impact")}})
                st = doc.state()
                continue
            st.op_problems = []
            rid = doc.next_id(op)
            refused = BR_.guard_op(doc, op, getattr(st, "entities", None), brief_cache)
            if refused:
                doc.rollback()
                emit({"tool": tool, "result": "FAIL", "committed": [], "head": doc.head, "problems": vprobs + probs + [{"code": "BRIEF_PROHIBITED", "where": f"op {i}: {op.get('op')}", "detail": refused["detail"], "fix": refused["fix"], "severity": "FAIL"}], "refused_by": refused["refused_by"],
                      "next_actions": ["nothing was applied: this whole batch was rolled back"]}, 2)
            try:
                OPS.apply(st, op, rid)
            except BadOp as e:
                doc.rollback()
                unexpected = bool(SC.UNEXPECTED_RE.match(str(e)))     # the handler tripped on something, rather than refusing the op with a reason
                prob = SC.explain_failure(op, i, str(e), e.fix, unexpected)
                out = {"tool": tool, "result": "FAIL", "committed": [], "head": doc.head, "problems": vprobs + probs + [prob],
                       "next_actions": ["nothing was applied: this whole batch was rolled back; fix the op and send the batch again"]}
                if unexpected: out["repro"] = _repro(doc, ops[:i + 1], prob); out["next_actions"].append(f"easel.py repro --run {out['repro']}")
                emit(out, 2)
            except Exception as e:      # a bug in a handler: rolled back, reported with the op that caused it and a file that replays it
                doc.rollback()
                prob = SC.explain_failure(op, i, f"{type(e).__name__}: {e}", "this is an easel bug: send the repro file with the report", True)
                out = {"tool": tool, "result": "FAIL", "committed": [], "head": doc.head, "problems": vprobs + probs + [prob], "repro": _repro(doc, ops[:i + 1], prob), "next_actions": ["nothing was applied: this whole batch was rolled back"]}
                out["next_actions"].append(f"easel.py repro --run {out['repro']}")
                emit(out, 2)
            rec = doc.append(op, rid); st.key = core._h(st.key + rec["id"])[:16]; st.applied += 1
            probs += [dict(p, op=rec["id"]) for p in st.op_problems]
            done.append({"id": rec["id"], "op": op.get("op"), "info": st.op_info})
            if i == len(ops) - 1 or (i + 1) % 25 == 0: doc.snapshot(st, st.key)
        doc.commit()
    except BaseException:
        doc.rollback()   # includes SystemExit from emit: rollback is a no-op once committed or rolled back
        raise
    out = {"tool": tool, "doc": doc.path, "branch": doc.branch, "head": doc.head, "ops": done if len(done) < 40 else
           [{"id": d["id"], "op": d["op"]} for d in done], "problems": vprobs + probs, "layers": [L.name for L in st.layers]}
    if len(done) == 1: out.update({"op_id": done[0]["id"], "info": done[0]["info"]})
    if len(updates) == 1 and len(done) == 1: out["update"] = {k: updates[0].get(k) for k in ("addressed_as", "op", "backup_branch", "affected_ops", "impact", "replay")}
    if want_preview and done: out["preview_png"] = preview(doc, st, done[-1]["id"])
    out["next_actions"] = next_for(doc, probs) + ([f"Read {out['preview_png']}"] if out.get("preview_png") else [])
    return out


def _repro(doc, failing, prob):
    import schema as SC
    try:
        return SC.write_repro(doc, failing, {k: prob.get(k) for k in ("code", "where", "detail", "op", "param", "entity")})
    except Exception as e:
        return f"(the repro file could not be written: {e})"


def _op_kind_of(doc, target):
    """the op kind behind an update target: an op id or label, or an item id through the op that drew it"""
    try:
        rid = doc.resolve(target)
    except BadOp:
        try:
            _, it = doc.state().find_item(target); rid = (it.get("_mark") or {}).get("op")
        except Exception:
            return None
    except Exception:
        return None
    return (doc.records.get(rid) or {}).get("op", {}).get("op")


def _doc_update_failure(doc, target, r):
    """an update that failed carries the documentation of the op it tried to change"""
    import schema as SC
    name = _op_kind_of(doc, target)
    if not name:
        return
    for p in r.get("problems", []):
        if isinstance(p, dict) and not p.get("doc"): SC.attach_docs(p, name); p["op"] = name


def cmd_op(a):
    doc = _load(a.doc)
    try: op = json.loads(a.json) if not os.path.exists(a.json) else json.load(open(a.json))
    except ValueError as e: bad(f"op is not JSON: {e}", "pass one JSON object")
    emit(apply_ops(doc, [op] if isinstance(op, dict) else op, not a.no_preview, strict=a.strict))


def read_ops(path):
    text = sys.stdin.read() if path == "-" else open(path).read()
    t = text.strip()
    if t.startswith("["): return json.loads(t)
    out = []
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//"): continue
        try: out.append(json.loads(s))
        except ValueError as e: bad(f"line {i + 1} is not JSON: {e}", "one op object per line")
    return out


def cmd_batch(a):
    doc = _load(a.doc); emit(apply_ops(doc, read_ops(a.ops), not a.no_preview, "easel.batch", strict=a.strict))


def cmd_undo(a, redo=False):
    doc = _load(a.doc)
    eff, undone = doc.effective()
    try:
        if redo:
            tgt = doc.resolve(a.target)
            if tgt not in undone: bad(f"{tgt} is not undone")
        else:
            tgt = doc.resolve(a.target) if a.target else (eff[-1]["id"] if eff else None)
            if not tgt: bad("nothing to undo")
            if tgt in undone: bad(f"{tgt} is already undone")
    except BadOp as e: bad(str(e), e.fix)
    rec = doc.append({"op": "redo" if redo else "undo", "target": tgt})
    try: st = doc.state()
    except BadOp as e:
        bad(f"replay failed after {'redo' if redo else 'undo'} of {tgt}: {e} (a later op depends on it)",
            f"`easel.py redo {doc.path} {tgt}` or undo the dependent op too")
    emit({"tool": "easel.undo" if not redo else "easel.redo", "target": tgt, "op_id": rec["id"], "head": doc.head,
          "preview_png": preview(doc, st, rec["id"]), "problems": [], "next_actions": []})


def cmd_amend(a, mode="amend"):
    doc = _load(a.doc)
    try: tgt = doc.resolve(a.target)
    except BadOp as e: bad(str(e), e.fix)
    new_op = before = None
    if mode == "amend":
        new_op = json.loads(a.json) if not os.path.exists(a.json) else json.load(open(a.json))
        if a.merge: new_op = __import__("ops").merge(doc.records[tgt]["op"], new_op)
    elif mode == "insert": before = read_ops(a.ops)
    vprobs = validate_new([new_op] if new_op is not None else (before or []), False, f"easel.{mode}", doc.head)   # warnings only unless the op cannot work
    doc.begin()
    backup, recs = doc.rewrite(tgt, new_op, before, drop=(mode == "drop"))
    try: st = doc.state()
    except BadOp as e:
        doc.rollback()
        bad(f"{mode} would break a later op: {e}", "nothing changed; adjust the op so later ops still find their layers/items")
    doc.commit()
    probs = vprobs + [dict(p, op=r["id"]) for r in getattr(st, "replayed", []) for p in r["problems"]]
    emit({"tool": f"easel.{mode}", "target": tgt, "replayed_ops": len(recs), "head": doc.head, "backup_branch": backup,
          "problems": probs, "preview_png": preview(doc, st, doc.head),
          "next_actions": [f"compare: easel.py look {doc.path} diff --vs {backup}"] + next_for(doc, probs)})


def cmd_update(a):
    """the propagating edit: `easel.py update DOC TARGET '{set}' [--dry-run] [--force] [--mask PATH]`"""
    import depend
    doc = _load(a.doc)
    try: setp = json.loads(a.set) if not os.path.exists(a.set) else json.load(open(a.set))
    except ValueError as e: bad(f"set is not JSON: {e}", "pass one JSON object of parameters to change")
    r = depend.update(doc, {"op": "update", "target": a.target, "set": setp, "force": a.force}, dry=a.dry_run, out_png=a.mask)
    if r["result"] != "FAIL" and not a.dry_run and r.get("doc_changed"):
        r["preview_png"] = preview(doc, doc.state(), doc.head)
    if r["result"] == "FAIL": _doc_update_failure(doc, a.target, r)
    else: r["problems"] = list(r.get("problems", [])) + _validate_set(doc, a.target, setp)
    emit(r)


def _validate_set(doc, target, setp):
    """schema warnings for an update's changed parameters, against the op it edits: reported, never blocking"""
    import schema as SC, ops as OPS
    try:
        if not OPS._registered: OPS._register_fig()
        name = _op_kind_of(doc, target)
        if not name or not isinstance(setp, dict): return []
        op = dict(setp, op=name)
        return [p for p in SC.validate_op(op, 0) if p["code"] != "MISSING_PARAM"]     # the update carries only the changed keys
    except Exception:
        return []


def cmd_preview(a):
    """dry run of one op, a JSON list, or an OPS.jsonl file: what it would change, written nowhere but the optional mask image"""
    import depend
    doc = _load(a.doc)
    if os.path.exists(a.ops): text = None
    else: text = a.ops
    try:
        if text is not None:
            o = json.loads(text); lst = o if isinstance(o, list) else [o]
        else: lst = read_ops(a.ops)
    except ValueError as e: bad(f"ops are not JSON: {e}", "one op, a JSON list, or OPS.jsonl")
    emit(depend.preview(doc, lst, a.mask))


def cmd_recover(a):
    """what a crash left behind: orphan chains, torn last lines and repairs made on load; --pin pins each lost tip to a branch recovered@ID. Nothing is ever deleted."""
    doc = _load(a.doc)
    r = doc.recover(pin=a.pin)
    emit({"tool": "easel.recover", "doc": doc.path, "result": "WARN" if r["orphan_tips"] or r["torn"] else "PASS", **r, "problems": [{"code": "ORPHAN_OPS", "where": t, "detail": "ops from an interrupted write are on no branch", "fix": f"easel.py recover {doc.path} --pin", "severity": "WARN"} for t in r["orphan_tips"]] if not a.pin else [],
          "next_actions": [f"easel.py recover {doc.path} --pin"] if r["orphan_tips"] and not a.pin else []})


def cmd_semantic(a):
    """a meaningful edit that compiles to ordinary ops: `easel.py semantic DOC '{"command": ...}' | --text 'WORDS' [--dry-run] [--out DIR]`"""
    import semantic as SM
    doc = _load(a.doc)
    notes = []
    if a.text:
        cmd, notes = SM.parse_text(a.text)
        if cmd is None:
            emit({"tool": "easel.semantic", "status": "refused", "result": "FAIL", "doc_changed": False, "problems": [{"code": "NOT_UNDERSTOOD", "where": "text", "detail": f"no rule matched: {a.text!r}", "fix": "send a structured command: easel.py find semantic", "severity": "FAIL"}], "next_actions": [f"commands: {', '.join(sorted(SM.COMPILERS))}, preserve"]}, 1)
    else:
        if not a.spec: bad("semantic needs a command", "a JSON command or --text")
        try: cmd = json.loads(a.spec)
        except ValueError as e: bad(f"the command is not JSON: {e}", '{"command": "thicken_arm", "side": "r"}')
    r = SM.run(doc, cmd, dry=a.dry_run, out=a.out)
    if notes: r["assumptions"] = notes + r["assumptions"]
    emit(r, 1 if r["result"] == "FAIL" else None)


def cmd_deps(a):
    """the observed dependency graph: reads/writes of one op or item, and every cycle and broken reference in the document"""
    import depend
    doc = _load(a.doc); st = doc.state()
    eff, _ = doc.effective()
    probs = depend.graph_report(st)
    out = {"tool": "easel.deps", "doc": doc.path, "problems": probs, "ops_observed": sum(1 for r in eff if depend.res_of(st, r["id"]) is not None), "ops": len(eff)}
    rid = None
    if a.item:
        L, it = st.find_item(a.item); m = it.get("_mark") or {}; rid = m.get("op"); out["item"] = {"id": a.item, "layer": L.name, "op": rid, "via": m.get("via"), "owner": m.get("owner"), "depends": m.get("depends")}
    if a.op or rid:
        rid = doc.resolve(a.op) if a.op else rid
        rw = depend.res_of(st, rid)
        g = depend.op_graph(st, eff)
        rdeps = [o for o, ds in g.items() if rid in ds]
        out["op"] = {"id": rid, "reads": sorted(rw[0])[:80] if rw else None, "writes": sorted(rw[1])[:80] if rw else None, "reads_from": g.get(rid), "read_by": rdeps[:60]}
    emit(out)


def cmd_branch(a):
    doc = _load(a.doc)
    if a.name in doc.refs["branches"]: bad(f"branch {a.name} exists", "checkout it, or pick another name")
    try: at = doc.resolve(a.frm) if a.frm else doc.head
    except BadOp as e: bad(str(e), e.fix)
    doc.refs["branches"][a.name] = at; doc.refs["head"] = a.name; doc.save_refs()
    emit({"tool": "easel.branch", "branch": a.name, "at": at, "problems": [],
          "next_actions": [f"ops now go to '{a.name}'; compare: easel.py look {doc.path} diff --vs main"]})


def cmd_checkout(a):
    doc = _load(a.doc)
    if a.name not in doc.refs["branches"]: bad(f"no branch {a.name}", f"branches: {', '.join(doc.refs['branches'])}")
    doc.refs["head"] = a.name; doc.save_refs(); st = doc.state()
    emit({"tool": "easel.checkout", "branch": a.name, "head": doc.head, "preview_png": preview(doc, st, doc.head or "root"), "problems": []})


def cmd_log(a):
    doc = _load(a.doc)
    emit({"tool": "easel.log", "branch": doc.branch, "branches": doc.refs["branches"], "ops": doc.log(), "problems": []})


def cmd_layers(a):
    doc = _load(a.doc); st = doc.state()
    s = st.summary(); s["notes"] = st.notes
    for L, d in zip(st.layers, s["layers"]):
        if L.kind == "fill": d["regions"] = [{k: it.get(k) for k in ("id", "name", "color", "area", "centroid")} for it in L.items]
    emit({"tool": "easel.layers", **s, "problems": []})


def cmd_replay(a):
    import render as R, numpy as np
    doc = _load(a.doc)
    if a.fresh: shutil.rmtree(doc.p("cache"), ignore_errors=True)
    t = time.time()
    try: st = doc.state(doc.resolve(a.to) if a.to else None)
    except BadOp as e: bad(str(e), e.fix)
    pm = R.composite(st)
    h = hashlib.sha1((np.round(pm * 255).astype(np.uint8)).tobytes()).hexdigest()[:16]
    emit({"tool": "easel.replay", "ops_applied": st.applied, "seconds": round(time.time() - t, 2), "canvas_hash": h,
          "preview_png": preview(doc, st, "replay"), "problems": [], "next_actions": []})


def parse_xywh(s): return [float(v) for v in s.split(",")] if s else None


def _look_suffix(a):
    """every option that changes what a look shows goes in its file name, so a second crop at the same head does not overwrite the first (tool_findings 4)"""
    bits = []
    if a.crop: bits.append("c" + re.sub(r"[^0-9.-]+", "_", a.crop.strip()))
    if a.zoom: bits.append(f"z{a.zoom:g}")
    if a.frame is not None: bits.append(f"f{a.frame}")
    if a.target_px != 96: bits.append(f"t{a.target_px}")
    if a.bg: bits.append("b" + a.bg.lstrip("#"))
    if a.vs: bits.append("v" + str(a.vs)[:12])
    if a.guides: bits.append("g")
    return ("_" + "_".join(bits)) if bits else ""


def cmd_look(a):
    import look
    doc = _load(a.doc)
    try:
        st = doc.state()
        out = a.out or doc.p("looks", f"{a.view}_{(doc.head or 'root')[:8]}{_look_suffix(a)}.png")
        r = look.render_view(doc, st, a.view, out, parse_xywh(a.crop), a.zoom, a.frame, a.target_px, a.bg, a.vs, a.side, a.guides)
    except BadOp as e: bad(str(e), e.fix, "easel.look")
    emit({"tool": "easel.look", **r, "problems": [], "next_actions": [f"Read {r['png']}"]})


def cmd_check(a):
    import check
    doc = _load(a.doc); st = doc.state()
    probs, stats = check.run(doc, st, a.ref, a.bible, a.target_px, a.room, parse_xywh(a.focal),
                             set(filter(None, (a.ignore or "").split(","))), a.frame, mood=a.mood, static=a.static, construction=a.construction, composition=a.composition, finished=a.finished)
    nxt = next_for(doc, probs)
    if not probs: nxt.append(f"easel.py look {doc.path} sheet   # final read by eye before anyone sees it")
    if a.refs:
        p2, stats["refs"] = _check_refs(a.refs, st)
        probs = list(probs) + p2
    emit({"tool": "easel.check", "doc": doc.path, "head": doc.head, "problems": probs, "stats": stats, "next_actions": nxt})


def _check_refs(setp, st):
    """`check --refs SET`: role-scoped comparison against a reference set (refs.py); its problems join the check's"""
    import refs as RF, render as R, tempfile
    png = os.path.join(tempfile.gettempdir(), f"easel_chk_{os.getpid()}.png")
    R.save_png(R.to_image(R.composite(st, st.frame), PREVIEW_BG), png)
    try:
        rep = RF.compare_all(RF.drawing_pic(png, canvas=[st.w, st.h]), RF.RefSet.load(setp))
    except RF.RefError as e:
        return [dict(e.problem(), source="refs")], {"compared": 0}
    finally:
        if os.path.exists(png): os.remove(png)
    probs = [dict(p, source="refs") for p in rep.get("problems", [])]
    return probs, {"compared": len(rep.get("refs", [])), "result": rep.get("result")}


def cmd_export(a):
    import export as EX
    doc = _load(a.doc); st = doc.state()
    try:
        if a.format in EX.DELIVERY_FORMATS and (a.format not in ("png", "svg", "psd") or a.verify or a.dpi or a.print_size or a.aa > 1):
            r = EX.deliver(st, a.format, a.out, a.scale, a.frame, a.bg, a.dpi, a.print_size, a.quality, a.aa, True, a.vector_only)
        elif a.format == "sizes": r = EX.size_previews(st, a.out, frame=a.frame)
        elif a.format == "edges": r = EX.edge_files(st, a.out, a.scale, a.frame)
        elif a.format == "png": r = EX.png(st, a.out, a.scale, a.frame, a.bg)
        elif a.format == "svg":
            svg, notes = EX.vector_svg(st, a.frame, layered=not a.vector_only, rasters=not a.vector_only, curves=True)   # retained Beziers survive a vector-only export
            open(a.out, "w").write(svg); r = {"svg": a.out, "bytes": len(svg), "notes": notes}
            if a.vector_only:
                import critique
                lint = critique.lint(a.out, st.pal.colors()); r["pen_lint"] = {"problems": lint["problems"], "stats": lint["stats"]}
        elif a.format == "psd": r = EX.psd(st, a.out, a.scale, a.frame)
        elif a.format == "strokes": r = EX.strokes(st, a.out, a.layers.split(",") if a.layers else None, a.frame)
        elif a.format == "ops":   # squash: the effective history as a replayable op list (undone ops dropped)
            eff, _ = doc.effective()
            with open(a.out, "w") as f:
                f.write(f"# easel ops squashed from {doc.path} @ {doc.head}: easel.py new DOC --w {doc.meta['w']} --h {doc.meta['h']} "
                        f"--ppu {doc.meta.get('ppu', 2)} --seed {doc.meta.get('seed', 1)}; easel.py batch DOC THIS_FILE\n")
                f.write("#!easel-canvas " + json.dumps({"w": doc.meta["w"], "h": doc.meta["h"], "ppu": doc.meta.get("ppu", 2), "seed": doc.meta.get("seed", 1), "engine_level": doc.engine_level, "format": doc.format}, separators=(",", ":")) + "\n")
                for r in eff: f.write(json.dumps(r["op"], separators=(",", ":")) + "\n")
            r = {"ops_file": a.out, "ops": len(eff), "canvas": [doc.meta["w"], doc.meta["h"]], "ppu": doc.meta.get("ppu", 2), "seed": doc.meta.get("seed", 1), "engine_level": doc.engine_level}
        elif a.format == "frames":
            r = EX.frames(st, a.out, a.frame_format, a.scale, a.onion, a.layers.split(",") if a.layers else None, a.name or "frames")
        else: bad(f"unknown format {a.format}")
    except BadOp as e: bad(str(e), e.fix, "easel.export")
    probs = list(r.get("problems", []))
    if a.format == "frames" and r.get("onion") and r["onion"]["result"] == "FAIL":
        probs.append({"code": "ONION_FAIL", "where": a.out, "detail": json.dumps(r["onion"]["issues"])[:600],
                      "fix": "fix each onion issue (frame/point named) and re-export", "severity": "FAIL"})
    emit({"tool": "easel.export", "format": a.format, **r, "problems": probs + [dict(p, severity=p.get("severity", "WARN")) for p in r.get("pen_lint", {}).get("problems", [])]})


def cmd_package(a):
    import package
    emit(package.build(a.doc, a.out, a.scale, a.dpi, a.print_size, a.bg, a.quality, a.aa, a.formats.split(",") if a.formats else None, not a.no_engine, not a.no_onion, a.force))


def cmd_scene(a):
    import scene as SC
    doc = _load(a.doc); st = doc.state()
    out = {"tool": "easel.scene", "doc": doc.path, "summary": SC.summary(st), "problems": []}
    if a.query or a.entity: out["answer"] = SC.query(st, a.query or "tree", a.entity); out["query"] = a.query or "tree"
    else: out["tree"] = SC.tree(st)
    emit(out)


def cmd_explain(a):
    import scene as SC
    doc = _load(a.doc); st = doc.state()
    emit(dict({"tool": "easel.explain", "doc": doc.path, "problems": []},
              **SC.explain(st, at=parse_xywh(a.at), box=parse_xywh(a.box), region=a.region, item=a.item, op=doc.resolve(a.op) if a.op else None, frame=a.frame, include_hidden=a.hidden)))


def cmd_critique(a):
    import critique as CR
    d = _load(a.doc)
    if a.save_model:
        m = CR.build_model(d, d.state()); json.dump(m, open(a.save_model, "w"), indent=1)
        emit({"tool": "easel.critique.model", "doc": d.path, "model": a.save_model, "parts": len(m["parts"]), "problems": [], "next_actions": [f"easel.py critique {d.path} --model {a.save_model}"]})
    focal = [float(v) for v in a.focal.split(",")] if a.focal else None
    r = CR.run(d, a.out, brief=a.brief, direction=a.direction, model=a.model, vs=a.vs, refs=a.refs, case=a.case, focal=focal, room=a.room, mood=a.mood, target_px=a.target_px, budget=a.budget, request_review=not a.no_review)
    emit(CR.compact(r))


def cmd_review(a):
    import critique as CR
    d = _load(a.doc); emit(CR.accept_review(d, json.load(open(a.findings))))


def cmd_correct(a):
    import correct as CC
    d = _load(a.doc); fix = json.load(open(a.fix)) if a.fix else None
    emit(CC.run(d, a.finding, out_dir=a.out, max_attempts=a.max_attempts, fix=fix, dry_run=a.dry_run, reconstruct=a.reconstruct))


def cmd_corrections(a):
    import correct as CC
    emit(CC.status(_load(a.doc)))


def cmd_find(a):
    import schema as SC
    r = SC.find(a.query, a.kind, a.n, parser=build_parser())
    if a.run:
        for h in r["results"]:
            if h["kind"] in ("op", "recipe", "gesture"): h["ran"] = SC.run_example(h["name"], h["kind"])
            elif h["kind"] == "command": h["ran"] = SC.run_command_example(h["name"])
    emit(r)


def cmd_schema(a):
    import schema as SC
    if a.list or not a.op:
        idx = SC.index()
        emit({"tool": "easel.schema", "ops": {k: {"kind": e["kind"], "section": e["section"], "summary": e["summary"][:100]} for k, e in sorted(idx["ops"].items()) if not e["internal"]}, "problems": []})
    r = SC.schema_for(a.op)
    if r is None:
        near = SC._close(a.op, list(SC.index()["ops"]))
        bad(f"no op named '{a.op}'", f"did you mean: {', '.join(near)}" if near else f"`easel.py find \"{a.op}\"` searches the vocabulary", "easel.schema")
    emit(dict({"tool": "easel.schema", "problems": []}, **r))


def cmd_example(a):
    import schema as SC
    idx = SC.index(); name = a.name; kind = a.kind
    if kind is None:
        kind = idx["ops"][name]["kind"] if name in idx["ops"] else "gesture" if name in idx["gestures"] else "command" if name in build_commands() else None
    if kind is None:
        near = SC._close(name, list(idx["ops"]) + list(idx["gestures"]) + list(build_commands()))
        bad(f"no capability named '{name}'", f"did you mean: {', '.join(near)}" if near else f"`easel.py find \"{name}\"` searches", "easel.example")
    out = {"tool": "easel.example", "name": name, "kind": kind, "example": SC._example_for(name, kind), "problems": []}
    if a.run:
        out["ran"] = SC.run_command_example(name) if kind == "command" else SC.run_example(name, kind)
        if not out["ran"]["ok"]: out["problems"].append({"code": "EXAMPLE_FAILED", "where": name, "detail": str(out["ran"].get("error"))[:400], "fix": "the example or the op regressed", "severity": "FAIL"})
    emit(out)


def build_commands():
    import schema as SC
    return SC.commands(build_parser())


def cmd_validate(a):
    import schema as SC, ops as OPS
    if not OPS._registered: OPS._register_fig()
    text = a.ops
    try:
        if os.path.exists(text): lst = read_ops(text)
        else: o = json.loads(text); lst = o if isinstance(o, list) else [o]
    except ValueError as e: bad(f"ops are not JSON: {e}", "one op, a JSON list, or OPS.jsonl", "easel.validate")
    probs, fatal = SC.validate_ops(lst, a.strict)
    for p in probs:
        if p["severity"] == "FAIL":
            m = re.match(r"op \d+: (\w+)", p["where"])
            if m: SC.attach_docs(p, m.group(1))
            elif p.get("suggestions"): SC.attach_docs(p, p["suggestions"][0])
    out = {"tool": "easel.validate", "ops": len(lst), "valid": not fatal, "committed": False, "problems": probs}
    if a.doc and not fatal:
        import depend
        doc = _load(a.doc); r = depend.preview(doc, lst)
        out["dry_run"] = {"result": r["result"], "impact": r.get("impact"), "ops": r.get("ops")}
        out["problems"] = probs + r["problems"]
    if not probs and not out.get("dry_run", {}).get("result") == "FAIL": out["next_actions"] = ["safe to apply: nothing was written"]
    emit(out, 2 if fatal else None)


def cmd_query(a):
    import schema as SC
    doc = _load(a.doc); st = doc.state()
    emit({"tool": "easel.query", "doc": doc.path, "what": a.what, "entity": a.entity, "answer": SC.semantic(st, a.what, a.entity, a.item, a.layer), "problems": []})


def cmd_repro(a):
    import schema as SC
    if a.run:
        emit(SC.run_repro(a.run))
    if not a.doc: bad("repro needs a DOC, or --run FILE", "easel.py repro DOC --note TEXT | repro --run FILE", "easel.repro")
    doc = _load(a.doc)
    failing = read_ops(a.ops) if a.ops else []
    path = SC.write_repro(doc, failing, {"note": a.note or ""}, a.note or "")
    if a.out: shutil.move(path, a.out); path = a.out
    emit({"tool": "easel.repro", "file": path, "ops": len(doc.effective()[0]), "failing_ops": len(failing), "problems": [], "next_actions": [f"easel.py repro --run {path}"]})


def cmd_doctor(a):
    probs = []; info = {"python": sys.executable}
    for m in ("numpy", "scipy", "shapely", "PIL", "skimage"):
        try: info[m] = getattr(__import__(m), "__version__", "ok")
        except Exception as e:
            probs.append({"code": "MISSING_DEP", "where": m, "detail": str(e), "fix": f"uv pip install --python {sys.executable} {m}", "severity": "FAIL"})
    try: import psd_tools; info["psd_tools"] = psd_tools.__version__
    except ImportError: probs.append({"code": "OPTIONAL_DEP", "where": "psd-tools", "detail": "PSD read-back verification skipped",
                                      "fix": f"uv pip install --python {sys.executable} psd-tools", "severity": "WARN"})
    import render
    info["resvg"] = render.RESVG if os.path.exists(render.RESVG) else None
    if not info["resvg"]: probs.append({"code": "MISSING_DEP", "where": "resvg", "detail": "resvg not found", "fix": "brew install resvg", "severity": "FAIL"})
    info["pen"] = os.path.join(core.TOOLS, "pen"); info["onion"] = os.path.exists(os.path.join(core.TOOLS, "anim", "onion.py"))
    info["engine_level"] = core.ENGINE_LEVEL; info["format"] = core.FORMAT_VERSION; info["versions"] = core.versions()
    manifest = os.path.join(HERE, "golden", "manifest.json")
    if os.path.exists(manifest):    # canvas hashes are pinned against these versions
        pinned = json.load(open(manifest)).get("environment", {})
        for k, v in pinned.items():
            if info["versions"].get(k) != v:
                probs.append({"code": "ENV_DRIFT", "where": k, "detail": f"{k} is {info['versions'].get(k)}, golden hashes were pinned with {v}; canvas hashes may differ on this install",
                              "fix": "install the pinned version, or expect golden drift", "severity": "WARN"})
    emit({"tool": "easel.doctor", "deps": info, "problems": probs})


FORWARDED = {"controller": ("controller", "the autonomous drawing controller: start, next, submit, advance, status"),
             "char": ("charmodel", "character model files: build, approve, sheet, check"),
             "final-review": ("review", "the explicit final-art review before delivery: prepare, submit, show, assessment"),
             "brief": ("brief", "the persistent definition of success: draft, validate, show, history"),
             "artdirection": ("artdirection", "machine-readable art direction from a brief: derive, validate, compare, check"),
             "refs": ("refs", "reference sets: import, intent, extract, compare, align, overlay, guide, perspective, judge"),
             "explore": ("explore", "composition exploration: run, study, branch, sheet, looked, select, reconsider, rollback, list, show"),
             "copypaper": ("copypaper", "redraw a finished picture we generated or Mitch owns as real strokes: ingest, plan, redraw, recolor, rework, status"),
             "pixelcheck": ("pixelcheck", "measure painted raster character art pixel by pixel: paint against construction, ink quality, edge softness, artifacts, palette drift; heatmaps"),
             "inspect": ("inspection", "an inspection package: overview, close-ups, values, passes, change; --budget --ids --case --vs --why")}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd")
    for name, (mod, what) in FORWARDED.items():
        p = sp.add_parser(name, help=what, add_help=False); p.add_argument("args", nargs=argparse.REMAINDER)
    p = sp.add_parser("new"); p.add_argument("doc"); p.add_argument("--w", type=float, required=True); p.add_argument("--h", type=float, required=True)
    p.add_argument("--ppu", type=float, default=2.0); p.add_argument("--seed", type=int, default=1); p.add_argument("--note")
    p = sp.add_parser("op", help="apply one op; validated before it is logged"); p.add_argument("doc"); p.add_argument("json"); p.add_argument("--no-preview", action="store_true"); p.add_argument("--strict", action="store_true")
    p = sp.add_parser("batch", help="apply many ops atomically: any failure leaves the log untouched"); p.add_argument("doc"); p.add_argument("ops"); p.add_argument("--no-preview", action="store_true"); p.add_argument("--strict", action="store_true")
    p = sp.add_parser("undo"); p.add_argument("doc"); p.add_argument("target", nargs="?")
    p = sp.add_parser("redo"); p.add_argument("doc"); p.add_argument("target")
    p = sp.add_parser("amend"); p.add_argument("doc"); p.add_argument("target"); p.add_argument("json"); p.add_argument("--merge", action="store_true")
    p = sp.add_parser("insert"); p.add_argument("doc"); p.add_argument("target"); p.add_argument("ops")
    p = sp.add_parser("drop"); p.add_argument("doc"); p.add_argument("target")
    p = sp.add_parser("update", help="propagating edit of an item or op (see `easel.py ops`): re-runs what depends on it, verifies, then moves the branch"); p.add_argument("doc"); p.add_argument("target"); p.add_argument("set"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--force", action="store_true"); p.add_argument("--mask")
    p = sp.add_parser("semantic", help="a meaningful edit that compiles to ordinary updates: reports assumptions, affected entities, ambiguities and alternatives; fails leaving the document intact"); p.add_argument("doc"); p.add_argument("spec", nargs="?"); p.add_argument("--text"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--out")
    p = sp.add_parser("preview", help="dry run of ops or an update: what would change, written nowhere"); p.add_argument("doc"); p.add_argument("ops"); p.add_argument("--mask")
    p = sp.add_parser("deps", help="observed dependency graph: an op's or item's reads/writes, every cycle and broken reference"); p.add_argument("doc"); p.add_argument("--op"); p.add_argument("--item")
    p = sp.add_parser("branch"); p.add_argument("doc"); p.add_argument("name"); p.add_argument("--from", dest="frm")
    p = sp.add_parser("checkout"); p.add_argument("doc"); p.add_argument("name")
    for n in ("branches", "log", "layers"): p = sp.add_parser(n); p.add_argument("doc")
    p = sp.add_parser("replay"); p.add_argument("doc"); p.add_argument("--to"); p.add_argument("--fresh", action="store_true")
    p = sp.add_parser("recover", help="what a crash left behind: orphan chains and torn lines; --pin pins each lost chain to a branch"); p.add_argument("doc"); p.add_argument("--pin", action="store_true")
    p = sp.add_parser("look"); p.add_argument("doc"); p.add_argument("view"); p.add_argument("--crop"); p.add_argument("--zoom", type=float)
    p.add_argument("--frame", type=int); p.add_argument("--target-px", type=int, default=96); p.add_argument("--bg"); p.add_argument("--vs")
    p.add_argument("--out"); p.add_argument("--side", type=int, default=640); p.add_argument("--guides", action="store_true")
    p = sp.add_parser("check", help="grade the drawing; each problem has where, detail, fix"); p.add_argument("doc"); p.add_argument("--ref"); p.add_argument("--refs", help="a reference set (refs.py): adds its role-scoped comparison"); p.add_argument("--bible"); p.add_argument("--target-px", type=int, default=96)
    p.add_argument("--room"); p.add_argument("--focal"); p.add_argument("--ignore"); p.add_argument("--frame", type=int)
    p.add_argument("--mood", choices=["cute", "normal", "dramatic", "horror"])
    p.add_argument("--finished", help="a finished render of this drawing: WARN-only hip-arc heuristic (calibrated on n=4 images; FACING_MISMATCH is the real gate)")
    p.add_argument("--composition", help="thirds,phi,spiral,silver: WARN when the focal point is far from every power point (aids, not rules)")
    p.add_argument("--construction", action="store_true", help="gate on the construction templates (landmarks, centre/eye line, spacing, proportions)")
    p.add_argument("--static", action="store_true", help="deliberately static/symmetric subject (prop, emblem): no SYMMETRY_DEAD")
    p = sp.add_parser("export"); p.add_argument("doc"); p.add_argument("format"); p.add_argument("--out", required=True)
    p.add_argument("--scale", type=float, default=1.0); p.add_argument("--frame", type=int); p.add_argument("--vector-only", action="store_true")
    p.add_argument("--onion", action="store_true"); p.add_argument("--layers"); p.add_argument("--bg"); p.add_argument("--name")
    p.add_argument("--frame-format", default="svg", choices=["svg", "png"])
    p.add_argument("--dpi", type=float); p.add_argument("--print-size"); p.add_argument("--quality", type=int, default=92); p.add_argument("--aa", type=int, default=1); p.add_argument("--verify", action="store_true")
    p = sp.add_parser("package", help="portable working-file folder, proved by rebuilding it elsewhere"); p.add_argument("doc"); p.add_argument("--out", required=True); p.add_argument("--scale", type=float, default=1.0); p.add_argument("--dpi", type=float); p.add_argument("--print-size"); p.add_argument("--bg"); p.add_argument("--quality", type=int, default=92); p.add_argument("--aa", type=int, default=1); p.add_argument("--formats"); p.add_argument("--no-engine", action="store_true"); p.add_argument("--no-onion", action="store_true"); p.add_argument("--force", action="store_true")
    for n in ("ops", "gestures", "brushes", "doctor", "selftest"): sp.add_parser(n)
    p = sp.add_parser("critique", help="ranked findings: definite errors and taste, each with evidence and confidence; next-correction report; review request"); p.add_argument("doc"); p.add_argument("--out"); p.add_argument("--brief"); p.add_argument("--direction"); p.add_argument("--model"); p.add_argument("--vs"); p.add_argument("--refs"); p.add_argument("--case"); p.add_argument("--focal"); p.add_argument("--room"); p.add_argument("--mood"); p.add_argument("--target-px", type=int, default=96); p.add_argument("--budget", type=int, default=14); p.add_argument("--no-review", action="store_true"); p.add_argument("--save-model")
    p = sp.add_parser("review", help="record what you saw: structured findings from looking at the pages a review request named"); p.add_argument("doc"); p.add_argument("--findings", required=True)
    p = sp.add_parser("correct", help="diagnose a finding, try the smallest fix in a transaction, verify, commit or roll back, or escalate"); p.add_argument("doc"); p.add_argument("--finding", default="top"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--max-attempts", type=int, default=4); p.add_argument("--fix"); p.add_argument("--reconstruct", action="store_true"); p.add_argument("--out")
    p = sp.add_parser("corrections", help="stored corrections, each re-checked"); p.add_argument("doc")
    p = sp.add_parser("scene", help="the semantic model: entity tree, or --query tree|parts|items|shades|landmarks|attachments|relations|material|occluders|protected|ancestors|owner|entity_of --entity ID"); p.add_argument("doc"); p.add_argument("--entity"); p.add_argument("--query")
    p = sp.add_parser("explain", help="what item and op produced a point, box, region, item, or what an op produced"); p.add_argument("doc"); p.add_argument("--at"); p.add_argument("--box"); p.add_argument("--region"); p.add_argument("--item"); p.add_argument("--op"); p.add_argument("--frame", type=int); p.add_argument("--hidden", action="store_true")
    p = sp.add_parser("palettes", help="book colour lookups: emotion, world (season/time/place/flavour), illustration, hair-eye"); p.add_argument("kind", choices=["emotion", "world", "illustration", "hair-eye"]); p.add_argument("--name"); p.add_argument("--case", type=int); p.add_argument("--relationship")
    p = sp.add_parser("poses", help="the measured pose library"); p.add_argument("--kind"); p.add_argument("--style"); p.add_argument("--id")
    p = sp.add_parser("drills", help="Speed's 37 exercises: list, show one, or score a document"); p.add_argument("--id"); p.add_argument("--doc"); p.add_argument("--room"); p.add_argument("--focal")
    p = sp.add_parser("find", help="search every op, recipe, check, command, gesture and view; returns runnable examples"); p.add_argument("query"); p.add_argument("--kind", choices=["op", "recipe", "check", "command", "gesture", "view"]); p.add_argument("--n", type=int, default=5); p.add_argument("--run", action="store_true")
    p = sp.add_parser("schema", help="the typed schema of an op: parameters, types, required, evidence, example"); p.add_argument("op", nargs="?"); p.add_argument("--list", action="store_true")
    p = sp.add_parser("example", help="a small runnable example of an op, recipe, gesture or command; --run runs it on a throwaway document"); p.add_argument("name"); p.add_argument("--run", action="store_true"); p.add_argument("--kind", choices=["op", "recipe", "gesture", "command"])
    p = sp.add_parser("validate", help="validate ops without committing: unknown ops or keys, missing keys, bad types; --doc also dry-runs them"); p.add_argument("ops"); p.add_argument("--doc"); p.add_argument("--strict", action="store_true")
    p = sp.add_parser("query", help="semantic query: landmarks, bounds, materials, attachments (or any scene query) for an entity or all"); p.add_argument("doc"); p.add_argument("what"); p.add_argument("--entity"); p.add_argument("--item"); p.add_argument("--layer")
    p = sp.add_parser("repro", help="write a replayable bug report for a document, or --run one"); p.add_argument("doc", nargs="?"); p.add_argument("--ops"); p.add_argument("--note"); p.add_argument("--out"); p.add_argument("--run")
    return ap


def main():
    argv = sys.argv[1:]
    if argv and argv[0] in FORWARDED:     # each module owns its own arguments and prints its one JSON verdict
        import importlib
        mod = importlib.import_module(FORWARDED[argv[0]][0])
        try:
            rc = mod.main(argv[1:])
        except BadOp as e:
            bad(str(e), e.fix, f"easel.{argv[0]}")
        except Exception as e:
            if type(e).__name__ != "RefError": raise
            print(json.dumps({"tool": "easel.refs", "result": "FAIL", "problems": [e.problem()], "next_actions": [e.fix] if e.fix else []}, indent=1)); sys.exit(2)
        if isinstance(rc, dict):      # refs.main returns its verdict instead of printing it
            emit(rc)
        sys.exit(rc or 0)
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "branches": a.cmd = "log"
    fn = {"new": cmd_new, "op": cmd_op, "batch": cmd_batch, "undo": cmd_undo, "redo": lambda x: cmd_undo(x, True),
          "amend": cmd_amend, "insert": lambda x: cmd_amend(x, "insert"), "drop": lambda x: cmd_amend(x, "drop"),
          "branch": cmd_branch, "checkout": cmd_checkout, "log": cmd_log, "layers": cmd_layers, "replay": cmd_replay,
          "critique": cmd_critique, "review": cmd_review, "correct": cmd_correct, "corrections": cmd_corrections, "update": cmd_update, "semantic": cmd_semantic, "recover": cmd_recover, "preview": cmd_preview, "deps": cmd_deps, "look": cmd_look, "check": cmd_check, "export": cmd_export, "doctor": cmd_doctor, "scene": cmd_scene, "explain": cmd_explain, "package": cmd_package,
          "find": cmd_find, "schema": cmd_schema, "example": cmd_example, "validate": cmd_validate, "query": cmd_query, "repro": cmd_repro}.get(a.cmd)
    if fn:
        try: fn(a)
        except BadOp as e: bad(str(e), e.fix)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, SyntaxError, ImportError, AttributeError, ArithmeticError, IndexError) as e:   # never a bare traceback: one JSON object
            import traceback
            emit({"tool": f"easel.{a.cmd}", "result": "FAIL", "problems": [{"code": "ERROR", "where": a.cmd,
                  "detail": f"{type(e).__name__}: {e}", "fix": "check paths/arguments; if it persists this is an easel bug",
                  "severity": "FAIL", "trace": traceback.format_exc()[-900:]}]}, 2)
        return
    if a.cmd == "ops":
        import ops; print(ops.op_docs())
    elif a.cmd == "gestures":
        import gestures; print(gestures.__doc__)
    elif a.cmd == "brushes":
        import rbrush, brushes
        emit({"tool": "easel.brushes", "vector_presets_pen": brushes.builtins(), "vector_legacy": list(core.pen.LEGACY_BRUSHES),
              "raster_presets": rbrush.RASTER_PRESETS, "raster_doc": rbrush.__doc__, "problems": []})
    elif a.cmd == "selftest":
        import selftest; emit(selftest.run())
    elif a.cmd == "palettes":
        import colorbook as CB
        r_, code_ = CB.lookup(a.kind, name=a.name, case=a.case, relationship=a.relationship); emit(r_, code_) if code_ else emit(r_)
    elif a.cmd == "poses":
        P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "poses.json")))["data"]["poses"]
        R_ = [x for x in P if (not a.kind or x["kind"] == a.kind) and (not a.style or x["style"] == a.style) and (not a.id or x["id"] == a.id)]
        emit({"tool": "easel.poses", "count": len(R_), "poses": R_ if a.id else [{k: x[k] for k in ("id", "label", "style", "view", "heads")} for x in R_], "use": "figure {\"from_pose\": ID}", "problems": []})
    elif a.cmd == "drills":
        import drills; emit(drills.run(a.id, a.doc, a.room, a.focal))
    else: ap.print_help(); sys.exit(2)


if __name__ == "__main__":
    main()
