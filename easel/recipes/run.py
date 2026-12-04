#!/usr/bin/env python3
"""Small runner for the recipe library. One JSON verdict per command on stdout; exit 0 PASS, 1 FAIL, 2 bad input.

  run.py list [--domain D]                                       recipes with version and status
  run.py show ID [--version V]                                   stages, ranges, dependencies, failures, provenance
  run.py validate [ID]                                           completeness of recipe files
  run.py compile ID [--params JSON] [--view V] [--light L] [--project P] [--borrow PROJ:CID ...] [--embed] [--out F.jsonl]
  run.py apply DOC ID [...same...] [--flat]                      add to a document: one `recipe` op (default) or plain ops
  run.py render ID --out DIR [--params JSON] [--view V] [--light L] [--stages] [--project P] [--borrow PROJ:CID ...]
  run.py matrix ID --out DIR                                     render every view x light at low resolution
  run.py evaluate ID [--version V]                               run held-out inputs and gates, write eval/<ver>/*.png, record
  run.py assess ID --findings F.json                             record what was seen at full size and close up (no numeric scores)
  run.py promote ID --to reviewed --reason TEXT                  needs evaluation + passing assessment + regressions
  run.py regress ID [--write]                                    record or check regression examples
  run.py pairs ID                                                render each failure example and its correction, store them with the detector verdict
  run.py bump ID [--level minor] [--note TEXT]                   new version; the old version stays
  run.py correct add --project P --recipe ID --symptom TEXT [--params JSON] [--ops JSON]
  run.py correct list [--project P]
There is deliberately no approve command: `approved` is granted by Mitch by hand in recipes/approvals.json."""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as L  # noqa: E402

TOOL = "easel.recipes"


def emit(obj, code=0):
    print(json.dumps(dict({"tool": TOOL, "result": "PASS" if code == 0 else "FAIL"}, **obj), indent=1, default=str)); sys.exit(code)


def bad(msg, fix=""):
    print(json.dumps({"tool": TOOL, "result": "FAIL", "problems": [{"code": "BAD_INPUT", "detail": msg, "fix": fix}]}, indent=1)); sys.exit(2)


def jarg(s, default=None):
    if not s: return default if default is not None else {}
    try: return json.loads(s)
    except Exception as e: bad(f"not JSON: {e}", s[:80])


def borrows(items):
    out = []
    for x in items or []:
        if ":" not in x: bad(f"--borrow {x}", "PROJECT:CORRECTION_ID")
        out.append(tuple(x.split(":", 1)))
    return out


def cmp_of(a):
    r = L.load(a.id, getattr(a, "version", None))
    return r, L.compile_recipe(r, jarg(a.params), view=a.view, light=a.light, project=a.project, borrow=borrows(a.borrow))


def as_op(r, c, iid=None):
    op = {"op": "recipe", "recipe": r["id"], "version": r["version"], "params": c["params"], "compiled": c["ops"], "sha": _sha(c["ops"])}
    if iid: op["id"] = iid
    return op


def _sha(ops):
    sys.path.insert(0, L.EASEL)
    import importlib.util
    spec = importlib.util.spec_from_file_location("easel_handlers_recipes", os.path.join(L.EASEL, "handlers", "recipes.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.compiled_sha(ops)


def cmd_list(a):
    out = []
    for rid in L.ids():
        if a.domain and not rid.startswith(a.domain + "."): continue
        r = L.load(rid)
        out.append({"id": rid, "version": r["version"], "versions": L.versions(rid), "domain": r["domain"], "title": r["title"], "status": L.effective_status(rid)})
    emit({"recipes": out, "problems": []})


def cmd_show(a):
    r = L.load(a.id, a.version); s = L.load_status(a.id); rec = s["versions"].get(r["version"], {})
    summary = {k: r.get(k) for k in ("id", "version", "domain", "title", "summary", "depends", "assumptions", "knowledge", "changelog", "views", "lights", "regressions")}
    summary["status"] = L.effective_status(a.id, r["version"]); summary["params"] = r["params"]
    summary["stages"] = [{k: st.get(k) for k in ("id", "title", "check")} for st in r["stages"]]
    summary["failures"] = [{k: f.get(k) for k in ("id", "what", "cause", "correction", "evidence", "benchmark", "detector")} for f in r["failures"]]
    summary["evaluation"] = {"built_from": r["evaluation"].get("built_from"), "held_out": [c["name"] for c in r["evaluation"]["held_out"]], "gates": r["evaluation"].get("gates"), "records": len(rec.get("evaluations", [])), "assessments": len(rec.get("assessments", []))}
    emit({"recipe": summary, "problems": L.validate(r)})


def cmd_validate(a):
    ids = [a.id] if a.id else L.ids(); probs = []
    for rid in ids:
        for v in L.versions(rid): probs += L.validate(L.load(rid, v))
    emit({"recipes": len(ids), "problems": probs}, 1 if probs else 0)


def cmd_compile(a):
    r, c = cmp_of(a)
    payload = as_op(r, c, a.id_as) if a.embed else c["ops"]
    if a.out:
        with open(a.out, "w") as f:
            for o in ([payload] if a.embed else payload): f.write(json.dumps(o) + "\n")
    emit({"recipe": r["id"], "version": r["version"], "sha": c["sha"], "canvas": c["canvas"], "warnings": c["warnings"], "corrections_applied": c["corrections_applied"], "stages": c["stages"], "n_ops": len(c["ops"]), "out": a.out, **({"op": payload} if a.embed and not a.out else {}), **({"ops": payload} if not a.embed and not a.out else {}), "problems": []})


def cmd_apply(a):
    sys.path.insert(0, L.EASEL)
    from core import Doc
    r, c = cmp_of(a)
    doc = Doc(a.doc)
    if a.flat:
        for o in c["ops"]: doc.append(o)
    else: doc.append(as_op(r, c, a.id_as))
    doc.state()
    emit({"doc": a.doc, "recipe": r["id"], "version": r["version"], "n_ops": len(c["ops"]), "warnings": c["warnings"], "corrections_applied": c["corrections_applied"], "problems": []})


def cmd_render(a):
    r, c = cmp_of(a)
    paths, _, _ = L.render(c, a.out, name=a.name or r["id"].replace(".", "_"), stages=a.stages)
    emit({"recipe": r["id"], "png": paths, "warnings": c["warnings"], "canvas": c["canvas"], "corrections_applied": c["corrections_applied"], "problems": []})


def cmd_matrix(a):
    r = L.load(a.id); out = []
    for v in r["views"]:
        for lg in r["lights"]:
            c = L.compile_recipe(r, {}, view=v["name"], light=lg["name"])
            paths, _, _ = L.render(c, a.out, name=f"{v['name']}__{lg['name']}", max_side=520)
            out.append(paths["full"])
    emit({"recipe": r["id"], "png": out, "problems": []})


def cmd_evaluate(a):
    ev = L.evaluate(a.id, a.version)
    emit({"evaluation": ev, "next_actions": [f"Read each eval PNG at full size and close up, then run.py assess {a.id} --findings F.json"], "problems": []}, 1 if ev["auto"] == "FAIL" else 0)


def cmd_assess(a):
    entry = L.assess(a.id, a.version, json.load(open(a.findings)))
    emit({"assessment": {"verdict": entry["verdict"], "by": entry["by"], "cases": list(entry["cases"])}, "problems": []})


def cmd_promote(a):
    rec = L.promote(a.id, a.to, a.version, reason=a.reason or "")
    emit({"recipe": a.id, "status": rec["status"], "problems": []})


def cmd_regress(a):
    res = L.regress(a.id, a.version, write=a.write)
    emit(res, 1 if res["result"] == "FAIL" else 0)


def cmd_pairs(a):
    rows = L.write_failure_pairs(a.id, a.version)
    emit({"recipe": a.id, "pairs": rows, "problems": []}, 1 if any(x.get("confirmed") is False for x in rows) else 0)


def cmd_bump(a): emit({"recipe": a.id, "version": L.bump(a.id, a.level, a.note or ""), "problems": []})


def cmd_correct(a):
    if a.action == "add":
        rec = L.add_correction(a.project, a.recipe, a.symptom, params=jarg(a.params), ops=jarg(a.ops), evidence=(a.evidence or "").split(",") if a.evidence else [], note=a.note or "")
        emit({"correction": rec, "problems": []})
    if a.project: emit({"project": a.project, "corrections": L.load_corrections(a.project), "problems": []})
    d = os.path.join(L.ROOT, "corrections"); out = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"): out[f[:-5]] = L.load_corrections(f[:-5])
    emit({"corrections": out, "problems": []})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--params"); p.add_argument("--view"); p.add_argument("--light"); p.add_argument("--project"); p.add_argument("--borrow", action="append"); p.add_argument("--version")
    p = sp.add_parser("list"); p.add_argument("--domain")
    p = sp.add_parser("show"); p.add_argument("id"); p.add_argument("--version")
    p = sp.add_parser("validate"); p.add_argument("id", nargs="?")
    p = sp.add_parser("compile"); p.add_argument("id"); common(p); p.add_argument("--embed", action="store_true"); p.add_argument("--out"); p.add_argument("--id-as", dest="id_as")
    p = sp.add_parser("apply"); p.add_argument("doc"); p.add_argument("id"); common(p); p.add_argument("--flat", action="store_true"); p.add_argument("--id-as", dest="id_as")
    p = sp.add_parser("render"); p.add_argument("id"); common(p); p.add_argument("--out", required=True); p.add_argument("--stages", action="store_true"); p.add_argument("--name")
    p = sp.add_parser("matrix"); p.add_argument("id"); p.add_argument("--out", required=True)
    p = sp.add_parser("evaluate"); p.add_argument("id"); p.add_argument("--version")
    p = sp.add_parser("assess"); p.add_argument("id"); p.add_argument("--findings", required=True); p.add_argument("--version")
    p = sp.add_parser("promote"); p.add_argument("id"); p.add_argument("--to", required=True); p.add_argument("--reason"); p.add_argument("--version")
    p = sp.add_parser("regress"); p.add_argument("id"); p.add_argument("--write", action="store_true"); p.add_argument("--version")
    p = sp.add_parser("pairs"); p.add_argument("id"); p.add_argument("--version")
    p = sp.add_parser("bump"); p.add_argument("id"); p.add_argument("--level", default="minor"); p.add_argument("--note")
    p = sp.add_parser("correct"); p.add_argument("action", choices=("add", "list")); p.add_argument("--project"); p.add_argument("--recipe"); p.add_argument("--symptom"); p.add_argument("--params"); p.add_argument("--ops"); p.add_argument("--evidence"); p.add_argument("--note")
    a = ap.parse_args()
    table = {"list": cmd_list, "show": cmd_show, "validate": cmd_validate, "compile": cmd_compile, "apply": cmd_apply, "render": cmd_render, "matrix": cmd_matrix, "evaluate": cmd_evaluate, "assess": cmd_assess, "promote": cmd_promote, "regress": cmd_regress, "bump": cmd_bump, "pairs": cmd_pairs, "correct": cmd_correct}
    try: table[a.cmd](a)
    except L.RecipeError as e: bad(str(e), e.fix)
