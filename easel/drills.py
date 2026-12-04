"""Harold Speed's 37 exercises as drills (templates/drills.json, from DATA/speed/exercises.json, own words).
`easel.py drills` lists them, `--id` shows the steps, `--id ... --doc D` scores a document when the drill's metric names easel check codes.
Drills whose metric needs a reference image or a judgement stay manual: follow the steps and record the score by hand."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
KNOWN = {"VALUE_MASSES", "VALUE_EXTREMES", "EDGE_MONO", "EDGE_RUN", "EDGE_FOCUS", "CURVE_CIRCULAR", "REPEAT", "SYMMETRY_DEAD", "RHYTHM_CONTINUITY", "CROSS_HARSH",
         "HIGHLIGHT_EDGE", "SHADOW_MUD", "DIVISION_EQUAL", "BALANCE_WEIGHT"}


def _all(): return json.load(open(os.path.join(HERE, "templates", "drills.json")))["data"]["exercises"]


def checks_of(d):
    return sorted(set(re.findall(r"[A-Z][A-Z_]{4,}", json.dumps(d.get("scoring", {})))) & KNOWN)


def _get(did):
    d = next((x for x in _all() if x["id"] == did), None)
    if d is None: raise ValueError(f"no drill {did}")
    return d


def score(did, doc_path, room=None, focal=None):
    from core import Doc
    import check
    d = _get(did); codes = checks_of(d)
    if not codes: return {"tool": "easel.drills", "drill": did, "runnable": False, "result": "MANUAL", "note": "this drill's score needs a reference or a judgement: follow its steps", "scoring": d.get("scoring"), "problems": []}
    doc = Doc(doc_path); st = doc.state(); probs, stats = check.run(doc, st, room=room, focal=focal)
    hit = [p for p in probs if p["code"] in codes]
    return {"tool": "easel.drills", "drill": did, "name": d["name"], "runnable": True, "checks": codes, "result": "WARN" if hit else "PASS", "problems": hit, "scoring": d.get("scoring"), "speed": stats.get("speed")}


def run(did=None, doc=None, room=None, focal=None):
    E = _all()
    if did and doc:
        fp = [float(v) for v in focal.split(",")] if focal else None
        return score(did, doc, room, fp)
    if did:
        d = _get(did); return {"tool": "easel.drills", "drill": d, "checks": checks_of(d), "runnable": bool(checks_of(d)), "problems": []}
    return {"tool": "easel.drills", "count": len(E), "runnable": sum(1 for x in E if checks_of(x)),
            "drills": [{"id": x["id"], "name": x["name"], "checks": checks_of(x)} for x in E], "problems": []}
