"""Book colour lookups for easel (colorbook.json, from DATA/master_color). Read-only: palettes are starting points chosen by mood."""
import json, os

_DATA = None


def data():
    global _DATA
    if _DATA is None:
        _DATA = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "colorbook.json")))
    return _DATA


def _bad(detail, fix):
    return {"tool": "easel.palettes", "result": "FAIL", "problems": [{"code": "BAD_INPUT", "where": "palettes", "detail": detail, "fix": fix, "severity": "FAIL"}], "next_actions": [fix]}, 2


def _ok(body):
    return dict({"tool": "easel.palettes", "result": "PASS", "problems": [], "next_actions": ["add the colours with a palette op, then run check for COLOR_* warnings"]}, **body), 0


def lookup(kind, name=None, case=None, relationship=None):
    D = data()
    if kind == "emotion":
        names = [e["emotion"] for e in D["emotions"]]
        if not name: return _ok({"names": names})
        E = next((e for e in D["emotions"] if e["emotion"].lower() == name.lower()), None)
        if E is None: return _bad(f"no emotion '{name}'", f"one of {', '.join(names)}")
        if case is None: return _ok({"emotion": E["emotion"], "key_rule": E["key_rule"], "cases": E["cases"]})
        if not 1 <= case <= len(E["cases"]): return _bad(f"case {case} out of range", f"1 to {len(E['cases'])}")
        return _ok({"emotion": E["emotion"], "key_rule": E["key_rule"], "case": E["cases"][case - 1]})
    if kind == "world":
        if not name: return _ok({"names": sorted(D["world"])})
        W = D["world"].get(name.lower())
        if W is None: return _bad(f"no world palette '{name}'", f"one of {', '.join(sorted(D['world']))}")
        return _ok({"name": name.lower(), **W})
    if kind == "illustration":
        if not name: return _ok({"names": [x["title"] for x in D["illustrations"]]})
        hits = [x for x in D["illustrations"] if name.lower() in x["title"].lower()]
        if not hits: return _bad(f"no illustration matching '{name}'", "run without --name to list titles")
        return _ok({"matches": hits})
    groups = [g["group"] for g in D["hair_eye"]]
    if not name: return _ok({"names": groups})
    G = next((g for g in D["hair_eye"] if g["group"].lower() == name.lower()), None)
    if G is None: return _bad(f"no hair group '{name}'", f"one of {', '.join(groups)}")
    P = [p for p in G["pairs"] if not relationship or p["relationship"] == relationship]
    if not P: return _bad(f"no '{relationship}' pair in {name}", "omit --relationship to list them all")
    return _ok({"group": G["group"], "keyword": G["keyword"], "pairs": P})
