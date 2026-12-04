"""Reviewed recipe library (SPEC section 37). A recipe is one versioned JSON file (recipes/<id>/<version>.json) that compiles to ordinary easel ops;
replay never reads this package (the `recipe` op embeds its compiled ops, spec_status decision "Semantic commands compile to ordinary ops").

Files
  <id>/<version>.json    the recipe. Frozen once a regression is recorded for it: to change it, `bump` to a new version.
  <id>/status.json       per version: status (experimental|reviewed), evaluations, visual assessments, regressions, history.
  <id>/regress/<ver>/    regression PNGs, <id>/eval/<ver>/ evaluation PNGs (held-out cases).
  corrections/<project>.json   project-specific corrections (param or op-level), reusable from another project.
  approvals.json         Mitch's approvals, hand-edited by Mitch only. This code reads it and has no writer for it.

A status of "approved" exists only as an entry in approvals.json; no function here can set it, and no status.json may hold it."""
import ast, copy, datetime, hashlib, json, math, os, re, shutil, sys, tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
EASEL = os.path.dirname(ROOT)
if EASEL not in sys.path: sys.path.insert(0, EASEL)
STATUSES = ("experimental", "reviewed")     # what an agent may record. "approved" lives only in approvals.json, written by Mitch
APPROVED = "approved"
SKIP_DIRS = {"__pycache__", "corrections", "benchmark"}
SOURCES = ("measured", "book", "estimated", "choice", "fact")   # provenance tag on every parameter and knowledge row


class RecipeError(ValueError):
    def __init__(self, msg, fix=""): super().__init__(msg); self.fix = fix


def _now(): return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


# ------------------------------------------------------------------------------------- storage
def ids(root=None):
    root = root or ROOT
    return sorted(d for d in os.listdir(root) if d not in SKIP_DIRS and os.path.isdir(os.path.join(root, d)) and any(f[0].isdigit() and f.endswith(".json") for f in os.listdir(os.path.join(root, d))))


def _vkey(v): return tuple(int(x) for x in str(v).split("."))


def versions(rid, root=None):
    d = os.path.join(root or ROOT, rid)
    if not os.path.isdir(d): raise RecipeError(f"no recipe '{rid}'", f"recipes: {', '.join(ids(root))}")
    return sorted((f[:-5] for f in os.listdir(d) if f[0].isdigit() and f.endswith(".json")), key=_vkey)


def path_of(rid, version=None, root=None):
    return os.path.join(root or ROOT, rid, f"{version or versions(rid, root)[-1]}.json")


def load(rid, version=None, root=None):
    p = path_of(rid, version, root)
    if not os.path.isfile(p): raise RecipeError(f"no version {version} of '{rid}'", f"versions: {', '.join(versions(rid, root))}")
    r = json.load(open(p)); r.setdefault("_path", p); return r


def body_hash(r):
    return hashlib.sha1(json.dumps({k: v for k, v in r.items() if k != "_path"}, sort_keys=True, default=str).encode()).hexdigest()[:16]


def status_path(rid, root=None): return os.path.join(root or ROOT, rid, "status.json")


def load_status(rid, root=None):
    p = status_path(rid, root)
    s = json.load(open(p)) if os.path.isfile(p) else {"id": rid, "versions": {}}
    s.setdefault("versions", {}); return s


def save_status(s, root=None):
    for v, rec in s.get("versions", {}).items():
        if rec.get("status") not in STATUSES: raise RecipeError(f"status '{rec.get('status')}' on {s['id']}@{v} is not storable", "only experimental or reviewed; approved belongs in approvals.json, written by Mitch")
    with open(status_path(s["id"], root), "w") as f: json.dump(s, f, indent=1, sort_keys=True); f.write("\n")


def vrec(s, version):
    rec = s["versions"].setdefault(version, {"status": "experimental", "evaluations": [], "assessments": [], "regressions": [], "history": []})
    for k in ("evaluations", "assessments", "regressions", "history"): rec.setdefault(k, [])
    return rec


def approvals():
    p = os.path.join(ROOT, "approvals.json")
    return json.load(open(p)) if os.path.isfile(p) else {"approvals": []}


def effective_status(rid, version=None, root=None):
    """experimental | reviewed, or approved when (and only when) approvals.json names this exact recipe body; a changed recipe loses it"""
    v = version or versions(rid, root)[-1]; r = load(rid, v, root); h = body_hash(r)
    for a in approvals().get("approvals", []):
        if a.get("recipe") == rid and a.get("version") == v and a.get("body") == h and a.get("by") == "Mitch": return APPROVED
    return load_status(rid, root)["versions"].get(v, {}).get("status", "experimental")


# ------------------------------------------------------------------------------------- expressions and templates
FUNCS = {"min": min, "max": max, "abs": abs, "round": round, "int": int, "float": float, "len": len, "list": list, "sum": sum, "range": lambda *a: list(range(*a)), "str": str, "bool": bool,
         "cos": lambda d: math.cos(math.radians(d)), "sin": lambda d: math.sin(math.radians(d)), "sqrt": math.sqrt,
         "lerp": lambda a, b, t: a + (b - a) * t, "clamp": lambda v, a, b: max(a, min(b, v)), "get": lambda d, k, df=None: d.get(k, df) if isinstance(d, dict) else df}


def _hex(c): c = c.lstrip("#"); return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
def mix(a, b, t):
    if isinstance(a, dict): a = a.get("base", "#808080")
    if isinstance(b, dict): b = b.get("base", "#808080")
    ca, cb = _hex(a), _hex(b); return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * t)) for x, y in zip(ca, cb))
FUNCS["mix"] = mix


def ramp(stops, t):
    """colour at t along [[t0, "#hex"], ...]"""
    for (a, c0), (b, c1) in zip(stops, stops[1:]):
        if t <= b: return mix(c0, c1, (t - a) / max(1e-9, b - a))
    return stops[-1][1]


FUNCS["ramp"] = ramp
_POSE = {}


def joint(spec, name, axis=None):
    """joint position of a rigged figure spec at compile time, via figure.pose (compile only: compiled ops hold plain numbers)"""
    k = json.dumps(spec, sort_keys=True)
    if k not in _POSE:
        import figure as FG
        _POSE[k] = FG.pose(copy.deepcopy(spec))["joints"]
    if name not in _POSE[k]: raise RecipeError(f"no joint '{name}'", f"joints: {', '.join(sorted(_POSE[k]))}")
    p = [float(_POSE[k][name][0]), float(_POSE[k][name][1])]
    return p if axis is None else p[axis]


FUNCS["joint"] = joint
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Constant, ast.Name, ast.Load, ast.Call, ast.Subscript, ast.List, ast.Tuple, ast.Dict,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Slice)


def expr(src, env):
    try: tree = ast.parse(src, mode="eval")
    except SyntaxError as e: raise RecipeError(f"bad expression {src!r}: {e.msg}", "expressions use numbers, parameters, + - * / %, comparisons, and min max abs round lerp clamp cos sin joint mix get len range")
    for n in ast.walk(tree):
        if not isinstance(n, _ALLOWED): raise RecipeError(f"expression {src!r} uses {type(n).__name__}, which recipes do not allow", "keep to arithmetic, comparisons, subscripts and the helper functions")
        if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in FUNCS): raise RecipeError(f"expression {src!r} calls something other than a helper function", f"helpers: {', '.join(sorted(FUNCS))}")
    try: return eval(compile(tree, "<recipe>", "eval"), {"__builtins__": {}, **FUNCS}, env)   # noqa: S307  (AST checked above against the allow-list)
    except Exception as e: raise RecipeError(f"expression {src!r}: {type(e).__name__}: {e}", "check parameter names and types")


class Splice(list):
    pass


_INTERP = re.compile(r"\{\{(.*?)\}\}")


def tmpl(node, env, ctx):
    if isinstance(node, str):
        if node.startswith("="): return expr(node[1:], env)
        if "{{" in node:
            def rep(m):
                v = expr(m.group(1), env)
                return ("%g" % v) if isinstance(v, float) else str(v)
            return _INTERP.sub(rep, node)
        return node
    if isinstance(node, list):
        out = []
        for child in node:
            v = tmpl(child, env, ctx)
            if isinstance(v, Splice): out.extend(v)
            else: out.append(v)
        return out
    if isinstance(node, dict):
        if "$if" in node:
            taken = node.get("then") if expr(node["$if"], env) else node.get("else")
            if taken is None: return Splice()
            v = tmpl(taken, env, ctx)
            return Splice(v) if isinstance(v, list) and not isinstance(v, Splice) else v
        if "$each" in node:
            out = Splice()
            seq = expr(node["$each"].lstrip("="), env) if isinstance(node["$each"], str) else tmpl(node["$each"], env, ctx)
            for i, x in enumerate(seq):
                sub = dict(env); sub[node.get("as", "it")] = x; sub[node.get("index", "i")] = i
                v = tmpl(node["do"], sub, ctx)
                out.extend(v if isinstance(v, list) else [v])
            return out
        if "$let" in node:
            sub = dict(env)
            for k, v in node["$let"].items(): sub[k] = tmpl(v, sub, ctx)
            v = tmpl(node["do"], sub, ctx)
            return Splice(v) if isinstance(v, list) and not isinstance(v, Splice) else v
        if "$authored" in node: return Splice(ctx.authored(node, env))
        if "$include" in node: return Splice(ctx.include(node, env))
        return {k: tmpl(v, env, ctx) for k, v in node.items()}
    return node


# ------------------------------------------------------------------------------------- authored construction macro (form layers, painted light and shadow, thin lines)
_TOK = re.compile(r"[MLCQZ]|-?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _bez(d):
    """SVG-ish M/L/C/Q/Z -> [segments of [p0, c1, c2, p1]], closed flag; a line segment has c1 = c2 = None"""
    ts = _TOK.findall(d); i = 0; segs = []; cur = None; start = None; closed = False
    def pair():
        nonlocal i
        q = (float(ts[i]), float(ts[i + 1])); i += 2; return q
    while i < len(ts):
        c = ts[i]; i += 1
        if c == "M": cur = pair(); start = cur
        elif c == "L": e = pair(); segs.append([cur, None, None, e]); cur = e
        elif c == "C": a, b, e = pair(), pair(), pair(); segs.append([cur, a, b, e]); cur = e
        elif c == "Q":
            q, e = pair(), pair(); a = (cur[0] + 2 * (q[0] - cur[0]) / 3, cur[1] + 2 * (q[1] - cur[1]) / 3); b = (e[0] + 2 * (q[0] - e[0]) / 3, e[1] + 2 * (q[1] - e[1]) / 3)
            segs.append([cur, a, b, e]); cur = e
        elif c == "Z": closed = True
        else: raise RecipeError(f"bad path token {c!r}", "paths use M L C Q Z with numbers")
    return segs, closed, start


def _nodes(segs, closed, tf):
    nodes = []; n = 0
    def nid():
        nonlocal n
        n += 1; return f"n{n}"
    for i, s in enumerate(segs):
        p0 = tf(s[0]); p1 = tf(s[3])
        if not nodes: nodes.append({"id": nid(), "p": [round(p0[0], 2), round(p0[1], 2)], "in": None, "out": None, "join": "corner"})
        out = [round(tf(s[1])[0] - p0[0], 3), round(tf(s[1])[1] - p0[1], 3)] if s[1] is not None else None
        in_ = [round(tf(s[2])[0] - p1[0], 3), round(tf(s[2])[1] - p1[1], 3)] if s[2] is not None else None
        nodes[-1]["out"] = out
        nodes.append({"id": nid(), "p": [round(p1[0], 2), round(p1[1], 2)], "in": in_, "out": None, "join": "corner"})
    if closed and len(nodes) > 1:
        a, b = nodes[0], nodes[-1]
        if math.hypot(a["p"][0] - b["p"][0], a["p"][1] - b["p"][1]) < .02: a["in"] = b["in"]; nodes.pop()
        else: a["in"] = None
    return nodes


def _poly(segs, tf, steps=20):
    pts = []
    for s in segs:
        p0 = s[0]
        if not pts: q = tf(p0); pts.append([round(q[0], 2), round(q[1], 2)])
        if s[1] is None: q = tf(s[3]); pts.append([round(q[0], 2), round(q[1], 2)]); continue
        for k in range(1, steps + 1):
            t = k / steps; u = 1 - t; x = u ** 3 * p0[0] + 3 * u * u * t * s[1][0] + 3 * u * t * t * s[2][0] + t ** 3 * s[3][0]; y = u ** 3 * p0[1] + 3 * u * u * t * s[1][1] + 3 * u * t * t * s[2][1] + t ** 3 * s[3][1]
            q = tf((x, y)); pts.append([round(q[0], 2), round(q[1], 2)])
    return pts


class Ctx:
    """one compile: holds the authored-space transform and recursion guard"""
    def __init__(self, recipe, env, root=None, stack=()):
        self.r = recipe; self.env = env; self.root = root; self.stack = stack; self.warnings = []
        a = recipe.get("authored") or {}
        self.a = a; self.scale = 1.0; self.flip = False; self.src_w = None; self.crop = None; self.warp_terms = []
        if a:
            self.src_w, src_h = a["source_frame"]
            crop = env.get("crop", a.get("default_crop"))
            if not isinstance(crop, (list, tuple)):
                if crop not in a["crops"]: raise RecipeError(f"unknown crop {crop!r}", f"crops: {', '.join(a['crops'])}")
                self.crop = a["crops"][crop]
            else: self.crop = list(crop)
            self.canvas_w = float(env.get("canvas_w", 720)); self.scale = self.canvas_w / self.crop[2]
            self.canvas_h = self.crop[3] * self.scale; self.flip = bool(env.get("flip", False)); self.light = env.get("light", "left")
            for name, pts in (a.get("warps") or {}).items():
                amt = env.get(name, 0)
                if not amt: continue
                for w in pts: self.warp_terms.append((float(w["at"][0]), float(w["at"][1]), float(w["d"][0]) * float(amt), float(w["d"][1]) * float(amt), float(w.get("s", 60))))

    def tf(self, p):
        x, y = p
        dx = dy = 0.0
        for ax, ay, ddx, ddy, s in self.warp_terms:
            f = math.exp(-((x - ax) ** 2 + (y - ay) ** 2) / (2 * s * s)); dx += ddx * f; dy += ddy * f
        x += dx; y += dy
        if self.flip: x = self.src_w - x
        return ((x - self.crop[0]) * self.scale, (y - self.crop[1]) * self.scale)

    def authored(self, node, env):
        layer = tmpl(node["$authored"], env, self); out = []
        for raw in node["items"]:
            for it in tmpl([raw], env, self):
                if it is None: continue
                if isinstance(it, dict) and "op" in it: out.append(it); continue   # an ordinary op among authored items (needed for e.g. intersection shapes)
                lt = it.get("light")
                if lt is not None and lt != self.light: continue
                if it.get("when") and not expr(it["when"], env): continue
                out.append(self.emit(layer, it))
        return out

    def emit(self, layer, it):
        k = it.get("k", "S"); iid = it["id"]
        if self.flip and iid.endswith(("_l", "_r")): pass
        if k == "S":
            segs, closed, _ = _bez(it["d"])
            nodes = _nodes(segs, closed if closed else True, self.tf)
            sh = {"type": "path", "fill_rule": "evenodd", "subpaths": [{"closed": True, "nodes": nodes}]}
            op = {"op": "shape", "layer": layer, "id": iid, "shape": sh, "fill": it["c"], "line": (float(it.get("w", 1.4)) * self.scale if it.get("line") else None), "line_color": it.get("line") or "ink", "opacity": float(it.get("o", 1))}
            return op
        if k == "K":
            segs, _, _ = _bez(it["d"])
            return {"op": "stroke", "layer": layer, "id": iid, "gesture": {"g": "points", "points": _poly(segs, self.tf, 24), "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"},
                    "color": it["c"], "weight": float(it.get("w", 1.2)) * self.scale, "taper": it.get("taper", [.08, .15]), "opacity": float(it.get("o", 1))}
        if k == "E":
            c = self.tf(it["at"]); r = it["r"] if isinstance(it["r"], (list, tuple)) else [it["r"], it["r"]]
            return {"op": "shape", "layer": layer, "id": iid, "shape": {"type": "ellipse", "c": [round(c[0], 2), round(c[1], 2)], "r": [round(r[0] * self.scale, 2), round(r[1] * self.scale, 2)]}, "fill": it["c"], "line": None, "opacity": float(it.get("o", 1))}
        if k == "I":   # intersection of an ellipse (iris) with an earlier item (eye white)
            c = self.tf(it["at"]); r = it["r"] if isinstance(it["r"], (list, tuple)) else [it["r"], it["r"]]
            return {"op": "shape", "layer": layer, "id": iid, "shape": {"type": "intersection", "of": [{"type": "ellipse", "c": [round(c[0], 2), round(c[1], 2)], "r": [round(r[0] * self.scale, 2), round(r[1] * self.scale, 2)]}, {"type": "ref", "id": it["ref"]}]}, "fill": it["c"], "line": None}
        if k == "R":   # rect in source coordinates (kept a rect only when not flipped; flipped corners swap)
            x, y, w, h = it["xywh"]; a = self.tf((x, y)); b = self.tf((x + w, y + h)); x0, x1 = min(a[0], b[0]), max(a[0], b[0])
            return {"op": "shape", "layer": layer, "id": iid, "shape": {"type": "rect", "xywh": [round(x0, 2), round(a[1], 2), round(x1 - x0, 2), round(b[1] - a[1], 2)]}, "fill": it["c"], "line": None, "opacity": float(it.get("o", 1))}
        if k == "G":   # any ordinary op with chosen fields moved into the crop: xy = fields holding [x, y]; sc = fields scaled by the crop scale
            op = {a: b for a, b in it.items() if a not in ("k", "xy", "sc")}
            for f in it.get("xy", []):
                if f in op: q = self.tf(op[f]); op[f] = [round(q[0], 2), round(q[1], 2)]
            for f in it.get("sc", []):
                if f in op: op[f] = [v * self.scale for v in op[f]] if isinstance(op[f], list) else op[f] * self.scale
            return op
        raise RecipeError(f"unknown authored item kind {k!r}", "S shape, K line, E ellipse, I iris intersection, R rect, G ordinary op")

    def include(self, node, env):
        rid = tmpl(node["$include"], env, self)
        if rid in self.stack: raise RecipeError(f"recipe include cycle at {rid}", "recipes may not include themselves")
        r2 = load(rid, tmpl(node.get("version"), env, self) if node.get("version") else None, self.root)
        res = compile_recipe(r2, tmpl(node.get("params", {}), env, self), root=self.root, stack=self.stack + (rid,), strict=False)
        self.warnings.extend(res["warnings"])
        return res["ops"]


# ------------------------------------------------------------------------------------- compile
def check_params(r, given):
    """merge defaults with `given`. Out-of-range values and unknown names are WARNed (ranges are known-good ranges, not hard limits); returns (params, warnings)"""
    schema = r.get("params", {}); out = {}; warns = []
    for name, p in schema.items():
        v = copy.deepcopy(given[name]) if name in given else copy.deepcopy(p.get("default"))
        out[name] = v
        if v is None: continue
        t = p.get("type", "number")
        if t in ("number", "int"):
            if not isinstance(v, (int, float)) or isinstance(v, bool): warns.append({"code": "PARAM_TYPE", "param": name, "detail": f"{name} should be a number, got {v!r}"})
            else:
                lo, hi = p.get("min"), p.get("max")
                if (lo is not None and v < lo) or (hi is not None and v > hi):
                    warns.append({"code": "PARAM_OUT_OF_RANGE", "param": name, "detail": f"{name}={v} is outside the known-good range [{lo}, {hi}] ({p.get('source', 'estimated')}): {p.get('range_note', 'the recipe has not been evaluated there')}", "fix": f"use {lo} to {hi}, or evaluate the recipe there first"})
        elif t == "enum" and v not in p.get("values", []):
            warns.append({"code": "PARAM_OUT_OF_RANGE", "param": name, "detail": f"{name}={v!r} is not one of {p.get('values')}", "fix": "pick a listed value"})
    for name in given:
        if name not in schema: warns.append({"code": "PARAM_UNKNOWN", "param": name, "detail": f"{name} is not a parameter of {r['id']}", "fix": f"parameters: {', '.join(sorted(schema))}"})
    return out, warns


def _annotate(ops, cause):
    out = []
    for o in ops:
        if not isinstance(o, dict) or "op" not in o: raise RecipeError(f"a stage produced something that is not an op: {str(o)[:80]}", "stage ops must compile to dicts with an op key")
        q = dict(o)
        if q["op"] != "link" and "cause" not in q: q["cause"] = cause
        out.append(q)
    return out


def corrections_for(rid, version, project=None, borrow=(), root=None):
    """(ordered) corrections to apply: everything stored for `project`, then explicitly borrowed [project, id] pairs from elsewhere"""
    out = []
    if project:
        for c in load_corrections(project, root):
            if c.get("recipe") == rid and _version_ok(version, c.get("applies_to")) and not c.get("retired"): out.append(c)
    for src, cid in borrow:
        for c in load_corrections(src, root):
            if c["id"] == cid:
                if c.get("recipe") != rid: raise RecipeError(f"correction {src}/{cid} is for {c.get('recipe')}, not {rid}", "borrow a correction made for this recipe")
                out.append(dict(c, borrowed_from=src))
                break
        else: raise RecipeError(f"no correction {cid} in project {src}", "run.py corrections --project " + src)
    return out


def _version_ok(version, spec):
    if not spec: return True
    if isinstance(spec, str):
        return _vkey(version)[:len(_vkey(spec))] == _vkey(spec)
    lo, hi = spec
    return (not lo or _vkey(version) >= _vkey(lo)) and (not hi or _vkey(version) <= _vkey(hi))


def compile_recipe(r, params=None, view=None, light=None, project=None, borrow=(), root=None, stack=None, strict=False, _prefix=""):
    """returns {recipe, version, params, warnings, ops, stages, sha, canvas, corrections}. Every op is ordinary; `cause` records provenance only"""
    given = dict(params or {})
    applied = []
    for c in corrections_for(r["id"], r["version"], project, borrow, root):
        if c.get("params"):
            for k, v in c["params"].items(): given.setdefault(k, v) if c.get("soft") else given.__setitem__(k, v)
        applied.append({k: c.get(k) for k in ("id", "project", "symptom", "borrowed_from") if c.get(k) is not None})
    for pv in ("views", "lights"):
        selector = view if pv == "views" else light
        if selector is None: continue
        entry = next((e for e in r.get(pv, []) if e["name"] == selector), None)
        if entry is None: raise RecipeError(f"no {pv[:-1]} '{selector}' in {r['id']}", f"available: {', '.join(e['name'] for e in r.get(pv, []))}")
        for k, v in entry.get("params", {}).items(): given.setdefault(k, v)
    ps, warns = check_params(r, given)
    if strict and warns: raise RecipeError("; ".join(w["detail"] for w in warns), "fix the parameters, or compile without strict")
    env = dict(ps); env["recipe_id"] = r["id"]
    env["p"] = (env.get("prefix") or "")
    for name, e in (r.get("derive") or {}).items(): env[name] = tmpl(e, env, None) if not isinstance(e, str) else expr(e, env) if not e.startswith("=") else expr(e[1:], env)
    ctx = Ctx(r, env, root, stack if stack is not None else (r["id"],))
    ops, stages = [], []
    for s in r["stages"]:
        cond = s.get("when")
        if cond and not expr(cond, env): continue
        chunk = _annotate(tmpl(s["ops"], env, ctx), f"recipe:{r['id']}@{r['version']}#{s['id']}")
        stages.append({"id": s["id"], "title": s.get("title", s["id"]), "start": len(ops), "end": len(ops) + len(chunk), "check": s.get("check", "")})
        ops.extend(chunk)
    # op-level corrections: override fields of a specific compiled op by id (project-specific fixes that are not parameters)
    for c in corrections_for(r["id"], r["version"], project, borrow, root):
        for iid, patch in (c.get("ops") or {}).items():
            hit = [o for o in ops if o.get("id") == iid or o.get("name") == iid]
            if not hit: warns.append({"code": "CORRECTION_MISSED", "param": iid, "detail": f"correction {c['id']} targets '{iid}', which this compile did not produce", "fix": "update the correction's target"})
            for o in hit: o.update(copy.deepcopy(patch))
    can = r.get("canvas") or {"w": 400, "h": 400}
    extra = {}
    if r.get("authored"):
        extra = {"authored": {"crop": list(ctx.crop), "scale": ctx.scale, "flip": ctx.flip, "src_w": ctx.src_w}}
        canvas = {"w": int(round(ctx.canvas_w)), "h": int(round(ctx.canvas_h)), "ppu": float(tmpl(can.get("ppu", 2), env, ctx)), "seed": int(tmpl(can.get("seed", 7), env, ctx))}
    else:
        canvas = {k: tmpl(v, env, ctx) for k, v in can.items()}
    warns = warns + ctx.warnings
    payload = json.dumps(ops, sort_keys=True, default=str, separators=(",", ":"))
    return {"recipe": r["id"], "version": r["version"], "params": ps, "warnings": warns, "ops": ops, "stages": stages, "canvas": canvas, "sha": hashlib.sha1(payload.encode()).hexdigest()[:16], "corrections_applied": applied, **extra}


# ------------------------------------------------------------------------------------- rendering (uses the engine; never needed for replay)
def new_doc(path, canvas):
    from core import Doc
    return Doc.create(path, int(canvas["w"]), int(canvas["h"]), float(canvas.get("ppu", 2)), int(canvas.get("seed", 7)), engine_level=canvas.get("engine_level"))


def _save(st, path, paper=None, max_side=None, all_layers=False):
    import numpy as np, render as R
    from PIL import Image
    a = R.composite(st, None, include=(lambda L: True) if all_layers else None)   # stages show the construction guides, the final image does not
    arr = np.clip(a[..., :3] / np.maximum(a[..., 3:], 1e-3), 0, 1); al = np.clip(a[..., 3], 0, 1)
    pb = np.array(_hex(paper or "#f0ece4"), float)
    rgb = np.nan_to_num(arr * al[..., None] * 255 + pb * (1 - al[..., None]))
    im = Image.fromarray(rgb.astype("uint8")).convert("RGB")
    if max_side and max(im.size) > max_side: im.thumbnail((max_side, max_side), Image.LANCZOS)
    im.save(path)
    return path


def render(compiled, out_dir, name="result", stages=False, paper=None, max_side=None, keep_doc=False):
    """render the compiled ops. stages=True also writes one PNG per stage (cumulative). Returns (paths, Doc, state)"""
    os.makedirs(out_dir, exist_ok=True)
    td = tempfile.mkdtemp(prefix="recipe_", dir="/private/tmp/claude-501" if os.path.isdir("/private/tmp/claude-501") else None)
    doc = new_doc(os.path.join(td, "doc"), compiled["canvas"])
    paths = {}; st = None
    done = 0
    for s in compiled["stages"]:
        for o in compiled["ops"][s["start"]:s["end"]]: doc.append(o)
        done = s["end"]
        if stages:
            st = doc.state()
            paths[s["id"]] = _save(st, os.path.join(out_dir, f"{name}.stage_{len(paths):02d}_{s['id']}.png"), paper, max_side, all_layers=True)
    st = doc.state()
    paths["full"] = _save(st, os.path.join(out_dir, f"{name}.png"), paper, max_side)
    if not keep_doc: shutil.rmtree(td, ignore_errors=True)
    return paths, doc, st


# ------------------------------------------------------------------------------------- project corrections
def corrections_path(project, root=None):
    return os.path.join(root or ROOT, "corrections", re.sub(r"[^A-Za-z0-9_.-]+", "_", project) + ".json")


def load_corrections(project, root=None):
    p = corrections_path(project, root)
    if not os.path.isfile(p): return []
    return json.load(open(p)).get("corrections", [])


def add_correction(project, rid, symptom, params=None, ops=None, evidence=None, applies_to=None, note="", soft=False, root=None):
    """store a correction learned on `project`. Later compiles for that project apply it automatically; another project borrows it by id."""
    if not params and not ops: raise RecipeError("a correction needs params or ops", "give the parameter patch or per-op-id patch that fixed the problem")
    os.makedirs(os.path.join(root or ROOT, "corrections"), exist_ok=True)
    cur = load_corrections(project, root)
    existing = {c["id"] for c in cur}
    i = 1
    while f"c{i:03d}" in existing: i += 1
    rec = {"id": f"c{i:03d}", "project": project, "recipe": rid, "symptom": symptom, "params": params or {}, "ops": ops or {}, "evidence": evidence or [], "applies_to": applies_to, "note": note, "soft": bool(soft), "created": _now()}
    cur.append(rec)
    with open(corrections_path(project, root), "w") as f: json.dump({"project": project, "corrections": cur}, f, indent=1); f.write("\n")
    return rec


# ------------------------------------------------------------------------------------- validation
REQUIRED = {"id": str, "version": str, "domain": str, "title": str, "params": dict, "stages": list, "views": list, "lights": list, "depends": dict, "assumptions": list, "failures": list, "knowledge": dict, "changelog": list, "evaluation": dict}
DOMAINS = ("heads", "expressions", "hands", "bodies", "hair", "clothing", "props", "environments")


def validate(r, root=None, check_paths=True):
    """completeness of a recipe body; returns problems (empty = valid)"""
    P = []
    def bad(code, detail): P.append({"code": code, "where": r.get("id", "?"), "detail": detail})
    for k, t in REQUIRED.items():
        if k not in r: bad("RECIPE_INCOMPLETE", f"missing {k}")
        elif not isinstance(r[k], t) or (t in (list, dict) and not r[k]): bad("RECIPE_INCOMPLETE", f"{k} must be a non-empty {t.__name__}")
    if P: return P
    if r["domain"] not in DOMAINS: bad("RECIPE_DOMAIN", f"domain {r['domain']} not one of {DOMAINS}")
    if not re.fullmatch(r"\d+\.\d+\.\d+", r["version"]): bad("RECIPE_VERSION", f"version {r['version']} is not x.y.z")
    if r["id"].split(".")[0] != r["domain"]: bad("RECIPE_DOMAIN", f"id {r['id']} should start with its domain {r['domain']}")
    if "status" in r: bad("RECIPE_STATUS_IN_BODY", "status lives in status.json, never in the recipe body")
    if len(r["stages"]) < 2: bad("RECIPE_STAGES", "a recipe needs at least two intermediate stages")
    for s in r["stages"]:
        if not s.get("id") or "ops" not in s or not s.get("title") or not s.get("check"): bad("RECIPE_STAGES", f"stage {s.get('id')} needs id, title, ops and check (what to look for)")
    if len(r["views"]) < 2: bad("RECIPE_VIEWS", "needs at least two views")
    if len(r["lights"]) < 2: bad("RECIPE_LIGHTS", "needs at least two lighting conditions")
    for name, p in r["params"].items():
        if p.get("source") not in SOURCES: bad("RECIPE_PROVENANCE", f"param {name} needs source in {SOURCES}")
        if p.get("type", "number") in ("number", "int") and ("min" not in p or "max" not in p): bad("RECIPE_RANGE", f"numeric param {name} needs a min and max known-good range")
    d = r["depends"]
    if not d.get("ops") or "templates" not in d or "recipes" not in d: bad("RECIPE_DEPENDS", "depends needs ops (non-empty), templates, recipes")
    for pl in ("failures",):
        for f in r[pl]:
            for k in ("id", "what", "cause", "correction"):
                if not f.get(k): bad("RECIPE_FAILURE", f"failure {f.get('id')} needs {k}")
            if not f.get("evidence"): bad("RECIPE_FAILURE", f"failure {f.get('id')} needs evidence (benchmark case or file)")
            if f.get("reproducible") is False:
                if not f.get("note"): bad("RECIPE_FAILURE", f"failure {f.get('id')} marked not reproducible needs a note saying why")
            elif "bad" not in f or "good" not in f: bad("RECIPE_FAILURE", f"failure {f.get('id')} needs a paired bad and good parameter set, or reproducible false with a note")
            if check_paths:
                for ev in f.get("evidence", []):
                    pth = os.path.join(EASEL, ev) if not ev.startswith("/") else ev
                    if not os.path.exists(pth): bad("RECIPE_FAILURE", f"failure {f.get('id')} evidence missing: {ev}")
    k = r["knowledge"]
    for sec in ("facts", "estimates", "choices"):
        if sec not in k: bad("RECIPE_KNOWLEDGE", f"knowledge.{sec} is missing (use [] only when there truly are none)")
    for row in k.get("facts", []):
        if not row.get("source"): bad("RECIPE_PROVENANCE", f"fact without a source: {row.get('text', '')[:60]}")
    for row in k.get("estimates", []):
        if not row.get("basis"): bad("RECIPE_PROVENANCE", f"estimate without a stated basis: {row.get('text', '')[:60]}")
    for row in k.get("choices", []):
        if not row.get("why"): bad("RECIPE_PROVENANCE", f"artistic choice without a reason: {row.get('text', '')[:60]}")
    ev = r["evaluation"]
    if not ev.get("built_from"): bad("RECIPE_EVALUATION", "evaluation.built_from must list the inputs the recipe was tuned on")
    held = ev.get("held_out", [])
    if len(held) < 3: bad("RECIPE_EVALUATION", "evaluation.held_out needs at least three inputs outside built_from")
    bf = {json.dumps(b.get("params", b), sort_keys=True) for b in ev.get("built_from", [])}
    for c in held:
        if json.dumps(c.get("params", {}), sort_keys=True) in bf: bad("RECIPE_EVALUATION", f"held-out case {c.get('name')} is one of the inputs the recipe was built from")
        if not c.get("name"): bad("RECIPE_EVALUATION", "held-out case without a name")
    return P


# ------------------------------------------------------------------------------------- evaluation and promotion
def _case_compiled(r, case, root=None):
    return compile_recipe(r, case.get("params", {}), view=case.get("view"), light=case.get("light"), project=case.get("project"), root=root)


def evaluate(rid, version=None, root=None, out_dir=None, cases=None, gate_fn=None):
    """run the recipe's held-out inputs: compile, render, run its gates. Records an evaluation for this exact recipe body. Looking at the PNGs is a separate, required step (`assess`)."""
    import gates as G
    r = load(rid, version, root); v = r["version"]; s = load_status(rid, root); rec = vrec(s, v)
    out_dir = out_dir or os.path.join(root or ROOT, rid, "eval", v)
    os.makedirs(out_dir, exist_ok=True)
    results = []
    all_cases = cases if cases is not None else r["evaluation"]["held_out"]
    for c in all_cases:
        comp = _case_compiled(r, c, root)
        paths, doc, st = render(comp, out_dir, name=c["name"], max_side=720, keep_doc=True)
        gr = []
        for g in r["evaluation"].get("gates", []) + c.get("gates", []): gr.append(G.run_gate(g, doc, st, r, comp))
        res = {"case": c["name"], "png": os.path.relpath(paths["full"], root or ROOT), "sha": comp["sha"], "warnings": comp["warnings"], "gates": gr}
        res["auto"] = "FAIL" if any(x["status"] == "FAIL" for x in gr) else ("WARN" if any(x["status"] == "WARN" for x in gr) else "PASS")
        results.append(res)
    ev = {"when": _now(), "body": body_hash(r), "cases": results, "auto": "FAIL" if any(x["auto"] == "FAIL" for x in results) else "PASS"}
    rec["evaluations"].append(ev); save_status(s, root)
    return ev


VISUAL_KEYS = ("construction", "readability", "appeal", "finish")


def assess(rid, version, findings, root=None):
    """record what was actually seen for the held-out outputs. findings: {cases: {name: {construction|readability|appeal|finish: {judgement, evidence}, full_res_read: true, closeups: [...]}}, verdict: pass|fail, note}.
    Numeric scores are rejected on purpose (benchmark policy): judgements are words with evidence."""
    r = load(rid, version, root); v = r["version"]; s = load_status(rid, root); rec = vrec(s, v)
    ev = rec["evaluations"]
    if not ev: raise RecipeError("nothing to assess yet: no evaluation on record", f"run.py evaluate {rid}")
    last = ev[-1]
    if last["body"] != body_hash(r): raise RecipeError("the recipe changed since the last evaluation", f"run.py evaluate {rid}")
    if findings.get("verdict") not in ("pass", "fail"): raise RecipeError("findings.verdict must be pass or fail", "")
    cases = findings.get("cases") or {}
    for name, c in cases.items():
        if not c.get("full_res_read"): raise RecipeError(f"case {name}: full_res_read must be true; read the output at full size before assessing", "render at full size and Read it, then assess")
        if not c.get("closeups"): raise RecipeError(f"case {name}: name at least one close-up you read", "crop and zoom the output, Read it, and list what you looked at")
        for k in VISUAL_KEYS:
            if not isinstance(c.get(k), dict) or not c[k].get("judgement") or not c[k].get("evidence"): raise RecipeError(f"case {name}: {k} needs a judgement and evidence in words", f"no numeric scores: {VISUAL_KEYS}")
            if isinstance(c[k].get("judgement"), (int, float)): raise RecipeError("numeric scores are not allowed", "write a judgement in words")
    entry = {"when": _now(), "body": last["body"], "by": findings.get("by", "agent"), "verdict": findings["verdict"], "note": findings.get("note", ""), "cases": cases}
    rec["assessments"].append(entry); save_status(s, root)
    return entry


def promote(rid, to, version=None, root=None, reason=""):
    """experimental -> reviewed, only after evaluation, an honest visual assessment and regressions for this exact body. `approved` is refused: only Mitch grants it, by hand, in approvals.json."""
    if to == APPROVED: raise RecipeError("approved is reserved for Mitch; no agent or tool may assign it", "ask Mitch; he records it himself in recipes/approvals.json")
    if to not in STATUSES: raise RecipeError(f"unknown status {to}", f"one of {STATUSES}")
    r = load(rid, version, root); v = r["version"]; s = load_status(rid, root); rec = vrec(s, v); body = body_hash(r)
    if to == "reviewed":
        probs = validate(r, root)
        if probs: raise RecipeError(f"recipe is not valid: {probs[0]['detail']}", "fix the recipe")
        evs = [e for e in rec["evaluations"] if e["body"] == body]
        if not evs: raise RecipeError("promotion requires an evaluation of this exact recipe body", f"run.py evaluate {rid}")
        if evs[-1]["auto"] == "FAIL": raise RecipeError("promotion refused: the evaluation has failing gates", f"fix them: run.py show {rid}")
        names = {c["case"] for c in evs[-1]["cases"]}
        ass = [a for a in rec["assessments"] if a["body"] == body and a["verdict"] == "pass" and names <= set(a.get("cases", {}))]
        if not ass: raise RecipeError("promotion requires a visual assessment that passed, covering every held-out case", f"read the outputs at full size and close up, then run.py assess {rid} --findings F.json")
        regs = [x for x in rec["regressions"] if x.get("body") == body]
        if not regs: raise RecipeError("promotion requires recorded regression examples", f"run.py regress {rid} --write")
    rec["status"] = to
    rec["history"].append({"when": _now(), "to": to, "body": body, "reason": reason})
    save_status(s, root)
    return rec


# ------------------------------------------------------------------------------------- failure examples paired with corrections
def _pair_params(r, f, which):
    p = dict(f.get(which) or {})
    return p


def write_failure_pairs(rid, version=None, root=None):
    """render every reproducible failure's bad and good versions, store them as <id>/failures/<fid>_{bad,good}.png with the detector verdict in status.json. Returns the rows."""
    from PIL import Image
    r = load(rid, version, root); v = r["version"]; s = load_status(rid, root); rec = vrec(s, v); rows = []
    d = os.path.join(root or ROOT, rid, "failures"); os.makedirs(d, exist_ok=True)
    for f in r["failures"]:
        if f.get("reproducible") is False:
            rows.append({"id": f["id"], "confirmed": None, "reproducible": False, "note": f.get("note", "")}); continue
        td = tempfile.mkdtemp(prefix="pair_", dir="/private/tmp/claude-501" if os.path.isdir("/private/tmp/claude-501") else None)
        res = check_failure_pair(r, f, root, keep=td)
        for which in ("bad", "good"):
            im = Image.open(res[which]["png"]); im.thumbnail((640, 640), Image.LANCZOS); im.save(os.path.join(d, f"{f['id']}_{which}.png"))
        shutil.rmtree(td, ignore_errors=True)
        rows.append({"id": f["id"], "confirmed": res["confirmed"], "bad": res["bad"]["gate"], "good": res["good"]["gate"], "note": f.get("note", "")})
    rec["failure_pairs"] = rows; save_status(s, root)
    return rows


def check_failure_pair(r, f, root=None, keep=None):
    """render a failure's bad and good parameter sets and run its detector on both. Returns {id, bad, good, confirmed}.
    confirmed: True = the detector finds the defect on bad and not on good; False = it does not separate them; None = no automatic detector (judged by looking, the note says so)."""
    import gates as G
    out = {"id": f["id"], "bad": None, "good": None, "detector": f.get("detector"), "note": f.get("note", "")}
    d = keep or tempfile.mkdtemp(prefix="pair_", dir="/private/tmp/claude-501" if os.path.isdir("/private/tmp/claude-501") else None)
    if f.get("reproducible") is False: return dict(out, confirmed=None, reproducible=False)
    try:
        for which in ("bad", "good"):
            comp = compile_recipe(r, _pair_params(r, f, which), root=root)
            paths, doc, st = render(comp, d, name=f"{f['id']}_{which}", keep_doc=True)
            g = G.run_gate(f["detector"], doc, st, r, comp) if f.get("detector") else None
            out[which] = {"png": paths["full"], "gate": g, "sha": comp["sha"]}
        if f.get("detector") is None: out["confirmed"] = None
        else:
            b, gd = out["bad"]["gate"]["status"], out["good"]["gate"]["status"]
            out["confirmed"] = b in ("FAIL", "WARN") and gd == "PASS"
    finally:
        if keep is None: shutil.rmtree(d, ignore_errors=True)
    return out


# ------------------------------------------------------------------------------------- regressions and version bumps
REG_MAX = 480


def regress(rid, version=None, write=False, root=None, render_pixels=True):
    """regression examples: recorded compile hashes and small renders for this version. Without write, compares against the record: a compile hash that moved or a render that drifted is reported."""
    r = load(rid, version, root); v = r["version"]; s = load_status(rid, root); rec = vrec(s, v); body = body_hash(r)
    out = os.path.join(root or ROOT, rid, "regress", v); problems = []; rows = []
    os.makedirs(out, exist_ok=True)
    regs = r.get("regressions") or [{"name": "default", "params": {}}]
    stored = {x["name"]: x for x in rec["regressions"]}
    td = tempfile.mkdtemp(prefix="regress_", dir="/private/tmp/claude-501" if os.path.isdir("/private/tmp/claude-501") else None)
    try:
        for c in regs:
            comp = _case_compiled(r, c, root)
            row = {"name": c["name"], "params": c.get("params", {}), "sha": comp["sha"], "body": body}
            if write or render_pixels:
                paths, _, _ = render(comp, td, name=c["name"], max_side=REG_MAX)
                png = paths["full"]
                if write:
                    shutil.copy(png, os.path.join(out, c["name"] + ".png")); row["png"] = f"regress/{v}/{c['name']}.png"
                else:
                    ref = os.path.join(out, c["name"] + ".png")
                    if not os.path.isfile(ref): problems.append({"code": "REGRESSION_MISSING", "where": c["name"], "detail": "no stored regression image"})
                    else:
                        import numpy as np
                        from PIL import Image
                        a = np.asarray(Image.open(ref).convert("RGB"), float); b = np.asarray(Image.open(png).convert("RGB"), float)
                        d = float(np.mean(np.abs(a - b))) if a.shape == b.shape else 999.0
                        row["pixel_diff"] = round(d, 3)
                        if d > 1.0: problems.append({"code": "REGRESSION_DRIFT", "where": c["name"], "detail": f"render differs by {d:.2f} mean levels from the stored image: engine or recipe changed", "fix": "if the change is intended, bump the version and re-record"})
            if not write:
                st = stored.get(c["name"])
                if not st: problems.append({"code": "REGRESSION_MISSING", "where": c["name"], "detail": "no stored compile hash"})
                elif st["sha"] != comp["sha"]: problems.append({"code": "REGRESSION_COMPILE", "where": c["name"], "detail": f"compiled ops changed ({st['sha']} -> {comp['sha']}) for a frozen version", "fix": "recipe versions are frozen; bump the version"})
            rows.append(row)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    if write:
        rec["regressions"] = rows; save_status(s, root)
    return {"recipe": rid, "version": v, "rows": rows, "problems": problems, "result": "FAIL" if problems else "PASS"}


def bump(rid, level="minor", note="", root=None):
    """copy the latest version to a new one (patch|minor|major), keeping the old file and its regressions. New status starts experimental."""
    if level not in ("patch", "minor", "major"): raise RecipeError("level is patch, minor or major", "")
    r = load(rid, None, root); a, b, c = _vkey(r["version"])
    nv = {"major": (a + 1, 0, 0), "minor": (a, b + 1, 0), "patch": (a, b, c + 1)}[level]
    nv = ".".join(map(str, nv))
    new = {k: v for k, v in r.items() if k != "_path"}; new["version"] = nv; new["changelog"] = list(r["changelog"]) + [{"version": nv, "when": _now()[:10], "note": note or f"{level} bump"}]
    p = path_of(rid, nv, root)
    with open(p, "w") as f: json.dump(new, f, indent=1); f.write("\n")
    s = load_status(rid, root); vrec(s, nv)["history"].append({"when": _now(), "to": "experimental", "reason": f"bumped from {r['version']}: {note}"}); save_status(s, root)
    return nv
