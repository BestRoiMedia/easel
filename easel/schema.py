#!/usr/bin/env python3
"""schema: capability discovery and typed op schemas (spec section 38, phase 24).

The index is GENERATED: op names come from ops.HANDLERS, their documentation from the OP_DOC texts (falling back to the handler's
docstring), their parameters from both the documentation and a static read of the handler source (following helper calls), the check
codes from the problem constructors in the source, the commands from easel.py's argparse tree. Nothing lists an op by hand except the
examples, and tests/test_schema.py fails when an op, gesture, view or command has no example or no documentation. The result is cached
by the size and mtime of every source file, so a changed handler rebuilds it on the next call.

  find(query)                searchable descriptions of every op, recipe, check, command, gesture and view
  schema_for(op)             typed schema (JSON Schema shape, with the evidence for each parameter)
  validate_ops(ops)          before anything is logged: FAIL only on what cannot work (unknown op, missing required key, a value float() cannot read);
                             WARN on a misspelt or unknown key, wrong type, value outside a documented set. Replay never calls this, so old logs still load
  recipe hints               WARN (RAW_POLY_BYPASSES_RECIPE) when a raw polygon is named for something a recipe draws and is not tied to the model
  explain_failure            a failure tied to the op, entity and parameter, with that op's documentation and an example
  compact(result, limit)     keeps a tool result under a size; the full result goes to a file
  write_repro / run_repro    an unexpected failure becomes a replayable file
  semantic(st, what, entity) landmarks, bounds, materials, attachments
  run_example(name)          every example really runs, on a throwaway document

Parameter evidence is a static read, so it is a lower bound where a handler forwards the op somewhere it cannot follow (`open` in the schema):
an open op only warns on near-misses of a known key.
"""
import ast, copy, difflib, glob, hashlib, json, math, os, re, shutil, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
SCHEMA_VERSION = 1
DOC_LIMIT = 900            # characters of documentation returned with a failure (compact results, section 38)
WARN_CAP = 24              # most validation problems reported for one batch; the rest are counted
INTERNAL_PREFIX = "_"      # ops named _x are written by other ops, never by a caller

# ops documented nowhere: ops_fig.py gives construct_foot no docstring and OP_DOC no entry. Remove when the source gains one (the test reports a stale entry).
DOC_SUPPLEMENT = {
    "construct_foot": 'construct_foot {"name", "at": P, "angle": deg, "F": foot_length_units, "fill", "layer"}   foot template (the shoe and toe construction from templates/foot.json); anchors @foot.NAME.*',
}
# documentation sections whose ops are basic marks; every other section (a new one included) counts as recipes that construct a subject
PRIMITIVE_SECTIONS = ("SETUP", "DRAW", "PAINT", "COLOUR", "TIME", "SCENE", "NATIVE CURVES", "FILLS", "MARKS", "LIGHT")
SECTION_RE = re.compile(r"^([A-Z][A-Z /&]+?)(\s*\(.*\))?\s*$")
VIEW_HELP = {
    "full": "the whole drawing", "crop": "a region at higher magnification (--crop x,y,w,h)", "value": "greyscale values", "silhouette": "the solid outline, and at game size",
    "flip": "mirrored, for fresh eyes", "squint": "blurred large shapes", "weights": "line weights as a heat map", "palette": "colours used, and any off-palette pixels",
    "focal": "where the eye goes", "diff": "what changed against a ref (--vs)", "onion": "animation onion skin", "layers": "every layer in its own panel", "sheet": "full, flipped, value groups, silhouette and squint in one image",
    "turnaround": "the figure re-posed front, back and side", "masses": "connected 3 and 5 value group masses", "rhythm": "major lines and their tangent extensions", "weight": "visual weight and its centre",
    "construction": "the construction guide layers, one panel per step", "composition": "thirds, phi grid, golden spiral and silver aids",
    "inspect": "the full inspection package", "crops": "semantic close-ups of face, hands, contacts and suspects", "ids": "item ids overlaid on the drawing", "actual": "actual size and thumbnails",
    "contour": "line art only", "fill": "fills only", "lighting": "lighting passes only", "alpha": "transparent edges on several backgrounds", "change": "before and after with a change mask", "why": "which op made this pixel", "cross": "cross-sections of the forms",
}
# what a raw polygon named for this subject should have been drawn with. A hand table of nouns; the test checks that every target is a live op.
SUBJECT_RECIPES = {
    "hair fringe bang lock ponytail braid": ("hair", "head"), "face eye iris nose mouth lip brow eyebrow ear": ("head", "portrait", "face"), "head skull": ("head", "construct_head"),
    "hand finger thumb palm fist knuckle": ("hand", "fist", "construct_hand"), "foot toe shoe boot heel": ("foot3d", "foot", "construct_foot"), "arm forearm bicep leg thigh shin calf limb torso shoulder chest": ("body", "limb", "torso"),
    "dress shirt blouse tunic skirt sleeve neckline collar cuff bodice coat robe trouser pant cuirass corset garment hem": ("garment",), "fold pleat crease": ("folds",),
    "sword axe blade dagger spear staff poker hilt": ("weapon", "prop3d", "construct_prop"), "armor armour pauldron breastplate": ("armor_plate",), "tree trunk branch foliage canopy": ("tree3d", "scatter3d"), "rock boulder": ("rock3d",),
    "cloud": ("cloud3d",), "sky": ("sky3d",), "water lake river sea pond": ("water3d",), "grass fern bush reed": ("plant3d",), "house building facade roof": ("building3d", "site3d"), "wall room floor": ("room3d",),
    "table chair stool chest cabinet lantern mug vase": ("prop3d",), "flame fire": ("construct_effect",), "ghost spirit": ("ghost",), "fog mist": ("fog",), "hill mountain terrain ground": ("terrain3d",), "path road trail": ("path3d",),
}
STOP = set("how do does did i a an the which what who can could should would to of for with is are in on at my me we it its this that be by from draw drawing draws drawn make makes made makes want need get use using op ops easel tool way please show give".split())
SYN = {"change": ["update", "edit"], "modify": ["update", "edit"], "adjust": ["update", "edit"], "tweak": ["update", "edit"], "fix": ["update", "edit", "mark_fix", "correct"], "move": ["update", "transform"], "edit": ["update"],
       "erase": ["delete", "trim"], "remove": ["delete"], "colour": ["color", "recolor", "palette"], "color": ["colour", "recolor", "palette"], "gray": ["value"], "grey": ["value"], "shadow": ["shade", "cast"], "lighting": ["light"],
       "outfit": ["garment"], "clothes": ["garment"], "clothing": ["garment"], "cloth": ["garment"], "shirt": ["garment"], "picture": ["look", "full"], "see": ["look"], "view": ["look"], "judge": ["critique", "check"], "grade": ["check", "critique"],
       "save": ["export"], "file": ["export"], "svg": ["export"], "png": ["export"], "psd": ["export"], "typo": ["validate"], "spelling": ["validate"], "misspell": ["validate"], "bug": ["repro"], "reproduce": ["repro"], "hair": ["hair"]}
KIND_WORDS = {"view": ("view", "look", "see"), "check": ("check", "grade", "lint", "error"), "command": ("command", "cli", "export", "save"), "gesture": ("gesture", "stroke", "line")}
EDIT_WORDS = {"change", "modify", "adjust", "tweak", "fix", "move", "edit", "update", "alter", "resize", "shift", "lower", "raise", "widen", "narrow"}


# ===================================================================== reading the source
def _sources():
    fs = glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "handlers", "*.py")) + glob.glob(os.path.join(HERE, "checks", "*.py"))
    return sorted(f for f in fs if not os.path.basename(f).startswith("."))


def fingerprint():
    h = hashlib.sha1(str(SCHEMA_VERSION).encode())
    for f in _sources():
        try: s = os.stat(f); h.update(f"{os.path.relpath(f, HERE)}:{s.st_size}:{s.st_mtime_ns}\n".encode())
        except OSError: pass
    return h.hexdigest()[:16]


class Source:
    """parsed modules of the easel folder, resolving a name used in one module to the function it means"""
    def __init__(self):
        self.mods = {}

    def module(self, path):
        m = self.mods.get(path)
        if m is not None: return m or None
        try:
            text = open(path, encoding="utf-8").read(); tree = ast.parse(text)
        except (OSError, SyntaxError, ValueError):
            self.mods[path] = False; return None
        funcs, consts, imports = {}, {}, {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names: imports[a.asname or a.name.split(".")[0]] = ("mod", a.name)
            elif isinstance(n, ast.ImportFrom) and n.module:
                for a in n.names: imports[a.asname or a.name] = ("from", n.module, a.name)
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)): funcs[n.name] = n
            elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                try: v = ast.literal_eval(n.value)
                except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError): continue
                if isinstance(v, (tuple, list)) and all(isinstance(x, str) for x in v): consts[n.targets[0].id] = list(v)
        m = {"path": path, "tree": tree, "funcs": funcs, "consts": consts, "imports": imports, "text": text}
        self.mods[path] = m
        return m

    def local(self, modname):
        p = os.path.join(HERE, modname + ".py")
        return self.module(p) if os.path.exists(p) else None

    def resolve_call(self, mod, func):
        """-> (module, FunctionDef, offset) for a call target, or None when it leaves the easel folder or is dynamic"""
        if isinstance(func, ast.Name):
            n = func.id
            if n in mod["funcs"]: return mod, mod["funcs"][n]
            imp = mod["imports"].get(n)
            if imp and imp[0] == "from":
                m2 = self.local(imp[1])
                if m2 and imp[2] in m2["funcs"]: return m2, m2["funcs"][imp[2]]
            return None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            imp = mod["imports"].get(func.value.id)
            if imp and imp[0] == "mod":
                m2 = self.local(imp[1])
                if m2 and func.attr in m2["funcs"]: return m2, m2["funcs"][func.attr]
        return None


NUM_FN = ("float", "int", "round", "abs")
TYPE_OF = {"float": "number", "int": "number", "str": "string", "bool": "boolean", "list": "array", "tuple": "array", "dict": "object"}


def _py_type(v):
    if isinstance(v, bool): return "boolean"
    if isinstance(v, (int, float)): return "number"
    if isinstance(v, str): return "string"
    if isinstance(v, (list, tuple)): return "array"
    if isinstance(v, dict): return "object"
    return "null" if v is None else None


class Reads:
    """what one handler does with its op, gathered by following the op through the handler and its helpers"""
    def __init__(self): self.keys = {}; self.open = False; self.written = set()

    def key(self, path, name):
        d = self.keys
        for p in path: d = d.setdefault(p, {"types": set(), "values": set(), "sub": {}})["sub"]
        return d.setdefault(name, {"types": set(), "values": set(), "sub": {}})


class Scan:
    def __init__(self, src, reads): self.src = src; self.reads = reads; self.seen = set(); self.budget = 60000

    def function(self, mod, fn, param, path, depth, top):
        k = (mod["path"], fn.lineno, param, path)
        if k in self.seen or depth > 6: return
        self.seen.add(k)
        self.block(mod, fn.body, {param: path}, {}, depth, True if top else False)

    # expression helpers -------------------------------------------------
    def path_of(self, e, al):
        """the op path an expression is an alias of, or None"""
        if isinstance(e, ast.Name): return al.get(e.id)
        if isinstance(e, ast.Call):
            f = e.func
            if isinstance(f, ast.Name) and f.id in ("dict", "merge", "deepcopy") or isinstance(f, ast.Attribute) and f.attr in ("deepcopy", "merge"):
                for a in [kw.value for kw in e.keywords if kw.arg is None] + list(reversed(e.args)):
                    p = self.path_of(a, al)
                    if p is not None: return p
            if isinstance(f, ast.Attribute) and f.attr == "copy": return self.path_of(f.value, al)
            r = self.key_read(e, al)
            if r and len(r[0]) < 1: return r[0] + (r[1],)
        if isinstance(e, ast.DictComp) and len(e.generators) == 1 and self.iterates_op(e.generators[0].iter, al): return ()
        if isinstance(e, ast.Dict) and None in e.keys:
            for k, v in zip(e.keys, e.values):
                if k is None:
                    p = self.path_of(v, al)
                    if p is not None: return p
        if isinstance(e, ast.BoolOp):
            for v in e.values:
                p = self.path_of(v, al)
                if p is not None: return p
        if isinstance(e, ast.IfExp):
            return self.path_of(e.body, al) or self.path_of(e.orelse, al)
        if isinstance(e, ast.Subscript):
            r = self.key_read(e, al)
            if r and len(r[0]) < 1: return r[0] + (r[1],)
        return None

    def key_read(self, e, al):
        """(path, key, default) when e reads one key of the op"""
        if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Constant) and isinstance(e.slice.value, str):
            p = self.path_of(e.value, al)
            if p is not None: return p, e.slice.value, None
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in ("get", "pop", "setdefault") and e.args and isinstance(e.args[0], ast.Constant) and isinstance(e.args[0].value, str):
            p = self.path_of(e.func.value, al)
            if p is not None: return p, e.args[0].value, (e.args[1] if len(e.args) > 1 else None)
        return None

    def note_type(self, rec, node):
        try: v = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
            return
        t = _py_type(v)
        if t and t != "null": rec["types"].add(t)

    def block(self, mod, body, al, loops, depth, uncond):
        al = dict(al); loops = dict(loops)
        for s in body:
            self.stmt(mod, s, al, loops, depth, uncond)
            if isinstance(s, (ast.Return, ast.Raise)): uncond = False
            if isinstance(s, ast.If) and any(isinstance(x, (ast.Return, ast.Raise)) for x in ast.walk(s)): uncond = False

    def stmt(self, mod, s, al, loops, depth, uncond):
        self.budget -= 1
        if self.budget < 0: return
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner = {k: v for k, v in al.items() if k not in {a.arg for a in s.args.args}}
            self.block(mod, s.body, inner, loops, depth, False); return
        if isinstance(s, ast.Assign):
            self.expr(mod, s.value, al, loops, depth, uncond)
            p = self.path_of(s.value, al)
            for t in s.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str) and self.path_of(t.value, al) == ():
                    self.reads.written.add(t.slice.value); continue
                if isinstance(t, ast.Name):
                    if p is not None: al[t.id] = p
                    elif t.id in al: del al[t.id]
                else: self.expr(mod, t, al, loops, depth, uncond)
            return
        if isinstance(s, (ast.For, ast.AsyncFor)):
            self.expr(mod, s.iter, al, loops, depth, uncond)
            names = self.const_list(mod, s.iter)
            l2 = dict(loops)
            if names and isinstance(s.target, ast.Name): l2[s.target.id] = names
            if self.path_of(s.iter, al) == () or self.iterates_op(s.iter, al): self.reads.open = True
            self.block(mod, s.body, al, l2, depth, False); self.block(mod, s.orelse, al, l2, depth, False); return
        if isinstance(s, (ast.If, ast.While)):
            self.expr(mod, s.test, al, loops, depth, uncond)
            self.block(mod, s.body, al, loops, depth, False); self.block(mod, s.orelse, al, loops, depth, False); return
        if isinstance(s, ast.Try):
            self.block(mod, s.body, al, loops, depth, False)
            for h in s.handlers: self.block(mod, h.body, al, loops, depth, False)
            self.block(mod, s.orelse, al, loops, depth, False); self.block(mod, s.finalbody, al, loops, depth, False); return
        if isinstance(s, (ast.With, ast.AsyncWith)):
            self.block(mod, s.body, al, loops, depth, uncond); return
        for c in ast.iter_child_nodes(s):
            if isinstance(c, ast.expr): self.expr(mod, c, al, loops, depth, uncond)
            elif isinstance(c, ast.stmt): self.stmt(mod, c, al, loops, depth, uncond)

    def iterates_op(self, e, al):
        return isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in ("items", "keys", "values") and self.path_of(e.func.value, al) == ()

    def const_list(self, mod, e):
        if isinstance(e, ast.Name) and e.id in mod["consts"]: return mod["consts"][e.id]
        try: v = ast.literal_eval(e)
        except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError): return None
        return list(v) if isinstance(v, (tuple, list)) and all(isinstance(x, str) for x in v) else None

    def expr(self, mod, e, al, loops, depth, uncond):
        self.budget -= 1
        if self.budget < 0 or e is None: return
        r = self.key_read(e, al)
        if r:
            path, key, dflt = r
            rec = self.reads.key(path, key)
            if isinstance(e, ast.Subscript):
                if uncond and depth == 0 and not path: rec["required"] = True
            elif dflt is not None: self.note_type(rec, dflt); self.expr(mod, dflt, al, loops, depth, False)
            if isinstance(e, ast.Call):
                self.expr(mod, e.func.value, al, loops, depth, uncond)
            return
        if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Name) and e.slice.id in loops and self.path_of(e.value, al) is not None:
            for k in loops[e.slice.id]: self.reads.key(self.path_of(e.value, al), k)
            return
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            if isinstance(e.left, ast.Constant) and isinstance(e.left.value, str) and isinstance(e.ops[0], (ast.In, ast.NotIn)):
                p = self.path_of(e.comparators[0], al)
                if p is not None: self.reads.key(p, e.left.value); return
            if isinstance(e.left, ast.Name) and e.left.id in loops and isinstance(e.ops[0], (ast.In, ast.NotIn)) and self.path_of(e.comparators[0], al) is not None:
                for k in loops[e.left.id]: self.reads.key(self.path_of(e.comparators[0], al), k)
                return
            rl = self.key_read(e.left, al)
            if rl:
                rec = self.reads.key(rl[0], rl[1]); self.note_values(rec, mod, e.comparators[0], e.ops[0])
                self.expr(mod, e.left, al, loops, depth, uncond); self.expr(mod, e.comparators[0], al, loops, depth, uncond); return
        if isinstance(e, ast.Call):
            self.call(mod, e, al, loops, depth, uncond); return
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            l2 = dict(loops)
            for g in e.generators:
                self.expr(mod, g.iter, al, l2, depth, False)
                if (self.iterates_op(g.iter, al) and not isinstance(e, ast.DictComp)) or self.path_of(g.iter, al) == (): self.reads.open = True
                names = self.const_list(mod, g.iter)
                if names and isinstance(g.target, ast.Name): l2[g.target.id] = names
                for c in g.ifs: self.expr(mod, c, al, l2, depth, False)
            for sub in ([e.key, e.value] if isinstance(e, ast.DictComp) else [e.elt]): self.expr(mod, sub, al, l2, depth, False)
            return
        if isinstance(e, ast.IfExp):
            self.expr(mod, e.test, al, loops, depth, uncond); self.expr(mod, e.body, al, loops, depth, False); self.expr(mod, e.orelse, al, loops, depth, False); return
        if isinstance(e, ast.BoolOp):
            self.expr(mod, e.values[0], al, loops, depth, uncond)
            for v in e.values[1:]: self.expr(mod, v, al, loops, depth, False)
            return
        if isinstance(e, ast.Dict) and None in e.keys and any(k is None and self.path_of(v, al) == () for k, v in zip(e.keys, e.values)):
            self.reads.open = True
        if isinstance(e, ast.Lambda):
            self.expr(mod, e.body, {k: v for k, v in al.items() if k not in {a.arg for a in e.args.args}}, loops, depth, False); return
        for c in ast.iter_child_nodes(e):
            if isinstance(c, ast.expr): self.expr(mod, c, al, loops, depth, uncond)

    def note_values(self, rec, mod, cmp, op):
        if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(cmp, ast.Constant) and isinstance(cmp.value, str): rec["values"].add(cmp.value); rec["types"].add("string")
        elif isinstance(op, (ast.In, ast.NotIn)):
            vs = self.const_list(mod, cmp)
            if vs: rec["values"].update(vs); rec["types"].add("string")

    def call(self, mod, e, al, loops, depth, uncond):
        f = e.func
        if isinstance(f, ast.Name) and f.id in TYPE_OF and e.args:
            a = e.args[0]; inner = a.values[0] if isinstance(a, ast.BoolOp) else a
            r = self.key_read(inner, al)
            if r:
                rec = self.reads.key(r[0], r[1]); rec["types"].add(TYPE_OF[f.id])
                if f.id in NUM_FN and uncond: rec["hard_num"] = True
                self.expr(mod, a, al, loops, depth, uncond); return
        if isinstance(f, ast.Attribute) and f.attr == "update" and e.args and self.path_of(e.args[0], al) is not None and isinstance(f.value, ast.Name):
            al[f.value.id] = self.path_of(e.args[0], al); return
        if isinstance(f, ast.Attribute): self.expr(mod, f.value, al, loops, depth, uncond)
        passed = []
        for i, a in enumerate(e.args):
            p = None if isinstance(a, ast.Starred) else self.path_of(a, al)
            if isinstance(a, ast.DictComp) and p == (): self.reads.open = True    # a filtered copy stored on the item: later ops read it, so it is not this handler's whole story
            if isinstance(a, ast.Starred): self.reads.open = self.reads.open or self.path_of(a.value, al) == ()
            if p is not None: passed.append((i, None, p))
            if not isinstance(a, ast.Starred): self.expr(mod, a, al, loops, depth, uncond)
        for kw in e.keywords:
            p = self.path_of(kw.value, al)
            if kw.arg is None and p == (): self.reads.open = True
            elif p is not None: passed.append((None, kw.arg, p))
            self.expr(mod, kw.value, al, loops, depth, uncond)
        if not passed: return
        passed_root = any(p == () for _, _, p in passed)
        target = self.src.resolve_call(mod, f)
        if target is None:
            if passed_root and os.environ.get("SCHEMA_DEBUG"): print("OPEN", mod["path"].split("/")[-1], e.lineno, ast.unparse(f)[:60], file=sys.stderr)
            if passed_root and not (isinstance(f, ast.Name) and f.id in ("isinstance", "len", "print", "bool", "repr", "hash", "BadOp", "str", "sorted", "dict", "list", "set")) and not (isinstance(f, ast.Attribute) and f.attr in ("append", "dumps", "extend", "add", "items", "keys", "values", "dump")):
                self.reads.open = True
            return
        m2, fn = target; names = [a.arg for a in fn.args.args]
        for i, kw, p in passed:
            param = kw if kw else (names[i] if i is not None and i < len(names) else None)
            if param: self.function(m2, fn, param, p, depth + 1, False)
            elif p == (): self.reads.open = True


# ===================================================================== reading the documentation
def _skip_balanced(t, i):
    pairs = {"[": "]", "{": "}"}; stack = [t[i]]; i += 1
    while i < len(t) and stack:
        c = t[i]
        if c == '"':
            j = t.find('"', i + 1); i = j if j > 0 else len(t)
        elif c in pairs: stack.append(c)
        elif stack and c == pairs[stack[-1]]: stack.pop()
        i += 1
    return i


UNITLESS = {"true": "boolean", "false": "boolean", "null": "null"}
SEMANTIC = {"units": "number", "unit": "number", "deg": "number", "degrees": "number", "metres": "number", "m": "number", "hu": "number", "heads": "number", "int": "number", "n": "number", "k": "number",
            "x": "number", "y": "number", "z": "number", "W": "number", "H": "number", "L": "number", "r": "number"}
POINTLIKE = ("P", "POINT", "POLYGON")


def doc_value(t, i):
    """parse the value after a `"key":` in the documentation -> (types, enum, enum_open, end)"""
    types = set(); enum = []; opened = False; n = len(t)
    for _ in range(24):
        while i < n and t[i] in " \n\t": i += 1
        if i >= n: break
        c = t[i]
        if c == '"':
            j = t.find('"', i + 1)
            if j < 0: break
            s = t[i + 1:j]; i = j + 1; types.add("string")
            if "<" in s or "..." in s or " " in s: opened = True
            parts = [p for p in s.split("|") if p]
            if len(parts) > 1: enum += parts
            else: opened = True; types.add("any")    # one quoted value is an example, not a closed set or a type
        elif c == "[": i = _skip_balanced(t, i); types.add("array")
        elif c == "{": i = _skip_balanced(t, i); types.add("object")
        else:
            m = re.match(r"-?\.?\d[\d.]*", t[i:])
            if m: i += m.end(); types.add("number")
            else:
                m = re.match(r"[A-Za-z_][A-Za-z_0-9.]*", t[i:])
                if not m: break
                w = m.group(0); i += m.end()
                if w in UNITLESS: types.add(UNITLESS[w])
                elif w in SEMANTIC: types.add(SEMANTIC[w])
                elif w in POINTLIKE: types.update(["array", "string", "object"])
                else: types.add("any")
        while i < n and t[i] in " \t": i += 1
        if i + 1 < n and t[i] == "." and t[i + 1] == ".":   # 0..1
            m = re.match(r"\.\.-?\d[\d.]*", t[i:])
            if m: i += m.end()
        if i < n and t[i] == "|": i += 1; continue
        break
    return types, enum, opened, i


def doc_params(text):
    """{key: {types, enum, enum_open}} for every key the documentation names"""
    out = {}
    for m in re.finditer(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:', text):
        key = m.group(1); types, enum, opened, _ = doc_value(text, m.end())
        d = out.setdefault(key, {"types": set(), "enum": [], "enum_open": False})
        if types == {"null"}: types = {"any"}
        if key == "layer" and "number" in types: types = (types - {"number"}) | {"string"}    # a bare L in the docs means a length everywhere except after "layer", which is a name
        d["types"] |= types; d["enum"] += [e for e in enum if e not in d["enum"]]; d["enum_open"] = d["enum_open"] or opened
    for m in re.finditer(r'[{,]\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*(?=[,}|])', text):
        out.setdefault(m.group(1), {"types": set(), "enum": [], "enum_open": True})
    return out


def parse_docs(text, names):
    """op name -> {section, doc}. A section heading is an all-caps line in column 0; an op starts on a line beginning with one space then its name,
    or after 2+ spaces or a `|` followed by `name {` (several short ops share a line). Repeated entries (hair under FIGURES and CONSTRUCTION) are appended."""
    spans = {}; section = None; current = None
    pat = re.compile(r'(?:\s{2,}|\|\s*)(' + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r')\s+(?=\{)')
    for line in text.splitlines():
        h = SECTION_RE.match(line)
        if h and len(h.group(1).strip()) >= 3 and line[:1] != " ":
            section = h.group(1).strip(); current = None; continue
        m = re.match(r"^ ([a-z_0-9]+)(\s|\{)", line)
        if m and m.group(1) in names:
            current = m.group(1)
            spans.setdefault(current, {"section": section, "doc": ""})
            spans[current]["doc"] += ("\n" if spans[current]["doc"] else "") + line.strip()
            rest = line[m.end(1):]
            for mm in pat.finditer(rest):
                n2 = mm.group(1)
                if n2 == current: continue
                piece = rest[mm.start(1):].split("   ")[0]
                spans.setdefault(n2, {"section": section, "doc": ""})
                spans[n2]["doc"] += ("\n" if spans[n2]["doc"] else "") + piece.strip()
            continue
        if current and line.strip():
            spans[current]["doc"] += "\n" + line.strip()
    return spans


def summary_of(doc):
    """a one-line description: the prose after the signature when there is any, else the signature"""
    flat = " ".join(doc.split())
    i = flat.find("{")
    if i >= 0 and i < 40:
        j = _skip_balanced(flat, i)
        tail = flat[j:].strip(" -|")
        if len(tail) >= 12: return tail[:200]
    return flat[:200]


# ===================================================================== building the index
def _handler_scan(src, name, fn):
    r = Reads()
    code = getattr(fn, "__code__", None)
    if code is None: r.open = True; return r
    mod = src.module(code.co_filename)
    if mod is None: r.open = True; return r
    node = next((n for n in ast.walk(mod["tree"]) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and code.co_firstlineno in (n.lineno, min((d.lineno for d in n.decorator_list), default=n.lineno))), None)
    if node is None or len(node.args.args) < 2: r.open = True; return r
    Scan(src, r).function(mod, node, node.args.args[1].arg, (), 0, True)
    return r


def _jsonable(rec):
    out = {"types": sorted(rec["types"])}
    if rec.get("required"): out["required"] = True
    if rec.get("hard_num"): out["hard_num"] = True
    if rec["values"]: out["values"] = sorted(rec["values"])
    if rec["sub"]: out["sub"] = {k: _jsonable(v) for k, v in rec["sub"].items()}
    return out


def _build_ops(src):
    import ops as OPS
    if not OPS._registered: OPS._register_fig()
    names = set(OPS.HANDLERS)
    text = OPS.op_docs()
    docs = parse_docs(text, names)
    out = {}
    for name in sorted(names):
        fn = OPS.HANDLERS[name]
        d = docs.get(name)
        doc_from = "OP_DOC"
        if d is None:
            ds = (getattr(fn, "__doc__", None) or "").strip()
            if ds: d = {"section": None, "doc": f'{name}: {ds}'}; doc_from = "handler docstring"
            elif name in DOC_SUPPLEMENT: d = {"section": None, "doc": DOC_SUPPLEMENT[name]}; doc_from = "schema.DOC_SUPPLEMENT"
            else: d = {"section": None, "doc": ""}; doc_from = None
        reads = _handler_scan(src, name, fn)
        dp = doc_params(d["doc"])
        params = {}
        for key, rec in reads.keys.items():
            params[key] = _jsonable(rec)
            if key in reads.written: params[key].pop("required", None)
        for key, dv in dp.items():
            p = params.setdefault(key, {"types": [], "doc_only": True})
            p["doc_types"] = sorted(dv["types"])
            if dv["enum"]: p["enum"] = dv["enum"]; p["enum_open"] = dv["enum_open"]
        section = d["section"]
        kind = "recipe" if section is not None and section not in PRIMITIVE_SECTIONS else "op"
        if section is None and doc_from != "OP_DOC": kind = "recipe" if name.startswith("construct_") else "op"
        out[name] = {"name": name, "kind": kind, "section": section, "doc": d["doc"], "doc_from": doc_from, "summary": summary_of(d["doc"]) if d["doc"] else "",
                     "module": os.path.basename(fn.__code__.co_filename) if hasattr(fn, "__code__") else "", "handler": getattr(fn, "__name__", ""), "params": params, "open": reads.open, "internal": name.startswith(INTERNAL_PREFIX)}
    return out


CHECK_MODULES = ("check", "check2")
MODULE_COMMAND = {"depend": "update", "refs": "refs", "export": "export", "inspection": "inspect", "critique": "critique", "correct": "correct", "package": "package", "explore": "explore", "brief": "brief", "artdirection": "artdirection"}


def _strpart(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, str): return n.value
    if isinstance(n, ast.JoinedStr): return "".join(_strpart(x) if isinstance(x, ast.Constant) else "{}" for x in n.values)
    return None


def _build_checks(src):
    """every problem code in the source, from P("CODE", where, detail, fix, ...) style calls and {"code": "CODE", ...} dicts, with its text"""
    out = {}
    def add(code, modname, detail, fix, severity):
        e = out.setdefault(code, {"name": code, "kind": "check", "module": modname, "detail": "", "fix": "", "severity": severity or "WARN"})
        if detail and len(detail) > len(e["detail"]): e["detail"] = detail
        if fix and len(fix) > len(e["fix"]): e["fix"] = fix
        if severity == "FAIL": e["severity"] = "FAIL"
    for f in _sources():
        base = os.path.basename(f)
        if base in ("selftest.py", "schema.py", "mcp_server.py", "mcp_smoke.py"): continue
        mod = src.module(f)
        if not mod: continue
        modname = os.path.splitext(base)[0]
        if "/checks/" in f.replace("\\", "/"): modname = "checks/" + modname
        for n in ast.walk(mod["tree"]):
            if isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", n.args[0].value):
                name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else ""
                if name not in ("P", "prob", "problem", "finding", "_detail_problem", "problem_of", "warn", "fail", "_p", "_prob", "PROB", "add_problem", "_problem"): continue
                strs = [_strpart(a) for a in n.args[1:]]
                sev = next((_strpart(a) for a in n.args[1:] if isinstance(a, ast.Constant) and a.value in ("FAIL", "WARN")), None)
                for kw in n.keywords:
                    if kw.arg in ("sev", "severity") and isinstance(kw.value, ast.Constant): sev = kw.value.value
                strs = [s for s in strs if s]
                add(n.args[0].value, modname, strs[1] if len(strs) > 1 else (strs[0] if strs else ""), strs[2] if len(strs) > 2 else "", sev)
            elif isinstance(n, ast.Dict):
                keys = {k.value: v for k, v in zip(n.keys, n.values) if isinstance(k, ast.Constant)}
                c = keys.get("code")
                if isinstance(c, ast.Constant) and isinstance(c.value, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", c.value):
                    sv = keys.get("severity")
                    add(c.value, modname, _strpart(keys["detail"]) or "" if "detail" in keys else "", _strpart(keys["fix"]) or "" if "fix" in keys else "", sv.value if isinstance(sv, ast.Constant) else None)
    for e in out.values():
        e["summary"] = (e["detail"] or e["fix"] or e["name"])[:200]
        e["command"] = "check" if e["module"].startswith("check") or e["module"] not in MODULE_COMMAND else MODULE_COMMAND[e["module"]]
    return out


def _build_gestures():
    import gestures as G
    doc = G.__doc__ or ""
    out = {}
    for m in re.finditer(r"^  ([a-z_]+)\s+\{(.*)$", doc, re.M):
        out[m.group(1)] = {"name": m.group(1), "kind": "gesture", "summary": " ".join(m.group(0).split())[:200], "doc": m.group(0).strip()}
    return out


def _item_spec_keys(src):
    """keys later code reads off a stored item's spec (light_source, architecture, form...): ops that store their fields on the item accept these"""
    keys = set()
    for f in _sources():
        m = src.module(f)
        if not m: continue
        t = m["text"]
        keys |= set(re.findall(r'\["spec"\]\.get\("(\w+)"', t)) | set(re.findall(r'\["spec"\]\["(\w+)"\]', t)) | set(re.findall(r'\.get\("spec", \{\}\)\.get\("(\w+)"', t))
        for tup in re.findall(r'for \w+ in \(([^)]*)\) if \w+\["spec"\]\.get\(\w+\)', t): keys |= set(re.findall(r'"(\w+)"', tup))
    return sorted(keys)


def _cache_path(fp): return os.path.join(HERE, "__pycache__", f"easel_capabilities_{fp}.json")


_INDEX = None


def index(rebuild=False):
    """the generated index (commands excepted: they come from easel.py's parser at the moment of asking)"""
    global _INDEX
    if _INDEX is not None and not rebuild: return _INDEX
    fp = fingerprint(); path = _cache_path(fp)
    if not rebuild and os.path.exists(path):
        try: _INDEX = json.load(open(path)); return _INDEX
        except (OSError, ValueError): pass
    src = Source()
    t0 = time.time()
    data = {"fingerprint": fp, "ops": _build_ops(src), "checks": _build_checks(src), "item_spec_keys": _item_spec_keys(src), "gestures": _build_gestures(), "views": {k: {"name": k, "kind": "view", "summary": v, "doc": v} for k, v in VIEW_HELP.items()}}
    data["build_seconds"] = round(time.time() - t0, 2)
    try:
        d = os.path.dirname(path); os.makedirs(d, exist_ok=True)
        for old in glob.glob(os.path.join(d, "easel_capabilities_*.json")):
            if old != path:
                try: os.remove(old)
                except OSError: pass
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f: json.dump(data, f, default=sorted)
        os.replace(tmp, path)
    except OSError:
        pass
    _INDEX = data
    return data


# ===================================================================== commands (the live argparse tree)
def commands(parser=None):
    import argparse
    if parser is None:
        import easel as EZ
        parser = EZ.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    helps = {c.dest: c.help or "" for c in sub._choices_actions}
    out = {}
    for name, p in sub.choices.items():
        args = []
        for a in p._actions:
            if isinstance(a, argparse._HelpAction): continue
            args.append({"name": a.dest, "flag": a.option_strings[0] if a.option_strings else None, "required": a.required or not a.option_strings, "type": getattr(a.type, "__name__", None), "choices": list(a.choices) if a.choices else None})
        out[name] = {"name": name, "kind": "command", "summary": helps.get(name, ""), "doc": helps.get(name, ""), "args": args}
    return out


# ===================================================================== search
def _stem(w):
    if len(w) > 4 and w.endswith("ies"): return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"): return w[:-3]
    if len(w) > 4 and w.endswith("ed"): return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"): return w[:-1]
    return w


def tokens(text, keep_stop=False):
    return [_stem(w) for w in re.findall(r"[a-z][a-z0-9]*", text.lower().replace("_", " ")) if keep_stop or w not in STOP]


def _entries(parser=None):
    idx = index()
    es = [e for e in idx["ops"].values() if not e["internal"]] + list(idx["checks"].values()) + list(idx["gestures"].values()) + list(idx["views"].values())
    es += list(commands(parser).values())
    return es


def _weights(e):
    """term -> weight for one entry: name highest, then parameters, summary, the rest of the documentation"""
    w = {}
    def add(ts, x):
        for t in ts: w[t] = w.get(t, 0) + x
    add(tokens(e["name"], keep_stop=True), 8.0)
    if e["kind"] in ("op", "recipe"):
        add(tokens(" ".join(e["params"].keys()), keep_stop=True), 3.0)
        for p in e["params"].values():
            for v in p.get("enum", []) or p.get("values", []) or []: add(tokens(str(v), keep_stop=True), 1.5)
    add(tokens(e.get("summary", "")), 2.0)
    add(tokens(e.get("doc", "") + " " + str(e.get("section") or "") + " " + e.get("detail", "") + " " + e.get("fix", "")), 0.6)
    return w


def _idf(entries):
    df = {}; ws = []
    for e in entries:
        w = _weights(e); ws.append(w)
        for t in w: df[t] = df.get(t, 0) + 1
    N = len(entries)
    return ws, {t: math.log(1 + N / d) for t, d in df.items()}


def _example_for(name, kind, e=None):
    """the runnable example of a capability, as data"""
    if kind in ("op", "recipe"):
        ex = EXAMPLES.get(name)
        if not ex: return None
        out = {"setup": ex["setup"], "ops": [ex["op"]]}
        if ex.get("update"): out["update"] = ex["update"]
        return out
    if kind == "gesture":
        ex = GESTURE_EXAMPLES.get(name)
        return {"setup": ex["setup"], "ops": [ex["op"]]} if ex else None
    if kind == "command":
        ex = COMMAND_EXAMPLES.get(name)
        return {"cmd": ex.get("cmd"), "skip_run": ex.get("skip")} if ex else None
    if kind == "check":
        return {"cmd": e["command"] + " {doc}" if e else "check {doc}"}
    if kind == "view":
        return {"cmd": "look {doc} " + name, "setup": "ball"}
    return None


def find(query, kind=None, n=5, parser=None):
    """answer a question in words: the best capabilities with their examples"""
    entries = _entries(parser)
    if kind:
        kinds = {"op": ("op", "recipe")}.get(kind, (kind,))
        entries = [e for e in entries if e["kind"] in kinds]
    ws, idf = _idf(entries)
    q = tokens(query)
    expanded = list(q)
    for t in q:
        for s in SYN.get(t, []):
            expanded.append(_stem(s))
    scored = []
    for e, w in zip(entries, ws):
        s = 0.0; why = []
        for t in set(expanded):
            if t in w:
                boost = 1.0 if t in q else 0.45
                s += boost * idf[t] * w[t] / (w[t] + 1.2)
                why.append(t)
        if s > 0:
            if e["kind"] in ("op", "recipe"): s *= 1.25     # ops are what the question usually wants
            if e["name"].lower() in set(q): s *= 2.5        # the question names this capability outright
            if KIND_WORDS.get(e["kind"]) and set(KIND_WORDS[e["kind"]]) & set(q): s *= 1.6     # "which view...", "what check..."
            scored.append((s, e, why))
    scored.sort(key=lambda x: (-x[0], x[1]["name"]))
    hits = scored[:n]
    edit = bool(set(_stem(t) for t in EDIT_WORDS) & set(q))
    results = []
    for s, e, why in hits:
        r = {"name": e["name"], "kind": e["kind"], "score": round(s, 3), "matched": sorted(why), "summary": e.get("summary", ""), "example": _example_for(e["name"], e["kind"], e), "run": f"easel.py example {e['name']} --run" if e["kind"] in ("op", "recipe", "gesture", "command") else None}
        if e["kind"] in ("op", "recipe"): r["params"] = sorted(e["params"])[:14]; r["section"] = e["section"]
        results.append(r)
    out = {"tool": "easel.find", "query": query, "terms": q, "results": results, "total_capabilities": len(entries), "problems": [], "next_actions": [f"easel.py schema {results[0]['name']}"] if results and results[0]["kind"] in ("op", "recipe") else []}
    if edit:
        top = next((r for r in results if r["kind"] == "recipe" and r["example"] and r["example"].get("update")), None) or next((r for r in results if r["kind"] in ("op", "recipe")), None)
        if top:
            how = EXAMPLES.get(top["name"], {}).get("update") or {"target": "ITEM_OR_OP_ID", "set": {"param": "value"}}
            out["how_to_change"] = {"command": f"easel.py update DOC {how['target']} '{json.dumps(how['set'])}'", "through": top["name"], "why": "update re-runs what depends on the changed op; add --dry-run to see the effect first", "op_form": dict(how, op="update")}
            if not any(r["name"] == "update" for r in results): results.append({"name": "update", "kind": "op", "summary": "the propagating edit", "example": _example_for("update", "op"), "run": "easel.py example update --run"})
    return out


# ===================================================================== typed schema
def schema_for(name):
    idx = index()
    e = idx["ops"].get(name)
    if e is None: return None
    props = {}; required = []
    for k, p in sorted(e["params"].items()):
        t = sorted(set(p.get("types", [])) | set(p.get("doc_types", [])))
        d = {"type": t if "any" not in t and t else "any"}
        if p.get("enum"): d["enum_doc"] = p["enum"]; d["enum_closed"] = not p.get("enum_open")
        if p.get("values"): d["values_code"] = p["values"]
        if p.get("required"): required.append(k)
        if p.get("hard_num"): d["numeric_conversion"] = True
        if p.get("sub"): d["properties"] = sorted(p["sub"])
        d["evidence"] = "doc" if p.get("doc_only") else ("code+doc" if p.get("doc_types") is not None else "code")
        props[k] = d
    try:
        import ops as OPS
        univ = sorted(set(OPS.ANNOTATION_KEYS) | {"op", "label", "overrides"})
    except Exception:
        univ = ["op", "label"]
    return {"name": name, "kind": e["kind"], "section": e["section"], "module": e["module"], "handler": e["handler"], "summary": e["summary"],
            "schema": {"type": "object", "properties": props, "required": required, "additionalProperties": bool(e["open"])}, "open": e["open"], "universal_keys": univ, "doc": e["doc"], "example": _example_for(name, e["kind"], e)}


# ===================================================================== validation
UNIVERSAL = ("op", "label", "overrides")


def _numeric(v):
    if isinstance(v, bool): return False
    if isinstance(v, (int, float)): return True
    if isinstance(v, str):
        try: float(v); return True
        except ValueError: return False
    return False


def _type_ok(v, t):
    if t == "any" or v is None: return True
    if t == "number": return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "string": return isinstance(v, str)
    if t == "boolean": return isinstance(v, bool)
    if t == "array": return isinstance(v, (list, tuple))
    if t == "object": return isinstance(v, dict)
    if t == "null": return v is None
    return True


def _close(word, options, cutoff=0.74):
    options = [o for o in options if not o.startswith("_")]
    hits = difflib.get_close_matches(word, options, n=2, cutoff=cutoff)
    if not hits:
        lw = word.lower().replace("_", "")
        hits = [o for o in options if o.lower().replace("_", "") == lw]
    return hits


def problem(code, where, param, detail, fix, sev, **kw):
    return {"code": code, "where": where, "param": param, "detail": detail, "fix": fix, "severity": sev, **kw}


def entity_of_op(op):
    for k in ("entity", "owner", "target", "id", "name", "figure", "layer"):
        v = op.get(k) if isinstance(op, dict) else None
        if isinstance(v, str): return v
    return None


def validate_op(op, i=0, idx=None):
    """-> problems for one op. Never touches a document."""
    idx = idx or index()
    where = f"op {i}"
    if not isinstance(op, dict) or "op" not in op:
        return [problem("BAD_OP_SHAPE", where, "op", 'an op is a JSON object with an "op" key', 'send {"op": NAME, ...}; `easel.py find "..."` looks one up', "FAIL")]
    name = op["op"]
    where = f"op {i}: {name}"
    e = idx["ops"].get(name)
    if e is None:
        near = _close(str(name), list(idx["ops"]))
        return [problem("UNKNOWN_OP", where, "op", f"no op named '{name}'", f"did you mean: {', '.join(near)}" if near else f"`easel.py find \"{name}\"` searches the vocabulary", "FAIL", suggestions=near, entity=entity_of_op(op))]
    probs = []
    params = e["params"]; ent = entity_of_op(op)
    try:
        import ops as OPS
        ann = tuple(OPS.ANNOTATION_KEYS)
    except Exception:
        ann = ()
    known = set(params) | set(ann) | set(UNIVERSAL) | set(idx.get("item_spec_keys", []))
    for k, p in params.items():
        if p.get("required") and k not in op:
            probs.append(problem("MISSING_PARAM", where, k, f"'{name}' needs '{k}' and this op has none", f"add \"{k}\" (see `easel.py schema {name}`)", "FAIL", entity=ent))
    for k, v in op.items():
        if k in known or k.startswith("_"): continue
        near = _close(k, [x for x in known if x not in UNIVERSAL], 0.8 if e["open"] else 0.74)
        if near:
            probs.append(problem("UNKNOWN_PARAM", f"{where}.{k}", k, f"'{name}' has no parameter '{k}'; it would be ignored", f"did you mean \"{near[0]}\"? `easel.py schema {name}` lists its parameters", "WARN", suggestions=near, entity=ent))
        elif not e["open"]:
            probs.append(problem("UNKNOWN_PARAM", f"{where}.{k}", k, f"'{name}' does not read '{k}'; it would be ignored", f"`easel.py schema {name}` lists its parameters", "WARN", entity=ent))
    for k, v in op.items():
        p = params.get(k)
        if p is None: continue
        if isinstance(v, str) and v.startswith("@"): continue
        types = set(p.get("types", [])) | set(p.get("doc_types", []))
        if p.get("hard_num") and not (isinstance(v, (int, float)) and not isinstance(v, bool)) and not _numeric(v) and v is not None and "string" not in p.get("doc_types", []) and not isinstance(v, (list, dict)):
            probs.append(problem("BAD_PARAM_TYPE", f"{where}.{k}", k, f"'{name}.{k}' must be a number, got {json.dumps(v)[:60]}", f"pass a number for \"{k}\"", "FAIL", entity=ent))
            continue
        if types and "any" not in types and not any(_type_ok(v, t) for t in types):
            probs.append(problem("PARAM_TYPE", f"{where}.{k}", k, f"'{name}.{k}' is usually {'/'.join(sorted(types))}, got {type(v).__name__}", f"check `easel.py schema {name}`", "WARN", entity=ent))
            continue
        en = p.get("enum")
        if en and isinstance(v, str) and not p.get("enum_open") and v not in en and v not in p.get("values", []) and f'"{v}"' not in e["doc"] and not re.search(r"\b" + re.escape(v) + r"\b", e["doc"]):
            near = _close(v, list(en))
            probs.append(problem("PARAM_VALUE", f"{where}.{k}", k, f"'{name}.{k}' = '{v}' is not one of {', '.join(en[:12])}", f"did you mean \"{near[0]}\"?" if near else f"one of: {', '.join(en[:12])}", "WARN", suggestions=near, entity=ent))
        sub = p.get("sub")
        if sub and isinstance(v, dict):
            for sk in v:
                if sk in sub or sk.startswith("_"): continue
                near = _close(sk, list(sub))
                if near and not re.search(r"\b" + re.escape(sk) + r"\b", e["doc"]):
                    probs.append(problem("UNKNOWN_PARAM", f"{where}.{k}.{sk}", f"{k}.{sk}", f"'{name}.{k}' has no key '{sk}'; it would be ignored", f"did you mean \"{near[0]}\"?", "WARN", suggestions=near, entity=ent))
    return probs


def validate_ops(ops, strict=False):
    """-> (problems, fatal). Problems are capped for size; fatal means nothing should be applied."""
    idx = index()
    probs = []
    for i, op in enumerate(ops):
        probs += validate_op(op, i, idx)
    probs += recipe_hints(ops)
    fatal = any(p["severity"] == "FAIL" for p in probs)
    if strict and probs:
        fatal = True
        probs = [dict(p, severity="FAIL") if p["severity"] == "WARN" else p for p in probs]
    if len(probs) > WARN_CAP:
        over = len(probs) - WARN_CAP
        keep = sorted(probs, key=lambda p: p["severity"] != "FAIL")[:WARN_CAP]
        keep.append(problem("VALIDATION_MORE", "ops", None, f"{over} more validation problems were not listed", "fix these and validate again", "WARN"))
        probs = keep
    return probs, fatal


# ===================================================================== recipes before raw polygons
def _subject_table():
    out = {}
    for words, recipes in SUBJECT_RECIPES.items():
        for w in words.split(): out[_stem(w)] = recipes
    return out


def _is_raw_poly(op):
    if op.get("op") != "shape": return False
    sh = op.get("shape")
    return isinstance(sh, dict) and sh.get("type") in ("poly", "polygon", "path") and len(sh.get("points", sh.get("subpaths", [])) or [1, 2, 3, 4]) >= 3


def recipe_hints(ops):
    """a raw polygon named for something a recipe constructs, and not tied to the semantic model (no entity, owner, depends or cause), is bypassing a
    safer construction. Warn, name the recipe. Only the op's own names are read, so an anonymous polygon is not caught."""
    table = _subject_table(); idx = index(); by = {}
    for i, op in enumerate(ops):
        if not isinstance(op, dict) or not _is_raw_poly(op): continue
        if any(op.get(k) for k in ("entity", "owner", "depends", "cause")): continue
        names = " ".join(str(op.get(k, "")) for k in ("id", "label", "role", "layer", "name"))
        for t in tokens(names):
            live = [r for r in table.get(t, ()) if r in idx["ops"]]
            if live:
                by.setdefault(live[0], {"subject": t, "live": live, "ids": [], "first": i, "op": op}); by[live[0]]["ids"].append(op.get("id") or op.get("label") or f"op {i}")
                break
    out = []
    for recipe, g in by.items():
        ex = EXAMPLES.get(recipe, {}).get("op")
        ids = g["ids"]
        out.append(problem("RAW_POLY_BYPASSES_RECIPE", f"op {g['first']}: shape {ids[0]}" + (f" and {len(ids) - 1} more" if len(ids) > 1 else ""), "shape", f"{len(ids)} raw polygon(s) named for a {g['subject']} ({', '.join(str(x) for x in ids[:6])}); {recipe} constructs that from the form",
                           f"use {' or '.join(g['live'])}, or keep them and tie each to the drawing with \"entity\"/\"owner\"/\"depends\", or state why with \"cause\"", "WARN", recipe=recipe, example=ex, entity=entity_of_op(g["op"]), items=ids[:40]))
    return out


# ===================================================================== failures
def doc_for(name, limit=DOC_LIMIT):
    e = index()["ops"].get(name)
    if not e: return None
    return e["doc"][:limit] + (" ..." if len(e["doc"]) > limit else "")


def attach_docs(prob, name):
    """a problem about op `name` carries that op's documentation and example (once, so results stay small)"""
    e = index()["ops"].get(name)
    if not e: return prob
    prob["doc"] = doc_for(name)
    ex = _example_for(name, e["kind"], e)
    if ex: prob["example"] = ex
    prob["schema_cmd"] = f"easel.py schema {name}"
    return prob


UNEXPECTED_RE = re.compile(r"^op '[^']*': (KeyError|TypeError|ValueError|IndexError|AttributeError)")


def param_from_message(op, msg):
    """which parameter a failure is about: a KeyError names it; otherwise the key whose value the message quotes"""
    m = re.search(r"KeyError: '([A-Za-z_0-9]+)'", msg)
    if m: return m.group(1)
    if not isinstance(op, dict): return None
    for k, v in op.items():
        if k == "op": continue
        if isinstance(v, str) and len(v) > 1 and (f"'{v}'" in msg or f'"{v}"' in msg): return k
    for k in op:
        if k != "op" and re.search(rf"\b{re.escape(k)}\b", msg): return k
    return None


def explain_failure(op, i, msg, fix, unexpected=False):
    """the problem object of a failed op: names op, entity and parameter, and carries the op's documentation"""
    name = op.get("op") if isinstance(op, dict) else None
    param = param_from_message(op, msg)
    near = None
    idx = index()
    p = {"code": "UNEXPECTED_ERROR" if unexpected else "BAD_OP", "where": f"op {i}: {name}", "detail": msg, "fix": fix or f"`easel.py schema {name}`", "severity": "FAIL", "op": name, "param": param, "entity": entity_of_op(op) if isinstance(op, dict) else None}
    if name in idx["ops"]: attach_docs(p, name)
    else:
        near = _close(str(name), list(idx["ops"]))
        if near: p["suggestions"] = near; attach_docs(p, near[0])
    return p


# ===================================================================== compact results
KEEP_FIELDS = ("tool", "result", "doc", "head", "problems", "next_actions", "png", "preview_png", "op_id", "full_result", "compacted", "query")


def compact(obj, limit=24000):
    """keep a verdict under `limit` characters: the full object goes to a file, problems keep every FAIL and the first of each code, the largest other fields shrink first"""
    text = json.dumps(obj, default=str)
    if len(text) <= limit: return obj
    fd, path = tempfile.mkstemp(prefix="easel_full_", suffix=".json", dir=_spill_dir())
    with os.fdopen(fd, "w") as f: f.write(text)
    out = dict(obj); note = {"limit": limit, "chars": len(text)}
    probs = out.get("problems")
    if isinstance(probs, list) and len(json.dumps(probs, default=str)) > limit // 2:
        seen = {}; kept = []
        for p in sorted(probs, key=lambda p: (p.get("severity") != "FAIL") if isinstance(p, dict) else True):
            c = p.get("code") if isinstance(p, dict) else str(p)[:40]
            seen[c] = seen.get(c, 0) + 1
            if seen[c] <= 3 or (isinstance(p, dict) and p.get("severity") == "FAIL" and len(kept) < 60):
                kept.append({k: (v[:300] if isinstance(v, str) else v) for k, v in p.items()} if isinstance(p, dict) else p)
        if len(json.dumps(kept, default=str)) > limit // 2:     # still too large: one per code, the longest strings cut harder
            first = {}
            for p in kept: first.setdefault(p.get("code") if isinstance(p, dict) else str(p)[:40], p)
            kept = [{k: (v[:140] if isinstance(v, str) else v) for k, v in p.items()} if isinstance(p, dict) else p for p in first.values()]
        note["problems"] = {"total": len(probs), "kept": len(kept), "by_code": seen}
        out["problems"] = kept
    out["compacted"] = note; out["full_result"] = path
    while len(json.dumps(out, default=str)) > limit:
        cand = sorted(((len(json.dumps(v, default=str)), k) for k, v in out.items() if k not in KEEP_FIELDS), reverse=True)
        if not cand: break
        size, k = cand[0]
        if size < 64: break
        v = out[k]
        if isinstance(v, list) and len(v) > 4:
            out[k] = v[:len(v) // 4]; note.setdefault("shortened", {})[k] = len(v)
        else:
            out[k] = f"<omitted {size} chars: see full_result>"; note.setdefault("omitted", []).append(k)
    return out


def _spill_dir():
    d = os.path.join(tempfile.gettempdir(), "easel_results")
    os.makedirs(d, exist_ok=True)
    return d


# ===================================================================== reproducible examples
def write_repro(doc, failing, error, note=""):
    """an unexpected failure as one replayable JSON file: the canvas, the effective ops, the ops that failed, and the error as seen"""
    import core
    eff, _ = doc.effective()
    rec = {"easel_repro": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note, "doc": doc.path, "head": doc.head,
           "canvas": {"w": doc.meta["w"], "h": doc.meta["h"], "ppu": doc.meta.get("ppu", 2), "seed": doc.meta.get("seed", 1), "engine_level": doc.engine_level},
           "ops": [r["op"] for r in eff], "failing_ops": failing, "error": error, "versions": core.versions()}
    d = doc.p("repro")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"repro_{int(time.time() * 1000)}.json")
    json.dump(rec, open(path, "w"), indent=1)
    return path


def run_repro(path):
    """rebuild the document from a repro file and run the ops that failed; `reproduced` compares the error"""
    import core, ops as OPS
    from core import BadOp, Doc
    rec = json.load(open(path))
    if rec.get("easel_repro") != 1: raise BadOp(f"{path} is not a repro file", "made by `easel.py repro` or written on an unexpected failure")
    td = tempfile.mkdtemp(prefix="easel_repro_", dir=_spill_dir())
    try:
        c = rec["canvas"]
        d = Doc.create(os.path.join(td, "repro"), c["w"], c["h"], c.get("ppu", 2), c.get("seed", 1), engine_level=c.get("engine_level"))
        st = d.state()
        for op in rec["ops"]:
            if not isinstance(op, dict) or op.get("op") in ("undo", "redo"): continue
            rid = d.next_id(op); st.op_problems = []
            OPS.apply(st, op, rid); d.append(op, rid); st.key = core._h(st.key + rid)[:16]
        got = None
        for op in rec.get("failing_ops") or []:
            rid = d.next_id(op); st.op_problems = []
            try:
                OPS.apply(st, op, rid); d.append(op, rid); st.key = core._h(st.key + rid)[:16]
            except BadOp as e: got = str(e); break
            except Exception as e: got = f"{type(e).__name__}: {e}"; break
        want = (rec.get("error") or {}).get("detail")
        return {"tool": "easel.repro", "result": "PASS", "file": path, "ops_replayed": len(rec["ops"]), "failing_ops": len(rec.get("failing_ops") or []), "error_now": got, "error_recorded": want,
                "reproduced": bool(got) and (want is None or got == want or got[:60] == str(want)[:60]), "fixed": not got and bool(want), "problems": [], "next_actions": []}
    finally:
        shutil.rmtree(td, ignore_errors=True)


# ===================================================================== semantic queries
def item_bounds(it):
    """[x0, y0, x1, y1] of one item, from its geometry or its centreline"""
    g = it.get("geom")
    if g is not None and not g.is_empty: return list(g.bounds)
    ps = it.get("pieces")
    if ps:
        from shapely.ops import unary_union
        u = unary_union([p[0] for p in ps])
        if not u.is_empty: return list(u.bounds)
    c = it.get("centre")
    if c:
        xs = [p[0] for line in c for p in line]; ys = [p[1] for line in c for p in line]
        return [min(xs), min(ys), max(xs), max(ys)] if xs else None
    return None


def _bounds_of(items):
    bs = [b for b in (item_bounds(it) for it in items) if b]
    if not bs: return None
    b = [min(x[0] for x in bs), min(x[1] for x in bs), max(x[2] for x in bs), max(x[3] for x in bs)]
    return {"bbox": [round(v, 2) for v in b], "w": round(b[2] - b[0], 2), "h": round(b[3] - b[1], 2), "centre": [round((b[0] + b[2]) / 2, 2), round((b[1] + b[3]) / 2, 2)], "items": len(bs)}


def _entity_items(st, eid):
    import scene as SC
    from core import raw_items
    ids = {e["item"] for e in SC.items_of(st, eid)}
    return [it for L in st.layers for it in raw_items(L) if it["id"] in ids]


def semantic(st, what, entity=None, item=None, layer=None):
    """landmarks, bounds, materials, attachments of one entity or all of them; item and layer narrow bounds"""
    import scene as SC
    from core import BadOp, raw_items
    if what == "bounds" and item:
        L, it = st.find_item(item); return {"item": item, "layer": L.name, **(_bounds_of([it]) or {"bbox": None})}
    if what == "bounds" and layer:
        L = st.layer(layer); return {"layer": layer, **(_bounds_of(list(raw_items(L))) or {"bbox": None})}
    ents = [entity] if entity else list(st.entities)
    if entity and entity not in st.entities:
        near = _close(entity, list(st.entities))
        raise BadOp(f"no entity '{entity}'", f"did you mean: {', '.join(near)}" if near else "`easel.py scene DOC` lists the entities")
    fn = {"landmarks": lambda e: SC.landmarks(st, e, deep=True), "attachments": lambda e: SC.attachments(st, e), "materials": lambda e: SC.material_of(st, e), "material": lambda e: SC.material_of(st, e), "bounds": lambda e: _bounds_of(_entity_items(st, e))}.get(what)
    if fn is None:
        return SC.query(st, what, entity)
    out = {e: fn(e) for e in ents}
    return out[entity] if entity else {k: v for k, v in out.items() if v not in (None, {}, [], "")}


# ===================================================================== examples: every op has one, and they run
PAL = {"ink": "#1d1520", "skin": "#e3b48c", "cloth": "#8a4f9e", "plum": "#8a4f9e", "cream": "#f2e3c4", "brass": "#c8963c", "wood": "#7a5230", "red": "#b03a2e", "iron": "#54565c", "flame": "#ff9a3c", "shadow": "#403050"}
_INK = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink", "kind": "vector"}]
_ARC = {"op": "stroke", "layer": "ink", "id": "band", "gesture": {"g": "c_curve", "from": [140, 200], "to": [260, 200], "bulge": 0.1}, "snap_ends": 4}
_BALL = _INK + [{"op": "stroke", "layer": "ink", "id": "ball", "gesture": {"g": "ellipse", "c": [200, 200], "r": [60, 56]}}, _ARC, {"op": "flats", "lineart": ["ink"], "close_gap": 6, "seeds": [[200, 170, "brass", "top"], [200, 240, "cream", "bottom"]]}]
_SHAPES = _INK + [{"op": "shape", "layer": "ink", "id": "a1", "shape": {"type": "ellipse", "c": [150, 200], "r": 40}, "fill": "skin", "line": "outer"}, {"op": "shape", "layer": "ink", "id": "a2", "shape": {"type": "ellipse", "c": [230, 200], "r": 40}, "fill": "red", "line": "outer"}]
_FIG = [{"op": "palette", "colors": PAL}, {"op": "figure", "name": "a", "root": [200, 240], "hu": 40, "build": "hero_avg", "style": "hero", "layer": "pose"}]
_RIG = [{"op": "palette", "colors": PAL}, {"op": "figure", "name": "a", "root": [200, 240], "hu": 40, "build": "hero_avg", "style": "hero", "layer": "pose", "rig": {}}]
_CAM = [{"op": "palette", "colors": PAL}, {"op": "camera3d", "name": "cam"}]
_LAND = _CAM + [{"op": "land_env", "camera": "cam", "time": "day", "season": "summer"}, {"op": "terrain3d", "camera": "cam", "name": "land", "hills": [{"at": [0, 40], "h": 3, "r": [20, 20]}], "cell": 30, "far": 90}]
_MARK = _INK + [{"op": "mark", "id": "m", "layer": "ink", "points": [[100, 100], [160, 140], [240, 120]], "family": "contour"}]
_PAINT = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p", "kind": "raster"}]
_TIME = _INK + [{"op": "timeline", "frames": 2, "fps": 12}, {"op": "layer", "name": "fx", "kind": "vector", "frame": 0}, {"op": "glow", "layer": "fx", "id": "g", "at": [200, 200], "r": 30, "color": "flame"}]
_HEAD_C = [{"op": "palette", "colors": PAL}, {"op": "construct_head", "name": "h", "at": [200, 180], "h": 90, "view": "3q"}]
_LIGHTGUIDE = _SHAPES + [{"op": "light_guide", "id": "key", "as": "key", "dir": [-0.6, -0.7]}]
_HANDS = _RIG + [{"op": "hand", "id": "r", "figure": "a", "side": "r", "layer": "hands", "pose": "grip", "grip": {"at": [160, 280], "dir": 80}}, {"op": "hand", "id": "l", "figure": "a", "side": "l", "layer": "hands", "pose": "grip", "grip": {"at": [240, 280], "dir": 80}}]
_FLAT_FORMS = _INK + [{"op": "layer", "name": "w", "kind": "vector"}, {"op": "shape", "layer": "w", "id": "w_a", "shape": {"type": "ellipse", "c": [200, 200], "r": 60}, "fill": "skin"}]
_HEAD_HAIR = [{"op": "palette", "colors": PAL}, {"op": "head", "name": "h", "at": [200, 180], "h": 120, "hair": {"engine": "volume"}}]
SETUPS = {"head": _HEAD_HAIR, "blank": [], "palette": [{"op": "palette", "colors": PAL}], "ink": _INK, "ball": _BALL, "shapes": _SHAPES, "figure": _FIG, "rig": _RIG, "cam": _CAM, "land": _LAND, "mark": _MARK, "paint": _PAINT, "time": _TIME, "head_c": _HEAD_C, "light": _LIGHTGUIDE, "hands": _HANDS, "forms": _FLAT_FORMS}
# small, real, and each must apply on its setup (tests/test_schema.py runs all of them); `update` also proves the change-it-afterwards path
_S = {"type": "rect", "xywh": [160, 160, 80, 80]}
EXAMPLES = {
    "palette": {"setup": "blank", "op": {"op": "palette", "colors": {"ink": "#1d1520", "brass": "#c8963c"}}},
    "scheme": {"setup": "blank", "op": {"op": "scheme", "name": "moss", "base": "#51800e", "type": "analogous"}},
    "light": {"setup": "palette", "op": {"op": "light", "dir": [0.5, -0.8]}},
    "weights": {"setup": "palette", "op": {"op": "weights", "outer": 6.5, "inner": 3, "detail": 1.4, "hair": 0.8}},
    "layer": {"setup": "palette", "op": {"op": "layer", "name": "ink", "kind": "vector", "opacity": 1}},
    "layer_delete": {"setup": "ink", "op": {"op": "layer_delete", "name": "ink"}},
    "layer_move": {"setup": "ball", "op": {"op": "layer_move", "name": "flats", "top": True}},
    "mask": {"setup": "ink", "op": {"op": "mask", "layer": "ink", "shape": _S}},
    "anchor": {"setup": "palette", "op": {"op": "anchor", "name": "wick", "at": [200, 150]}},
    "anchors": {"setup": "palette", "op": {"op": "anchors", "points": {"a": [10, 10], "b": [20, 20]}}},
    "ruler": {"setup": "palette", "op": {"op": "ruler", "name": "sym", "kind": "symmetry", "x": 200}},
    "guide": {"setup": "palette", "op": {"op": "guide", "layer": "guides", "lines": [[[0, 200], [400, 200]]]}},
    "doll": {"setup": "palette", "op": {"op": "doll", "name": "d", "layer": "doll", "root": [200, 220], "height": 200}},
    "reference": {"setup": "palette", "op": {"op": "reference", "layer": "ref", "path": "_tools/easel/examples/kai/first_pass.png", "at": [0, 0], "width": 200, "opacity": 0.5}},
    "stroke": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "id": "rim", "gesture": {"g": "arc", "c": [200, 200], "r": 60, "a0": 200, "a1": 340}, "weight": "outer"}, "update": {"target": "rim", "set": {"weight": "inner"}}},
    "shape": {"setup": "ink", "op": {"op": "shape", "layer": "ink", "id": "body", "shape": {"type": "ellipse", "c": [200, 200], "r": [60, 40]}, "fill": "brass", "line": "outer"}, "update": {"target": "body", "set": {"fill": "red"}}},
    "trim": {"setup": "ball", "op": {"op": "trim", "layer": "ink", "at": [200, 200]}},
    "connect": {"setup": "ball", "op": {"op": "connect", "layer": "ink", "dist": 2, "merge": True}},
    "pinch": {"setup": "ball", "op": {"op": "pinch", "target": "band", "grab": [200, 208], "to": [200, 220], "level": 0.3, "fix": "both"}},
    "rewidth": {"setup": "ball", "op": {"op": "rewidth", "target": "band", "mode": "scale", "amount": 1.3}},
    "fade": {"setup": "ball", "op": {"op": "fade", "target": "band", "profile": [[0, 1], [1, 0.3]]}},
    "edit": {"setup": "shapes", "op": {"op": "edit", "target": "a1", "set": {"fill": "plum"}}},
    "update": {"setup": "shapes", "op": {"op": "update", "target": "a1", "set": {"fill": "plum"}}},
    "delete": {"setup": "shapes", "op": {"op": "delete", "target": "a2"}},
    "transform": {"setup": "shapes", "op": {"op": "transform", "target": "a1", "translate": [4, 0]}},
    "stabilize": {"setup": "ball", "op": {"op": "stabilize", "target": "band", "amount": 0.5}},
    "cleanup": {"setup": "ball", "op": {"op": "cleanup", "layer": "ink", "ops": [{"op": "dust"}]}},
    "glow": {"setup": "ink", "op": {"op": "glow", "layer": "ink", "id": "g", "at": [200, 200], "r": 40, "color": "flame", "rings": 6, "opacity": 0.5}},
    "paint": {"setup": "paint", "op": {"op": "paint", "layer": "p", "brush": "round", "size": 12, "color": "red", "gesture": {"g": "line", "from": [100, 100], "to": [300, 300]}}},
    "bucket": {"setup": "ball", "op": {"op": "bucket", "layer": "buck", "at": [200, 170], "color": "red", "lineart": ["ink"]}},
    "flats": {"setup": "ball", "op": {"op": "flats", "layer": "flats2", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[200, 170, "brass", "top"]]}},
    "recolor": {"setup": "ball", "op": {"op": "recolor", "layer": "flats", "region": "top", "color": "red"}},
    "outline": {"setup": "ball", "op": {"op": "outline", "layer": "ink", "source": ["flats"], "weight": "outer", "id": "silhouette"}},
    "shade": {"setup": "ball", "op": {"op": "shade", "source": "flats", "mode": "two_tone"}},
    "rim": {"setup": "ball", "op": {"op": "rim", "source": "flats", "width": 0.05}},
    "highlight": {"setup": "ball", "op": {"op": "highlight", "source": "flats", "kind": "spec", "regions": ["top"]}},
    "ao": {"setup": "ball", "op": {"op": "ao", "source": "flats", "pairs": [["top", "bottom"]], "radius": 4}},
    "gradient_map": {"setup": "ball", "op": {"op": "gradient_map", "layer": "gm", "source": "flats", "ramp": ["ink", "brass", "cream"]}},
    "texture": {"setup": "ball", "op": {"op": "texture", "layer": "grain", "kind": "paper", "strength": 0.3}},
    "palette_snap": {"setup": "paint", "op": {"op": "palette_snap", "layer": "p"}, "extra": [{"op": "paint", "layer": "p", "brush": "round", "size": 12, "color": "red", "gesture": {"g": "line", "from": [100, 100], "to": [300, 300]}}]},
    "timeline": {"setup": "palette", "op": {"op": "timeline", "frames": 4, "fps": 12}},
    "frame": {"setup": "time", "op": {"op": "frame", "index": 1}},
    "cel": {"setup": "time", "op": {"op": "cel", "from": "fx", "to": "fx@1", "frame": 1, "edits": [{"target": "g", "set": {"r": 36}}]}},
    "note": {"setup": "blank", "op": {"op": "note", "text": "next session: fix the left sleeve"}},
    "move_items": {"setup": "shapes", "op": {"op": "move_items", "targets": ["a2"], "to": "ink2"}, "extra": [{"op": "layer", "name": "ink2", "kind": "vector"}]},
    "figure": {"setup": "palette", "op": {"op": "figure", "label": "kai", "name": "kai", "root": [200, 240], "hu": 40, "build": "hero_avg", "style": "hero", "layer": "pose"}, "update": {"target": "kai", "set": {"facing": -1}}},
    "limb": {"setup": "figure", "op": {"op": "limb", "figure": "a", "bone": "thigh_n", "layer": "body", "id": "tn"}},
    "torso": {"setup": "figure", "op": {"op": "torso", "figure": "a", "layer": "body", "id": "t", "fill": "skin"}},
    "fist": {"setup": "figure", "op": {"op": "fist", "figure": "a", "side": "n", "layer": "body", "id": "fi", "fill": "skin"}},
    "foot": {"setup": "figure", "op": {"op": "foot", "figure": "a", "side": "n", "layer": "body", "id": "ft", "fill": "skin"}},
    "face": {"setup": "figure", "op": {"op": "face", "figure": "a", "name": "a", "layer": "face", "head_layer": "body"}},
    "hair": {"setup": "figure", "op": {"op": "hair", "layer": "hairL", "id": "hair", "skull": {"shape": {"type": "ellipse", "c": [200, 120], "r": [24, 28]}}, "volume": 0.12, "fill": "plum"}, "update": {"target": "hair", "set": {"volume": 0.2}}},
    "folds": {"setup": "ball", "op": {"op": "folds", "figure": "a", "garment": "flats:top", "pins": [{"hem": [[150, 190], [250, 190]]}], "cloth": "soft", "layer": "folds", "id": "f1"}, "setup_extra": "figure"},
    "smooth_forms": {"setup": "shapes", "op": {"op": "smooth_forms", "layers": ["ink"], "sigma": 2.0}},
    "forms_to_flats": {"setup": "forms", "op": {"op": "forms_to_flats", "layer": "flats", "sources": ["w"]}},
    "ink_forms": {"setup": "forms", "op": {"op": "ink_forms", "layer": "ink", "sources": ["w"]}},
    "plan": {"setup": "palette", "op": {"op": "plan", "values": {"light": 0.8, "half": 0.5, "dark": 0.2}}},
    "mass": {"setup": "ball", "op": {"op": "mass", "tone": "dark", "poly": [[100, 100], [300, 100], [300, 300]], "layer": "masses", "draft": True}},
    "thumb": {"setup": "ball", "op": {"op": "thumb", "size": 48}},
    "edges": {"setup": "ball", "op": {"op": "edges", "target": "band", "auto": True, "focal": [200, 200]}},
    "style": {"setup": "palette", "op": {"op": "style", "name": "anime"}},
    "anatomy": {"setup": "figure", "op": {"op": "anatomy", "figure": "a", "layer": "anat"}},
    "construct_head": {"setup": "palette", "op": {"op": "construct_head", "name": "h", "at": [200, 200], "h": 90, "view": "3q"}},
    "construct_body": {"setup": "figure", "op": {"op": "construct_body", "figure": "a", "style": "anime"}},
    "construct_hand": {"setup": "palette", "op": {"op": "construct_hand", "name": "h2", "at": [200, 200], "angle": 90, "L": 34, "pose": "fist", "fill": "skin", "layer": "hands", "hu": 48}},
    "construct_foot": {"setup": "palette", "op": {"op": "construct_foot", "name": "f1", "at": [200, 150], "angle": 0, "F": 40, "fill": "skin", "layer": "feet"}},
    "construct_garment": {"setup": "figure", "op": {"op": "construct_garment", "figure": "a", "type": "top", "fill": "cloth"}},
    "construct_prop": {"setup": "palette", "op": {"op": "construct_prop", "type": "lantern", "name": "ln", "at": [200, 250], "size": 60}},
    "construct_effect": {"setup": "palette", "op": {"op": "construct_effect", "type": "fire", "name": "fire", "at": [200, 250], "size": 45, "color": "flame"}},
    "construct_horror": {"setup": "palette", "op": {"op": "construct_horror", "type": "room", "name": "rm", "center": [200, 100]}},
    "construct_scene": {"setup": "palette", "op": {"op": "construct_scene", "kind": "values", "name": "vals"}},
    "spot_blacks": {"setup": "ball", "op": {"op": "spot_blacks", "source": "flats", "layer": "blacks", "regions": ["top"], "amount": 0.24}},
    "ghost": {"setup": "ink", "op": {"op": "ghost", "layer": "g", "id": "gh", "shape": {"type": "ellipse", "c": [200, 180], "r": [28, 44]}, "color": "plum", "alpha": 0.45, "halo": 0}},
    "anomaly": {"setup": "ball", "op": {"op": "anomaly", "layer": "ano", "id": "a1", "anchor": {"shape": {"type": "rect", "xywh": [0, 0, 400, 400]}}, "kind": "eyes", "at": [200, 200], "size": 14, "color": "cream", "in_dark": False}},
    "vignette": {"setup": "ball", "op": {"op": "vignette", "layer": "vig", "center": [200, 200], "r": 180, "steps": 4, "spread": 0.25, "strength": 0.6, "color": "ink"}},
    "fog": {"setup": "ball", "op": {"op": "fog", "layer": "fog", "region": {"shape": _S}, "levels": 3, "density": 0.6, "scale": 6, "color": "cream", "opacity": 0.3}},
    "speedlines": {"setup": "ball", "op": {"op": "speedlines", "layer": "sl", "region": {"shape": _S}, "angle": 20, "count": 12, "color": "ink"}},
    "focuslines": {"setup": "ball", "op": {"op": "focuslines", "layer": "fx", "id": "f", "center": [200, 200], "inner": 60, "outer": 180, "count": 24, "seed": 3}},
    "burst": {"setup": "ink", "op": {"op": "burst", "layer": "bst", "id": "b", "at": [200, 200], "r": [30, 70], "spikes": 11, "fill": "cream", "line": "outer"}},
    "weapon": {"setup": "palette", "op": {"op": "weapon", "layer": "wp", "id": "sword", "axis": [[100, 300], [300, 100]], "band_color": "brass", "edge_color": "iron", "parts": [{"part": "grip", "len": 0.2, "width": 0.05, "material": "leather_wrap", "color": "wood"}, {"part": "blade", "len": 0.8, "width": [0.06, 0.05, 0.01], "material": "steel", "color": "iron"}]}},
    "armor_plate": {"setup": "palette", "op": {"op": "armor_plate", "layer": "arm", "id": "pl", "center": [200, 200], "half_w": 40, "n": 3, "lame_h": 16, "overlap": 4, "curve": 8, "direction": 1, "fill": "iron"}},
    "portrait": {"setup": "palette", "op": {"op": "portrait", "label": "v", "name": "v", "at": [200, 150], "h": 120, "hair": {"part": 15}}, "update": {"target": "v", "set": {"garment": {"neckline": 0.4}}}},
    "head": {"setup": "palette", "op": {"op": "head", "name": "m", "at": [200, 180], "h": 120, "expression": "joy"}},
    "expression_sheet": {"setup": "palette", "op": {"op": "expression_sheet", "name": "s", "at": [0, 0], "h": 90, "cell": [190, 190], "columns": 2, "hair": {"style": "short"}, "expressions": ["neutral", "anger"]}},
    "body": {"setup": "rig", "op": {"op": "body", "figure": "a"}, "update": {"target": "a", "set": {"facing": -1}}},
    "body_part": {"setup": "rig", "op": {"op": "body_part", "figure": "a", "part": "arm_r", "id": "a_arm_r", "scale": 1.1}},
    "body_lines": {"setup": "rig", "op": {"op": "body_lines", "figure": "a", "id": "a", "line": "ink"}, "pre": {"op": "body", "figure": "a"}},
    "rig_guide": {"setup": "rig", "op": {"op": "rig_guide", "figure": "a"}},
    "torso_guide": {"setup": "rig", "op": {"op": "torso_guide", "figure": "a", "layer": "rig"}},
    "garment": {"setup": "rig", "op": {"op": "garment", "figure": "a", "id": "dress1", "type": "dress", "layer": "costume", "fill": "cloth", "line": "ink", "fit": "fitted", "neckline": {"shape": "scoop", "depth": 0.4}}, "update": {"target": "dress1", "set": {"neckline": {"depth": 0.6}}}},
    "drapery": {"setup": "rig", "op": {"op": "drapery", "garment": "dress1", "highlight": True}, "extra": [{"op": "garment", "figure": "a", "id": "dress1", "type": "dress", "layer": "costume", "fill": "cloth", "line": "ink", "fit": "fitted", "drape": True}]},
    "creature": {"setup": "palette", "op": {"op": "creature", "label": "rex", "name": "rex", "species": "wolf", "at": [200, 300], "scale": 200, "gait": "trot"}, "update": {"target": "rex", "set": {"gait": "walk"}}},
    "creature_contact": {"setup": "palette", "op": {"op": "creature_contact", "name": "feed1", "a": [10, 10], "b": [12, 10], "tol": 5, "relation": "feeds"}},
    "creature_query": {"setup": "palette", "op": {"op": "creature_query", "name": "rex"}, "extra": [{"op": "creature", "name": "rex", "species": "wolf", "at": [200, 300], "scale": 200}], "noop_ok": "a query reports through op_info and changes nothing"},
    "thumb_figure": {"setup": "figure", "op": {"op": "thumb_figure", "figure": "a", "layer": "t", "prefix": "el.a", "tone": "skin", "shade": "shadow"}, "extra": [{"op": "layer", "name": "t", "kind": "vector"}]},
    "comp_plan": {"setup": "palette", "op": {"op": "comp_plan", "staging": {"note": "low horizon"}, "layer": "comp_guides", "horizon": 0.59, "eye": [200, 200]}},
    "hand": {"setup": "rig", "op": {"op": "hand", "id": "hr", "figure": "a", "side": "r", "layer": "hands", "pose": "open"}},
    "held_prop": {"setup": "hands", "op": {"op": "held_prop", "id": "staff", "hands": ["r", "l"], "layer": "prop", "fill": "wood"}},
    "foot3d": {"setup": "palette", "op": {"op": "foot3d", "id": "f1", "layer": "feet", "side": "l", "at": [200, 150], "F": 150, "view": "outer"}},
    "land_env": {"setup": "cam", "op": {"op": "land_env", "camera": "cam", "time": "day", "season": "summer"}},
    "terrain3d": {"setup": "cam", "op": {"op": "terrain3d", "camera": "cam", "name": "land", "cell": 30, "far": 90, "hills": [{"at": [0, 40], "h": 3, "r": [20, 20]}]}, "extra": [{"op": "land_env", "camera": "cam", "time": "day", "season": "summer"}]},
    "sky3d": {"setup": "land", "op": {"op": "sky3d", "camera": "cam"}},
    "cloud3d": {"setup": "land", "op": {"op": "cloud3d", "camera": "cam", "name": "c", "kind": "cumulus", "alt": 1200, "at": [0, 3000], "size": [900, 260], "seed": 1}},
    "water3d": {"setup": "land", "op": {"op": "water3d", "camera": "cam", "name": "lk", "terrain": "land", "level": -1}},
    "path3d": {"setup": "land", "op": {"op": "path3d", "camera": "cam", "name": "trail", "terrain": "land", "points": [[0, 5], [4, 30]], "w": 2}},
    "cliff3d": {"setup": "cam", "op": {"op": "cliff3d", "camera": "cam", "name": "cliff", "terrain": "land", "talus": 4}, "extra": [{"op": "land_env", "camera": "cam", "time": "day", "season": "summer"}, {"op": "terrain3d", "camera": "cam", "name": "land", "cell": 30, "far": 90, "cliffs": [{"line": [[-30, 30], [30, 30]], "to": -4, "w": 3, "side": 1}]}]},
    "tree3d": {"setup": "land", "op": {"op": "tree3d", "label": "oak1", "camera": "cam", "name": "oak1", "terrain": "land", "species": "oak", "at": [0, 20], "h": 10}, "update": {"target": "oak1", "set": {"h": 14}}},
    "plant3d": {"setup": "land", "op": {"op": "plant3d", "camera": "cam", "name": "ferns", "terrain": "land", "species": "fern", "at": [-3, 6], "h": 0.8, "count": 3, "spread": 1.6, "seed": 2}},
    "rock3d": {"setup": "land", "op": {"op": "rock3d", "camera": "cam", "name": "r", "terrain": "land", "at": [2, 12], "size": [3, 1.6, 2], "seed": 3}},
    "scatter3d": {"setup": "land", "op": {"op": "scatter3d", "camera": "cam", "name": "w", "terrain": "land", "kind": "tree", "species": {"oak": 1}, "region": [[-20, 15], [20, 15], [20, 40], [-20, 40]], "count": 3, "spacing": 8, "h": [9, 12], "seed": 1}},
    "site3d": {"setup": "land", "op": {"op": "site3d", "camera": "cam", "name": "h", "terrain": "land", "at": [0, 28], "w": 8, "d": 6, "h": 3, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 40}}},
    "frame3d": {"setup": "land", "op": {"op": "frame3d", "camera": "cam", "name": "f", "kind": "bough", "side": "top_left"}},
    "story3d": {"setup": "land", "op": {"op": "story3d", "camera": "cam", "name": "details", "brief": "a lost traveller on a journey", "terrain": "land", "path": "trail", "limit": 1}, "extra": [{"op": "path3d", "camera": "cam", "name": "trail", "terrain": "land", "points": [[0, 5], [4, 30]], "w": 2}]},
    "light_guide": {"setup": "shapes", "op": {"op": "light_guide", "id": "key", "as": "key", "dir": [-0.6, -0.7]}, "update": {"target": "key", "set": {"dir": [0.6, -0.7]}}},
    "material_pass": {"setup": "light", "op": {"op": "material_pass", "id": "mp", "layers": ["ink"], "treatment": "cel", "surfaces": {"a1": {"material": "skin"}}}},
    "edge_pass": {"setup": "shapes", "op": {"op": "edge_pass", "id": "ep", "layers": ["ink"], "style": "painterly"}},
    "colour_space": {"setup": "palette", "op": {"op": "colour_space", "output": "display-p3"}},
    "gradient_fill": {"setup": "ink", "op": {"op": "gradient_fill", "id": "sky", "layer": "ink", "region": {"poly": [[0, 0], [400, 0], [400, 200], [0, 200]]}, "gradient": {"type": "linear", "angle": 90, "stops": [[0, "cream"], [1, "brass"]]}}},
    "illumination": {"setup": "ball", "op": {"op": "illumination", "id": "illum", "base": "flats", "sources": ["shade"], "key": {"color": "#fff1dc", "level": 1.0}, "ambient": {"color": "#a3acc9", "level": 0.7}, "layer": "illum"}, "extra": [{"op": "shade", "source": "flats", "mode": "two_tone"}]},
    "light_layer": {"setup": "ball", "op": {"op": "light_layer", "layer": "flats", "space": "linear", "blend": "add"}, "noop_ok": "engine_level 1 documents keep sRGB compositing"},
    "palette_edit": {"setup": "palette", "op": {"op": "palette_edit", "hue": 10, "sat": 0.9, "protect": ["skin"]}},
    "palette_set": {"setup": "blank", "op": {"op": "palette_set", "id": "pal", "name": "story", "colors": {"coat": {"local": "#35679c", "material": "cloth", "role": "main"}, "skin": "#e8b894"}}},
    "hair_edit": {"setup": "head", "op": {"op": "hair_edit", "head": "h", "set": {"wind": [0.5, 0]}}},
    "hair_query": {"setup": "head", "op": {"op": "hair_query", "head": "h"}, "noop_ok": "a query reports through op_info and changes nothing"},
    "light_pass": {"setup": "light", "op": {"op": "light_pass", "id": "lp", "layers": ["ink"], "treatment": "cel"}},
    "light_override": {"setup": "light", "op": {"op": "light_override", "target": "lp_a1_form", "opacity": 0.5, "id": "soften"}, "pre": {"op": "light_pass", "id": "lp", "layers": ["ink"], "treatment": "cel"}},
    "mark": {"setup": "ink", "op": {"op": "mark", "id": "m1", "layer": "ink", "points": [[100, 100], [160, 140], [240, 120]], "family": "contour"}},
    "mark_family": {"setup": "ink", "op": {"op": "mark_family", "id": "mf", "layer": "ink", "family": "structural", "seed": 3, "strokes": [{"points": [[100, 100], [200, 110]]}, {"points": [[100, 130], [200, 140]]}]}},
    "mark_fix": {"setup": "mark", "op": {"op": "mark_fix", "target": "m", "span": [0.4, 0.6], "smooth": 0.6}},
    "ink_clean": {"setup": "ink", "op": {"op": "ink_clean", "id": "clean", "rough": "sketch", "layer": "ink", "H": 200}, "extra": [{"op": "layer", "name": "sketch", "kind": "vector"}, {"op": "stroke", "layer": "sketch", "id": "s1", "gesture": {"g": "line", "from": [100, 100], "to": [300, 120]}}, {"op": "stroke", "layer": "sketch", "id": "s2", "gesture": {"g": "line", "from": [100, 104], "to": [300, 124]}}]},
    "ink_contour": {"setup": "shapes", "op": {"op": "ink_contour", "id": "c", "source": "a1", "layer": "ink", "weight": 1.4}},
    "camera3d": {"setup": "palette", "op": {"op": "camera3d", "label": "cam", "name": "cam", "preset": "normal"}, "update": {"target": "cam", "set": {"height": 3.0}}},
    "persp_guides": {"setup": "cam", "op": {"op": "persp_guides", "camera": "cam"}},
    "solid3d": {"setup": "cam", "op": {"op": "solid3d", "camera": "cam", "name": "w", "prim": "box", "at": [0, 0, 6], "w": 1, "h": 1, "d": 1, "material": "wood"}},
    "repeat3d": {"setup": "cam", "op": {"op": "repeat3d", "camera": "cam", "name": "post", "prim": "box", "w": 0.15, "h": 1.2, "d": 0.15, "count": 3, "step": [0, 0, 1.5], "at": [-2, 0, 4]}},
    "prop3d": {"setup": "cam", "op": {"op": "prop3d", "camera": "cam", "name": "c", "type": "chair", "at": [0, 0, 4]}},
    "room3d": {"setup": "cam", "op": {"op": "room3d", "camera": "cam", "name": "r", "w": 6, "d": 6, "h": 3}},
    "building3d": {"setup": "cam", "op": {"op": "building3d", "camera": "cam", "name": "h", "w": 8, "d": 6, "h": 3, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 40}, "at": [0, 0, 20]}},
    "component3d": {"setup": "cam", "op": {"op": "component3d", "name": "stoolC", "parts": [{"id": "seat", "prim": "cylinder", "r": 0.18, "h": 0.04, "at": [0, 0.45, 0], "material": "wood"}]}},
    "persp_lines": {"setup": "cam", "op": {"op": "persp_lines", "camera": "cam", "name": "drawn", "groups": {"a": {"axis": "z", "segments": [[[100, 300], [200, 280]], [[100, 400], [200, 360]]]}}}},
    "persp_place": {"setup": "cam", "op": {"op": "persp_place", "camera": "cam", "name": "near", "at": [-1, 0, 4]}},
    "fill_regions": {"setup": "ball", "op": {"op": "fill_regions", "layer": "fills2", "lineart": ["ink"], "boundary": "raster", "seeds": [[200, 170, "skin", "top"]], "default": "brass"}},
    "fill_repair": {"setup": "ball", "op": {"op": "fill_repair", "fix": ["slivers"], "min_iou": 0.995}, "noop_ok": "a clean drawing has nothing to repair"},
    "clip_group": {"setup": "ball", "op": {"op": "clip_group", "base": "flats", "layer": "painted"}, "extra": [{"op": "shade", "source": "flats", "mode": "two_tone"}]},
    "overlap": {"setup": "shapes", "op": {"op": "overlap", "a": "a1", "over": "a2"}},
    "boundary_ink": {"setup": "ball", "op": {"op": "boundary_ink", "source": "cflats", "layer": "ink2", "weight": 2.0}, "extra": [{"op": "fill_regions", "layer": "cflats", "lineart": ["ink"], "boundary": "centreline", "seeds": [[200, 170, "skin", "top"]], "default": "brass"}]},
    "entity": {"setup": "shapes", "op": {"op": "entity", "id": "kai.arm", "kind": "body_part", "material": "skin", "landmarks": {"elbow": [150, 200]}}},
    "link": {"setup": "shapes", "op": {"op": "link", "entity": "e1", "items": ["a1"], "role": "base"}, "pre": {"op": "entity", "id": "e1"}},
    "relate": {"setup": "shapes", "op": {"op": "relate", "a": "e1", "rel": "holds", "b": "e2"}, "extra": [{"op": "entity", "id": "e1"}, {"op": "entity", "id": "e2"}]},
    "recipe": {"setup": "palette", "op": {"op": "recipe", "recipe": "example", "version": "1.0.0", "params": {}, "compiled": [{"op": "layer", "name": "rcp", "kind": "vector"}, {"op": "shape", "layer": "rcp", "id": "rcp_a", "shape": {"type": "ellipse", "c": [100, 100], "r": 40}, "fill": "skin"}]}},
    "char_model": {"setup": "palette", "op": {"op": "char_model", "name": "m", "version": 1, "def": {"name": "m", "system": {"sex": "f"}, "hairstyles": {"default": {"style": "short"}}, "costumes": {"default": {"garments": [{"id": "g", "type": "tee", "fill": "c"}], "palette": {"c": {"base": "#4a669c", "shadow": "#33487a", "lining": "#25355c"}}}}, "body": {"build": "heroine_avg", "style": "anime"}}}, "noop_ok": "declares a model version; draws nothing"},
    "char_draw": {"setup": "palette", "extra": [{"op": "char_model", "name": "m", "version": 1, "def": {"name": "m", "system": {"sex": "f"}, "hairstyles": {"default": {"style": "short"}}, "costumes": {"default": {"garments": [{"id": "g", "type": "tee", "fill": "c"}], "palette": {"c": {"base": "#4a669c", "shadow": "#33487a", "lining": "#25355c"}}}}, "body": {"build": "heroine_avg", "style": "anime"}}}], "op": {"op": "char_draw", "model": "m", "id": "h", "at": [200, 180], "h": 120, "yaw": 25, "hair": "default"}},
    "char_figure": {"setup": "palette", "extra": [{"op": "char_model", "name": "m", "version": 1, "def": {"name": "m", "system": {"sex": "f"}, "hairstyles": {"default": {"style": "short"}}, "costumes": {"default": {"garments": [{"id": "g", "type": "tee", "fill": "c"}], "palette": {"c": {"base": "#4a669c", "shadow": "#33487a", "lining": "#25355c"}}}}, "body": {"build": "heroine_avg", "style": "anime"}}}], "op": {"op": "char_figure", "model": "m", "id": "f", "root": [200, 240], "hu": 40, "yaw": 20}},
    "char_check": {"setup": "palette", "extra": [{"op": "char_model", "name": "m", "version": 1, "def": {"name": "m", "system": {"sex": "f"}, "hairstyles": {"default": {"style": "short"}}, "costumes": {"default": {"garments": [{"id": "g", "type": "tee", "fill": "c"}], "palette": {"c": {"base": "#4a669c", "shadow": "#33487a", "lining": "#25355c"}}}}, "body": {"build": "heroine_avg", "style": "anime"}}}, {"op": "char_draw", "model": "m", "id": "h", "at": [200, 180], "h": 120}], "op": {"op": "char_check"}, "noop_ok": "reports through op_info and changes nothing"},
    "prop_follow": {"setup": "hands", "op": {"op": "prop_follow", "target": "sw", "hand": "r", "rest": {"c": [130, 220], "ax": [130, 260]}}, "extra": [{"op": "layer", "name": "sw", "kind": "vector"}, {"op": "shape", "layer": "sw", "id": "sw", "shape": {"type": "rect", "xywh": [125, 160, 10, 120]}, "fill": "wood"}]}
}
GESTURE_EXAMPLES = {
    "points": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "points", "points": [[100, 100], [200, 150], [300, 100]]}}},
    "line": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "line", "from": [100, 100], "to": [300, 120], "bow": 0.05}}},
    "persp": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "persp", "from": [100, 300], "vp": [200, 100], "length": 80}}},
    "arc": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "arc", "c": [200, 200], "r": 80, "a0": 200, "a1": 320}}},
    "ellipse": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "ellipse", "c": [200, 200], "r": [60, 40]}}},
    "c_curve": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "c_curve", "from": [100, 200], "to": [300, 200], "bulge": 0.25}}},
    "s_curve": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "s_curve", "from": [100, 200], "to": [300, 200], "bulge": 0.2}}},
    "flick": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "flick", "from": [100, 200], "to": [300, 180], "bulge": 0.08}}},
    "follow": {"setup": "ball", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "follow", "target": "band", "t0": 0, "t1": 1, "offset": 3}}},
    "hatch": {"setup": "ball", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "hatch", "region": "top", "angle": 45, "spacing": 4}}},
    "build": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "build", "points": [[100, 200], [200, 180], [300, 200]], "count": 3}}},
    "contour_hatch": {"setup": "ball", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "contour_hatch", "region": "top", "spacing": 3, "count": 3, "amount": 0.35}}},
    "scribble": {"setup": "ball", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "scribble", "region": "top", "angle": 30, "spacing": 3}}},
    "mark": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "mark", "points": [[100, 200], [300, 200]], "family": "contour"}}},
    "path": {"setup": "ink", "op": {"op": "stroke", "layer": "ink", "gesture": {"g": "path", "path": "M 100 200 C 150 150 250 150 300 200", "width": 3}}},
}
# every CLI command with one line that exercises it, run against a small drawing. {doc}: a throwaway copy; {tmp}: a temp folder
EXAMPLES.update({
    "copypaper_underlay": {"setup": "blank", "op": {"op": "copypaper_underlay", "path": "_tools/easel/examples/copypaper/kai/underlay.png", "sha256": "0" * 64, "generated": True, "w": 400, "h": 400, "scale": 1.0}, "noop_ok": "a tracing-paper layer plus provenance; nothing visible, never exported"},
    "copypaper_part": {"setup": "blank", "op": {"op": "copypaper_part", "name": "top", "layer": "cp_top", "layers": ["cp_top"], "material": "top", "budget": 20, "items": [], "state": "pending"}, "extra": [{"op": "copypaper_underlay", "path": "_tools/easel/examples/copypaper/kai/underlay.png", "sha256": "0" * 64, "generated": True, "w": 400, "h": 400, "scale": 1.0}, {"op": "layer", "name": "cp_top", "kind": "raster"}], "noop_ok": "a record of a named part; nothing visible"},
    "copypaper_fill": {"setup": "palette", "op": {"op": "copypaper_fill", "layer": "cp_a", "color": "ink", "path": {"type": "path", "fill_rule": "evenodd", "subpaths": [{"closed": True, "nodes": [{"id": "n1", "p": [40, 40], "in": None, "out": None, "join": "corner"}, {"id": "n2", "p": [300, 60], "in": None, "out": None, "join": "corner"}, {"id": "n3", "p": [200, 320], "in": None, "out": None, "join": "corner"}]}]}}, "extra": [{"op": "layer", "name": "cp_a", "kind": "raster"}]},
    "copypaper_clear": {"setup": "paint", "op": {"op": "copypaper_clear", "layer": "p"}, "extra": [{"op": "paint", "layer": "p", "brush": "round", "size": 12, "color": "red", "gesture": {"g": "line", "from": [100, 100], "to": [300, 300]}}]},
    "copypaper_layer": {"setup": "paint", "op": {"op": "copypaper_layer", "layer": "p", "part": "hair", "paint_role": "flat", "construction": "hair_construction"}, "noop_ok": "labels a layer for pixelcheck; no pixels change"},
})


COMMAND_EXAMPLES = {
    "pixelcheck": {"cmd": "pixelcheck {doc} --no-replay"},
    "copypaper": {"cmd": "copypaper status {doc}", "expect_fail": "this fixture has no underlay: a clean refusal"},
    "recover": {"cmd": "recover {doc}"}, "final-review": {"cmd": "final-review show {doc}"}, "char": {"cmd": "char --help"},
    "new": {"cmd": "new {tmp}/n --w 64 --h 64"}, "op": {"cmd": "op {doc} '{\"op\": \"note\", \"text\": \"hello\"}' --no-preview"}, "batch": {"cmd": "batch {doc} {tmp}/ops.jsonl --no-preview", "pre_files": {"ops.jsonl": "{\"op\": \"note\", \"text\": \"a\"}\n"}},
    "undo": {"cmd": "undo {doc}"}, "redo": {"pre": ["undo {doc}"], "cmd": "redo {doc} {last}"}, "amend": {"cmd": "amend {doc} {last} '{\"text\": \"b\"}' --merge"},
    "insert": {"cmd": "insert {doc} {last} {tmp}/ops.jsonl", "pre_files": {"ops.jsonl": "{\"op\": \"note\", \"text\": \"a\"}\n"}}, "drop": {"cmd": "drop {doc} {last}"},
    "update": {"cmd": "update {doc} band '{\"weight\": 3}'"}, "preview": {"cmd": "preview {doc} '{\"op\": \"note\", \"text\": \"x\"}'"}, "deps": {"cmd": "deps {doc}"},
    "branch": {"cmd": "branch {doc} alt"}, "checkout": {"cmd": "checkout {doc} main"}, "branches": {"cmd": "branches {doc}"}, "log": {"cmd": "log {doc}"}, "layers": {"cmd": "layers {doc}"}, "replay": {"cmd": "replay {doc}"},
    "look": {"cmd": "look {doc} value"}, "check": {"cmd": "check {doc} --target-px 64"}, "export": {"cmd": "export {doc} png --out {tmp}/o.png"}, "package": {"cmd": "package {doc} --out {tmp}/pkg --formats png --no-engine --no-onion"},
    "critique": {"cmd": "critique {doc} --out {tmp}/crit --no-review"}, "review": {"cmd": "review {doc} --findings {tmp}/f.json", "pre_files": {"f.json": "{\"findings\": []}\n"}}, "correct": {"cmd": "correct {doc} --dry-run"}, "corrections": {"cmd": "corrections {doc}"},
    "scene": {"cmd": "scene {doc}"}, "explain": {"cmd": "explain {doc} --item band"}, "palettes": {"cmd": "palettes emotion --name joy"}, "poses": {"cmd": "poses --kind standing"}, "drills": {"cmd": "drills"},
    "ops": {"cmd": "ops"}, "gestures": {"cmd": "gestures"}, "brushes": {"cmd": "brushes"}, "doctor": {"cmd": "doctor"}, "selftest": {"cmd": "selftest", "skip": "takes about 15 minutes"},
    "find": {"cmd": "find 'how do I change a neckline'"}, "schema": {"cmd": "schema stroke"}, "validate": {"cmd": "validate '{\"op\": \"stroke\", \"layer\": \"ink\", \"gestur\": {}}'"}, "example": {"cmd": "example shape --run"}, "query": {"cmd": "query {doc} bounds --item band"}, "repro": {"cmd": "repro {doc} --note demo --out {tmp}/r.json"},
    "controller": {"cmd": "controller start {tmp}/ctl --request 'a small brass lantern'"},
    "brief": {"cmd": "brief draft 'a warm portrait of a knight'"}, "artdirection": {"cmd": "artdirection validate _tools/easel/examples/briefs/kai.artdirection.json"}, "refs": {"cmd": "refs perspective _tools/easel/examples/kai/first_pass.png"}, "explore": {"cmd": "explore list {doc}", "expect_fail": "no exploration on a fresh document: a clean FAIL verdict"}, "inspect": {"cmd": "inspect {doc} --budget 4 --out {tmp}/ins"}, "semantic": {"cmd": "semantic {doc} '{\"command\": \"move_light\", \"to\": \"left\"}'", "expect_fail": "this fixture has no light to move: a clean refusal"},
}


def _fixture(td):
    """a small drawing for command examples: the ball, an entity linked to it, and a last op that is safe to rewrite"""
    from core import Doc
    d = Doc.create(os.path.join(tempfile.mkdtemp(prefix="fix_", dir=td), "fixture"), 400, 400, 1, 1)
    _apply_all(d, _BALL + [{"op": "entity", "id": "ball", "kind": "object", "material": "brass", "landmarks": {"top": [200, 144]}}, {"op": "link", "entity": "ball", "items": ["ball", "band"], "role": "line"}, {"op": "note", "text": "a"}])
    return d


def run_command_example(name, td=None, fixture=None):
    """really run a command's example as a subprocess on a copy of the fixture"""
    ex = COMMAND_EXAMPLES.get(name)
    if ex is None: return {"name": name, "ok": False, "error": f"no example for command '{name}'"}
    if ex.get("skip"): return {"name": name, "ok": True, "skipped": ex["skip"]}
    import shlex, subprocess
    owns = td is None
    td = td or tempfile.mkdtemp(prefix="easel_cmd_", dir=_spill_dir())
    t0 = time.time()
    try:
        base = fixture or _fixture(td).path
        doc = os.path.join(tempfile.mkdtemp(prefix="cmd_", dir=td), f"{name}.easel")
        shutil.copytree(base, doc)
        from core import Doc
        recs = Doc(doc).effective()[0]
        ctx = {"doc": doc, "tmp": td, "first": recs[0]["id"] if recs else "", "last": recs[-1]["id"] if recs else ""}
        def fill(c):
            for k, v in ctx.items(): c = c.replace("{" + k + "}", v)
            return c
        for fn, text in (ex.get("pre_files") or {}).items(): open(os.path.join(td, fn), "w").write(text)
        games = os.path.dirname(os.path.dirname(HERE))
        def go(line):
            return subprocess.run([sys.executable, os.path.join(HERE, "easel.py")] + shlex.split(fill(line)), capture_output=True, text=True, timeout=300, cwd=games)
        for line in ex.get("pre") or []: go(line)
        r = go(ex["cmd"])
        out = {"name": name, "kind": "command", "cmd": fill(ex["cmd"]), "exit": r.returncode, "seconds": round(time.time() - t0, 2)}
        verdict = None
        try: verdict = json.loads(r.stdout)
        except ValueError: pass
        out["result"] = verdict.get("result") if isinstance(verdict, dict) else None
        out["ok"] = (r.returncode in (0, 1) or (r.returncode == 2 and bool(ex.get("expect_fail")))) and (verdict is None or verdict.get("result") in ("PASS", "WARN", "FAIL", "ERROR", "REFUSED", None)) and (verdict is not None or len(r.stdout) > 20) and not (isinstance(verdict, dict) and verdict.get("result") == "ERROR")
        if not out["ok"]: out["error"] = (r.stdout[-300:] or r.stderr[-300:])
        return out
    except Exception as e:
        return {"name": name, "ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        if owns: shutil.rmtree(td, ignore_errors=True)


def _ensure_pre(e):
    pre = []
    if e.get("pre"): pre.append(e["pre"])
    return pre + list(e.get("extra", []))


def _apply_all(doc, ops):
    import core, ops as OPS, depend
    st = doc.state()
    for op in ops:
        if op.get("op") == "update":
            r = depend.update(doc, op)
            if r["result"] == "FAIL": raise core.BadOp(f"update failed: {json.dumps(r['problems'])[:300]}", "")
            st = doc.state(); continue
        rid = doc.next_id(op); st.op_problems = []
        OPS.apply(st, op, rid); doc.append(op, rid); st.key = core._h(st.key + rid)[:16]
    doc.snapshot(st, st.key)
    return st


def _digest(st):
    """what an op changed outside the layers: settings, palette, scene model, notes, anchors"""
    parts = []
    for k, v in sorted(vars(st).items()):
        if k in ("layers", "key", "applied", "op_info", "op_problems", "scene_state", "replayed", "frame", "active") or k.startswith("_"): continue
        try: parts.append((k, json.dumps(v, sort_keys=True, default=repr)[:3000]))
        except (TypeError, ValueError): parts.append((k, repr(v)[:500]))
    parts.append([(L.name, L.kind, L.blend, L.opacity) for L in st.layers])
    return hashlib.sha1(repr(parts).encode()).hexdigest()


def run_example(name, kind=None, td=None, with_update=True):
    """really run the example on a throwaway document -> {ok, seconds, ...}"""
    import core, ops as OPS, depend
    from core import BadOp, Doc
    kind = kind or ("gesture" if name in GESTURE_EXAMPLES and name not in EXAMPLES else "op")
    ex = EXAMPLES.get(name) if kind in ("op", "recipe") else GESTURE_EXAMPLES.get(name)
    if ex is None: return {"name": name, "ok": False, "error": f"no example for '{name}'"}
    owns = td is None
    td = td or tempfile.mkdtemp(prefix="easel_ex_", dir=_spill_dir())
    t0 = time.time()
    res = {"name": name, "kind": kind, "setup": ex["setup"]}
    try:
        d = Doc.create(os.path.join(td, f"ex_{name}_{os.getpid()}_{int(t0 * 1000)}"), ex.get("w", 400), ex.get("h", 400), 1, 1)
        setup = list(SETUPS[ex["setup"]])
        if ex.get("setup_extra"): setup = _merge_setups(setup, SETUPS[ex["setup_extra"]])
        pre = setup + _ensure_pre(ex)
        _apply_all(d, pre)
        before = _digest(d.state())
        st = _apply_all(d, [ex["op"]])
        rid = d.head
        rw = depend.res_of(st, rid)
        res["op_problems"] = [p.get("code") for p in (st.op_problems or [])][:6]
        res["writes"] = len(rw[1]) if rw else None
        res["items"] = sum(1 for L in st.layers for _ in core.raw_items(L))
        res["layers"] = len(st.layers)
        res["ok"] = (rw is None or len(rw[1]) > 0) or _digest(st) != before or ex["op"]["op"] == "update" or bool(ex.get("noop_ok"))
        if not res["ok"]: res["error"] = "the example ran but changed nothing"
        if with_update and ex.get("update") and res["ok"]:
            r = depend.update(d, dict(ex["update"], op="update"))
            res["update_result"] = r["result"]
            if r["result"] == "FAIL": res["ok"] = False; res["error"] = f"update failed: {r['problems'][0]['detail'][:200]}"
    except BadOp as e:
        res.update(ok=False, error=str(e), fix=e.fix)
    except Exception as e:
        res.update(ok=False, error=f"{type(e).__name__}: {e}")
    res["seconds"] = round(time.time() - t0, 2)
    if owns: shutil.rmtree(td, ignore_errors=True)
    return res


def _merge_setups(a, b):
    seen = {json.dumps(x, sort_keys=True) for x in a}
    return list(a) + [x for x in b if json.dumps(x, sort_keys=True) not in seen]


def coverage():
    """what lacks documentation or an example, generated fresh: the test fails on any of it"""
    idx = index()
    ops_list = [e for e in idx["ops"].values() if not e["internal"]]
    return {"ops": len(ops_list), "ops_undocumented": sorted(e["name"] for e in ops_list if not e["doc"]), "ops_without_example": sorted(e["name"] for e in ops_list if e["name"] not in EXAMPLES),
            "examples_for_missing_ops": sorted(k for k in EXAMPLES if k not in idx["ops"]), "stale_supplement": sorted(k for k in DOC_SUPPLEMENT if idx["ops"].get(k, {}).get("doc_from") != "schema.DOC_SUPPLEMENT"),
            "gestures_without_example": sorted(k for k in idx["gestures"] if k not in GESTURE_EXAMPLES), "views_without_help": sorted(v for v in _all_views() if v not in VIEW_HELP), "help_for_missing_views": sorted(v for v in VIEW_HELP if v not in _all_views())}


def _all_views():
    import look
    return tuple(look.VIEWS) + tuple(look.INSPECT_VIEWS)


def recipe_targets_live():
    """every recipe named by the subject table is a real op"""
    idx = index()
    return sorted({r for rs in SUBJECT_RECIPES.values() for r in rs if r not in idx["ops"]})
