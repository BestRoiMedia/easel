"""easel curves: a pure Bezier curve kernel (spec section 8, build phase 4).

Nothing here touches a document, a canvas or ops. Everything takes and returns plain JSON-able PATH dicts:

    {"type": "path", "fill_rule": "evenodd",
     "subpaths": [{"closed": bool, "nodes": [
         {"id": "n1", "p": [x, y], "in": [dx, dy] | null, "out": [dx, dy] | null,
          "join": "smooth|corner|cusp|symmetric"}]}]}

Conventions
  * `in` / `out` are offsets from `p`. A segment runs from node a to the next node b. Both handles null is a line,
    otherwise a cubic with control points a.p + a.out and b.p + b.in (a null handle counts as a zero offset).
  * A quadratic keeps its kind and its one original control point on the node that starts the segment:
    `"seg": "quad", "q": [dx, dy]` (offset from that node). a.out and b.in are also filled with the exact degree-elevated
    cubic handles so a reader that only knows cubics draws the same curve; `q` is authoritative and is never lost.
  * Joins: smooth = handles collinear; symmetric = collinear and equal length; corner = a hard vertex with at most one
    handle; cusp = a hard vertex with two independent handles. Corner and cusp impose no constraint.
  * All edits are pure: they return a new PATH and leave node ids of surviving nodes alone.
  * Results of booleans keep the original control points of every source segment that survives whole. A segment that
    is cut is the exact sub-curve (de Casteljau). Offsets, outlines and ribbons are least-squares cubic fits.

Tolerances are fixed drawing units, never pixels: FLATTEN_TOL for flattening (results rounded to 1e-3), GRID (1e-3) for
snap-rounded overlay, MIN_AREA below which a boolean/offset island or hole is dropped and reported. Every algorithm is
deterministic: no randomness, no set iteration, no dependence on hash order.
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.strtree import STRtree

FLATTEN_TOL = 0.05   # max chord error of flatten(), drawing units
ROUND_DIGITS = 3     # flattened output is rounded to 1e-3
GRID = 1e-3          # overlay precision grid; matches the flatten rounding
FIT_TOL = 0.05       # max error of cubic fits used by offset/ribbon
MIN_AREA = 0.02      # islands and holes smaller than this are dropped by booleans and offsets, and reported
MAX_STEPS = 2048     # hard cap of flatten steps on one segment
JOINS = ("smooth", "corner", "cusp", "symmetric")
EPS = 1e-12


class CurveError(ValueError):
    """Malformed path or a request that cannot be satisfied."""


# ----------------------------------------------------------------------------------------------- small vector helpers
def _add(a, b): return (a[0] + b[0], a[1] + b[1])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1])
def _mul(a, s): return (a[0] * s, a[1] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1]
def _cross(a, b): return a[0] * b[1] - a[1] * b[0]
def _len(a): return math.hypot(a[0], a[1])
def _lerp(a, b, t): return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _unit(a, fallback=(0.0, 0.0)):
    n = _len(a)
    return (a[0] / n, a[1] / n) if n > EPS else fallback


def _vec(v): return None if v is None else [float(v[0]), float(v[1])]


# ------------------------------------------------------------------------------------------------------------ segments
class Seg:
    """One line, quadratic or cubic segment; `pts` holds its 2, 3 or 4 absolute control points."""
    __slots__ = ("kind", "pts")
    _N = {"line": 2, "quad": 3, "cubic": 4}

    def __init__(self, kind, pts):
        if kind not in self._N or len(pts) != self._N[kind]:
            raise CurveError(f"bad segment {kind} with {len(pts)} points")
        self.kind = kind
        self.pts = tuple((float(p[0]), float(p[1])) for p in pts)

    def __eq__(self, o): return isinstance(o, Seg) and self.kind == o.kind and self.pts == o.pts
    def __hash__(self): return hash((self.kind, self.pts))
    def __repr__(self): return f"Seg({self.kind!r}, {self.pts!r})"

    @property
    def start(self): return self.pts[0]
    @property
    def end(self): return self.pts[-1]

    def point(self, t):
        q = list(self.pts)
        while len(q) > 1: q = [_lerp(q[i], q[i + 1], t) for i in range(len(q) - 1)]
        return q[0]

    def _hodograph(self, order=1):
        q, deg = list(self.pts), len(self.pts) - 1
        factor = 1.0
        for _ in range(order):
            if deg == 0: return [(0.0, 0.0)]
            q = [_sub(q[i + 1], q[i]) for i in range(deg)]
            factor *= deg
            deg -= 1
        return [_mul(c, factor) for c in q]

    def deriv(self, t, order=1):
        q = self._hodograph(order)
        while len(q) > 1: q = [_lerp(q[i], q[i + 1], t) for i in range(len(q) - 1)]
        return q[0]

    def tangent(self, t):
        """Unit tangent in the direction of travel. Falls through degenerate zero-speed points to higher derivatives,
        then the chord. Returns (0, 0) only when the whole segment is a single point."""
        d = self.deriv(t, 1)
        if _len(d) > 1e-9: return _unit(d)
        d2 = self.deriv(t, 2)
        if _len(d2) > 1e-9: return _unit(_mul(d2, -1.0 if t >= 1.0 - 1e-9 else 1.0))
        d3 = self.deriv(t, 3)
        if _len(d3) > 1e-9: return _unit(d3)
        return _unit(_sub(self.end, self.start))

    def normal(self, t):
        u = self.tangent(t)
        return (-u[1], u[0])

    def curvature(self, t):
        """Signed curvature; +inf/-inf at a true zero-speed cusp with bending, 0.0 where the segment is straight."""
        d1, d2 = self.deriv(t, 1), self.deriv(t, 2)
        speed = _len(d1)
        if speed <= 1e-9:
            c = _cross(d2, self.deriv(t, 3))
            return 0.0 if abs(c) <= 1e-9 else math.copysign(math.inf, c)
        return _cross(d1, d2) / speed ** 3

    def split(self, t):
        """De Casteljau split. A quadratic splits into two quadratics, a line into two lines."""
        rows = [list(self.pts)]
        while len(rows[-1]) > 1:
            r = rows[-1]
            rows.append([_lerp(r[i], r[i + 1], t) for i in range(len(r) - 1)])
        return Seg(self.kind, [r[0] for r in rows]), Seg(self.kind, [r[-1] for r in reversed(rows)])

    def sub(self, t0, t1):
        if t0 <= 0.0 and t1 >= 1.0: return self
        s = self
        if t1 < 1.0: s = s.split(t1)[0]
        if t0 > 0.0: s = s.split(t0 / t1)[1] if t1 > 0 else s
        return s

    def reversed(self): return Seg(self.kind, tuple(reversed(self.pts)))

    def cubic_pts(self):
        """The four control points of the identical curve as a cubic."""
        p = self.pts
        if self.kind == "cubic": return p
        if self.kind == "line": return (p[0], _lerp(p[0], p[1], 1 / 3), _lerp(p[0], p[1], 2 / 3), p[1])
        return (p[0], _lerp(p[0], p[1], 2 / 3), _lerp(p[2], p[1], 2 / 3), p[2])

    def bounds(self):
        """Exact (minx, miny, maxx, maxy) from the derivative roots."""
        ends = [self.start, self.end]
        xs, ys = [p[0] for p in ends], [p[1] for p in ends]
        for axis, out in ((0, xs), (1, ys)):
            for t in self._extrema(axis):
                out.append(self.point(t)[axis])
        return (min(xs), min(ys), max(xs), max(ys))

    def _extrema(self, axis):
        v = [p[axis] for p in self.pts]
        if self.kind == "quad":
            den = v[0] - 2 * v[1] + v[2]
            if abs(den) < 1e-15: return []
            t = (v[0] - v[1]) / den
            return [t] if 0 < t < 1 else []
        if self.kind == "line": return []
        a0, a1, a2 = v[1] - v[0], v[2] - v[1], v[3] - v[2]
        a, b, c = a0 - 2 * a1 + a2, 2 * (a1 - a0), a0
        if abs(a) < 1e-14:
            if abs(b) < 1e-14: return []
            t = -c / b
            return [t] if 0 < t < 1 else []
        disc = b * b - 4 * a * c
        if disc < 0: return []
        s = math.sqrt(disc)
        q = -0.5 * (b + math.copysign(s, b))
        roots = [q / a] + ([c / q] if abs(q) > 1e-14 else [])
        return [t for t in roots if 0 < t < 1]

    def length(self):
        """Arc length by 5-point Gauss-Legendre on eight equal spans."""
        if self.kind == "line": return _len(_sub(self.end, self.start))
        total = 0.0
        for k in range(8):
            a, h = k / 8, 1 / 16
            for x, w in _GL5:
                total += w * h * _len(self.deriv(a + h * (x + 1)))
        return total

    def steps(self, tol):
        """Number of uniform parameter steps that keeps the chord error below tol (Wang's bound); depends only on geometry."""
        if self.kind == "line": return 1
        p = self.pts
        m = max(_len((p[i][0] - 2 * p[i + 1][0] + p[i + 2][0], p[i][1] - 2 * p[i + 1][1] + p[i + 2][1])) for i in range(len(p) - 2))
        d = len(p) - 1
        return min(MAX_STEPS, max(1, math.ceil(math.sqrt(d * (d - 1) / 8.0 * m / tol))))

    def samples(self, n):
        return [self.point(k / n) for k in range(n + 1)]


_GL5 = ((-0.9061798459386640, 0.2369268850561891), (-0.5384693101056831, 0.4786286704993665), (0.0, 0.5688888888888889),
        (0.5384693101056831, 0.4786286704993665), (0.9061798459386640, 0.2369268850561891))


# ------------------------------------------------------------------------------------------------- path construction
def node(id, p, in_=None, out=None, join="corner", **extra):
    return {"id": str(id), "p": [float(p[0]), float(p[1])], "in": _vec(in_), "out": _vec(out), "join": join, **extra}


def path(subpaths=None, fill_rule="evenodd"):
    return {"type": "path", "subpaths": list(subpaths or []), "fill_rule": fill_rule}


def subpath(nodes, closed=False): return {"closed": bool(closed), "nodes": list(nodes)}


def from_segments(segs, closed=False, joins=None):
    """Build a one-subpath PATH from connected Segs. joins (optional) gives one join per node."""
    sp = _nodes_from_segs(list(segs), closed, joins, _Ids(set()))
    return normalize(path([sp]))


class _Ids:
    def __init__(self, used, reserved=()):
        self.used, self.reserved, self.k = set(used), set(reserved), 0

    def fresh(self, prefix="n"):
        while True:
            self.k += 1
            c = f"{prefix}{self.k}"
            if c not in self.used and c not in self.reserved:
                self.used.add(c)
                return c

    def claim(self, wanted):
        if wanted is not None and wanted not in self.used:
            self.used.add(wanted)
            return wanted
        return self.fresh()


def _nodes_from_segs(segs, closed, joins, ids):
    """Turn connected segments into nodes. A closed list wraps its last segment's end onto the first start."""
    n = len(segs)
    nodes = []
    count = n if closed else n + 1
    for i in range(count):
        s_out = segs[i] if i < n else None
        s_in = segs[i - 1] if i > 0 else (segs[-1] if closed else None)
        at = s_out.start if s_out is not None else s_in.end
        nodes.append(node(ids.fresh(), at, _in_handle(s_in), _out_handle(s_out), joins[i] if joins else "corner"))
        if s_out is not None and s_out.kind == "quad":
            nodes[-1]["seg"], nodes[-1]["q"] = "quad", [s_out.pts[1][0] - at[0], s_out.pts[1][1] - at[1]]
    return subpath(nodes, closed)


def _out_handle(s):
    if s is None or s.kind == "line": return None
    return list(_sub(s.cubic_pts()[1], s.start))


def _in_handle(s):
    if s is None or s.kind == "line": return None
    return list(_sub(s.cubic_pts()[2], s.end))


def _next(i, n, closed):
    if i + 1 < n: return i + 1
    return 0 if closed else None


def _prev(i, n, closed):
    if i > 0: return i - 1
    return n - 1 if closed else None


def _seg_of(a, b):
    if a.get("seg") == "quad":
        return Seg("quad", (a["p"], _add(a["p"], a["q"]), b["p"]))
    if a.get("out") is None and b.get("in") is None:
        return Seg("line", (a["p"], b["p"]))
    c1 = _add(a["p"], a["out"] if a.get("out") is not None else (0.0, 0.0))
    c2 = _add(b["p"], b["in"] if b.get("in") is not None else (0.0, 0.0))
    return Seg("cubic", (a["p"], c1, c2, b["p"]))


def segments(p, sub=0):
    """The Segs of one subpath in node order. A closed subpath includes the closing segment."""
    sp = p["subpaths"][sub]
    ns = sp["nodes"]
    n = len(ns)
    if n < 2: return []
    return [_seg_of(ns[i], ns[(i + 1) % n]) for i in range(n if sp["closed"] else n - 1)]


def _sync_quads(p):
    """Rewrite the elevated cubic handles of every quadratic from its authoritative control point."""
    for sp in p["subpaths"]:
        ns, n = sp["nodes"], len(sp["nodes"])
        for i, a in enumerate(ns):
            if a.get("seg") != "quad": continue
            j = _next(i, n, sp["closed"])
            if j is None or n < 2:
                a.pop("seg", None); a.pop("q", None); continue
            b = ns[j]
            a["out"] = [a["q"][0] * 2 / 3, a["q"][1] * 2 / 3]
            b["in"] = [(a["p"][0] + a["q"][0] - b["p"][0]) * 2 / 3, (a["p"][1] + a["q"][1] - b["p"][1]) * 2 / 3]
    return p


def normalize(p):
    """Deep copy with defaults filled: type, fill_rule, closed, node ids, join and elevated quadratic handles."""
    if not isinstance(p, dict) or "subpaths" not in p:
        raise CurveError("a PATH needs a subpaths list")
    out = copy.deepcopy(p)
    out["type"] = "path"
    out.setdefault("fill_rule", "evenodd")
    if out["fill_rule"] not in ("evenodd", "nonzero"):
        raise CurveError(f"unknown fill_rule {out['fill_rule']!r}")
    used = {str(n["id"]) for sp in out["subpaths"] for n in sp.get("nodes", []) if n.get("id") is not None}
    ids = _Ids(used)
    for sp in out["subpaths"]:
        sp["closed"] = bool(sp.get("closed", False))
        sp.setdefault("nodes", [])
        for n in sp["nodes"]:
            if n.get("id") is None: n["id"] = ids.fresh()
            n["id"] = str(n["id"])
            n["p"] = [float(n["p"][0]), float(n["p"][1])]
            n["in"], n["out"] = _vec(n.get("in")), _vec(n.get("out"))
            n.setdefault("join", "corner")
    return _sync_quads(out)


def validate(p):
    """Return a list of human-readable problems ([] when the PATH is well formed)."""
    problems = []
    if not isinstance(p, dict) or p.get("type") != "path": problems.append("type must be 'path'")
    if not isinstance(p, dict) or not isinstance(p.get("subpaths"), list): return problems + ["subpaths must be a list"]
    if p.get("fill_rule", "evenodd") not in ("evenodd", "nonzero"): problems.append(f"unknown fill_rule {p.get('fill_rule')!r}")
    seen = set()
    for si, sp in enumerate(p["subpaths"]):
        if not isinstance(sp.get("closed"), bool): problems.append(f"subpath {si}: closed must be a bool")
        ns = sp.get("nodes") or []
        if len(ns) == 0: problems.append(f"subpath {si}: no nodes")
        for n in ns:
            nid = n.get("id")
            if nid is None: problems.append(f"subpath {si}: node without id")
            elif nid in seen: problems.append(f"duplicate node id {nid!r}")
            seen.add(nid)
            if n.get("join") not in JOINS: problems.append(f"node {nid}: unknown join {n.get('join')!r}")
            for key in ("p", "in", "out", "q"):
                v = n.get(key)
                if v is None:
                    if key == "p": problems.append(f"node {nid}: missing p")
                    continue
                if len(v) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
                    problems.append(f"node {nid}: {key} is not a finite pair: {v!r}")
            if n.get("seg") not in (None, "quad"): problems.append(f"node {nid}: unknown seg kind {n.get('seg')!r}")
            if n.get("seg") == "quad" and n.get("q") is None: problems.append(f"node {nid}: quad without q")
    return problems


def find_node(p, nid):
    """(subpath index, node index, node) for an id; raises CurveError when the id is unknown."""
    for si, sp in enumerate(p["subpaths"]):
        for i, n in enumerate(sp["nodes"]):
            if n["id"] == nid: return si, i, n
    raise CurveError(f"no node {nid!r}")


def node_ids(p): return [n["id"] for sp in p["subpaths"] for n in sp["nodes"]]


def all_segments(p):
    """Every segment as (subpath, segment index, Seg)."""
    return [(si, i, s) for si in range(len(p["subpaths"])) for i, s in enumerate(segments(p, si))]


# ------------------------------------------------------------------------------------------------------- SVG path data
_TOKEN = re.compile(r"([MmLlHhVvCcSsQqTtZz])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|([,\s]+)|(.)")


def parse_svg(d, infer=True, angle_tol=2.0):
    """Parse SVG path data (M L H V C S Q T Z, absolute or relative) into a PATH without sampling.

    Every coordinate is retained. A subpath of only a moveto is dropped. Elliptical arcs are refused: they have no
    control points to retain."""
    toks = []
    for m in _TOKEN.finditer(d):
        if m.group(1): toks.append(m.group(1))
        elif m.group(2): toks.append(float(m.group(2)))
        elif m.group(4): raise CurveError(f"bad SVG path character {m.group(4)!r} at offset {m.start()}")
    subs, cur_nodes, ids = [], [], _Ids(set())
    i, cmd, cur, start, last_c, last_q = 0, None, (0.0, 0.0), (0.0, 0.0), None, None

    def need(n):
        nonlocal i
        if i + n > len(toks) or not all(isinstance(x, float) for x in toks[i:i + n]):
            raise CurveError(f"SVG command {cmd!r} expects {n} numbers at token {i}")
        v = toks[i:i + n]
        i += n
        return v

    def begin(p):
        nonlocal cur_nodes
        if len(cur_nodes) > 1: subs.append(subpath(cur_nodes, False))
        cur_nodes = [node(ids.fresh(), p)]

    def add(p):
        cur_nodes.append(node(ids.fresh(), p))
        return cur_nodes[-1]

    if toks and toks[0] not in ("M", "m"):
        raise CurveError("SVG path data must start with a moveto")
    while i < len(toks):
        if isinstance(toks[i], str):
            cmd = toks[i]; i += 1
        elif cmd is None or cmd in "Zz":
            raise CurveError(f"number without an SVG command at token {i}")
        elif cmd == "M": cmd = "L"
        elif cmd == "m": cmd = "l"
        rel = cmd.islower()
        up = cmd.upper()
        off = cur if rel else (0.0, 0.0)
        if up == "Z":
            if len(cur_nodes) > 1:
                first, last = cur_nodes[0], cur_nodes[-1]
                if _len(_sub(first["p"], last["p"])) < 1e-9:
                    first["in"] = last["in"]
                    cur_nodes.pop()
                if len(cur_nodes) > 1: subs.append(subpath(cur_nodes, True))
            cur_nodes = []
            cur = start
            last_c = last_q = None
            continue
        if not cur_nodes and up != "M":  # drawing straight after Z continues from the start point
            cur_nodes = [node(ids.fresh(), cur)]
        if up == "M":
            x, y = need(2)
            cur = start = _add(off, (x, y))
            begin(cur)
            last_c = last_q = None
        elif up in "LHV":
            if up == "L":
                x, y = need(2); p = _add(off, (x, y))
            elif up == "H":
                x = need(1)[0]; p = (x + (cur[0] if rel else 0.0), cur[1])
            else:
                y = need(1)[0]; p = (cur[0], y + (cur[1] if rel else 0.0))
            add(p)
            cur, last_c, last_q = p, None, None
        elif up in "CS":
            if up == "C":
                v = need(6); c1 = _add(off, v[:2]); c2 = _add(off, v[2:4]); p = _add(off, v[4:6])
            else:
                v = need(4)
                c1 = _sub(_mul(cur, 2), last_c) if last_c else cur
                c2 = _add(off, v[:2]); p = _add(off, v[2:4])
            cur_nodes[-1]["out"] = list(_sub(c1, cur))
            n = add(p)
            n["in"] = list(_sub(c2, p))
            cur, last_c, last_q = p, c2, None
        elif up in "QT":
            if up == "Q":
                v = need(4); q = _add(off, v[:2]); p = _add(off, v[2:4])
            else:
                v = need(2)
                q = _sub(_mul(cur, 2), last_q) if last_q else cur
                p = _add(off, v[:2])
            a = cur_nodes[-1]
            a["seg"], a["q"] = "quad", list(_sub(q, cur))
            add(p)
            cur, last_c, last_q = p, None, q
        else:
            raise CurveError(f"unsupported SVG command {cmd!r}")
    if len(cur_nodes) > 1: subs.append(subpath(cur_nodes, False))
    out = _sync_quads(path(subs))
    return infer_joins(out, angle_tol) if infer else out


def _num(v, precision):
    if precision is None:
        return repr(int(v)) if float(v).is_integer() and abs(v) < 1e15 else repr(float(v))
    s = f"{v:.{precision}f}"
    if "." in s: s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def to_svg(p, precision=None):
    """SVG path data with one command per original segment: L, Q (quadratics stay Q) or C. A closing straight segment
    is implicit in Z. precision=None writes the shortest exact float, so nothing is lost."""
    out = []

    def pt(q): return f"{_num(q[0], precision)} {_num(q[1], precision)}"

    for si, sp in enumerate(p["subpaths"]):
        ns = sp["nodes"]
        if not ns: continue
        out.append("M " + pt(ns[0]["p"]))
        segs = segments(p, si)
        if sp["closed"] and segs and segs[-1].kind == "line" and len(segs) > 1:
            segs = segs[:-1]  # Z draws it
        for s in segs:
            if s.kind == "line": out.append("L " + pt(s.end))
            elif s.kind == "quad": out.append(f"Q {pt(s.pts[1])} {pt(s.end)}")
            else: out.append(f"C {pt(s.pts[1])} {pt(s.pts[2])} {pt(s.end)}")
        if sp["closed"]: out.append("Z")
    return " ".join(out)


# ------------------------------------------------------------------------------------------------- joins and handles
def _side_tangents(p, si, i):
    """(in_dir, out_dir) effective directions pointing away from the node along each side, or None for a missing side."""
    sp = p["subpaths"][si]
    ns, n = sp["nodes"], len(sp["nodes"])
    j, k = _next(i, n, sp["closed"]), _prev(i, n, sp["closed"])
    in_dir = None if k is None else _mul(_seg_of(ns[k], ns[i]).tangent(1.0), -1.0)
    out_dir = None if j is None else _seg_of(ns[i], ns[j]).tangent(0.0)
    return in_dir, out_dir


def infer_joins(p, angle_tol=2.0):
    """Name every node's join from its geometry. Tangent-continuous nodes become smooth or symmetric; two independent
    handles become cusp; anything else (line vertices, path ends) becomes corner."""
    out = normalize(p)
    ctol = math.sin(math.radians(angle_tol))
    for si, sp in enumerate(out["subpaths"]):
        for i, nd in enumerate(sp["nodes"]):
            a, b = _side_tangents(out, si, i)
            nd["join"] = "corner"
            if a is None or b is None or (nd["in"] is None and nd["out"] is None): continue
            has_both = nd["in"] is not None and nd["out"] is not None and _len(nd["in"]) > 1e-9 and _len(nd["out"]) > 1e-9
            collinear = abs(_cross(a, b)) <= ctol and _dot(a, b) < 0
            if collinear:
                same = has_both and abs(_len(nd["in"]) - _len(nd["out"])) <= 0.01 * max(_len(nd["in"]), _len(nd["out"]))
                nd["join"] = "symmetric" if same else "smooth"
            elif has_both:
                nd["join"] = "cusp"
    return out


def _write_handle(p, si, i, side, vec):
    """Set a node handle and keep the quadratic control point in step (the segment stays quadratic)."""
    sp = p["subpaths"][si]
    ns, n = sp["nodes"], len(sp["nodes"])
    nd = ns[i]
    vec = _vec(vec)
    if side == "out":
        if nd.get("seg") == "quad" and vec is not None:
            nd["q"] = [vec[0] * 1.5, vec[1] * 1.5]
        nd["out"] = vec
    else:
        k = _prev(i, n, sp["closed"])
        if k is not None and ns[k].get("seg") == "quad" and vec is not None:
            ns[k]["q"] = [nd["p"][0] + vec[0] * 1.5 - ns[k]["p"][0], nd["p"][1] + vec[1] * 1.5 - ns[k]["p"][1]]
        nd["in"] = vec


def _enforce_node(p, si, i, pivot=None):
    """Apply a node's join constraint. `pivot` names the handle to keep ('in'/'out'); None splits the difference."""
    sp = p["subpaths"][si]
    nd = sp["nodes"][i]
    if nd["join"] not in ("smooth", "symmetric"): return
    hi, ho = nd["in"], nd["out"]
    a, b = _side_tangents(p, si, i)
    if a is None or b is None: return
    live_i = hi is not None and _len(hi) > 1e-9
    live_o = ho is not None and _len(ho) > 1e-9
    if live_i and live_o:
        if pivot == "out": direction = _unit(ho)
        elif pivot == "in": direction = _mul(_unit(hi), -1.0)
        else:
            direction = _unit(_sub(_unit(ho), _unit(hi)))
            if _len(direction) < 1e-9: direction = _unit(ho)
        li, lo = _len(hi), _len(ho)
        if nd["join"] == "symmetric":
            if pivot == "out": li = lo
            elif pivot == "in": lo = li
            else: li = lo = (li + lo) / 2
        _write_handle(p, si, i, "out", _mul(direction, lo))
        _write_handle(p, si, i, "in", _mul(direction, -li))
    elif live_o and not live_i:  # the in side is a line (or a null handle): align the out handle to it
        _write_handle(p, si, i, "out", _mul(_mul(a, -1.0), _len(ho)))
    elif live_i and not live_o:
        _write_handle(p, si, i, "in", _mul(_mul(b, -1.0), _len(hi)))


def enforce_joins(p, ids=None):
    """Return a copy where every smooth and symmetric node (or just `ids`) satisfies its constraint."""
    out = normalize(p)
    for si, sp in enumerate(out["subpaths"]):
        for i, nd in enumerate(sp["nodes"]):
            if ids is None or nd["id"] in ids: _enforce_node(out, si, i)
    return _sync_quads(out)


def join_residuals(p):
    """{node id: angular error in degrees} of every smooth and symmetric node; symmetric also checks handle length."""
    res = {}
    for si, sp in enumerate(p["subpaths"]):
        for i, nd in enumerate(sp["nodes"]):
            if nd["join"] not in ("smooth", "symmetric"): continue
            a, b = _side_tangents(p, si, i)
            if a is None or b is None: continue
            err = math.degrees(math.atan2(abs(_cross(a, b)), max(-_dot(a, b), 1e-12)))
            if nd["join"] == "symmetric" and nd["in"] and nd["out"] and abs(_len(nd["in"]) - _len(nd["out"])) > 1e-6:
                err = max(err, 180.0)
            res[nd["id"]] = err
    return res


def set_join(p, nid, join):
    if join not in JOINS: raise CurveError(f"unknown join {join!r}")
    out = normalize(p)
    si, i, nd = find_node(out, nid)
    nd["join"] = join
    _enforce_node(out, si, i)
    return _sync_quads(out)


def set_handle(p, nid, side, vec, enforce=True):
    """Set one handle. A smooth or symmetric node turns its other handle to follow; corner and cusp do not."""
    if side not in ("in", "out"): raise CurveError(f"side must be in or out, got {side!r}")
    out = normalize(p)
    si, i, nd = find_node(out, nid)
    _write_handle(out, si, i, side, vec)
    if enforce: _enforce_node(out, si, i, pivot=side)
    return _sync_quads(out)


def move_node(p, nid, delta, constraints=None):
    """Translate one node with its handles. Quadratic control points of the segment ending here stay put. Any
    constraints are re-solved afterwards, so a constrained tangent survives edits to its neighbours."""
    out = normalize(p)
    _, _, nd = find_node(out, nid)
    nd["p"] = [nd["p"][0] + delta[0], nd["p"][1] + delta[1]]
    _sync_quads(out)
    return apply_constraints(out, constraints) if constraints else out


def set_point(p, nid, at, constraints=None):
    _, _, nd = find_node(p, nid)
    return move_node(p, nid, (at[0] - nd["p"][0], at[1] - nd["p"][1]), constraints)


def reverse(p):
    """Reverse every subpath's direction. A closed subpath stays anchored at its first node; ids and joins stay with their
    nodes, and a quadratic moves its control point onto the node that now starts it."""
    src = normalize(p)
    subs = []
    for sp in src["subpaths"]:
        ns, n = sp["nodes"], len(sp["nodes"])
        order = list(range(n - 1, -1, -1)) if not sp["closed"] else [0] + list(range(n - 1, 0, -1))
        nodes = {}
        for idx in order:
            old = ns[idx]
            nodes[idx] = {"id": old["id"], "p": list(old["p"]), "in": _vec(old["out"]), "out": _vec(old["in"]), "join": old["join"]}
        for idx, old in enumerate(ns):
            if old.get("seg") != "quad": continue
            j = _next(idx, n, sp["closed"])
            nodes[j]["seg"] = "quad"
            nodes[j]["q"] = [old["p"][0] + old["q"][0] - ns[j]["p"][0], old["p"][1] + old["q"][1] - ns[j]["p"][1]]
        subs.append(subpath([nodes[i] for i in order], sp["closed"]))
    return _sync_quads(path(subs, src["fill_rule"]))


def transform(p, m):
    """Apply the affine (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f. Handles and quadratic controls map linearly."""
    a, b, c, d, e, f = m
    out = normalize(p)
    for sp in out["subpaths"]:
        for nd in sp["nodes"]:
            x, y = nd["p"]
            nd["p"] = [a * x + c * y + e, b * x + d * y + f]
            for key in ("in", "out", "q"):
                v = nd.get(key)
                if v is not None: nd[key] = [a * v[0] + c * v[1], b * v[0] + d * v[1]]
    return _sync_quads(out)


def translate(p, dx, dy): return transform(p, (1, 0, 0, 1, dx, dy))


def insert_node(p, sub, seg, t, id=None):
    """Split one segment at t. The curve's shape is unchanged; a quadratic stays two quadratics. Returns (path, new id)."""
    out = normalize(p)
    sp = out["subpaths"][sub]
    ns, n = sp["nodes"], len(sp["nodes"])
    if not 0 < t < 1: raise CurveError("insert_node needs 0 < t < 1")
    a, b = ns[seg], ns[(seg + 1) % n]
    s = _seg_of(a, b)
    left, right = s.split(t)
    nid = id or _Ids(set(node_ids(out))).fresh()
    new = node(nid, left.end, _in_handle(left), _out_handle(right), "smooth" if s.kind != "line" else "corner")
    if s.kind == "quad":
        a["q"] = list(_sub(left.pts[1], a["p"]))
        new["seg"], new["q"] = "quad", list(_sub(right.pts[1], left.end))
    elif s.kind == "cubic":
        a["out"] = _out_handle(left)
        b["in"] = _in_handle(right)
    ns.insert(seg + 1, new)
    return _sync_quads(out), nid


def delete_node(p, nid):
    """Remove a node and bridge its neighbours with the best single cubic that keeps the two outer tangents."""
    out = normalize(p)
    si, i, _ = find_node(out, nid)
    sp = out["subpaths"][si]
    ns, n = sp["nodes"], len(sp["nodes"])
    k, j = _prev(i, n, sp["closed"]), _next(i, n, sp["closed"])
    if k is None or j is None:
        del ns[i]
        if len(ns) >= 1 and j is None:
            ns[-1].pop("seg", None); ns[-1].pop("q", None); ns[-1]["out"] = None
        elif len(ns) >= 1:
            ns[0]["in"] = None
        return _sync_quads(out)
    if n <= (3 if sp["closed"] else 2): raise CurveError("deleting this node would leave no curve")
    s1, s2 = _seg_of(ns[k], ns[i]), _seg_of(ns[i], ns[j])
    merged = _merge_segs([s1, s2])[0]
    del ns[i]
    _store_seg(sp, k if k < i else k - 1, merged)
    return _sync_quads(out)


def _store_seg(sp, a_i, seg):
    """Write Seg into the nodes on either side of segment a_i (a_i -> a_i+1), keeping the node positions."""
    ns, n = sp["nodes"], len(sp["nodes"])
    a, b = ns[a_i], ns[(a_i + 1) % n]
    a.pop("seg", None); a.pop("q", None)
    a["out"], b["in"] = _out_handle(seg), _in_handle(seg)
    if seg.kind == "quad":
        a["seg"], a["q"] = "quad", list(_sub(seg.pts[1], seg.start))


def relax(p, amount=0.3, iterations=1, keep=()):
    """Smooth the drawing: smooth and symmetric nodes drift toward their neighbours; corner, cusp, ends and `keep` stay.
    Joins are re-enforced, so every node's join is still true afterwards."""
    out = normalize(p)
    for _ in range(iterations):
        for sp in out["subpaths"]:
            ns, n = sp["nodes"], len(sp["nodes"])
            if n < 3: continue
            moved = []
            for i, nd in enumerate(ns):
                j, k = _next(i, n, sp["closed"]), _prev(i, n, sp["closed"])
                if j is None or k is None or nd["join"] not in ("smooth", "symmetric") or nd["id"] in keep:
                    moved.append(nd["p"]); continue
                mid = _lerp(ns[k]["p"], ns[j]["p"], 0.5)
                moved.append(list(_lerp(nd["p"], mid, amount)))
            for nd, q in zip(ns, moved): nd["p"] = [q[0], q[1]]
    return enforce_joins(_sync_quads(out))


# ----------------------------------------------------------------------------------- tangent and curvature constraints
def seg_at_node(p, nid, side):
    """The Seg leaving ('out') or arriving at ('in') a node, or None at an open end."""
    si, i, _ = find_node(p, nid)
    sp = p["subpaths"][si]
    ns, n = sp["nodes"], len(sp["nodes"])
    other = _next(i, n, sp["closed"]) if side == "out" else _prev(i, n, sp["closed"])
    if other is None: return None
    return _seg_of(ns[i], ns[other]) if side == "out" else _seg_of(ns[other], ns[i])


def tangent_at(p, sub, seg, t): return segments(p, sub)[seg].tangent(t)
def curvature_at(p, sub, seg, t): return segments(p, sub)[seg].curvature(t)
def point_at(p, sub, seg, t): return segments(p, sub)[seg].point(t)


def node_tangent(p, nid, side="out"):
    """Unit direction of travel just after ('out') or just before ('in') a node; None at an open end."""
    s = seg_at_node(p, nid, side)
    if s is None: return None
    return s.tangent(0.0 if side == "out" else 1.0)


def node_curvature(p, nid, side="out"):
    s = seg_at_node(p, nid, side)
    if s is None: return None
    return s.curvature(0.0 if side == "out" else 1.0)


def set_tangent(p, nid, direction, side="both", length=None):
    """Point the handles along `direction` (direction of travel). Lengths are kept unless given. A line side becomes a
    cubic with third-chord handles. The node's join is left alone so a corner can still hold a tangent on one side."""
    out = normalize(p)
    si, i, nd = find_node(out, nid)
    sp = out["subpaths"][si]
    ns, n = sp["nodes"], len(sp["nodes"])
    u = _unit(direction)
    if _len(u) == 0: raise CurveError("tangent direction has no length")
    if side in ("both", "out"):
        j = _next(i, n, sp["closed"])
        if j is not None:
            current = nd["out"]
            cur_len = _len(current) if current is not None else 0.0
            L = length if length is not None else (cur_len if cur_len > 1e-9 else _seg_of(nd, ns[j]).length() / 3)
            _write_handle(out, si, i, "out", _mul(u, L))
    if side in ("both", "in"):
        k = _prev(i, n, sp["closed"])
        if k is not None:
            current = nd["in"]
            cur_len = _len(current) if current is not None else 0.0
            L = length if length is not None else (cur_len if cur_len > 1e-9 else _seg_of(ns[k], nd).length() / 3)
            _write_handle(out, si, i, "in", _mul(u, -L))
    return _sync_quads(out)


def set_curvature(p, nid, k, side="out"):
    """Make the curvature at one side of a node equal k by moving only the control points of that segment.

    The node's own tangent is untouched. The far handle slides along its own direction when it can, so the far tangent
    is kept too. A quadratic solves its control distance along the tangent and refuses a curvature of the wrong sign."""
    out = normalize(p)
    si, i, nd = find_node(out, nid)
    sp = out["subpaths"][si]
    ns, n = sp["nodes"], len(sp["nodes"])
    other = _next(i, n, sp["closed"]) if side == "out" else _prev(i, n, sp["closed"])
    if other is None: raise CurveError(f"node {nid} has no {side} segment")
    seg = _seg_of(nd, ns[other]) if side == "out" else _seg_of(ns[other], nd).reversed()
    target = k if side == "out" else -k
    if seg.kind == "quad":
        p0, q, p2 = seg.pts
        u = _unit(_sub(q, p0))
        c = _cross(u, _sub(p2, p0))
        if abs(target) < 1e-12 or c / target <= 0:
            raise CurveError(f"quadratic at {nid} cannot reach curvature {k}")
        L = math.sqrt(0.5 * c / target)
        new_q = _add(p0, _mul(u, L))
        owner = i if side == "out" else other
        ns[owner]["q"] = list(_sub(new_q, ns[owner]["p"]))
        return _sync_quads(out)
    p0, c1, c2, p3 = seg.cubic_pts()
    d1 = _sub(c1, p0)
    L = _len(d1)
    if L <= 1e-9: raise CurveError(f"node {nid} has no {side} tangent to hold a curvature on")
    want = 1.5 * target * L ** 3
    w = _unit(_sub(c2, p3))
    new_c2 = None
    if _len(w) > 0 and abs(_cross(d1, w)) > 1e-6 * L:
        s = (want - _cross(d1, _sub(p3, c1))) / _cross(d1, w)
        if s >= 0: new_c2 = _add(p3, _mul(w, s))
    if new_c2 is None:
        delta = (want - _cross(d1, _sub(c2, c1))) / L
        n_unit = (-d1[1] / L, d1[0] / L)
        new_c2 = _add(c2, _mul(n_unit, delta))
    if side == "out":
        nd["out"] = list(d1)
        ns[other]["in"] = list(_sub(new_c2, p3))
    else:
        nd["in"] = list(d1)
        ns[other]["out"] = list(_sub(new_c2, p3))
    return _sync_quads(out)


def apply_constraints(p, constraints, passes=3):
    """Re-solve constraints in order, tangents before curvature. Kinds:
       {"kind": "tangent", "node": id, "dir": [dx, dy], "side": "both|in|out"}
       {"kind": "curvature", "node": id, "k": value, "side": "out|in"}
       {"kind": "g2", "node": id}   (the out side matches the curvature of the in side)"""
    out = normalize(p)
    for _ in range(passes):
        for c in constraints:
            if c["kind"] == "tangent": out = set_tangent(out, c["node"], c["dir"], c.get("side", "both"))
        for c in constraints:
            if c["kind"] == "curvature": out = set_curvature(out, c["node"], c["k"], c.get("side", "out"))
            elif c["kind"] == "g2":
                k = node_curvature(out, c["node"], "in")
                if k is not None and math.isfinite(k): out = set_curvature(out, c["node"], k, "out")
    return out


def check_constraints(p, constraints, angle_tol=0.5, k_tol=1e-4):
    """One entry per constraint: {"ok": bool, "error": residual, "constraint": it}. Angle errors are degrees."""
    res = []
    for c in constraints:
        err = math.inf
        if c["kind"] == "tangent":
            sides = ("in", "out") if c.get("side", "both") == "both" else (c["side"],)
            errs = []
            u = _unit(c["dir"])
            for side in sides:
                t = node_tangent(p, c["node"], side)
                if t is not None: errs.append(math.degrees(math.atan2(abs(_cross(t, u)), _dot(t, u))))
            err = max(errs) if errs else math.inf
            ok = err <= angle_tol
        elif c["kind"] == "curvature":
            v = node_curvature(p, c["node"], c.get("side", "out"))
            err = abs(v - c["k"]) if v is not None else math.inf
            ok = err <= k_tol
        elif c["kind"] == "g2":
            a, b = node_curvature(p, c["node"], "in"), node_curvature(p, c["node"], "out")
            err = abs(a - b) if a is not None and b is not None else math.inf
            ok = err <= k_tol
        else:
            raise CurveError(f"unknown constraint kind {c['kind']!r}")
        res.append({"ok": bool(ok), "error": err, "constraint": c})
    return res


# ------------------------------------------------------------------------------------- shared endpoints and boundaries
def link_nodes(a, id_a, b, id_b):
    """A shared endpoint: node id_a of path a and node id_b of path b always sit on the same point."""
    return {"kind": "node", "a": [a, id_a], "b": [b, id_b]}


def link_boundary(a, ids_a, b, ids_b):
    """A shared boundary: consecutive nodes ids_a of path a and ids_b of path b trace the same curve, in the given
    order. The orders need not match the two paths' own directions."""
    if len(ids_a) != len(ids_b) or len(ids_a) < 2: raise CurveError("a boundary needs two equal id lists of at least 2 ids")
    return {"kind": "boundary", "a": [a, list(ids_a)], "b": [b, list(ids_b)]}


def _span_seg(p, si, i0, i1):
    """The Seg from node i0 to adjacent node i1, whichever way they run in the subpath."""
    sp = p["subpaths"][si]
    ns, n = sp["nodes"], len(sp["nodes"])
    if _next(i0, n, sp["closed"]) == i1: return _seg_of(ns[i0], ns[i1])
    if _prev(i0, n, sp["closed"]) == i1: return _seg_of(ns[i1], ns[i0]).reversed()
    raise CurveError(f"nodes {ns[i0]['id']} and {ns[i1]['id']} are not adjacent")


def _put_span_seg(p, si, i0, i1, seg):
    sp = p["subpaths"][si]
    n = len(sp["nodes"])
    if _next(i0, n, sp["closed"]) == i1:
        _store_seg(sp, i0, seg)
    elif _prev(i0, n, sp["closed"]) == i1:
        _store_seg(sp, i1, seg.reversed())
    else:
        raise CurveError("boundary nodes are not adjacent")


def _copy_boundary(src, ids_src, dst, ids_dst):
    locs_s = [find_node(src, i) for i in ids_src]
    locs_d = [find_node(dst, i) for i in ids_dst]
    for (_, _, s), (_, _, d) in zip(locs_s, locs_d):
        d["p"] = list(s["p"])
    for k in range(len(ids_src) - 1):
        (s_si, s0, _), (_, s1, _) = locs_s[k], locs_s[k + 1]
        (d_si, d0, _), (_, d1, _) = locs_d[k], locs_d[k + 1]
        _put_span_seg(dst, d_si, d0, d1, _span_seg(src, s_si, s0, s1))
    for (_, _, s), (_, _, d) in list(zip(locs_s, locs_d))[1:-1]:
        d["join"] = s["join"]
    _sync_quads(dst)


def propagate(paths, links, edited):
    """Copy shared geometry outward from path `edited` through the links, breadth first. Returns a new {name: PATH}."""
    out = {k: normalize(v) for k, v in paths.items()}
    done, queue = {edited}, [edited]
    while queue:
        name = queue.pop(0)
        for lk in links:
            for mine, other in ((lk["a"], lk["b"]), (lk["b"], lk["a"])):
                if mine[0] != name or other[0] in done: continue
                if lk["kind"] == "node":
                    _, _, s = find_node(out[name], mine[1])
                    _, _, d = find_node(out[other[0]], other[1])
                    d["p"] = list(s["p"])
                    _sync_quads(out[other[0]])
                else:
                    _copy_boundary(out[name], mine[1], out[other[0]], other[1])
                done.add(other[0])
                queue.append(other[0])
    return out


def move_shared(paths, links, name, nid, delta):
    """Move one node of one path and carry every linked endpoint and boundary along with it."""
    out = {k: normalize(v) for k, v in paths.items()}
    out[name] = move_node(out[name], nid, delta)
    return propagate(out, links, name)


def link_gaps(paths, links, samples=16):
    """Largest separation of each link, sampling along boundary curves. 0.0 means an exact match."""
    res = []
    for lk in links:
        pa, pb = paths[lk["a"][0]], paths[lk["b"][0]]
        gap = 0.0
        if lk["kind"] == "node":
            gap = _len(_sub(find_node(pa, lk["a"][1])[2]["p"], find_node(pb, lk["b"][1])[2]["p"]))
        else:
            la = [find_node(pa, i) for i in lk["a"][1]]
            lb = [find_node(pb, i) for i in lk["b"][1]]
            for k in range(len(la) - 1):
                sa = _span_seg(pa, la[k][0], la[k][1], la[k + 1][1])
                sb = _span_seg(pb, lb[k][0], lb[k][1], lb[k + 1][1])
                for q in range(samples + 1):
                    gap = max(gap, _len(_sub(sa.point(q / samples), sb.point(q / samples))))
        res.append({"gap": gap, "link": lk})
    return res


def find_links(paths, tol=1e-3):
    """Discover shared endpoints and boundaries between named paths: coincident nodes joined by matching segments
    become boundary links, remaining coincident nodes become node links. Order follows sorted names and node order."""
    names = sorted(paths)
    out = []
    for ia, a in enumerate(names):
        for b in names[ia + 1:]:
            pa, pb = paths[a], paths[b]
            pairs = {}
            for sa in pa["subpaths"]:
                for na in sa["nodes"]:
                    for sb in pb["subpaths"]:
                        for nb in sb["nodes"]:
                            if _len(_sub(na["p"], nb["p"])) <= tol and na["id"] not in pairs:
                                pairs[na["id"]] = nb["id"]
            used = set()
            for si, sp in enumerate(pa["subpaths"]):
                ns, n = sp["nodes"], len(sp["nodes"])
                edges = []
                for i in range(n if sp["closed"] else n - 1):
                    j = (i + 1) % n
                    ida, idb = ns[i]["id"], ns[j]["id"]
                    if ida in pairs and idb in pairs and _adjacent_match(pa, si, i, j, pb, pairs[ida], pairs[idb], tol):
                        edges.append(i)
                start = 0
                while start < len(edges):
                    end = start
                    while end + 1 < len(edges) and edges[end + 1] == edges[end] + 1: end += 1
                    chain = [edges[start]] + [e + 1 for e in edges[start:end + 1]]
                    ids_a = [ns[c % n]["id"] for c in chain]
                    ids_b = [pairs[i] for i in ids_a]
                    out.append(link_boundary(a, ids_a, b, ids_b))
                    used.update(ids_a)
                    start = end + 1
            for sp in pa["subpaths"]:
                for nd in sp["nodes"]:
                    if nd["id"] in pairs and nd["id"] not in used:
                        out.append(link_nodes(a, nd["id"], b, pairs[nd["id"]]))
    return out


def _adjacent_match(pa, si, i, j, pb, id0, id1, tol):
    sb, b0, _ = find_node(pb, id0)
    _, b1, _ = find_node(pb, id1)
    try:
        q = _span_seg(pb, sb, b0, b1)
    except CurveError:
        return False
    s = _seg_of(pa["subpaths"][si]["nodes"][i], pa["subpaths"][si]["nodes"][j])
    return max(_len(_sub(s.point(k / 8), q.point(k / 8))) for k in range(9)) <= tol


# ------------------------------------------------------------------------------------------------------------ flatten
class _Flat:
    __slots__ = ("src", "sid", "closed", "x", "seg", "t")

    def __init__(self, src, sid, closed, x, seg, t):
        self.src, self.sid, self.closed, self.x, self.seg, self.t = src, sid, closed, x, seg, t


def _flatten_sub(p, si, tol, src=0):
    sp = p["subpaths"][si]
    segs = segments(p, si)
    x, sg, ts = [], [], []
    last = None
    ns = sp["nodes"]
    if not segs:
        if ns: return _Flat(src, si, sp["closed"], [tuple(round(c, ROUND_DIGITS) for c in ns[0]["p"])], [0], [0.0])
        return _Flat(src, si, sp["closed"], [], [], [])
    for k, s in enumerate(segs):
        steps = s.steps(tol)
        for j in range(steps):
            q = s.point(j / steps)
            v = (round(q[0], ROUND_DIGITS) + 0.0, round(q[1], ROUND_DIGITS) + 0.0)
            if v != last:
                x.append(v); sg.append(k); ts.append(j / steps)
                last = v
    if not sp["closed"]:
        q = segs[-1].end
        v = (round(q[0], ROUND_DIGITS) + 0.0, round(q[1], ROUND_DIGITS) + 0.0)
        if v != last:
            x.append(v); sg.append(len(segs) - 1); ts.append(1.0)
    elif len(x) > 1 and x[0] == x[-1]:
        x.pop(); sg.pop(); ts.pop()
    return _Flat(src, si, sp["closed"], x, sg, ts)


def flatten(p, tol=FLATTEN_TOL):
    """Deterministic flattening: [{"closed": bool, "points": [[x, y], ...]}, ...], one entry per subpath.

    Fixed tolerance in drawing units, independent of any raster scale. Coordinates are rounded to 1e-3 with consecutive
    duplicates removed. A closed subpath does not repeat its first point."""
    q = normalize(p)
    return [{"closed": f.closed, "points": [list(v) for v in f.x]}
            for f in (_flatten_sub(q, si, tol) for si in range(len(q["subpaths"])))]


def to_poly(p, tol=FLATTEN_TOL, sub=0):
    """A pen `poly` SHAPE for one subpath (pen polys are a single ring)."""
    return {"type": "poly", "points": flatten(p, tol)[sub]["points"]}


def to_pen_shape(p, tol=FLATTEN_TOL):
    """A pen SHAPE for the filled area of a PATH: one poly, or a union of polys with holes cut by difference."""
    g = to_shapely(p, tol)
    polys = sorted(_polys(g), key=_poly_key)
    if not polys: return None

    def ring(r): return {"type": "poly", "points": [[round(c[0], ROUND_DIGITS), round(c[1], ROUND_DIGITS)] for c in r.coords[:-1]]}

    def one(poly):
        if not poly.interiors: return ring(poly.exterior)
        return {"type": "difference", "of": [ring(poly.exterior)] + [ring(h) for h in poly.interiors]}

    return one(polys[0]) if len(polys) == 1 else {"type": "union", "of": [one(x) for x in polys]}


# ----------------------------------------------------------------------------------------------- shapely conversions
def _polys(g):
    if g is None or g.is_empty: return []
    if g.geom_type == "Polygon": return [g]
    if g.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [x for sub in g.geoms for x in _polys(sub)]
    return []


def _poly_key(g):
    b = g.bounds
    return (round(b[0], 6), round(b[1], 6), round(b[2], 6), round(b[3], 6), round(g.area, 6))


def _winding(px, py, ring):
    """(crossings, winding) of one point against one ring given as an N x 2 array without a repeated end."""
    a, b = ring, np.roll(ring, -1, axis=0)
    y0, y1, x0, x1 = a[:, 1], b[:, 1], a[:, 0], b[:, 0]
    up = (y0 <= py) & (y1 > py)
    dn = (y0 > py) & (y1 <= py)
    left = (x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)
    u, d = int(np.sum(up & (left > 0))), int(np.sum(dn & (left < 0)))
    return u + d, u - d


def to_shapely(p, tol=FLATTEN_TOL, min_area=0.0):
    """The filled area as a valid (Multi)Polygon on the 1e-3 grid, honouring fill_rule. Open subpaths are implicitly
    closed exactly as SVG fills them. Self-crossing rings are resolved by noding the linework and classifying faces,
    so a figure-eight is two lobes under evenodd and nested repeats cancel exactly as the fill rule says."""
    q = normalize(p)
    rings = [f for f in (_flatten_sub(q, si, tol) for si in range(len(q["subpaths"]))) if len(f.x) >= 3]
    if not rings: return Polygon()
    if len(rings) == 1:
        simple = Polygon(rings[0].x)
        if simple.is_valid and simple.area > 0: return simple
    lines = [LineString(list(f.x) + [f.x[0]]) for f in rings]
    noded = shapely.unary_union(lines, grid_size=GRID)
    faces = list(shapely.polygonize([noded]).geoms)
    if not faces: return Polygon()
    arrs = [np.array(f.x, dtype=float) for f in rings]
    keep = []
    for face in faces:
        rp = face.representative_point()
        cr, wn = 0, 0
        for arr in arrs:
            c, w = _winding(rp.x, rp.y, arr)
            cr += c; wn += w
        if (cr % 2 == 1) if q["fill_rule"] == "evenodd" else (wn != 0):
            keep.append(face)
    if not keep: return Polygon()
    g = shapely.union_all(keep, grid_size=GRID)
    return _drop_small(g, min_area, None) if min_area > 0 else g


def _drop_small(g, min_area, report):
    """Remove islands and holes under min_area; record each in report['dropped'] with a defined shape."""
    out = []
    for poly in sorted(_polys(g), key=_poly_key):
        if poly.area < min_area:
            if report is not None:
                c = poly.representative_point()
                report.setdefault("dropped", []).append({"kind": "island", "area": round(poly.area, 6), "at": [round(c.x, 3), round(c.y, 3)]})
            continue
        holes = []
        for h in poly.interiors:
            hp = Polygon(h)
            if hp.area < min_area:
                if report is not None:
                    c = hp.representative_point()
                    report.setdefault("dropped", []).append({"kind": "hole", "area": round(hp.area, 6), "at": [round(c.x, 3), round(c.y, 3)]})
            else:
                holes.append(h)
        out.append(Polygon(poly.exterior, holes))
    if not out: return Polygon()
    return out[0] if len(out) == 1 else MultiPolygon(out)


# ---------------------------------------------------------------------------- tracing overlay results back onto curves
class _Tracer:
    """Maps vertices of an overlay result back to (source, subpath, segment, t) so surviving curve spans keep their
    original control points."""

    def __init__(self, sources, tol):
        self.sources = [normalize(s) for s in sources]
        self.flats, edges, self.edge_of = [], [], []
        for src, sp in enumerate(self.sources):
            for si in range(len(sp["subpaths"])):
                f = _flatten_sub(sp, si, tol, src)
                if len(f.x) < 2: continue
                fi = len(self.flats)
                self.flats.append(f)
                n = len(f.x)
                # the implicit closing edge of an open subpath belongs to no curve, so it is left out
                for k in range(n if f.closed else n - 1):
                    a, b = f.x[k], f.x[(k + 1) % n]
                    edges.append((a, b))
                    self.edge_of.append((fi, k))
        self.geoms = shapely.linestrings(edges) if edges else None
        self.tree = STRtree(self.geoms) if edges else None
        self.reserved = {nd["id"] for sp in self.sources for sub in sp["subpaths"] for nd in sub["nodes"]}
        self.over = {}  # (flat, g) -> refined t at cut points

    def _candidates(self, verts):
        """For each vertex, sorted list of (flat index, g) where g is the continuous flat position k + f."""
        cands = [[] for _ in verts]
        if self.tree is None: return cands
        vi, ei = self.tree.query(shapely.points(verts), predicate="dwithin", distance=2.1e-3)
        for v, e in zip(vi.tolist(), ei.tolist()):
            fi, k = self.edge_of[e]
            f = self.flats[fi]
            n = len(f.x)
            a, b = f.x[k], f.x[(k + 1) % n]
            q = verts[v]
            if _len(_sub(q, a)) <= 1.5e-3: g = float(k)
            elif _len(_sub(q, b)) <= 1.5e-3: g = float((k + 1) % n) if f.closed else float(k + 1)
            else:
                d = _sub(b, a)
                g = k + max(0.0, min(1.0, _dot(_sub(q, a), d) / max(_dot(d, d), EPS)))
            if (fi, g) not in cands[v]: cands[v].append((fi, g))
        for c in cands: c.sort()
        return cands

    def _pos(self, fi, g):
        """(segment index, t) of continuous flat position g."""
        f = self.flats[fi]
        n = len(f.x)
        k = int(math.floor(g + 1e-9))
        frac = g - k
        if k >= n: k, frac = k % n, g - k
        seg, t = f.seg[k], f.t[k]
        if (fi, g) in self.over: return seg, self.over[(fi, g)]
        if frac < 1e-9: return seg, t
        k1 = (k + 1) % n
        t1 = f.t[k1] if (f.seg[k1] == seg and k1 != 0) else 1.0
        return seg, t + frac * (t1 - t)

    def _refine_cuts(self, verts, cands):
        """Where two curves cross at an overlay vertex, solve the true curve crossing so the cut lies on both curves
        exactly instead of on their flattened chords."""
        self.over = {}
        for v, cand in enumerate(cands):
            frac = [(fi, g) for fi, g in cand if 1e-9 < g - math.floor(g) < 1 - 1e-9]
            pair = next(((a, b) for a in frac for b in frac if a[0] != b[0]), None)
            if pair is None: continue
            (fa, ga), (fb, gb) = pair
            sa, ta = self._pos(fa, ga)
            sb, tb = self._pos(fb, gb)
            A = segments(self.sources[self.flats[fa].src], self.flats[fa].sid)[sa]
            B = segments(self.sources[self.flats[fb].src], self.flats[fb].sid)[sb]
            t, u, dist = _newton_pair(A, B, ta, tb)
            at = A.point(t)
            if dist <= 1e-6 and _len(_sub(at, verts[v])) <= 0.2:
                self.over[(fa, ga)], self.over[(fb, gb)] = t, u
                verts[v] = at

    def _options(self, verts, cands):
        n = len(verts)
        opts = [[] for _ in range(n)]
        for i in range(n):
            for (fa, ga) in cands[i]:
                for (fb, gb) in cands[(i + 1) % n]:
                    if fa != fb: continue
                    f = self.flats[fa]
                    m = len(f.x)
                    d = gb - ga
                    if f.closed:
                        if d > m / 2: d -= m
                        elif d < -m / 2: d += m
                    if d == 0 or abs(d) > 1.000001: continue
                    opts[i].append((fa, 1 if d > 0 else -1, ga, gb))
            opts[i].sort(key=lambda o: (o[0], -o[1], o[2], o[3]))
        return opts

    def _assign(self, opts, start):
        n = len(opts)
        res = [None] * n
        prev = None
        for q in range(n):
            i = (start + q) % n
            op = None
            if prev is not None:
                for o in opts[i]:
                    if o[0] == prev[0] and o[1] == prev[1] and o[2] == prev[3]:
                        op = o
                        break
            if op is None and opts[i]:
                best, score = None, -1
                for o in opts[i]:
                    cur, r = o, 1
                    while r < 64:
                        nx = opts[(i + r) % n]
                        step = next((c for c in nx if c[0] == cur[0] and c[1] == cur[1] and c[2] == cur[3]), None)
                        if step is None: break
                        cur = step
                        r += 1
                    if r > score: best, score = o, r
                op = best
            res[i] = op
            prev = op
        return res

    @staticmethod
    def _continues(a, b):
        return a is not None and b is not None and a[0] == b[0] and a[1] == b[1] and a[3] == b[2]

    def _source_node(self, f, seg, at_end):
        sp = self.sources[f.src]["subpaths"][f.sid]
        ns = sp["nodes"]
        return ns[(seg + 1) % len(ns)] if at_end else ns[seg]

    def _pieces(self, fi, g0, g1, direction):
        """Sub-curves of flat fi from g0 to g1 in travel order, as (Seg, node before, node after)."""
        f = self.flats[fi]
        a, b = (g0, g1) if direction > 0 else (g1, g0)
        segs = segments(self.sources[f.src], f.sid)
        sa, ta = self._pos(fi, a)
        sb, tb = self._pos(fi, b)
        if tb <= 1e-12 and (sb != sa or ta > 0):
            sb, tb = (sb - 1) % len(segs), 1.0
        out = []
        s, t = sa, ta
        guard = 0
        while True:
            if s == sb and (tb > t or guard > 0):
                out.append((s, t, tb)); break
            out.append((s, t, 1.0))
            s, t = (s + 1) % len(segs), 0.0
            guard += 1
            if guard > len(segs) + 1: break
        pieces = []
        for (si, t0, t1) in out:
            t0 = 0.0 if t0 < 1e-9 else t0
            t1 = 1.0 if t1 > 1 - 1e-9 else t1
            if t1 - t0 < 1e-12: continue
            q = segs[si].sub(t0, t1)
            before = self._source_node(f, si, False) if t0 == 0.0 else None
            after = self._source_node(f, si, True) if t1 == 1.0 else None
            pieces.append((q, before, after, f.src))
        if direction < 0:
            pieces = [(q.reversed(), af, bf, src) for (q, bf, af, src) in reversed(pieces)]
        return pieces

    def ring(self, coords, ids):
        """Convert one closed ring of the overlay into a subpath."""
        verts = [(float(c[0]), float(c[1])) for c in coords]
        if len(verts) > 1 and verts[0] == verts[-1]: verts = verts[:-1]
        n = len(verts)
        cands = self._candidates(verts)
        opts = self._options(verts, cands)
        first = self._assign(opts, 0)
        if sum(o[1] for o in first if o is not None) < 0:  # keep the direction the sources were drawn in
            verts.reverse()
            cands = self._candidates(verts)
            opts = self._options(verts, cands)
            first = self._assign(opts, 0)
        self._refine_cuts(verts, cands)
        start = None
        for i in range(n):
            if not self._continues(first[i - 1], first[i]):
                start = i
                break
        if start is None and first[0] is not None:  # a whole source subpath survived: return it verbatim
            f = self.flats[first[0][0]]
            sp = copy.deepcopy(self.sources[f.src]["subpaths"][f.sid])
            for nd in sp["nodes"]: nd["id"] = ids.claim(nd["id"])
            return sp
        if start is None: start = 0
        assign = self._assign(opts, start)
        pieces = []  # (Seg, node before, node after, vertex before, vertex after)
        i = 0
        while i < n:
            j = (start + i) % n
            op = assign[j]
            if op is None:
                pieces.append((Seg("line", (verts[j], verts[(j + 1) % n])), None, None, verts[j], verts[(j + 1) % n]))
                i += 1
                continue
            end = i
            cur = op
            while end + 1 < n and self._continues(cur, assign[(start + end + 1) % n]):
                end += 1
                cur = assign[(start + end) % n]
            run = self._pieces(op[0], op[2], cur[3], op[1])
            v0, v1 = verts[j], verts[(start + end + 1) % n]
            for idx, (q, bf, af, _src) in enumerate(run):
                pieces.append((q, bf, af, v0 if idx == 0 else None, v1 if idx == len(run) - 1 else None))
            i = end + 1
        return self._nodes(pieces, ids)

    def _nodes(self, pieces, ids):
        if len(pieces) == 1:  # a lobe closed by one curve piece: a subpath needs two nodes to carry a segment
            q, bf, af, vb, va = pieces[0]
            left, right = q.split(0.5)
            pieces = [(left, bf, None, vb, None), (right, None, af, None, va)]
        nodes = []
        for i, (q, bf, af, vb, va) in enumerate(pieces):
            pq, pbf, paf, pvb, pva = pieces[i - 1]
            # the point itself: an exact source node wins over a snapped overlay vertex
            at = bf["p"] if bf is not None else (paf["p"] if paf is not None else (vb if vb is not None else q.start))
            same = bf is not None and paf is not None and bf["id"] == paf["id"] and vb is None and pva is None
            nid = ids.claim(bf["id"] if bf is not None else (paf["id"] if paf is not None else None))
            nodes.append(node(nid, at, _in_handle(pq), _out_handle(q), bf["join"] if same else "corner"))
            if q.kind == "quad":
                nodes[-1]["seg"], nodes[-1]["q"] = "quad", list(_sub(q.pts[1], q.start))
        return subpath(nodes, True)


def _path_from_geom(g, tracer, fill_rule="evenodd"):
    ids = _Ids(set(), tracer.reserved)
    subs = []
    for poly in sorted(_polys(g), key=_poly_key):
        rings = [poly.exterior] + sorted(poly.interiors, key=lambda r: _poly_key(Polygon(r)))
        for r in rings:
            sp = tracer.ring(list(r.coords), ids)
            if len(sp["nodes"]) >= 2: subs.append(sp)
    return _sync_quads(path(subs, fill_rule))


def boolean(op, a, b, tol=FLATTEN_TOL, min_area=MIN_AREA, report=None):
    """op is union, intersection, difference or xor. Both inputs are resolved by their own fill rules first, the overlay
    runs snap-rounded on the 1e-3 grid, and the result is a clean evenodd compound PATH whose surviving spans are the
    original curves. Islands and holes under min_area are dropped and listed in report['dropped']. Disjoint and empty
    inputs yield an empty PATH rather than an error."""
    ops = {"union": shapely.union, "intersection": shapely.intersection, "difference": shapely.difference, "xor": shapely.symmetric_difference}
    if op not in ops: raise CurveError(f"unknown boolean {op!r}")
    ga, gb = to_shapely(a, tol), to_shapely(b, tol)
    g = ops[op](ga, gb, grid_size=GRID)
    g = _drop_small(g, min_area, report)
    if report is not None:
        report["result_area"] = round(g.area, 6)
        report["empty"] = g.is_empty
    return _path_from_geom(g, _Tracer([a, b], tol))


def union(a, b, **k): return boolean("union", a, b, **k)
def intersection(a, b, **k): return boolean("intersection", a, b, **k)
def difference(a, b, **k): return boolean("difference", a, b, **k)
def xor(a, b, **k): return boolean("xor", a, b, **k)


def clean(p, tol=FLATTEN_TOL, min_area=MIN_AREA, report=None):
    """Resolve self-intersections and overlaps under the path's own fill rule, keeping curves where they survive."""
    g = _drop_small(to_shapely(p, tol), min_area, report)
    return _path_from_geom(g, _Tracer([p], tol))


def area(p, tol=0.01):
    """Filled area, measured on a finer flattening than the default so curved edges are not undersold."""
    return float(to_shapely(p, tol).area)


# ---------------------------------------------------------------------------------------------------------- cubic fit
def _unit_np(v):
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > EPS else np.array([0.0, 0.0])


def _bez(c, u):
    u = np.asarray(u)[:, None]
    v = 1 - u
    return v ** 3 * c[0] + 3 * v * v * u * c[1] + 3 * v * u * u * c[2] + u ** 3 * c[3]


def _generate(P, u, t1, t2):
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
    A1, A2 = t1[None, :] * b1[:, None], t2[None, :] * b2[:, None]
    tmp = P - (P[0][None, :] * (b0 + b1)[:, None] + P[-1][None, :] * (b2 + b3)[:, None])
    c00, c01, c11 = (A1 * A1).sum(), (A1 * A2).sum(), (A2 * A2).sum()
    x0, x1 = (A1 * tmp).sum(), (A2 * tmp).sum()
    det = c00 * c11 - c01 * c01
    seg = float(np.hypot(*(P[-1] - P[0])))
    if abs(det) > 1e-12:
        a1, a2 = (x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det
    else:
        a1 = a2 = 0.0
    eps = 1e-6 * max(seg, 1e-9)
    if a1 < eps or a2 < eps: a1 = a2 = seg / 3
    return np.array([P[0], P[0] + t1 * a1, P[-1] + t2 * a2, P[-1]])


def _reparam(c, P, u):
    d1 = 3 * (c[1:] - c[:-1])
    d2 = 2 * (d1[1:] - d1[:-1])
    uu = u[:, None]
    v = 1 - uu
    q = _bez(c, u) - P
    q1 = v * v * d1[0] + 2 * v * uu * d1[1] + uu * uu * d1[2]
    q2 = v * d2[0] + uu * d2[1]
    num = (q * q1).sum(axis=1)
    den = (q1 * q1).sum(axis=1) + (q * q2).sum(axis=1)
    du = np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > 1e-12)
    return np.clip(u - du, 0.0, 1.0)


def _fit_run(P, t1, t2, tol, out):
    n = len(P)
    if n < 2: return
    chord = P[-1] - P[0]
    L = float(np.hypot(*chord))
    if n == 2 or (L > 1e-9 and float(np.abs(chord[0] * (P[:, 1] - P[0, 1]) - chord[1] * (P[:, 0] - P[0, 0])).max()) / L <= min(tol * 0.2, 0.01)):
        out.append(("line", P[0], P[-1]))
        return
    d = np.sqrt(((P[1:] - P[:-1]) ** 2).sum(axis=1))
    total = float(d.sum())
    u = np.concatenate([[0.0], np.cumsum(d)]) / max(total, EPS)
    c = None
    for _ in range(5):
        c = _generate(P, u, t1, t2)
        err = ((_bez(c, u) - P) ** 2).sum(axis=1)
        if float(err.max()) <= tol * tol:
            out.append(("cubic", c))
            return
        u = _reparam(c, P, u)
    err = ((_bez(c, u) - P) ** 2).sum(axis=1)
    if float(err.max()) <= tol * tol:
        out.append(("cubic", c))
        return
    split = int(np.clip(int(np.argmax(err)), 1, n - 2))
    tc = _center_tangent(P, split)
    if np.hypot(*tc) < 0.5: tc = _unit_np(P[split] - P[split + 1])
    _fit_run(P[:split + 1], t1, tc, tol, out)
    _fit_run(P[split:], -tc, t2, tol, out)


def _clean_polyline(P, closed, gap=0.012):
    """Drop vertices that sit within `gap` of the previous kept one: rounding noise must not read as direction."""
    keep = [0]
    for i in range(1, len(P)):
        if float(np.hypot(*(P[i] - P[keep[-1]]))) >= gap: keep.append(i)
    if not closed and keep[-1] != len(P) - 1:
        if len(keep) > 1: keep[-1] = len(P) - 1
        else: keep.append(len(P) - 1)
    if closed and len(keep) > 2 and float(np.hypot(*(P[keep[-1]] - P[keep[0]]))) < gap: keep.pop()
    return P[keep]


def _reach(P, i, step, h, closed):
    """The vertex an arc distance of at least h from i, walking by step; stops at open ends."""
    n, j, walked = len(P), i, 0.0
    for _ in range(n - 1):
        k = (j + step) % n if closed else j + step
        if not closed and not 0 <= k < n: break
        walked += float(np.hypot(*(P[k] - P[j])))
        j = k
        if walked >= h: break
    return j


def _corner_indices(P, closed, deg, h=0.25):
    """Real turns only: the direction before and after each vertex is measured over an arc window, and of a cluster of
    candidates only the sharpest single vertex is kept, so noise and tight tiny curves do not become corners."""
    n = len(P)
    if n < 3: return []
    cs = math.cos(math.radians(deg))
    a = P - np.roll(P, 1, axis=0)
    b = np.roll(P, -1, axis=0) - P
    step_cos = (a * b).sum(axis=1) / np.maximum(np.hypot(a[:, 0], a[:, 1]) * np.hypot(b[:, 0], b[:, 1]), EPS)
    candidates = []
    for i in range(n):
        if not closed and (i == 0 or i == n - 1): continue
        u = P[i] - P[_reach(P, i, -1, h, closed)]
        v = P[_reach(P, i, 1, h, closed)] - P[i]
        lu, lv = float(np.hypot(*u)), float(np.hypot(*v))
        if lu > EPS and lv > EPS and float((u * v).sum()) / (lu * lv) < cs: candidates.append(i)
    if not candidates: return []
    arc = np.hypot(*(P - np.roll(P, 1, axis=0)).T)
    clusters, cur = [], [candidates[0]]
    for c in candidates[1:]:
        if float(arc[cur[-1] + 1:c + 1].sum()) <= h * 2: cur.append(c)
        else:
            clusters.append(cur)
            cur = [c]
    clusters.append(cur)
    if closed and len(clusters) > 1 and float(arc[clusters[-1][-1] + 1:].sum() + arc[:clusters[0][0] + 1].sum()) <= h * 2:
        clusters[0] = clusters.pop() + clusters[0]
    return sorted(min(cl, key=lambda i: (round(float(step_cos[i]), 12), i)) for cl in clusters)


def _end_tangent(P, forward=True, h=0.2):
    """Tangent over a short arc from an end of the run, stable against a very short first edge."""
    Q = P if forward else P[::-1]
    j, walked = 0, 0.0
    while j + 1 < len(Q):
        walked += float(np.hypot(*(Q[j + 1] - Q[j])))
        j += 1
        if walked >= h: break
    v = Q[j] - Q[0]
    return _unit_np(v) if float(np.hypot(*v)) > 1e-9 else np.array([1.0, 0.0])


def _center_tangent(P, i, h=0.5):
    """Tangent through interior vertex i, measured across a window of arc length h either side."""
    a, b = i, i
    w = 0.0
    while a > 0 and w < h:
        w += float(np.hypot(*(P[a] - P[a - 1])))
        a -= 1
    w = 0.0
    while b < len(P) - 1 and w < h:
        w += float(np.hypot(*(P[b + 1] - P[b])))
        b += 1
    return _unit_np(P[a] - P[b])


def _fit_polyline(P, closed, tol, corner_deg):
    """Cubic fit of an open or closed polyline. Returns (segs, joins), joins as long as the subpath's nodes."""
    P = np.asarray(P, dtype=float)
    if len(P) > 1 and closed and np.allclose(P[0], P[-1]): P = P[:-1]
    P = _clean_polyline(P, closed)
    n = len(P)
    if n < 2: return [], []
    corners = _corner_indices(P, closed, corner_deg)
    raw, run_marks = [], []  # run_marks[k] = index in raw of the first segment of run k

    def run(Q, t1=None, t2=None):
        if t1 is None: t1 = _end_tangent(Q, True)
        if t2 is None: t2 = _end_tangent(Q, False)
        run_marks.append(len(raw))
        _fit_run(Q, t1, t2, tol, raw)

    if closed and not corners:
        i0 = int(np.lexsort((P[:, 1], P[:, 0]))[0])
        Q = np.vstack([P[i0:], P[:i0], P[i0][None, :]])
        t = _unit_np(Q[_reach(Q, 0, 1, 0.5, False)] - Q[_reach(Q, len(Q) - 1, -1, 0.5, False)])
        run(Q, t, -t)
        hard = set()
    elif closed:
        cuts = corners + [corners[0] + n]
        Q2 = np.vstack([P, P])
        for a, b in zip(cuts[:-1], cuts[1:]):
            run(Q2[a:b + 1])
        hard = set(run_marks)
    else:
        cuts = [0] + corners + [n - 1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            run(P[a:b + 1])
        hard = set(run_marks)
    segs = []
    for item in raw:
        if item[0] == "line": segs.append(Seg("line", (tuple(item[1]), tuple(item[2]))))
        else: segs.append(Seg("cubic", tuple(tuple(x) for x in item[1])))
    if closed:
        joins = ["corner" if k in hard else "smooth" for k in range(len(segs))]
    else:
        joins = ["corner" if k in hard else "smooth" for k in range(len(segs))] + ["corner"]
    return segs, joins


def fit_points(points, closed=False, tol=FIT_TOL, corner_deg=35.0):
    """Fit cubics and lines through a polyline, keeping turns sharper than corner_deg as corner nodes."""
    segs, joins = _fit_polyline(np.asarray(points, dtype=float), closed, tol, corner_deg)
    if not segs: return path([])
    return normalize(path([_nodes_from_segs(segs, closed, joins, _Ids(set()))]))


def _geom_fit_path(g, tol, corner_deg=35.0):
    ids = _Ids(set())
    subs = []
    for poly in sorted(_polys(g), key=_poly_key):
        for r in [poly.exterior] + sorted(poly.interiors, key=lambda r: _poly_key(Polygon(r))):
            segs, joins = _fit_polyline(np.array(r.coords, dtype=float), True, tol, corner_deg)
            if segs: subs.append(_nodes_from_segs(segs, True, joins, ids))
    return _sync_quads(path(subs))


def _quad_segs(d, tol):
    d = abs(d)
    if d <= tol: return 2
    theta = 2 * math.acos(max(-1.0, min(1.0, 1 - tol / d)))
    return max(2, min(64, math.ceil((math.pi / 2) / max(theta, 1e-6))))


_JOIN_STYLE = {"round": "round", "miter": "mitre", "mitre": "mitre", "bevel": "bevel"}
_CAP_STYLE = {"round": "round", "butt": "flat", "flat": "flat", "square": "square"}


def _join_style(join):
    if join not in _JOIN_STYLE: raise CurveError(f"unknown join style {join!r}")
    return _JOIN_STYLE[join]


def offset(p, d, join="round", miter_limit=4.0, tol=FLATTEN_TOL, fit_tol=FIT_TOL, min_area=MIN_AREA, report=None):
    """Grow (d > 0) or shrink (d < 0) closed areas by d, returning cubic curves. Open subpaths become one-sided parallel
    curves (d > 0 on the left of travel). Parts that collapse vanish; an offset with nothing left is an empty PATH and
    report['collapsed'] is True. d = 0 returns a normalized copy."""
    q = normalize(p)
    if d == 0: return q
    ids = _Ids(set())
    subs = []
    fine = tol * 0.5
    qs = _quad_segs(d, fine)
    closed_part = {"type": "path", "fill_rule": q["fill_rule"], "subpaths": [s for s in q["subpaths"] if s["closed"]]}
    style = _join_style(join)
    if closed_part["subpaths"]:
        base = to_shapely(closed_part, fine)
        g = shapely.buffer(base, d, quad_segs=qs, join_style=style, mitre_limit=miter_limit)
        g = shapely.set_precision(g, GRID)
        g = _drop_small(g, min_area, report)
        if report is not None: report["collapsed"] = bool(g.is_empty and not base.is_empty)
        for poly in sorted(_polys(g), key=_poly_key):
            for r in [poly.exterior] + sorted(poly.interiors, key=lambda x: _poly_key(Polygon(x))):
                segs, joins = _fit_polyline(np.array(r.coords, dtype=float), True, fit_tol, 35.0)
                if segs: subs.append(_nodes_from_segs(segs, True, joins, ids))
    for si, s in enumerate(q["subpaths"]):
        if s["closed"]: continue
        f = _flatten_sub(q, si, fine)
        if len(f.x) < 2: continue
        line = LineString(f.x)
        o = shapely.offset_curve(line, d, quad_segs=qs, join_style=style, mitre_limit=miter_limit)
        parts = [o] if o.geom_type == "LineString" else list(getattr(o, "geoms", []))
        for part in parts:
            if part.is_empty or part.length < 1e-6: continue
            segs, joins = _fit_polyline(np.array(part.coords, dtype=float), False, fit_tol, 35.0)
            if segs: subs.append(_nodes_from_segs(segs, False, joins, ids))
    return _sync_quads(path(subs))


def outline(p, width, cap="round", join="round", miter_limit=4.0, tol=FLATTEN_TOL, fit_tol=FIT_TOL, min_area=MIN_AREA, report=None):
    """The filled area of a uniform stroke of full width `width` along every subpath, returned as a compound PATH."""
    if cap not in _CAP_STYLE: raise CurveError(f"unknown cap {cap!r}")
    q = normalize(p)
    fine = tol * 0.5
    r = width / 2
    if r <= 0: return path([])
    qs = _quad_segs(r, fine)
    gs = []
    for si, s in enumerate(q["subpaths"]):
        f = _flatten_sub(q, si, fine)
        if len(f.x) < 2: continue
        pts = list(f.x) + ([f.x[0]] if f.closed else [])
        gs.append(shapely.buffer(LineString(pts), r, quad_segs=qs, cap_style=_CAP_STYLE[cap], join_style=_join_style(join), mitre_limit=miter_limit))
    if not gs: return path([])
    g = _drop_small(shapely.union_all(gs, grid_size=GRID), min_area, report)
    return _geom_fit_path(g, fit_tol)


# ------------------------------------------------------------------------------------------------------------- ribbons
def _norm_stations(stations, default=None):
    if not stations:
        if default is None: raise CurveError("a ribbon needs width stations")
        return [[0.0, float(default)], [1.0, float(default)]]
    st = sorted([[float(u), float(w)] for u, w in stations], key=lambda s: s[0])
    for u, w in st:
        if not 0 <= u <= 1: raise CurveError(f"station position {u} is outside 0..1")
        if w < 0 or not math.isfinite(w): raise CurveError(f"station width {w} must be finite and >= 0")
    if len(st) == 1: return [[0.0, st[0][1]], [1.0, st[0][1]]]
    return st


def width_at(stations, u):
    """Width at normalized arc position u: monotone cubic (PCHIP) through the stations, so it never overshoots them."""
    st = _norm_stations(stations)
    xs, ys = [s[0] for s in st], [s[1] for s in st]
    if u <= xs[0]: return ys[0]
    if u >= xs[-1]: return ys[-1]
    k = max(i for i in range(len(xs) - 1) if xs[i] <= u)
    h = xs[k + 1] - xs[k]
    if h <= 0: return ys[k + 1]
    slopes = [(ys[i + 1] - ys[i]) / max(xs[i + 1] - xs[i], EPS) for i in range(len(xs) - 1)]
    m = [0.0] * len(xs)
    m[0], m[-1] = slopes[0], slopes[-1]
    for i in range(1, len(xs) - 1):
        a, b = slopes[i - 1], slopes[i]
        m[i] = 0.0 if a * b <= 0 else 2 * a * b / (a + b)
    t = (u - xs[k]) / h
    if len(xs) == 2: m = [slopes[0], slopes[0]]
    h00, h10, h01, h11 = (1 + 2 * t) * (1 - t) ** 2, t * (1 - t) ** 2, t * t * (3 - 2 * t), t * t * (t - 1)
    return max(0.0, h00 * ys[k] + h10 * h * m[k] + h01 * ys[k + 1] + h11 * h * m[k + 1])


def ribbon(center, stations=None, width=None, cap="round", sub=0, tol=FLATTEN_TOL, fit_tol=FIT_TOL, min_area=MIN_AREA):
    """Fill the area around a centerline with a width that varies along it. `stations` is [[u, full_width], ...] with u the
    normalized arc position; `width` is shorthand for one constant value. cap is round, butt or point. A closed
    centerline makes a closed band with its hole. Self-overlapping ribbons (hairpins) are unioned, never inverted.
    The result keeps its recipe in `source` so it can be re-edited with edit_ribbon()."""
    q = normalize(center)
    st = _norm_stations(stations, width)
    if cap not in ("round", "butt", "point"): raise CurveError(f"unknown ribbon cap {cap!r}")
    fine = tol * 0.5
    f = _flatten_sub(q, sub, fine)
    if len(f.x) < 2: return path([])
    P = list(f.x) + ([f.x[0]] if f.closed else [])
    P, W = _ribbon_stations(P, st)
    g = _ribbon_closed(P, W) if f.closed else _ribbon_simple(P, W, cap, fine)
    if g is None:
        g = _ribbon_union(P, W, cap, f.closed, fine)
    g = _drop_small(g, min_area, None)
    out = _geom_fit_path(g, fit_tol)
    out["source"] = {"kind": "ribbon", "center": q, "stations": st, "cap": cap, "sub": sub}
    return out


def _ribbon_stations(P, st):
    """Resample a flat centerline so width changes are represented, returning (points, widths)."""
    a = np.array(P, dtype=float)
    seg = np.hypot(*(a[1:] - a[:-1]).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1])
    if L <= 0: return P, [width_at(st, 0.0)] * len(P)
    extra = sorted(set(round(i / 96 * L, 9) for i in range(97)) | set(round(s[0] * L, 9) for s in st))
    ts = sorted(set(cum.tolist()) | set(extra))
    x = np.interp(ts, cum, a[:, 0]); y = np.interp(ts, cum, a[:, 1])
    keep = [0]  # a close pair of vertices on the 1e-3 grid would read as a sharp direction change
    for i in range(1, len(ts)):
        if math.hypot(x[i] - x[keep[-1]], y[i] - y[keep[-1]]) > 0.05: keep.append(i)
    if keep[-1] != len(ts) - 1:
        if len(keep) > 1: keep[-1] = len(ts) - 1
        else: keep.append(len(ts) - 1)
    pts = [(float(x[i]), float(y[i])) for i in keep]
    wid = [width_at(st, min(1.0, ts[i] / L)) for i in keep]
    return pts, wid


def _ribbon_simple(P, W, cap, tol):
    """Direct two-sided outline when the ribbon cannot fold on itself. None sends it to the union builder."""
    a = np.array(P, dtype=float)
    if len(a) < 2: return None
    d = a[1:] - a[:-1]
    ln = np.hypot(d[:, 0], d[:, 1])
    if np.any(ln < 1e-9): return None
    u = d / ln[:, None]
    if len(u) > 1:
        cs = (u[:-1] * u[1:]).sum(axis=1)
        if float(cs.min()) < math.cos(math.radians(30)): return None
    t = np.vstack([u[0], u[:-1] + u[1:], u[-1]])
    t = t / np.maximum(np.hypot(t[:, 0], t[:, 1]), EPS)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    r = np.array(W, dtype=float)[:, None] / 2
    L, R = a + n * r, a - n * r
    ring = _with_cap(L.tolist(), R.tolist(), a, t, np.array(W) / 2, cap, tol)
    g = Polygon(ring)
    if not g.is_valid or g.area <= 0: return None
    return g


def _ribbon_closed(P, W):
    """Closed centerline without folds: an outer and an inner ring built directly, which fit far more cleanly than the
    union. None sends it to the union builder (pinched widths, sharp corners, self-overlap)."""
    a = np.array(P[:-1], dtype=float)
    w = np.array(W[:-1], dtype=float)
    if len(a) < 3 or float(w.min()) <= 1e-6: return None
    d = np.roll(a, -1, axis=0) - a
    ln = np.hypot(d[:, 0], d[:, 1])
    if np.any(ln < 1e-9): return None
    u = d / ln[:, None]
    if float((u * np.roll(u, 1, axis=0)).sum(axis=1).min()) < math.cos(math.radians(30)): return None
    t = u + np.roll(u, 1, axis=0)
    t = t / np.maximum(np.hypot(t[:, 0], t[:, 1]), EPS)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]]) * (w / 2)[:, None]
    A, B = Polygon(a + n), Polygon(a - n)
    if not A.is_valid or not B.is_valid or A.area == 0 or B.area == 0: return None
    outer, inner = (A, B) if A.area > B.area else (B, A)
    g = Polygon(outer.exterior, [inner.exterior])
    return g if g.is_valid and g.area > 0 else None


def _with_cap(L, R, a, t, r, cap, tol):
    if cap == "butt":
        return L + R[::-1]
    if cap == "point":
        tip_e = (a[-1] + t[-1] * r[-1]).tolist()
        tip_s = (a[0] - t[0] * r[0]).tolist()
        return L + [tip_e] + R[::-1] + [tip_s]
    n = max(4, min(32, _quad_segs(float(max(r[0], r[-1])), tol) * 2))
    ring = []

    def arc(center, radius, ang0, sign):
        return [[center[0] + radius * math.cos(ang0 + sign * math.pi * k / n), center[1] + radius * math.sin(ang0 + sign * math.pi * k / n)] for k in range(1, n)]

    ring.extend(L)
    if r[-1] > 0:
        ang0 = math.atan2(L[-1][1] - a[-1][1], L[-1][0] - a[-1][0])
        ring.extend(arc(a[-1], float(r[-1]), ang0, -1))
    ring.extend(R[::-1])
    if r[0] > 0:
        ang0 = math.atan2(R[0][1] - a[0][1], R[0][0] - a[0][0])
        ring.extend(arc(a[0], float(r[0]), ang0, -1))
    return ring


def _disc(c, r, qs):
    return [(c[0] + r * math.cos(2 * math.pi * k / (4 * qs)), c[1] + r * math.sin(2 * math.pi * k / (4 * qs))) for k in range(4 * qs)]


def _ribbon_union(P, W, cap, closed, tol):
    """Robust ribbon: one trapezoid per step plus a disc at every interior vertex, unioned. Folds and hairpins are safe."""
    n = len(P)
    polys = []
    for i in range(n - 1):
        a, b, ra, rb = P[i], P[i + 1], W[i] / 2, W[i + 1] / 2
        u = _unit(_sub(b, a))
        if _len(u) == 0: continue
        nv = (-u[1], u[0])
        quad = [_add(a, _mul(nv, ra)), _add(b, _mul(nv, rb)), _sub(b, _mul(nv, rb)), _sub(a, _mul(nv, ra))]
        pg = Polygon(quad)
        if pg.area > 0: polys.append(pg if pg.is_valid else pg.buffer(0))
    arc = [0.0]
    for i in range(1, n): arc.append(arc[-1] + _len(_sub(P[i], P[i - 1])))
    for i in range(n):
        r = W[i] / 2
        if r <= 1e-6: continue
        if not closed and cap != "round" and min(arc[i], arc[-1] - arc[i]) < r: continue  # a disc here would overrun the flat end
        polys.append(Polygon(_disc(P[i], r, _quad_segs(r, tol))))
    if cap == "point" and not closed:
        for (e, inner, w) in ((P[0], P[1], W[0]), (P[-1], P[-2], W[-1])):
            u = _unit(_sub(e, inner))
            nv = (-u[1], u[0])
            r = w / 2
            if r > 1e-6: polys.append(Polygon([_add(e, _mul(nv, r)), _add(e, _mul(u, r)), _sub(e, _mul(nv, r))]))
    if not polys: return Polygon()
    return shapely.union_all(polys, grid_size=GRID)


def tube(center, radius=None, radii=None, cap="round", **k):
    """A rounded limb: `radius` constant, or `radii` as [start, end] or [[u, r], ...]. Radii, not full widths."""
    if radii is None:
        if radius is None: raise CurveError("tube needs radius or radii")
        return ribbon(center, width=2 * radius, cap=cap, **k)
    if radii and not isinstance(radii[0], (list, tuple)):
        if len(radii) == 1: radii = [radii[0], radii[0]]
        radii = [[i / (len(radii) - 1), r] for i, r in enumerate(radii)]
    return ribbon(center, stations=[[u, 2 * r] for u, r in radii], cap=cap, **k)


def edit_ribbon(rb, stations=None, center=None, cap=None):
    """Rebuild a ribbon from its recipe with new stations, centerline or cap. Unchanged inputs give an identical path."""
    src = rb.get("source")
    if not src or src.get("kind") != "ribbon": raise CurveError("not a ribbon: it has no ribbon source recipe")
    return ribbon(center or src["center"], stations=stations or src["stations"], cap=cap or src["cap"], sub=src.get("sub", 0))


def set_station(rb, u, width):
    """Set or insert one width station and rebuild. u is normalized arc position."""
    st = copy.deepcopy(rb["source"]["stations"])
    for s in st:
        if abs(s[0] - u) < 1e-6:
            s[1] = float(width)
            return edit_ribbon(rb, stations=st)
    st.append([float(u), float(width)])
    return edit_ribbon(rb, stations=st)


# --------------------------------------------------------------------------------------------------------- simplification
def _seg_samples(s, n=16):
    return np.array(s.samples(n), dtype=float)


def _poly_dist(pts, poly):
    """Distance of each point to a polyline; vectorised, N x M."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=1), EPS)
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(axis=2) / denom, 0.0, 1.0)
    d = ap - ab[None] * t[:, :, None]
    return np.sqrt((d * d).sum(axis=2)).min(axis=1)


def _merge_segs(segs, tol=None):
    """Least-squares single cubic for a chain of segments, keeping the outer end tangents.
    Returns (Seg, max deviation from the chain). A chain of collinear lines becomes one line."""
    if all(s.kind == "line" for s in segs):
        line = Seg("line", (segs[0].start, segs[-1].end))
        P = np.vstack([_seg_samples(s, 1) for s in segs])
        d = _poly_dist(P, np.array([line.start, line.end], dtype=float))
        return line, float(d.max())
    P = np.vstack([_seg_samples(s, 16)[:-1] for s in segs] + [np.array([segs[-1].end], dtype=float)])
    t1, t2 = np.array(segs[0].tangent(0.0)), -np.array(segs[-1].tangent(1.0))
    if np.hypot(*t1) < 0.5: t1 = _end_tangent(P, True)
    if np.hypot(*t2) < 0.5: t2 = _end_tangent(P, False)
    d = np.hypot(*(P[1:] - P[:-1]).T)
    u = np.concatenate([[0.0], np.cumsum(d)]) / max(float(d.sum()), EPS)
    c = _generate(P, u, t1, t2)
    for _ in range(6):
        u = _reparam(c, P, u)
        c = _generate(P, u, t1, t2)
    fit = _bez(c, np.linspace(0, 1, 49))
    dev = max(float(_poly_dist(P, fit).max()), float(_poly_dist(fit, P).max()))
    return Seg("cubic", tuple(tuple(x) for x in c)), dev


def simplify(p, tol=0.25, keep=(), corner_deg=25.0, report=None):
    """Remove the nodes that matter least. Corner and cusp nodes, nodes named in `keep`, and nodes with a real tangent
    break always stay, and no removal may move the curve further than tol from the original silhouette. Surviving nodes
    keep their ids. A kept quadratic stays quadratic; a merged span becomes one cubic or one line."""
    out = normalize(p)
    keep, removed = set(keep), []
    max_dev = 0.0
    cs = math.cos(math.radians(corner_deg))
    for si, sp in enumerate(out["subpaths"]):
        ns = sp["nodes"]
        segs = segments(out, si)
        chains = [[s] for s in segs]  # the original pieces each current segment stands for
        closed = sp["closed"]

        def removable(i):
            n = len(ns)
            if n <= (3 if closed else 2): return False
            if not closed and (i == 0 or i == n - 1): return False
            nd = ns[i]
            if nd["id"] in keep: return False
            s_in, s_out = segs[(i - 1) % len(segs)], segs[i % len(segs)]
            turn = _dot(s_in.tangent(1.0), s_out.tangent(0.0))
            if s_in.kind == "line" and s_out.kind == "line":
                return turn >= math.cos(math.radians(0.05))
            return nd["join"] in ("smooth", "symmetric") and turn >= cs

        while True:
            best, best_c = None, None
            for i in range(len(ns)):
                if not removable(i): continue
                k = (i - 1) % len(ns)
                merged, _ = _merge_segs([segs[k], segs[i]])
                originals = chains[k] + chains[i]
                dev = _chain_dev(merged, originals)
                if dev <= tol and (best_c is None or dev < best_c):
                    best, best_c = (i, k, merged, originals), dev
            if best is None: break
            i, k, merged, originals = best
            max_dev = max(max_dev, best_c)
            removed.append(ns[i]["id"])
            del ns[i]
            _store_seg(sp, k if k < i else k - 1, merged)
            segs[k] = merged
            chains[k] = originals
            del segs[i]
            del chains[i]
    if report is not None:
        report["removed"] = removed
        report["max_deviation"] = round(max_dev, 6)
    return _sync_quads(out)


def _chain_dev(merged, chain):
    P = np.vstack([_seg_samples(s, 16) for s in chain])
    fit = _seg_samples(merged, 48)
    return max(float(_poly_dist(P, fit).max()), float(_poly_dist(fit, P).max()))


def corner_ids(p, angle=25.0):
    """Node ids with a real tangent break of more than `angle` degrees, whatever their join says."""
    out, cs = [], math.cos(math.radians(angle))
    for si, sp in enumerate(p["subpaths"]):
        for i, nd in enumerate(sp["nodes"]):
            a, b = _side_tangents(p, si, i)
            if a is None or b is None: continue
            if _dot(_mul(a, -1.0), b) < cs: out.append(nd["id"])
    return out


# --------------------------------------------------------------------------------------------------------------- queries
def bounds(p):
    """Exact curve bounds (minx, miny, maxx, maxy), or None for an empty path. Control points outside the curve do not count."""
    q = normalize(p)
    bx = [s.bounds() for _, _, s in all_segments(q)]
    if not bx:
        pts = [n["p"] for sp in q["subpaths"] for n in sp["nodes"]]
        if not pts: return None
        return (min(a[0] for a in pts), min(a[1] for a in pts), max(a[0] for a in pts), max(a[1] for a in pts))
    return (min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx))


def length(p, sub=None):
    q = normalize(p)
    subs = range(len(q["subpaths"])) if sub is None else [sub]
    return sum(s.length() for si in subs for s in segments(q, si))


def _np_points(s, ts):
    c = np.array(s.pts, dtype=float)
    u = np.asarray(ts, dtype=float)[:, None]
    v = 1 - u
    if s.kind == "line": return v * c[0] + u * c[1]
    if s.kind == "quad": return v * v * c[0] + 2 * v * u * c[1] + u * u * c[2]
    return v ** 3 * c[0] + 3 * v * v * u * c[1] + 3 * v * u * u * c[2] + u ** 3 * c[3]


def _nearest_on_seg(s, p, n=48):
    if s.kind == "line":
        a, b = s.pts
        ab = _sub(b, a)
        den = _dot(ab, ab)
        t = 0.0 if den < EPS else max(0.0, min(1.0, _dot(_sub(p, a), ab) / den))
        q = s.point(t)
        return t, q, _len(_sub(q, p))
    ts = np.linspace(0, 1, n + 1)
    pts = _np_points(s, ts)
    d = (pts[:, 0] - p[0]) ** 2 + (pts[:, 1] - p[1]) ** 2
    idx = [int(i) for i in range(n + 1) if (i == 0 or d[i] <= d[i - 1]) and (i == n or d[i] <= d[i + 1])]
    idx.sort(key=lambda i: (round(float(d[i]), 12), i))
    best = (0.0, s.start, math.inf)
    for i in idx[:4]:
        t = float(ts[i])
        lo, hi = float(ts[max(0, i - 1)]), float(ts[min(n, i + 1)])
        for _ in range(16):
            q, d1, d2 = s.point(t), s.deriv(t, 1), s.deriv(t, 2)
            r = _sub(q, p)
            f = _dot(r, d1)
            fp = _dot(d1, d1) + _dot(r, d2)
            if abs(fp) < 1e-14: break
            step = f / fp
            nt = max(lo, min(hi, t - step))
            if abs(nt - t) < 1e-13:
                t = nt
                break
            t = nt
        q = s.point(t)
        dist = _len(_sub(q, p))
        if dist < best[2] - 1e-12: best = (t, q, dist)
    return best


def nearest(p, at):
    """Closest point on the curves to `at`: {"p": [x, y], "dist": d, "sub": i, "seg": j, "t": t}. None for an empty path.
    Ties resolve to the lowest subpath, then segment, then t, so the answer is deterministic."""
    q = normalize(p)
    target = (float(at[0]), float(at[1]))
    best = None
    for si, i, s in all_segments(q):
        b = s.bounds()
        dx, dy = max(b[0] - target[0], 0.0, target[0] - b[2]), max(b[1] - target[1], 0.0, target[1] - b[3])
        if best is not None and math.hypot(dx, dy) > best["dist"]: continue
        t, pt, dist = _nearest_on_seg(s, target)
        if best is None or dist < best["dist"] - 1e-9:
            best = {"p": [pt[0], pt[1]], "dist": dist, "sub": si, "seg": i, "t": t}
    return best


def _ctrl_box(s):
    xs, ys = [c[0] for c in s.pts], [c[1] for c in s.pts]
    return min(xs), min(ys), max(xs), max(ys)


def _flatness(s):
    a, b = s.start, s.end
    d = _sub(b, a)
    L = _len(d)
    if s.kind == "line": return 0.0
    if L < 1e-12: return max(_len(_sub(c, a)) for c in s.pts)
    return max(abs(_cross(d, _sub(c, a))) / L for c in s.pts[1:-1])


def _newton_pair(A, B, t, s):
    """Refine (t, s) so A(t) == B(s). Returns (t, s, dist) with parameters clamped to 0..1."""
    for _ in range(24):
        f = _sub(A.point(t), B.point(s))
        d1, d2 = A.deriv(t), B.deriv(s)
        a, b, c, d = d1[0], -d2[0], d1[1], -d2[1]
        det = a * d - b * c
        if abs(det) > 1e-14:
            dt, ds = (d * f[0] - b * f[1]) / det, (-c * f[0] + a * f[1]) / det
        else:  # tangent contact: gradient step on squared distance
            nA, nB = max(_dot(d1, d1), 1e-12), max(_dot(d2, d2), 1e-12)
            dt, ds = _dot(f, d1) / nA, -_dot(f, d2) / nB
        t2, s2 = max(0.0, min(1.0, t - dt)), max(0.0, min(1.0, s - ds))
        if abs(t2 - t) + abs(s2 - s) < 1e-13:
            t, s = t2, s2
            break
        t, s = t2, s2
    return t, s, _len(_sub(A.point(t), B.point(s)))


def _pair_hits(A, B, budget):
    """Parameter pairs where segments A and B meet, by bounding-box subdivision then Newton refinement.
    Long shared stretches are capped by `budget` and come back as dense hit clusters, which _cluster reports as overlap."""
    hits = []
    stack = [(A, 0.0, 1.0, B, 0.0, 1.0)]
    while stack:
        if budget[0] <= 0: break
        budget[0] -= 1
        a, t0, t1, b, s0, s1 = stack.pop()
        ba, bb = _ctrl_box(a), _ctrl_box(b)
        if ba[0] > bb[2] + 1e-7 or bb[0] > ba[2] + 1e-7 or ba[1] > bb[3] + 1e-7 or bb[1] > ba[3] + 1e-7: continue
        da = _len((ba[2] - ba[0], ba[3] - ba[1]))
        db = _len((bb[2] - bb[0], bb[3] - bb[1]))
        fa, fb = _flatness(a), _flatness(b)
        if (fa < 1e-3 and fb < 1e-3 and max(da, db) < 8.0) or max(da, db) < 0.02:
            u, v = _chord_hit(a, b)
            t, s, dist = _newton_pair(A, B, t0 + (t1 - t0) * u, s0 + (s1 - s0) * v)
            if dist <= 1e-6:
                hits.append((t, s))
            continue
        if da >= db:
            l, r = a.split(0.5)
            m = (t0 + t1) / 2
            stack.append((r, m, t1, b, s0, s1))
            stack.append((l, t0, m, b, s0, s1))
        else:
            l, r = b.split(0.5)
            m = (s0 + s1) / 2
            stack.append((a, t0, t1, r, m, s1))
            stack.append((a, t0, t1, l, s0, m))
    return hits


def _chord_hit(a, b):
    p, r = a.start, _sub(a.end, a.start)
    q, s = b.start, _sub(b.end, b.start)
    d = _cross(r, s)
    if abs(d) < 1e-12: return 0.5, 0.5
    w = _sub(q, p)
    return max(-0.25, min(1.25, _cross(w, s) / d)), max(-0.25, min(1.25, _cross(w, r) / d))


def _cluster(hits, A, B, a_ref, b_ref):
    """Merge duplicate hits, turning long runs of hits into a single overlap entry."""
    if not hits: return []
    hits.sort()
    groups, cur = [], [hits[0]]
    for h in hits[1:]:
        pa, pb = A.point(cur[-1][0]), A.point(h[0])
        if _len(_sub(pa, pb)) <= 0.05: cur.append(h)
        else:
            groups.append(cur)
            cur = [h]
    groups.append(cur)
    out = []
    for g in groups:
        pts = [A.point(h[0]) for h in g]
        span = _len(_sub(pts[0], pts[-1]))
        if span > 0.5 and len(g) >= 4:
            out.append({"kind": "overlap", "p": _round_pt(pts[0]), "end": _round_pt(pts[-1]), "a": list(a_ref) + [round(g[0][0], 9), round(g[-1][0], 9)], "b": list(b_ref) + [round(g[0][1], 9), round(g[-1][1], 9)]})
        else:
            h = g[len(g) // 2]
            out.append({"kind": "point", "p": _round_pt(A.point(h[0])), "a": list(a_ref) + [round(h[0], 9)], "b": list(b_ref) + [round(h[1], 9)]})
    return out


def _round_pt(p): return [round(p[0], 6) + 0.0, round(p[1], 6) + 0.0]


def _pair_entries(s, q, a_ref, b_ref):
    """Hit entries of two segments. Straight overlaps and identical curves are answered directly; subdivision would
    otherwise grind through a long shared stretch."""
    if s.kind == "line" and q.kind == "line":
        e = _line_overlap(s, q, a_ref, b_ref)
        if e is not None: return [e]
    if s == q or s == q.reversed():
        flip = s != q
        return [{"kind": "overlap", "p": _round_pt(s.start), "end": _round_pt(s.end), "a": list(a_ref) + [0.0, 1.0],
                 "b": list(b_ref) + ([1.0, 0.0] if flip else [0.0, 1.0])}]
    return _cluster(_pair_hits(s, q, [40000]), s, q, a_ref, b_ref)


def _line_overlap(s, q, a_ref, b_ref):
    p0, d = s.start, _sub(s.end, s.start)
    q0, e = q.start, _sub(q.end, q.start)
    L = _len(d)
    if L < 1e-9 or _len(e) < 1e-9 or abs(_cross(d, e)) > 1e-9 * L * _len(e): return None
    if abs(_cross(d, _sub(q0, p0))) > 1e-7 * L: return None
    t0, t1 = sorted((_dot(_sub(q0, p0), d) / (L * L), _dot(_sub(q.end, p0), d) / (L * L)))
    lo, hi = max(0.0, t0), min(1.0, t1)
    if hi - lo <= 1e-9: return None
    a, b = s.point(lo), s.point(hi)
    ee = _dot(e, e)
    return {"kind": "overlap", "p": _round_pt(a), "end": _round_pt(b), "a": list(a_ref) + [round(lo, 9), round(hi, 9)],
            "b": list(b_ref) + [round(_dot(_sub(a, q0), e) / ee, 9), round(_dot(_sub(b, q0), e) / ee, 9)]}


def _box_overlap(a, b, pad=1e-7):
    return not (a[0] > b[2] + pad or b[0] > a[2] + pad or a[1] > b[3] + pad or b[1] > a[3] + pad)


def intersections(a, b):
    """Every meeting of the curves of paths a and b, sorted. Each entry is {"kind": "point", "p": [x, y], "a": [sub, seg, t],
    "b": [sub, seg, t]}, or {"kind": "overlap", "p": start, "end": end, "a": [sub, seg, t0, t1], "b": [...]} where two curves
    coincide along a stretch."""
    A, B = normalize(a), normalize(b)
    out = []
    sb = [(si, j, s, s.bounds()) for si, j, s in all_segments(B)]
    for si, i, s in all_segments(A):
        bs = s.bounds()
        for sj, j, q, bq in sb:
            if not _box_overlap(bs, bq): continue
            out.extend(_pair_entries(s, q, (si, i), (sj, j)))
    return _sort_hits(_dedup_nodes(out))


def _dedup_nodes(hits):
    """A hit on a shared node is found by both segments that meet there; keep one."""
    res, seen = [], []
    for h in sorted(hits, key=lambda x: (x["a"], x["b"])):
        if h["kind"] == "point" and any(s["kind"] == "point" and _len(_sub(s["p"], h["p"])) < 1e-5 for s in seen):
            continue
        seen.append(h)
        res.append(h)
    return res


def _sort_hits(hits): return sorted(hits, key=lambda x: (x["a"], x["b"]))


def self_intersections(p):
    """Crossings of a path with itself, excluding the node shared by consecutive segments. Same entry form as intersections."""
    q = normalize(p)
    items = [(si, i, s, s.bounds()) for si, i, s in all_segments(q)]
    nseg = {si: sum(1 for x in items if x[0] == si) for si in range(len(q["subpaths"]))}
    closed = {si: q["subpaths"][si]["closed"] for si in range(len(q["subpaths"]))}
    out = []
    for ia, (si, i, s, bs) in enumerate(items):
        out.extend(_self_hits_within(s, si, i))
        for sj, j, r, br in items[ia + 1:]:
            if not _box_overlap(bs, br): continue
            adj = None
            if si == sj:
                if j == i + 1: adj = "next"
                elif closed[si] and i == 0 and j == nseg[si] - 1: adj = "prev"
            for h in _pair_entries(s, r, (si, i), (sj, j)):
                if h["kind"] == "point" and adj:
                    ta, tb = h["a"][2], h["b"][2]
                    if (adj == "next" and ta > 1 - 1e-6 and tb < 1e-6) or (adj == "prev" and ta < 1e-6 and tb > 1 - 1e-6):
                        continue
                out.append(h)
    return _sort_hits(_dedup_nodes(out))


def _self_hits_within(s, si, i):
    """A single cubic can loop; test its pieces against each other, skipping the joints between neighbouring pieces."""
    if s.kind != "cubic": return []
    n = 16
    pieces = [s.sub(k / n, (k + 1) / n) for k in range(n)]
    hits = []
    for a in range(n):
        for b in range(a + 1, n):
            if not _box_overlap(_ctrl_box(pieces[a]), _ctrl_box(pieces[b])): continue
            for t, u in _pair_hits(pieces[a], pieces[b], [40000]):
                if b == a + 1 and t > 1 - 1e-6 and u < 1e-6: continue
                hits.append(((a + t) / n, (b + u) / n))
    if not hits: return []
    hits.sort()
    uniq = []
    for h in hits:
        if not uniq or abs(h[0] - uniq[-1][0]) > 1e-6: uniq.append(h)
    return [{"kind": "point", "p": _round_pt(s.point(h[0])), "a": [si, i, round(h[0], 9)], "b": [si, i, round(h[1], 9)]} for h in uniq]
