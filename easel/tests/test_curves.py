#!/usr/bin/env python3
"""Tests for easel/curves.py. Run alone: `python easel/tests/test_curves.py` prints one JSON verdict.
`--sheet DIR` also renders a contact sheet of offsets, booleans and ribbons to DIR/curves_sheet.png."""
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
EASEL = os.path.dirname(HERE)
if EASEL not in sys.path: sys.path.insert(0, EASEL)

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402

import curves as C  # noqa: E402

CIRCLE = "M 0 50 C 0 22.4 22.4 0 50 0 C 77.6 0 100 22.4 100 50 C 100 77.6 77.6 100 50 100 C 22.4 100 0 77.6 0 50 Z"
K = 0.5522847498


def circle(cx, cy, r, ccw=False):
    k = r * K
    d = f"M {cx-r} {cy} C {cx-r} {cy-k} {cx-k} {cy-r} {cx} {cy-r} C {cx+k} {cy-r} {cx+r} {cy-k} {cx+r} {cy} C {cx+r} {cy+k} {cx+k} {cy+r} {cx} {cy+r} C {cx-k} {cy+r} {cx-r} {cy+k} {cx-r} {cy} Z"
    return C.parse_svg(d)


def rect(x, y, w, h): return C.parse_svg(f"M {x} {y} L {x+w} {y} L {x+w} {y+h} L {x} {y+h} Z")


def near(a, b, eps=1e-6): return abs(a - b) <= eps
def dense(seg, n=2000): return np.array([seg.point(i / n) for i in range(n + 1)])


def poly_of(p, sub=0, tol=0.002):
    return np.array(C.flatten(p, tol)[sub]["points"], dtype=float)


def hausdorff(p, q, tol=0.01):
    """Symmetric Hausdorff distance between the outlines of two paths."""
    def lines(path):
        ls = []
        for f in C.flatten(path, tol):
            pts = f["points"] + ([f["points"][0]] if f["closed"] else [])
            if len(pts) >= 2: ls.append(LineString(pts))
        return shapely.union_all(ls)
    a, b = lines(p), lines(q)
    pa = shapely.points(shapely.get_coordinates(shapely.segmentize(a, 0.5)))
    pb = shapely.points(shapely.get_coordinates(shapely.segmentize(b, 0.5)))
    return max(float(shapely.distance(pa, b).max()), float(shapely.distance(pb, a).max()))


def seg_set(p):
    return {(s.kind,) + tuple(tuple(c) for c in s.pts) for _, _, s in C.all_segments(p)}


def geom_ok(p):
    """A boolean/offset result must be a usable PATH: valid schema, no crossings, consistent area."""
    assert C.validate(p) == [], C.validate(p)
    g = C.to_shapely(p)
    assert g.is_valid
    return g


# ---------------------------------------------------------------------------------------------------------- parsing
def test_svg_roundtrip_exact():
    for d in [CIRCLE, "M 0 0 L 10 0 L 10 10 Z", "M 1.5 2.25 Q 4 8 9 1 L 12 3", "M 0 0 C 1 2 3 4 5 6 Q 7 8 9 10",
              "M 0 0 L 5 5 Z M 10 10 C 11 11 12 12 13 13 Z"]:
        p = C.parse_svg(d)
        assert C.to_svg(p) == d, (C.to_svg(p), d)
        assert C.validate(p) == [], C.validate(p)
        q = C.parse_svg(C.to_svg(p))
        assert seg_set(p) == seg_set(q)


def test_svg_relative_implicit_and_shorthand():
    a = C.parse_svg("m 10 10 l 5 0 l 0 5 z")
    b = C.parse_svg("M 10 10 L 15 10 L 15 15 Z")
    assert seg_set(a) == seg_set(b)
    c = C.parse_svg("M0,0 10,0 10,10")  # implicit lineto, commas, no spaces
    assert [n["p"] for n in c["subpaths"][0]["nodes"]] == [[0, 0], [10, 0], [10, 10]]
    d = C.parse_svg("M 0 0 C 0 10 10 10 10 0 S 20 -10 20 0")
    assert C.segments(d)[1].pts[1] == (10.0, -10.0)
    e = C.parse_svg("M 0 0 Q 5 10 10 0 T 20 0")
    assert C.segments(e)[1].kind == "quad" and C.segments(e)[1].pts[1] == (15.0, -10.0)
    f = C.parse_svg("M-1.5-2.5L.5.25 1e1 2E0")
    assert [n["p"] for n in f["subpaths"][0]["nodes"]] == [[-1.5, -2.5], [.5, .25], [10, 2]]


def test_svg_rejects_malformed():
    for bad in ["L 1 1", "M 0 0 C 1 2", "M 0 0 A 1 1 0 0 0 5 5", "M 0 0 # 1", "1 2"]:
        try:
            C.parse_svg(bad)
        except C.CurveError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_quadratic_keeps_kind_and_control_point():
    p = C.parse_svg("M 0 0 Q 30 60 60 0 L 90 0")
    a = p["subpaths"][0]["nodes"][0]
    assert a["seg"] == "quad" and a["q"] == [30, 60]
    s = C.segments(p)[0]
    assert s.kind == "quad" and s.pts[1] == (30.0, 60.0)
    # the elevated cubic handles trace the identical curve
    c = C.Seg("cubic", s.cubic_pts())
    for t in (0.1, 0.37, 0.5, 0.91):
        assert np.allclose(s.point(t), c.point(t), atol=1e-9)
    assert "Q 30 60 60 0" in C.to_svg(p)
    # editing the end node keeps it a quadratic, with its control point where it was
    q = C.move_node(p, "n2", (5, 7))
    s2 = C.segments(q)[0]
    assert s2.kind == "quad" and s2.pts[1] == (30.0, 60.0) and s2.end == (65.0, 7.0)
    assert "Q 30 60 65 7" in C.to_svg(q)
    # reversal keeps the kind and the same control point
    r = C.reverse(p)
    assert [s.kind for s in C.segments(r)] == ["line", "quad"]
    assert C.segments(r)[1].pts[1] == (30.0, 60.0)


def test_control_points_retained_through_edit_chain():
    p = C.parse_svg("M 0 0 C 10 30 40 30 50 0 Q 75 -30 100 0 L 120 20")
    ids = C.node_ids(p)
    before = C.segments(p)
    q = C.move_node(p, ids[1], (0, 0))
    q = C.set_join(q, ids[1], "corner")
    q = C.translate(C.translate(q, 11, -7), -11, 7)
    after = C.segments(q)
    for a, b in zip(before, after):
        assert a.kind == b.kind
        assert np.allclose(a.pts, b.pts, atol=1e-9), (a, b)
    # JSON replay is lossless
    r = json.loads(json.dumps(q))
    assert C.to_svg(r) == C.to_svg(q)


def test_validate_catches_planted_defects():
    good = C.parse_svg(CIRCLE)
    assert C.validate(good) == []
    cases = [
        ("duplicate", lambda p: p["subpaths"][0]["nodes"][1].__setitem__("id", "n1"), "duplicate node id"),
        ("join", lambda p: p["subpaths"][0]["nodes"][0].__setitem__("join", "wobbly"), "unknown join"),
        ("nan", lambda p: p["subpaths"][0]["nodes"][0].__setitem__("p", [float("nan"), 0]), "not a finite pair"),
        ("quad", lambda p: (p["subpaths"][0]["nodes"][0].__setitem__("seg", "quad"), p["subpaths"][0]["nodes"][0].pop("q", None)), "quad without q"),
        ("closed", lambda p: p["subpaths"][0].__setitem__("closed", 1), "closed must be a bool"),
    ]
    for name, plant, needle in cases:
        p = json.loads(json.dumps(good))
        plant(p)
        probs = C.validate(p)
        assert any(needle in x for x in probs), (name, probs)


# ---------------------------------------------------------------------------------------------------------- flatten
def test_flatten_tolerance_and_rounding():
    segs = [C.Seg("cubic", ((0, 0), (40, 120), (160, -80), (200, 40))), C.Seg("quad", ((0, 0), (90, 200), (180, 0))),
            C.Seg("cubic", ((0, 0), (300, 0), (-200, 0), (100, 0)))]
    for s in segs:
        p = C.from_segments([s])
        for tol in (0.5, 0.05):
            pts = C.flatten(p, tol)[0]["points"]
            line = LineString(pts)
            d = dense(s, 3000)
            err = float(shapely.distance(shapely.points(d), line).max())
            assert err <= tol + 8e-4, (s, tol, err)
            # rounded to the 1e-3 grid, no repeated consecutive points
            assert all(abs(c * 1000 - round(c * 1000)) < 1e-6 for q in pts for c in q)
            assert all(pts[i] != pts[i + 1] for i in range(len(pts) - 1))
            assert pts[0] == [round(s.start[0], 3), round(s.start[1], 3)]
            assert pts[-1] == [round(s.end[0], 3), round(s.end[1], 3)]


def test_flatten_check_catches_crude_polyline():
    """Planted defect: the same measurement must reject a 4-point approximation."""
    s = C.Seg("cubic", ((0, 0), (40, 120), (160, -80), (200, 40)))
    crude = [s.point(i / 3) for i in range(4)]
    err = float(shapely.distance(shapely.points(dense(s, 3000)), LineString(crude)).max())
    assert err > C.FLATTEN_TOL * 10, err


def test_flatten_fixed_tolerance_not_resolution():
    p = C.parse_svg(CIRCLE)
    a = C.flatten(p)
    assert a == C.flatten(p, C.FLATTEN_TOL)
    assert len(C.flatten(p, 0.5)[0]["points"]) < len(a[0]["points"]) < len(C.flatten(p, 0.005)[0]["points"])
    # closed rings do not repeat their first point
    pts = a[0]["points"]
    assert pts[0] != pts[-1]


def test_flatten_step_count_independent_of_position():
    s = C.Seg("cubic", ((0, 0), (10, 30), (40, 30), (50, 0)))
    moved = C.Seg("cubic", tuple((x + 1000, y - 500) for x, y in s.pts))
    assert s.steps(0.05) == moved.steps(0.05)


def test_flatten_handles_degenerate_input():
    p = C.parse_svg("M 5 5 L 5 5 C 5 5 5 5 5 5 Q 5 5 5 5")
    assert C.validate(p) == []
    out = C.flatten(p)
    assert out[0]["points"] == [[5, 5]]
    assert C.flatten(C.path([])) == []
    assert C.to_shapely(p).is_empty


# ------------------------------------------------------------------------------------------------------------ joins
def test_join_types_inferred_mixed():
    p = C.parse_svg("M 0 0 C 0 10 10 10 10 0 C 10 -5 20 -10 20 0 C 15 5 30 5 30 0 L 40 0 L 50 10")
    joins = {n["id"]: n["join"] for n in p["subpaths"][0]["nodes"]}
    assert joins["n1"] == "corner"          # open end
    assert joins["n2"] == "smooth"          # collinear handles, different lengths
    assert joins["n3"] == "cusp"            # two independent handles
    assert joins["n4"] == "corner"          # curve into a line, not tangent
    assert joins["n5"] == "corner"          # line vertex
    q = C.parse_svg("M 0 0 C 0 10 10 10 10 0 C 10 -10 20 -10 20 0")
    assert q["subpaths"][0]["nodes"][1]["join"] == "symmetric"
    r = C.parse_svg("M 0 0 L 10 0 C 15 0 20 5 20 10")
    assert r["subpaths"][0]["nodes"][1]["join"] == "smooth"


def test_set_handle_respects_join():
    base = C.parse_svg("M 0 0 C 0 10 10 10 10 0 C 10 -5 20 -10 20 0")
    a = C.set_join(base, "n2", "smooth")
    a = C.set_handle(a, "n2", "out", (5, 5))
    n = C.find_node(a, "n2")[2]
    assert near(C._cross(n["in"], n["out"]), 0, 1e-9) and C._dot(n["in"], n["out"]) < 0
    assert near(C._len(n["in"]), C._len(C.find_node(base, "n2")[2]["in"]), 1e-9)  # smooth keeps the other length
    b = C.set_join(base, "n2", "symmetric")
    b = C.set_handle(b, "n2", "out", (3, 4))
    n = C.find_node(b, "n2")[2]
    assert np.allclose(n["in"], (-3, -4))
    c = C.set_join(base, "n2", "cusp")
    held = C.find_node(c, "n2")[2]["in"]
    c = C.set_handle(c, "n2", "out", (9, 1))
    n = C.find_node(c, "n2")[2]
    assert n["in"] == held and n["out"] == [9, 1]
    d = C.set_join(base, "n2", "corner")
    d2 = C.set_handle(d, "n2", "in", (4, 0))
    assert C.find_node(d2, "n2")[2]["out"] == C.find_node(d, "n2")[2]["out"]


def test_relax_preserves_every_join():
    p = C.parse_svg("M 0 0 C 10 20 20 20 30 0 C 40 -20 50 -20 60 0 L 70 -30 C 80 -20 90 20 100 0 C 110 -20 120 40 130 0")
    p = C.set_join(p, "n2", "symmetric")
    p = C.set_join(p, "n3", "smooth")
    p = C.set_join(p, "n4", "corner")
    p = C.set_join(p, "n5", "cusp")
    before = {n["id"]: (n["join"], list(n["p"])) for n in p["subpaths"][0]["nodes"]}
    q = C.relax(p, amount=0.4, iterations=3)
    for n in q["subpaths"][0]["nodes"]:
        join, at = before[n["id"]]
        assert n["join"] == join
        if join in ("corner", "cusp"): assert n["p"] == at, n
    res = C.join_residuals(q)
    assert max(res.values()) < 1e-6, res
    moved = sum(1 for n in q["subpaths"][0]["nodes"] if n["p"] != before[n["id"]][1])
    assert moved >= 2


def test_join_residual_detects_planted_break():
    p = C.parse_svg(CIRCLE)
    assert max(C.join_residuals(p).values()) < 1e-6
    q = json.loads(json.dumps(p))
    q["subpaths"][0]["nodes"][1]["out"] = [14, 9]
    assert C.join_residuals(q)["n2"] > 1.0


# ------------------------------------------------------------------------------------------------ tangent and curvature
def test_tangent_and_curvature_queries_analytic():
    s = C.Seg("cubic", ((0, 0), (0, 10), (10, 10), (10, 0)))
    assert np.allclose(s.tangent(0.0), (0, 1)) and np.allclose(s.tangent(1.0), (0, -1)) and np.allclose(s.tangent(0.5), (1, 0))
    # circle arc approximation: curvature close to 1/r everywhere
    r = 37.0
    p = circle(0, 0, r)
    for si, i, sg in C.all_segments(p):
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            assert near(abs(sg.curvature(t)), 1 / r, 0.03 / r), (t, sg.curvature(t))
    # quadratic y = x^2 : known curvature 2 at the apex
    q = C.Seg("quad", ((-1, 1), (0, -1), (1, 1)))
    assert near(q.curvature(0.5), 2.0, 1e-9)
    assert near(C.Seg("line", ((0, 0), (5, 5))).curvature(0.3), 0.0)


def test_tangent_survives_degenerate_segments():
    cases = [
        C.Seg("cubic", ((0, 0), (0, 0), (10, 10), (20, 0))),           # zero first handle
        C.Seg("cubic", ((0, 0), (10, 10), (20, 0), (20, 0))),          # zero last handle
        C.Seg("cubic", ((5, 5), (5, 5), (5, 5), (15, 5))),             # all but the end coincide
        C.Seg("quad", ((0, 0), (0, 0), (10, 0))),
        C.Seg("line", ((3, 3), (3, 3))),
        C.Seg("cubic", ((1, 1), (1, 1), (1, 1), (1, 1))),
    ]
    for s in cases:
        for t in (0.0, 0.5, 1.0):
            u = s.tangent(t)
            assert all(math.isfinite(x) for x in u), (s, t)
            k = s.curvature(t)
            assert not math.isnan(k), (s, t)
    assert C.Seg("cubic", ((1, 1), (1, 1), (1, 1), (1, 1))).tangent(0.3) == (0.0, 0.0)
    # true cusp: speed zero at t=0.5, tangent still defined
    cusp = C.Seg("cubic", ((0, 0), (10, 10), (0, 10), (10, 0)))
    assert all(math.isfinite(x) for x in cusp.tangent(0.5)) and _unit_len(cusp.tangent(0.5)) > 0.9


def _unit_len(v): return math.hypot(v[0], v[1])


def test_constrained_tangent_survives_neighbour_edit():
    p = C.parse_svg("M 0 0 C 10 20 20 20 30 0 C 40 -20 50 -20 60 0 L 90 30")
    cons = [{"kind": "tangent", "node": "n2", "dir": [1, -1], "side": "both"}]
    p = C.apply_constraints(p, cons)
    assert all(c["ok"] for c in C.check_constraints(p, cons))
    for nid, delta in [("n1", (5, -8)), ("n3", (-12, 20)), ("n2", (3, 3))]:
        p = C.move_node(p, nid, delta, cons)
        assert all(c["ok"] for c in C.check_constraints(p, cons)), nid
    # planted defect: without re-solving, moving the handle breaks it and the checker says so
    bad = C.set_handle(p, "n2", "out", (0, 9), enforce=False)
    assert not all(c["ok"] for c in C.check_constraints(bad, cons))


def test_curvature_constraint_cubic_and_quad():
    p = C.parse_svg("M 0 0 C 20 0 40 20 60 40")
    q = C.set_curvature(p, "n1", 0.015, "out")
    assert near(C.node_curvature(q, "n1", "out"), 0.015, 1e-9)
    assert np.allclose(C.node_tangent(q, "n1", "out"), C.node_tangent(p, "n1", "out"))
    # far tangent kept when the far handle can slide
    assert np.allclose(C.node_tangent(q, "n2", "in"), C.node_tangent(p, "n2", "in"), atol=1e-6)
    # 'in' side
    r = C.set_curvature(p, "n2", -0.02, "in")
    assert near(C.node_curvature(r, "n2", "in"), -0.02, 1e-9)
    # quadratic: stays a quadratic, solved along the tangent
    a = C.parse_svg("M 0 0 Q 30 0 60 40")
    b = C.set_curvature(a, "n1", 0.02, "out")
    assert C.segments(b)[0].kind == "quad"
    assert near(C.node_curvature(b, "n1", "out"), 0.02, 1e-9)
    try:
        C.set_curvature(a, "n1", -0.02, "out")
    except C.CurveError:
        pass
    else:
        raise AssertionError("quadratic accepted an unreachable curvature")


def test_g2_constraint_and_stable_after_edit():
    p = C.parse_svg("M 0 0 C 10 30 30 30 40 10 C 50 -10 70 -10 80 20")
    p = C.set_join(p, "n2", "smooth")
    cons = [{"kind": "g2", "node": "n2"}]
    p = C.apply_constraints(p, cons)
    assert all(c["ok"] for c in C.check_constraints(p, cons))
    q = C.move_node(p, "n1", (-6, 9), cons)
    assert all(c["ok"] for c in C.check_constraints(q, cons))
    assert max(C.join_residuals(q).values()) < 1e-6


# ------------------------------------------------------------------------------------------------- shared boundaries
def neckline():
    """A dress and a skin area that share a neckline: the skin's boundary runs the opposite way round."""
    dress = C.parse_svg("M 0 40 C 20 60 60 60 80 40 L 80 120 L 0 120 Z")
    skin = C.parse_svg("M 80 40 C 60 60 20 60 0 40 L 0 0 L 80 0 Z")
    return {"dress": dress, "skin": skin}


def test_shared_boundary_edit_no_gap():
    paths = neckline()
    links = C.find_links(paths)
    assert len(links) == 1 and links[0]["kind"] == "boundary", links
    assert links[0]["a"][1] == ["n1", "n2"] or links[0]["a"][1] == ["n2", "n1"], links
    out = C.set_handle(paths["dress"], "n1", "out", (0, 45), enforce=False)
    moved = dict(paths, dress=C.move_node(out, "n2", (6, -4)))
    fixed = C.propagate(moved, links, "dress")
    assert max(g["gap"] for g in C.link_gaps(fixed, links)) == 0.0
    # the skin kept its own other nodes
    assert C.find_node(fixed["skin"], "n3")[2]["p"] == [0, 0]
    # no gap in actual area either: the union of the two is one piece with no slit
    u = C.union(fixed["dress"], fixed["skin"])
    assert len(u["subpaths"]) == 1
    assert near(C.area(u), C.area(fixed["dress"]) + C.area(fixed["skin"]), 0.05)


def test_shared_boundary_gap_detector_catches_drift():
    paths = neckline()
    links = C.find_links(paths)
    drifted = dict(paths, skin=C.move_node(paths["skin"], "n1", (0.5, 0)))
    assert max(g["gap"] for g in C.link_gaps(drifted, links)) > 0.4


def test_shared_endpoint_moves_together():
    a = C.parse_svg("M 0 0 C 10 10 20 10 30 0")
    b = C.parse_svg("M 30 0 C 40 -10 50 -10 60 0")
    paths = {"a": a, "b": b}
    links = [C.link_nodes("a", "n2", "b", "n1")]
    out = C.move_shared(paths, links, "a", "n2", (4, 9))
    assert C.find_node(out["a"], "n2")[2]["p"] == C.find_node(out["b"], "n1")[2]["p"] == [34, 9]
    assert out["b"]["subpaths"][0]["nodes"][1]["p"] == [60, 0]
    assert C.link_gaps(out, links)[0]["gap"] == 0.0


def test_shared_boundary_quad_and_reversed_direction():
    a = C.parse_svg("M 0 0 Q 20 30 40 0 L 40 40 L 0 40 Z")
    b = C.parse_svg("M 40 0 Q 20 30 0 0 L 0 -40 L 40 -40 Z")
    paths = {"a": a, "b": b}
    links = C.find_links(paths)
    assert links[0]["kind"] == "boundary", links
    a2 = C.set_point(a, "n2", (55, 3))
    a2["subpaths"][0]["nodes"][0]["q"] = [30, 50]
    a2 = C.normalize(a2)
    fixed = C.propagate({"a": a2, "b": b}, links, "a")
    assert max(g["gap"] for g in C.link_gaps(fixed, links)) == 0.0
    s = C.segments(fixed["b"])[0]
    assert s.kind == "quad" and s.pts[1] == (30.0, 50.0)


# ------------------------------------------------------------------------------------------- open/closed, editing ops
def test_open_and_closed_ops():
    open_p = C.parse_svg("M 0 0 C 10 20 20 20 30 0 Q 45 -30 60 0 L 70 0")
    closed_p = C.parse_svg("M 0 0 C 10 20 20 20 30 0 Q 45 -30 60 0 L 70 0 Z")
    assert not open_p["subpaths"][0]["closed"] and closed_p["subpaths"][0]["closed"]
    assert len(C.segments(open_p)) == 3 and len(C.segments(closed_p)) == 4
    for p in (open_p, closed_p):
        assert C.validate(p) == []
        r = C.reverse(C.reverse(p))
        assert np.allclose([n["p"] for n in r["subpaths"][0]["nodes"]], [n["p"] for n in p["subpaths"][0]["nodes"]])
        assert seg_set(r) == seg_set(p)
        assert hausdorff(C.reverse(p), p) < 1e-3
        assert near(C.length(C.reverse(p)), C.length(p), 1e-9)
        m = C.transform(p, (2, 0, 0, 2, 7, -3))
        assert near(C.length(m), 2 * C.length(p), 1e-6)
    assert not C.reverse(open_p)["subpaths"][0]["closed"] and C.reverse(closed_p)["subpaths"][0]["closed"]
    assert near(C.bounds(closed_p)[3], C.bounds(open_p)[3], 1e-9)


def test_insert_node_preserves_shape():
    for d in ["M 0 0 C 10 30 40 30 50 0 Q 75 -30 100 0 L 120 20", "M 0 0 Q 20 40 40 0 C 60 -40 80 40 100 0 Z"]:
        p = C.parse_svg(d)
        q, nid = C.insert_node(p, 0, 1, 0.37)
        assert nid not in C.node_ids(p)
        assert len(C.node_ids(q)) == len(C.node_ids(p)) + 1
        assert hausdorff(p, q) < 0.03
        src, left, right = C.segments(p)[1], C.segments(q)[1], C.segments(q)[2]
        assert left.kind == right.kind == src.kind
        assert np.allclose(left.point(0.5), src.point(0.37 / 2), atol=1e-9) and np.allclose(right.point(0.5), src.point((1 + 0.37) / 2), atol=1e-9)
    # the original ids are kept in order
    assert C.node_ids(q)[0] == "n1"


def test_delete_node_bridges_curve():
    p = C.parse_svg("M 0 0 C 10 30 40 30 50 0 C 60 -30 90 -30 100 0")
    q = C.delete_node(p, "n2")
    assert C.node_ids(q) == ["n1", "n3"]
    assert C.segments(q)[0].kind == "cubic"
    assert C.bounds(q)[0] == 0 and C.bounds(q)[2] == 100
    c = C.parse_svg(CIRCLE)
    r = C.delete_node(c, "n1")
    assert len(C.segments(r)) == 3 and r["subpaths"][0]["closed"]
    assert hausdorff(c, r) < 15
    s = C.parse_svg("M 0 0 L 10 0 L 20 0")
    t = C.delete_node(s, "n3")
    assert C.node_ids(t) == ["n1", "n2"] and t["subpaths"][0]["nodes"][1]["out"] is None
    for bad in ("nope",):
        try:
            C.delete_node(p, bad)
        except C.CurveError:
            continue
        raise AssertionError


# ----------------------------------------------------------------------------------------------- compound and holes
def donut():
    return C.path(C.parse_svg(CIRCLE)["subpaths"] + C.translate(C.parse_svg(CIRCLE.replace("M 0 50", "M 0 50")), 0, 0)["subpaths"][:0]) if False else C.parse_svg(
        CIRCLE + " M 30 50 C 30 39 39 30 50 30 C 61 30 70 39 70 50 C 70 61 61 70 50 70 C 39 70 30 61 30 50 Z")


def test_compound_evenodd_and_nonzero():
    p = donut()
    assert len(p["subpaths"]) == 2
    g = C.to_shapely(p)
    assert near(g.area, math.pi * (50 ** 2 - 20 ** 2), 15), g.area
    assert g.contains(Point(10, 50)) and not g.contains(Point(50, 50))
    # nonzero: same-direction nested subpaths fill the hole, opposite-direction subpaths leave it
    same = dict(p, fill_rule="nonzero")
    assert C.to_shapely(same).contains(Point(50, 50))
    inner = C.path([p["subpaths"][1]])
    opposite = C.path([p["subpaths"][0], C.reverse(inner)["subpaths"][0]], "nonzero")
    assert not C.to_shapely(opposite).contains(Point(50, 50))
    assert C.path([], "evenodd")["fill_rule"] == "evenodd"


def test_compound_hole_survives_offset_as_curves():
    p = donut()
    o = C.offset(p, 4)
    assert len(o["subpaths"]) == 2
    d = C.to_svg(o, precision=3)
    assert " C " in d and d.count("M") == 2 and d.count("Z") == 2
    g = geom_ok(o)
    # outer grew and the hole shrank by the offset distance
    assert near(g.area, math.pi * (54 ** 2 - 16 ** 2), 20), g.area
    assert g.contains(Point(50, 30)) and not g.contains(Point(50, 50)) and g.contains(Point(-2, 50))
    i = C.offset(p, -4)
    h = geom_ok(i)
    assert near(h.area, math.pi * (46 ** 2 - 24 ** 2), 20), h.area
    # the hole survives export and parse as curves
    r = C.parse_svg(C.to_svg(o))
    assert near(C.area(r), C.area(o), 1e-3)


def test_pen_shape_output():
    p = donut()
    s = C.to_pen_shape(p)
    assert s["type"] == "difference" and s["of"][0]["type"] == "poly" and len(s["of"]) == 2
    t = C.to_pen_shape(rect(0, 0, 10, 10))
    assert t["type"] == "poly" and len(t["points"]) == 4
    m = C.to_pen_shape(C.path(rect(0, 0, 5, 5)["subpaths"] + rect(20, 0, 5, 5)["subpaths"]))
    assert m["type"] == "union" and len(m["of"]) == 2


# --------------------------------------------------------------------------------------------------------- booleans
def test_boolean_keeps_original_curves():
    a = circle(0, 0, 50)
    bar = rect(20, -10, 80, 20)
    for name, result in (("union", C.union(a, bar)), ("difference", C.difference(a, bar))):
        g = geom_ok(result)
        kept = seg_set(a) & seg_set(result)
        assert len(kept) >= 2, (name, kept)  # the two far quadrants are original, control points intact
        kinds = {k[0] for k in seg_set(result)}
        assert "cubic" in kinds and "line" in kinds
    i = C.intersection(a, bar)
    assert any(s.kind == "cubic" for _, _, s in C.all_segments(i)), C.to_svg(i)
    # the cut curves are exact sub-curves: every sample lies on the original circle
    for _, _, s in C.all_segments(i):
        if s.kind != "cubic": continue
        for t in (0.0, 0.3, 0.6, 1.0):
            q = s.point(t)
            d = C.nearest(a, q)["dist"]
            assert d < 2e-3, (q, d)


def test_boolean_area_identities():
    a = circle(0, 0, 50)
    b = C.translate(circle(0, 0, 40), 45, 10)
    tol = 0.002
    u, i, d = C.area(C.union(a, b), tol), C.area(C.intersection(a, b), tol), C.area(C.difference(a, b), tol)
    xo = C.area(C.xor(a, b), tol)
    A, B = C.area(a, tol), C.area(b, tol)
    assert near(u + i, A + B, 0.3), (u, i, A, B)
    assert near(d + i, A, 0.3)
    assert near(xo, u - i, 0.3)
    for p in (C.union(a, b), C.intersection(a, b), C.difference(a, b)):
        geom_ok(p)
        assert C.self_intersections(p) == [], C.to_svg(p)[:200]
    # xor's two lunes legitimately touch at the two crossing points, and nothing else
    assert len(C.self_intersections(C.xor(a, b))) == 2


def test_boolean_tangent_touching_circles():
    a = circle(0, 0, 30)
    b = circle(60, 0, 30)  # touch exactly at (30, 0)
    u = C.union(a, b)
    assert near(C.area(u), C.area(a) + C.area(b), 0.5)
    geom_ok(u)
    assert len(C.segments(u, 0)) >= 4
    i = C.intersection(a, b)
    assert C.area(i) < 0.05 and C.validate(i) == []


def test_boolean_shared_edge_no_slit():
    a = rect(0, 0, 10, 10)
    b = rect(10, 0, 10, 10)
    u = C.union(a, b)
    assert len(u["subpaths"]) == 1 and near(C.area(u), 200, 1e-6)
    # shared curved edge, one path running the opposite way
    c = C.parse_svg("M 0 0 C 10 20 30 20 40 0 L 40 -30 L 0 -30 Z")
    d = C.parse_svg("M 40 0 C 30 20 10 20 0 0 L 0 40 L 40 40 Z")
    v = C.union(c, d)
    assert len(v["subpaths"]) == 1
    assert near(C.area(v), C.area(c) + C.area(d), 0.2)
    geom_ok(v)


def test_boolean_self_touching_and_self_crossing_input():
    bow = C.parse_svg("M 0 0 L 40 40 L 40 0 L 0 40 Z")  # crossing square
    g = C.to_shapely(bow)
    assert near(g.area, 800, 1e-3) and g.is_valid
    assert g.geom_type == "MultiPolygon" and len(g.geoms) == 2
    p = C.union(bow, rect(100, 100, 5, 5))
    assert len(p["subpaths"]) == 3
    assert near(C.area(p), 825, 1e-3)
    # a curve that loops over itself: evenodd keeps the two outer lobes, not the doubled core
    loop = C.parse_svg("M 0 0 C 100 100 -40 100 60 0 Z")
    cleaned = C.clean(loop)
    geom_ok(cleaned)
    # the lobes of a cleaned figure may touch at the old crossing point, but only at nodes, never along an edge
    for h in C.self_intersections(cleaned):
        assert h["kind"] == "point" and h["a"][2] in (0.0, 1.0) and h["b"][2] in (0.0, 1.0), h
    # a ring pinched against itself at a point
    pinch = C.parse_svg("M 0 0 L 40 0 L 40 40 L 20 0 L 0 40 Z")
    c2 = C.clean(pinch)
    geom_ok(c2)
    assert near(C.area(c2), C.area(pinch), 1e-3)
    # a triple-loop ring, even-odd
    star = C.parse_svg("M 50 0 L 79 90 L 2 35 L 98 35 L 21 90 Z")
    s_e = C.to_shapely(star)
    s_n = C.to_shapely(dict(star, fill_rule="nonzero"))
    assert s_e.area < s_n.area - 500
    assert not s_e.contains(Point(50, 50)) and s_n.contains(Point(50, 50))


def test_boolean_identical_empty_and_disjoint():
    a = circle(0, 0, 25)
    assert seg_set(C.union(a, a)) == seg_set(a), C.to_svg(C.union(a, a))
    assert seg_set(C.intersection(a, a)) == seg_set(a)
    e = C.difference(a, a)
    assert e["subpaths"] == [] and C.validate(e) == []
    far = circle(500, 500, 10)
    dj = C.intersection(a, far)
    assert dj["subpaths"] == []
    both = C.union(a, far)
    assert len(both["subpaths"]) == 2
    assert seg_set(a) <= seg_set(both)
    empty = C.path([])
    assert C.union(empty, empty)["subpaths"] == []
    assert seg_set(C.union(a, empty)) == seg_set(a)
    r = {}
    assert C.difference(a, circle(0, 0, 30), report=r)["subpaths"] == [] and r["empty"] is True


def test_boolean_source_ids_and_joins_survive():
    a = circle(0, 0, 50)
    a = C.normalize(a)
    u = C.union(a, rect(40, -5, 40, 10))
    # a node well away from the cut keeps its identity and join
    survivors = [n for sp in u["subpaths"] for n in sp["nodes"] if n["p"] == [-50, 0]]
    assert survivors and survivors[0]["id"] == "n1" and survivors[0]["join"] == "symmetric"


def test_boolean_fuzz_identities_seeded():
    rnd = random.Random(1907)
    for k in range(18):
        def blob():
            pts = [(rnd.uniform(-60, 60), rnd.uniform(-60, 60)) for _ in range(4)]
            d = f"M {pts[0][0]:.3f} {pts[0][1]:.3f} "
            prev = pts[0]
            for i in range(4):
                n = pts[(i + 1) % 4]
                c1 = (prev[0] + rnd.uniform(-40, 40), prev[1] + rnd.uniform(-40, 40))
                c2 = (n[0] + rnd.uniform(-40, 40), n[1] + rnd.uniform(-40, 40))
                d += f"C {c1[0]:.3f} {c1[1]:.3f} {c2[0]:.3f} {c2[1]:.3f} {n[0]:.3f} {n[1]:.3f} "
                prev = n
            return C.parse_svg(d + "Z")
        a, b = blob(), blob()
        ga, gb = C.to_shapely(a, 0.01), C.to_shapely(b, 0.01)
        assert ga.is_valid and gb.is_valid
        u, i, d = C.union(a, b), C.intersection(a, b), C.difference(a, b)
        for p in (u, i, d):
            assert C.validate(p) == [], k
            assert C.to_shapely(p).is_valid
        # identities hold to a sliver-sized budget, whatever the blobs did to themselves
        au, ai, ad = C.area(u, 0.002), C.area(i, 0.002), C.area(d, 0.002)
        ga2, gb2 = C.area(a, 0.002), C.area(b, 0.002)
        assert abs(au + ai - ga2 - gb2) < 2.0, (k, au, ai, ga2, gb2)
        assert abs(ad + ai - ga2) < 2.0, k


# ---------------------------------------------------------------------------------------------------------- offsets
def test_offset_circle_analytic():
    a = circle(0, 0, 40)
    for d in (5, -5, 0.5, 20, -35):
        o = C.offset(a, d)
        assert len(o["subpaths"]) == 1, d
        pts = poly_of(o, tol=0.02)
        r = np.hypot(pts[:, 0], pts[:, 1])
        assert abs(float(r.max()) - (40 + d)) < 0.08 and abs(float(r.min()) - (40 + d)) < 0.08, (d, r.min(), r.max())
        assert len(C.node_ids(o)) <= 16, (d, len(C.node_ids(o)))
    assert C.offset(a, 0)["subpaths"] == a["subpaths"]


def test_offset_join_styles_on_a_square():
    sq = rect(0, 0, 100, 100)
    m = C.offset(sq, 10, join="miter")
    pts = C.flatten(m)[0]["points"]
    assert len(m["subpaths"][0]["nodes"]) == 4 and all(n["join"] == "corner" for n in m["subpaths"][0]["nodes"])
    assert near(C.area(m), 120 ** 2, 1e-6)
    r = C.offset(sq, 10, join="round")
    assert near(C.area(r), 100 ** 2 + 4 * 100 * 10 + math.pi * 100, 1.5)
    b = C.offset(sq, 10, join="bevel")
    assert near(C.area(b), 120 ** 2 - 2 * 100, 1e-6)
    assert all(s.kind == "line" for _, _, s in C.all_segments(b))
    i = C.offset(sq, -10, join="miter")
    assert near(C.area(i), 80 ** 2, 1e-6)


def test_offset_collapse_and_small():
    a = circle(0, 0, 10)
    rep = {}
    gone = C.offset(a, -15, report=rep)
    assert gone["subpaths"] == [] and rep["collapsed"] is True and C.validate(gone) == []
    # a dumbbell whose neck collapses splits into two predictable pieces
    bell = C.union(C.union(rect(0, 0, 40, 40), rect(40, 18, 40, 4)), rect(80, 0, 40, 40))
    two = C.offset(bell, -6, join="miter")
    assert len(two["subpaths"]) == 2 and C.validate(two) == []
    assert near(C.area(two), 2 * 28 * 28, 1.0)


def test_offset_open_path_parallel():
    p = C.parse_svg("M 0 0 L 100 0")
    o = C.offset(p, 10)
    pts = C.flatten(o)[0]["points"]
    assert all(near(q[1], 10, 1e-3) for q in pts) or all(near(q[1], -10, 1e-3) for q in pts), pts
    s = C.parse_svg("M 0 0 C 30 40 70 40 100 0")
    o2 = C.offset(s, 5)
    assert all(not sp["closed"] for sp in o2["subpaths"])
    dist = [C.nearest(s, q)["dist"] for q in C.flatten(o2)[0]["points"][2:-2]]
    assert all(abs(x - 5) < 0.08 for x in dist), max(abs(x - 5) for x in dist)


def test_offset_self_intersecting_curve_is_valid():
    loop = C.parse_svg("M 0 0 C 100 100 -40 100 60 0 Z")
    for d in (3, -3):
        o = C.offset(loop, d)
        g = geom_ok(o)
        assert g.area > 0


def test_outline_stroke():
    line = C.parse_svg("M 0 0 L 100 0")
    o = C.outline(line, 10, cap="butt")
    assert near(C.area(o), 1000, 1e-6)
    r = C.outline(line, 10, cap="round")
    assert near(C.area(r), 1000 + math.pi * 25, 0.6)
    c = C.outline(circle(0, 0, 50), 4)
    assert len(c["subpaths"]) == 2 and near(C.area(c), math.pi * (52 ** 2 - 48 ** 2), 5)
    assert C.outline(line, 0)["subpaths"] == []


# ---------------------------------------------------------------------------------------------------------- ribbons
def measured_width(rb, center, u, sub=0):
    """Width of a ribbon across the centerline at arc position u, by casting a normal through the filled area."""
    t = u
    segs = C.segments(center, sub)
    lens = [s.length() for s in segs]
    target, i = u * sum(lens), 0
    while i < len(lens) - 1 and target > lens[i]:
        target -= lens[i]; i += 1
    s = segs[i]
    lo, hi = 0.0, 1.0
    full = lens[i]
    for _ in range(60):
        mid = (lo + hi) / 2
        L = s.sub(0, mid).length()
        if L < target: lo = mid
        else: hi = mid
    t = (lo + hi) / 2
    p, n = s.point(t), s.normal(t)
    g = C.to_shapely(rb, 0.01)
    ray = LineString([(p[0] - n[0] * 500, p[1] - n[1] * 500), (p[0] + n[0] * 500, p[1] + n[1] * 500)])
    return g.intersection(ray).length


def test_ribbon_widths_match_stations():
    hair = C.parse_svg("M 0 0 C 60 -40 120 40 180 0 C 220 -30 260 -10 300 40")
    st = [[0.0, 4], [0.3, 22], [0.7, 9], [1.0, 2]]
    rb = C.ribbon(hair, stations=st, cap="butt")
    assert C.validate(rb) == [] and rb["subpaths"][0]["closed"]
    for u in (0.1, 0.3, 0.5, 0.7, 0.9):
        want = C.width_at(st, u)
        got = measured_width(rb, hair, u)
        assert abs(got - want) < 0.5, (u, want, got)
    assert " C " in C.to_svg(rb) and len(C.node_ids(rb)) < 100, len(C.node_ids(rb))
    g = geom_ok(rb)
    assert g.geom_type == "Polygon"


def test_width_profile_monotone_no_overshoot():
    st = [[0, 2], [0.5, 30], [0.6, 30], [1, 1]]
    vals = [C.width_at(st, i / 400) for i in range(401)]
    assert max(vals) <= 30 + 1e-9 and min(vals) >= 1 - 1e-9
    assert all(near(C.width_at(st, s[0]), s[1], 1e-9) for s in st)
    assert C.width_at([[0.5, 7]], 0.1) == 7
    for bad in ([[0, -1], [1, 2]], [[-0.1, 1], [1, 2]]):
        try:
            C.width_at(bad, 0.5)
        except C.CurveError:
            continue
        raise AssertionError(bad)


def test_ribbon_station_edit_is_local():
    strap = C.parse_svg("M 0 0 C 100 20 200 -20 300 0")
    rb = C.ribbon(strap, stations=[[0, 12], [1, 12]], cap="butt")
    rb2 = C.set_station(rb, 0.5, 40)
    assert rb2["source"]["stations"] == [[0, 12], [1, 12], [0.5, 40]] or rb2["source"]["stations"] == sorted([[0.0, 12.0], [0.5, 40.0], [1.0, 12.0]], key=lambda s: s[0])
    assert abs(measured_width(rb2, strap, 0.5) - 40) < 0.5
    assert abs(measured_width(rb2, strap, 0.02) - measured_width(rb, strap, 0.02)) < 1.5
    assert C.area(rb2) > C.area(rb)
    # the recipe keeps the original centerline control points
    assert C.to_svg(rb2["source"]["center"]) == C.to_svg(strap)
    # an unchanged edit is a no-op
    assert C.to_svg(C.edit_ribbon(rb)) == C.to_svg(rb)


def test_ribbon_on_hair_and_strap_shapes():
    hair = C.parse_svg("M 254 214 C 294 150 398 150 456 212 C 500 260 490 340 492 400")
    strap = C.parse_svg("M 200 500 L 280 470 C 310 460 340 470 360 500 L 420 560")
    for center, st in ((hair, [[0, 2], [0.4, 26], [1, 3]]), (strap, [[0, 14], [0.5, 8], [1, 14]])):
        rb = C.ribbon(center, stations=st)
        geom_ok(rb)
        assert C.area(rb) > 0
        rb2 = C.set_station(rb, 0.5, 20)
        assert abs(measured_width(rb2, center, 0.5) - 20) < 0.5


def test_ribbon_hairpin_self_overlap_is_filled():
    pin = C.parse_svg("M 0 0 C 200 0 200 40 0 40")
    rb = C.ribbon(pin, width=30)
    g = geom_ok(rb)
    assert g.contains(Point(20, 0)) and g.contains(Point(20, 40))
    assert g.contains(Point(140, 20))  # the overlapping fold stays filled, never a hole
    assert len(rb["subpaths"]) >= 1
    # tube with its own self-crossing centerline
    x = C.parse_svg("M 0 0 C 100 100 -40 100 60 0")
    t = C.tube(x, radius=8)
    h = geom_ok(t)
    assert h.area > 0 and h.contains(Point(30, 75))


def test_tube_and_closed_band():
    limb = C.parse_svg("M 0 0 C 30 10 60 10 90 0")
    t = C.tube(limb, radii=[12, 5])
    assert abs(measured_width(t, limb, 0.1) / 2 - 11.3) < 1.0
    assert abs(measured_width(t, limb, 0.9) / 2 - 5.7) < 1.0
    u = C.tube(limb, radius=6, cap="butt")
    assert near(C.area(u), 12 * C.length(limb), 0.8), (C.area(u), 12 * C.length(limb))
    band = C.ribbon(circle(0, 0, 50), width=10)
    assert len(band["subpaths"]) == 2
    g = geom_ok(band)
    assert g.contains(Point(50, 0)) and not g.contains(Point(0, 0))
    assert near(g.area, math.pi * (55 ** 2 - 45 ** 2), 8), g.area
    assert len(C.node_ids(band)) < 40, len(C.node_ids(band))
    for cap in ("round", "butt", "point"):
        c = C.ribbon(limb, width=8, cap=cap)
        assert C.area(c) > 0 and C.validate(c) == []
    pointed = C.ribbon(limb, stations=[[0, 0], [0.5, 12], [1, 0]], cap="butt")
    geom_ok(pointed)


# ------------------------------------------------------------------------------------------------------- simplification
def bumpy_ids():
    return C.fit_points([(x, 10 * math.sin(x / 15)) for x in range(0, 200, 2)], tol=0.02)


def test_simplify_keeps_named_features_on_three_shapes():
    # 1. a soft cheek line with a named landmark
    cheek, ids = C.insert_node(C.parse_svg("M 0 0 C 20 40 60 80 100 90 C 130 96 170 96 200 90"), 0, 0, 0.5)
    # 2. a hair lock with a sharp tip
    lock = C.parse_svg("M 0 0 C 30 10 60 30 90 80 L 100 120 C 80 80 50 50 10 30 Z")
    lock, tip_extra = C.insert_node(lock, 0, 0, 0.5)
    # 3. a dense smooth traced contour with a cusp
    trace = C.fit_points([(x, 20 * math.sin(x / 25)) for x in range(0, 300, 3)], tol=0.02)
    cases = [(cheek, [ids]), (lock, ["n2", "n3", tip_extra]), (trace, [trace["subpaths"][0]["nodes"][8]["id"]])]
    for p, keep in cases:
        rep = {}
        q = C.simplify(p, tol=0.5, keep=keep, report=rep)
        for k in keep:
            assert C.find_node(q, k)[2]["p"] == C.find_node(p, k)[2]["p"], k
        assert hausdorff(p, q) <= 0.6, hausdorff(p, q)
        assert C.validate(q) == []
    # the dense trace really does shrink
    assert len(C.node_ids(C.simplify(trace, tol=0.5))) < len(C.node_ids(trace)) / 3


def test_simplify_keeps_corners_and_silhouette():
    star = C.parse_svg("M 0 0 L 20 5 L 40 0 L 35 20 L 40 40 L 20 35 L 0 40 L 5 20 Z")
    assert C.simplify(star, tol=1.0)["subpaths"][0]["nodes"] == star["subpaths"][0]["nodes"]
    # a real bump bigger than tol stays; a bump smaller than tol goes
    base = C.parse_svg("M 0 0 C 20 0 40 0 50 0 C 55 0 60 12 65 12 C 70 12 75 0 80 0 C 90 0 110 0 130 0")
    for nid in ("n2", "n3", "n4"): base = C.set_join(base, nid, "smooth")
    kept = C.simplify(base, tol=0.5)
    assert hausdorff(base, kept) <= 0.6 and C.bounds(kept)[3] > 11.5
    # a collinear run collapses
    collinear = C.parse_svg("M 0 0 L 10 0 L 20 0 L 30 0 L 30 10")
    s = C.simplify(collinear, tol=0.1)
    assert [n["id"] for n in s["subpaths"][0]["nodes"]] == ["n1", "n4", "n5"]
    # a kept quadratic is still a quadratic
    q = C.parse_svg("M 0 0 Q 50 80 100 0 L 110 0 L 120 0")
    r = C.simplify(q, tol=0.1)
    assert C.segments(r)[0].kind == "quad" and len(C.segments(r)) == 2


def test_simplify_cannot_exceed_tolerance_planted():
    """Planted: a bump too big for the tolerance must stop simplification, and the checker measures honestly."""
    p = C.parse_svg("M 0 0 C 10 0 20 0 30 0 C 35 0 38 18 45 18 C 52 18 55 0 60 0 C 70 0 80 0 90 0")
    for nid in ("n2", "n3", "n4"): p = C.set_join(p, nid, "smooth")
    q = C.simplify(p, tol=0.05)
    assert hausdorff(p, q) <= 0.15
    crude = C.parse_svg("M 0 0 L 90 0")
    assert hausdorff(p, crude) > 10


def test_fit_points_corners_and_lines():
    pts = [(0, 0), (50, 0), (100, 0), (100, 50), (100, 100)]
    p = C.fit_points(pts, tol=0.05)
    assert [s.kind for s in C.segments(p)] == ["line", "line"]
    c = C.fit_points([(math.cos(i / 40 * 2 * math.pi) * 40, math.sin(i / 40 * 2 * math.pi) * 40) for i in range(40)], closed=True, tol=0.3)
    assert c["subpaths"][0]["closed"] and len(C.segments(c)) <= 12
    assert all(n["join"] == "smooth" for n in c["subpaths"][0]["nodes"])


# ------------------------------------------------------------------------------------------------------------ queries
def test_bounds_analytic():
    s = C.Seg("cubic", ((0, 0), (0, 100), (100, 100), (100, 0)))
    assert np.allclose(s.bounds(), (0, 0, 100, 75))
    q = C.Seg("quad", ((0, 0), (50, 100), (100, 0)))
    assert np.allclose(q.bounds(), (0, 0, 100, 50))
    p = C.parse_svg(CIRCLE)
    b = C.bounds(p)
    assert np.allclose(b, (0, 0, 100, 100), atol=1e-6)
    d = dense(C.Seg("cubic", ((0, 0), (-50, 120), (150, -60), (90, 40))), 20000)
    bb = C.Seg("cubic", ((0, 0), (-50, 120), (150, -60), (90, 40))).bounds()
    assert np.allclose(bb, (d[:, 0].min(), d[:, 1].min(), d[:, 0].max(), d[:, 1].max()), atol=1e-3)
    assert C.bounds(C.path([])) is None
    # control points outside the curve do not count
    t = C.bounds(C.parse_svg("M 0 0 C 0 500 10 500 10 0"))
    assert t[3] < 400


def test_nearest_analytic():
    # line
    n = C.nearest(C.parse_svg("M 0 0 L 100 0"), (30, 7))
    assert np.allclose(n["p"], (30, 0)) and near(n["dist"], 7) and near(n["t"], 0.3, 1e-9)
    # parabola y = x^2 via a quadratic: nearest to (0, 5/4 + something)
    q = C.parse_svg("M -2 4 Q 0 -4 2 4")
    # point (0, 1.5): nearest satisfies 2x^3 + x(1 - 2*1.5) = 0 -> x^2 = 1
    r = C.nearest(q, (0, 1.5))
    assert abs(abs(r["p"][0]) - 1) < 1e-6 and near(r["p"][1], 1, 1e-6), r
    # circle arcs from the outside: nearest distance is close to dist - r
    c = circle(0, 0, 50)
    for at in ((120, 0), (-10, 70), (3, 3)):
        got = C.nearest(c, at)
        assert abs(got["dist"] - abs(math.hypot(*at) - 50)) < 0.02, (at, got)
    # brute-force check on a wild cubic
    s = C.Seg("cubic", ((0, 0), (80, 90), (-30, 120), (70, 10)))
    pc = C.from_segments([s])
    d = dense(s, 200000)
    for at in ((10, 5), (60, 90), (-20, 40), (35, 45)):
        got = C.nearest(pc, at)
        brute = float(np.hypot(d[:, 0] - at[0], d[:, 1] - at[1]).min())
        assert got["dist"] <= brute + 1e-3, (at, got["dist"], brute)
    assert C.nearest(C.path([]), (0, 0)) is None


def test_intersections_analytic():
    # line through a circle-arc cubic at known points
    c = circle(0, 0, 50)
    line = C.parse_svg("M -80 30 L 80 30")
    hits = C.intersections(c, line)
    assert len(hits) == 2
    xs = sorted(h["p"][0] for h in hits)
    want = math.sqrt(50 ** 2 - 30 ** 2)
    assert abs(xs[0] + want) < 0.04 and abs(xs[1] - want) < 0.04, xs
    # two line segments
    h = C.intersections(C.parse_svg("M 0 0 L 10 10"), C.parse_svg("M 0 10 L 10 0"))
    assert len(h) == 1 and np.allclose(h[0]["p"], (5, 5))
    # none
    assert C.intersections(C.parse_svg("M 0 0 L 1 0"), C.parse_svg("M 0 5 L 1 5")) == []
    # cubic x cubic against a brute-force polyline count
    a = C.parse_svg("M 0 0 C 50 200 100 -200 150 0")
    b = C.parse_svg("M 0 30 C 60 -120 90 120 150 -30")
    got = C.intersections(a, b)
    pa, pb = LineString(poly_of(a)), LineString(poly_of(b))
    brute = pa.intersection(pb)
    n_brute = len(brute.geoms) if hasattr(brute, "geoms") else 1
    assert len(got) == n_brute, (got, n_brute)
    for g in got:
        assert C.nearest(a, g["p"])["dist"] < 1e-5 and C.nearest(b, g["p"])["dist"] < 1e-5


def test_intersections_tangent_and_touching():
    c = circle(0, 0, 50)
    t = C.intersections(c, C.parse_svg("M -80 50 L 80 50"))
    assert len(t) == 1, t
    assert abs(t[0]["p"][0]) < 0.5 and abs(t[0]["p"][1] - 50) < 1e-3
    # endpoint on endpoint
    e = C.intersections(C.parse_svg("M 0 0 L 10 0"), C.parse_svg("M 10 0 L 20 5"))
    assert len(e) == 1 and np.allclose(e[0]["p"], (10, 0))


def test_intersections_overlap_reported():
    a = C.parse_svg("M 0 0 C 10 30 40 30 50 0")
    b = C.parse_svg("M 50 0 C 40 30 10 30 0 0")
    o = C.intersections(a, b)
    assert len(o) == 1 and o[0]["kind"] == "overlap" and o[0]["a"][2:] == [0.0, 1.0] and o[0]["b"][2:] == [1.0, 0.0]
    l = C.intersections(C.parse_svg("M 0 0 L 100 0"), C.parse_svg("M 25 0 L 75 0"))
    assert l[0]["kind"] == "overlap" and np.allclose(l[0]["p"], (25, 0)) and np.allclose(l[0]["end"], (75, 0))


def test_self_intersections():
    bow = C.parse_svg("M 0 0 L 40 40 L 40 0 L 0 40 Z")
    s = C.self_intersections(bow)
    assert len(s) == 1 and np.allclose(s[0]["p"], (20, 20))
    assert C.self_intersections(C.parse_svg(CIRCLE)) == []
    # a looped cubic crosses itself exactly once, at a known symmetric point
    loop = C.parse_svg("M 0 0 C 200 200 -100 200 100 0")
    h = C.self_intersections(loop)
    assert len(h) == 1, h
    assert near(h[0]["p"][0], 50, 1e-4)
    # a cusp does not cross
    assert C.self_intersections(C.parse_svg("M 0 0 C 10 10 0 10 10 0")) == []
    # shared node of consecutive segments is not a crossing
    assert C.self_intersections(C.parse_svg("M 0 0 L 10 0 L 10 10")) == []


# ------------------------------------------------------------------------------------- small features: defined outcomes
def test_tiny_island_and_hole_are_dropped_and_reported():
    big = rect(0, 0, 100, 100)
    speck = rect(200, 200, 0.05, 0.05)
    report = {}
    u = C.union(big, speck, report=report)
    assert len(u["subpaths"]) == 1
    assert report["dropped"] == [{"kind": "island", "area": 0.0025, "at": report["dropped"][0]["at"]}]
    # a hole below min_area is filled and reported
    hole = rect(50, 50, 0.05, 0.05)
    rep2 = {}
    d = C.difference(big, hole, report=rep2)
    assert len(d["subpaths"]) == 1 and rep2["dropped"][0]["kind"] == "hole"
    # just above the line it stays
    keep = rect(50, 50, 0.5, 0.5)
    assert len(C.difference(big, keep)["subpaths"]) == 2
    # min_area is the caller's knob
    rep3 = {}
    d2 = C.difference(big, keep, min_area=1.0, report=rep3)
    assert len(d2["subpaths"]) == 1 and rep3["dropped"][0]["area"] == 0.25


def test_sliver_and_near_tangent_overlap():
    a = rect(0, 0, 100, 10)
    # b overlaps a by a hair's breadth
    b = rect(0, 9.9999, 100, 10)
    u = C.union(a, b)
    assert len(u["subpaths"]) == 1
    v = C.union(a, rect(0, 10.0004, 100, 10))
    assert len(v["subpaths"]) == 1 and C.validate(v) == []  # snap rounding closes a sub-grid gap
    i = C.intersection(a, b)
    assert i["subpaths"] == [] and C.validate(i) == []


def test_tiny_features_on_curves_stay_within_budget():
    # a tiny loop on a big curve: flatten and booleans must not stall or crash
    p = C.parse_svg("M 0 0 C 50 0 100 0 100 50 C 100 49.9 100.2 49.9 100.1 50 C 100 50.2 100 100 50 100 L 0 100 Z")
    assert C.validate(p) == [] and C.flatten(p)
    q = C.clean(p, min_area=0.0)
    geom_ok(q)
    r = C.simplify(p, tol=0.5)
    assert C.validate(r) == []
    for s in (C.offset(p, 2), C.offset(p, -2)):
        assert C.validate(s) == []


def test_degenerate_segment_stress():
    cases = [
        "M 5 5 L 5 5 L 5 5 Z",
        "M 0 0 L 10 0 L 10 0 L 10 10 Z",
        "M 0 0 C 0 0 0 0 10 0 C 10 0 10 0 10 10 L 0 10 Z",
        "M 0 0 Q 0 0 10 0 Q 10 0 10 10 Q 10 10 0 10 Z",
    ]
    for d in cases:
        p = C.parse_svg(d)
        assert C.validate(p) == [], d
        assert all(len(f["points"]) >= 1 for f in C.flatten(p))
        b = C.bounds(p)
        assert b is None or all(math.isfinite(x) for x in b)
        g = C.to_shapely(p)
        assert g.is_valid
        for fn in (lambda: C.offset(p, 2), lambda: C.offset(p, -2), lambda: C.union(p, rect(2, 2, 3, 3)), lambda: C.clean(p), lambda: C.simplify(p, 0.5), lambda: C.reverse(p)):
            r = fn()
            assert C.validate(r) == [], (d, r)
    z = C.parse_svg("M 3 3 L 3 3")
    assert C.bounds(z) == (3, 3, 3, 3)
    assert C.nearest(z, (0, 0))["dist"] == math.hypot(3, 3)
    assert C.length(z) == 0
    # a zero-length ribbon never crashes
    assert C.ribbon(z, width=5)["subpaths"] == []


def test_cusp_is_kept_and_flattens():
    cusp = C.parse_svg("M 0 0 C 10 20 20 20 30 0 C 40 20 50 20 60 0")
    # handles fold back on themselves at n2: a real cusp
    nd = C.find_node(cusp, "n2")[2]
    assert nd["join"] == "cusp"
    pts = C.flatten(cusp)[0]["points"]
    assert [30, 0] in pts
    s = C.simplify(cusp, tol=5)
    assert "n2" in C.node_ids(s)
    r = C.relax(cusp, amount=0.5, iterations=3)
    assert C.find_node(r, "n2")[2]["p"] == [30, 0]
    # zero-speed interior cusp in one cubic: finite tangents and curves that flatten
    one = C.parse_svg("M 0 0 C 10 10 0 10 10 0")
    assert C.flatten(one) and C.Seg("cubic", ((0, 0), (10, 10), (0, 10), (10, 0))).curvature(0.5) in (math.inf, -math.inf)


# --------------------------------------------------------------------------------------------------------- determinism
_DIGEST = r"""
import hashlib, json, sys
sys.path.insert(0, %r)
import curves as C
c = C.parse_svg("M 0 0 C 30 50 80 50 110 0 C 120 -30 60 -40 0 0 Z")
d = C.translate(C.parse_svg("M 0 0 C 30 50 80 50 110 0 C 120 -30 60 -40 0 0 Z"), 50, 15)
bow = C.parse_svg("M 0 0 L 40 40 L 40 0 L 0 40 Z")
loop = C.parse_svg("M 0 0 C 100 100 -40 100 60 0 Z")
out = {"f": C.flatten(c), "u": C.union(c, d), "i": C.intersection(c, d), "x": C.difference(c, d), "o": C.offset(c, 4),
       "in": C.offset(c, -4), "cl": C.clean(bow), "l": C.clean(loop), "r": C.ribbon(c, stations=[[0, 4], [.5, 20], [1, 3]]),
       "s": C.simplify(C.fit_points([(x, x % 7) for x in range(80)], tol=.2), tol=.5), "n": C.nearest(c, (10, 40)),
       "ix": C.intersections(c, d), "pen": C.to_pen_shape(C.union(c, d))}
print(hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest())
"""


def test_determinism_across_processes():
    py = sys.executable
    script = _DIGEST.replace("%r", repr(EASEL))
    digests = []
    for seed in ("1", "98765", "random"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run([py, "-c", script], capture_output=True, text=True, env=env, timeout=120)
        assert r.returncode == 0, r.stderr
        digests.append(r.stdout.strip())
    assert len(set(digests)) == 1, digests


def test_pure_inputs_never_mutated():
    p = C.parse_svg(CIRCLE)
    before = json.dumps(p, sort_keys=True)
    C.move_node(p, "n1", (1, 1))
    C.set_join(p, "n1", "corner")
    C.simplify(p, 0.5)
    C.union(p, rect(0, 0, 20, 20))
    C.offset(p, 2)
    C.relax(p)
    C.reverse(p)
    C.apply_constraints(p, [{"kind": "tangent", "node": "n1", "dir": [1, 0], "side": "both"}])
    assert json.dumps(p, sort_keys=True) == before


# ---------------------------------------------------------------------------------- real authored data (Vesna portrait)
def test_authored_portrait_paths_parse_and_retain():
    src = os.path.join(EASEL, "examples", "vesna", "gen_authored.py")
    strings = [
        "M 254 214 C 294 150 398 150 456 212 C 500 260 490 340 492 400 C 494 472 480 548 516 618 L 246 900 C 236 826 208 764 194 696 Z",
        "M 312 416 C 346 436 372 438 400 416 L 402 462 C 384 476 362 490 346 508 C 340 474 322 468 314 452 Z",
    ]
    if os.path.exists(src):
        with open(src, encoding="utf-8") as fh: text = fh.read()
        strings += re.findall(r'"(M [-0-9. MLCQZ]+)"', text)
    assert len(strings) >= 2
    for d in strings:
        p = C.parse_svg(d)
        assert C.validate(p) == [], d[:60]
        exported = C.to_svg(p)
        numbers = lambda s: [float(x) for x in re.findall(r"-?\d*\.?\d+", s)]
        assert numbers(exported)[:6] == numbers(d)[:6], d[:60]
        assert sorted(numbers(exported)) == sorted(numbers(d)), d[:60]
        s = C.segments(p, 0)
        flat = C.flatten(p)[0]["points"]
        assert len(flat) >= len(s)
        # a 24-point-per-cubic hand sampling (what gen_authored.py does) stays on the curve
        for sg in s:
            for t in range(25):
                q = sg.point(t / 24)
                assert C.nearest(p, q)["dist"] < 1e-6


# ---------------------------------------------------------------------------------------------------- sheet (optional)
def render_sheet(out_dir):
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(out_dir, exist_ok=True)
    SS = 2
    CELL = 300
    cols, rows = 4, 3
    W, H = cols * CELL, rows * CELL
    img = Image.new("RGB", (W * SS, H * SS), (250, 247, 240))
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13 * SS)
    except OSError:
        font = ImageFont.load_default()
    BG = (250, 247, 240)

    def to_px(pt, box, cx, cy):
        scale = min((CELL - 44) / max(box[2] - box[0], 1e-6), (CELL - 54) / max(box[3] - box[1], 1e-6))
        return ((pt[0] - (box[0] + box[2]) / 2) * scale * SS + (cx + CELL / 2) * SS,
                (pt[1] - (box[1] + box[3]) / 2) * scale * SS + (cy + CELL / 2 + 8) * SS)

    def fill(p, box, cx, cy, col):
        g = C.to_shapely(p)
        polys = list(g.geoms) if g.geom_type == "MultiPolygon" else ([g] if g.geom_type == "Polygon" and not g.is_empty else [])
        for poly in polys:
            dr.polygon([to_px(q, box, cx, cy) for q in poly.exterior.coords], fill=col)
            for h in poly.interiors:
                dr.polygon([to_px(q, box, cx, cy) for q in h.coords], fill=BG)

    def stroke(p, box, cx, cy, col, w=2):
        for f in C.flatten(p):
            pts = [to_px(q, box, cx, cy) for q in f["points"]]
            if f["closed"]: pts.append(pts[0])
            if len(pts) > 1: dr.line(pts, fill=col, width=w * SS)

    def nodes(p, box, cx, cy, col):
        for sp in p["subpaths"]:
            for n in sp["nodes"]:
                x, y = to_px(n["p"], box, cx, cy)
                r = 2.4 * SS
                dr.ellipse([x - r, y - r, x + r, y + r], fill=col)

    def title(i, j, text):
        dr.text(((i * CELL + 10) * SS, (j * CELL + 8) * SS), text, fill=(50, 40, 40), font=font)

    BLUE, RED, INK, GREEN = (93, 138, 190), (214, 110, 96), (40, 32, 40), (120, 170, 110)
    a = C.parse_svg("M 0 40 C 0 10 30 -10 70 0 C 110 10 130 40 110 80 C 90 120 30 120 10 90 C 0 75 0 60 0 40 Z")
    b = C.translate(C.parse_svg("M 0 40 C 0 10 30 -10 70 0 C 110 10 130 40 110 80 C 90 120 30 120 10 90 C 0 75 0 60 0 40 Z"), 60, 25)
    don = donut()
    bow = C.parse_svg("M 0 0 C 80 20 90 90 120 110 C 60 130 20 60 110 10 C 130 0 60 -30 0 0 Z")
    box_ab = C.bounds(C.path(a["subpaths"] + b["subpaths"]))
    box_ab = (box_ab[0] - 10, box_ab[1] - 10, box_ab[2] + 10, box_ab[3] + 10)
    # row 0: offsets
    title(0, 0, "offset +8 / original / -8 (compound)")
    box = (-20, -20, 120, 120)
    fill(C.offset(don, 8), box, 0, 0, (205, 222, 240)); fill(don, box, 0, 0, BLUE); fill(C.offset(don, -8), box, 0, 0, (42, 72, 120))
    title(1, 0, "miter / round / bevel on a square")
    sq = rect(0, 0, 60, 60)
    box2 = (-20, -20, 200, 200)
    for i, j in enumerate(("miter", "round", "bevel")):
        s2 = C.translate(sq, i * 70, i * 60)
        o = C.offset(s2, 8, join=j)
        fill(o, box2, CELL, 0, (225, 206, 170)); fill(s2, box2, CELL, 0, BLUE); stroke(o, box2, CELL, 0, INK, 1); nodes(o, box2, CELL, 0, RED)
    title(2, 0, "offset of a self-crossing curve")
    b3 = C.bounds(bow); box3 = (b3[0] - 14, b3[1] - 14, b3[2] + 14, b3[3] + 14)
    fill(C.offset(bow, 6), box3, 2 * CELL, 0, (205, 222, 240)); fill(bow, box3, 2 * CELL, 0, BLUE); stroke(bow, box3, 2 * CELL, 0, INK, 1)
    title(3, 0, "self-crossing cleaned (evenodd)")
    fill(C.clean(bow), box3, 3 * CELL, 0, GREEN); stroke(C.clean(bow), box3, 3 * CELL, 0, INK, 1); nodes(C.clean(bow), box3, 3 * CELL, 0, RED)
    # row 1: booleans
    for i, (nm, r) in enumerate((("union", C.union(a, b)), ("intersection", C.intersection(a, b)), ("difference A-B", C.difference(a, b)), ("xor", C.xor(a, b)))):
        title(i, 1, f"{nm} (red dots = kept nodes)")
        fill(r, box_ab, i * CELL, CELL, BLUE)
        stroke(a, box_ab, i * CELL, CELL, (160, 160, 160), 1); stroke(b, box_ab, i * CELL, CELL, (160, 160, 160), 1)
        stroke(r, box_ab, i * CELL, CELL, INK, 2); nodes(r, box_ab, i * CELL, CELL, RED)
    # row 2: ribbons
    hair = C.parse_svg("M 0 0 C 60 -40 120 40 180 0 C 220 -30 260 -10 300 40")
    rb = C.ribbon(hair, stations=[[0, 4], [0.3, 22], [0.7, 9], [1, 2]])
    bb = C.bounds(rb); box4 = (bb[0] - 10, bb[1] - 10, bb[2] + 10, bb[3] + 10)
    title(0, 2, "variable ribbon, stations 4/22/9/2")
    fill(rb, box4, 0, 2 * CELL, (186, 122, 150)); stroke(hair, box4, 0, 2 * CELL, INK, 1); nodes(rb, box4, 0, 2 * CELL, INK)
    pin = C.parse_svg("M 0 0 C 200 0 200 40 0 40")
    rbp = C.ribbon(pin, width=30)
    bb = C.bounds(rbp); box5 = (bb[0] - 10, bb[1] - 10, bb[2] + 10, bb[3] + 10)
    title(1, 2, "hairpin ribbon: fold unioned")
    fill(rbp, box5, CELL, 2 * CELL, (186, 122, 150)); stroke(pin, box5, CELL, 2 * CELL, INK, 1); nodes(rbp, box5, CELL, 2 * CELL, INK)
    limb = C.parse_svg("M 0 0 C 80 40 150 -30 230 20")
    tb = C.tube(limb, radii=[26, 12])
    t2 = C.translate(C.ribbon(limb, stations=[[0, 0], [0.5, 40], [1, 0]], cap="butt"), 0, 90)
    bb = C.bounds(C.path(tb["subpaths"] + t2["subpaths"])); box6 = (bb[0] - 10, bb[1] - 10, bb[2] + 10, bb[3] + 10)
    title(2, 2, "tube + tapered ribbon")
    fill(tb, box6, 2 * CELL, 2 * CELL, GREEN); fill(t2, box6, 2 * CELL, 2 * CELL, (186, 122, 150)); stroke(limb, box6, 2 * CELL, 2 * CELL, INK, 1)
    band = C.ribbon(circle(0, 0, 60), stations=[[0, 8], [0.5, 34], [1, 8]])
    cl = C.parse_svg("M -66 0 C -66 -36 -36 -66 0 -66")
    bb = C.bounds(band); box7 = (bb[0] - 12, bb[1] - 12, bb[2] + 12, bb[3] + 12)
    title(3, 2, "closed band with hole")
    fill(band, box7, 3 * CELL, 2 * CELL, (225, 206, 170)); stroke(band, box7, 3 * CELL, 2 * CELL, INK, 1); nodes(band, box7, 3 * CELL, 2 * CELL, RED)
    for i in range(cols + 1): dr.line([(i * CELL * SS, 0), (i * CELL * SS, H * SS)], fill=(210, 205, 195), width=SS)
    for j in range(rows + 1): dr.line([(0, j * CELL * SS), (W * SS, j * CELL * SS)], fill=(210, 205, 195), width=SS)
    img = img.resize((W, H), Image.LANCZOS)
    path_out = os.path.join(out_dir, "curves_sheet.png")
    img.save(path_out)
    return path_out


def run_tests():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    problems, passed = [], 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            problems.append({"test": name, "error": f"{type(e).__name__}: {str(e)[:400]}", "where": traceback.format_exc().strip().splitlines()[-3][:200]})
    return passed, len(tests), problems


def main():
    passed, total, problems = run_tests()
    out = {"result": "PASS" if not problems else "FAIL", "passed": passed, "total": total, "problems": problems}
    if "--sheet" in sys.argv:
        idx = sys.argv.index("--sheet")
        target = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else os.environ.get("TMPDIR", "/tmp")
        out["sheet"] = render_sheet(target)
    print(json.dumps(out))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
