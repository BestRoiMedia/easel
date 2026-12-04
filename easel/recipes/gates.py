"""Automatic checks a recipe's evaluation can run. Each returns {gate, status, detail, measured}. Status PASS|WARN|FAIL|UNMEASURED; UNMEASURED is not a pass.
These prove construction facts, never beauty; the visual assessment (library.assess) is separate and required before promotion.
Measurements below are estimated thresholds calibrated on the paired failure examples in this library; each states its n."""
import importlib.util, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EASEL = os.path.dirname(HERE)
if EASEL not in sys.path: sys.path.insert(0, EASEL)
_B = None


def _bench():
    global _B
    if _B is None:
        spec = importlib.util.spec_from_file_location("easel_benchmark_checks", os.path.join(EASEL, "benchmark", "checks.py"))
        _B = importlib.util.module_from_spec(spec); sys.modules["easel_benchmark_checks"] = _B; spec.loader.exec_module(_B)
    return _B


def res(gate, status, detail="", **m): return {"gate": gate, "status": status, "detail": detail, "measured": m}


CONSTRUCTION = re.compile(r"^(GARMENT_|CHEST_|DRAPE_|HAIR_|FINGER_|HAND_|GRIP_|PROP_MERGE|FACING_|SEGMENT_|PROPORTION|LANDMARK|LIMB_|BODY_|POSE_|BALANCE|CONTACT|JOINT|PERSP|SCENE_|LIGHT_|PORTRAIT_|HEAD_|EXPR|GAZE|CREATURE_)")


def _engine(doc, st):
    import check as CK
    probs, stats = CK.run(doc, st)
    return probs, stats


def _geom(st, iid):
    from shapely.ops import unary_union
    from core import raw_items
    for L in st.layers:
        for it in raw_items(L):
            if it.get("id") == iid:
                if it.get("geom") is not None: return it["geom"]
                pcs = [p[0] for p in it.get("pieces", []) if p[0] is not None and not p[0].is_empty]
                return unary_union(pcs) if pcs else None
    return None


def _items(st, rx):
    from core import raw_items
    out = []
    pat = re.compile(rx)
    for L in st.layers:
        for it in raw_items(L):
            if pat.search(it.get("id", "")): out.append(it["id"])
    return out


def gate_engine_codes(g, doc, st, r, comp):
    """no FAIL from `easel.py check` (or: named codes absent / present)"""
    probs, _ = _engine(doc, st)
    codes = {p["code"] for p in probs}; fails = {p["code"] for p in probs if p.get("severity") == "FAIL"}
    if g.get("present"):
        miss = [c for c in g["present"] if c not in codes]
        return res("engine_codes", "FAIL" if miss else "PASS", f"expected codes missing: {miss}" if miss else "expected codes reported", codes=sorted(codes))
    ign = set(g.get("ignore", []))
    if g.get("absent"):
        hit = [c for c in g["absent"] if c in codes]
        return res("engine_codes", "FAIL" if hit else "PASS", f"reported: {hit}" if hit else "none of the named codes reported", codes=sorted(codes))
    # construction facts gate the recipe; whole-canvas style lint (palette, line hierarchy, near miss, value range, silhouette) is recorded in `style_fails` and never reviewed away silently: it is listed in the evaluation record
    con = {c for c in fails - ign if CONSTRUCTION.search(c)}
    style = sorted(fails - ign - con)
    return res("engine_codes", "FAIL" if con else "PASS", ("construction FAIL codes: " + ", ".join(sorted(con))) if con else "no construction FAIL codes", style_fails=style, warns=sorted(codes - fails))


def gate_benchmark(g, doc, st, r, comp):
    """run one benchmark check (benchmark/checks.py). They are heuristics; their own limits are stated in the case files."""
    B = _bench(); ctx = B.Ctx.from_state(st, None, None, None)
    fn = getattr(B, g["check"]); out = fn(ctx, g.get("spec", {}))
    return res("benchmark." + g["check"], out["status"], out.get("detail", ""), **out.get("measured", {}))


def gate_ink_on_paint(g, doc, st, r, comp):
    """ink stays over the paint it belongs to: {ink: rx, paint: rx, tol: units outside the paint}. FAIL names how far a line left its paint (the ink-peel defect). n=2 (the planted peel and its correction here); the threshold is estimated."""
    from shapely.ops import unary_union
    paint = [_geom(st, i) for i in _items(st, g["paint"])]; paint = [p for p in paint if p is not None and not p.is_empty]
    inks = _items(st, g["ink"])
    if not paint or not inks: return res("ink_on_paint", "UNMEASURED", "no matching ink or paint items", ink=g["ink"], paint=g["paint"])
    P = unary_union(paint); tol = float(g.get("tol", 6.0)); worst = 0.0; bad = []; off = 0; total = 0
    from shapely.geometry import Point
    for iid in inks:
        gm = _geom(st, iid)
        if gm is None or gm.is_empty: continue
        pts = list(gm.exterior.coords) if gm.geom_type == "Polygon" else [c for pg in getattr(gm, "geoms", [gm]) for c in (pg.exterior.coords if hasattr(pg, "exterior") else pg.coords)]
        pts = pts[:: max(1, len(pts) // 200)]
        ds = [P.distance(Point(p)) for p in pts]   # inside the paint is zero: the defect is ink outside what it outlines
        if not ds: continue
        m = max(ds); worst = max(worst, m); total += len(ds); off += sum(1 for d in ds if d > tol)
        if m > tol: bad.append(iid)
    share = off / max(1, total)
    st_ = "FAIL" if bad and share > float(g.get("share", .05)) else ("WARN" if bad else "PASS")
    return res("ink_on_paint", st_, f"{len(bad)} line(s) stray more than {tol:g} units from their paint (worst {worst:.1f})" if bad else f"ink stays on its paint (worst {worst:.1f})", worst=round(worst, 2), stray_share=round(share, 3), lines=bad[:8])


def gate_limb_connected(g, doc, st, r, comp):
    """the arm shapes form one piece and its root stays on the torso: {arm: rx, body: rx, gap: px}. The torn-arm defect."""
    from shapely.ops import unary_union
    arms = [_geom(st, i) for i in _items(st, g["arm"])]; arms = [a for a in arms if a is not None and not a.is_empty]
    body = [_geom(st, i) for i in _items(st, g["body"])]; body = [b for b in body if b is not None and not b.is_empty]
    if not arms or not body: return res("limb_connected", "UNMEASURED", "no arm or body shapes matched")
    A = unary_union(arms); B = unary_union(body); parts = list(A.geoms) if A.geom_type.startswith("Multi") else [A]
    big = max(p.area for p in parts); pieces = sum(1 for p in parts if p.area > big * .02)
    gap = A.distance(B); max_gap = float(g.get("gap", 0.5)); bad = pieces > 1 or gap > max_gap
    return res("limb_connected", "FAIL" if bad else "PASS", f"{pieces} arm piece(s), {gap:.1f} from the body" if bad else f"one connected arm, {gap:.1f} from the body", pieces=pieces, gap=round(gap, 2))


def gate_form_variety(g, doc, st, r, comp):
    """a chest or torso area needs more than one painted value (the flat chest patch): {box: [x, y, w, h] or box_src: [..] in the authored source frame, min_tones: 3, min_share: .02}. n=2 (Vesna's flat patch and its correction); thresholds estimated."""
    import render as R
    box = g.get("box")
    if "box_src" in g:
        A = comp.get("authored") or {}; sx, sy, sw, sh = g["box_src"]; cr = A["crop"]; sc = A["scale"]
        if A.get("flip"): sx = A["src_w"] - sx - sw
        box = [(sx - cr[0]) * sc, (sy - cr[1]) * sc, sw * sc, sh * sc]
    a = R.composite(st, None); k = a.shape[1] / st.w; x, y, w, h = [int(v * k) for v in box]
    px = a[max(0, y):y + h, max(0, x):x + w]
    if px.size == 0: return res("form_variety", "UNMEASURED", "box is off the canvas")
    al = px[..., 3] > .5; rgb = (px[..., :3] / np.maximum(px[..., 3:], 1e-3))[al]
    if rgb.size == 0: return res("form_variety", "UNMEASURED", "nothing painted in the box")
    v = (rgb * 255).astype(int).dot([1, 256, 65536]); uq, cnt = np.unique(v // 8, return_counts=True)     # quantised colours in 8-level bins
    sh = cnt / cnt.sum(); tones = int((sh >= float(g.get("min_share", .02))).sum()); top = float(sh.max())
    bad = tones < int(g.get("min_tones", 3)) or top > float(g.get("max_top", .9))
    return res("form_variety", "FAIL" if bad else "PASS", f"{tones} tones, dominant covers {top * 100:.0f}% of the box" if bad else f"{tones} tones, dominant {top * 100:.0f}%", tones=tones, top_share=round(top, 3))


def gate_not_blank(g, doc, st, r, comp):
    """the subject actually landed on the canvas: {min_share: share of the canvas covered by non-background layers, exclude_rx: layer name pattern to skip}. The blank-canvas failure of a camera aimed away (n=1)."""
    import render as R
    rx = re.compile(g.get("exclude_rx", r"^(backdrop|background|bg|guide)"))
    a = R.composite(st, include=lambda L: L.export and not rx.search(L.name))
    share = float((a[..., 3] > .5).mean()); floor = float(g.get("min_share", .02))
    return res("not_blank", "FAIL" if share < floor else "PASS", f"{share * 100:.1f}% of the canvas holds the subject", share=round(share, 4))


def gate_neckline_dip(g, doc, st, r, comp):
    """a symmetric neckline dips at the sternum: {stroke: id of the neckline stroke, expect_src_x: sternum x in the authored source frame, tol}. n=2 here (one_shoulder off-sternum and the sweetheart); estimated tolerance."""
    A = comp.get("authored") or {}
    for o in comp["ops"]:
        if o.get("id") == g["stroke"] and o.get("op") == "stroke":
            pts = o["gesture"]["points"]; low = max(pts, key=lambda p: p[1]); cr = A["crop"]; sc = A["scale"]
            x = low[0] / sc + cr[0]; x = A["src_w"] - x if A.get("flip") else x; d = abs(x - g["expect_src_x"]); bad = d > float(g.get("tol", 26.0))
            return res("neckline_dip", "FAIL" if bad else "PASS", f"lowest point of the neckline at x {x:.0f}, sternum at {g['expect_src_x']}" + (" (off the sternum)" if bad else ""), offset=round(d, 1))
    return res("neckline_dip", "UNMEASURED", f"no stroke {g['stroke']}")


def gate_hip_arc(g, doc, st, r, comp):
    """the rear-hips defect: the calibrated hip-arc rule (rasterfacing, bow >= .28, tilt <= 20, n=4) on the rendered figure. WARN-capped in check; FAIL here so a recipe's paired failure can be confirmed."""
    import rasterfacing as RF, render as R
    F = next(iter(st.figures.values())); a = R.composite(st, None); k = a.shape[1] / st.w
    al = a[..., 3:]; rgb = a[..., :3] / np.maximum(al, 1e-3) * al + (1 - al); gray = np.mean(rgb, axis=-1)
    chains = RF.hip_arcs(gray, F["joints"]["pelvis"][0] * k, F["joints"]["pelvis"][1] * k, F["meta"]["hu"] * k)
    hits = [c for c in chains if abs(c.get("tilt", 90)) <= RF.MAX_TILT and c.get("bow", 0) >= RF.MIN_BOW and c.get("curved", 0) >= RF.MIN_CURVED]
    return res("hip_arc", "FAIL" if hits else "PASS", f"{len(hits)} large bowed arc(s) under the hips" if hits else "no large hip arc", arcs=[round(c["bow"], 3) for c in hits][:6], chains=len(chains))


GATES = {"engine_codes": gate_engine_codes, "benchmark": gate_benchmark, "ink_on_paint": gate_ink_on_paint, "limb_connected": gate_limb_connected, "form_variety": gate_form_variety, "hip_arc": gate_hip_arc, "neckline_dip": gate_neckline_dip, "not_blank": gate_not_blank}


def run_gate(g, doc, st, r, comp):
    kind = g["kind"]
    if g.get("when"):
        import library as L
        if not L.expr(g["when"], dict(comp.get("params", {}))): return res(kind, "PASS", f"not applicable: {g['when']} is false", skipped=True)
    if kind not in GATES: return res(kind, "UNMEASURED", f"unknown gate kind {kind}")
    try: return GATES[kind](g, doc, st, r, comp)
    except Exception as e: return res(kind, "UNMEASURED", f"{type(e).__name__}: {e}")
