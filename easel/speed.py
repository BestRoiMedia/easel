"""Harold Speed's fundamentals as WARN-level checks (own code; rules paraphrased in
_research/How-to-draw-books/NOTES_speed_fundamentals.md). Every threshold here is our calibration (see SPEED_CAL and the
selftest fixtures); none of these FAIL: they find dead or confused drawings, they do not make good ones.

VALUE_MASSES (replaces fixed-thirds VALUE_GROUPING, which stays as an alias code), VALUE_EXTREMES, EDGE_MONO / EDGE_RUN /
EDGE_FOCUS, CURVE_CIRCULAR, REPEAT (shape / interval / size; PATTERN_REPEAT is an alias), SYMMETRY_DEAD,
RHYTHM_CONTINUITY / CROSS_HARSH, HIGHLIGHT_EDGE / SHADOW_MUD, DIVISION_EQUAL, BALANCE_WEIGHT.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from core import pen
import render as R, look as LK

SPEED_CAL = {"mass_min": 0.015, "frag_min": 0.80, "frag_min_scene": 0.60, "dominance": (0.35, 0.75), "dominance_lowkey": 0.88, "extreme_area": 0.03, "extreme_skew": 25.0,
             "edge_mono": 0.70, "edge_run": 0.35, "edge_focus": 0.5, "circ_cv": 0.12, "circ_win": 12.0, "circ_turn": 60.0, "repeat_near": 0.05,
             "repeat_share": 0.3, "spacing_cv": 0.10, "size_cv": 0.08, "flip_iou": 0.97, "rhythm_min": 0.10, "hl_edge": 0.08,
             "mud": 4.0, "div_half": 0.03, "div_third": 0.01, "balance_off": 0.18, "counter": 0.15, "balance_off_scene": 0.10, "counter_scene": 0.30, "interest": 300.0}


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def small_L(pm, bg, side=128):
    """the subject at about `side` px (the squint scale: ink lines melt into their masses), L* + alpha"""
    a = pm[..., 3]; ys, xs = np.nonzero(a > 0.5)
    if not len(ys): return None, None, 1.0
    crop = pm[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = side / max(crop.shape[:2]); im = R.to_image(crop)
    sm = im.resize((max(2, round(crop.shape[1] * k)), max(2, round(crop.shape[0] * k))), Image.LANCZOS)
    arr = np.asarray(sm, np.float32) / 255.0
    rgb = arr[..., :3] * arr[..., 3:4] + np.asarray(pen._hex(bg)) * (1 - arr[..., 3:4])
    return LK.lstar(rgb), arr[..., 3] > 0.5, k


def masses(L, m, n=3):
    from skimage.filters import threshold_multiotsu
    v = L[m]
    if len(v) < 20 or np.ptp(v) < 1: return np.zeros_like(L, int), [], []
    th = threshold_multiotsu(v, classes=n)
    q = np.digitize(L, th) + 1; q[~m] = 0
    comps = []
    for g in range(1, n + 1):
        lab, k = ndi.label(q == g)
        for i in range(1, k + 1):
            a = int((lab == i).sum()); cy, cx = ndi.center_of_mass(lab == i)
            comps.append({"group": g, "area": a, "share": a / m.sum(), "at": (cx, cy)})
    return q, comps, th


def value_masses(pm, bg, mood=None, full_scene=False):
    L, m, k = small_L(pm, bg)
    if L is None or m.sum() < 50: return [], {}
    q, comps, th = masses(L, m, 3)
    sig = [c for c in comps if c["share"] >= SPEED_CAL["mass_min"]]
    n = len(sig); F = sum(c["share"] for c in sig); Rng = float(np.percentile(L[m], 95) - np.percentile(L[m], 5))
    nmax = (11 if Rng < 35 else 9 if Rng < 55 else 7) if full_scene else 8   # recalibrated on Speed's masters (DATA/speed): subjects 8, range matters for scenes only
    fmin = SPEED_CAL["frag_min_scene"] if full_scene else SPEED_CAL["frag_min"]
    groups = [float((q == g).sum() / m.sum()) for g in (1, 2, 3)]
    st = {"masses": n, "fragment_cover": round(F, 3), "range": round(Rng, 1), "n_max": nmax, "group_shares": [round(x, 3) for x in groups]}
    out = []; alias = {"aliases": ["VALUE_GROUPING"]}
    if n > nmax or F < fmin:
        out.append(P("VALUE_MASSES", "subject", f"{n} significant value masses (max {nmax} for a {Rng:.0f} L* range), {F * 100:.0f}% of the subject in big masses: "
                     "spotty ('measles')", "merge small masses into their neighbours' value (`look masses`) or narrow the value range", **alias))
    if n < 2:
        out.append(P("VALUE_MASSES", "subject", "one value mass: no structure", "give it a light and a dark mass", **alias))
    dom = max(groups); lo, hi = SPEED_CAL["dominance"]
    if mood in ("horror", "dramatic"): hi = SPEED_CAL["dominance_lowkey"]   # a low-key picture is one dark mass with a few lights
    if not lo <= dom <= hi:
        out.append(P("VALUE_MASSES", "dominance", f"largest value group holds {dom * 100:.0f}% (want {lo * 100:.0f}-{hi * 100:.0f}%)",
                     "let one value family dominate without swallowing the others", **alias))
    # VALUE_EXTREMES (ink excluded: at the squint scale lines are melted; small accents < 0.5% ignored)
    v = L[m]; dark = float((v < 4).mean()); light = float((v > 97).mean())
    p1, p99 = float(np.percentile(v, 1)), float(np.percentile(v, 99)); skew = (100 - p99) - p1
    st.update({"extreme_dark": round(dark, 3), "extreme_light": round(light, 3), "extreme_skew": round(skew, 1)})
    if dark > SPEED_CAL["extreme_area"] or light > SPEED_CAL["extreme_area"]:
        out.append(P("VALUE_EXTREMES", "subject", f"{dark * 100:.0f}% pure black / {light * 100:.0f}% pure white areas: screaming", "keep the extremes for small accents"))
    if abs(skew) > SPEED_CAL["extreme_skew"]:
        out.append(P("VALUE_EXTREMES", "balance", f"the value extremes are lopsided (light end stops {100 - p99:.0f} short of white, dark end {p1:.0f} above black)",
                     "extend the short end or pull the long one in"))
    return out, st


def edges(pm, bg, focal=None, side=160, protect=False):
    """classify silhouette + mass boundaries (lost / soft / firm / hard) at the squint scale"""
    L, m, k = small_L(pm, bg, side)
    if L is None: return [], {}
    q, _, _ = masses(L, m, 3)
    gy, gx = np.gradient(ndi.gaussian_filter(L, 0.7)); g = np.hypot(gx, gy)
    bnd = (ndi.binary_dilation(m) & ~ndi.binary_erosion(m)) | ((ndi.maximum_filter(q, 3) != ndi.minimum_filter(q, 3)) & m)
    ys, xs = np.nonzero(bnd)
    if len(ys) < 20: return [], {}
    nx, ny = gx[ys, xs] / (g[ys, xs] + 1e-6), gy[ys, xs] / (g[ys, xs] + 1e-6)
    def samp(off):
        yy = np.clip(np.round(ys + ny * off).astype(int), 0, L.shape[0] - 1); xx = np.clip(np.round(xs + nx * off).astype(int), 0, L.shape[1] - 1)
        return L[yy, xx]
    def gsamp(off):
        yy = np.clip(np.round(ys + ny * off).astype(int), 0, L.shape[0] - 1); xx = np.clip(np.round(xs + nx * off).astype(int), 0, L.shape[1] - 1)
        return g[yy, xx]
    gmax = np.max([gsamp(o) for o in (-1.5, -0.75, 0, 0.75, 1.5)], axis=0)   # the edge's peak slope, not the slope at an off-centre boundary pixel
    dL = np.abs(samp(2.5) - samp(-2.5)); w = dL / (gmax + 1e-6)
    # calibrated on fixtures at this scale: a crisp cut-out edge measures ~2.5 px, a blurred one ~4.3 px
    cls = np.where(dL < 6, 0, np.where(w > 3.8, 1, np.where((w < 2.9) & (dL >= 25), 3, 2)))   # lost soft firm hard
    share = np.bincount(cls, minlength=4) / len(cls); st = {"edge_classes": dict(zip(("lost", "soft", "firm", "hard"), np.round(share, 3).tolist()))}
    # a class that alternates every few samples along the boundary is a broken (lost-and-found) edge; reported, not judged (DATA/speed/rules.json SPD-R37)
    st["edge_broken"] = round(float(np.mean(cls[:-1] != cls[1:])), 3) if len(cls) > 1 else 0.0
    out = []
    if protect:
        st["crisp_protected"] = True      # a clean style's uniformly hard contours are its intent (checks/edges.py watches that nothing softened them); SPEC section 29
    if share.max() > SPEED_CAL["edge_mono"] and not protect:
        kind = ("lost", "soft", "firm", "hard")[int(share.argmax())]
        out.append(P("EDGE_MONO", "subject", f"{share.max() * 100:.0f}% of the edges are '{kind}': " + ("a cut-out look" if kind in ("hard", "firm") else "feeble"),
                     "lose some edges on the shadow side into the background, keep the hardest at the focal point (`edges` op)"))
    # EDGE_RUN along the silhouette contour
    from skimage.measure import find_contours
    cs = find_contours(np.pad(m.astype(float), 1), 0.5)
    if cs:
        c = max(cs, key=len) - 1; cy = np.clip(c[:, 0].round().astype(int), 0, L.shape[0] - 1); cx = np.clip(c[:, 1].round().astype(int), 0, L.shape[1] - 1)
        hard_map = np.zeros_like(L, bool); hard_map[ys[cls == 3], xs[cls == 3]] = True; hard_map = ndi.binary_dilation(hard_map, iterations=1)
        h = hard_map[cy, cx]; best = run = 0
        for v_ in np.concatenate([h, h]):
            run = run + 1 if v_ else 0; best = max(best, run)
        frac = min(1.0, best / max(1, len(h))); st["hard_run"] = round(frac, 3)
        if frac > SPEED_CAL["edge_run"] and not protect:
            out.append(P("EDGE_RUN", "silhouette", f"one unbroken hard edge runs {frac * 100:.0f}% of the silhouette", "soften or lose a span of it (`edges`)"))
    if focal is not None:
        ys0, xs0 = np.nonzero(m); y0, x0 = ys0.min(), xs0.min()
        fx, fy = (focal[0] * 1.0), (focal[1] * 1.0)
        st["edge_focus_note"] = "focal given"
        d = np.hypot(xs - (fx - 0), ys - (fy - 0))   # focal arrives already in small-scale coords (see run())
        near, far = d < np.percentile(d, 30), d > np.percentile(d, 70)
        hn, hf = float((cls[near] == 3).mean()), float((cls[far] == 3).mean()); st["hard_near_far"] = [round(hn, 3), round(hf, 3)]
        if hf > 0 and hn / hf < SPEED_CAL["edge_focus"]:
            out.append(P("EDGE_FOCUS", "focal", f"the hard edges sit clearly away from the subject (near {hn:.2f} vs far {hf:.2f}; Speed's masters median about 1.0)",
                         "keep the hardest, highest-contrast edges near the focal point; soften the far ones"))
    return out, st


def curvature_runs(P_):
    P_ = np.asarray(P_, float)
    if len(P_) < 8: return []
    Q, _ = pen.resample([tuple(p) for p in P_], 1.0)
    if len(Q) < 8: return []
    d = np.diff(Q, axis=0); ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); k = np.diff(ang)
    out = []; i = 0; n = len(k); win = 12
    while i + win <= n:
        seg = k[i:i + win]; turn = abs(float(seg.sum())) * 180 / math.pi
        if turn > SPEED_CAL["circ_win"] and np.sign(seg).min() == np.sign(seg).max() != 0:
            j = i + win
            while j < n and np.sign(k[j]) == np.sign(seg[0]): j += 1
            span = k[i:j]; tt = abs(float(span.sum())) * 180 / math.pi
            sm = np.abs(ndi.uniform_filter1d(span, min(9, len(span))))   # resampling jitter is not a radius change
            cv = float(np.std(sm) / (np.mean(sm) + 1e-9))
            if tt > SPEED_CAL["circ_turn"]: out.append({"turn": round(tt, 1), "cv": round(cv, 3), "at": Q[(i + j) // 2].tolist()})
            i = j
        else: i += 4
    return out


def curve_circular(st):
    bad = []
    for L in st.layers:
        if not L.export or L.kind not in ("vector",): continue
        for it in L.items:
            if it["spec"].get("geometric"): continue
            for c in it.get("centre") or []:
                for r in curvature_runs(c):
                    if r["cv"] < SPEED_CAL["circ_cv"]: bad.append((it["id"], r))
    if not bad: return [], {"circular_arcs": 0}
    return [P("CURVE_CIRCULAR", f"{bad[0][0]} at {[round(v, 1) for v in bad[0][1]['at']]}",
              f"{len(bad)} contour span(s) turn > {SPEED_CAL['circ_turn']:.0f} deg with an almost constant radius (compass arcs look mechanical)",
              "vary the radius (arc bias/flat, egg not circle) or put a flat in it; tag geometric items")], {"circular_arcs": len(bad)}


def repeat_family(st):
    """SHAPE_REPEAT + interval/size monotony across sets of similar items (one vector layer = one set; multi-stroke items
    such as effect lines are sets too). PATTERN_REPEAT is an alias of this family."""
    out, stx = [], {}
    import cv2
    def hu_of(g):
        b = g.bounds; sc = 64 / max(b[2] - b[0], b[3] - b[1], 1e-6)
        im = np.zeros((70, 70), np.uint8)
        for poly in pen._polys(g):
            pts = ((np.asarray(poly.exterior.coords) - [b[0], b[1]]) * sc + 3).astype(np.int32); cv2.fillPoly(im, [pts], 255)
        h = cv2.HuMoments(cv2.moments(im, True)).ravel(); return -np.sign(h) * np.log10(np.abs(h) + 1e-30)
    sets = []
    for L in st.layers:
        if not L.export or L.kind != "vector": continue
        shp = [it for it in L.items if it.get("geom") is not None and not it["geom"].is_empty and it["kind"] in ("shape",)]     # an empty generated item has no centroid (GEOSException), and no shape to repeat
        if len(shp) >= 6: sets.append((L.name, [it["geom"] for it in shp]))
        for it in L.items:
            cs = it.get("centre") or []
            if it.get("spec", {}).get("anatomy"): continue   # finger creases / joints repeat by anatomy, not by habit
            if len(cs) >= 8: sets.append((it["id"], [LineString(c).buffer(0.8) for c in cs if len(c) > 1]))
    for name, gs in sets:
        gs = [g for g in gs if g is not None and not g.is_empty]
        if len(gs) < 2: continue
        H = np.array([hu_of(g) for g in gs]); n = len(H)
        dmat = np.sqrt(((H[:, None, :3] - H[None, :, :3]) ** 2).sum(-1)) / 10.0
        iu = np.triu_indices(n, 1); near = float((dmat[iu] < SPEED_CAL["repeat_near"]).mean()) if len(iu[0]) else 0
        cen = np.array([[g.centroid.x, g.centroid.y] for g in gs]); size = np.array([math.sqrt(g.area) for g in gs])
        ax = np.linalg.svd(cen - cen.mean(0))[2][0]; proj = np.sort(cen @ ax); gaps = np.diff(proj)
        scv = float(np.std(gaps) / (np.mean(gaps) + 1e-9)) if len(gaps) > 1 else 1.0; zcv = float(np.std(size) / (np.mean(size) + 1e-9))
        stx[name] = {"n": n, "near_identical": round(near, 3), "spacing_cv": round(scv, 3), "size_cv": round(zcv, 3)}
        if near > SPEED_CAL["repeat_share"]:
            out.append(P("REPEAT", name, f"{near * 100:.0f}% of the {n} shapes are near-identical ('pet forms')", "vary shape from a small library (`vary`)",
                         aliases=["SHAPE_REPEAT", "PATTERN_REPEAT"]))
        if scv < SPEED_CAL["spacing_cv"] and zcv < SPEED_CAL["size_cv"]:
            out.append(P("REPEAT", name, f"equal intervals and sizes (spacing CV {scv:.2f}, size CV {zcv:.2f}) read machine-made",
                         "group them: clusters of close items separated by larger gaps", aliases=["PATTERN_REPEAT"]))
    return out, {"repeat_sets": stx}


def symmetry_dead(pm, organic):
    a = pm[..., 3] > 0.5
    if a.sum() < 100: return [], {}
    ys, xs = np.nonzero(a); cx = xs.mean(); best = 0.0
    for dx in np.linspace(-6, 6, 13):
        c = cx + dx; mir = np.zeros_like(a)
        xx = np.round(2 * c - xs).astype(int); ok = (xx >= 0) & (xx < a.shape[1]); mir[ys[ok], xx[ok]] = True
        best = max(best, float((mir & a).sum() / (mir | a).sum()))
    st = {"flip_iou": round(best, 3)}
    if organic and best > SPEED_CAL["flip_iou"]:
        return [P("SYMMETRY_DEAD", "silhouette", f"the silhouette mirrors itself (flip IoU {best:.2f}): static, dead symmetry",
                  "break it: weight on one leg, a tilted head, asymmetric hair or props")], st
    return [], st


def major_lines(st, frac=0.15):
    allc = []
    for L in st.layers:
        if not L.export or L.kind != "vector": continue
        for it in L.items:
            if it["spec"].get("architecture"): continue   # Speed allows straight crossings in architecture (window bars...)
            for c in it.get("centre") or []:
                if len(c) > 2: allc.append((it["id"], np.asarray(c, float)))
    if not allc: return [], 1.0
    pts = np.vstack([c for _, c in allc]); size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    maj = [(i, c) for i, c in allc if LineString(c).length > frac * size]
    return maj, size


def rhythm(st, focal=None):
    maj, size = major_lines(st)
    if len(maj) < 3: return [], {"major_lines": len(maj)}, []
    lines = [LineString(c) for _, c in maj]; ends = 0; hand = 0; segs = []
    for k, (iid, c) in enumerate(maj):
        for e in (0, -1):
            p = c[e]; q = c[e - 1 if e == 0 else -2] if len(c) > 2 else c[0]
            t = p - (c[min(3, len(c) - 1)] if e == 0 else c[max(-4, -len(c))]); t /= (np.hypot(*t) or 1)
            ext = LineString([tuple(p + t * 0.5), tuple(p + t * 0.25 * size)]); ends += 1; segs.append((p, p + t * 0.25 * size, False))
            for j, other in enumerate(lines):
                if j == k or ext.distance(other) > max(2.5, 0.015 * size): continue   # the extension runs INTO (or along) another line
                from shapely.ops import nearest_points
                _, q_ = nearest_points(ext, other); s_ = other.project(q_)
                a_, b_ = other.interpolate(max(0, s_ - 2)), other.interpolate(min(other.length, s_ + 2))
                ot = np.array([b_.x - a_.x, b_.y - a_.y]); ot /= (np.hypot(*ot) or 1)
                ang = math.degrees(math.acos(min(1, abs(float(ot @ t)))))
                if ang < 12: hand += 1; segs[-1] = (p, np.array([q_.x, q_.y]), True); break
    score = hand / max(1, ends); stt = {"major_lines": len(maj), "rhythm_handoff": round(score, 3)}
    out = []
    if score < SPEED_CAL["rhythm_min"]:
        out.append(P("RHYTHM_CONTINUITY", f"{len(maj)} major lines", f"only {score * 100:.0f}% of major line ends hand the eye on to another line",
                     "extend or bend line ends so they flow into the next form (`look rhythm`)"))
    crosses = []; who = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            x = lines[i].intersection(lines[j])
            if x.is_empty or x.geom_type not in ("Point", "MultiPoint"): continue
            for pnt in (getattr(x, "geoms", None) or [x]):
                xp = np.asarray(pnt.coords[0])
                if min(np.hypot(*(np.asarray(lines[i].coords[0]) - xp)), np.hypot(*(np.asarray(lines[i].coords[-1]) - xp)),
                       np.hypot(*(np.asarray(lines[j].coords[0]) - xp)), np.hypot(*(np.asarray(lines[j].coords[-1]) - xp))) < 3: continue   # T-junction
                def tan(l):
                    s = l.project(pnt); a_, b_ = l.interpolate(max(0, s - 2)), l.interpolate(min(l.length, s + 2)); v = np.array([b_.x - a_.x, b_.y - a_.y]); return v / (np.hypot(*v) or 1)
                ang = math.degrees(math.acos(min(1, abs(float(tan(lines[i]) @ tan(lines[j]))))))
                if 70 <= ang <= 110 and (focal is None or np.hypot(*(xp - np.asarray(focal))) > 0.15 * size): crosses.append(xp.tolist()); who.append((maj[i][0], maj[j][0]))
    stt["harsh_crossings"] = len(crosses)
    if crosses:
        out.append(P("CROSS_HARSH", f"at {[round(v, 1) for v in crosses[0]]}", f"{len(crosses)} major lines cross near right angles away from the focal point ({who[0][0]} x {who[0][1]})",
                     "cover the crossing with a mass or bend one line", at=[round(v, 1) for v in crosses[0]]))
    return out, stt, segs


def light_form(st):
    out = []; stx = {}
    for L in st.layers:
        for it in L.items:
            if it["kind"] == "highlight" and it["spec"].get("source") and it["spec"].get("kind", "spec") == "spec":   # bands hug the edge by design
                import colour as C
                for g, c, o in it["pieces"]:
                    if g.is_empty: continue
                    regs = [r for r in C.regions_of(st, it["spec"]["source"]) if r["geom"].intersects(g)]
                    if not regs: continue
                    G = regs[0].get("full", regs[0]["geom"]); w = max(1e-6, math.sqrt(G.area))
                    d = G.exterior.distance(g.centroid) if G.geom_type == "Polygon" else G.boundary.distance(g.centroid)
                    if d / w < SPEED_CAL["hl_edge"]:
                        out.append(P("HIGHLIGHT_EDGE", it["id"], f"a highlight sits on the edge of its form ({d / w:.2f} of its size): it reads as a rim, not a highlight",
                                     "move it inside the form toward the light (the cone's highlight is inside the light side)"))
                        break
            if it["kind"] == "shade":   # SHADOW_MUD: deepest tone far from the terminator = dark in the middle of the shadow
                cols = {}
                for g, c, o in it["pieces"]: cols.setdefault(c, []).append(g)
                if len(cols) >= 2:
                    import colour as C
                    Ls = sorted(cols, key=lambda h: float(pen.lab(np.array(pen._hex(h)))[0]))
                    deep = unary_union(cols[Ls[0]]); sh = unary_union([g for h in Ls[1:] for g in cols[h]])
                    if not deep.is_empty and not sh.is_empty:
                        Ld = pen.unit(st.light)
                        proj = lambda g: g.centroid.x * Ld[0] + g.centroid.y * Ld[1]
                        if proj(deep) < proj(sh) - 2:   # deep accent further from the light than the shadow body
                            stx.setdefault("mud_items", []).append(it["id"])
    if stx.get("mud_items"):
        out.append(P("SHADOW_MUD", ", ".join(stx["mud_items"][:4]), "the darkest shadow tone sits at the FAR edge of the shadow, not next to the "
                     "terminator: dark in the middle/edge, light by the light (Speed's cone: the core shadow hugs the terminator, reflected light lifts the far edge)",
                     "use shade `core: true` (deep band next to the terminator) or drop the deep level"))
    return out, stx


def division_equal(st, pm):
    a = pm[..., 3] > 0.5
    if a.sum() < 100: return [], {}
    ys, xs = np.nonzero(a); y0, y1 = ys.min(), ys.max(); H = max(1, y1 - y0)
    import colour as C
    divs = []
    for L in st.layers:
        if L.kind != "fill" or not L.export: continue
        big = sorted([r for r in L.items if r.get("pieces") and r["area"] * st.ppu ** 2 > 0.05 * a.sum()], key=lambda r: -r["area"])[:3]   # MAIN divisions only
        for r in big:
            for yv in (r["bbox"][1], r["bbox"][3]):
                f = (yv * st.ppu - y0) / H
                if 0.08 < f < 0.92: divs.append((r["id"], round(float(f), 3)))
    half = [(i, f) for i, f in divs if abs(f - 0.5) < SPEED_CAL["div_half"]]
    simple = sorted({round(f, 2) for i, f in divs if min(abs(f - 1 / 3), abs(f - 2 / 3), abs(f - 0.25), abs(f - 0.75)) < SPEED_CAL["div_third"]})
    st_ = {"divisions": divs[:12]}
    if half or len(simple) >= 2:   # one exact half, or two or more near-simple fractions together (masters hit single thirds at chance rate)
        w_ = (half or [(i, f) for i, f in divs if round(f, 2) in simple])[0]
        return [P("DIVISION_EQUAL", f"{w_[0]} at {w_[1]}", f"main divisions fall on equal splits of the subject height ({'a half' if half else 'several thirds/quarters'})",
                  "move them toward 0.38 / 0.62: unequal divisions read alive")], st_
    return [], st_


def balance_weight(st, pm, bg, full_scene, support=None):
    L, m, k = small_L(pm, bg)
    if L is None: return [], {}
    Lbg = float(pen.lab(np.array(pen._hex(bg)))[0])
    gy, gx = np.gradient(L); ed = ndi.uniform_filter(np.hypot(gx, gy), 5)
    w = (np.abs(L - Lbg) / 100 + ed / (ed.max() + 1e-6) * 0.5) * m
    tot = w.sum()
    if tot <= 0: return [], {}
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]; sumx = float((w * xx).sum()); W_ = L.shape[1]; sumi = 0.0; wleft = float(w[:, :W_ // 2].sum()); wright = float(w[:, W_ // 2:].sum())
    if full_scene and st is not None:   # a lone figure weighs far more than its area (Speed's Diagram XXVII: about 100-500x): faces carry interest weight
        mean_w = float(w[m].mean()) if m.any() else 0.0; a_ = pm[..., 3] > 0.5; ys_, xs_ = np.nonzero(a_); sc = W_ / max(1, np.ptp(xs_) + 1)
        for f_ in getattr(st, "faces", {}).values():
            g_ = f_["head"]; ix = (g_.centroid.x * st.ppu - xs_.min()) * sc; wt = SPEED_CAL["interest"] * g_.area * st.ppu ** 2 * sc * sc * mean_w
            sumx += ix * wt; sumi += wt
            if ix < W_ / 2: wleft += wt
            else: wright += wt
    tot2 = tot + sumi; cx = sumx / tot2
    ref = W_ / 2 if full_scene or support is None else support
    off = (cx - ref) / W_
    other = (wleft / tot2 if off > 0 else wright / tot2) if ref == W_ / 2 else (float(w[:, :int(ref)].sum() / tot) if off > 0 else float(w[:, int(ref):].sum() / tot))
    st_ = {"weight_offset": round(off, 3), "counterweight": round(other, 3)}
    lim, cnt = (SPEED_CAL["balance_off_scene"], SPEED_CAL["counter_scene"]) if full_scene else (SPEED_CAL["balance_off"], SPEED_CAL["counter"])
    if abs(off) > lim and other < cnt:
        return [P("BALANCE_WEIGHT", "picture", f"visual weight sits {abs(off) * 100:.0f}% of the width off {'centre' if ref == W_ / 2 else 'the support'} with no counterweight",
                  "add a counterweight on the other side or move the heavy mass in")], st_
    return [], st_


def run(st, pm, bg, focal=None, organic=None, full_scene=False, mood=None):
    probs, stats = [], {}
    for fn in (lambda: value_masses(pm, bg, mood, full_scene), lambda: curve_circular(st), lambda: repeat_family(st), lambda: light_form(st),
               lambda: division_equal(st, pm)):
        p, s = fn(); probs += p; stats.update(s)
    L, m, k = small_L(pm, bg, 160)
    fs = None
    if focal is not None and m is not None:
        a = pm[..., 3] > 0.5; ys, xs = np.nonzero(a); fs = ((focal[0] * st.ppu - xs.min()) * k, (focal[1] * st.ppu - ys.min()) * k)
    prot = any(v.get("protect") for v in (getattr(st, "scene_state", {}) or {}).get("edge_design", {}).values())
    p, s = edges(pm, bg, fs, protect=prot); probs += p; stats.update(s)
    org = organic if organic is not None else bool(getattr(st, "figures", {}))
    p, s = symmetry_dead(pm, org); probs += p; stats.update(s)
    p, s, _ = rhythm(st, focal); probs += p; stats.update(s)
    sup = None
    if getattr(st, "figures", {}) and not full_scene:
        F = next(iter(st.figures.values())); J = F["joints"]; a = pm[..., 3] > 0.5; ys, xs = np.nonzero(a)
        sup = ((J["an_n"][0] + J["an_f"][0]) / 2 * st.ppu - xs.min()) * (small_L(pm, bg)[2])
    p, s = balance_weight(st, pm, bg, full_scene, sup); probs += p; stats.update(s)
    return probs, {"speed": stats}
