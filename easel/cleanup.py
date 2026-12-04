"""Rough-to-clean inking intelligence (phase 27).

clean(rough, **opts) turns rough polylines into editable marks (gestures.py MARK) and a report that says what happened to every rough stroke:

  1 bundle    rough strokes that retrace one contour are grouped (correspondence: every clean line lists its rough strokes, and every rough stroke its line)
  2 consensus each bundle becomes one line: chained along the contour, then pulled to the weighted median of its strokes (later strokes count more: the last pass is the decided line)
  3 joins     overshoots trimmed at the crossing, T-junctions snapped, corners met, aligned ends merged
  4 remove    duplicate lines, and spans hidden behind a form or closed loop
  5 classify  silhouette | overlap | structural | fold | decorative, each with a stated reason; a hint on the rough stroke overrides
  6 select    interior lines over an ink budget are dropped lowest score first; lit, flat silhouette spans become lost edges
  7 weight    width at each knot = class ratio x depth x contact x light x material x focus, and each end picks taper/blunt/fade/broken by rule
  8 compare   gesture of each clean line against its own rough consensus; lost character is reported per line and for the drawing

Everything is rule-based. It does not judge beauty, and a class is a heuristic reading of line geometry (forms make it better): check the listing.

Numbers: DATA/ink_fx_horror/lines.json and SUMMARY.md (manga2, n in the thousands) unless marked estimated; NOTES_inking_effects_horror.md for the rules.
"""
import math, zlib
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union
import gestures as GS

SILHOUETTE_FRACTION = 0.6   # lines.json method: silhouette = >60% of the branch against the closed figure exterior
DETAIL_LEN = 0.05           # lines.json method: detail = branches shorter than 5% of figure height
BASE_WEIGHT = 0.005         # typical silhouette width: lines.json max_width_permille_H median 6.97 x (median_width_mm 0.339 / max_width_mm 0.479) = 4.9 per mille of figure height
RATIO = {"silhouette": 1.0, "overlap": 0.86, "structural": 0.73, "fold": 0.6, "decorative": 0.44}
# SUMMARY.md finished figures outline:interior:detail = 1:0.73:0.44 -> silhouette, structural, decorative. overlap (estimated) sits between outline and interior; fold (estimated) between interior and detail
LIGHT_SWING = 0.2           # width x (1 - 0.2 facing): shadow/lit ratio 1.5, inside the book's 1.38-1.64 LIGHT_SIDE range (SUMMARY.md, low confidence)
DEPTH_FAR = 1 / 1.7         # SUMMARY.md near vs far = x1.7
CONTACT_GAIN = 0.3          # estimated: extra weight at a T-junction or corner, half of ink_forms' 0.5 kick (a thin line needs less to read as an occlusion accent)
CONTACT_LEN = 0.05          # estimated: length of the contact accent as a fraction of H; lines.json taper_len medians for silhouettes are 1.6-3.5% of H
MATERIAL = {"skin": 0.85, "hair": 0.75, "cloth": 1.0, "leather": 1.05, "metal": 0.9, "wood": 1.0, "stone": 1.1, "fur": 0.8}   # estimated: softer materials draw lighter, hard ones crisper
TAPER_SHARE = GS.TAPER_SHARE    # lines.json: 30-45% of free ends taper
INTERIOR_BUDGET = 2.2       # estimated: interior ink up to 2.2x the silhouette length before lines are dropped (Speed SPD-R02, selection over completeness; judged on the wanderer and lantern)
OMIT_MAX = 0.05             # estimated: at most 5% of the silhouette length becomes lost edge
FLOOR_PX = 0.55             # estimated: a full-coverage line thinner than this at output size reads as a broken grey hair
LOST_SIM = 0.55             # estimated: a clean line under this similarity to its rough consensus has lost the gesture


# ------------------------------------------------------------------------------------------------- geometry helpers
def _arc(P):
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])


def _resample(P, step=1.0):
    P = np.asarray(P, float); s = _arc(P); L = float(s[-1])
    if L < 1e-6: return P[:1]
    n = max(2, int(round(L / step)) + 1); u = np.linspace(0, L, n)
    return np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], 1)


def _tangent(P):
    d = np.gradient(P, axis=0); n = np.hypot(*d.T)[:, None]
    return d / np.maximum(n, 1e-9)


def _normal(P):
    t = _tangent(P); return np.stack([-t[:, 1], t[:, 0]], 1)


def _box(P, pad=0.0):
    return P.min(0) - pad, P.max(0) + pad


def _weighted_median(v, w):
    o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w)
    return float(v[int(np.searchsorted(c, c[-1] / 2.0))])


def _smooth1(a, k):
    if k <= 1 or len(a) < 3: return a
    return np.convolve(np.pad(a, k // 2, mode="edge"), np.ones(k) / k, "valid")[:len(a)]


def _ls(P):
    P = np.asarray(P, float)
    return LineString(P if len(P) >= 2 else np.vstack([P, P + 1e-6]))


# ------------------------------------------------------------------------------------------------- 1. bundling
def _prepare(rough, H, dust):
    out = []
    for i, r in enumerate(rough):
        P = _resample(r["points"], 1.0)
        L = float(_arc(P)[-1]) if len(P) > 1 else 0.0
        keep = L >= dust or r.get("hint") or r.get("keep")
        if r.get("role") in ("guide", "construction"): keep = False
        out.append({"i": i, "id": str(r.get("id", f"r{i}")), "P": P, "T": _tangent(P) if len(P) > 1 else np.zeros((1, 2)), "L": L, "order": i,
                    "hint": r.get("hint"), "material": r.get("material"), "keep": keep, "over": bool(r.get("over")), "tree": cKDTree(P) if len(P) else None,
                    "pressure": float(np.mean(r["widths"])) if r.get("widths") else 1.0})
    return out


def _auto_radius(S, H):
    """scatter between retraced strokes, from the strokes themselves. The bundle radius is 2.2x the median distance to the nearest stroke running the same way."""
    d = []
    for a in S:
        for b in S:
            if a is b or not a["keep"] or not b["keep"]: continue
            if np.any(_box(a["P"], 0.05 * H)[0] > _box(b["P"])[1]) or np.any(_box(b["P"])[0] > _box(a["P"], 0.05 * H)[1]): continue
            dist, ix = b["tree"].query(a["P"][::3]); c = np.abs(np.sum(a["T"][::3] * b["T"][ix], axis=1))
            near = dist[(c > 0.85) & (dist > 1e-6) & (dist < 0.05 * H)]
            if near.size >= 0.3 * len(dist): d.append(float(np.median(near)))
    base = float(np.percentile(d, 30)) if d else 0.008 * H     # the low end of the pair distances: retraces, not neighbouring contours
    return float(np.clip(2.2 * base, 0.008 * H, 0.02 * H))


def _overlap(a, b, R):
    """(length of a running along b within R, same direction?)"""
    dist, ix = b["tree"].query(a["P"]); c = np.sum(a["T"] * b["T"][ix], axis=1)
    m = (dist <= R) & (np.abs(c) > 0.85)   # within about 32 degrees: crossing lines never bundle
    sign = float(np.sum(c[m])) if m.any() else 0.0
    return float(m.sum()), sign >= 0


def bundle(S, R):
    """union-find over strokes that retrace each other. Partial overlap chains short strokes into a contour."""
    par = list(range(len(S)))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, a in enumerate(S):
        if not a["keep"]: continue
        for j in range(i + 1, len(S)):
            b = S[j]
            if not b["keep"]: continue
            if np.any(_box(a["P"], R)[0] > _box(b["P"], R)[1]) or np.any(_box(b["P"], R)[0] > _box(a["P"], R)[1]): continue
            la, _ = _overlap(a, b, R); lb, _ = _overlap(b, a, R); shorter = min(a["L"], b["L"]); ov = min(la, lb)
            if ov >= max(6.0, 0.4 * shorter): par[find(i)] = find(j)
    groups = {}
    for i, s in enumerate(S):
        if s["keep"]: groups.setdefault(find(i), []).append(s)
    return list(groups.values())


# ------------------------------------------------------------------------------------------------- 2. consensus centreline
def _orient(s, ref, R):
    """the stroke's points running the same way as the polyline `ref`"""
    t = cKDTree(ref); d, ix = t.query(s["P"]); m = d <= R
    if m.sum() < 2: return s["P"]
    rt = _tangent(ref)
    return s["P"] if float(np.sum(s["T"][m] * rt[ix[m]])) >= 0 else s["P"][::-1]


def _chain(mem, R):
    """order the bundle along its contour: start from the longest stroke (later strokes count), extend each end with the stroke that runs past it"""
    base = max(mem, key=lambda m: m["L"] * (1 + 0.3 * m["order"] / max(1, len(mem))))
    path = base["P"].copy(); left = [m for m in mem if m is not base]; guard = 0
    while left and guard < 80:
        guard += 1; best = None
        for m in left:
            Q = _orient(m, path, R); t = cKDTree(path); d, ix = t.query(Q); on = np.where(d <= R)[0]
            if on.size < 2: continue
            a, b = on[0], on[-1]; tail_len = float(_arc(Q[b:])[-1]) if b < len(Q) - 1 else 0.0; head_len = float(_arc(Q[:a + 1])[-1]) if a > 0 else 0.0
            near = max(8, int(R * 3))
            if ix[b] >= len(path) - near and tail_len > 2.0 and (best is None or tail_len > best[0]): best = (tail_len, m, Q[b:], "tail")
            if ix[a] <= near and head_len > 2.0 and (best is None or head_len > best[0]): best = (head_len, m, Q[:a + 1], "head")
        if best is None: break
        _, m, piece, where = best
        path = np.vstack([path, piece[1:]]) if where == "tail" else np.vstack([piece[:-1], path])
        left.remove(m)
    return path, left   # left = members that overlap but extend nothing


def _refine(path, mem, R):
    """pull the chain onto the bundle's weighted median across its normal"""
    P = _resample(path, 1.0); n = len(mem); weights = []; pts = []; tans = []
    for k, m in enumerate(sorted(mem, key=lambda x: x["order"])):
        rec = 1.0 + 1.5 * k / max(1, n - 1)                    # the last pass is the decided one (estimated)
        weights.append(np.full(len(m["P"]), rec)); pts.append(m["P"]); tans.append(m["T"])
    A = np.vstack(pts); Ta = np.vstack(tans); W = np.concatenate(weights); tree = cKDTree(A); r = 1.6 * R
    for _ in range(3):
        Nn = _normal(P); T = _tangent(P); off = np.zeros(len(P))
        for i, p in enumerate(P):
            idx = tree.query_ball_point(p, r)
            if not idx: continue
            idx = np.asarray(idx); c = np.abs(np.sum(Ta[idx] * T[i], axis=1)); idx = idx[c > 0.6]
            if idx.size == 0: continue
            off[i] = _weighted_median((A[idx] - p) @ Nn[i], W[idx])
        off = _smooth1(np.clip(off, -R, R), 5); P = _resample(P + Nn * off[:, None] * 0.8, 1.0)
    return P


def _consensus_ends(P, mem, R):
    """cut single-pass tails: when most strokes stop earlier, the end sits where they stop"""
    if len(mem) < 2 or len(P) < 8: return P
    L = _arc(P); tree = [cKDTree(m["P"]) for m in mem]; cover = np.zeros(len(P))
    for t in tree: cover += t.query(P)[0] <= R
    need = 2
    good = np.where(cover >= need)[0]
    if good.size < 4: return P
    a, b = good[0], good[-1]
    tail = 0.1 * L[-1]
    if L[a] > tail: a = 0
    if L[-1] - L[b] > tail: b = len(P) - 1
    return P[a:b + 1]


def consensus(mem, R):
    """-> list of lines {P, members, closed}; strokes the backbone does not cover start their own bundle (forks are never averaged away)"""
    todo = [list(mem)]; lines = []
    while todo:
        g = todo.pop()
        if len(g) == 1:
            lines.append({"P": g[0]["P"].copy(), "members": g, "rough": g[0]["P"].copy()}); continue
        path, _ = _chain(g, R); P = _refine(path, g, R)
        stay, out = [], []
        for m in g:
            d, _ = cKDTree(P).query(m["P"]); (stay if np.mean(d <= R * 1.4) >= 0.5 else out).append(m)
        if out and stay:
            todo.append(out); path, _ = _chain(stay, R); P = _refine(path, stay, R)
        elif out: stay, out = out[:1], []; P = stay[0]["P"].copy()
        P = _consensus_ends(P, stay, R)
        lines.append({"P": P, "members": stay, "rough": P.copy()})
    return lines


# ------------------------------------------------------------------------------------------------- 3. joins
def _merge_aligned(lines, J):
    """two ends meeting nearly in line become one line"""
    changed = True
    while changed:
        changed = False
        for a in range(len(lines)):
            for b in range(a + 1, len(lines)):
                A, B = lines[a]["P"], lines[b]["P"]
                if lines[a].get("closed") or lines[b].get("closed"): continue
                for flipa, flipb in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    Pa = A[::-1] if flipa else A; Pb = B[::-1] if flipb else B   # join the end of Pa to the start of Pb
                    gap = np.hypot(*(Pa[-1] - Pb[0]))
                    if gap > J or len(Pa) < 6 or len(Pb) < 6: continue
                    k0 = min(10, len(Pa) - 1); k1 = min(10, len(Pb) - 1)
                    ta = Pa[-1] - Pa[-1 - k0]; tb = Pb[k1] - Pb[0]; c = float(ta @ tb) / ((np.hypot(*ta) * np.hypot(*tb)) or 1)
                    if c < 0.93: continue   # aligned within about 21 degrees over the last 10 units (estimated)
                    merged = _resample(np.vstack([Pa, Pb]), 1.0)
                    lines[a] = {**lines[a], "P": merged, "members": lines[a]["members"] + lines[b]["members"], "rough": np.vstack([lines[a]["rough"][::-1] if flipa else lines[a]["rough"], lines[b]["rough"][::-1] if flipb else lines[b]["rough"]])}
                    lines.pop(b); changed = True; break
                if changed: break
            if changed: break
    return lines


def _set_end(line, k, p):
    """move line end k (0 or -1) to p, blending over a few samples so the approach stays natural"""
    P = line["P"].copy(); n = len(P); blend = min(8, n // 2)
    d = np.asarray(p, float) - P[k]
    for i in range(blend):
        f = (1 - i / blend) ** 2
        if k == 0: P[i] += d * f
        else: P[n - 1 - i] += d * f
    line["P"] = P


def _trim_to(line, k, frac):
    """cut end k back to arc fraction frac (0..1 from that end)"""
    P = line["P"]; s = _arc(P); L = s[-1]; d = frac * L
    if k == 0:
        i = int(np.searchsorted(s, d)); line["P"] = P[i:]
    else:
        i = int(np.searchsorted(s, L - d)); line["P"] = P[:i + 1]


def join(lines, J):
    """trim overshoots at their crossing, snap ends onto a line they stop short of, meet corners. Every end gets a recorded state."""
    for ln in lines:
        ln["ends"] = [{"state": "free"}, {"state": "free"}]; ln["stems"] = 0
        P = ln["P"]; gap = float(np.hypot(*(P[0] - P[-1])))
        looped = sum(1 for m in ln["members"] if float(np.hypot(*(m["P"][0] - m["P"][-1]))) <= max(3 * J, 0.1 * m["L"])) >= max(1, len(ln["members"]) // 2)   # the rough strokes themselves were closed: consensus end trimming may have opened it
        if len(P) > 12 and float(_arc(P)[-1]) > 6 * J and (gap <= J or (looped and gap <= 8 * J)):   # a loop decided first, so its ends are not treated as overshoots
            ln["closed"] = True; q = (P[0] + P[-1]) / 2; _set_end(ln, 0, q); _set_end(ln, -1, q); ln["ends"] = [{"state": "closed"}, {"state": "closed"}]
    # overshoots first: an end that crosses another line within J is cut back at the crossing
    for ai, a in enumerate(lines):
        for k in (0, -1):
            Pa = a["P"]
            if len(Pa) < 6 or a.get("closed"): continue
            s = _arc(Pa); L = s[-1]; tail = Pa[:int(np.searchsorted(s, min(1.4 * J, L * 0.45))) + 1] if k == 0 else Pa[int(np.searchsorted(s, L - min(1.4 * J, L * 0.45))):]
            if len(tail) < 2: continue
            tl = _ls(tail); best = None
            for bi, b in enumerate(lines):
                if bi == ai or len(b["P"]) < 2: continue
                x = tl.intersection(_ls(b["P"]))
                if x.is_empty: continue
                pts = [x] if x.geom_type == "Point" else [g for g in getattr(x, "geoms", []) if g.geom_type == "Point"] or [x.representative_point()]
                for p in pts:
                    q = np.array([p.x, p.y]); endd = float(np.hypot(*(q - Pa[k])))
                    if endd <= 1.4 * J and (best is None or endd > best[0]): best = (endd, q, bi)   # the crossing FARTHEST from the tip: trim all of the overshoot
            if best is None or best[0] < 0.5: continue
            if k == 0: ix = int(np.argmin(np.hypot(*(Pa - best[1]).T))); a["P"] = np.vstack([best[1], Pa[ix + 1:]])
            else: ix = int(np.argmin(np.hypot(*(Pa - best[1]).T))); a["P"] = np.vstack([Pa[:ix], best[1]])
            a["ends"][k] = {"state": "T", "with": best[2], "trimmed": round(best[0], 2)}; lines[best[2]]["stems"] += 1
    # corners: two free ends close together meet at the intersection of their tangents (or the midpoint)
    for ai, a in enumerate(lines):
        for k in (0, -1):
            if a["ends"][k]["state"] != "free" or a.get("closed") or len(a["P"]) < 5: continue
            pa = a["P"][k]; best = None
            for bi, b in enumerate(lines):
                if bi == ai or len(b["P"]) < 5: continue
                for kb in (0, -1):
                    if b["ends"][kb]["state"] != "free": continue
                    d = float(np.hypot(*(pa - b["P"][kb])))
                    if d <= J and (best is None or d < best[0]): best = (d, bi, kb)
            if best is None: continue
            _, bi, kb = best; b = lines[bi]; pb = b["P"][kb]
            ta = a["P"][k] - a["P"][4 if k == 0 else -5]; tb = b["P"][kb] - b["P"][4 if kb == 0 else -5]
            M = np.array([ta, -tb]).T
            target = (pa + pb) / 2
            if abs(np.linalg.det(M)) > 1e-6:
                t, u = np.linalg.solve(M, pb - pa)
                q = pa + ta * t
                if 0 <= t <= 2.5 and 0 <= u <= 2.5 and float(np.hypot(*(q - pa))) <= 1.6 * J and float(np.hypot(*(q - pb))) <= 1.6 * J: target = q
            _set_end(a, k, target); _set_end(b, kb, target)
            a["ends"][k] = {"state": "corner", "with": bi}; b["ends"][kb] = {"state": "corner", "with": ai}
    # T: a free end short of another line is carried onto it
    for ai, a in enumerate(lines):
        for k in (0, -1):
            if a["ends"][k]["state"] != "free" or a.get("closed") or len(a["P"]) < 5: continue
            pa = Point(a["P"][k]); best = None
            for bi, b in enumerate(lines):
                if bi == ai or len(b["P"]) < 2: continue
                bl = _ls(b["P"]); d = bl.distance(pa)
                if d <= J and (best is None or d < best[0]): best = (d, bi, bl)
            if best is None: continue
            q = best[2].interpolate(best[2].project(pa))
            _set_end(a, k, (q.x, q.y)); a["ends"][k] = {"state": "T", "with": best[1], "snapped": round(best[0], 2)}; lines[best[1]]["stems"] += 1
    return lines


# ------------------------------------------------------------------------------------------------- 4. duplicate and hidden edges
def remove_duplicates(lines, R):
    dropped = []; keep = []
    order = sorted(range(len(lines)), key=lambda i: -_arc(lines[i]["P"])[-1])
    for i in order:
        a = lines[i]; dup = None
        for k in keep:
            d, ix = cKDTree(k["P"]).query(a["P"]); c = np.abs(np.sum(_tangent(a["P"]) * _tangent(k["P"])[ix], axis=1))
            if np.mean((d <= 0.6 * R) & (c > 0.8)) >= 0.8: dup = k; break
        if dup is None: keep.append(a)
        else:
            dup["members"] = dup["members"] + a["members"]; dropped.append({"line": a.get("id"), "reason": "duplicate", "of": dup.get("id"), "rough": [m["id"] for m in a["members"]]})
    return keep, dropped


def _forms_of(forms):
    out = []
    for f in forms or []:
        g = f["geom"] if "geom" in f else Polygon(f["poly"])
        out.append(dict(f, geom=g, z=float(f.get("z", 0.0)), boundary=g.boundary))
    return out


def _owner(line, forms, R):
    """the form whose boundary this line runs along (>=50% of samples); else the top form containing its midpoint"""
    P = line["P"][::2]; best = None
    for f in forms:
        d = shapely.distance(shapely.points(P), f["boundary"]); frac = float(np.mean(d <= R))
        if frac >= 0.5 and (best is None or frac > best[0]): best = (frac, f)
    if best: return best[1]
    inside = [f for f in forms if float(np.mean(shapely.contains_xy(f["geom"], P[:, 0], P[:, 1]))) >= 0.7]   # interior detail of that form; a line merely crossing it has no owner
    return max(inside, key=lambda f: f["z"]) if inside else None


def remove_hidden(lines, forms, R):
    """spans behind a nearer form go. Without forms, a closed loop hides the part of a line that crosses into it (a rough stroke marked "over" stays)."""
    forms = _forms_of(forms); out = []; report = []
    loops = [(Polygon(l["P"]), i) for i, l in enumerate(lines) if l.get("closed") and len(l["P"]) >= 8 and not any(m["over"] for m in l["members"])]
    for li, ln in enumerate(lines):
        P = ln["P"]
        if len(P) < 3: continue
        hide = np.zeros(len(P), bool); why = None
        if forms:
            own = _owner(ln, forms, R); ln["owner"] = own["id"] if own and "id" in own else None; zo = own["z"] if own else -1e9
            for f in forms:
                if f is own or f["z"] <= zo: continue
                inner = f["geom"].buffer(-0.35 * R)
                if inner.is_empty: continue
                m = shapely.contains_xy(inner, P[:, 0], P[:, 1])
                if m.any(): hide |= m; why = f.get("id", "form")
        if loops and not any(m["over"] for m in ln["members"]):
            for loop, lj in loops:
                if lj == li or not loop.is_valid: continue
                inner = loop.buffer(-0.5 * R); m = shapely.contains_xy(inner, P[:, 0], P[:, 1]) if not inner.is_empty else np.zeros(len(P), bool)
                outer = ~shapely.contains_xy(loop.buffer(0.5 * R), P[:, 0], P[:, 1])
                if m.any() and outer.any():   # the line truly crosses the loop; a line wholly inside it is interior detail, not hidden
                    hide |= m; why = f"line_{lj}"
        if not hide.any(): out.append(ln); continue
        # grow the mask so the visible runs end on the occluder, not short of it
        kept = 0
        runs = []; a = None
        for i, v in enumerate(list(~hide) + [False]):
            if v and a is None: a = i
            if not v and a is not None: runs.append((a, i)); a = None
        for a, b in runs:
            if b - a < 4: continue
            sub = dict(ln, P=P[a:b], rough=P[a:b].copy(), members=ln["members"], ends=[{"state": "T", "hidden_by": why} if a > 0 else ln["ends"][0], {"state": "T", "hidden_by": why} if b < len(P) else ln["ends"][-1]])
            out.append(sub); kept += b - a
        report.append({"line": ln.get("id"), "reason": "hidden", "by": why, "removed_units": round(float(hide.sum()), 1), "rough": [m["id"] for m in ln["members"]]})
    return out, report


# ------------------------------------------------------------------------------------------------- 5. classification
def _figure_mask(lines, R):
    """the area the drawing encloses. Open ends are bridged for this mask only (nothing visible changes): lines running off the drawing are closed along its edge, and loose ends to the nearest line."""
    Ps = [ln["P"] for ln in lines if len(ln["P"]) >= 2]
    if not Ps: return None
    allp = np.vstack(Ps); lo, hi = allp.min(0), allp.max(0); H = float(max(hi - lo)); edge = 0.03 * H; bridge = []
    frame = [[], [], [], []]
    for ln in lines:
        if len(ln["P"]) < 2 or ln.get("closed"): continue
        for k in (0, -1):
            p = ln["P"][k]; sides = [abs(p[0] - lo[0]), abs(hi[0] - p[0]), abs(p[1] - lo[1]), abs(hi[1] - p[1])]
            on_frame = [i for i, d in enumerate(sides) if d <= edge]
            for i in on_frame: frame[i].append(p)
            if on_frame: continue
            if ln["ends"][k]["state"] == "free":
                pt = Point(p); best = None
                for other in lines:
                    if other is ln or len(other["P"]) < 2: continue
                    ol = _ls(other["P"]); d = ol.distance(pt)
                    if d <= 0.14 * H and (best is None or d < best[0]): best = (d, ol)
                if best:
                    q = best[1].interpolate(best[1].project(pt)); bridge.append(LineString([tuple(p), (q.x, q.y)]))
    for i, pts in enumerate(frame):
        if len(pts) < 2: continue
        o = sorted(pts, key=lambda q: q[1] if i < 2 else q[0])
        bridge.append(LineString([tuple(q) for q in o]))
    g = unary_union([_ls(P).buffer(R * 0.6) for P in Ps] + [b.buffer(R * 0.6) for b in bridge])
    g = g.buffer(R * 1.2).buffer(-R * 1.2)
    polys = [g] if g.geom_type == "Polygon" else [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
    return unary_union([Polygon(p.exterior) for p in polys]) if polys else None


def _on_outside(ln, M, R):
    P = ln["P"]; N = _normal(P); d = R * 1.4
    a = P + N * d; b = P - N * d
    return (~shapely.contains_xy(M, a[:, 0], a[:, 1])) | (~shapely.contains_xy(M, b[:, 0], b[:, 1]))


def classify(lines, H, R, forms=None):
    """class per line with the reason written down. Rule order is the priority."""
    M = _figure_mask(lines, R)
    for i, ln in enumerate(lines):
        P = ln["P"]; L = float(_arc(P)[-1]); out = _on_outside(ln, M, R) if M is not None else np.zeros(len(P), bool); frac = float(np.mean(out))
        ln["outside"] = out
        hint_len = {}
        for m in ln["members"]:
            if m.get("hint"): hint_len[m["hint"]] = hint_len.get(m["hint"], 0.0) + m["L"]
        total_len = sum(m["L"] for m in ln["members"]) or 1.0
        hint = next((h for h, v in sorted(hint_len.items(), key=lambda x: -x[1]) if v >= 0.5 * total_len), None)   # a hint applies only when most of the line's rough strokes carry it
        joined = sum(1 for e in ln["ends"] if e["state"] in ("T", "corner", "closed")); free = sum(1 for e in ln["ends"] if e["state"] == "free")
        chord = float(np.hypot(*(P[-1] - P[0]))); straight = chord / (L or 1); turn = float(np.abs(np.diff(np.unwrap(np.arctan2(*np.gradient(P, axis=0).T[::-1]))))[::2].sum())
        ow = ln.get("owner"); boundary_owner = bool(ow) and forms
        cls, why = None, ""
        if hint: cls, why = hint, "hint on the rough stroke"
        elif frac >= SILHOUETTE_FRACTION: cls, why = "silhouette", f"{frac:.0%} of the line faces the outside of the figure (rule: >= 60%)"
        elif L < DETAIL_LEN * H or (ln.get("closed") and L < 0.25 * H): cls, why = "decorative", f"short or a small closed mark ({L:.0f}u; detail is under {DETAIL_LEN * H:.0f}u)"
        elif ln["stems"] >= 1 and (joined >= 1 or L > 0.2 * H): cls, why = "overlap", f"{ln['stems']} line(s) stop against it: it sits in front"
        elif boundary_owner and joined >= 1: cls, why = "overlap", f"runs along form {ow}'s edge inside the figure"
        elif joined == 2: cls, why = "structural", "both ends joined inside the figure: a plane or structure line"
        elif free >= 1 and straight > 0.97 and L > 0.12 * H: cls, why = "structural", "long and straight with a free end"
        elif free >= 1: cls, why = "fold", f"free-ended interior line (curved, straightness {straight:.2f})"
        else: cls, why = "decorative", "unclassified interior line"
        ln["class"] = cls; ln["why"] = why; ln["length"] = L; ln["joined"] = joined; ln["free"] = free; ln["sil_frac"] = round(frac, 2)
    return lines


# ------------------------------------------------------------------------------------------------- 6. selective interiors and omissions
def select_interiors(lines, focal, H, budget=INTERIOR_BUDGET):
    """when interior ink exceeds the budget, the least informative interior lines go: decoration first, far from focus first, loose ends before joined lines"""
    sil = sum(l["length"] for l in lines if l["class"] == "silhouette"); ints = [l for l in lines if l["class"] != "silhouette"]
    have = sum(l["length"] for l in ints); limit = budget * sil if sil > 0 else have; dropped = []
    ints = [l for l in ints if l["class"] in ("fold", "decorative") and not l.get("closed") and (focal is None or float(np.hypot(*(l["P"][len(l["P"]) // 2] - focal))) > 0.3 * H)]
    # structure and overlaps are never dropped by budget (they make a prop read), nor is anything near the focal point (the face stays)
    if have <= limit: return lines, dropped
    def score(l):
        base = {"overlap": 3.0, "structural": 2.2, "fold": 1.4, "decorative": 0.8}.get(l["class"], 1.0) + 0.6 * l["joined"] + 0.4 * min(1.0, l["length"] / (0.2 * H))
        if focal is not None:
            mid = l["P"][len(l["P"]) // 2]; base += 1.2 * math.exp(-(float(np.hypot(*(mid - focal))) / (0.3 * H)) ** 2)
        return base
    keep = list(lines)
    for l in sorted(ints, key=score):
        if have <= limit: break
        if any(m["keep"] and m.get("hint") for m in l["members"]): continue
        keep = [x for x in keep if x is not l]; have -= l["length"]; dropped.append({"line": l.get("id"), "reason": f"selective interior (over ink budget, score {score(l):.2f})", "class": l["class"], "rough": [m["id"] for m in l["members"]]})
    return keep, dropped


def plan_omissions(lines, light, H, R, enable=True):
    """deliberate lost edges: on the lit side, on flat runs away from every junction. Each is listed with its reason."""
    gaps = []
    if not enable: return gaps
    budget = OMIT_MAX * sum(l["length"] for l in lines if l["class"] == "silhouette"); used = 0.0
    for li, l in enumerate(lines):
        if l["class"] != "silhouette" or l.get("closed") or len(l["P"]) < 40: continue
        P = l["P"]; s = _arc(P); N = _normal(P); outside = _on_outside(l, _figure_mask(lines, R), R) if len(lines) else np.zeros(len(P), bool)
        M = _figure_mask(lines, R)
        nout = N.copy(); a = P + N * R * 1.4
        flip = shapely.contains_xy(M, a[:, 0], a[:, 1]); nout[flip] *= -1
        facing = nout @ light
        d = np.gradient(P, axis=0); th = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); kap = np.abs(np.gradient(th, s))
        ok = (facing > 0.55) & (_smooth1(kap, 7) < 0.02) & (s > 0.12 * s[-1]) & (s < 0.88 * s[-1])
        run, a0, best = 0, None, None
        for i, f in enumerate(list(ok) + [False]):
            if f and a0 is None: a0 = i
            if not f and a0 is not None:
                if best is None or s[i - 1] - s[a0] > best[2]: best = (a0, i - 1, s[i - 1] - s[a0])
                a0 = None
        if best is None or best[2] < 0.08 * H: continue
        length = min(best[2] * 0.6, 0.07 * H)
        if used + length > budget: continue
        mid = (s[best[0]] + s[best[1]]) / 2
        gaps.append({"line": li, "s0": mid - length / 2, "s1": mid + length / 2, "facing": round(float(facing[best[0]:best[1]].mean()), 2), "reason": "lost edge: lit, flat silhouette span, far from any junction"})
        used += length
    return gaps


# ------------------------------------------------------------------------------------------------- 7. knots, weight, ends
def fit_knots(P, tol=0.55, corner_deg=48.0, max_gap=30.0, min_gap=8.0, closed=False):
    """dense consensus -> a few knots whose spline stays within tol. Corners are real knots with broken tangents; curvature extrema are kept so the swing of the line survives."""
    P = np.asarray(P, float); s = _arc(P); L = s[-1]; n = len(P)
    d = np.diff(P, axis=0); th = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); w = 3
    turn = np.zeros(n)
    for i in range(w, n - w): turn[i] = abs(th[min(i + w - 1, len(th) - 1)] - th[max(i - w, 0)])
    corners = [i for i in range(w + 1, n - w - 1) if turn[i] > math.radians(corner_deg) and turn[i] == turn[max(0, i - 4):i + 5].max()]
    keep = {0, n - 1, *corners}
    kap = np.abs(np.gradient(th, s[1:])); kap = _smooth1(kap, 9)
    for i in range(4, len(kap) - 4):   # curvature extrema: only real bends, never closer than min_gap, so the rough's wobble does not become facets
        if kap[i] > 0.09 and kap[i] == kap[max(0, i - 10):i + 11].max() and all(abs(s[i + 1] - s[j]) >= min_gap for j in keep):
            keep.add(i + 1)
    def spline(ids):
        K = [{"id": f"k{j}", "p": P[i].tolist(), **({"corner": True} if i in corners else {})} for j, i in enumerate(ids)]
        Tin, Tout = GS._tangents(K, closed); return K, np.vstack([sp[0] for sp in GS._span_points(K, Tin, Tout, 0.75)])
    ids = sorted(keep); G = 0
    while G < 40:
        G += 1; K, Q = spline(ids); dist, _ = cKDTree(Q).query(P); i = int(np.argmax(dist))
        if dist[i] <= tol: break
        if i in ids: break
        ids = sorted(set(ids) | {i})
    gaps_ok = False
    while not gaps_ok:
        gaps_ok = True
        for a, b in zip(ids[:-1], ids[1:]):
            if s[b] - s[a] > max_gap:
                mid = int(np.searchsorted(s, (s[a] + s[b]) / 2))
                if mid not in ids and a < mid < b: ids = sorted(set(ids) | {mid}); gaps_ok = False; break
    K, _ = spline(ids)
    return K, ids


def _facing(P, outside, light, M, R):
    """+1 lit, -1 away. Interior lines take the normal that faces away from the figure centre of mass of their lit side, so only the sign of the light matters."""
    N = _normal(P)
    if outside.any():
        a = P + N * R * 1.4; N = N.copy(); flip = shapely.contains_xy(M, a[:, 0], a[:, 1]); N[flip] *= -1
    return N @ light


def weigh(l, H, base, light, M, R, forms, focal, materials, z):
    """-> (knots with w set, weight in units, factor list by knot index) for one line, width explained by class, depth, contact, light, material and focus"""
    K, ids = fit_knots(l["P"], closed=bool(l.get("closed")))
    P = l["P"]; s = _arc(P); L = s[-1]; f_cls = RATIO.get(l["class"], 0.7)
    mat = (materials or {}).get(str(l.get("owner"))) or next((m["material"] for m in l["members"] if m.get("material")), None)
    f_mat = MATERIAL.get(mat, 1.0) if mat else 1.0
    f_depth = float(np.interp(z, [0.0, 1.0], [1.0, DEPTH_FAR]))
    weight = base * f_cls * f_mat * f_depth; expl = []
    facing = _facing(P, l.get("outside", np.zeros(len(P), bool)), light, M, R); facing = _smooth1(facing, 15)
    near = CONTACT_LEN * H
    ends = l["ends"]; contacts = [(s[0], ends[0]), (s[-1], ends[-1])]
    for j, (i, k) in enumerate(zip(ids, K)):
        lit = 1.0 - LIGHT_SWING * float(facing[i]); c = 1.0
        for at, e in contacts:
            if e["state"] in ("T", "corner"):
                c = max(c, 1.0 + CONTACT_GAIN * (1.0 - min(1.0, abs(s[i] - at) / near)) ** 1.5)
        f = 1.0
        if focal is not None: f = 1.0 + 0.12 * (2.0 * math.exp(-(float(np.hypot(*(P[i] - focal))) / (0.3 * H)) ** 2) - 1.0)   # estimated: +-12% near vs far from the focus
        k["w"] = round(lit * c * f, 3); expl.append({"knot": k["id"], "class": f_cls, "material": f_mat, "depth": round(f_depth, 3), "light": round(lit, 3), "contact": round(c, 3), "focus": round(f, 3)})
    return K, weight, expl


def _choose_ends(lines, H, seed):
    """free-end shapes by rule, hitting the measured taper share: fast, flat ends taper first; ends on a curl stay blunt; lit fold and structural ends may fade; lost-edge ends break"""
    free = []
    for li, l in enumerate(lines):
        for ei, k in enumerate((0, -1)):
            e = l["ends"][k]; P = l["P"]
            if e["state"] != "free" or len(P) < 6: continue
            seg = P[:12] if k == 0 else P[-12:]; ds = np.diff(seg, axis=0); th = np.unwrap(np.arctan2(ds[:, 1], ds[:, 0])); flat = 1.0 - min(1.0, float(np.abs(np.diff(th)).sum()) / 1.2)
            free.append((flat, li, ei, l))
    n = len(free); take = int(round(TAPER_SHARE * n))
    order = sorted(free, key=lambda f: (-f[0], zlib.crc32(f"{f[1]}:{f[2]}:{seed}".encode())))
    for rank, (flat, li, ei, l) in enumerate(order):
        cls = l["class"]; kind = "taper" if rank < take else "blunt"
        if kind == "blunt" and cls in ("fold", "structural") and flat > 0.3: kind = "hairline"
        l.setdefault("end_kinds", {})[ei] = kind
    for l in lines:
        kinds = l.setdefault("end_kinds", {})
        for ei, k in enumerate((0, -1)):
            st = l["ends"][k]["state"]
            if st == "T": kinds[ei] = "tuck"
            elif st == "corner": kinds[ei] = "blunt"
            elif st == "closed": kinds[ei] = "none"
            elif ei not in kinds: kinds[ei] = "taper"
    return lines


def _taper_len(cls, H):
    """lines.json taper_len_permille_H medians: silhouette 16.5, interior 19.9, detail 7.35 (x H / 1000)"""
    return {"silhouette": 16.5, "overlap": 18.0, "structural": 19.9, "fold": 19.9, "decorative": 7.35}.get(cls, 12.0) * H / 1000.0


def build_marks(lines, H, base, light, M, R, forms, focal, materials, depths, colors, gaps, seed):
    marks = []
    by_line = {}
    for g in gaps: by_line.setdefault(g["line"], []).append(g)
    for li, l in enumerate(lines):
        z = float((depths or {}).get(l.get("owner"), (depths or {}).get(l.get("id"), 0.0)))
        K, weight, expl = weigh(l, H, base, light, M, R, forms, focal, materials, z)
        peak = float(np.interp(GS._h01(seed, "peak", l["id"]), *GS.PEAK_QUANTILES)); K = [dict(k) for k in K]; n_k = len(K) - 1
        for i, k in enumerate(K):   # the swell of one pull of the pen, placed where the book's peak position data puts it (frozen on the knots so an edit does not slide it)
            k["w"] = round(float(k["w"]) * (0.78 + 0.44 * math.exp(-(((i / (n_k or 1)) - peak) / 0.35) ** 2)), 3)
        kinds = l["end_kinds"]; tl = _taper_len(l["class"], H); col = None
        if colors:
            mat = next((m.get("material") for m in l["members"] if m.get("material")), None)
            col = colors.get(l["class"]) or colors.get(str(l.get("owner"))) or (colors.get(mat) if mat else None) or colors.get("*")
        spec = {"knots": K, "closed": bool(l.get("closed")), "family": "contour", "weight": round(weight, 3), "start": kinds[0], "end": kinds[1], "taper": [tl, tl], "irregular": {"silhouette": 0.2, "overlap": 0.22, "structural": 0.16, "fold": 0.26, "decorative": 0.18}[l["class"]],
                "accel": 0.25, "decel": 0.25, "seed": seed + zlib.crc32(str(l["id"]).encode()) % 100000}
        meta = {"id": l["id"], "class": l["class"], "why": l["why"], "rough": sorted({m["id"] for m in l["members"]}), "ends": [e["state"] for e in l["ends"]], "line_owner": l.get("owner"), "weight_factors": expl, "color": col}
        if li in by_line:   # a lost edge splits the line; the broken ends are the omission
            P = l["P"]; s = _arc(P); parts = []
            g = by_line[li][0]
            ids = [int(np.argmin(np.hypot(*(P - np.asarray(k["p"], float)).T))) for k in K]
            a = [k for k, i in zip(K, ids) if s[i] <= g["s0"]]; b = [k for k, i in zip(K, ids) if s[i] >= g["s1"]]
            def edge_knot(pos):
                i = int(np.searchsorted(s, pos)); i = min(i, len(P) - 1); return {"p": P[i].tolist(), "w": K[int(np.argmin(np.abs(np.asarray(ids) - i)))]["w"]}
            if len(a) >= 2 and len(b) >= 2:
                a2 = a + [dict(edge_knot(g["s0"]), id=f"{l['id']}_g0")]; b2 = [dict(edge_knot(g["s1"]), id=f"{l['id']}_g1")] + b
                tp = max(0.04 * H, 6.0)
                parts = [dict(spec, id=f"{l['id']}_a", knots=a2, end="broken", taper=[spec["taper"][0], tp], clean=dict(meta, omission=g["reason"], id=f"{l['id']}_a")),
                         dict(spec, id=f"{l['id']}_b", knots=b2, start="broken", taper=[tp, spec["taper"][1]], clean=dict(meta, omission=g["reason"], id=f"{l['id']}_b"))]
            if parts:
                marks += parts; continue
        marks.append(dict(spec, id=l["id"], clean=meta))
    return marks


# ------------------------------------------------------------------------------------------------- 8. compare with the rough
def lost_character(lines, marks):
    """per-line gesture comparison with the rough consensus, and width variety. Reports what was lost; a high score does not mean the line is good."""
    by_id = {m["clean"]["id"]: m for m in marks}; rows = []; bad = 0
    for l in lines:
        parts = [by_id[k] for k in (l["id"], l["id"] + "_a", l["id"] + "_b") if k in by_id]
        if not parts: continue
        syn = [GS.synth_mark({k: v for k, v in m.items() if k != "clean"}) for m in parts]
        sm = syn[0] if len(syn) == 1 else {"points": sum((s["points"] for s in syn), []), "widths": sum((s["widths"] for s in syn), [])}
        c = np.asarray(sm["points"], float)
        ref = l["rough"]
        cmp = GS.gesture_compare(ref, c) if len(ref) >= 2 and len(c) >= 2 else {"sim": 0.0}
        W = np.asarray(sm["widths"], float); mid = W[len(W) // 8: -len(W) // 8] if len(W) > 16 else W
        cv = float(np.std(mid) / (np.mean(mid) or 1))
        short = l["length"] < 8
        flag = [] if short else ([f"gesture {cmp['sim']:.2f} under {LOST_SIM}"] if cmp["sim"] < LOST_SIM else []) + (["uniform width (cv %.3f)" % cv] if cv < 0.06 else [])
        bad += bool(flag); rows.append({"line": l["id"], "class": l["class"], "gesture": cmp, "width_cv": round(cv, 3), "flags": flag})
    measured = [r for r in rows if r["line"] and not (r["class"] == "decorative")]
    frac = bad / max(1, len(rows))
    return {"lines": rows, "bad": bad, "of": len(rows), "lost_fraction": round(frac, 3), "lost": frac > 0.25, "mean_gesture": round(float(np.mean([r["gesture"]["sim"] for r in measured])) if measured else 0.0, 3)}


def inspect_output(marks, scale, size=None):
    """draw the marks at OUTPUT size (4x supersampled, box down) and read what survives per class: lines that would vanish or thicken into mud at the size they are seen"""
    from PIL import Image, ImageDraw
    sms = [(m, GS.synth_mark({k: v for k, v in m.items() if k != "clean"})) for m in marks]
    pts = np.vstack([np.asarray(s["points"], float) for _, s in sms]) if sms else np.zeros((1, 2))
    lo = pts.min(0) - 5; hi = pts.max(0) + 5
    W, H = size or (max(8, int(math.ceil((hi[0] - lo[0]) * scale))), max(8, int(math.ceil((hi[1] - lo[1]) * scale))))
    SS = 4; im = Image.new("L", (W * SS, H * SS), 0); dr = ImageDraw.Draw(im); pp = scale * SS
    samples = {}; px_w = {}
    for m, s in sms:
        P = (np.asarray(s["points"], float) - lo) * pp; WW = np.asarray(s["widths"], float) * pp; O = np.asarray(s["opacity"], float); on = np.asarray(s["on"], bool)
        v = int(round(255 * float(np.mean(O))))
        for i in range(len(P) - 1):
            if not on[i] or not on[i + 1]: continue
            d = P[i + 1] - P[i]; n = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1)
            a, b = WW[i] / 2, WW[i + 1] / 2
            dr.polygon([tuple(P[i] + n * a), tuple(P[i + 1] + n * b), tuple(P[i + 1] - n * b), tuple(P[i] - n * a)], fill=v)
            dr.ellipse([P[i][0] - a, P[i][1] - a, P[i][0] + a, P[i][1] + a], fill=v)
        cls = m["clean"]["class"]; samples.setdefault(cls, []).append(P[on] / SS); px_w.setdefault(cls, []).append(WW[on] / SS)
    arr = np.asarray(im.resize((W, H), Image.BOX), float) / 255.0
    problems = []; per = {}
    for cls, S in samples.items():
        S = np.vstack(S); w = np.concatenate(px_w[cls]); ix = np.clip(S.astype(int), [0, 0], [W - 1, H - 1])
        cov = arr[ix[:, 1], ix[:, 0]]; per[cls] = {"coverage_mean": round(float(cov.mean()), 3), "px_width_median": round(float(np.median(w)), 2), "px_width_p10": round(float(np.percentile(w, 10)), 2), "share_under_floor": round(float(np.mean(w < FLOOR_PX)), 3)}
        if per[cls]["share_under_floor"] > 0.25 and cls in ("silhouette", "overlap"):
            problems.append({"code": "INK_THIN_AT_SIZE", "class": cls, "detail": f"{per[cls]['share_under_floor']:.0%} of the {cls} line is under {FLOOR_PX}px at this size", "fix": "thicken the weight, or plan a larger output"})
        if per[cls]["coverage_mean"] < 0.35 and cls in ("silhouette", "overlap"):
            problems.append({"code": "INK_VANISHES_AT_SIZE", "class": cls, "detail": f"{cls} coverage {per[cls]['coverage_mean']:.2f} at this size", "fix": "raise the weight or drop tiny interior lines"})
    return {"size": [W, H], "scale": scale, "by_class": per, "problems": problems}


# ------------------------------------------------------------------------------------------------- the pipeline
def clean(rough, H=None, light=(-0.6, -0.8), forms=None, focal=None, radius=None, join_dist=None, materials=None, depths=None, colors=None, weight=None, omissions=True, seed=0,
          interior_budget=INTERIOR_BUDGET, output_scale=None):
    """rough = [{"id", "points", "widths"?, "hint"?: class, "role"?: "guide", "over"?: bool, "material"?: str, "keep"?: bool}] -> report with marks. See the module doc."""
    pts = np.vstack([np.asarray(r["points"], float) for r in rough]) if rough else np.zeros((1, 2))
    H = float(H or max(pts.max(0) - pts.min(0)) or 100.0); dust = 0.015 * H
    S = _prepare(rough, H, dust)
    R = float(radius or _auto_radius(S, H)); J = float(join_dist or max(0.8 * R, 0.012 * H))
    light_v = np.asarray(light, float); light_v = light_v / (np.hypot(*light_v) or 1)
    focal_v = None if focal is None else np.asarray(focal, float)
    groups = bundle(S, R); lines = []
    for g in groups: lines += consensus(g, R)
    lines = _merge_aligned(lines, J * 1.2)
    lines = join(lines, J)
    for i, l in enumerate(lines): l["id"] = f"line_{i:03d}"
    lines, dup = remove_duplicates(lines, R)
    lines, hid = remove_hidden(lines, forms, R)
    for i, l in enumerate(lines):
        if len(l["P"]) < 3: l["P"] = _resample(l["P"], 0.5)
        l["P"] = GS.stabilize_gesture(l["P"], 0.55)   # the consensus still carries the rough's wobble; Taubin removes it and keeps the swing (gesture_compare below checks that claim)
        l["id"] = f"line_{i:03d}"
    lines = [l for l in lines if float(_arc(l["P"])[-1]) >= max(2.0, 0.008 * H)]
    for l in lines:   # a hidden cut ends on the form's outline, which may be a nearby drawn line: seat the end on it so no stub shows
        for k in (0, -1):
            if l["ends"][k].get("hidden_by") is None: continue
            pt = Point(l["P"][k]); best = None
            for o in lines:
                if o is l: continue
                d = _ls(o["P"]).distance(pt)
                if d <= 2.2 * R and (best is None or d < best[0]): best = (d, o)
            if best: q = _ls(best[1]["P"]).interpolate(_ls(best[1]["P"]).project(pt)); _set_end(l, k, (q.x, q.y))
    lines = classify(lines, H, R, forms)
    lines, sel = select_interiors(lines, focal_v, H, interior_budget)
    M = _figure_mask(lines, R)
    gaps = plan_omissions(lines, light_v, H, R, omissions)
    lines = _choose_ends(lines, H, seed)
    base = float(weight or BASE_WEIGHT * H)
    marks = build_marks(lines, H, base, light_v, M, R, forms, focal_v, materials, depths, colors, gaps, seed)
    lost = lost_character(lines, marks)
    used = {m for l in lines for m in (x["id"] for x in l["members"])}
    corr = {s["id"]: next((l["id"] for l in lines if s["id"] in {m["id"] for m in l["members"]}), None) for s in S}
    dropped = dup + hid + sel
    for s in S:
        if not s["keep"]: dropped.append({"rough": [s["id"]], "reason": "construction" if rough[s["i"]].get("role") else "dust (shorter than 1.5% of the drawing)"})
    issues = []
    if lost["lost"]: issues.append({"code": "LOST_CHARACTER", "detail": f"{lost['bad']} of {lost['of']} lines lost their gesture or width variety", "fix": "lower the smoothing, keep more knots"})
    res = {"H": round(H, 1), "radius": round(R, 2), "join": round(J, 2), "base_weight": round(base, 3), "marks": marks, "lines": [m["clean"] for m in marks], "correspondence": corr, "rough_used": len(used), "dropped": dropped, "omissions": [dict(g, line=lines[g["line"]]["id"]) for g in gaps], "lost": lost, "issues": issues,
           "refs": [{"id": l["id"], "rough": l["rough"], "class": l["class"], "length": l["length"]} for l in lines]}   # what lost_character compares against, so a later edit of the marks can be re-scored
    if output_scale: res["inspect"] = inspect_output(marks, float(output_scale)); res["issues"] += res["inspect"]["problems"]
    return res


def correspondence_table(res):
    """clean line -> rough strokes; the reverse map is res["correspondence"]"""
    return {m["clean"]["id"]: m["clean"]["rough"] for m in res["marks"]}
