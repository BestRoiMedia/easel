"""Drapery checks (Phase 9): the fold structures of a `drapery` op, read from its guide item ({g}_drape_ridges) and compared with what the current figure and items say.

 DRAPE_UNSUPPORTED    a fold with no support, a support that is not where the fold starts, a pipe fold not hanging from its support, or a fold whose parent fold is gone
 DRAPE_CROSSING       two folds that cannot cross: large folds crossing each other, or a compression fold running through a tension line on the same tube
 DRAPE_SIDE           a half-lock on the convex side of a bent joint (DATA/costumes: folds sit on the concave side: 13 of 14 elbows inner; TEMPLATES FOLD_SIDE)
 DRAPE_COUNT          folds at a joint outside the measured range for its angle (fold_lines_by_theta_band, max 4)
 DRAPE_PULL_ANGLE     a pull line outside 5-30 deg of its limb axis (DATA/costumes pull_angle_vs_limb_axis_deg, min 5, max 30, n=14)
 DRAPE_PULL_PEAK      a pull line running past the form peak it stops at
 DRAPE_STALE          folds built for a different pose than the figure's
 DRAPE_HEM_FLAT       a garment hem that is a dead straight line at a level camera, where drawings bow it (the drape bow removed)
 DRAPE_HEM_THICK      hem thickness bands of inconsistent width on one garment
 DRAPE_HIERARCHY      fold ranks that do not step down in visible length (large > medium > small)
 DRAPE_FLAT_PATCH     a large cloth area with no fold mark at all, reads as a plate rather than cloth
 DRAPE_ESCAPE         drapery shadow or highlight outside its garment tube
Checks do not judge beauty; they catch mechanical errors."""
import math
import numpy as np
from shapely.geometry import LineString, Point

SUPPORT_TOL_DEG = 26.0        # theta distance from a support to the fold's end: estimated, about half a large fold's width on a skirt
SUPPORT_TOL_U = .09           # estimated, about .15 hu on a dress
PULL_ANGLE_RANGE = (4.0, 32.0)  # measured 5..30 (n=14), one degree of slack
HEM_FLAT_TOL = .03            # hu of bow over the hem's chord at a level camera (estimated: below this a hem reads ruler-straight)
FLAT_AREA = 1.6               # hu^2 without a fold mark (estimated: roughly a thigh-sized patch)
ESCAPE_TOL = .06              # share of a fold shape outside its owner


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _items(st):
    return {it["id"]: it for L in st.layers for it in L.items}


def _plans(st):
    return [it for L in st.layers for it in L.items if it.get("drape") is not None and it["id"].endswith("_drape_ridges")]


def _wrap_diff(a, b):
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _uv_line(f):
    sp = np.asarray(f["spine"], float); return LineString(sp)


def check_drapery(st, ctx):
    probs = []; stats = {"garments": 0, "folds": 0}
    items = _items(st)
    from_figure = {}
    for it in _plans(st):
        D = it["drape"]; gid = D["garment"]; figure = D["figure"]; stats["garments"] += 1; stats["folds"] += len(D["folds"])
        by_id = {f["id"]: f for f in D["folds"]}
        F = getattr(st, "figures", {}).get(figure)
        base = items.get(gid)
        if base is None: probs.append(P("DRAPE_STALE", gid, "the garment this drapery was built for is gone", "redo the drapery op", "FAIL")); continue
        if (base.get("garment") or {}).get("pose") != D.get("pose"):
            probs.append(P("DRAPE_STALE", gid, "the garment was refitted after this drapery was built", "update the figure op or garment op so the drapery re-derives", "FAIL"))
        active = [f for f in D["folds"] if f["id"] in set(D.get("active", []))]
        spines = {}
        for f in active:
            if not f.get("support") and f["family"] != "gather": probs.append(P("DRAPE_UNSUPPORTED", f["id"], f"{f['family']} fold has no support", "give it a support, or remove it", "FAIL")); continue
            sp = np.asarray(f["spine"], float)
            for s in f.get("support") or []:
                if s.get("kind") == "fold":
                    if s.get("fold") not in by_id or by_id[s["fold"]].get("off"):
                        probs.append(P("DRAPE_UNSUPPORTED", f["id"], f"parent fold {s.get('fold')} is gone", "rebuild from the parent or remove this fold", "FAIL"))
                else:
                    uv = s.get("uv")
                    if uv is None: continue
                    near = min(_wrap_diff(sp[k, 0], uv[0]) for k in (0, len(sp) // 2, len(sp) - 1))
                    du = min(abs(sp[k, 1] - uv[1]) for k in (0, len(sp) // 2, len(sp) - 1))
                    if near > SUPPORT_TOL_DEG + (float(f["width"]) * 50) and du > SUPPORT_TOL_U and f["family"] not in ("diaper", "pull", "zigzag", "gather", "inert", "spiral"):
                        probs.append(P("DRAPE_UNSUPPORTED", f["id"], f"support '{s.get('name')}' is {near:.0f} deg and {du:.2f} u from the fold", "start the fold at its support", "FAIL"))
            if f["family"] == "pipe" and f["rank"] == "large" and f.get("cause", {}).get("type") == "gravity":
                downward = sp[-1, 1] > sp[0, 1] if not f["tube"].startswith("torso") else sp[-1, 1] < sp[0, 1]     # torso u grows upward from the crotch to the neck; every other tube's u grows from its support toward its free end
                if not downward:
                    probs.append(P("DRAPE_UNSUPPORTED", f["id"], "a hanging fold does not run downward from its support", "reverse it: pipes hang from their support", "FAIL"))
            if f["family"] == "half_lock":
                c = f.get("concave")
                if c is not None:
                    th_apex = float(sp[len(sp) // 2 - 1, 0])
                    if _wrap_diff(th_apex, c[0]) > 42.0:
                        probs.append(P("DRAPE_SIDE", f["id"], f"fold apex at theta {th_apex:.0f}, concave side of the bend at {c[0]:.0f}", "move the fold to the concave side of the joint", "FAIL"))
            if f["family"] == "pull":
                a = f["cause"].get("angle_off_axis")
                if a is not None and not (PULL_ANGLE_RANGE[0] <= abs(float(a)) <= PULL_ANGLE_RANGE[1]):
                    probs.append(P("DRAPE_PULL_ANGLE", f["id"], f"pull line {abs(float(a)):.1f} deg off the limb axis", "pull lines run 5-30 deg off the axis (measured)", "WARN"))
                peak = f["cause"].get("peak")
                if peak is not None:
                    u_end = float(sp[-1, 1]); u_st = float(sp[0, 1])
                    if (peak[1] - u_st) * (u_end - u_st) > 0 and abs(u_end - u_st) > abs(peak[1] - u_st) + .03:
                        probs.append(P("DRAPE_PULL_PEAK", f["id"], "pull line runs past the form peak it should stop at", "stop it at the form's peak (book [C] p34)", "WARN"))
            spines.setdefault(f["tube"], []).append(f)
        # crossings: two large folds never cross; a compression fold through a tension line on one tube is a contradiction of causes
        ls = {}
        for tube, fs in spines.items():
            for a_i in range(len(fs)):
                fa = fs[a_i]; la = ls.setdefault(fa["id"], _uv_line(fa))
                for b_i in range(a_i + 1, len(fs)):
                    fb = fs[b_i]; lb = ls.setdefault(fb["id"], _uv_line(fb))
                    if not la.intersects(lb): continue
                    pair = {fa["family"], fb["family"]}
                    if fa["rank"] == "large" and fb["rank"] == "large" and pair <= {"pipe", "pleat", "spiral"}:
                        probs.append(P("DRAPE_CROSSING", f"{fa['id']} x {fb['id']}", "two large hanging folds cross", "folds side by side do not pass through each other; move one", "FAIL"))
                    elif "zigzag" in pair and pair & {"pull", "spiral"} and fa["rank"] != "small" and fb["rank"] != "small":
                        probs.append(P("DRAPE_CROSSING", f"{fa['id']} x {fb['id']}", "a compression fold crosses a tension line", "compression and tension cannot share this region; shorten one", "WARN"))
        # count at joints
        if F is not None:
            for j in ("el_l", "el_r", "kn_l", "kn_r"):
                ang = None
                for f in active:
                    if f["cause"].get("by") == j and f["family"] == "half_lock" and f["cause"].get("angle") is not None: ang = float(f["cause"]["angle"]); break
                if ang is None: continue
                n = sum(1 for f in active if f["cause"].get("by") == j and f["family"] == "half_lock")
                lo, hi = (1, 1) if ang >= 130 else ((1, 2) if ang >= 100 else (1, 4))
                if n < lo or n > hi or n > 4:
                    probs.append(P("DRAPE_COUNT", j, f"{n} folds at a {ang:.0f} deg joint (expected {lo}-{hi}: DATA/costumes fold_lines_by_theta_band)", "fold count follows the joint angle", "WARN"))
        # hem: the bow and the band
        if abs(float(D.get("pitch", 0))) < 1 and F is not None:
            hu = F["meta"]["hu"]
            for tube, runs in (D.get("hems") or {}).items():
                for r in runs:
                    c = np.asarray(r, float)
                    if len(c) < 3: continue
                    a, b = c[0], c[-1]; ln = np.hypot(*(b - a))
                    if ln < hu * .6: continue
                    n = np.array([-(b - a)[1], (b - a)[0]]) / ln
                    bow = float(np.abs((c - a) @ n).max())
                    if bow < HEM_FLAT_TOL * hu:
                        probs.append(P("DRAPE_HEM_FLAT", f"{gid}.{tube}", f"hem of {ln / hu:.2f} hu has a bow of {bow / hu:.3f} hu at a level camera", "garment drape bow: a level hem is drawn as a shallow ellipse", "WARN"))
        w = D.get("hem_widths") or []
        if len(w) >= 2 and (max(w) - min(w)) > .001:
            probs.append(P("DRAPE_HEM_THICK", gid, f"hem bands vary {min(w):.2f}-{max(w):.2f}", "one garment, one cloth thickness", "WARN"))
        # hierarchy
        for tube, r in (D.get("ranks") or {}).items():              # within one tube: a torso's large folds are shorter than a skirt's medium ones, and that is fine
            def med(k):
                v = sorted(r.get(k) or []); return v[len(v) // 2] if len(v) >= 2 else None
            ml, mm, ms = med("large"), med("medium"), med("small")
            if ml is not None and mm is not None and ml < mm * .7:
                probs.append(P("DRAPE_HIERARCHY", f"{gid}.{tube}", f"large folds ({ml:.2f} hu median) are shorter than medium ({mm:.2f})", "large folds carry the form: they must be the longest", "WARN"))
            if mm is not None and ms is not None and mm < ms * .7:
                probs.append(P("DRAPE_HIERARCHY", f"{gid}.{tube}", f"medium folds ({mm:.2f} hu) are shorter than small ({ms:.2f})", "keep the size steps", "WARN"))
        # patches and escapes
        if F is not None:
            hu = F["meta"]["hu"]
            for tube, area in (D.get("areas") or {}).items():
                iid = gid if tube == "torso" or f"{gid}_{tube}" not in items else f"{gid}_{tube}"
                it2 = items.get(iid); geom = (it2 or {}).get("geom")
                if geom is None or area < FLAT_AREA * hu * hu: continue
                marks = []
                for suf in ("shadow", "light"):
                    sh = items.get(f"{gid}_drape_{tube}_{suf}")
                    if sh and sh.get("pieces"):
                        g = sh["pieces"][0][0]; marks.append(g)
                        out = g.difference(geom.buffer(.5)).area
                        if g.area > 1 and out / g.area > ESCAPE_TOL:
                            probs.append(P("DRAPE_ESCAPE", sh["id"], f"{out / g.area:.0%} of the fold shape is outside its tube", "regenerate from the garment", "FAIL"))
                ls_ = (items.get(f"{gid}_drape_lines") or {}).get("centre") or []
                has_marks = bool(marks) or any(geom.contains(Point(l[len(l) // 2])) for l in ls_ if len(l) >= 2)
                if not has_marks:
                    probs.append(P("DRAPE_FLAT_PATCH", f"{gid}.{tube}", f"{area / (hu * hu):.1f} hu^2 of cloth has no fold mark", "add folds or lower the fold simplification", "WARN"))
    return probs, stats


CHECKS = {"drapery": check_drapery}
