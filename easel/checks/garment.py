"""Garment and torso checks for full figures (Phase 8): generalises PORTRAIT_TORSO_EXPOSED and PORTRAIT_NECKLINE_STERNUM from the portrait recipe to any rigged figure wearing a `garment` op.
Everything reads the CURRENT items, so an edit that breaks a relationship is caught, and compares them with the construction recorded on the garment's base item (its "garment" contract).

 GARMENT_TORSO_EXPOSED    bare skin inside the region the garment is built to cover (portrait thresholds: over 4% = report, over 40% = FAIL; plus a hole-size FAIL)
 GARMENT_NECKLINE_STERNUM the neckline dip sits off the torso centre line (portrait tolerance .07 heads)
 GARMENT_CLOSURE_ALIGN    closure marks or ornaments moved off the centre line / off their construction positions
 GARMENT_SLEEVE_DETACHED  a sleeve that no longer meets the bodice or the shoulder
 GARMENT_SHADE_ESCAPE     shading outside the panel it shades
 GARMENT_CONTRADICTION    hem above the neckline, or similar: the construction contradicts itself
 GARMENT_STALE            the garment was fitted to a different pose than the current figure (geometry edited without update)
 GARMENT_EASE_WOVEN       woven cloth tighter than the body allows
 GARMENT_LAYER_CLASH      two garments occupy the same surface without declaring which is over the other
 CHEST_DETACHED           a chest form displaced off the rib cage (SPEC 16: forms attached to the rib cage)
 CHEST_CIRCULAR_OUTLINE   a closed near-circular line drawn over the chest (the arbitrary circle outlines this phase exists to remove)
Checks cannot say a garment is beautiful; they catch mechanical errors."""
import math
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union, nearest_points

EXPOSED_WARN_FRAC, EXPOSED_FAIL_FRAC = .04, .4        # portrait.check thresholds, kept for continuity
EXPOSED_HOLE_FAIL = .06                               # hu^2: a single bare patch of this area is a visible hole (estimated: about the size of a button-placket gap at reading size)
EXPOSED_HOLE_WARN = .018                              # hu^2 (estimated)
STERNUM_TOL = .07                                     # heads, portrait's PORTRAIT_NECKLINE_STERNUM tolerance
ALIGN_TOL = .1                                        # hu (estimated: about the width of a placket)
SLEEVE_GAP = .15                                      # hu (estimated)
SHADE_LEAK = .05                                      # share outside the owner (the portrait check's limit)
CIRCLE_TOL = .08                                      # residual of a circle fit relative to the radius (estimated: a real form line has much larger residual)


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _items(st):
    out = {}
    for L in st.layers:
        for it in L.items:
            out[it["id"]] = it
    return out


def _g(it):
    import scene as SC
    return SC.item_geom(it) if it is not None else None


def _skin_item(st, items, fig):
    F = (getattr(st, "figures", {}) or {}).get(fig) or {}
    base = F.get("body_id") or fig
    return items.get(f"{base}_torso"), base


def check(st, ctx):
    items = _items(st); gdata = [(it, it["garment"]) for it in items.values() if it.get("garment") and "figure" in it["garment"]]
    if not gdata: return [], {}
    import figure as FG
    probs = []; stats = {}
    by_fig = {}
    for it, d in gdata: by_fig.setdefault(d["figure"], []).append((it, d))
    for fig, lst in by_fig.items():
        cover_all = []
        for it, d in lst:
            for nm, t in d["tubes"].items():
                g = _g(items.get(t["item"])) if t.get("item") else None
                if g is not None: cover_all.append(g)
        for it, d in lst:
            where = d["id"]; hu = d["hu"]; rep = {}
            must = d.get("must"); band = d.get("band")
            skin_it, base = _skin_item(st, items, fig); skin = _g(skin_it)
            near = [_g(items.get(f"{base}_{p}")) for p in d.get("nearer_torso") or []]
            covered = unary_union([g for g in cover_all + near if g is not None]).buffer(.4) if cover_all or any(near) else None
            if must is not None and not must.is_empty:
                target = must
                if skin is not None:
                    target = skin.intersection(must.union(band) if band is not None else must)
                if target.area > 1:
                    bare = target.difference(covered) if covered is not None else target
                    frac = bare.area / max(1e-6, must.area); rep["torso_bare"] = round(frac, 4)
                    gs = [bare] if bare.geom_type == "Polygon" else [q for q in getattr(bare, "geoms", []) if q.geom_type == "Polygon"]
                    largest = max(gs, key=lambda q: q.area) if gs else None
                    biggest = largest.area / (hu * hu) if largest is not None else 0.0
                    rep["largest_bare_hu2"] = round(biggest, 4)
                    if frac > EXPOSED_FAIL_FRAC or biggest >= EXPOSED_HOLE_FAIL:
                        at = [round(c, 1) for c in largest.centroid.coords[0]] if largest is not None else None
                        probs.append(P("GARMENT_TORSO_EXPOSED", where, f"{frac * 100:.0f}% of the covered torso is bare (largest patch {biggest:.2f} hu^2)", "the cloth no longer covers its body surface: re-run the garment op (update) or restore the panel", "FAIL", at=at))
                    elif frac > EXPOSED_WARN_FRAC or biggest >= EXPOSED_HOLE_WARN:
                        probs.append(P("GARMENT_TORSO_EXPOSED", where, f"{frac * 100:.0f}% of the covered torso is bare", "check the neckline, armholes and hem for gaps", "WARN"))
            # the neckline dip against the centre line
            nl = items.get(f"{where}_neckline")
            if nl is not None and nl.get("centre") and d.get("sternum") and d.get("dip"):
                # the drawn neckline must still pass through the constructed dip, which lies on the centre line by construction (arms can break the edge into several runs: any run may hold it)
                dpt = Point(d["dip"]); runs = [LineString(np.asarray(r, float)) for r in nl["centre"] if len(r) >= 2]
                nearest = min(runs, key=lambda q: q.distance(dpt)) if runs else None
                dist = nearest.distance(dpt) / hu if nearest is not None else 0.0
                dip = np.array(nearest.interpolate(nearest.project(dpt)).coords[0]) if nearest is not None else np.array(d["dip"])
                rep["dip_off_sternum_h"] = round(dist, 3)
                if dist - float(d.get("dip_gap0", 0.0)) > STERNUM_TOL:
                    probs.append(P("GARMENT_NECKLINE_STERNUM", where, f"the neckline dip sits {dist:.2f} heads off the torso centre line", "the neckline is defined on the surface: update the garment op instead of moving the edge", at=[round(float(dip[0]), 1), round(float(dip[1]), 1)]))
            # closures and ornaments on their construction positions and the centre line
            cl = items.get(f"{where}_closure")
            if cl is not None and d.get("marks"):
                g = _g(cl)
                if g is not None and not g.is_empty:
                    gap = max(g.distance(Point(m)) for m in d["marks"]) / hu; rep["closure_offset"] = round(gap, 3)   # every constructed mark must still have its stamped shape on it
                    if gap > ALIGN_TOL:
                        now = np.array(g.centroid.coords[0])
                        probs.append(P("GARMENT_CLOSURE_ALIGN", where, f"a closure mark moved {gap:.2f} hu from its construction position", "closures are placed on the centre line: update the garment op", "FAIL", at=[round(c, 1) for c in now.tolist()]))
                if d.get("sternum") and (d["spec"].get("closure") or {}).get("at", "cf") == "cf":
                    stern = LineString(d["sternum"])
                    off = max(stern.distance(Point(m)) for m in d["marks"]) / hu
                    rep["closure_off_sternum"] = round(off, 3)
                    if off > ALIGN_TOL * 1.4:
                        probs.append(P("GARMENT_CLOSURE_ALIGN", where, f"closure marks lie {off:.2f} hu off the torso centre line", "keep the closure on the centre line"))
            # sleeves meet the bodice and the shoulder
            base_item = items.get(d["tubes"].get("torso", {}).get("item")) if d["tubes"].get("torso", {}).get("item") else None
            base_g = _g(base_item)
            for nm, a in (d.get("attach") or {}).items():
                sg = _g(items.get(a.get("item")))
                if sg is None: continue
                sh = Point(a["shoulder"]); gap = max(sg.distance(sh), sg.distance(base_g) if base_g is not None else 0.0) / hu
                rep[f"{nm}_gap"] = round(gap, 3)
                if gap - float(a.get("gap0", 0.0)) > SLEEVE_GAP:
                    probs.append(P("GARMENT_SLEEVE_DETACHED", f"{where}:{nm}", f"the sleeve sits {gap:.2f} hu from the armhole", "sleeves attach to the shoulder: update the garment op", "FAIL"))
            # shading stays on its panel
            for sid, owner in (d.get("owners") or {}).items():
                sh = _g(items.get(sid)); ow = _g(items.get(owner))
                if sh is None or ow is None or sh.is_empty: continue
                out = sh.difference(ow.buffer(.5)).area / max(1e-6, sh.area)
                if out > SHADE_LEAK:
                    probs.append(P("GARMENT_SHADE_ESCAPE", sid, f"{out * 100:.0f}% of this shading sits outside {owner}", "clip it to the panel (update the garment op)", "FAIL", at=[round(c, 1) for c in sh.centroid.coords[0]]))
            # contradictions and staleness
            if d.get("u_top_front") is not None and d.get("u_hem") is not None and d["u_hem"] >= d["u_top_front"]:
                probs.append(P("GARMENT_CONTRADICTION", where, "the hem sits above the neckline", "lower the hem or raise the neckline", "FAIL"))
            F = (getattr(st, "figures", {}) or {}).get(fig)
            if F is not None and d.get("pose") is not None:
                import json as _j
                import zlib as _z; key = _z.crc32(_j.dumps({k: [round(float(x), 3) for x in v] for k, v in sorted(F["joints"].items())}, sort_keys=True).encode())      # the same stable key handlers/garment.py stores
                if key != d["pose"]:
                    probs.append(P("GARMENT_STALE", where, "the figure's pose changed after this garment was built", "update the figure op: the garment re-fits itself, so nothing else needs redrawing"))
            sp = d.get("spec") or {}
            if float(sp.get("ease", 1)) < .018 and float(sp.get("stretch", 0)) < .2 and sp.get("fit") not in ("corset", "armor"):
                probs.append(P("GARMENT_EASE_WOVEN", where, f"ease {sp.get('ease')} hu on woven cloth: it cannot be put on or move", "raise the ease to at least .02, or use a stretch fabric"))
            for c in d.get("chest") or []:
                if not c.get("attached", True):
                    probs.append(P("CHEST_DETACHED", where, f"the {c['side']} chest form is not attached to the rib cage", "reduce gravity/support displacement or build the chest from the rig"))
            for k, v in rep.items(): stats[f"{where}_{k}"] = v
        # layer clashes: two garments on the same surface with no declared order
        for i, (it1, d1) in enumerate(lst):
            for it2, d2 in lst[i + 1:]:
                if (d1["spec"].get("over") and d2["id"] in (d1["spec"].get("over") or [])) or (d2["spec"].get("over") and d1["id"] in (d2["spec"].get("over") or [])): continue
                g1 = _g(items.get(d1["tubes"].get("torso", {}).get("item"))); g2 = _g(items.get(d2["tubes"].get("torso", {}).get("item")))
                if g1 is None or g2 is None: continue
                ov = g1.intersection(g2).area / max(1e-6, min(g1.area, g2.area))
                if ov > .6:
                    probs.append(P("GARMENT_LAYER_CLASH", f"{d1['id']}/{d2['id']}", f"{ov * 100:.0f}% of these garments occupy the same surface and neither is declared over the other", 'add "over": ["inner_id"] to the outer garment'))
    # the arbitrary-circle check, for every figure that has a chest form or a torso entity
    figs = getattr(st, "figures", {}) or {}
    for name, F in figs.items():
        rig = (F.get("meta") or {}).get("rig")
        if not rig or not F.get("body_id"): continue
        tor = items.get(f"{F['body_id']}_torso")
        tg = _g(tor)
        if tg is None: continue
        roi = tg.buffer(2).intersection(tg.envelope)
        for it in items.values():
            for r in it.get("centre") or []:
                arr = np.asarray(r, float)
                if len(arr) < 8 or not roi.contains(Point(arr.mean(axis=0))): continue
                if np.hypot(*(arr[0] - arr[-1])) > .05 * F["meta"]["hu"]: continue
                A = np.c_[2 * arr, np.ones(len(arr))]; b_ = (arr ** 2).sum(1)      # Kasa circle fit: the sample mean is biased by uneven stroke spacing
                sol, *_ = np.linalg.lstsq(A, b_, rcond=None); c = sol[:2]
                rad = np.hypot(*(arr - c).T); mean_r = float(rad.mean())
                if mean_r < .1 * F["meta"]["hu"] or mean_r > .7 * F["meta"]["hu"]: continue
                res = float(rad.std()) / mean_r
                if res < CIRCLE_TOL:
                    probs.append(P("CHEST_CIRCULAR_OUTLINE", it["id"], "a closed near-circular outline over the torso", "chest forms read through shading and fold logic, not drawn circles", "FAIL", at=[round(float(c[0]), 1), round(float(c[1]), 1)]))
    return probs, stats


CHECKS = {"garment": check}
