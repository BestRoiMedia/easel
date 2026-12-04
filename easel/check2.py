"""Figure, inking and horror checks (rules from _research/How-to-draw-books/NOTES_*.md; the numeric bands are OUR
calibration on our own renders + planted fixtures, see CALIBRATION below and README)."""
import math
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from core import pen
import render as R, look as LK

# SPOT_BLACKS, calibrated on our own renders (2026-11-08): black = L* < 12 (our inks sit at L* 5-9; a deliberately
# dark wall at L* 13 is 'dark', not 'black'), measured AFTER opening the mask by ~0.75 outer line widths so outline ink
# does not count (blacks are masses, not lines). Measured: lantern v2 0.0 %, ball fixture 0.0 %, Kai 5 % (1 shape),
# ghost-in-window 20 % (6 shapes). The books' print-page estimates (10-55 %) do not transfer to outlined colour game
# art; bands below bracket our accepted renders and fail the planted fixtures (flat grey horror, solid-black blob).
SPOT_BANDS = {"cute": (0.0, 0.08), "normal": (0.0, 0.15), "dramatic": (0.03, 0.28), "horror": (0.0, 0.5)}   # books: horror panels 8 +- 15% black, median 0.6% (n=112): the rule is "at least one black mass > 1%" (below)
TIP_BLUNT_RATIO = 0.55      # free end keeps > 55 % of the stroke's median width over its last 8 %
LIGHT_SIDE_MIN = 1.12       # shadow-side / lit-side silhouette width (books: >= 1.3 on the page; ours renders lighter)
HATCH_PX_FAIL, HATCH_PX_WARN = 2.0, 3.0


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def run(st, pm, subject_h_units, target_px=96, mood=None, room=None, focal=None):
    probs, stats = [], {}
    # ---------------------------------------------------------------- figures: pose + limbs
    import figure as FG
    for name, F in getattr(st, "figures", {}).items():
        pr, s = FG.pose_checks(F["joints"], F["meta"], P)
        probs += [dict(p, where=f"{name}: {p['where']}") for p in pr]; stats[f"pose_{name}"] = s
    sym = []
    for L in st.layers:
        for it in L.items:
            c = it.get("contours")
            if c and FG.limb_symmetric(c["outer"], c["inner"], c["a"], c["b"]): sym.append(it["id"])
    if sym: probs.append(P("LIMB_SYMMETRIC", ", ".join(sym[:6]), f"{len(sym)} limb(s) have mirror-image contours (capsules)",
                           "use the limb op profiles (offset muscle peaks) instead of tubes", "WARN"))
    # ---------------------------------------------------------------- line families, free tips
    exported = [L for L in st.layers if L.export and L.kind == "vector" and R.visible_on(L, None)]
    lines = []; fam = {"taper": 0, "even": 0}; blunt = []; free = 0
    for L in exported:
        for it in L.items:
            for k, c in enumerate(it.get("centre") or []):
                if it["kind"] not in ("stroke",) or it["spec"].get("ink_forms"): continue
                ws = (it.get("widths") or [[]])[k] if it.get("widths") and k < len(it["widths"]) else None
                if not ws or len(ws) < 4 or len(c) < 4: continue
                lines.append((it["id"], np.asarray(c, float), np.asarray(ws, float)))
    allgeo = [LineString(c) for _, c, _ in lines if len(c) > 1]
    for i, (iid, C, Wd) in enumerate(lines):
        med = float(np.median(Wd)) or 1e-6
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(C, axis=0).T))]); Lc = s[-1] or 1
        ends = []
        for e, sel in ((0, s <= 0.08 * Lc), (-1, s >= 0.92 * Lc)):
            joined = any(g.distance(Point(C[e])) < 1.5 for j, g in enumerate(allgeo) if j != i)
            ew = float(Wd[sel].min()) if sel.any() else float(Wd[e])
            ends.append(ew / med)
            if not joined:
                free += 1
                if ew / med > TIP_BLUNT_RATIO: blunt.append((iid, [round(float(C[e][0]), 1), round(float(C[e][1]), 1)]))
        fam["taper" if max(ends) < 0.45 else "even"] += 1
    stats["line_families"] = fam; stats["free_ends"] = free; stats["blunt_free_ends"] = len(blunt)
    n = sum(fam.values())
    if n >= 8 and max(fam.values()) / n > 0.9:
        f = max(fam, key=fam.get)
        probs.append(P("LINE_FAMILY_MONO", f"{n} strokes", f"{max(fam.values()) / n * 100:.0f}% of strokes are '{f}': monotonous "
                       "(all tapered = scrappy, all even = mechanical)", "mix families: books taper 30-45% of free ends, the rest stay even", "WARN"))
    stats["taper_share"] = round(1 - len(blunt) / free, 2) if free else None
    if free and len(blunt) / free > 0.70:   # books taper only 30-45% of free line ends (DATA/ink_fx_horror): warn below 30%
        probs.append(P("TIP_BLUNT", f"{blunt[0][0]} at {blunt[0][1]}", f"{len(blunt)} of {free} free stroke ends stay blunt (> {TIP_BLUNT_RATIO:.0%} "
                       "of the median width): blobby ends read as a worn nib", "taper free ends (pressure flick/fade, taper) or join them",
                       "WARN", at=blunt[0][1]))
    # ---------------------------------------------------------------- LINE_LIGHT_SIDE (raster): silhouette ink heavier away from the light
    pmi = R.composite(st, None, include=lambda L: L in exported)
    a = pm[..., 3] > 0.5
    if a.sum() > 200 and pmi[..., 3].sum() > 50:
        Lk = LK.lstar(R.to_straight(pmi)[..., :3]); ink = (pmi[..., 3] > 0.5) & (Lk < 30)
        from skimage.morphology import skeletonize
        band = a & ~ndi.binary_erosion(a, iterations=int(st.weights["outer"] * st.ppu * 1.6) + 2)
        sk = skeletonize(ink & band); dt = ndi.distance_transform_edt(ink)
        sm = ndi.gaussian_filter(a.astype(float), 3 * st.ppu); gy, gx = np.gradient(sm)
        ys, xs = np.nonzero(sk)
        if len(ys) > 30:
            nx, ny = -gx[ys, xs], -gy[ys, xs]; nn = np.hypot(nx, ny) + 1e-9; Ld = pen.unit(st.light)
            facing = (nx * Ld[0] + ny * Ld[1]) / nn; w = 2 * dt[ys, xs] / st.ppu
            lit, sh = w[facing > 0.35], w[facing < -0.35]
            if len(lit) > 10 and len(sh) > 10:
                ratio = float(np.median(sh) / max(np.median(lit), 1e-6)); stats["line_shadow_lit_ratio"] = round(ratio, 2)
                if ratio < LIGHT_SIDE_MIN:
                    probs.append(P("LINE_LIGHT_SIDE", "silhouette", f"silhouette line is not heavier on the shadow side (shadow/lit {ratio:.2f})",
                                   "use outline/ink_forms (heavier away from the light) or rewidth the shadow-side contour", "WARN"))
    # ---------------------------------------------------------------- HATCH_SCALE
    scale = target_px / max(subject_h_units, 1e-6)
    for L in exported:
        for it in L.items:
            g = it["spec"].get("gesture") or {}
            if it["kind"] != "stroke" or g.get("g") != "hatch": continue
            sp = g.get("spacing", 4.0); w = (it.get("widths") or [[1.0]])[0]; wmed = float(np.median(w)) if len(w) else 1.0
            if g.get("value") is not None:
                import gestures as GS
                rung = min(GS.HATCH_LADDER, key=lambda r: abs(r[0] - float(g["value"]))); sp = rung[2] * float(np.max(w) if len(w) else 1)
            px = sp * scale; stats.setdefault("hatch_px", {})[it["id"]] = round(px, 2)
            if px < HATCH_PX_FAIL:
                probs.append(P("HATCH_SCALE", it["id"], f"hatch spacing is {px:.1f} px at {target_px}px game size: it will alias into grey mush/moire",
                               "widen the spacing, lower the value, or use a flat shadow tone at this size", "FAIL"))
            elif px < HATCH_PX_WARN:
                probs.append(P("HATCH_SCALE", it["id"], f"hatch spacing {px:.1f} px at game size", "check `look squint`", "WARN"))
            if g.get("value") is not None:
                import ops as OPS
                reg = OPS.region_of(st, g["region"]); m = R.geom_mask(reg, st) > 0.5
                cov = R.svg_to_premult(R.items_svg(st, [it]), st.W, st.H, st.ppu)[..., 3]
                cv = float(cov[m].mean()) if m.any() else 0; stats.setdefault("hatch_value", {})[it["id"]] = round(cv, 3)
                if abs(cv - float(g["value"])) > 0.15:
                    probs.append(P("HATCH_SCALE", it["id"], f"hatch renders value {cv:.2f}, asked {g['value']}", "recalibrate weight/spacing", "WARN"))
    # ---------------------------------------------------------------- weapons / props / folds
    pw, sw = weapon_checks(st, pm, scale * st.ppu / st.ppu, item=None)
    probs += pw
    if sw: stats["props"] = sw
    # ---------------------------------------------------------------- SPOT_BLACKS (masses, not lines)
    solid = pm[..., 3] > 0.8
    if solid.sum() > 200:
        Lv = LK.lstar(R.flat_rgb(pm, (1, 1, 1)))
        raw = solid & (Lv < 12)
        r = int(st.weights["outer"] * st.ppu * 0.75) + 1; yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        blk = ndi.binary_opening(raw, (xx * xx + yy * yy) <= r * r)
        pct = float(blk.sum() / solid.sum())
        lab, n = ndi.label(blk); sizes = ndi.sum(blk, lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
        big = int((sizes > 0.01 * solid.sum()).sum())
        rl, rn = ndi.label(raw); rs = ndi.sum(raw, rl, index=np.arange(1, rn + 1)) if rn else np.zeros(0)
        specks = int(((rs > 0.0005 * solid.sum()) & (rs < 0.004 * solid.sum())).sum())
        ys, xs = np.nonzero(blk); sy, sx = np.nonzero(solid); Ld = pen.unit(st.light)
        side = float(((xs - sx.mean()) * Ld[0] + (ys - sy.mean()) * Ld[1] < 0).mean()) if len(xs) else 0.0
        stats["spot_blacks"] = {"black_pct": round(pct, 3), "big_shapes": big, "specks": specks, "on_shadow_side": round(side, 2)}
        if mood in SPOT_BANDS:
            lo, hi = SPOT_BANDS[mood]
            if not lo <= pct <= hi:
                probs.append(P("SPOT_BLACKS", f"mood {mood}", f"spotted black masses cover {pct * 100:.0f}% of the subject (band for {mood}: "
                               f"{lo * 100:.0f}-{hi * 100:.0f}%)", "spot_blacks on the shadow side (more) or open the darks up (less)", "WARN"))
            if mood in ("dramatic", "horror") and big == 0:
                probs.append(P("SPOT_BLACKS", "shapes", "no big black shape: flat and grey for this mood", "spot 1-6 deliberate black masses", "WARN"))
            if specks > 12:
                probs.append(P("SPOT_BLACKS", "measles", f"{specks} small black specks: spotty ('measles'), not a few deliberate masses",
                               "merge blacks into a few large shapes", "WARN"))
            if len(xs) and side < 0.6 and mood in ("dramatic", "horror") and getattr(st, "lights", None) is None:
                probs.append(P("SPOT_BLACKS", "light", f"only {side * 100:.0f}% of the black sits on the shadow side",
                               "blacks belong away from the light", "WARN"))
    # ---------------------------------------------------------------- light sources (glows/shading need a painted source)
    srcs = [it for L in st.layers for it in L.items if it["spec"].get("light_source") or it["kind"] == "glow"]
    for li in getattr(st, "lights", []):
        p = li["pos"]; near = [it for it in srcs if _dist(it, p) < 0.12 * math.hypot(st.w, st.h)]
        if not near:
            probs.append(P("HORROR_LIGHT_SOURCE" if mood == "horror" else "LIGHT_SOURCE", f"point light at {p}",
                           "a point light has no painted source near it (candle, lantern, window, glow)",
                           "paint the source there (glow / shape with light_source: true) or move the light to it",
                           "FAIL" if mood == "horror" else "WARN", at=[round(p[0], 1), round(p[1], 1)]))
    # ---------------------------------------------------------------- ghosts and anomalies
    for L in st.layers:
        for it in L.items:
            if it.get("ghost") and L.export:
                pm2 = R.composite(st, None, include=lambda X: X.export and X is not L)
                m = R.geom_mask(it["geom"], st) > 0.5
                def edges(p):
                    l = LK.lstar(R.flat_rgb(p, (1, 1, 1))); return np.hypot(*np.gradient(ndi.gaussian_filter(l, 1.0)))
                e0, e1 = edges(pm2)[m], edges(pm)[m]
                if e0.sum() > 1e-3:
                    keep = float(e1.sum() / e0.sum()); stats.setdefault("ghost_see_through", {})[it["id"]] = round(keep, 2)
                    if keep < 0.35:
                        probs.append(P("GHOST_SEE_THROUGH", it["id"], f"only {keep * 100:.0f}% of the background's edges survive inside the ghost: "
                                       "a white blob, not a ghost", "lower the ghost alpha / leave the core more transparent", "FAIL"))
    anoms = [it for L in st.layers if L.export for it in L.items if it.get("anomaly")]
    if mood == "horror" or anoms:
        stats["anomalies"] = len(anoms)
        if mood == "horror" and not 1 <= len(anoms) <= 3:
            probs.append(P("ANOMALY_COUNT", "room", f"{len(anoms)} anomalies (want 1-3: one discoverable wrong thing, not noise)",
                           "add one small wrong thing in a dark anchor, or remove extras", "WARN"))
        for it in anoms:
            v = it.get("visibility", 0.15)
            if not 0.06 <= v <= 0.3:
                probs.append(P("ANOMALY_CONTRAST", it["id"], f"anomaly value delta {v} (want 0.06-0.3: visible on a second look, not a sticker)",
                               "lower/raise visibility", "WARN"))
    if mood == "horror":
        Lall = LK.lstar(R.flat_rgb(pm, np.asarray(pen._hex(room or "#2b2433")))) / 100.0
        bright = float((Lall > 0.6).mean()); stats["value_key_bright"] = round(bright, 3)
        if bright > 0.4:
            probs.append(P("VALUE_KEY", "frame", f"{bright * 100:.0f}% of the frame is brighter than value 0.6: midday, not horror",
                           "darken the room; keep light only near the source/anomaly", "FAIL"))
        dark = float((Lall < 0.2).mean()); stats["negative_space_dark"] = round(dark, 3)
        if dark < 0.25:
            probs.append(P("NEGATIVE_SPACE", "frame", f"only {dark * 100:.0f}% of the frame is dark negative space (want >= 25%: room for "
                           "something to hide)", "let the corners and voids fall to black", "WARN"))
        dm = Lall < 0.2; lab, n = ndi.label(dm)
        if n:
            sizes = ndi.sum(dm, lab, index=np.arange(1, n + 1)); bigc = int((sizes > 0.005 * dm.size).sum())
            soft = float(((Lall > 0.2) & (Lall < 0.32)).mean() / max(dm.mean(), 1e-6))
            stats["shadow_shapes"] = {"count": bigc, "soft_ratio": round(soft, 2)}
            if not 1 <= bigc <= 8 or soft > 0.6:
                probs.append(P("SHADOW_SHAPE", "frame", f"{bigc} big shadow shapes, soft-edge ratio {soft:.2f} (want few, large, hard shadows)",
                               "merge shadows into a few hard shapes (spot_blacks, cel levels)", "WARN"))
        if getattr(st, "lights", []):
            p = st.lights[-1]["pos"]; H, W = Lall.shape; yy, xx = np.mgrid[0:H, 0:W]
            d = np.hypot(xx / st.ppu - p[0], yy / st.ppu - p[1]); near, far = Lall[d < np.percentile(d, 25)].mean(), Lall[d > np.percentile(d, 85)].mean()
            stats["value_falloff"] = [round(float(near), 3), round(float(far), 3)]
            if far > near:
                probs.append(P("VALUE_FALLOFF", "frame", f"the frame is brighter far from the light ({far:.2f}) than near it ({near:.2f})",
                               "let the value fall off away from the source (vignette, darker corners)", "WARN"))
    return probs, stats


# grip / prop thresholds (calibrated on selftest fixtures and Kai's staff + the poker prop; book values were starting points)
GRIP_DIAM = (0.22, 0.42, 0.15, 0.55)      # warn band / fail band of grip diameter in hand lengths
PROP_IOU, PROP_W_WARN, PROP_W_FAIL, EDGE_CONTRAST, MERGE_MAX = 0.8, 1.5, 1.0, 25.0, 0.25


def weapon_checks(st, pm, scale, item=None):
    probs, stats = [], {}
    for wid, W in getattr(st, "weapons", {}).items():
        if item and wid != item: continue
        a, u, n, L = (np.asarray(W["frame"][0]), np.asarray(W["frame"][1]), np.asarray(W["frame"][2]), W["frame"][3])
        grips = [p for p in W["parts"] if p["kind"] in ("grip",)] or [p for p in W["parts"] if p["kind"] in ("shaft", "haft")]
        s_ = {}
        for h in W["hands"]:
            hl = h["hand_len"]; s = float(np.dot(np.asarray(h["c"]) - a, u))
            seat = [g for g in grips if g["s0"] - 1e-6 <= s <= g["s1"] + 1e-6]
            if not seat:
                probs.append(P("GRIP_SEAT", f"{wid} hand {h['side']}", "the hand does not sit on a grip part (it holds the guard/blade)",
                               "move the grip fraction (attach.at) onto the grip", "FAIL")); continue
            g = seat[0]; dia = 2 * g["hw"] / hl; s_[f"grip_diameter_{h['side']}"] = round(dia, 3)
            lo, hi, flo, fhi = GRIP_DIAM
            if not flo <= dia <= fhi:
                probs.append(P("GRIP_DIAMETER", f"{wid} hand {h['side']}", f"grip is {dia:.2f} hand lengths thick (fingers cannot wrap; want {lo}-{hi})",
                               "keep the grip hand-sized even on an oversized weapon", "FAIL"))
            elif not lo <= dia <= hi:
                probs.append(P("GRIP_DIAMETER", f"{wid} hand {h['side']}", f"grip {dia:.2f} hand lengths thick (want {lo}-{hi})", "adjust the grip width", "WARN"))
            if g["kind"] == "grip" and (g["s1"] - g["s0"]) < 0.42 * hl * max(1, len([x for x in W["hands"] if x is not h]) + 1) * 0.5:
                probs.append(P("GRIP_LENGTH", f"{wid}", f"grip {g['s1'] - g['s0']:.1f} units is shorter than a hand width ({0.42 * hl:.1f})",
                               "lengthen the grip: one hand width per hand + a gap", "WARN"))
            if st.layer(h["front_layer"], required=False) is not None and st.index(h["front_layer"]) < st.index(W["layer"]):
                probs.append(P("GRIP_THROUGH", f"{wid} hand {h['side']}", "the handle is drawn over the fingers: the prop looks pasted on",
                               "draw order: back of the hand -> handle -> fingers and thumb", "FAIL"))
        # readability at game size
        G = W["geom"]; m = R.geom_mask(G, st) > 0.5
        if m.any():
            ys, xs = np.nonzero(m); crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            from PIL import Image
            k = scale / st.ppu
            im = Image.fromarray((crop * 255).astype(np.uint8)); sw, sh = max(1, round(crop.shape[1] * k)), max(1, round(crop.shape[0] * k))
            back = np.asarray(im.resize((sw, sh), Image.BOX).point(lambda v: 255 if v >= 100 else 0).resize(im.size, Image.NEAREST)) > 127
            iou = float((back & crop).sum() / max(1, (back | crop).sum())); s_["prop_iou"] = round(iou, 3)
            if iou < PROP_IOU:
                probs.append(P("PROP_READ", wid, f"the prop's silhouette survives the game size with IoU {iou:.2f} (< {PROP_IOU})",
                               "exaggerate width 1.3-1.8x, enlarge the guard/head, simplify", "WARN"))
            thin = min(2 * p["hw"] for p in W["parts"] if p["kind"] in ("blade", "shaft", "haft", "grip")) * scale if any(p["kind"] in ("blade", "shaft", "haft", "grip") for p in W["parts"]) else 99
            s_["prop_min_width_px"] = round(thin, 2)
            if thin < PROP_W_FAIL:
                probs.append(P("PROP_MIN_WIDTH", wid, f"thinnest shaft/blade is {thin:.2f} px at game size: it disappears", "widen it", "FAIL"))
            elif thin < PROP_W_WARN:
                probs.append(P("PROP_MIN_WIDTH", wid, f"thinnest shaft/blade {thin:.2f} px at game size", "widen it", "WARN"))
            if W.get("edge"):
                ew = W["edge_w"] * scale; bc = W.get("blade_color") or "steel"
                cont = abs(float(pen.lab(np.array(pen._hex(st.color(W["edge_color"]))))[0]) - float(pen.lab(np.array(pen._hex(st.color(bc + ".shadow"))))[0]))
                s_["edge_px"] = round(ew, 2); s_["edge_contrast"] = round(cont, 1)
                if ew < 1.0 or cont < EDGE_CONTRAST:
                    probs.append(P("EDGE_HIGHLIGHT_READ", wid, f"edge line {ew:.2f} px, contrast {cont:.0f} L*: the sharp edge will not read",
                                   "a continuous light edge line >= 1 px at game size on a darker blade", "WARN"))
            # PROP_MERGE: where the prop's outline lies over the character, the two must differ in colour
            pm_wo = without_items(st, lambda it: it["id"].startswith(wid) or it["id"].startswith("ink_" + wid) or it.get("spec", {}).get("weapon") == wid)
            ring = m & ~ndi.binary_erosion(m, iterations=2); out_ring = ndi.binary_dilation(m, iterations=3) & ~m
            _, (iy, ix) = ndi.distance_transform_edt(~ring, return_indices=True)   # each outside pixel -> the prop pixel next to it
            ys2, xs2 = np.nonzero(out_ring)
            if len(ys2):
                under = pm_wo[ys2, xs2]; mask = under[:, 3] > 0.5
                if mask.sum() > 10:
                    lab_under = pen.lab(R.to_straight(under[mask][None])[0, :, :3])
                    wpx = pm[iy[ys2, xs2][mask], ix[ys2, xs2][mask]]
                    lab_w = pen.lab(R.to_straight(wpx[None])[0, :, :3])
                    dE = np.sqrt(((lab_under - lab_w) ** 2).sum(-1)); frac = float((dE < 15).mean()) * float(mask.mean())
                    s_["prop_merge"] = round(frac, 3)
                    if frac > MERGE_MAX:
                        probs.append(P("PROP_MERGE", wid, f"{frac * 100:.0f}% of the prop's outline sits over a character colour within dE 15: it merges into the body",
                                       "give the prop the opposite value of what it overlaps, or hold it away from the body", "WARN"))
        stats[wid] = s_
    # folds: FOLD_WEIGHT, PULL_OVERSHOOT
    for L_ in st.layers:
        for it in L_.items:
            ks = it.get("fold_kinds")
            if not ks: continue
            wmax = [max(w) if len(w) else 0 for w in (it.get("widths") or [])]
            v = [w for w, k in zip(wmax, ks) if k == "v"]; pl = [w for w, k in zip(wmax, ks) if k == "pull"]
            if pl and max(pl) >= st.weights["outer"]:
                probs.append(P("FOLD_WEIGHT", it["id"], "pull lines are as heavy as the garment outline", "pull lines thinner than the outline", "WARN"))
            if v and pl and min(v) <= max(pl):
                probs.append(P("FOLD_WEIGHT", it["id"], "fold V arms are not heavier than the pull lines", "fold Vs are the heaviest wrinkle lines", "WARN"))
            for pk in it.get("pull_peaks") or []:
                d = np.asarray(pk["dir"]); over = float(np.dot(np.asarray(pk["end"]) - np.asarray(pk["peak"]), d))
                if over > 0.5:
                    probs.append(P("PULL_OVERSHOOT", it["id"], f"a pull line runs {over:.1f} units past the form peak", "end pull lines at the peak", "WARN",
                                   at=[round(v_, 1) for v_ in pk["end"]]))
    return probs, stats


def without_items(st, drop):
    """composite of the exported layers with some items removed (shallow layer copies; nothing in the doc changes)"""
    import copy as _c, uuid
    layers = []
    for L in st.layers:
        if L.items and any(drop(it) for it in L.items):
            L2 = _c.copy(L); L2.items = [it for it in L.items if not drop(it)]; L2.version = uuid.uuid4().hex; layers.append(L2)
        else: layers.append(L)
    s2 = _c.copy(st); s2.layers = layers; s2.render_cache = {}
    return R.composite(s2, None, include=lambda X: X.export)


def _dist(it, p):
    g = it.get("geom")
    if g is None and it.get("pieces"): g = unary_union([x[0] for x in it["pieces"]])
    return g.distance(Point(p)) if g is not None and not g.is_empty else 1e9
