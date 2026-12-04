"""check: pen lint (line hierarchy, near-misses, tangents, palette, Illustrator/onion compatibility) on the vector
layers + fill-leftover + composition rules on the composite (value range/grouping, focal point, silhouette
readability at the in-game size, silhouette contrast against the room) + critique vs a reference / bible palette."""
import json, os, tempfile
import numpy as np
from scipy import ndimage as ndi
from core import pen, GAMES, VECTOR_KINDS
import render as R, look as LK, export as EX

DEFAULT_ROOM = "#2b2433"   # Grimwood-ish dark room wall: props must read against it


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _run_plugins(st, stats, ctx):
    """checks/*.py (see ops.load_plugins): a plugin that will not load or that crashes is one WARN, and the rest still run"""
    import ops as OPS
    probs = []
    for key, _m, table in OPS.load_plugins("checks", "CHECKS"):
        for name, fn in table.items():
            try:
                res = fn(st, ctx)
                ps, ss = res if isinstance(res, tuple) else (res, {})
                probs += ps; stats.update(ss or {})
            except Exception as e:
                probs.append(P("CHECK_PLUGIN_ERROR", f"{key}:{name}", f"{type(e).__name__}: {e}", f"fix {key}.py; the other checks still ran"))
    probs += [P("CHECK_PLUGIN_ERROR", k, f"would not load: {err}", f"fix {k}.py; the other checks still ran") for k, err in OPS.LOAD_ERRORS.items() if k.startswith("checks/")]
    return probs


def _direction(doc):
    """this document's art direction, or None (older documents and ones without a brief keep the fixed limits)"""
    try:
        import artdirection as ADR
        return ADR.load(doc) if ADR.store(doc).exists() else None
    except Exception: return None


def direction_checks(ad, st, pm):
    """colour and line measured against the declared direction (WARN only: they say whether the picture is inside what was declared, never whether it is good)"""
    import artdirection as ADR
    probs, stats = [], {}
    a = np.asarray(R.flat_rgb(pm, np.array([1.0, 1.0, 1.0])))
    r = ADR.check_picture(ad, a)
    probs += [dict(p, source="artdirection") for p in r["problems"]]; stats["direction"] = r["stats"]
    want = ad["line"]["ratio"]; out = float(st.weights.get("outer", 0) or 0); inner = float(st.weights.get("inner", 0) or 0)
    if out > 0 and inner > 0 and want.get("outer") and want.get("interior"):
        got = out / inner; declared = float(want["outer"]) / float(want["interior"]); stats["line_outer_over_inner"] = [round(got, 2), round(declared, 2)]
        if abs(got - declared) / declared > .35:
            probs.append(P("LINE_RATIO_OFF", "weights", f"outer/inner line weight {got:.2f} is far from the direction's {declared:.2f}", "set weights from the direction (`artdirection` weights_op)"))
    return probs, stats


def run(doc, st, ref=None, bible=None, target_px=96, room=None, focal=None, ignore=(), frame=None, out_dir=None, mood=None, static=False,
        construction=False, composition=None, finished=None):
    probs = []; stats = {}
    out_dir = out_dir or doc.p("looks")
    os.makedirs(out_dir, exist_ok=True)
    # ---- 1 pen lint on the vector layers (exported, pen-compatible SVG)
    svg, notes = EX.vector_svg(st, frame, layered=False, rasters=False, skip=lambda L: L.meta.get("no_lint"))   # spot blacks are masses, not lines
    sp = os.path.join(out_dir, "check_vector.svg"); open(sp, "w").write(svg)
    import critique
    if "<path" in svg:
        lint = critique.lint(sp, list(st.pal.colors()) + __import__("colourmgmt").paint_colours(st))
        probs += [dict(p, source="pen.lint") for p in lint["problems"]]; stats["lint"] = lint["stats"]
    # ---- 2 fill leftover (unfilled regions; uncovered specks inside the line art)
    for L in st.layers:
        if L.kind != "fill" or not R.visible_on(L, frame): continue
        if L.meta.get("forms"): continue      # regions built from forms: enclosed background is negative space, not a leftover
        for it in L.items:
            if it["kind"] == "region" and not it.get("pieces") and not it.get("hole"):
                probs.append(P("FILL_LEFTOVER", f"{L.name}:{it['id']} at {it['centroid']}", f"region {it['id']} ({it['area']} sq units) is unfilled",
                               f"recolor it: {{\"op\": \"recolor\", \"layer\": \"{L.name}\", \"region\": \"{it['id']}\", \"color\": ...}}",
                               "FAIL", at=it["centroid"]))
        ink_names = L.meta.get("lineart", [])
        cover = R.composite(st, frame, include=lambda X: X.name in ink_names or X is L)[..., 3] > 0.5
        for it in L.items:   # deliberate holes are not leftovers
            if it.get("hole"): cover |= R.geom_mask(it["geom"], st) > 0.5
        holes = ndi.binary_fill_holes(cover) & ~cover
        lab, n = ndi.label(holes)
        if n:
            sizes = ndi.sum(holes, lab, index=np.arange(1, n + 1)) / st.ppu ** 2
            for i in np.argsort(-sizes)[:5]:
                if sizes[i] < 0.6: continue
                cy, cx = ndi.center_of_mass(lab == i + 1)
                probs.append(P("FILL_LEFTOVER", f"{L.name} speck at ({cx / st.ppu:.1f}, {cy / st.ppu:.1f})",
                               f"{sizes[i]:.1f} sq units inside the line art covered by neither fill nor ink",
                               "rerun flats with a larger close_gap or lower min_region, or close the line", "FAIL",
                               at=[round(cx / st.ppu, 1), round(cy / st.ppu, 1)]))
    # ---- 3 palette on raster layers that claim palette lock
    for L in st.layers:
        if L.px is None or not L.palette_locked or not L.export: continue
        use, off = LK.palette_usage(st, L.px)
        frac = off.sum() / max(1, (L.px[..., 3] > 0.5).sum())
        if frac > 0.02:
            probs.append(P("PALETTE_OFF", L.name, f"{frac * 100:.1f}% of '{L.name}' is off the locked palette",
                           f"{{\"op\": \"palette_snap\", \"layer\": \"{L.name}\"}} or set palette_locked false for painterly layers", "FAIL"))
    # ---- 4 composition on the composite
    pm = R.composite(st, frame, include=lambda L: L in EX.exported(st, frame))
    vs = LK.value_stats(pm); stats["value"] = vs
    ad = _direction(doc); flat_lim, narrow_lim = 35, 50      # no art direction: the old fixed limits, unchanged
    if ad is not None:      # the picture's own declared contrast decides what counts as flat (a fog scene is narrow on purpose): a third under the declared floor is flat, under it is narrow
        lo_ = float(ad["value"]["contrast_p5_p95"]["range"][0]); flat_lim, narrow_lim = lo_ * .66, lo_
        stats["direction_value_limits"] = [round(flat_lim, 1), round(narrow_lim, 1)]
    if vs.get("subject_px", 0) > 50:
        if vs["range"] < flat_lim:
            probs.append(P("VALUE_FLAT", "composite", f"value range p5-p95 is only {vs['range']} L*: reads flat/muddy",
                           "push the cel shadow darker (two_tone / deep) and the lights lighter; check `look value`", "FAIL"))
        elif vs["range"] < narrow_lim:
            probs.append(P("VALUE_NARROW", "composite", f"value range {vs['range']} L*", "add a darker accent or a brighter light"))
        if ad is not None:
            ps_, ss_ = direction_checks(ad, st, pm); probs += ps_; stats.update(ss_)
        stats["value_grouping_thirds"] = vs["groups_dark_mid_light"]   # kept as a stat; VALUE_MASSES (speed.py) is the check
        f, peaks = LK.focal_map(pm, st.ppu); stats["focal_peaks"] = peaks
        diag = float(np.hypot(st.w, st.h))
        if focal and peaks:
            d = float(np.hypot(peaks[0][0] - focal[0], peaks[0][1] - focal[1]))
            if d > 0.15 * diag:
                probs.append(P("FOCAL_MISPLACED", f"({peaks[0][0]}, {peaks[0][1]})", f"strongest contrast is {d:.0f} units from the intended focal point {list(focal)}",
                               "raise contrast/saturation at the focal point (rim, highlight, glow) and calm the competitor (lower its contrast)",
                               "FAIL", at=list(peaks[0][:2])))
        if len(peaks) > 1 and peaks[1][2] > 0.92 * peaks[0][2] and np.hypot(peaks[0][0] - peaks[1][0], peaks[0][1] - peaks[1][1]) > 0.25 * diag:
            probs.append(P("FOCAL_COMPETE", f"({peaks[0][0]}, {peaks[0][1]}) vs ({peaks[1][0]}, {peaks[1][1]})",
                           "two far-apart areas pull the eye equally", "pick one: soften the other's contrast", at=list(peaks[1][:2])))
        iou, _ = LK.silhouette_read(pm, target_px); stats["silhouette_iou_at_target"] = iou
        if iou is not None and iou < 0.8:
            probs.append(P("SILHOUETTE_READ", f"at {target_px}px", f"silhouette survives the game size with IoU {iou}: thin parts vanish",
                           "thicken thin parts / simplify the outline; check `look silhouette`", "FAIL"))
        elif iou is not None and iou < 0.88:
            probs.append(P("SILHOUETTE_READ", f"at {target_px}px", f"IoU {iou} at game size", "check `look squint`"))
        room = room or DEFAULT_ROOM
        m = pm[..., 3] > 0.5
        stats["full_frame_scene"] = bool(m.mean() > 0.95)
    if vs.get("subject_px", 0) > 50 and not stats.get("full_frame_scene"):   # a sprite against a room; a full scene has no silhouette
        band = m & ~ndi.binary_erosion(m, iterations=max(2, int((st.weights.get('outer', 5) + 4) * st.ppu)))   # outer line + the fill just inside it
        Lb = LK.lstar(R.flat_rgb(pm, np.asarray(pen._hex(room))))[band]
        Lroom = float(pen.lab(np.array(pen._hex(room)))[0])
        if len(Lb):
            c = float(np.percentile(np.abs(Lb - Lroom), 75)); stats["silhouette_contrast"] = round(c, 1)
            if c < 12:
                probs.append(P("SILHOUETTE_CONTRAST", f"vs room {room}", f"the outer edge differs from the room by only {c:.1f} L* (p75)",
                               "lighten the edge band (rim light) or add a light outer line (line_color) so it reads in the room", "FAIL"))
            # local: a part of the outline can vanish even when the average reads (dark cap on a dark wall).
            # solid pixels only (soft cast/contact shadows are meant to melt into the room); per edge pixel, the mean
            # contrast of the solid shape within ~(outer line + 6) units
            solid = pm[..., 3] > 0.8
            Lc = LK.lstar(R.flat_rgb(pm, np.asarray(pen._hex(room))))
            Link = float(pen.lab(np.array(pen._hex(st.color("ink"))))[0])
            # the ink line separates the shape only if the ink itself contrasts with the room (dark line on a mid wall: yes;
            # dark line on a dark wall: no, then only the fill next to it can carry the edge)
            fillpx = solid if abs(Link - Lroom) >= 25 else solid & (np.abs(Lc - Link) > 8)
            D = np.abs(Lc - Lroom) * fillpx
            sz = int((st.weights.get("outer", 5) + 6) * st.ppu * 2) | 1
            meanD = ndi.uniform_filter(D, sz) / np.maximum(ndi.uniform_filter(fillpx.astype(float), sz), 1e-3)
            meanD[ndi.uniform_filter(fillpx.astype(float), sz) < 0.05] = 0   # only ink around: genuinely vanishes
            sband = solid & ~ndi.binary_erosion(solid, iterations=2)
            weakm = sband & (meanD < 16)
            lab_w, nw = ndi.label(ndi.binary_dilation(weakm, iterations=int(3 * st.ppu)) & sband)
            weak = []
            for i in range(1, nw + 1):
                mm = lab_w == i; n = int(mm.sum())
                if n < 10 * st.ppu: continue
                cy, cx = ndi.center_of_mass(mm)
                weak.append((float(meanD[mm].mean()), cx / st.ppu, cy / st.ppu, n))
            share = sum(w[3] for w in weak) / max(1, sband.sum()); stats["silhouette_weak_share"] = round(share, 3)
            if weak:
                weak.sort(); w0 = weak[0]
                probs.append(P("SILHOUETTE_LOCAL", f"({w0[1]:.0f}, {w0[2]:.0f})" + (f" + {len(weak) - 1} more" if len(weak) > 1 else ""),
                               f"{share * 100:.0f}% of the outline sits in parts whose local contrast with the room {room} is under "
                               f"16 L*: that part of the shape vanishes in game (worst {w0[0]:.1f} L* around ({w0[1]:.0f}, {w0[2]:.0f}))",
                               "light that edge: a rim/bounce light from a real source, a lighter local colour, or a light outer line",
                               "FAIL" if share > 0.06 else "WARN", at=[round(w0[1], 1), round(w0[2], 1)],
                               parts=[{"at": [round(x, 1), round(y, 1)], "contrast": round(cc, 1)} for cc, x, y, _ in weak[:8]]))
    # ---- 4b figures, inking, horror (check2)
    import check2
    m = pm[..., 3] > 0.5
    sub_h = (np.ptp(np.nonzero(m)[0]) / st.ppu) if m.any() else st.h
    p2, s2 = check2.run(st, pm, sub_h, target_px, mood, room, focal)
    probs += p2; stats.update(s2)
    # ---- 5 reference / bible
    if ref:
        rp = ref if os.path.isabs(ref) else os.path.join(GAMES, ref)
        cr = critique.critique(sp, rp, os.path.join(out_dir, "critique_overlay.png"))
        probs += [dict(p, source="pen.critique") for p in cr.get("problems", []) if p.get("code") not in {q["code"] for q in probs}]
        stats["critique"] = {k: cr.get(k) for k in ("iou", "result", "overlay") if k in cr}
    if bible:
        bp = bible if os.path.isabs(bible) else os.path.join(GAMES, bible)
        b = json.load(open(bp)); cols = [c["hex"] if isinstance(c, dict) else c for c in b.get("palette", [])]
        bpal = pen.Palette({f"b{i}": c for i, c in enumerate(cols)}).colors()
        m = pm[..., 3] > 0.5
        if m.any() and bpal:
            lab = pen.lab(R.to_straight(pm)[..., :3][m]); C = pen.lab(np.array([pen._hex(c) for c in bpal]))
            d = np.sqrt(((lab[:, None] - C[None]) ** 2).sum(-1)).min(1); cov = float((d < 14).mean())
            stats["bible_palette_coverage"] = round(cov, 3)
            if cov < 0.75:
                probs.append(P("BIBLE_PALETTE", bp, f"only {cov * 100:.0f}% of the drawing is within dE 14 of the bible palette (+ ramps)",
                               "use {\"op\": \"palette\", \"from_bible\": ...} and recolor off regions", "FAIL"))
    # ---- 4c Harold Speed fundamentals (WARN only, speed.py)
    import speed
    ps, ss = speed.run(st, pm, room or DEFAULT_ROOM, focal, None if not static else False, bool(stats.get("full_frame_scene")), mood)
    probs += ps; stats.update(ss)
    import harmony as HM   # colour schemes + focal contrast (Art Rocket article, Lee; WARN only)
    ph, sh = HM.run(st, pm, focal, frame); probs += ph; stats.update(sh)
    import construct as CN   # the books' order (construct before ink) + the construction gate
    probs += CN.workflow_check(st); probs += CN.facing_check(st)
    try: import portrait as PT   # portrait recipe relationship checks (PORTRAIT_*)
    except Exception as e:       # a half-saved portrait.py costs its own checks, not the whole check
        probs.append(P("CHECK_SKIPPED", "portrait", f"portrait checks did not run: {type(e).__name__}: {e}", "fix portrait.py and rerun check"))
    else:
        pp_, sp_ = PT.check(st); probs += pp_; stats.update(sp_)
    probs += _run_plugins(st, stats, dict(doc=doc, pm=pm, frame=frame, target_px=target_px, room=room, focal=focal, mood=mood, out_dir=out_dir))
    if finished and getattr(st, "figures", {}):   # WARN-only raster aid on a finished render of this drawing (n=4 calibration; FACING_MISMATCH stays the gate)
        import rasterfacing as RF
        from PIL import Image as _I
        F_ = next(iter(st.figures.values())); im_ = _I.open(finished); k_ = im_.width / st.w
        pf, sf = RF.check_file(finished, F_["joints"]["pelvis"][0] * k_, F_["joints"]["pelvis"][1] * k_, F_["meta"]["hu"] * k_); probs += pf; stats["hip_arc"] = sf
    if composition:   # WARN-only composition aids
        import composition as CP
        pc, sc = CP.check(focal, st.w, st.h, [x for x in str(composition).split(",") if x]); probs += pc; stats["composition"] = sc
    if construction:
        pc, sc = CN.construction_check(st); probs += pc; stats["construction"] = sc
    ign = set(ignore or ())
    probs = [p for p in probs if p["code"] not in ign and not (set(p.get("aliases", [])) & ign)]
    if notes: stats["export_notes"] = notes
    return probs, stats
