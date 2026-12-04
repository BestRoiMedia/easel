"""colour management checks. All WARN, all only on documents with a colour model (palette_set and friends), so older drawings are unaffected.

They measure warm-cool dominance, the saturation hierarchy of the declared roles, role proportions, materials that have merged and equal-value edges.
They do not say whether the colour is beautiful. Sources are in colourmgmt.py."""
import numpy as np
from shapely.ops import unary_union
from core import raw_items, pen
import colourmgmt as CM
import harmony as HM
import render as R


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _focal_chroma(pm, st, focal):
    """rank of the chroma at the focal point among painted pixels (0..1)"""
    from skimage.color import rgb2lab
    rgb = R.flat_rgb(pm, np.array([1.0, 1.0, 1.0], np.float32)); lab = rgb2lab(np.clip(np.asarray(rgb, float), 0, 1)); C = np.hypot(lab[..., 1], lab[..., 2]); m = pm[..., 3] > 0.5
    H, W = C.shape; fx, fy = int(focal[0] * st.ppu), int(focal[1] * st.ppu); r = max(2, int(0.06 * np.hypot(H, W)))
    yy, xx = np.ogrid[:H, :W]; d = ((xx - fx) ** 2 + (yy - fy) ** 2 <= r * r) & m
    if not d.any() or not m.any(): return None
    at = float(np.percentile(C[d], 90))
    return float((C[m] < at).mean()), round(at, 1), round(float(np.median(C[m])), 1)


def _liebmann(st, table):
    """touching surfaces with different hues and equal value (master_color/rules.json liebmann p122: 'equal-brightness hues flicker and lose the border')"""
    names = [e["name"] for e in table if e["name"] != "ink"]
    surf = []
    for L in st.layers:
        if L.kind != "fill" or not L.visible: continue
        for it in raw_items(L):
            if it.get("kind") != "region" or not it.get("pieces") or it.get("geom") is None: continue
            hx = it["pieces"][0][1]; nm = next((n for n in names if st.pal.c[n]["base"] == hx), None)
            if nm is not None: surf.append((it, nm, hx))
    out = []; surf = surf[:80]
    for i in range(len(surf)):
        for j in range(i + 1, len(surf)):
            a, na, ha = surf[i]; b, nb, hb = surf[j]
            if na == nb: continue
            if not a["geom"].buffer(1.0).intersects(b["geom"]): continue
            dL = abs(CM.L_star(ha) - CM.L_star(hb)); dh = abs((CM.oklch(ha)[2] - CM.oklch(hb)[2] + 180) % 360 - 180)
            if dL < CM.LIEBMANN_DL and dh > 20: out.append((a["id"], b["id"], round(dL, 1), na, nb))
    return out[:6]


def check(st, ctx):
    M = getattr(st, "colour_model", None)
    if not M or not M.get("entries") and not M.get("illumination") and not M.get("notes"): return [], {}
    frame = ctx.get("frame"); pm = R.composite(st, frame); probs = []; S = {}
    table = CM.entry_table(st, pm); wc = CM.warm_cool(pm); S["warm_cool"] = wc
    S["roles"] = CM.roles_report(st); S["value_groups"] = CM.value_groups(pm)[0]; shares = CM.role_shares(table); S["role_shares"] = {k: round(v, 3) for k, v in shares.items()}
    for note in M.get("notes", []): probs.append(dict(note))
    if wc["chromatic_share"] > 0.4 and wc["dominance"] < CM.TEMP_MIN_DOMINANCE and min(wc["warm"], wc["cool"]) > 0.2:
        probs.append(P("COLOUR_TEMP_BALANCE", "picture", f"warm {wc['warm'] * 100:.0f}% and cool {wc['cool'] * 100:.0f}% of the coloured area: neither leads (dominance {wc['dominance']:.2f}, book ideal about 0.4, p92)", "let one temperature take about 70% and keep the other as the contrast"))
    by = {r: [e for e in table if e["role"] == r and (e["share"] or 0) > 0.005] for r in CM.ROLE_NAMES}
    def cmax(es): return max((e["C"] for e in es), default=None)
    if by["accent"] and by["main"] and cmax(by["accent"]) < cmax(by["main"]) - CM.SAT_MARGIN:
        probs.append(P("COLOUR_SAT_HIERARCHY", ", ".join(e["name"] for e in by["accent"][:3]), f"the accent's chroma ({cmax(by['accent'])}) is below the main colours' ({cmax(by['main'])}): the accent will not carry the eye (book: accent is the smallest and strongest voice)", "raise the accent or quiet the main colour"))
    if by["background"] and by["main"] and cmax(by["background"]) > cmax(by["main"]) + CM.SAT_MARGIN:
        probs.append(P("COLOUR_SAT_HIERARCHY", ", ".join(e["name"] for e in by["background"][:3]), f"the background is more saturated ({cmax(by['background'])}) than the subject's main colour ({cmax(by['main'])})", "desaturate the background; a dark ground lifts the character (rules.json contrast_saturation p90)"))
    total = sum(shares.values())
    if total > 0.2 and by["accent"] and by["main"]:
        ac = shares.get("accent", 0) / total; ba = (shares.get("main", 0) + shares.get("background", 0)) / total
        if ac > CM.ACCENT_MAX_SHARE:
            probs.append(P("COLOUR_ROLE_PROPORTION", "accent", f"accent colours cover {ac * 100:.0f}% of the palette-coloured area (book: up to about 20%, p100)", "shrink the accent or reassign a large area to the base"))
        elif ba < CM.BASE_MIN_SHARE:
            probs.append(P("COLOUR_ROLE_PROPORTION", "main", f"base colours cover only {ba * 100:.0f}% of the palette-coloured area (book's smallest base share is 50%, p100)", "give the base more area"))
    if ctx.get("focal") is not None:
        fc = _focal_chroma(pm, st, ctx["focal"])
        if fc:
            S["focal_chroma"] = {"percentile": round(fc[0], 3), "at": fc[1], "median": fc[2]}
            if fc[0] < 0.5: probs.append(P("COLOUR_SAT_HIERARCHY", "focal point", f"the focal point's chroma ({fc[1]}) ranks at only {fc[0] * 100:.0f}% of the picture: the loudest colour is elsewhere", "raise chroma at the focal point or quiet the rest", at=list(ctx["focal"])))
    mats = [e for e in table if e["material"]]
    for i in range(len(mats)):
        for j in range(i + 1, len(mats)):
            a, b = mats[i], mats[j]
            if a["material"] == b["material"] or a["role"] == "accent" or b["role"] == "accent": continue
            de = CM.lab_de(a["hex"], b["hex"])
            if de < CM.MATERIAL_DE: probs.append(P("COLOUR_MATERIALS_MERGED", f"{a['name']}/{b['name']}", f"{a['material']} and {b['material']} are only dE {de:.1f} apart: they will read as one surface", "move one; palette_edit keeps them apart automatically"))
    for a, b, dl, na, nb in _liebmann(st, table):
        probs.append(P("COLOUR_EQUAL_VALUE_EDGE", f"{a}/{b}", f"{na} and {nb} touch at equal value (dL* {dl}): the edge will flicker (book p122)", "separate them in value, or keep it only if the flicker is the intent"))
    out = (M.get("space") or {}).get("output")
    if out and out != "srgb":
        gr = CM.gamut_report(pm, out); S["gamut"] = gr
        if gr.get("out_of_gamut") and gr["out_of_gamut"] > 0.01:
            probs.append(P("COLOUR_GAMUT_EXPORT", out, f"{gr['out_of_gamut'] * 100:.1f}% of the painted area is outside the {out} gamut", "soften the most saturated colours or export to a wider profile"))
    return probs, {"colour_mgmt": S}


CHECKS = {"colour_mgmt": check}
