"""Automatic checks for easel/benchmark. Each check names what it measures and how little it knows.

A check returns {status, detail, fix, measured}. status is one of:
  PASS        measured, nothing found (not proof the drawing is right)
  WARN        heuristic found something; look at the crop
  FAIL        an engine gate found a definite construction error
  UNMEASURED  could not be measured on this document; NOT a pass

Heuristics below are capped at WARN and are calibrated on very few of our own drawings. Each case JSON states the
confidence, calibration_n and limits next to the check, and the package repeats them.
"""
import re
from fnmatch import fnmatch

import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from skimage.morphology import convex_hull_image, disk

MAX_ANALYSIS_SIDE = 900
PAL_TOL = 34.0
BG_LAYERS = r"^(bg|background|sky|scene|room|city|backdrop|paper)"


def result(status, detail="", fix="", **measured):
    return {"status": status, "detail": detail, "fix": fix, "measured": measured}


def _hex(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) for i in (0, 2, 4)]


def flatten_palette(colors):
    """{name: {shade: hex} | hex} -> {name or name.shade: hex}"""
    out = {}
    for k, v in (colors or {}).items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, str) and vv.startswith("#"): out[f"{k}.{kk}"] = vv
        elif isinstance(v, str) and v.startswith("#"):
            out[k] = v
    return out


def _perimeter(mask):
    return sum(float(np.hypot(*np.diff(c, axis=0).T).sum()) for c in measure.find_contours(mask.astype(float), .5))


class Ctx:
    """What checks read. Built from a real easel state (from_state) or directly from arrays in the selftest."""

    def __init__(self, rgb, alpha, names=(), sc=1.0, hu=None, anchors=None, figure_alpha=None, engine=None, has_figure=False,
                 has_portrait=False, marks=None, external=None):
        self.rgb = rgb; self.alpha = alpha; self.names = list(names); self.sc = float(sc); self.hu = hu
        self.anchors = anchors or {}; self.figure_alpha = alpha if figure_alpha is None else figure_alpha
        self.engine = engine; self.has_figure = has_figure; self.has_portrait = has_portrait
        self.marks = marks or {}; self.external = external
        self.index = None; self.ok = None

    @property
    def hp(self):
        h = self.marks.get("head_px") or (self.hu * self.sc if self.hu else None)
        return float(h) if h else None

    def set_palette(self, palette):
        """nearest palette entry per pixel, through a 32^3 lookup so large palettes stay cheap"""
        self.names = list(palette)
        if not self.names:
            self.index = np.zeros(self.rgb.shape[:2], int); self.ok = np.zeros(self.rgb.shape[:2], bool); return
        P = np.array([_hex(palette[k]) for k in self.names], float)
        c = (np.arange(32) << 3) + 4.0
        g = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
        idx = np.zeros(len(g), np.int32); dist = np.zeros(len(g), np.float32)
        for i in range(0, len(g), 4096):
            d = np.linalg.norm(g[i:i + 4096, None] - P[None], axis=-1)
            idx[i:i + 4096] = d.argmin(1); dist[i:i + 4096] = d.min(1)
        q = (self.rgb.astype(np.int32) >> 3)
        key = (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]
        self.index = idx[key]; self.ok = (dist[key] < PAL_TOL) & (self.alpha > .5)

    def mask(self, rx):
        ids = [i for i, k in enumerate(self.names) if re.search(rx, k)]
        if not ids or self.index is None: return np.zeros(self.alpha.shape, bool)
        return self.ok & np.isin(self.index, ids)

    def anchor(self, patterns):
        for pat in patterns:
            hits = sorted(k for k in self.anchors if fnmatch(k, pat))
            if hits: return self.anchors[hits[0]]
        return None

    @classmethod
    def from_state(cls, st, engine=None, marks=None, external=None):
        import render as R
        pm = R.composite(st); fig = R.composite(st, include=lambda L: L.export and not re.search(BG_LAYERS, L.name))
        k = min(1.0, MAX_ANALYSIS_SIDE / max(st.W, st.H))
        if k < 1:
            step = int(np.ceil(1 / k)); pm = pm[::step, ::step]; fig = fig[::step, ::step]
        a = pm[..., 3]; rgb = np.clip(pm[..., :3] / np.maximum(a[..., None], 1e-3), 0, 1) * 255
        hu = None
        figures = getattr(st, "figures", {}) or {}
        if figures: hu = float(next(iter(figures.values()))["meta"]["hu"])
        else:
            for name in ("head", "fig"):
                cr = [v for k_, v in st.anchors.items() if re.fullmatch(rf"{name}\.\w+\.crown", k_)]
                ch = [v for k_, v in st.anchors.items() if re.fullmatch(rf"{name}\.\w+\.chin", k_)]
                if cr and ch: hu = abs(ch[0][1] - cr[0][1]); break
        sc = pm.shape[1] / st.w
        c = cls(np.nan_to_num(rgb).astype(np.uint8), a, sc=sc, hu=hu, anchors=st.anchors, figure_alpha=fig[..., 3], engine=engine,
                has_figure=bool(figures), has_portrait=bool(getattr(st, "portraits", {})), marks=marks, external=external)
        pal = getattr(getattr(st, "pal", None), "c", {})
        c.set_palette(flatten_palette(pal if isinstance(pal, dict) else {}))
        return c


# ------------------------------------------------------------------------------- engine verdicts
def engine_gates(ctx, spec):
    """Every FAIL the engine's own `check` reports (generic gate used by the briefs)."""
    if ctx.engine is None: return result("UNMEASURED", "the engine check did not run", "run `easel.py check` on the document to see why")
    bad = sorted({p["code"] for p in ctx.engine if p.get("severity") == "FAIL"})
    if bad: return result("FAIL", "engine FAIL codes: " + ", ".join(bad), "fix each engine FAIL first, then rescore", codes=bad)
    return result("PASS", "no engine FAIL gates", codes=[])


def engine_codes(ctx, spec):
    """Named engine codes must be absent. A code that cannot fire on this kind of document is UNMEASURED, not PASS."""
    if ctx.engine is None: return result("UNMEASURED", "the engine check did not run", "run `easel.py check` on the document to see why")
    need = spec.get("applies_if")
    if need == "figure" and not ctx.has_figure:
        return result("UNMEASURED", "this document has no `figure` op, so these codes cannot fire", "draw on a figure, or settle this by looking at the crop")
    if need == "portrait" and not ctx.has_portrait:
        return result("UNMEASURED", "this document has no `portrait` op, so these codes cannot fire", "use the portrait op, or settle this by looking at the crop")
    hits = [p for p in ctx.engine if p.get("code") in set(spec["codes"])]
    if not hits: return result("PASS", "none of " + ", ".join(spec["codes"]), codes=[])
    sev = "FAIL" if any(p.get("severity") == "FAIL" for p in hits) else "WARN"
    first = hits[0]
    return result(sev, f"{first.get('code')}: {first.get('detail')}", first.get("fix", ""), codes=sorted({p["code"] for p in hits}))


def external_codes(ctx, spec):
    """Codes from a verdict made elsewhere (keylib artcheck on animation frames), supplied with --external."""
    if ctx.external is None:
        return result("UNMEASURED", "no --external verdict given; this check reads animation frames, which a .easel document does not hold",
                      "run `python -m keylib.cli check --lib LIB/library.json --frames FRAMES > V.json` in _tools/anim, then pass --external V.json")
    hits = [p for p in ctx.external.get("problems", []) if p.get("code") in set(spec["codes"])]
    if not hits: return result("PASS", "none of " + ", ".join(spec["codes"]) + " in the external verdict", codes=[])
    return result("WARN", f"{hits[0].get('code')}: {hits[0].get('detail')}", hits[0].get("fix", "look at the frame in question"),
                  codes=sorted({p["code"] for p in hits}), count=len(hits))


# ------------------------------------------------------------------------------- heuristics, WARN at most
def orphan_fragments(ctx, spec):
    """Pieces of the figure that float free of it (a torn sleeve, a leftover sliver)."""
    if ctx.hp is None: return result("UNMEASURED", "no head size: no figure/head anchors and no marks.head_px", "add a construct_head, or pass --marks with head_px")
    m = ndi.binary_closing(ctx.figure_alpha > .5, structure=disk(1))
    lab, n = ndi.label(m)
    if not n: return result("UNMEASURED", "nothing drawn outside the background layers", "check the layer names (background layers are excluded by name)")
    sizes = ndi.sum(m, lab, range(1, n + 1)); big = sizes.max()
    lo = float(spec.get("min_area_heads2", .002)) * ctx.hp ** 2; hi = float(spec.get("max_share_of_largest", .06)) * big
    found = []
    for i, o in enumerate(ndi.find_objects(lab)):
        if lo <= sizes[i] <= hi:
            found.append([round(o[1].start / ctx.sc, 1), round(o[0].start / ctx.sc, 1), round((o[1].stop - o[1].start) / ctx.sc, 1), round((o[0].stop - o[0].start) / ctx.sc, 1)])
    if found:
        return result("WARN", f"{len(found)} separate piece(s) float free of the main figure", "look at each box: a real prop or strand is fine, a torn piece is not", count=len(found), boxes=found[:12])
    return result("PASS", "no separate small pieces", count=0, boxes=[])


spec_hair_rx = r"hair"


def _eye_row(ctx):
    pt = ctx.anchor(["head.*.eye_c", "fig.*.head_c", "face.*.brow_c"])
    return None if pt is None else int(pt[1] * ctx.sc)


def hair_helmet(ctx, spec):
    """Flat cap of hair: smooth crown outline and few lock divisions inside it."""
    if ctx.hp is None: return result("UNMEASURED", "no head size", "add a construct_head, or pass --marks with head_px")
    raw = ctx.mask(spec.get("hair_rx", spec_hair_rx))
    y = _eye_row(ctx)
    if y is None: return result("UNMEASURED", "no head anchor to find the crown", "add a construct_head")
    if raw.sum() < .15 * ctx.hp ** 2: return result("UNMEASURED", "no palette colour named hair covers the head", "name hair colours in the palette (hair, hair.shadow...)")
    closed = ndi.binary_closing(raw, structure=disk(max(1, int(ctx.hp * .02))))
    cap = closed.copy(); cap[y:] = False
    if cap.sum() < .05 * ctx.hp ** 2: return result("UNMEASURED", "hair does not reach above the eye line", "settle this by looking at the crown crop")
    hull = convex_hull_image(cap); ph = _perimeter(hull) or 1.0
    rough = _perimeter(cap) / ph - 1
    rows = range(max(0, y - int(ctx.hp * .45)), max(1, y - int(ctx.hp * .05))); cross = []
    for r in rows:
        if cap[r].sum() < ctx.hp * .3: continue
        xs = np.where(cap[r])[0]; line = raw[r, xs[0]:xs[-1] + 1]
        cross.append(int((np.diff(line.astype(int)) != 0).sum()))
    div = float(np.mean(cross)) if cross else 0.0
    r_max = float(spec.get("rough_max", .45)); d_max = float(spec.get("divisions_max", 18))
    if rough < r_max and div < d_max:
        return result("WARN", f"crown outline is smooth (roughness {rough:.2f}) with few lock divisions ({div:.1f} per row): may read as a helmet", "look at the crown crop; break the mass into locks that overlap the outline", roughness=round(rough, 3), divisions=round(div, 2))
    return result("PASS", f"crown roughness {rough:.2f}, divisions {div:.1f}", roughness=round(rough, 3), divisions=round(div, 2))


def hair_ribbon(ctx, spec):
    """Long hair-coloured pieces too thin to be hair volume (ribbon strands, stuck-on wisps)."""
    if ctx.hp is None: return result("UNMEASURED", "no head size", "add a construct_head, or pass --marks with head_px")
    raw = ctx.mask(spec.get("hair_rx", spec_hair_rx))
    if raw.sum() < .15 * ctx.hp ** 2: return result("UNMEASURED", "no palette colour named hair covers the head", "name hair colours in the palette (hair, hair.shadow...)")
    m = ndi.binary_closing(raw, structure=disk(max(1, int(ctx.hp * .02))))
    r = max(1, int(ctx.hp * float(spec.get("thin_radius_heads", .03))))
    op = ndi.binary_opening(m, structure=disk(r)); thin = m & ~op
    lab, n = ndi.label(thin, structure=np.ones((3, 3))); long_min = float(spec.get("long_heads", .5)) * ctx.hp
    found = []
    for o in ndi.find_objects(lab):
        if max(o[0].stop - o[0].start, o[1].stop - o[1].start) >= long_min:
            found.append([round(o[1].start / ctx.sc, 1), round(o[0].start / ctx.sc, 1), round((o[1].stop - o[1].start) / ctx.sc, 1), round((o[0].stop - o[0].start) / ctx.sc, 1)])
    share = float(thin.sum() / max(1, m.sum()))
    if len(found) >= int(spec.get("count_warn", 3)):
        return result("WARN", f"{len(found)} long thin hair pieces: they may read as ribbons rather than locks", "look at the hair crop; give strands root attachment, taper and overlap, or remove them", count=len(found), boxes=found[:12], thin_share=round(share, 3))
    return result("PASS", f"{len(found)} long thin hair pieces", count=len(found), thin_share=round(share, 3))


def region_mass(ctx, spec):
    """The largest single flat-colour body or garment region, in head areas."""
    if ctx.hp is None: return result("UNMEASURED", "no head size", "add a construct_head, or pass --marks with head_px")
    ex = re.compile(spec.get("exclude_rx", r"hair|ink|line|skin|^bg|sky|background|strap|city|moon|sun|water|lake|cloud"))
    best = (0.0, None)
    for i, name in enumerate(ctx.names):
        if ex.search(name): continue
        m = ctx.ok & (ctx.index == i)
        if not m.any(): continue
        lab, n = ndi.label(m)
        if n:
            s = float(ndi.sum(m, lab, range(1, n + 1)).max()) / ctx.hp ** 2
            if s > best[0]: best = (s, name)
    limit = float(spec.get("max_heads2", 2.0))
    if best[1] is None: return result("UNMEASURED", "no palette-named body or garment colour was found", "name garment colours in the palette")
    if best[0] > limit:
        return result("WARN", f"the region coloured {best[1]} covers {best[0]:.2f} head areas (limit {limit})", "look at the body crop; break the mass with planes, folds or smaller forms", largest_heads2=round(best[0], 2), colour=best[1])
    return result("PASS", f"largest body region {best[0]:.2f} head areas ({best[1]})", largest_heads2=round(best[0], 2), colour=best[1])


def neckline_shape(ctx, spec):
    """A symmetric neckline should dip at the sternum and rise equally on both sides."""
    if ctx.marks.get("asymmetric_neckline"): return result("UNMEASURED", "marked asymmetric by design, so symmetry was not measured", "settle this by looking at the neckline crop")
    if ctx.hp is None: return result("UNMEASURED", "no head size", "add a construct_head, or pass --marks with head_px")
    g = ctx.mask(spec.get("garment_rx", r"gown|dress|bodice|^top|shirt|blouse|corset"))
    if g.sum() < .1 * ctx.hp ** 2: return result("UNMEASURED", "no palette colour names a garment over the chest", "name it (gown, dress, bodice, top), or settle this by looking")
    lab, n = ndi.label(ndi.binary_closing(g, structure=disk(2)))
    s = ndi.sum(g, lab, range(1, n + 1)); g = lab == int(np.argmax(s)) + 1
    xs = np.where(g.any(0))[0]; x0, x1 = xs[0], xs[-1]; w = x1 - x0
    pt = ctx.marks.get("points", {}).get("sternum") or ctx.anchor(["body.*.neck_pit", "fig.*.neck", "head.*.chin", "face.*.chin"])
    if pt is None: return result("UNMEASURED", "no sternum: no body/fig anchor and no marks.points.sternum", "pass --marks with points.sternum")
    sx = float(pt[0]) * ctx.sc
    span = range(int(x0 + w * .15), int(x1 - w * .15) + 1)
    top = {x: int(np.argmax(g[:, x])) for x in span if g[:, x].any()}
    if len(top) < 8: return result("UNMEASURED", "garment top edge too short to read", "settle this by looking at the neckline crop")
    dip_x = max(top, key=top.get)
    offset = abs(dip_x - sx) / ctx.hp
    def at(side):
        best = min(top, key=lambda x: abs(x - (sx + side * .35 * w)))
        return top[best]
    asym = abs(at(-1) - at(1)) / ctx.hp
    off_max = float(spec.get("dip_offset_max_heads", .15)); asym_max = float(spec.get("rise_asym_max_heads", .2))
    msg = f"neckline dip is {offset:.2f} heads from the sternum, left/right rise differs by {asym:.2f} heads"
    if offset > off_max or asym > asym_max:
        return result("WARN", msg, "look at the neckline crop: centre the dip on the sternum and match both sides, unless the design is asymmetric (--marks asymmetric_neckline)", dip_offset=round(offset, 3), rise_asym=round(asym, 3))
    return result("PASS", msg, dip_offset=round(offset, 3), rise_asym=round(asym, 3))


KINDS = {"engine_gates": engine_gates, "engine_codes": engine_codes, "external_codes": external_codes, "orphan_fragments": orphan_fragments,
         "hair_helmet": hair_helmet, "hair_ribbon": hair_ribbon, "region_mass": region_mass, "neckline_shape": neckline_shape}
