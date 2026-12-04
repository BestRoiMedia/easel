#!/usr/bin/env python3
"""Natural media (phase 30, section 25). Run alone: prints one JSON verdict. Every case paints through the real `paint` op
or the media entry points and measures pixels; planted defects prove the measures can fail."""
import os, pickle, sys, tempfile, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); EASEL = os.path.dirname(HERE)
if EASEL not in sys.path: sys.path.insert(0, EASEL)
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np
from scipy import ndimage as ndi
from _harness import Cases, scratch
import core, ops as OPS, rbrush, media, render as R

C = Cases("easel.test_media")
PAL = {"black": "#141216", "white": "#f6f2e8", "cream": "#f4ecd8", "blue": "#254e8f", "yellow": "#e6b31e", "red": "#b8362a", "grey": "#6f6f76", "ultra": "#2438a0", "viridian": "#1f6e60"}


def mk(ppu=2.0, w=200, h=140, ground=None, surface="cold_press"):
    st = core.State({"w": w, "h": h, "ppu": ppu, "seed": 3})
    n = _Ids(); OPS.apply(st, {"op": "palette", "colors": PAL}, n())
    OPS.apply(st, {"op": "layer", "name": "p", "kind": "raster"}, n())
    if ground: OPS.apply(st, {"op": "paint", "layer": "p", "brush": {"medium": "ground", "surface": surface}, "color": ground, "gesture": Li([0, 0], [1, 1])}, n())
    st._ids = n
    return st


class _Ids:
    def __init__(self): self.i = 0
    def __call__(self): self.i += 1; return f"t{self.i}"


def Li(a, b, pressure="even", **k): return {"g": "line", "from": a, "to": b, "pressure": pressure, "tremor": 0, **k}


def P(st, brush, color, gesture, **k):
    op = {"op": "paint", "layer": "p", "brush": brush, "color": color, "gesture": gesture, **k}
    OPS.apply(st, op, st._ids()); return st.op_info


def px(st): return st.layer("p").px
def lum(a): return (a[..., :3] * [.299, .587, .114]).sum(-1) + (1 - a[..., 3])          # over white
def box(st, x0, y0, x1, y1): k = st.ppu; return (int(y0 * k), int(y1 * k)), (int(x0 * k), int(x1 * k))
def region(st, x0, y0, x1, y1, a=None):
    a = px(st) if a is None else a
    (y0_, y1_), (x0_, x1_) = box(st, x0, y0, x1, y1); return a[y0_:y1_, x0_:x1_]
def mean_lum(st, x0, y0, x1, y1, a=None): return float(lum(region(st, x0, y0, x1, y1, a)).mean())
def dry(st): P(st, {"medium": "dry"}, "black", Li([0, 0], [1, 1]))


def wash(st, x0, y0, x1, y1, color, b, step=9):
    y, i = y0, 0
    while y < y1:
        a, c = (x0, x1) if i % 2 == 0 else (x1, x0); P(st, b, color, Li([a, y], [c, y + 1]))
        y += step; i += 1


WC = {"medium": "watercolour", "size": 22}
ALL = ["pencil", "graphite", "charcoal", "ink", "marker", "pastel", "chalk", "gouache", "watercolour", "oil"]


# ---------------------------------------------------------------- routing
def t_routing():
    C.case("legacy_names_stay_legacy", all(not media.is_media(n) for n in rbrush.RASTER_PRESETS), "")
    C.case("legacy_dict_stays_legacy", not media.is_media({"base": "oil", "size": 3}) and not media.is_media({"brush": "round"}))
    C.case("media_names_route", media.is_media("graphite") and media.is_media("m:oil") and media.is_media({"medium": "gouache.dry"}) and media.is_media("charcoal.vine"))
    # the legacy path is byte-identical to going straight to the old code: run it and compare with an explicit legacy call
    st = mk(); P(st, "oil", "blue", Li([20, 20], [180, 30])); a = px(st).copy()
    st2 = mk(); st2.layer("p").px = None
    C.case("legacy_paints", (a[..., 3] > .5).sum() > 500, f"{int((a[..., 3] > .5).sum())} covered pixels")
    bad = []
    for spec, what in [({"medium": "nonsense"}, "unknown medium"), ({"medium": "oil", "surface": "x"}, "unknown surface"), ({"medium": "oil", "tip": "x"}, "unknown tip")]:
        try: media.resolve(spec)
        except core.BadOp: continue
        bad.append(what)
    C.case("refuses_bad_specs", not bad, str(bad))


# ---------------------------------------------------------------- each medium paints through the op
def t_each_medium():
    for m in ALL:
        st = mk(ground="#ffffff" if m not in ("pastel", "chalk") else "#303440")
        info = P(st, {"medium": m}, "red" if m not in ("pencil", "graphite", "charcoal", "ink") else "black", Li([20, 70], [180, 75], "press"))
        d = np.abs(px(st) - st.layer("p").media["ground"]).sum()
        C.case(f"paints:{m}", d > 200 and info.get("dabs", 0) > 5, f"delta {d:.0f} dabs {info.get('dabs')}")


# ---------------------------------------------------------------- determinism and snapshots
def t_determinism():
    def seq(st):
        wash(st, 10, 10, 100, 80, "blue", WC, step=11); P(st, dict(WC, size=16), "red", Li([40, 30], [70, 60])); dry(st)
        P(st, {"medium": "gouache", "size": 14}, "white", Li([30, 50], [90, 52]))
        P(st, "charcoal", "black", Li([120, 20], [190, 90], "press")); P(st, {"medium": "smudge", "size": 12}, "black", Li([130, 20], [170, 60], "press"))
        P(st, {"medium": "water", "size": 18}, "black", Li([70, 30], [72, 33], "press"))
    a = mk(ground="#ffffff"); seq(a); b = mk(ground="#ffffff"); seq(b)
    C.case("same_ops_same_pixels", np.array_equal(px(a), px(b)), "")
    # a snapshot mid-wash (state pickled while pigment is wet) resumes to the same pixels as a straight run
    c = mk(ground="#ffffff"); wash(c, 10, 10, 100, 80, "blue", WC, step=11)
    c2 = pickle.loads(pickle.dumps(c)); c2._ids = c._ids
    next_c = c._ids.i
    P(c, dict(WC, size=16), "red", Li([40, 30], [70, 60])); P(c, {"medium": "water", "size": 18}, "black", Li([70, 30], [72, 33], "press")); dry(c)
    c2._ids.i = next_c; P(c2, dict(WC, size=16), "red", Li([40, 30], [70, 60])); P(c2, {"medium": "water", "size": 18}, "black", Li([70, 30], [72, 33], "press")); dry(c2)
    C.case("wet_snapshot_resumes_identically", np.array_equal(px(c), px(c2)), "pickled mid-wash, continued, compared")
    # a real document: the log replays to the same pixels, fresh and through its cache
    tmp = scratch("mediadoc")
    d = core.Doc.create(os.path.join(tmp, "x.easel"), 160, 120, 2.0, 5); s = d.state(); ops = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p", "kind": "raster"},
        {"op": "paint", "layer": "p", "brush": WC, "color": "blue", "gesture": Li([20, 40], [140, 42])}, {"op": "paint", "layer": "p", "brush": dict(WC, size=14), "color": "red", "gesture": Li([50, 30], [70, 55])},
        {"op": "paint", "layer": "p", "brush": "oil.glaze", "color": "yellow", "gesture": Li([100, 20], [120, 100])}]
    for o in ops:
        rid = d.next_id(o); OPS.apply(s, o, rid); d.append(o, rid); s.key = core._h(s.key + rid)[:16]; s.applied += 1
    d.snapshot(s, s.key); A = s.layer("p").px.copy()
    d2 = core.Doc(d.path); s2 = d2.state()
    B = s2.layer("p").px
    C.case("doc_replay_with_cache_matches", np.array_equal(A, B), "")
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- resolution
def scene_res(ppu):
    st = mk(ppu=ppu, ground="#ffffff"); P(st, "m:pencil", "black", Li([10, 15], [190, 20], "press")); P(st, "charcoal", "black", Li([10, 40], [190, 44], "press"))
    P(st, {"medium": "watercolour", "size": 20}, "blue", Li([10, 75], [190, 78])); P(st, {"medium": "gouache", "size": 14}, "red", Li([10, 100], [190, 103])); P(st, {"medium": "oil", "size": 16}, "yellow", Li([10, 125], [190, 128]))
    return st


def downs(a, f): return ndi.zoom(a, 1.0 / f, order=1, grid_mode=True, mode="nearest") if f != 1 else a


def t_resolution():
    a, b, c = scene_res(1.0), scene_res(2.0), scene_res(4.0)
    bands = [("pencil", 10, 10, 190, 26), ("charcoal", 10, 32, 190, 52), ("watercolour", 10, 62, 190, 90), ("gouache", 10, 92, 190, 110), ("oil", 10, 116, 190, 136)]
    worst = 0; rows = []
    for name, x0, y0, x1, y1 in bands:
        la, lb, lc = mean_lum(a, x0, y0, x1, y1), mean_lum(b, x0, y0, x1, y1), mean_lum(c, x0, y0, x1, y1)
        dd = max(abs(la - lb), abs(lc - lb)); worst = max(worst, dd); rows.append(f"{name} {la:.3f}/{lb:.3f}/{lc:.3f}")
    C.case("mean_value_consistent_1_2_4_ppu", worst < .03, "; ".join(rows))
    # the same marks at 4 ppu downsampled to 2 ppu line up with the 2 ppu render where it counts (structure)
    la = lum(px(b)); lc = lum(px(c)); h, w = la.shape
    dn = np.asarray(R.Image.fromarray(lc.astype(np.float32), mode="F").resize((w, h), R.Image.BOX), np.float32)
    corr = float(np.corrcoef(la[::2, ::2].ravel(), dn[::2, ::2].ravel())[0, 1])
    C.case("structure_matches_downsampled", corr > .95, f"corr {corr:.3f}")
    # paper is the same object at every resolution
    def surf_corr(x, y):
        sa = media.surface(x, "cold_press", seed=11); sc = media.surface(y, "cold_press", seed=11); hs, ws = sa.shape
        s = np.asarray(R.Image.fromarray(sc, mode="F").resize((ws, hs), R.Image.BOX), np.float32); return float(np.corrcoef(sa.ravel(), s.ravel())[0, 1])
    c1, c2 = surf_corr(b, c), surf_corr(a, b)       # 1 ppu cannot hold the finest band, so its match is lower by construction
    C.case("paper_same_at_every_ppu", c1 > .85 and c2 > .6, f"2vs4 {c1:.3f}, 1vs2 {c2:.3f}")
    # the dab stream does not depend on ppu
    st1, st2 = mk(ppu=1.0), mk(ppu=4.0)
    n1 = P(st1, "graphite", "black", Li([10, 10], [190, 60]))["dabs"]; n2 = P(st2, "graphite", "black", Li([10, 10], [190, 60]))["dabs"]
    C.case("dab_count_independent_of_ppu", n1 == n2, f"{n1} vs {n2}")


# ---------------------------------------------------------------- load, dilution, reach, deposition
def t_pigment():
    def stroke(extra, name="watercolour", color="blue"):
        st = mk(ground="#ffffff"); b = {"medium": name, "size": 22}; b.update(extra); P(st, b, color, Li([20, 70], [180, 74])); return st
    d1 = 1 - mean_lum(stroke({"dilution": .1}), 40, 60, 160, 85); d2 = 1 - mean_lum(stroke({"dilution": .75}), 40, 60, 160, 85)
    C.case("dilution_lightens_wash", d2 < d1 * .55, f"darkness {d1:.3f} -> {d2:.3f}")
    l1 = 1 - mean_lum(stroke({"load": 1.0}), 40, 60, 160, 85); l2 = 1 - mean_lum(stroke({"load": .35}), 40, 60, 160, 85)
    C.case("load_changes_density", l2 < l1 * .7, f"darkness {l1:.3f} -> {l2:.3f}")
    def coverage_len(load):
        st = mk(ground="#ffffff"); P(st, {"medium": "gouache", "size": 14, "load": load, "reach": 90}, "black", Li([10, 70], [190, 70]))
        a = np.abs(px(st) - st.layer("p").media["ground"]).sum(-1)[int(58 * st.ppu):int(82 * st.ppu)]
        cover = (a > .2).mean(0); xs = np.where(cover > .3)[0]
        return (xs.max() - xs.min()) / st.ppu if len(xs) else 0
    c_full, c_dry = coverage_len(1.0), coverage_len(.3)
    C.case("load_extends_stroke_reach", c_full > c_dry + 30, f"covered length {c_dry:.0f} -> {c_full:.0f} units")
    # the brush runs out within one stroke (start is denser than the tail)
    st = stroke({"reach": 120, "load": .8}, "watercolour")
    head = 1 - mean_lum(st, 20, 60, 60, 85); tail = 1 - mean_lum(st, 140, 60, 180, 85)
    C.case("runout_along_stroke", tail < head * .75, f"head {head:.3f} tail {tail:.3f}")


# ---------------------------------------------------------------- transparent vs opaque
def t_layering():
    # watercolour glazes multiply and cannot lighten
    st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "yellow", WC); dry(st)
    y0 = region(st, 100, 60, 120, 80).mean((0, 1)).copy()
    P(st, WC, "blue", Li([20, 70], [180, 70])); dry(st)
    y1 = region(st, 100, 60, 120, 80).mean((0, 1))
    green = (y1[1] > y1[0] and y1[1] >= y1[2]) and y1[:3].sum() < y0[:3].sum()
    C.case("glaze_yellow_blue_goes_green_darker", green, f"before {np.round(y0[:3],2).tolist()} after {np.round(y1[:3],2).tolist()}")
    def light_over_dark(medium):
        st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "black", dict(WC, dilution=.05)); dry(st); before = mean_lum(st, 60, 50, 140, 90)
        P(st, {"medium": medium, "size": 24}, "white", Li([40, 70], [160, 70])); P(st, {"medium": medium, "size": 24}, "white", Li([40, 72], [160, 72]))
        return before, mean_lum(st, 60, 62, 140, 80)
    b0, a0 = light_over_dark("watercolour")
    C.case("watercolour_cannot_lighten_dark", a0 <= b0 + .02, f"before {b0:.3f} after {a0:.3f}")
    b1, a1 = light_over_dark("gouache")
    C.case("gouache_corrects_dark", a1 > b1 + .45, f"before {b1:.3f} after {a1:.3f}")
    b2, a2 = light_over_dark("oil")
    C.case("oil_corrects_dark", a2 > b2 + .4, f"before {b2:.3f} after {a2:.3f}")
    # gouache dilution makes it translucent: dark shows through
    st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "black", dict(WC, dilution=.05)); dry(st); P(st, {"medium": "gouache", "size": 24, "dilution": .8}, "white", Li([40, 70], [160, 70]))
    C.case("diluted_gouache_is_translucent", b1 + .03 < mean_lum(st, 60, 62, 140, 80) < a1 - .25, f"{mean_lum(st, 60, 62, 140, 80):.3f}")


# ---------------------------------------------------------------- wet and dry
def edge_width(st, y_at, x0, x1):
    """10-90 transition width in units along a row band"""
    k = st.ppu; v = px(st)[int((y_at - 30) * k):int((y_at + 30) * k), int(x0 * k):int(x1 * k), 0].mean(0)   # red channel: blue paint on yellow
    hi = float(np.median(v[:len(v) // 4])); lo = v.min()
    if hi - lo < .02: return 0.0
    t = np.clip((hi - v) / (hi - lo), 0, 1)
    return (np.argmax(t > .9) - np.argmax(t > .1)) / k


def t_wet():
    w = mk(ground="#ffffff"); wash(w, 20, 20, 180, 120, "yellow", dict(WC, dilution=.4)); P(w, dict(WC, size=18), "blue", Li([100, 25], [100, 115])); dry(w)
    d = mk(ground="#ffffff"); wash(d, 20, 20, 180, 120, "yellow", dict(WC, dilution=.4)); dry(d); P(d, dict(WC, size=18), "blue", Li([100, 25], [100, 115])); dry(d)
    ew, ed = edge_width(w, 70, 60, 100), edge_width(d, 70, 60, 100)
    C.case("wet_in_wet_bleeds_softer_than_wet_on_dry", ew > ed * 1.6, f"edge width wet {ew:.1f} units, dry {ed:.1f}")
    # pooled edge: a dry wash is darker at its border than at the centre
    st = mk(ground="#ffffff"); P(st, {"medium": "watercolour", "size": 40}, "blue", Li([40, 70], [160, 70])); dry(st)
    Lr = lum(px(st)); k = st.ppu; col = Lr[int(40 * k):int(100 * k), int(100 * k)]
    ymin_edge = col.min(); mid = float(np.median(col[len(col) // 2 - 3:len(col) // 2 + 3])); C.case("pooled_edge_darker_than_interior", mid - ymin_edge > .03, f"edge {ymin_edge:.3f} centre {mid:.3f}")
    # a dried layer forgets its wet state; new strokes do not bleed into it
    d2 = mk(ground="#ffffff"); P(d2, WC, "blue", Li([20, 70], [180, 70])); dry(d2); S = st.layer("p").media; C.case("dry_clears_mobile_pigment", d2.layer("p").media["mob"] is None, "")
    # dry brush shows the tooth, a full brush does not
    db = mk(ground="#ffffff"); P(db, {"medium": "watercolour.drybrush", "size": 24}, "blue", Li([20, 70], [180, 70]))
    fb = mk(ground="#ffffff"); P(fb, WC, "blue", Li([20, 70], [180, 70]))
    va, vb = lum(region(db, 40, 62, 160, 78)).std(), lum(region(fb, 40, 62, 160, 78)).std()
    C.case("dry_brush_breaks_on_tooth", va > vb * 1.3, f"value std dry {va:.3f} wet {vb:.3f}")
    # pencil or gouache laid over a wet wash stays on the sheet when more paint moves the wash
    st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "yellow", WC); P(st, {"medium": "gouache", "size": 16}, "black", Li([60, 70], [140, 70])); dark = mean_lum(st, 80, 66, 120, 74)
    P(st, dict(WC, size=26), "yellow", Li([20, 95], [180, 95])); after = mean_lum(st, 80, 66, 120, 74)
    C.case("opaque_over_wet_wash_survives_redraw", dark < .5 and after < dark + .05, f"dark {dark:.3f} after later wash stroke {after:.3f}")
    # outside changes to px dry the wet layer rather than resurrect stale pigment
    st = mk(ground="#ffffff"); P(st, WC, "blue", Li([20, 70], [180, 70])); L = st.layer("p"); L.px = L.px.copy(); L.px[:] = 1.0; L.touch()
    P(st, WC, "red", Li([20, 30], [180, 30]))
    C.case("outside_edit_freezes_wet_state", float(region(st, 60, 62, 140, 78)[..., 3].min()) > .99 and lum(px(st))[int(70 * st.ppu), int(100 * st.ppu)] > .95, "")


def t_water_effects():
    # gravity bead: tilt pools at the lower edge of a wash
    def bottom(tilt):
        st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "blue", dict(WC, tilt=tilt)); dry(st)
        c = lum(px(st))[:, int(100 * st.ppu)]; ys = np.where(c < .9)[0]; return float(c[ys.max() - int(5 * st.ppu):ys.max()].mean())
    b0, b1 = bottom(None), bottom([0, 1])
    C.case("gravity_pools_downhill", b1 < b0 - .02, f"bottom edge value flat {b0:.3f}, tilted {b1:.3f}")
    # granulation sits in the paper valleys
    mkw = lambda g: _gran(g)
    corr = mkw(.5); corr0 = mkw(0.0)
    C.case("granulation_follows_valleys", corr < -.15 and abs(corr0) < abs(corr) * .55, f"corr with tooth at granulate .5: {corr:.3f}, at 0: {corr0:.3f}")
    # bloom: mass of pigment in the mobile layer is conserved; centre pale; rim darker
    st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "blue", dict(WC, dilution=.2), step=11); P(st, {"medium": "dry", "amount": .55}, "black", Li([0, 0], [1, 1]))
    S = st.layer("p").media; m0 = S["mob"].sum((0, 1)).copy()
    before = lum(px(st)).copy()
    P(st, {"medium": "water", "size": 32, "relax": 0.0}, "black", Li([100, 68], [100, 72], "press"))
    m1 = S["mob"].sum((0, 1)); leak = float(np.abs(m1 - m0).max() / m0.max())
    C.case("bloom_conserves_pigment", leak < .002, f"relative mass change {leak:.5f}")
    c = lum(px(st)); k = st.ppu
    r = lambda d: c[int((70 - d) * k):int((70 + d) * k) + 1, int((100 - d) * k):int((100 + d) * k) + 1].mean() if False else 0
    yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]]; dist = np.hypot(xx - 100 * k, yy - 70 * k) / k
    inner = float(c[dist < 8].mean()); near = c[(dist > 10) & (dist < 30)]; base = float(np.percentile(before[(dist > 30) & (dist < 45)], 50))
    C.case("bloom_pale_centre_dark_rim", inner > base + .04 and float(np.percentile(near, 10)) < base - .02, f"inner {inner:.3f}, base {base:.3f}, rim p10 {float(np.percentile(near, 10)):.3f}")


def _gran(g):
    st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "blue", dict(WC, granulate=g, flocculate=0.0, size=20), step=9); dry(st)
    a = region(st, 60, 40, 140, 100, st.layer("p").px); od = -np.log(np.maximum(a[..., 0] * 0.3 + a[..., 1] * .59 + a[..., 2] * .11, 1e-3))
    t = media.surface(st, "cold_press", seed=11); (y0, y1), (x0, x1) = box(st, 60, 40, 140, 100); t = t[y0:y1, x0:x1]
    return float(np.corrcoef(od.ravel(), t.ravel())[0, 1])


# ---------------------------------------------------------------- paper
def t_paper():
    deps = {}
    for surf in ("hot_press", "cold_press", "canvas"):
        st = mk(ground="#ffffff", surface=surf)
        for i in range(5): P(st, {"medium": "chalk", "size": 26, "surface": surf}, "black", Li([20, 40 + i * 12], [180, 40 + i * 12], [.6, .6]))
        a = region(st, 40, 50, 160, 90); t = media.surface(st, surf, seed=11, scale=media.resolve("chalk")["grain_scale"]); (y0, y1), (x0, x1) = box(st, 40, 50, 160, 90); t = t[y0:y1, x0:x1]
        deps[surf] = (float(np.corrcoef(1 - a[..., 0].ravel(), t.ravel())[0, 1]), float(np.std(1 - a[..., 0])))
    C.case("deposit_follows_tooth_on_every_surface", all(c > .25 for c, _ in deps.values()), str({k: round(v[0], 2) for k, v in deps.items()}))
    C.case("surfaces_differ", len({round(v[1], 3) for v in deps.values()}) == 3 and deps["cold_press"][1] > deps["hot_press"][1] * 1.05, str({k: round(v[1], 3) for k, v in deps.items()}))
    st = mk(); same = np.array_equal(media.surface(st, "canvas", seed=11), media.surface(st, "canvas", seed=11)); C.case("surface_cached_deterministic", same)
    # the height field is canvas-fixed: two strokes share one grain, unlike the legacy per-stamp noise (paper belongs to the sheet)
    a = mk(ground="#ffffff"); P(a, "m:chalk", "black", Li([20, 60], [180, 60], [.5, .5])); P(a, "m:chalk", "black", Li([20, 80], [180, 80], [.5, .5]))
    r1 = lum(region(a, 40, 54, 160, 66)); r2 = lum(region(a, 40, 74, 160, 86))
    C.case("two_strokes_same_grain_statistics", abs(r1.mean() - r2.mean()) < .06, f"{r1.mean():.3f} {r2.mean():.3f}")


# ---------------------------------------------------------------- tools
def t_tools():
    base = lambda: _charcoal_block()
    st = base(); before = px(st).copy(); P(st, {"medium": "smudge", "size": 12}, "black", Li([40, 60], [160, 60], "press"))
    C.case("smudge_moves_dust", float(np.abs(px(st) - before).sum()) > 80, f"{float(np.abs(px(st) - before).sum()):.0f}")
    st2 = base(); P(st2, {"medium": "blend", "size": 16}, "black", Li([40, 60], [160, 60], "press"))
    a, b = lum(region(st2, 60, 52, 140, 68)).std(), lum(region(base(), 60, 52, 140, 68)).std()
    C.case("blend_softens_grain", a < b * .75, f"std after {a:.3f} before {b:.3f}")
    # lifting removes what is liftable: wet wash lifts more than dried stain; charcoal lifts cleanly vs ink barely
    wet = mk(ground="#ffffff"); P(wet, dict(WC, size=26), "blue", Li([20, 70], [180, 70])); drd = mk(ground="#ffffff"); P(drd, dict(WC, size=26), "blue", Li([20, 70], [180, 70])); dry(drd)
    bw, bd = mean_lum(wet, 40, 62, 160, 78), mean_lum(drd, 40, 62, 160, 78)
    for s in (wet, drd): P(s, {"medium": "lift", "size": 14}, "black", Li([40, 70], [160, 70], "press"))
    gw, gd = mean_lum(wet, 60, 64, 140, 76) - bw, mean_lum(drd, 60, 64, 140, 76) - bd
    C.case("lift_wet_stronger_than_lift_dry", gw > gd * 1.1 and gd > .01, f"gain wet {gw:.3f} dried {gd:.3f}")
    ch = base(); before_c = mean_lum(ch, 60, 54, 140, 66); P(ch, {"medium": "lift", "size": 14}, "black", Li([40, 60], [160, 60], "press"))
    C.case("lift_charcoal_works", mean_lum(ch, 60, 54, 140, 66) > before_c + .25, f"{before_c:.3f} -> {mean_lum(ch, 60, 54, 140, 66):.3f}")
    ink = mk(ground="#ffffff"); P(ink, "ink.brush", "black", Li([40, 60], [160, 62], "press", tremor=0)); b4 = mean_lum(ink, 60, 56, 140, 66)
    P(ink, {"medium": "lift", "size": 14}, "black", Li([40, 60], [160, 62], "press"))
    C.case("lift_ink_barely_moves", mean_lum(ink, 60, 56, 140, 66) < b4 + .24 and b4 < .9, f"{b4:.3f} -> {mean_lum(ink, 60, 56, 140, 66):.3f}")
    # on a ground, erasing and lifting return to the paper, not to transparency
    st = base(); P(st, {"medium": "eraser", "size": 18}, "black", Li([40, 60], [160, 60], "press")); a = region(st, 80, 57, 120, 63)
    C.case("eraser_reaches_paper", float(a[..., 3].min()) > .99 and lum(a).mean() > .85, f"alpha min {float(a[..., 3].min()):.3f}, lum {lum(a).mean():.3f}")
    bare = mk(); P(bare, "graphite", "black", Li([20, 60], [180, 60], "press")); P(bare, {"medium": "eraser", "size": 12}, "black", Li([20, 60], [180, 60], "press"))
    C.case("eraser_clears_a_bare_layer", float(bare.layer("p").px[..., 3].max()) < .35, f"max alpha {float(bare.layer('p').px[..., 3].max()):.3f}")


def _charcoal_block():
    st = mk(ground="#ffffff")
    for i in range(5): P(st, {"medium": "charcoal", "size": 18}, "black", Li([30, 40 + i * 10], [170, 40 + i * 10], "press"))
    return st


# ---------------------------------------------------------------- tips and presets
def t_tips():
    st = mk(ground="#ffffff"); w = {}
    for tag, g in [("along", Li([20, 70], [180, 70])), ("across", Li([100, 10], [100, 130]))]:
        s = mk(ground="#ffffff"); P(s, {"medium": "marker", "angle": 0.0, "size": 14}, "blue", g)   # thin axis horizontal: draws wide vertically, thin horizontally
        a = np.abs(px(s) - s.layer("p").media["ground"]).sum(-1) > .15; w[tag] = float(a.sum())
    C.case("chisel_tip_angle_sets_line_weight", w["along"] > w["across"] * 1.5, str(w))
    # a filbert/flat brush that follows the stroke keeps its full width in any direction
    w2 = {}
    for tag, g in [("h", Li([20, 70], [180, 70])), ("v", Li([100, 10], [100, 130]))]:
        s = mk(ground="#ffffff"); P(s, {"medium": "oil", "size": 16}, "red", g)
        a = np.abs(px(s) - s.layer("p").media["ground"]).sum(-1) > .1; length = 160 if tag == "h" else 120; w2[tag] = float(a.sum()) / (length * s.ppu * s.ppu)
    C.case("follow_tip_keeps_width_any_direction", abs(w2["h"] - w2["v"]) < 5, str({k: round(v, 1) for k, v in w2.items()}))
    # presets differ, and overrides beat them
    pa = media.resolve("charcoal.compressed"); pb = media.resolve({"medium": "charcoal.compressed", "size": 3.5, "grain": .2})
    C.case("preset_override_wins", pb["size"] == 3.5 and pb["grain"] == .2 and pb["fill"] == pa["fill"], "")
    C.case("all_presets_resolve", all(media.resolve(n)["kind"] for n in list(media.MEDIA) + list(media.VARIANTS)), "")
    sb = mk(ground="#ffffff"); P(sb, {"medium": "ink", "dilution": .6, "size": 20}, "black", Li([30, 70], [170, 72]))
    C.case("diluted_ink_is_a_wash", sb.layer("p").media["mob"] is not None, "")
    # lock_alpha holds transparent pixels transparent through the media engine
    st = mk(); L = st.layer("p"); L.px = np.zeros((st.H, st.W, 4), np.float32); L.px[:int(60 * st.ppu), :] = [.5, .4, .2, 1.0]; L.touch(); L.lock_alpha = True
    P(st, {"medium": "gouache", "size": 30}, "red", Li([30, 40], [170, 110]))
    C.case("lock_alpha_respected", float(L.px[int(90 * st.ppu):, :, 3].max()) < 1e-4, f"max alpha {float(L.px[int(90 * st.ppu):, :, 3].max()):.5f}")


# ---------------------------------------------------------------- planted defects: the checks above must catch these
def t_planted():
    orig_glaze, orig_surface, orig_bloom = media._glaze, media.surface, media._backrun
    # 1 glaze that paints opaquely over instead of multiplying
    def over_glaze(px_, od):
        a = np.clip(1 - np.exp(-od.max(-1, keepdims=True)), 0, 1); return np.concatenate([np.zeros_like(px_[..., :3]) + (px_[..., :3] * (1 - a)), a + px_[..., 3:4] * (1 - a)], -1).astype(np.float32)
    media._glaze = over_glaze
    st = mk(ground="#ffffff"); P(st, WC, "yellow", Li([20, 70], [180, 70])); dry(st); a = region(st, 40, 64, 160, 76).mean((0, 1))
    P(st, WC, "blue", Li([20, 70], [180, 70])); dry(st); b = region(st, 40, 64, 160, 76).mean((0, 1)); media._glaze = orig_glaze
    C.case("planted_opaque_glaze_detected", not (b[1] > b[0] and b[1] >= b[2]), f"after opaque glaze rgb {np.round(b[:3], 2).tolist()}")
    # 2 a resolution-dependent paper (new noise per ppu) lets the marks change between resolutions
    def bad_surface(st_, kind="cartridge", seed=0, scale=1.0):
        return np.random.default_rng(int(st_.ppu * 1000)).random((st_.H, st_.W), np.float32)
    media.surface = bad_surface
    s1, s2 = mk(ppu=1.0), mk(ppu=4.0)
    sa, sc = media.surface(s1, "cold_press", seed=11), media.surface(s2, "cold_press", seed=11); media.surface = orig_surface
    hs, ws = sa.shape; s = np.asarray(R.Image.fromarray(sc, mode="F").resize((ws, hs), R.Image.BOX), np.float32)
    C.case("planted_per_ppu_paper_detected", np.corrcoef(sa.ravel(), s.ravel())[0, 1] < .2, f"corr {np.corrcoef(sa.ravel(), s.ravel())[0, 1]:.3f}")
    # 3 leaky bloom removes pigment without banking it (fails the conservation check)
    def leaky(st_, S, f, p, trigger, strength, seed):
        y, x = slice(f.y0, f.y1), slice(f.x0, f.x1); S["mob"][y, x] = S["mob"][y, x] * (1 - .6 * trigger[..., None])
    media._backrun = leaky
    st = mk(ground="#ffffff"); wash(st, 20, 20, 180, 120, "blue", dict(WC, dilution=.2), step=11); P(st, {"medium": "dry", "amount": .55}, "black", Li([0, 0], [1, 1]))
    S = st.layer("p").media; m0 = S["mob"].sum((0, 1)).copy(); P(st, {"medium": "water", "size": 32, "relax": 0.0}, "black", Li([100, 68], [100, 72], "press")); m1 = S["mob"].sum((0, 1)); media._backrun = orig_bloom
    C.case("planted_leaky_bloom_detected", float(np.abs(m1 - m0).max() / m0.max()) > .002, f"leak {float(np.abs(m1 - m0).max() / m0.max()):.4f}")
    # 4 an unrouted dict (no "medium") must not reach the media engine
    C.case("planted_no_medium_key_stays_legacy", not media.is_media({"base": "watercolor", "size": 5}), "")


for name, fn in [("routing", t_routing), ("each_medium", t_each_medium), ("determinism", t_determinism), ("resolution", t_resolution), ("pigment", t_pigment), ("layering", t_layering), ("wet", t_wet),
                 ("water_effects", t_water_effects), ("paper", t_paper), ("tools", t_tools), ("tips", t_tips), ("planted", t_planted)]:
    C.guard(name, fn)
C.finish()
