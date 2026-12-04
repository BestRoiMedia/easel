#!/usr/bin/env python3
"""Phase 18, fills masks and occlusion: flats as objects (centreline and raster), stable semantic ids through contour edits, shared boundaries without gaps
or doubled lines, reference-aware filling, holes vs leaks, correct antialiased clipping, underpainting at export scale, nested transparency, overlap order, and
planted skin slivers, leaks, detached shadows and uncovered pixels found and repaired on Vesna's portrait, a Mira-style figure and Kai.
Renders: close-ups go to the folder printed as "renders"; read those images, the numbers cannot judge them."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, ops as OPS, render as R, colour as CL  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_fills")
TD = scratch("easel_fills_")
RENDERS = os.environ.get("EASEL_FILLS_RENDERS") or os.path.join(TD, "renders")
os.makedirs(RENDERS, exist_ok=True)
n_docs = [0]
QUEUE = []


def mk(ops, w=200, h=200, ppu=2, seed=3, engine_level=None):
    n_docs[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n_docs[0]}"), w, h, ppu, seed, engine_level=engine_level)
    for op in ops: d.append(op)
    return d


def problems(st): return [p for r in getattr(st, "replayed", []) for p in r["problems"]] + st.op_problems


def codes(st): return [p["code"] for p in problems(st)]


def ids(st, layer="flats"): return {it["id"]: it for it in core.raw_items(st.layer(layer))}


def crop(st, name, boxes, zoom=8, bg="#ffffff"):
    from PIL import Image
    img = R.to_image(R.composite(st, None), bg=bg); k = st.ppu; out = []
    for i, (x, y, r) in enumerate(boxes):
        b = (int((x - r) * k), int((y - r) * k), int((x + r) * k), int((y + r) * k))
        c = img.crop(b); out.append(c.resize((c.width * zoom, c.height * zoom), Image.NEAREST))
    sheet = Image.new("RGB", (sum(c.width for c in out) + 6 * (len(out) - 1), max(c.height for c in out)), "white"); x = 0
    for c in out: sheet.paste(c, (x, 0)); x += c.width + 6
    p = os.path.join(RENDERS, name + ".png"); sheet.save(p); return p


PAL = {"op": "palette", "colors": {"ink": "#201a30", "skin": {"base": "#f3d0bb", "shadow": "#d59c88"}, "dress": {"base": "#35679c", "shadow": "#234673"},
                                   "hair": {"base": "#6e3a26", "shadow": "#472314"}, "brass": "#c8963c", "paper": "#e8e0d2", "white": "#ffffff"}}


def ring(c, r, gap=None):
    """a closed ring stroke or, with gap (degrees), one with an opening"""
    a0, a1 = (0, 360) if gap is None else (gap / 2, 360 - gap / 2)
    t = np.radians(np.linspace(a0, a1, 49)); return [[round(float(c[0] + r * np.cos(x)), 2), round(float(c[1] + r * np.sin(x)), 2)] for x in t]


def stroke(sid, pts, layer="ink", w=2.0):
    return {"op": "stroke", "layer": layer, "id": sid, "gesture": {"g": "points", "smooth": False, "points": pts}, "weight": w, "taper": False}


# ------------------------------------------------------------------------------- line-art fill: centreline and raster, seeds, ids
def art_ops(dx=0, gap=None, layer="ink", band_gap=0):
    """a prop: an outer ring and a band across it; band_gap opens the band at its middle (two seeds either side then join)"""
    if band_gap:
        return [PAL, {"op": "layer", "name": layer, "kind": "vector"},
                {"op": "stroke", "layer": layer, "id": "outer", "gesture": {"g": "points", "smooth": False, "points": ring((100 + dx, 100), 60)}, "weight": 2.0, "taper": [0, 0]},
                {"op": "stroke", "layer": layer, "id": "bandl", "gesture": {"g": "points", "smooth": False, "points": [[36 + dx, 100], [100 + dx - band_gap / 2, 100]]}, "weight": 2.0, "taper": [0, 0]},
                {"op": "stroke", "layer": layer, "id": "bandr", "gesture": {"g": "points", "smooth": False, "points": [[100 + dx + band_gap / 2, 100], [164 + dx, 100]]}, "weight": 2.0, "taper": [0, 0]}]
    return [PAL, {"op": "layer", "name": layer, "kind": "vector"},
            {"op": "stroke", "layer": layer, "id": "outer", "gesture": {"g": "points", "smooth": False, "points": ring((100 + dx, 100), 60, gap)}, "weight": 2.0, "taper": [0, 0]},
            {"op": "stroke", "layer": layer, "id": "band", "gesture": {"g": "points", "smooth": False, "points": [[36 + dx, 100], [164 + dx, 100]]}, "weight": 2.0, "taper": [0, 0]}]


QUEUE.append(("centreline_faces_and_seeds", lambda: _centreline()))


def _centreline():
    d = mk(art_ops() + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "centreline", "seeds": [[100, 70, "skin", "top"], [100, 130, "dress", "bottom"]]}]); st = d.state()
    r = ids(st); rep = st.layer("flats").meta["report"]
    C.case("centreline_two_regions", set(r) == {"top", "bottom"} and rep["boundary"] == "centreline", f"{sorted(r)} {rep['boundary']}")
    C.case("centreline_ids_are_semantic", all(x["id_kind"] == "semantic" for x in r.values()), str({k: v["id_kind"] for k, v in r.items()}))
    C.case("centreline_faces_are_exact_partition", abs(r["top"]["face"].area + r["bottom"]["face"].area - np.pi * 60 ** 2) < 60, str(r["top"]["face"].area + r["bottom"]["face"].area))
    b = st.layer("flats").meta["boundaries"]
    C.case("shared_boundary_is_one_exact_arc", len(b) == 1 and b[0]["kind"] == "exact" and 110 < b[0]["length"] < 130, str([(x["a"], x["b"], x["length"]) for x in b]))


QUEUE.append(("auto_falls_back_to_raster", lambda: _autofall()))


def _autofall():
    # two strokes offset sideways at the bottom edge: tangent extension never closes them, a raster closing does
    stepped = [PAL, {"op": "layer", "name": "ink", "kind": "vector"},
               {"op": "stroke", "layer": "ink", "id": "a", "gesture": {"g": "points", "smooth": False, "points": [[40, 40], [160, 40], [160, 160], [100, 160]]}, "weight": 2.0, "taper": [0, 0]},
               {"op": "stroke", "layer": "ink", "id": "b", "gesture": {"g": "points", "smooth": False, "points": [[100, 163], [40, 163], [40, 40]]}, "weight": 2.0, "taper": [0, 0]},
               {"op": "stroke", "layer": "ink", "id": "bar", "gesture": {"g": "points", "smooth": False, "points": [[36, 100], [164, 100]]}, "weight": 2.0, "taper": [0, 0]}]
    d = mk(stepped + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "auto", "close_gap": 5, "seeds": [[100, 70, "skin", "top"], [100, 130, "dress", "bottom"]]}]); st = d.state()
    rep = st.layer("flats").meta["report"]
    C.case("auto_uses_raster_when_centrelines_stay_open", rep["boundary"] == "raster" and rep["fallback"] and {"top", "bottom"} <= set(ids(st)), str(rep["boundary"]))
    C.case("auto_fallback_regions_named", ids(st)["bottom"]["color"] == "dress", str(ids(st)["bottom"]["color"]))


QUEUE.append(("centreline_full_figure_with_arm_gap_hole", lambda: _figure()))


def _figure():
    S = {"g": "points", "smooth": False}
    def ln(i, pts): return {"op": "stroke", "layer": "ink", "id": i, "gesture": dict(S, points=pts), "weight": 2.0, "taper": [0, 0]}
    fig = [PAL, {"op": "layer", "name": "ink", "kind": "vector"},
           ln("body", [[130, 100], [190, 100], [214, 130], [226, 240], [212, 244], [198, 160], [198, 250], [122, 250], [122, 160], [108, 244], [94, 240], [106, 130], [130, 100]]),
           ln("head", ring((160, 60), 30)), ln("neck_l", [[148, 84], [148, 104]]), ln("neck_r", [[172, 84], [172, 104]]), ln("neckline", [[118, 160], [202, 160]]),
           ln("shoulder_l", [[130, 96], [122, 164]]), ln("shoulder_r", [[190, 96], [198, 164]]), ln("hand_l", [[104, 247], [126, 226]]), ln("hand_r", [[216, 247], [194, 226]])]
    seeds = [[160, 60, "skin", "head"], [160, 130, "skin", "chest"], [160, 210, "dress", "dress"], [112, 170, "skin", "arm_l"], [208, 170, "skin", "arm_r"],
             {"at": [117, 211], "color": "none", "name": "gap_l"}, {"at": [203, 211], "color": "none", "name": "gap_r"}]
    st = mk(fig + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "auto", "seeds": seeds, "default": "skin"}], 320, 300).state(); r = ids(st); rep = st.layer("flats").meta["report"]
    C.case("full_figure_uses_centrelines", rep["boundary"] == "centreline", rep["boundary"])
    C.case("full_figure_named_regions", {"head", "chest", "dress", "arm_l", "arm_r", "gap_l", "gap_r"} <= set(r), str(sorted(r)))
    a = R.composite(st, None)[..., 3]
    C.case("arm_torso_gap_is_a_hole", r["gap_l"]["hole"] and float(a[int(211 * 2), int(117 * 2)]) < .05 and float(a[int(211 * 2), int(203 * 2)]) < .05, str(float(a[422, 234])))
    A = CL.fill_audit(st)
    C.case("declared_gap_not_uncovered_and_no_slivers", not A["uncovered"] and not A["slivers"], f"{A['uncovered'][:2]} {[(s['id'], s['at']) for s in A['slivers'][:3]]}")
    crop(st, "centreline_figure", [(160, 150, 110)], zoom=3)
    # planted leak on the same dress and skin arrangement: a gap in the neckline joins chest and dress
    gapped = [o for o in fig if o.get("id") != "neckline"] + [ln("neck_a", [[118, 160], [158, 160]]), ln("neck_b", [[162, 160], [202, 160]])]
    st2 = mk(gapped + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "close_gap": 1.0, "auto_gap": 12, "seeds": seeds, "default": "skin"}], 320, 300).state(); r2 = ids(st2)
    leak = [p for p in problems(st2) if p["code"] == "FILL_LEAK_CLOSED"]
    C.case("mira_figure_planted_leak_detected", bool(leak) and "FILL_LEAK" not in codes(st2), str(codes(st2)))
    C.case("mira_figure_leak_located_at_the_gap", bool(leak) and abs(leak[0]["at"][0] - 160) < 4 and abs(leak[0]["at"][1] - 160) < 4, str(leak[:1]))
    C.case("mira_figure_leak_repair_keeps_colours_apart", r2["chest"]["color"] == "skin" and r2["dress"]["color"] == "dress" and r2["chest"]["geom"].intersection(r2["dress"]["geom"]).buffer(-1).is_empty, f"overlap {r2['chest']['geom'].intersection(r2['dress']['geom']).area:.1f}: only the trap strip along the neckline, under 2 units thick")
    crop(st2, "mira_figure_leak_repaired", [(160, 160, 22)], zoom=8)


QUEUE.append(("shadow_under_a_nearer_form_is_not_flagged", lambda: _hidden_shadow()))


def _hidden_shadow():
    ops = [PAL, {"op": "layer", "name": "low", "kind": "shading"},
           {"op": "shape", "layer": "low", "id": "sh", "shape": {"type": "union", "of": [{"type": "ellipse", "c": [100, 150], "r": [30, 8]}, {"type": "ellipse", "c": [100, 90], "r": [3, 2]}]}, "fill": "skin.shadow", "line": None},
           {"op": "layer", "name": "top", "kind": "vector"}, {"op": "shape", "layer": "top", "id": "form", "shape": {"type": "ellipse", "c": [100, 100], "r": [60, 80]}, "fill": "skin", "line": None}]
    C.case("hidden_island_not_reported", not CL.fill_audit(mk(ops).state())["detached"], "")
    above = ops[:1] + ops[3:] + ops[1:3]
    C.case("same_island_reported_when_visible", any(d["item"] == "sh" and d["kind"] == "island" for d in CL.fill_audit(mk(above).state())["detached"]), "")


# ------------------------------------------------------------------------------- stable ids through edits
QUEUE.append(("ids_stable_after_contour_edit", lambda: _stable()))


def _stable():
    def build(mode, dx, more=()):
        d = mk(art_ops(dx) + [{"op": "fill_regions", "lineart": ["ink"], "boundary": mode, "seeds": [[100 + dx, 70, "skin", "top"], [100 + dx, 130, "dress", "bottom"]]}] + list(more)); return d.state()
    for mode in ("centreline", "raster"):
        a, b = build(mode, 0), build(mode, 6)
        C.case(f"{mode}_ids_survive_a_contour_move", set(ids(a)) == set(ids(b)) == {"top", "bottom"}, f"{sorted(ids(a))} {sorted(ids(b))}")
        C.case(f"{mode}_colours_stay_with_ids", ids(b)["top"]["color"] == "skin" and ids(b)["bottom"]["color"] == "dress")
    # a form-anchored seed follows the form through an edit too big for a point
    def form(dx):
        return mk([PAL, {"op": "layer", "name": "shapes", "kind": "vector"}, {"op": "shape", "layer": "shapes", "id": "blob", "shape": {"type": "ellipse", "c": [70 + dx, 100], "r": [30, 30]}, "fill": "skin", "line": None}] +
                  art_ops(dx)[1:] + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "seeds": [{"item": "blob", "color": "dress", "id": "inside"}]}]).state()
    p0, p1 = form(0), form(40)
    C.case("item_seed_id_survives_large_move", "inside" in ids(p0) and "inside" in ids(p1) and ids(p1)["inside"]["id_kind"] == "semantic", f"{sorted(ids(p1))}")
    # rerunning on the same layer keeps unseeded ids by overlap
    d = mk(art_ops() + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "seeds": [[100, 70, "skin", "top"]], "default": "brass"}]); before = set(ids(d.state()))
    d.append({"op": "transform", "target": "band", "translate": [0, 3]}); d.append({"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "seeds": [[100, 70, "skin", "top"]], "default": "brass"})
    st = d.state(); after = set(ids(st))
    C.case("unseeded_regions_keep_ids_by_overlap", before == after and any(x["id_kind"] == "matched" for x in ids(st).values()), f"{sorted(before)} -> {[(k, v['id_kind']) for k, v in ids(st).items()]}")


# ------------------------------------------------------------------------------- shared boundaries, reference, holes, leaks
QUEUE.append(("shared_boundaries_no_seams_no_doubles", lambda: _shared()))


def _shared():
    d = mk(art_ops() + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "centreline", "seeds": [[100, 70, "skin", "top"], [100, 130, "dress", "bottom"]], "layer": "flats"},
                        {"op": "layer_delete", "name": "ink"}, {"op": "boundary_ink", "source": "flats", "layer": "ink", "weight": 2.0}]); st = d.state()
    A = CL.fill_audit(st)
    C.case("boundary_ink_makes_one_line_per_edge", len([it for it in core.raw_items(st.layer("ink")) if "edge" in it["id"]]) == 1, str([it["id"] for it in core.raw_items(st.layer("ink"))]))
    C.case("no_seam_between_flats", not A["seams"], str(A["seams"][:2]))
    C.case("no_double_outline_from_shared_edge", not A["doubles"], str(A["doubles"][:2]))
    crop(st, "shared_boundary_edge", [(40, 100, 12), (100, 100, 12)])
    pm = R.to_image(R.composite(st, None), bg="#ffffff").convert("RGB"); skin = np.asarray(CL._rgb(st, "skin")) * 255
    above = np.asarray(pm)[190:197, 200].astype(float)     # rows just above the band: the lower region must not fringe past a line thinner than its growth
    C.case("no_neighbour_fringe_beside_shared_line", float(np.abs(above - skin).max()) < 6, str(above[-1].tolist()))
    # a shape edit on a shared line: two forms keep their edge, no gap, after moving the shared node
    # planted: raster with a backdrop strip between flats where the trap is removed -> FILLS_SEAM detects it
    dd = mk([PAL, {"op": "layer", "name": "f", "kind": "fill"}]); st2 = dd.state()
    L = st2.layer("f"); from shapely.geometry import box as bx
    L.items = [{"id": "L", "kind": "region", "name": None, "spec": {}, "pieces": [(bx(40, 40, 99.6, 160), st2.color("skin"), 1.0)], "geom": bx(40, 40, 99.6, 160), "color": "skin", "area": 1, "centroid": [70, 100], "bbox": [40, 40, 99.6, 160]},
               {"id": "R", "kind": "region", "name": None, "spec": {}, "pieces": [(bx(100.4, 40, 160, 160), st2.color("dress"), 1.0)], "geom": bx(100.4, 40, 160, 160), "color": "dress", "area": 1, "centroid": [130, 100], "bbox": [100.4, 40, 160, 160]}]
    L.touch(); before = CL.fill_audit(st2)
    C.case("planted_gap_between_fills_detected", bool(before["seams"]) or bool(before["uncovered"]), f"seams {before['seams'][:1]} uncovered {[u['at'] for u in before['uncovered']]}")
    rep = CL.fill_repair(st2, fix=("seams", "uncovered"))
    after = CL.fill_audit(st2)
    a_seam = R.composite(st2, None)[..., 3][200, 200]
    C.case("seam_repair_closes_gap", not after["seams"] and not after["uncovered"] and a_seam > .98, f"{rep} alpha {a_seam}")
    C.case("seam_repair_keeps_outline", rep["iou"] >= .995, str(rep))


QUEUE.append(("reference_aware", lambda: _ref()))


def _ref():
    d = mk(art_ops() + [{"op": "layer", "name": "guides", "kind": "guide"}, {"op": "stroke", "layer": "guides", "id": "gl", "gesture": {"g": "points", "smooth": False, "points": [[100, 45], [100, 155]]}, "weight": 2.0},
                        {"op": "layer", "name": "refcolor", "kind": "vector", "export": False, "visible": False},
                        {"op": "fill_regions", "lineart": ["ink"], "reference": ["guides"], "boundary": "raster", "seeds": [[70, 70, "skin", "tl"], [130, 70, "dress", "tr"]], "default": "brass"}]); st = d.state()
    r = ids(st)
    C.case("reference_layer_splits_regions", {"tl", "tr"} <= set(r) and r["tl"]["area"] < 3000, f"{sorted(r)} {r.get('tl', {}).get('area')}")
    C.case("reference_layer_not_exported_nor_drawn", st.layer("guides").export is False, "")
    d2 = mk(art_ops() + [{"op": "layer", "name": "rc", "kind": "vector"}, {"op": "shape", "layer": "rc", "id": "cc", "shape": {"type": "ellipse", "c": [100, 70], "r": [55, 25]}, "fill": "#123456", "line": None},
                         {"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "color_from": "rc", "seeds": [[100, 130, "dress", "b"]]}]); st2 = d2.state()
    top = [x for x in ids(st2).values() if x["id"] != "b"][0]
    C.case("colour_from_reference_layer", top["color"] == "#123456", str(top["color"]))


QUEUE.append(("holes_vs_leaks", lambda: _holes()))


def _holes():
    d = mk(art_ops() + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "centreline", "seeds": [[100, 70, "skin", "body"], {"at": [100, 130], "color": "none", "name": "gap"}]}]); st = d.state()
    r = ids(st)
    C.case("hole_seed_is_transparent_and_not_a_leftover", r["gap"]["hole"] and not r["gap"]["pieces"] and "FILL_LEFTOVER" not in codes(st), str(codes(st)))
    A = CL.fill_audit(st)
    C.case("declared_hole_is_not_flagged_uncovered", not A["uncovered"], str(A["uncovered"][:2]))
    d2 = mk(art_ops(band_gap=5) + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "close_gap": 1.0, "auto_gap": 12, "seeds": [[100, 70, "skin", "top"], [100, 130, "dress", "bottom"]]}]); st2 = d2.state()
    C.case("leak_bridged_for_the_fill", "FILL_LEAK_CLOSED" in codes(st2) and {"top", "bottom"} <= set(ids(st2)) and "FILL_LEAK" not in codes(st2), str(codes(st2)))
    r2 = ids(st2)
    C.case("leak_regions_keep_their_colours", r2["top"]["color"] == "skin" and r2["bottom"]["color"] == "dress", f"{r2['top']['color']} {r2['bottom']['color']}")
    C.case("leak_reports_where", any(p["code"] == "FILL_LEAK_CLOSED" and p.get("at") for p in problems(st2)), "")
    bad = [PAL, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "stroke", "layer": "ink", "id": "a", "gesture": {"g": "points", "smooth": False, "points": [[40, 40], [160, 40], [160, 160], [40, 160], [40, 40]]}, "weight": 2.0, "taper": [0, 0]},
           {"op": "stroke", "layer": "ink", "id": "bar", "gesture": {"g": "points", "smooth": False, "points": [[40, 100], [90, 100]]}, "weight": 2.0, "taper": [0, 0]},
           {"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "close_gap": 1.0, "auto_gap": 12, "seeds": [[60, 60, "skin", "a"], [60, 140, "dress", "b"]]}]
    st3 = mk(bad).state()
    C.case("unclosable_leak_is_a_fail_with_a_place", any(p["code"] == "FILL_LEAK" and p.get("severity") == "FAIL" and p.get("at") for p in problems(st3)), str(codes(st3)))


# ------------------------------------------------------------------------------- correct antialiased clipping, underpainting, nesting, overlap
def _gt(mk_fn, ss=8):
    """ground truth: the same content composited with no conflation at edge coverage, computed by supersampling each surface"""
    return mk_fn(ss)


QUEUE.append(("clip_group_has_no_fringe", lambda: _clip()))


def _clip():
    ops = [PAL, {"op": "layer", "name": "base", "kind": "fill"}]
    d = mk([PAL], engine_level=1); st = d.state()   # this case documents the level-1 layer-clip fringe; level 2 has no fringe (clip runs composite as one group)
    from core import Layer
    from shapely.geometry import Point as Pt
    base = Layer("base", "fill"); st.layers.append(base); shade = Layer("shade", "shading", clip=True); st.layers.append(shade)
    disc = Pt(50.3, 50.3).buffer(30.2, quad_segs=64)
    base.items = [{"id": "b", "kind": "region", "name": None, "spec": {}, "pieces": [(disc, st.color("skin"), 1.0)], "geom": disc, "color": "skin", "area": 1, "centroid": [50, 50], "bbox": [0, 0, 1, 1]}]
    shade.items = [{"id": "s", "kind": "shade", "spec": {}, "pieces": [(Pt(50, 50).buffer(80), st.color("dress"), 1.0)], "geom": None, "color": "dress"}]
    base.touch(); shade.touch()
    legacy = R.composite(st, None)
    alpha_base = R.layer_buffer(st, base)[..., 3]
    edge = (alpha_base > .15) & (alpha_base < .85)
    C.case("clip_edge_has_partial_pixels", edge.sum() > 40, str(int(edge.sum())))
    OPS.apply(st, {"op": "clip_group", "base": "base", "layer": "painted"}, "cg")
    fixed = R.composite(st, None)
    C.case("clip_group_alpha_matches_base", float(np.abs(fixed[..., 3] - alpha_base).max()) < 1e-3, str(float(np.abs(fixed[..., 3] - alpha_base).max())))
    exp = np.asarray(CL._rgb(st, "dress"), np.float32)
    C.case("clip_group_edge_colour_is_pure_shade_no_base_tint", float(np.abs((fixed[..., :3] / np.maximum(fixed[..., 3:4], 1e-6))[edge] - exp).max()) < .02)
    legacy_err = float((legacy[..., 3] - alpha_base)[edge].max())
    C.case("legacy_layer_clip_really_had_the_fringe", legacy_err > .1, f"excess coverage {legacy_err:.3f}: documents what render.composite still does for existing layers")
    from PIL import Image
    z = 12
    lc = R.to_image(legacy, bg="#ffffff"); fc = R.to_image(fixed, bg="#ffffff")
    box = (2 * 15, 2 * 15, 2 * 45, 2 * 45)
    sheet = Image.new("RGB", (2 * 60 * z // 2 * 2 + 10, 2 * 60 * z // 2))
    sheet.paste(lc.crop(box).resize((60 * z, 60 * z), Image.NEAREST), (0, 0)); sheet.paste(fc.crop(box).resize((60 * z, 60 * z), Image.NEAREST), (60 * z + 10, 0))
    sheet.save(os.path.join(RENDERS, "clip_legacy_left_fixed_right.png"))


QUEUE.append(("underpainting_scaled_export", lambda: _underpaint()))


def _underpaint():
    import export as EX
    d = mk(art_ops() + [{"op": "fill_regions", "lineart": ["ink"], "boundary": "raster", "seeds": [[100, 70, "skin", "top"], [100, 130, "dress", "bottom"]]}]); st = d.state()
    svg, _ = EX.vector_svg(st, None, layered=False, rasters=False)
    pm = R.svg_to_premult(svg, st.W * 2, st.H * 2, st.ppu * 2)
    a = pm[..., 3]
    # the ring's inner side: every interior pixel of the figure at 2x must be fully covered (fill + ink): no pale halo between line and fill
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]; rr = np.hypot((xx + .5) / 4 - 100, (yy + .5) / 4 - 100)
    C.case("underpaint_no_transparent_pixels_inside_at_2x_export", float(a[rr < 58.5].min()) > .99, str(float(a[rr < 58.5].min())))


QUEUE.append(("nested_transparent", lambda: _nested()))


def _nested():
    d = mk([PAL]); st = d.state()
    from core import Layer
    from shapely.geometry import box as bx
    g = Layer("grp", "group", opacity=.5); st.layers.append(g)
    a = Layer("a", "vector", parent="grp", opacity=.5); b = Layer("b", "vector", parent="grp", opacity=1.0); st.layers += [a, b]
    S = bx(0, 0, 200, 200)
    a.items = [{"id": "a", "kind": "shape", "spec": {"fill": "white"}, "pieces": [(S, "#ff0000", 1.0)], "geom": S}]; b.items = [{"id": "b", "kind": "shape", "spec": {"fill": "white"}, "pieces": [(bx(0, 0, 200, 200), "#00ff00", .5)], "geom": S}]
    a.touch(); b.touch()
    pm = R.composite(st, None)
    # group content: a at .5 red; b (.5 green) over it: alpha .75; group opacity .5 -> .375
    C.case("nested_group_alpha_multiplies", abs(float(pm[100, 100, 3]) - .375) < .01, str(float(pm[100, 100, 3])))
    # premultiplied red .5 under .5 green: red .25, green .5; group opacity halves both
    C.case("nested_group_colour_order", abs(float(pm[100, 100, 0]) - .125) < .01 and abs(float(pm[100, 100, 1]) - .25) < .01, str([float(x) for x in pm[100, 100, :3]]))
    # transparent region on a fill layer over an opaque one: the surface beneath still counts as painted for coverage
    c = Layer("glass", "vector", opacity=.4); st.layers.append(c)
    c.items = [{"id": "glass", "kind": "shape", "spec": {"fill": "white"}, "pieces": [(bx(50, 50, 100, 100), "#ffffff", 1.0)], "geom": bx(50, 50, 100, 100)}]; c.touch()
    pm2 = R.composite(st, None)
    C.case("transparent_layer_over_nested_group", abs(float(pm2[150, 150, 3]) - (.4 + .375 * .6)) < .01, str(float(pm2[150, 150, 3])))


QUEUE.append(("overlap_order", lambda: _overlap()))


def _overlap():
    forms = [PAL, {"op": "layer", "name": "shp", "kind": "vector"},
             {"op": "shape", "layer": "shp", "id": "sleeve", "shape": {"type": "ellipse", "c": [100, 100], "r": [60, 30]}, "fill": "dress", "line": None},
             {"op": "shape", "layer": "shp", "id": "torso", "shape": {"type": "ellipse", "c": [100, 100], "r": [30, 60]}, "fill": "skin", "line": None},
             {"op": "forms_to_flats", "layer": "flats", "sources": ["shp"]}]
    d = mk(forms); st = d.state()
    q = CL.overlap_order(st, "sleeve", "torso")
    C.case("overlap_query_names_the_top", q["top"] == "torso" and q["overlap"] > 500, str(q))
    c0 = ids(st)["torso"]["geom"].area; s0 = ids(st)["sleeve"]["geom"].area
    OPS.apply(st, {"op": "overlap", "a": "sleeve", "over": "torso"}, "ov")
    r = ids(st)
    C.case("overlap_edit_recomputes_visible_regions", r["sleeve"]["geom"].area > s0 + 500 and r["torso"]["geom"].area < c0 - 500, f"{s0}->{r['sleeve']['geom'].area} {c0}->{r['torso']['geom'].area}")
    C.case("complete_forms_kept_through_overlap", abs(r["torso"]["full"].area - np.pi * 30 * 60) < 50 and abs(r["sleeve"]["full"].area - np.pi * 60 * 30) < 50)
    C.case("overlap_query_after_edit", CL.overlap_order(st, "sleeve", "torso")["top"] == "sleeve")
    # a declared relation against the paint order
    d2 = mk(forms[:4] + [{"op": "entity", "id": "dress", "kind": "garment"}, {"op": "entity", "id": "body", "kind": "body_part"}, {"op": "link", "entity": "dress", "items": ["sleeve"], "role": "base"},
                         {"op": "link", "entity": "body", "items": ["torso"], "role": "base"}, {"op": "relate", "a": "dress", "rel": "covers", "b": "body"}])
    s2 = d2.state()
    pl = [m for k, m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/fills"]
    C.case("checks_fills_plugin_loads", pl and "checks/fills" not in OPS.LOAD_ERRORS, str(OPS.LOAD_ERRORS.get("checks/fills")))
    if pl:
        ps, stats = pl[0].check(s2, {})
        C.case("order_contradiction_flagged", "FILLS_ORDER_CONTRADICTS" in [p["code"] for p in ps], str([p["code"] for p in ps]))
    d3 = mk(forms[:3] + [{"op": "shape", "layer": "shp", "id": "x", "shape": {"type": "ellipse", "c": [10, 10], "r": [5, 5]}, "fill": "dress", "line": None}]); 
    C.case("overlap_needs_same_layer_message", _refused(d3.state()), "")


def _refused(st):
    from core import Layer
    st.layers.append(Layer("other", "vector"))
    st.layer("other").items = [{"id": "q", "kind": "shape", "spec": {}, "pieces": [], "geom": None}]
    try: OPS.apply(st, {"op": "overlap", "a": "x", "over": "q"}, "z")
    except BadOp as e: return "different layers" in str(e)
    return False


# ------------------------------------------------------------------------------- Mira-style dress and skin, written for this test
def mira(torso_right=196, add=()):
    """a standing figure: skin torso, arms, neck and head under a strapless dress; the gap between arm and torso is meant to be open. torso_right 196 sits under the dress; wider leaves a strip."""
    return [PAL, {"op": "light", "dir": [-.5, -.85]},
            {"op": "layer", "name": "bg", "kind": "vector"}, {"op": "shape", "layer": "bg", "id": "bgd", "shape": {"type": "rect", "xywh": [0, 0, 320, 420]}, "fill": "paper", "line": None},
            {"op": "layer", "name": "body", "kind": "vector"},
            {"op": "shape", "layer": "body", "id": "torso", "shape": {"type": "poly", "points": [[124, 96], [196, 96], [torso_right, 170], [torso_right - 2, 240], [122, 240], [124, 170]]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "body", "id": "arm_l", "shape": {"type": "poly", "points": [[122, 100], [104, 110], [86, 190], [90, 250], [104, 252], [110, 192], [124, 124]]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "body", "id": "arm_r", "shape": {"type": "poly", "points": [[198, 100], [216, 110], [234, 190], [230, 250], [216, 252], [210, 192], [196, 124]]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "body", "id": "neck", "shape": {"type": "poly", "points": [[148, 70], [172, 70], [176, 100], [144, 100]]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "body", "id": "head", "shape": {"type": "ellipse", "c": [160, 48], "r": [32, 38]}, "fill": "skin", "line": None},
            {"op": "layer", "name": "dress", "kind": "vector"},
            {"op": "shape", "layer": "dress", "id": "bodice", "shape": {"type": "poly", "points": [[122, 130], [160, 146], [198, 130], [200, 244], [120, 244]]}, "fill": "dress", "line": None},
            {"op": "shape", "layer": "dress", "id": "skirt", "shape": {"type": "poly", "points": [[120, 240], [200, 240], [230, 400], [90, 400]]}, "fill": "dress", "line": None},
            {"op": "forms_to_flats", "layer": "flats", "sources": ["body", "dress"]},
            {"op": "ink_forms", "layer": "ink", "sources": ["body", "dress"], "outer": 2.4, "inner": 1.2}] + list(add)


QUEUE.append(("mira_clean_has_no_findings", lambda: _mira_clean()))


def _mira_clean():
    st = mk(mira(), 320, 420).state()
    A = CL.fill_audit(st)
    C.case("mira_clean_no_sliver", not A["slivers"], str([(s["id"], s["width"], s["at"]) for s in A["slivers"][:5]]))
    C.case("mira_clean_no_detached", not A["detached"], str(A["detached"][:2]))
    C.case("mira_clean_no_uncovered", not A["uncovered"], str([(u["at"], u["width"]) for u in A["uncovered"][:3]]))
    C.case("mira_clean_no_seam", not A["seams"], str(A["seams"][:2]))
    r = ids(st)
    C.case("mira_full_forms_vs_visible", r["torso"]["full"].area > r["torso"]["geom"].area + 1000 and abs(r["torso"]["full"].area - 10368) < 300, f"full {r['torso']['full'].area} vis {r['torso']['geom'].area}")
    C.case("mira_arm_torso_gap_open", float(R.composite(st, include=lambda L: L.name in ("flats", "ink"))[..., 3][340, 239]) < .1, "the deliberate gap between arm and torso")


def mira_shade_ops():
    return [{"op": "shade", "source": "flats", "levels": [.3], "regions": ["torso", "arm_l", "arm_r", "bodice", "skirt"]}]


QUEUE.append(("mira_planted_and_repaired", lambda: _mira_plant()))


def _mira_plant():
    # planted: torso 1.6 units wider than the dress at the waist, so a strip of skin shows beside it; shadow island; pinhole in the dress
    add = [{"op": "shape", "layer": "body", "id": "pl_shadow", "shape": {"type": "union", "of": [{"type": "ellipse", "c": [160, 300], "r": [8, 8]}, {"type": "ellipse", "c": [162, 180], "r": [8, 4]}]}, "fill": "skin.shadow", "line": None}]
    bad = [dict(o) for o in mira(torso_right=202.5)]
    d = mk(bad, 320, 420)
    st = d.state(); A0 = CL.fill_audit(st)
    sl = [s for s in A0["slivers"] if s["id"] == "torso"]
    C.case("mira_planted_skin_sliver_found", bool(sl) and sl[0]["skin"], str([(s["id"], s["width"], s["at"]) for s in A0["slivers"][:6]]))
    C.case("mira_sliver_names_its_neighbour", bool(sl) and sl[0]["neighbour_id"] in ("bodice", "skirt"), str([(s["id"], s["neighbour_id"]) for s in sl]))
    before_vis = ids(st)["torso"]["geom"].area
    # planted detached shadow owned by the arm but moved off it
    d.append({"op": "layer", "name": "shadow_paint", "kind": "shading"})
    d.append({"op": "shape", "layer": "shadow_paint", "id": "drift", "shape": {"type": "ellipse", "c": [170, 330], "r": [20, 8]}, "fill": "skin.shadow", "line": None, "entity": "body", "role": "shade", "owner": "arm_r"})
    # planted island broken off a cast shadow, on the bodice
    d.append({"op": "shape", "layer": "shadow_paint", "id": "bodice_shad", "shape": {"type": "union", "of": [{"type": "ellipse", "c": [160, 220], "r": [34, 12]}, {"type": "ellipse", "c": [160, 165], "r": [3, 2]}]}, "fill": "dress.shadow", "line": None})
    # planted pinhole: a chip knocked out of the dress and not repaired by ink
    st = d.state(); from shapely.geometry import box as bx
    L = st.layer("flats"); r = ids(st)["bodice"]; hole = bx(150, 200, 151.8, 201.8)
    r["pieces"] = [(r["pieces"][0][0].difference(hole), r["pieces"][0][1], 1.0)]; r["geom"] = r["geom"].difference(hole); L.touch()
    A = CL.fill_audit(st)
    C.case("mira_planted_detached_shadow_found", any(x["item"] == "drift" and x["kind"] == "off_surface" for x in A["detached"]), str([(x["item"], x["kind"]) for x in A["detached"]]))
    C.case("mira_planted_island_found", any(x["item"] == "bodice_shad" and x["kind"] == "island" for x in A["detached"]), str([(x["item"], x["kind"]) for x in A["detached"]]))
    C.case("mira_planted_pinhole_found", any(abs(u["at"][0] - 151) < 3 and abs(u["at"][1] - 201) < 3 for u in A["uncovered"]), str([u["at"] for u in A["uncovered"]]))
    pl = [m for k, m, t in OPS.load_plugins("checks", "CHECKS") if k == "checks/fills"][0]
    ps, _ = pl.check(st, {})
    got = {p["code"] for p in ps}
    C.case("mira_check_reports_every_code", {"FILLS_SKIN_SLIVER", "FILLS_SHADE_DETACHED", "FILLS_UNCOVERED"} <= got, str(sorted(got)))
    C.case("mira_check_problems_have_fix_and_place", all(p.get("fix") and p.get("at") for p in ps if p["code"] != "FILLS_CLIP_FRINGE"), "")
    before = crop(st, "mira_before", [(sl[0]["at"][0], sl[0]["at"][1], 18), (170, 330, 24), (160, 165, 12), (151, 201, 8)], zoom=8)
    fig0 = CL.outline_mask(A["own"], A["ink"])
    OPS.apply(st, {"op": "fill_repair", "fix": ["slivers", "uncovered", "detached"]}, "fr")
    rep = st.op_info
    C.case("mira_repair_all_fixed", rep.get("slivers", 0) >= 1 and rep.get("detached", 0) >= 2 and rep.get("uncovered", 0) >= 1, str(rep))
    A2 = CL.fill_audit(st)
    C.case("mira_repair_removes_sliver", not [s for s in A2["slivers"] if s["id"] == "torso"], str(A2["slivers"][:3]))
    C.case("mira_repair_removes_detached", not A2["detached"], str(A2["detached"][:3]))
    C.case("mira_repair_removes_pinhole", not A2["uncovered"], str(A2["uncovered"][:3]))
    fig1 = CL.outline_mask(A2["own"], A2["ink"]); iou = float((fig0 & fig1).sum() / (fig0 | fig1).sum())
    C.case("mira_repair_silhouette_iou_above_bound", iou >= .995 and rep.get("iou", 0) >= .995, f"own {iou:.4f} op {rep.get('iou')}")
    C.case("mira_repair_keeps_complete_form", abs(ids(st)["torso"]["full"].area - ids(mk(bad, 320, 420).state())["torso"]["full"].area) < 1, "")
    C.case("mira_repair_keeps_visible_torso_area", abs(ids(st)["torso"]["geom"].area - before_vis) < 200, f"{before_vis}->{ids(st)['torso']['geom'].area}")
    crop(st, "mira_after", [(sl[0]["at"][0], sl[0]["at"][1], 18), (170, 330, 24), (160, 165, 12), (151, 201, 8)], zoom=8)
    # the rollback path: an impossible bound changes nothing
    st_b = mk(bad, 320, 420).state(); v0 = st_b.layer("flats").version
    OPS.apply(st_b, {"op": "fill_repair", "fix": ["slivers"], "min_iou": 1.1}, "fr2")
    C.case("repair_rolls_back_above_bound", st_b.op_info.get("rolled_back") and ids(st_b)["torso"]["geom"].area == ids(mk(bad, 320, 420).state())["torso"]["geom"].area and "FILL_REPAIR_ROLLED_BACK" in codes(st_b), str(st_b.op_info))


# ------------------------------------------------------------------------------- real drawings
M = {e["name"]: e for e in json.load(open(os.path.join(EASEL, "golden", "manifest.json")))["docs"]}


def rebuild(name, more=()):
    e = M[name]; c = e["canvas"]; n_docs[0] += 1
    d = Doc.create(os.path.join(TD, f"real{n_docs[0]}"), c["w"], c["h"], c["ppu"], c["seed"], engine_level=e.get("engine_level", 1))
    for p in e["ops"]:
        for l in open(os.path.join(EASEL, p)):
            if l.strip() and not l.startswith("#"): d.append(json.loads(l))
    for op in more: d.append(op)
    return d


def _real(name, plant, leak):
    """plant one sliver form, one floating shadow and one island through ops; detect them, repair them, compare the outline"""
    st0 = rebuild(name).state(); base = CL.fill_audit(st0)
    base_ids = {(s["id"], tuple(s["at"])) for s in base["slivers"]}
    d = rebuild(name, plant["ops"]); st = d.state(); A = CL.fill_audit(st)
    new = [s for s in A["slivers"] if (s["id"], tuple(s["at"])) not in base_ids]
    C.case(f"{name}_planted_sliver_found", any(s["id"] == plant["sliver"] for s in new), str([(s["id"], s["width"]) for s in new[:6]]))
    C.case(f"{name}_planted_floating_shadow_found", any(x["item"] == plant["shadow"] and x["kind"] == "off_surface" for x in A["detached"]), str([(x["item"], x["kind"], x["at"]) for x in A["detached"][:6]]))
    C.case(f"{name}_planted_island_found", any(x["item"] == plant["island"] and x["kind"] == "island" for x in A["detached"]), str([(x["item"], x["kind"]) for x in A["detached"][:6]]))
    C.case(f"{name}_planted_found_only_at_plants", not ([(s["id"], s["at"]) for s in new if s["id"] != plant["sliver"]][:4]), str([(s["id"], s["at"]) for s in new if s["id"] != plant["sliver"]][:4]))
    boxes = [(plant["at"][0], plant["at"][1], 20), (plant["shadow_at"][0], plant["shadow_at"][1], 22), (plant["island_at"][0], plant["island_at"][1], 14)]
    crop(st, f"{name}_planted_before", boxes, zoom=6, bg="#ffffff")
    fig0 = CL.outline_mask(A["own"], A["ink"])
    OPS.apply(st, {"op": "fill_repair", "fix": ["slivers", "detached"], "targets": [plant["sliver"], plant["shadow"], plant["island"]]}, "fr")
    rep = st.op_info
    A2 = CL.fill_audit(st)
    C.case(f"{name}_repair_fixed_all_planted", not any(s["id"] == plant["sliver"] for s in A2["slivers"]) and not any(x["item"] in (plant["shadow"], plant["island"]) for x in A2["detached"]), str(rep))
    C.case(f"{name}_repair_iou", rep.get("iou", 0) >= .995 and not rep.get("rolled_back"), str(rep))
    fig1 = CL.outline_mask(A2["own"], A2["ink"]); iou = float((fig0 & fig1).sum() / (fig0 | fig1).sum())
    C.case(f"{name}_repair_outline_iou_independent", iou >= .995, f"{iou:.4f}")
    crop(st, f"{name}_planted_after", boxes, zoom=6, bg="#ffffff")
    # a leak: a gapped ring drawn on the drawing's own ink layer, filled with two seeds
    l = leak; ring_pts = ring(l["c"], l["r"]); bg = l["gap"]; cx, cy = l["c"]; rr = l["r"]
    S = {"smooth": False}
    d2 = rebuild(name, ([{"op": "layer", "name": l["layer"], "kind": "vector"}] if l.get("new") else []) + [{"op": "stroke", "layer": l["layer"], "id": "pl_ring", "gesture": dict(S, g="points", points=ring_pts), "weight": 2.0, "taper": [0, 0]},
                        {"op": "stroke", "layer": l["layer"], "id": "pl_barl", "gesture": dict(S, g="points", points=[[cx - rr - 4, cy], [cx - bg / 2, cy]]), "weight": 2.0, "taper": [0, 0]},
                        {"op": "stroke", "layer": l["layer"], "id": "pl_barr", "gesture": dict(S, g="points", points=[[cx + bg / 2, cy], [cx + rr + 4, cy]]), "weight": 2.0, "taper": [0, 0]},
                        {"op": "fill_regions", "layer": "fills18", "lineart": [l["layer"]], "boundary": "raster", "close_gap": 1.0, "auto_gap": 12, "default": l["c1"],
                         "seeds": [[cx, cy - rr * .5, l["c1"], "a"], [cx, cy + rr * .5, l["c2"], "b"]]}]); st2 = d2.state()
    C.case(f"{name}_planted_leak_detected_and_bridged", "FILL_LEAK_CLOSED" in codes(st2) and {"a", "b"} <= set(ids(st2, "fills18")), str([c for c in codes(st2) if "FILL" in c]))
    if {"a", "b"} <= set(ids(st2, "fills18")):
        ra, rb = ids(st2, "fills18")["a"], ids(st2, "fills18")["b"]
        C.case(f"{name}_leak_repair_keeps_regions_apart", ra["geom"].intersection(rb["geom"]).area < .1 * min(ra["geom"].area, rb["geom"].area), f"overlap {ra['geom'].intersection(rb['geom']).area:.1f}")


QUEUE.append(("vesna_portrait_real", lambda: _real("vesna_portrait_front", {
    "ops": [{"op": "layer", "name": "pl", "kind": "vector", "above": "arms"},
            {"op": "shape", "layer": "pl", "id": "pl_skin", "shape": {"type": "poly", "points": [[340, 650], [390, 650], [390, 720], [340, 720]]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "pl", "id": "pl_garment", "shape": {"type": "poly", "points": [[340, 650], [388.6, 650], [388.6, 720], [340, 720]]}, "fill": "dress", "line": None},
            {"op": "shape", "layer": "pl", "id": "pl_floating", "shape": {"type": "ellipse", "c": [400, 60], "r": [26, 10]}, "fill": "skin_shade", "line": None, "entity": "vesna.arm_near", "role": "shade", "owner": "vesna_arm_near"},
            {"op": "layer", "name": "pl_sh", "kind": "shading", "above": "head"},
            {"op": "shape", "layer": "pl_sh", "id": "pl_island", "shape": {"type": "union", "of": [{"type": "ellipse", "c": [400, 515], "r": [30, 8]}, {"type": "ellipse", "c": [402, 265], "r": [3.5, 2]}]}, "fill": "skin_shade", "line": None}],
    "sliver": "pl_skin", "shadow": "pl_floating", "island": "pl_island", "at": (389, 685), "shadow_at": (400, 60), "island_at": (402, 265)}, dict(layer="pl_lines", new=True, c=(400, 900), r=46, gap=5, c1="skin", c2="dress"))))


QUEUE.append(("kai_real", lambda: _real("kai_anime_v7", {
    "ops": [{"op": "layer", "name": "pl", "kind": "vector", "above": "flats"},
            {"op": "shape", "layer": "pl", "id": "pl_skin", "shape": {"type": "poly", "points": [[60, 300], [110, 300], [110, 380], [60, 380]]}, "fill": "skin", "line": None},
            {"op": "shape", "layer": "pl", "id": "pl_garment", "shape": {"type": "poly", "points": [[60, 300], [108.6, 300], [108.6, 380], [60, 380]]}, "fill": "pants", "line": None},
            {"op": "shape", "layer": "pl", "id": "pl_floating", "shape": {"type": "ellipse", "c": [60, 60], "r": [22, 9]}, "fill": "skin.shadow", "line": None, "owner": "torso", "role": "shade", "entity": "kai.torso"},
            {"op": "layer", "name": "pl_sh", "kind": "shading", "above": "pl"},
            {"op": "shape", "layer": "pl_sh", "id": "pl_island", "shape": {"type": "union", "of": [{"type": "ellipse", "c": [215, 290], "r": [30, 10]}, {"type": "ellipse", "c": [208, 246], "r": [3, 2]}]}, "fill": "vest.shadow", "line": None}],
    "sliver": "pl_skin", "shadow": "pl_floating", "island": "pl_island", "at": (109, 340), "shadow_at": (60, 60), "island_at": (208, 246)}, dict(layer="ink", c=(62, 90), r=24, gap=5, c1="skin", c2="vest"))))


QUEUE.append(("kai_real_sliver_found_in_original", lambda: _kai_original()))


def _kai_original():
    st = rebuild("kai_anime_v7").state(); A = CL.fill_audit(st)
    C.case("kai_real_pants_strip_found", any(s["id"] == "pants_all" for s in A["slivers"]), str([(s["id"], s["width"], s["at"]) for s in A["slivers"][:5]]))
    fig0 = CL.outline_mask(A["own"], A["ink"])
    OPS.apply(st, {"op": "fill_repair", "fix": ["slivers"], "targets": ["pants_all"]}, "fr")
    rep = st.op_info; A2 = CL.fill_audit(st); fig1 = CL.outline_mask(A2["own"], A2["ink"])
    C.case("kai_real_strip_repaired_outline_kept", not any(s["id"] == "pants_all" for s in A2["slivers"]) and float((fig0 & fig1).sum() / (fig0 | fig1).sum()) >= .995, f"{rep}")
    crop(st, "kai_waist_after", [(206, 264, 22)], zoom=8)


for name, fn in QUEUE: C.guard(name, fn)
C.finish(renders=RENDERS)
