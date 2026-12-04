#!/usr/bin/env python3
"""Phase 21, colour design and management: linked palettes, roles, studies, warm-cool, saturation hierarchy, value grouping, surface vs illumination, vector gradients,
clip groups without fringe, linear-light compositing behind engine_level, profiles, gamut checks, material-preserving palette edits. Planted defects included.
Renders go to the folder printed as "renders"; read those images, the numbers cannot judge them."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, ops as OPS, render as R, colourmgmt as CM, depend, export as EX  # noqa: E402
from core import BadOp, Doc  # noqa: E402
from PIL import Image, ImageCms  # noqa: E402
import importlib.util  # noqa: E402

core.ENGINE_LEVEL = 2      # level 2 documents exist only once the lead bumps it; every doc here names its level
C = Cases("easel.test_colourmgmt")
TD = scratch("easel_colourmgmt_")
RENDERS = os.environ.get("EASEL_COLOUR_RENDERS") or os.path.join(TD, "renders")
os.makedirs(RENDERS, exist_ok=True)
n = [0]
_spec = importlib.util.spec_from_file_location("colour_mgmt_check", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checks", "colour_mgmt.py"))
CK = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(CK)


def mk(ops=(), w=200, h=200, ppu=2, level=1):
    n[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 3, engine_level=level)
    for op in ops: d.append(op)
    return d


def layer(name, kind="vector", **kw): return dict({"op": "layer", "name": name, "kind": kind}, **kw)
def disc(i, L, c, r, fill, **kw): return dict({"op": "shape", "id": i, "layer": L, "shape": {"type": "ellipse", "c": c, "r": r}, "fill": fill}, **kw)
def rect(i, L, xywh, fill): return {"op": "shape", "id": i, "layer": L, "shape": {"type": "rect", "xywh": xywh}, "fill": fill}
def px(pm, st, x, y): return pm[int(y * st.ppu), int(x * st.ppu)]
def codes(st): return [p["code"] for p in st.op_problems]
def replay_codes(st): return [q["code"] for r in getattr(st, "replayed", []) for q in r["problems"]]
def chk(st, **ctx): return CK.check(st, ctx)
def chk_codes(st, **ctx): return [p["code"] for p in chk(st, **ctx)[0]]
FULL = {"poly": [[0, 0], [200, 0], [200, 200], [0, 200]]}
PAL = {"op": "palette_set", "label": "pal", "name": "s", "colors": {"sky": {"local": "#3f6fb0", "material": "sky", "role": "background"}, "coat": {"local": "#a33a3a", "material": "cloth", "role": "main"},
                                                                     "skin": {"local": "#e8b894", "material": "skin", "role": "main"}, "gem": {"local": "#17a589", "material": "jewel", "role": "accent"}}}


def scene(level=1, extra=()):
    return mk([PAL, layer("bg"), {"op": "gradient_fill", "id": "skyg", "layer": "bg", "region": FULL, "gradient": {"angle": 90, "stops": [[0, "sky.deep"], [1, "sky.light"]]}},
               layer("fg"), disc("body", "fg", [100, 130], [40, 55], "coat"), disc("head", "fg", [100, 55], [26, 28], "skin"), disc("gemd", "fg", [100, 125], [7, 7], "gem"), *extra], level=level)


def t_palette():
    d = mk([{"op": "palette_set", "label": "pal", "name": "s", "colors": {"coat": {"local": "#a33a3a", "material": "cloth", "accent": "complement"}, "trim": {"of": "coat", "hue": 60, "value": 1.1}}}, layer("a"), disc("t", "a", [50, 50], [20, 20], "trim")])
    st = d.state()
    C.case("linked_entry_derives_from_parent", abs(CM.oklch(st.palette["trim"]["base"])[2] - (CM.oklch(st.palette["coat"]["base"])[2] + 60)) < 3, st.palette["trim"]["base"])
    C.case("accent_tone_resolves", st.pal.get("coat.accent") == st.palette["coat"]["accent"] and st.pal.get("coat.accent") != st.pal.get("coat"))
    trim0 = st.palette["trim"]["base"]
    r = depend.update(d, {"target": "pal", "set": {"colors": {"coat": {"local": "#2b5fa0", "material": "cloth"}}}})
    st2 = d.state()
    C.case("update_propagates_to_linked_entry_and_item", r["result"] != "FAIL" and st2.palette["trim"]["base"] != trim0 and "t" in r["impact"]["items_changed"], r.get("impact"))
    for name, bad, code in (("cycle", {"a": {"of": "b"}, "b": {"of": "a"}}, "cycle"), ("bad_role", {"a": {"local": "#123456", "role": "hero"}}, "role"), ("no_local", {"a": {"material": "cloth"}}, "needs")):
        try: mk([{"op": "palette_set", "name": "x", "colors": bad}]).state(); C.case(f"refuses_{name}", False)
        except BadOp as e: C.case(f"refuses_{name}", code in str(e), str(e))
    d = mk([{"op": "palette_set", "name": "sch", "scheme": {"name": "moss", "base": "#51800e", "type": "split"}}, {"op": "palette_set", "name": "b", "book": {"kind": "emotion", "name": "fear", "case": 1}, "names": ["w1", "w2", "w3", "w4", "w5"], "roles": {"w5": "accent"}},
            {"op": "palette_set", "name": "mb", "book": {"kind": "manga_big", "name": "fall"}, "names": ["f1", "f2"]}, {"op": "palette_set", "name": "seed", "seed": {"kind": "emotion", "base": ["#dde0f5", "#3a4066"], "accent": ["#f0a030"]}, "names": ["s1", "s2", "s3"]}])
    st = d.state(); M = st.colour_model
    C.case("scheme_book_seed_routes", {"moss", "moss_split1", "w1", "w5", "f1", "s3"} <= set(st.palette) and M["entries"]["moss_split1"]["role"] == "subordinate" and M["entries"]["w5"]["role"] == "accent" and M["entries"]["s3"]["role"] == "accent", list(st.palette))


def t_cross_link():
    # two names, same hex: a legacy palette op crosses them; palette_edit keeps them apart
    base = [{"op": "palette", "colors": {"a": "#884444", "b": "#884444"}}, layer("l"), disc("ia", "l", [50, 50], [20, 20], "a"), disc("ib", "l", [120, 50], [20, 20], "b")]
    d = mk(base + [{"op": "palette", "colors": {"a": "#2255aa"}}]); st = d.state(); pa = st.find_item("ia")[1]["pieces"][0][1]; pb = st.find_item("ib")[1]["pieces"][0][1]
    C.case("planted_legacy_palette_crosslinks", pa == pb, (pa, pb))
    d = mk(base + [{"op": "palette_edit", "names": ["a"], "hue": 170, "keep_materials": False}]); st = d.state(); pa = st.find_item("ia")[1]["pieces"][0][1]; pb = st.find_item("ib")[1]["pieces"][0][1]
    C.case("palette_edit_keeps_identity", pa != pb and pb == st.palette["b"] if isinstance(st.palette["b"], str) else pb == "#884444", (pa, pb, st.palette["b"]))


def t_roles():
    d = scene(); st = d.state(); pm = R.composite(st)
    rep = CM.roles_report(st); C.case("roles_per_layer", rep["fg"].get("local") == ["coat", "gem", "skin"] or "coat" in rep["fg"].get("local", []) , rep)
    d = mk([PAL, {"op": "entity", "id": "hero", "kind": "character"}, layer("fg"), dict(disc("b", "fg", [100, 100], [40, 40], "coat"), entity="hero", role="base"), dict(disc("s", "fg", [110, 110], [20, 20], "coat.shadow"), entity="hero", role="shade"), dict(disc("g", "fg", [100, 90], [6, 6], "gem"), entity="hero", role="base")])
    st = d.state(); rep = CM.roles_report(st); e = rep.get("hero", {})
    C.case("roles_per_entity", e.get("local") == ["coat"] and e.get("shadow") == ["coat"] and e.get("accent") == ["gem"], rep)
    t = CM.entry_table(st, R.composite(st)); C.case("entry_table_has_share", next(x for x in t if x["name"] == "coat")["share"] > 0.05, t)


def t_palette_edit_materials():
    ops = [{"op": "palette_set", "label": "pal", "name": "s", "colors": {"skin": {"local": "#d7a077", "material": "skin"}, "cloth": {"local": "#a06a3c", "material": "cloth"}, "hair": {"local": "#3c2b24", "material": "hair"}}}, layer("l"), disc("c", "l", [60, 60], [30, 30], "cloth"), disc("s", "l", [130, 60], [30, 30], "skin")]
    edit = {"op": "palette_edit", "hue": 0, "sat": 1.1, "value": 1.25}
    st = mk(ops + [edit]).state()
    C.case("protected_skin_unchanged", st.palette["skin"]["base"] == "#d7a077", st.palette["skin"])
    C.case("edit_moves_other_materials", st.palette["cloth"]["base"] != "#a06a3c", st.palette["cloth"])
    d1 = CM.lab_de(st.palette["skin"]["base"], st.palette["cloth"]["base"])
    st2 = mk(ops + [dict(edit, keep_materials=False)]).state()
    d2 = CM.lab_de(st2.palette["skin"]["base"], st2.palette["cloth"]["base"])
    C.case("guard_keeps_materials_apart", d1 >= CM.MATERIAL_DE - 1e-6 and d2 < d1, (d1, d2))
    nudge = CM.edit_entries(mk(ops).state(), edit)[1]
    C.case("guard_reports_softening", bool(nudge.get("nudged")), nudge)
    C.case("merged_materials_warned", "COLOUR_MATERIALS_MERGED" in chk_codes(st2), chk_codes(st2))
    C.case("guarded_edit_no_merge_warning", "COLOUR_MATERIALS_MERGED" not in chk_codes(st), chk_codes(st))
    rel = lambda s: CM.L_star(s.palette["cloth"]["shadow"]) < CM.L_star(s.palette["cloth"]["base"]) < CM.L_star(s.palette["cloth"]["light"])
    C.case("edit_keeps_ramp_order", rel(st), st.palette["cloth"])


def t_gradient():
    d = mk([PAL, layer("bg"), {"op": "gradient_fill", "id": "sk", "layer": "bg", "region": FULL, "gradient": {"angle": 90, "stops": [[0, "sky.deep"], [0.6, "#d68a6a"], [1, "sky.light", 0.9]], "steps": 16}}])
    st = d.state(); n0 = len(mk([PAL]).state().palette); pm = R.composite(st)
    C.case("no_palette_registration", len(st.palette) == n0, len(st.palette))
    it = st.find_item("sk")[1]; C.case("one_gradient_many_stops", len(it["paint"]["stops"]) > 30 and it["pieces"][0][1].startswith("#"), len(it["paint"]["stops"]))
    C.case("flat_stand_in_for_old_code", it["pieces"][0][1] != "#000000" and len(st.palette) == n0)
    svg = R.items_svg(st, [it]); C.case("svg_has_one_gradient", svg.count("<linearGradient") == 1 and 'url(#pg_sk)' in svg, svg[:200])
    top, bot = px(pm, st, 100, 3), px(pm, st, 100, 197)
    C.case("gradient_runs_top_to_bottom", abs(CM.L_star(pen_hex(top)) - CM.L_star(st.pal.get("sky.deep"))) < 8 and bot[3] < 0.95 and top[0] != bot[0], (top, bot))
    r = depend.update(d, {"target": "pal", "set": {"colors": {"sky": {"local": "#b06030", "material": "sky", "role": "background"}}}})
    C.case("palette_update_recolours_gradient", r["result"] != "FAIL" and "sk" in r["impact"]["items_changed"], r.get("impact"))
    d2 = mk([PAL, layer("bg"), {"op": "gradient_fill", "id": "rg", "layer": "bg", "region": FULL, "gradient": {"type": "radial", "center": [100, 100], "r": 90, "stops": [[0, "#ffffff"], [1, "#000000"]], "interp": "srgb"}}]); st = d2.state(); pm = R.composite(st)
    C.case("radial_user_space", px(pm, st, 100, 100)[0] > px(pm, st, 100, 180)[0] + 0.3, (px(pm, st, 100, 100), px(pm, st, 100, 180)))
    d3 = mk([PAL, layer("bg"), {"op": "gradient_fill", "id": "ev", "layer": "bg", "region": FULL, "gradient": {"sky": "evening"}}]); st = d3.state(); pm = R.composite(st)
    C.case("book_sky_preset_orders_dark_to_light", CM.L_star(pen_hex(px(pm, st, 100, 2))) < CM.L_star(pen_hex(px(pm, st, 100, 197))) and len(st.palette) == n0)
    svg_ex = EX.vector_svg(st, None, layered=False, rasters=False)[0]
    C.case("svg_export_bakes_to_plain_paths", "linearGradient" not in svg_ex and "url(#" not in svg_ex and svg_ex.count("<path") > 20, svg_ex[:200])
    import critique
    sp = os.path.join(TD, "lint.svg"); open(sp, "w").write(svg_ex)
    lint = critique.lint(sp, st.pal.colors()); C.case("baked_export_passes_pen_lint", not [p for p in lint["problems"] if p["code"] == "COMPAT"], lint["problems"][:3])
    C.case("planted_baked_bands_are_off_the_locked_palette", any(p["code"] == "PALETTE_OFF" for p in lint["problems"]), lint["problems"][:1])
    lint2 = critique.lint(sp, list(st.pal.colors()) + CM.paint_colours(st)); C.case("paint_colours_covers_the_bands", not [p for p in lint2["problems"] if p["code"] == "PALETTE_OFF"], lint2["problems"][:2])
    native = R.composite(st); baked = R.svg_to_premult('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">' + R.item_group(st.find_item("ev")[1]) + "</svg>", st.W, st.H, st.ppu)
    C.case("baked_matches_native_within_a_step", float(np.abs(native - baked).max()) < 0.04, float(np.abs(native - baked).max()))
    d5 = mk([PAL, layer("bg"), {"op": "gradient_fill", "id": "gl", "layer": "bg", "region": FULL, "gradient": {"type": "radial", "center": [100, 100], "r": 80, "stops": [[0, "#ffffff", 1.0], [1, "#ffffff", 0.0]]}}]); st5 = d5.state()
    bd = R.svg_to_premult('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">' + R.item_group(st5.find_item("gl")[1]) + "</svg>", st5.W, st5.H, st5.ppu); nat = R.composite(st5)
    C.case("baked_alpha_radial_close_to_native", float(np.abs(bd[..., 3] - nat[..., 3]).max()) < 0.05, float(np.abs(bd[..., 3] - nat[..., 3]).max()))
    for name, g in (("one_stop", {"stops": [[0, "#000000"]]}), ("bad_t", {"stops": [[0, "#000000"], [2, "#ffffff"]]}), ("bad_interp", {"stops": [[0, "#000000"], [1, "#ffffff"]], "interp": "cubic"})):
        try: mk([layer("bg"), {"op": "gradient_fill", "id": "x", "layer": "bg", "region": FULL, "gradient": g}]).state(); C.case(f"refuses_{name}", False)
        except BadOp: C.case(f"refuses_{name}", True)
    d4 = Doc(d.path); C.case("gradient_survives_reopen", "paint" in d4.state().find_item("sk")[1])
    mid = CM.gradient_stops([(0, np.array([1., 0, 0]), 1), (1, np.array([0, 1., 0]), 1)], "oklab")[8][1]
    sr = CM.gradient_stops([(0, np.array([1., 0, 0]), 1), (1, np.array([0, 1., 0]), 1)], "srgb", 16)[8][1]
    C.case("oklab_keeps_midpoint_lighter_than_srgb_mix", CM.L_star(mid) > CM.L_star(sr), (mid, sr))


def pen_hex(c): from core import pen; return pen.to_hex(np.clip(np.asarray(c[:3], float), 0, 1))


def t_clip_and_linear():
    ops = [PAL, layer("b"), disc("base", "b", [100, 100], [60, 60], "coat"), layer("cl", clip=True, blend="multiply"), rect("r", "cl", [0, 0, 200, 200], "gem")]
    d1 = mk(ops, level=1); d2 = mk(ops, level=2)
    s1 = d1.state(); s2 = d2.state(); p1 = R.composite(s1); p2 = R.composite(s2)
    bb = R.layer_buffer(s2, s2.layer("b"))[..., 3]
    edge = (bb > 0.2) & (bb < 0.8)
    C.case("planted_level1_fringe_exists", float((p1[..., 3] - bb)[edge].max()) > 0.08, float((p1[..., 3] - bb)[edge].max()))
    C.case("level2_clip_applies_coverage_once", float(np.abs(p2[..., 3] - bb)[edge].max()) < 1e-3, float(np.abs(p2[..., 3] - bb)[edge].max()))
    C.case("level1_unaffected_by_v2_path", float(np.abs(p1 - R.composite(s1)).max()) == 0)
    inner = bb > 0.999
    C.case("interior_same_on_both_levels", float(np.abs(p1 - p2)[..., :3][inner].max()) < 2e-3, float(np.abs(p1 - p2)[..., :3][inner].max()))
    # base opacity applies to the clip group; a clip with no base; an erasing clip
    s = mk([PAL, layer("b", opacity=0.5), disc("bs", "b", [100, 100], [60, 60], "coat"), layer("cl", clip=True), rect("rr", "cl", [0, 0, 200, 200], "gem")], level=2).state(); pm = R.composite(s)
    C.case("base_opacity_applies_to_group", abs(float(px(pm, s, 100, 100)[3]) - 0.5) < 0.02, px(pm, s, 100, 100))
    s = mk([PAL, layer("cl", clip=True), rect("rr", "cl", [20, 20, 40, 40], "gem")], level=2).state(); C.case("clip_without_base_paints_normally", abs(float(px(R.composite(s), s, 30, 30)[3]) - 1) < 1e-3)
    # linear light: expected values
    white, grey = [{"op": "palette", "colors": {"w": "#ffffff", "g": "#808080", "k": "#000000"}}], [layer("bg"), rect("a", "bg", [0, 0, 200, 200], "k")]
    s = mk(white + [layer("bg"), rect("a", "bg", [0, 0, 200, 200], "g"), layer("gl", blend="add"), rect("b", "gl", [0, 0, 200, 200], "g"), {"op": "light_layer", "layer": "gl", "space": "linear"}], level=2).state(); pm = R.composite(s)
    expect = float(R.linear_to_srgb(2 * R.srgb_to_linear(0x80 / 255)))
    C.case("linear_add_expected", abs(float(px(pm, s, 100, 100)[0]) - expect) < 0.01, (px(pm, s, 100, 100), expect))
    s1 = mk(white + [layer("bg"), rect("a", "bg", [0, 0, 200, 200], "g"), layer("gl", blend="add"), rect("b", "gl", [0, 0, 200, 200], "g"), {"op": "light_layer", "layer": "gl", "space": "linear"}], level=1).state(); pm1 = R.composite(s1)
    C.case("linear_gated_off_at_level1", abs(float(px(pm1, s1, 100, 100)[0]) - min(1.0, 2 * 0x80 / 255)) < 0.01 and "COLOUR_LINEAR_NEEDS_LEVEL" in replay_codes(s1), px(pm1, s1, 100, 100))
    s = mk([{"op": "palette", "colors": {"g": "#808080", "w": "#ffffff"}}, {"op": "colour_space", "working": "linear"}, layer("bg"), rect("a", "bg", [0, 0, 200, 200], "w"), layer("t", opacity=0.5), rect("b", "t", [0, 0, 200, 200], "g")], level=2).state(); pm = R.composite(s)
    e2 = float(R.linear_to_srgb(0.5 * R.srgb_to_linear(0x80 / 255) + 0.5))
    C.case("linear_working_space_expected", abs(float(px(pm, s, 100, 100)[0]) - e2) < 0.01, (px(pm, s, 100, 100), e2))
    s = mk([{"op": "palette", "colors": {"g": "#808080"}}, layer("bg"), rect("a", "bg", [0, 0, 200, 200], "g"), layer("m", blend="multiply"), rect("b", "m", [0, 0, 200, 200], "g"), {"op": "light_layer", "layer": "m", "space": "linear"}], level=2).state(); pm = R.composite(s)
    e3 = float(R.linear_to_srgb(R.srgb_to_linear(0x80 / 255) ** 2)); C.case("linear_multiply_expected", abs(float(px(pm, s, 100, 100)[0]) - e3) < 0.01, (px(pm, s, 100, 100), e3))


def t_illumination():
    ops = [PAL, layer("flats", "fill"), {"op": "shape", "id": "bodyf", "layer": "flats", "shape": {"type": "ellipse", "c": [100, 100], "r": [60, 70]}, "fill": "coat"}, layer("shade"), disc("sh", "shade", [120, 120], [40, 50], "coat.shadow"),
           {"op": "illumination", "label": "illum", "id": "illum", "base": "flats", "sources": ["shade"], "key": {"color": "#ffe9c8"}, "ambient": {"color": "#8090c0", "level": 0.8}}]
    d = mk(ops); st = d.state(); pm = R.composite(st); L = st.layer("illum")
    C.case("illum_layer_is_clipped_multiply", L.blend == "multiply" and L.clip and st.layer("shade").visible is False, L.blend)
    surf0 = R.layer_buffer(st, st.layer("flats")).copy()
    lit = px(pm, st, 70, 80); coat = np.array(R.pen._hex(st.pal.get("coat")), float)
    C.case("lit_area_equals_surface_times_key", np.abs(lit[:3] - coat * np.array(R.pen._hex("#ffe9c8"), float)).max() < 0.02, lit)
    r = depend.update(d, {"target": "illum", "set": {"key": {"color": "#c0d0ff", "level": 0.9}}})
    st2 = d.state(); pm2 = R.composite(st2)
    C.case("relight_changes_composite", r["result"] != "FAIL" and float(np.abs(pm2 - pm).max()) > 0.1, r.get("result"))
    C.case("relight_leaves_surface_unchanged", np.array_equal(R.layer_buffer(st2, st2.layer("flats")), surf0))
    C.case("relight_in_shadow_uses_ambient", abs(float(px(pm2, st2, 120, 120)[0]) - float(px(pm, st, 120, 120)[0])) < 0.05, (px(pm2, st2, 120, 120), px(pm, st, 120, 120)))
    R.to_image(pm, bg="#ffffff").save(os.path.join(RENDERS, "illum_a.png")); R.to_image(pm2, bg="#ffffff").save(os.path.join(RENDERS, "illum_b.png"))


def t_studies():
    d = mk([PAL, layer("bg"), {"op": "gradient_fill", "id": "skyg", "layer": "bg", "region": FULL, "gradient": {"angle": 90, "stops": [[0, "sky.deep"], [1, "sky.light"]]}}, layer("fg"), disc("body", "fg", [100, 130], [40, 55], "coat"), disc("head", "fg", [100, 55], [26, 28], "skin"), disc("gemd", "fg", [100, 125], [7, 7], "gem")])
    head0 = d.head
    r = CM.studies(d, [{"name": "fear", "source": {"kind": "emotion", "name": "fear", "case": 1}}, {"name": "joy", "source": {"kind": "emotion", "name": "joy", "case": 1}}, {"name": "night", "source": {"kind": "world", "name": "night"}}], os.path.join(RENDERS, "studies"), name="scene")
    C.case("three_studies_on_a_sheet", len(r["studies"]) == 3 and os.path.exists(r["sheet"]), r["sheet"])
    C.case("original_untouched", d.head == head0 and d.state().palette["coat"]["base"] == CM.pen.to_hex(CM.pen._hex("#a33a3a")))
    C.case("studies_keep_value_design", all(s["value_vs_base"]["corr"] >= CM.VALUE_CORR_MIN for s in r["studies"]), [s["value_vs_base"] for s in r["studies"]])
    C.case("skin_stays_skin", all(CM.lab_de(s["colours"]["skin"], PAL["colors"]["skin"]["local"]) < 25 for s in r["studies"]), [s["colours"]["skin"] for s in r["studies"]])
    C.case("hues_really_differ", len({s["colours"]["coat"] for s in r["studies"]}) == 3, [s["colours"]["coat"] for s in r["studies"]])
    r2 = CM.studies(d, [{"name": "free", "source": {"kind": "emotion", "name": "joy", "case": 1}, "keep_values": False}], os.path.join(RENDERS, "studies"), name="free", keep_values=False)
    C.case("planted_free_values_lose_the_design", r2["studies"][0]["value_vs_base"]["corr"] < r["studies"][1]["value_vs_base"]["corr"] or r2["studies"][0]["value_vs_base"]["mean_dl"] > r["studies"][1]["value_vs_base"]["mean_dl"], r2["studies"][0]["value_vs_base"])
    a = r["studies"][0]["adopt"]; res = depend.update(d, dict(a))
    C.case("study_can_be_adopted_with_update", res["result"] != "FAIL" and d.state().palette["coat"]["base"] == r["studies"][0]["colours"]["coat"], res.get("result"))


def t_values():
    a = np.zeros((40, 40, 4), np.float32); b = a.copy(); a[..., 3] = 1; b[..., 3] = 1
    a[:20] = [0.2, 0.3, 0.8, 1]; a[20:] = [0.9, 0.5, 0.2, 1]
    b[:20] = [0.2, 0.3, 0.8, 1]; b[20:] = [0.2, 0.3, 0.8, 1]
    c = CM.value_compare(a, a); C.case("identical_value_compare", c["corr"] > 0.999, c)
    vg, lab, _ = CM.value_groups(a); C.case("value_groups_shares_sum", abs(sum(vg.values()) - 1) < 0.01, vg)
    C.case("value_study_makes_grey", np.asarray(CM.value_study(a))[0, 0, 0] == np.asarray(CM.value_study(a))[0, 0, 1])
    C.case("different_value_designs_differ", CM.value_compare(a, b)["mean_dl"] > 5, CM.value_compare(a, b))


def t_warm_cool_checks():
    # planted: equal warm and cool areas, no leader
    s = mk([{"op": "palette_set", "name": "p", "colors": {"w": {"local": "#c86428", "role": "main"}, "c": {"local": "#2864c8", "role": "main"}}}, layer("a"), rect("a1", "a", [0, 0, 100, 200], "w"), rect("a2", "a", [100, 0, 100, 200], "c")]).state()
    C.case("planted_temp_tie_warned", "COLOUR_TEMP_BALANCE" in chk_codes(s), chk_codes(s))
    s = mk([{"op": "palette_set", "name": "p", "colors": {"w": {"local": "#c86428", "role": "main"}, "c": {"local": "#2864c8", "role": "subordinate"}}}, layer("a"), rect("a1", "a", [0, 0, 170, 200], "w"), rect("a2", "a", [170, 0, 30, 200], "c")]).state()
    C.case("warm_lead_ok", "COLOUR_TEMP_BALANCE" not in chk_codes(s), chk(s)[1])
    # saturation hierarchy
    s = mk([{"op": "palette_set", "name": "p", "colors": {"m": {"local": "#d02020", "role": "main"}, "ac": {"local": "#a89888", "role": "accent"}}}, layer("a"), rect("a1", "a", [0, 0, 200, 200], "m"), rect("a2", "a", [90, 90, 20, 20], "ac")]).state()
    C.case("planted_dull_accent_warned", "COLOUR_SAT_HIERARCHY" in chk_codes(s), chk_codes(s))
    s = mk([{"op": "palette_set", "name": "p", "colors": {"m": {"local": "#a89888", "role": "main"}, "bgc": {"local": "#d02020", "role": "background"}}}, layer("a"), rect("a1", "a", [0, 0, 200, 200], "bgc"), rect("a2", "a", [60, 60, 80, 80], "m")]).state()
    C.case("planted_loud_background_warned", "COLOUR_SAT_HIERARCHY" in chk_codes(s), chk_codes(s))
    s = mk([{"op": "palette_set", "name": "p", "colors": {"m": {"local": "#7a8b9c", "role": "main"}, "ac": {"local": "#e23", "role": "accent"}}}, layer("a"), rect("a1", "a", [0, 0, 200, 200], "m"), rect("a2", "a", [20, 20, 160, 160], "ac")]).state()
    C.case("planted_oversized_accent_warned", "COLOUR_ROLE_PROPORTION" in chk_codes(s), (chk_codes(s), chk(s)[1].get("colour_mgmt", {}).get("role_shares")))
    s = mk([{"op": "palette_set", "name": "p", "colors": {"m": {"local": "#7a8b9c", "role": "main"}, "ac": {"local": "#e23", "role": "accent"}}}, layer("a"), rect("a1", "a", [0, 0, 200, 200], "m"), rect("a2", "a", [170, 170, 20, 20], "ac")]).state()
    C.case("planted_focal_not_chromatic_warned", "COLOUR_SAT_HIERARCHY" in chk_codes(s, focal=(40, 40)), chk_codes(s, focal=(40, 40)))
    C.case("focal_on_accent_ok", "COLOUR_SAT_HIERARCHY" not in chk_codes(s, focal=(180, 180)), chk_codes(s, focal=(180, 180)))
    # equal value edge
    s = mk([{"op": "palette_set", "name": "p", "colors": {"a": {"local": "#b0553a", "material": "cloth"}, "b": {"local": "#3f8a92", "material": "metal"}}}, layer("f", "fill"), {"op": "shape", "id": "x", "layer": "f", "shape": {"type": "rect", "xywh": [0, 0, 100, 100]}, "fill": "a"}]).state()
    from shapely.geometry import box
    it = s.find_item("x")[1]; it["kind"] = "region"; it["geom"] = box(0, 0, 100, 100); L = s.layer("f")
    a_l, b_l = CM.L_star(s.pal.get("a")), CM.L_star(s.pal.get("b"))
    it2 = dict(it, id="y", geom=box(100, 0, 200, 100), pieces=[(box(100, 0, 200, 100), s.pal.get("b"), 1.0)]); L.items.append(it2); L.touch()
    C.case("equal_value_edge", ("COLOUR_EQUAL_VALUE_EDGE" in chk_codes(s)) == (abs(a_l - b_l) < CM.LIEBMANN_DL), (a_l, b_l, chk_codes(s)))
    s = mk([{"op": "palette", "colors": {"a": "#884444"}}, layer("l"), disc("i", "l", [50, 50], [20, 20], "a")]).state()
    C.case("unannotated_drawing_not_checked", chk(s) == ([], {}), chk(s))


def t_profiles_gamut():
    d = mk([PAL, layer("bg"), rect("a", "bg", [0, 0, 200, 200], "coat")]); st = d.state(); pm = R.composite(st)
    for prof, ext in (("srgb", "png"), ("display-p3", "png"), ("display-p3", "tif"), ("srgb", "jpg")):
        p = os.path.join(TD, f"out_{prof}.{ext}"); v = CM.save_profiled(pm, p, prof)
        C.case(f"tag_read_back_{prof}_{ext}", v["tag_ok"] and Image.open(p).info.get("icc_profile"), v)
    p3 = ImageCms.ImageCmsProfile(__import__("io").BytesIO(CM.icc_bytes("display-p3")))
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    grid = np.array([[(r, g, b) for b in (0, 96, 200, 255)] for r in (0, 128, 255) for g in (0, 128, 255)], np.uint8).reshape(-1, 1, 3)
    img = Image.fromarray(grid, "RGB"); tr = ImageCms.buildTransformFromOpenProfiles(srgb, p3, "RGB", "RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
    out = np.asarray(ImageCms.applyTransform(img, tr), float); mine = CM.convert_pm(np.concatenate([grid / 255.0, np.ones(grid.shape[:2] + (1,))], -1).astype(np.float32), "display-p3")[..., :3] * 255
    C.case("our_p3_matches_lcms_transform", float(np.abs(out - mine).max()) <= 3.0, float(np.abs(out - mine).max()))
    mac = "/System/Library/ColorSync/Profiles/Display P3.icc"
    if os.path.exists(mac):
        tr2 = ImageCms.buildTransformFromOpenProfiles(srgb, ImageCms.getOpenProfile(mac), "RGB", "RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        C.case("our_p3_matches_system_profile", float(np.abs(np.asarray(ImageCms.applyTransform(img, tr2), float) - out).max()) <= 3.0)
    d = mk([{"op": "palette_set", "name": "p", "colors": {"neon": {"p3": [0.0, 1.0, 0.1], "material": "cloth"}}}, layer("a"), rect("r", "a", [0, 0, 200, 200], "neon")]); st = d.state()
    C.case("planted_out_of_gamut_warned_at_op", "COLOUR_OUT_OF_GAMUT" in replay_codes(st), replay_codes(st))
    ec = CM.export_check(st); C.case("out_of_gamut_warned_at_export", any(p["code"] == "COLOUR_OUT_OF_GAMUT" for p in ec["problems"]), ec["problems"])
    C.case("out_of_gamut_in_check_too", "COLOUR_OUT_OF_GAMUT" in chk_codes(st), chk_codes(st))
    C.case("inside_sRGB_no_gamut_warning", "COLOUR_OUT_OF_GAMUT" not in replay_codes(mk([{"op": "palette_set", "name": "p", "colors": {"a": {"p3": [0.5, 0.5, 0.5]}}}]).state()))
    d = mk([{"op": "palette", "colors": {"b": "#0000ff", "m": "#8a8a70"}}, {"op": "colour_space", "output": "cmyk"}, layer("a"), rect("r", "a", [0, 0, 200, 200], "b")]); st = d.state()
    if os.path.exists(CM.CMYK_PROFILE):
        g = CM.gamut_report(R.composite(st), "cmyk"); C.case("planted_blue_outside_cmyk", g["out_of_gamut"] > 0.5, g)
        ec = CM.export_check(st, "cmyk"); C.case("cmyk_gamut_export_warned", any(p["code"] == "COLOUR_GAMUT_EXPORT" for p in ec["problems"]), ec["problems"])
        st2 = mk([{"op": "palette", "colors": {"m": "#8a8a70"}}, layer("a"), rect("r", "a", [0, 0, 200, 200], "m")]).state()
        C.case("neutral_inside_cmyk", CM.gamut_report(R.composite(st2), "cmyk")["out_of_gamut"] < 0.01)


def t_mixed_raster():
    base = [{"op": "palette_set", "label": "pal", "name": "s", "colors": {"paint": {"local": "#c05030", "material": "cloth"}}}, layer("r", "raster"),
            {"op": "paint", "layer": "r", "gesture": {"g": "points", "smooth": False, "points": [[30, 100], [170, 100]]}, "brush": "round", "size": 14, "color": "paint"},
            layer("v"), disc("c", "v", [100, 40], [20, 20], "paint")]
    d = mk(base); st = d.state(); pm0 = R.composite(st); raster0 = float(st.layer("r").px[..., 3].sum())
    C.case("raster_was_painted", raster0 > 10, raster0)
    new = CM.edit_update_set(st, {"names": ["paint"], "hue": 170})[0]
    r = depend.update(d, {"target": "pal", "set": new})
    st2 = d.state(); pm2 = R.composite(st2)
    rgb = st2.layer("r").px[int(100 * 2), int(100 * 2), :3] / max(1e-6, float(st2.layer("r").px[200, 200, 3]))
    C.case("update_recolours_raster_too", r["result"] != "FAIL" and np.abs(rgb - np.array(R.pen._hex(st2.pal.get("paint")), float)).max() < 0.1 and float(np.abs(pm2[200, 200, :3] - pm0[200, 200, :3]).max()) > 0.2, (r["result"], rgb))
    st3 = mk(base + [{"op": "palette_edit", "names": ["paint"], "hue": 170}]).state()
    C.case("planted_edit_op_warns_raster_stale", "COLOUR_RASTER_NOT_RECOLOURED" in replay_codes(st3), replay_codes(st3))


for name, fn in (("palette", t_palette), ("cross_link", t_cross_link), ("roles", t_roles), ("edit_materials", t_palette_edit_materials), ("gradient", t_gradient), ("clip_linear", t_clip_and_linear),
                 ("illumination", t_illumination), ("studies", t_studies), ("values", t_values), ("warm_cool_checks", t_warm_cool_checks), ("profiles_gamut", t_profiles_gamut), ("mixed_raster", t_mixed_raster)):
    C.guard(name, fn)
C.finish(renders=RENDERS)
