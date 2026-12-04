#!/usr/bin/env python3
"""Phase 11, inspection packages: crops are chosen from the scene and land on planted defects taken from the benchmark's real
failures; views, ids, change masks, alpha sheets and op queries work on portraits and on Kai's ops; packages stay inside
their budget and never touch the document."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, run_json, scratch  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import core, ops as OPS, render as R, look as LK, inspection as IN  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_inspect")
TD = scratch("easel_inspect_")
CLI = os.path.join(EASEL, "easel.py")
KAI = os.path.join(EASEL, "examples", "kai", "kai_anime_v7.ops.jsonl")
counter = [0]


def mk(ops, w=600, h=700, ppu=2, seed=5):
    counter[0] += 1
    d = Doc.create(os.path.join(TD, f"d{counter[0]}"), w, h, ppu, seed)
    for op in ops: d.append(op)
    return d


def portrait_ops(name="vesna", yaw=28, roll=-3):
    return [{"op": "palette", "colors": {"ink": "#1d1520", "pink": "#e27aa0"}}, {"op": "layer", "name": "bg", "kind": "vector"},
            {"op": "shape", "layer": "bg", "id": "bgr", "shape": {"type": "rect", "xywh": [0, 0, 600, 700]}, "fill": "#4a5a78", "line": None},
            {"op": "portrait", "name": name, "at": [300, 260], "h": 300, "yaw": yaw, "pitch": 2, "roll": roll}]


def kai_ops():
    return [json.loads(l) for l in open(KAI) if l.strip() and not l.startswith("#")]


def kai(extra=()): return mk(kai_ops() + list(extra), 400, 500, 2, 1)


def pack(d, name, **kw):
    out = os.path.join(TD, name); return IN.build_package(d, d.state(), out, **kw), out


def inside(box, p, margin=0): return box[0] - margin <= p[0] <= box[0] + box[2] + margin and box[1] - margin <= p[1] <= box[1] + box[3] + margin


def crop_on(m, p, kinds=None):
    return [g for g in m["pages"] if g["type"] == "crop" and inside(g["box"], p) and (kinds is None or g["kind"] in kinds)]


def chash(st): return hashlib.sha1(R.composite(st, None).tobytes()).hexdigest()


def module_is_safe():
    import inspect as std
    C.case("no_file_shadows_stdlib_inspect", not os.path.exists(os.path.join(EASEL, "inspect.py")) and "easel" not in std.__file__, std.__file__)


def rendering(d, tag):
    st = d.state(); S = IN.Session(d, st)
    pm, _ = IN.render(S, None, st.ppu)
    ref = R.composite(st, None, include=lambda L: L.export)
    C.case(f"{tag}_render_matches_composite", pm.shape == ref.shape and float(np.abs(pm - ref).mean()) < 0.01, float(np.abs(pm - ref).mean()) if pm.shape == ref.shape else pm.shape)
    b = (st.w * 0.3, st.h * 0.2, st.w * 0.25, st.h * 0.2)
    crop, bu = IN.render(S, b, st.ppu); x0 = int(round(bu[0] * st.ppu)); y0 = int(round(bu[1] * st.ppu))
    C.case(f"{tag}_crop_matches_composite_region", float(np.abs(crop - ref[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]).mean()) < 0.015)
    zoom, bu2 = IN.render(S, b, st.ppu * 4)
    C.case(f"{tag}_zoom_is_real_resolution", zoom.shape[0] == crop.shape[0] * 4 and zoom.shape[1] == crop.shape[1] * 4, zoom.shape)
    # a vector re-render has new information: its edges are sharper than an upscale of the small one
    up = np.kron(crop[..., 0], np.ones((4, 4))); C.case(f"{tag}_zoom_adds_detail", float(np.abs(zoom[..., 0] - up).mean()) > 1e-4)
    keep = {"line": IN.only(S, "line"), "fill": IN.only(S, "fill"), "light": IN.only(S, "light")}; n = 0
    for L in S.visible_layers():
        for it in L.items:
            for i, p in enumerate(IN.pieces_of(it)):
                n += 1
                if not IN.is_bg_layer(st, L) and sum(bool(k(L, it, i, p)) for k in keep.values()) != 1:
                    C.case(f"{tag}_classes_partition", False, it["id"]); return
    C.case(f"{tag}_classes_partition", n > 0, n)


def package_shape(tag, m, out, budget, want_kinds):
    C.case(f"{tag}_within_budget", len(m["pages"]) <= budget, len(m["pages"]))
    C.case(f"{tag}_manifest_on_disk", json.load(open(os.path.join(out, "manifest.json")))["schema"] == IN.SCHEMA)
    C.case(f"{tag}_reading_order_exists", all(os.path.exists(os.path.join(out, f)) for f in m["reading_order"]) and m["reading_order"][0].endswith("00_overview.png"))
    on_disk = sorted(os.listdir(os.path.join(out, "pages")))
    C.case(f"{tag}_no_loose_images", len(on_disk) == len(m["pages"]), (len(on_disk), len(m["pages"])))
    long_sides = [max(Image.open(os.path.join(out, f)).size) for f in m["reading_order"]]
    C.case(f"{tag}_pages_stay_readable_size", max(long_sides) <= IN.MAX_PAGE, max(long_sides))
    crops = [g for g in m["pages"] if g["type"] == "crop"]
    kinds = {g["kind"] for g in crops}
    C.case(f"{tag}_has_crop_kinds", set(want_kinds) <= kinds, sorted(kinds))
    C.case(f"{tag}_crops_show_line_registration", all(g["ink_line_px"] >= IN.MIN_LINE_PX * 0.95 or g["px_per_unit"] >= IN.MAX_MAG * 0.99 or g["px_per_unit"] >= IN.floor_of(g["kind"], CROP_FLOOR(m)) * 0.95 for g in crops), [(g["name"], g["ink_line_px"]) for g in crops][:6])
    C.case(f"{tag}_every_crop_has_instructions", all(g["why"] and g["look_for"] for g in crops))
    for t in ("sizes", "values", "passes", "alpha"):
        C.case(f"{tag}_has_{t}_page", any(g["type"] == t for g in m["pages"]))


def CROP_FLOOR(m): return max(IN.MIN_MAG, IN.MIN_LINE_PX / max(m["subject"]["ink_line_width_units"], 0.5))


def portraits():
    for tag, kw, seed in (("portrait_a", {"yaw": 28, "roll": -3}, 5), ("portrait_b", {"yaw": -18, "roll": 5, "name": "lena"}, 9)):
        d = mk(portrait_ops(**kw), seed=seed); rendering(d, tag)
        h0 = chash(d.state()); head0 = d.head; budget = 16
        m, out = pack(d, tag, budget=budget)
        package_shape(tag, m, out, budget, ("face", "eyes", "contact", "clothing"))
        C.case(f"{tag}_package_does_not_touch_doc", chash(d.state()) == h0 and d.head == head0)
        name = kw.get("name", "vesna"); st = d.state()
        eye = st.entities[f"{name}.head"]["landmarks"]; ec = next(iter(eye.values()))
        C.case(f"{tag}_face_crop_lands_on_eye", bool(crop_on(m, ec, ("face", "eyes"))), ec)
        crops = [g for g in m["pages"] if g["type"] == "crop"]
        C.case(f"{tag}_crops_name_entities_and_ops", all(g["ops_here"] for g in crops) and any(g["entities"] for g in crops))
        m2, _ = pack(d, tag + "_again", budget=budget)
        strip = lambda x: json.dumps([{k: v for k, v in p.items() if k != "next"} for p in x["pages"]], sort_keys=True, default=str)
        C.case(f"{tag}_package_is_deterministic", strip(m) == strip(m2))


def planted_portrait():
    # R03: a loose strip of sleeve paint floating clear of the figure
    at = (80, 620)
    d = mk(portrait_ops() + [{"op": "layer", "name": "planted", "kind": "vector"},
                             {"op": "shape", "layer": "planted", "id": "loose_strip", "shape": {"type": "ellipse", "c": list(at), "r": [18, 4]}, "fill": "pink", "line": None}])
    m, out = pack(d, "r03_strip")
    hit = [f for f in m["findings"] if f["code"] == "ORPHAN_FRAGMENT" and inside(f["box"], at)]
    C.case("R03_loose_strip_found", bool(hit), [f["code"] for f in m["findings"]][:8])
    C.case("R03_loose_strip_gets_a_crop", bool(crop_on(m, at, ("suspect"))), "")
    C.case("R03_strip_traced_to_its_op", bool(hit) and hit[0]["trace"].get("item") == "loose_strip" and bool(hit[0]["trace"].get("op")), hit[0]["trace"] if hit else None)
    # R06: the neckline trim shoved off the body: the clothing or suspect crops must include where it went
    d2 = mk(portrait_ops() + [{"op": "transform", "target": "vesna_dress_trim", "translate": [46, -30]}])
    st = d2.state(); L, it = st.find_item("vesna_dress_trim"); g = it["pieces"][0][0]; c = (g.centroid.x, g.centroid.y)
    m2, _ = pack(d2, "r06_neckline", budget=24)
    C.case("R06_clothing_crop_lands_on_displaced_neckline", bool(crop_on(m2, c)), c)
    # R04: a ribbon of ink from nowhere across the background
    a, b = (60, 120), (150, 90)
    d3 = mk(portrait_ops() + [{"op": "layer", "name": "planted", "kind": "vector"}, {"op": "stroke", "layer": "planted", "id": "ribbon", "gesture": {"g": "line", "from": list(a), "to": list(b)}, "brush": "dry", "weight": 3}])
    m3, _ = pack(d3, "r04_ribbon", budget=20)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    C.case("R04_stray_ribbon_is_a_suspect", any(inside(f["box"], mid) for f in m3["findings"]), [(f["code"], f["at"]) for f in m3["findings"]][:6])
    C.case("R04_stray_ribbon_gets_a_crop", bool(crop_on(m3, mid, ("suspect"))))


def planted_kai():
    d = kai(); rendering(d, "kai"); st = d.state(); budget = 18
    m, out = pack(d, "kai", budget=budget, case="R01")
    package_shape("kai", m, out, budget, ("face", "hand", "structure", "required"))
    C.case("kai_uses_named_items_without_entities", m["subject"]["semantics"] != "entities" and m["subject"]["parts"] > 10, m["subject"])
    pel = st.anchors["fig.kai.pelvis"]
    C.case("R01_hips_crop_lands_on_pelvis", bool(crop_on(m, pel, ("required", "structure"))), pel)
    for a in ("fig.kai.hd_n", "fig.kai.hd_f"):
        C.case(f"R02_hand_crop_on_{a}", bool(crop_on(m, st.anchors[a], ("hand", "contact"))), st.anchors[a])
    C.case("R02_grip_contact_crop", any(g["kind"] == "contact" for g in m["pages"] if g["type"] == "crop"), [g["name"] for g in m["pages"] if g["type"] == "crop"])
    # R03: the arm's outline drifts off the paint
    d2 = kai([{"op": "transform", "target": "ink_arm_n", "translate": [9, 7]}]); st2 = d2.state()
    m2, _ = pack(d2, "kai_peel", budget=budget)
    peel = [f for f in m2["findings"] if f["code"] in ("INK_PEEL", "FILL_PAST_INK", "RAW_EDGE", "HANGING_INK") and f.get("item") == "ink_arm_n"]
    C.case("R03_peeled_ink_named", bool(peel), [(f["code"], f.get("item")) for f in m2["findings"]][:10])
    L, it = st2.find_item("ink_arm_n"); pts = np.asarray(it["centre"][0], float)
    if peel:
        C.case("R03_peel_crop_on_the_stroke", peel[0].get("crop_index") is not None and float(np.hypot(*(pts[:, :2] - np.array(peel[0]["at"])).T).min()) < 12, peel[0]["at"])
    clean = [f for f in m["findings"] if f["code"] == "INK_PEEL" and f.get("item") == "ink_arm_n"]
    C.case("R03_unmoved_arm_ink_not_flagged", not clean, clean[:2])
    # ids on a document with no entities show the named regions
    m3, _ = pack(d, "kai_ids", budget=6, ids=True)
    shown = next(p for p in m3["pages"] if p["type"] == "overview")["ids_shown"]
    C.case("kai_ids_show_named_regions", bool(shown) and any("arm" in s for s in shown), (shown or [])[:6])
    return d


def synthetic():
    # a clean inked blob: the suspects list stays quiet about registration
    base = [{"op": "palette", "colors": {"ink": "#111111", "p": "#c86060"}}, {"op": "layer", "name": "art", "kind": "vector"}]
    clean = mk(base + [{"op": "shape", "layer": "art", "id": "blob", "shape": {"type": "ellipse", "c": [100, 100], "r": [60, 40]}, "fill": "p", "line": "outer"}], 200, 200, 2, 3)
    st = clean.state(); S = IN.Session(clean, st); f, notes = IN.suspects(S)
    C.case("clean_shape_no_registration_suspects", not [x for x in f if x["code"] in ("RAW_EDGE", "FILL_PAST_INK", "INK_PEEL", "HANGING_INK")], [x["code"] for x in f])
    # a raw edge: a shape where the line only runs part of the way round (lineless patch on the side)
    raw = mk(base + [{"op": "shape", "layer": "art", "id": "blob", "shape": {"type": "ellipse", "c": [100, 100], "r": [60, 40]}, "fill": "p", "line": "outer"},
                     {"op": "shape", "layer": "art", "id": "flap", "shape": {"type": "rect", "xywh": [150, 85, 40, 30]}, "fill": "p", "line": None}], 200, 200, 2, 3)
    S2 = IN.Session(raw, raw.state()); f2, _ = IN.suspects(S2)
    C.case("raw_edge_found", any(x["code"] in ("RAW_EDGE", "FILL_PAST_INK") and x["at"][0] > 155 for x in f2), [(x["code"], x["at"]) for x in f2][:6])
    # a pinhole
    hole = mk(base + [{"op": "shape", "layer": "art", "id": "blob", "shape": {"type": "difference", "of": [{"type": "ellipse", "c": [100, 100], "r": [60, 40]}, {"type": "ellipse", "c": [100, 100], "r": [3, 3]}]}, "fill": "p", "line": None}], 200, 200, 2, 3)
    S3 = IN.Session(hole, hole.state()); f3, _ = IN.suspects(S3)
    C.case("pinhole_found", any(x["code"] == "PINHOLE" and abs(x["at"][0] - 100) < 4 for x in f3), [(x["code"], x["at"]) for x in f3][:6])
    # alpha halo: a pale translucent rim around a dark shape
    halo = mk([{"op": "palette", "colors": {"d": "#201830", "w": "#ffffff"}}, {"op": "layer", "name": "art", "kind": "vector"},
               {"op": "shape", "layer": "art", "id": "rim", "shape": {"type": "ellipse", "c": [100, 100], "r": [52, 52]}, "fill": "w", "opacity": 0.5, "line": None},
               {"op": "shape", "layer": "art", "id": "dark", "shape": {"type": "ellipse", "c": [100, 100], "r": [48, 48]}, "fill": "d", "line": None}], 200, 200, 2, 3)
    S4 = IN.Session(halo, halo.state()); spots, info = IN.alpha_spots(S4)
    C.case("alpha_halo_found", info["fringe_px"] > 50 and spots and spots[0]["code"] == "ALPHA_FRINGE", info)
    page, _ = IN.alpha_page(S4)
    C.case("alpha_page_renders", page is not None and page.width > 400)
    plain = mk([{"op": "palette", "colors": {"d": "#201830"}}, {"op": "layer", "name": "art", "kind": "vector"}, {"op": "shape", "layer": "art", "id": "dark", "shape": {"type": "ellipse", "c": [100, 100], "r": [48, 48]}, "fill": "d", "line": None}], 200, 200, 2, 3)
    _, info2 = IN.alpha_spots(IN.Session(plain, plain.state()))
    C.case("clean_alpha_edge_no_fringe", info2["fringe_px"] < 12, info2)
    # the query
    pd = mk(base + [{"op": "shape", "layer": "art", "id": "blob", "shape": {"type": "ellipse", "c": [100, 100], "r": [60, 40]}, "fill": "p", "line": None},
                    {"op": "stroke", "layer": "art", "id": "bad_edge", "gesture": {"g": "line", "from": [40, 60], "to": [160, 60]}, "weight": 3}], 200, 200, 2, 3)
    oid = pd.log()[-1]["id"] if hasattr(pd, "log") else None
    S5 = IN.Session(pd, pd.state()); t = IN.trace(S5, at=[100, 60])
    C.case("trace_names_planted_item", (t["top"] or {}).get("item") == "bad_edge", t["top"])
    C.case("trace_names_its_op_kind", (t["top"] or {}).get("op_kind") == "stroke" and (t["top"] or {}).get("op"), t["top"])
    C.case("trace_reports_pixel", t["pixel"]["alpha"] > 0.5, t["pixel"])
    t2 = IN.trace(S5, at=[100, 57])
    C.case("edge_query_names_planted_stroke", (t2["edge"].get("edge_drawn_by") or {}).get("item") == "bad_edge", t2["edge"])
    t3 = IN.trace(S5, px=[200, 120])
    C.case("trace_accepts_document_pixels", t3["query"]["at"] == [100.0, 60.0], t3["query"])
    t4 = IN.trace(S5, box=[60, 50, 80, 20])
    C.case("trace_box_lists_marks", any(h.get("item") == "bad_edge" for h in t4["hits"]), [h.get("item") for h in t4["hits"]])
    # raster attribution
    rd = mk([{"op": "palette", "colors": {"ink": "#111111", "p": "#c86060"}}, {"op": "layer", "name": "paintings", "kind": "raster"},
             {"op": "paint", "layer": "paintings", "gesture": {"g": "line", "from": [50, 50], "to": [150, 50]}, "brush": "soft", "color": "p", "weight": 14}], 200, 200, 2, 3)
    S6 = IN.Session(rd, rd.state()); t5 = IN.trace(S6, at=[100, 50], edge=False)
    C.case("raster_hit_names_layer_ops", (t5["top"] or {}).get("raster") and (t5["top"] or {}).get("ops"), t5["top"])
    pm, _ = IN.render(S6, (60, 40, 40, 20), 8)
    C.case("raster_crop_renders_nearest", pm.shape[0] == 160 and float(pm[..., 3].max()) > 0.1, pm.shape)
    try: IN.trace(S5, at=[999, 5]); C.case("trace_off_canvas_refused", False)
    except BadOp as e: C.case("trace_off_canvas_refused", "off the canvas" in str(e))


def passes():
    d = mk(portrait_ops()); st = d.state(); S = IN.Session(d, st); mag = st.ppu
    c = IN.contour_view(S, mag); f = IN.fill_view(S, mag); l = IN.light_view(S, mag)
    arr = [np.asarray(x, np.float32) for x in (c, f, l)]
    C.case("three_passes_differ", all(float(np.abs(a - b).mean()) > 1 for a, b in ((arr[0], arr[1]), (arr[1], arr[2]), (arr[0], arr[2]))))
    face = SC_face(st); cx, cy = int(face[0] * st.ppu), int(face[1] * st.ppu)
    C.case("contour_has_no_paint_inside_the_cheek", arr[0][cy, cx].min() > 200, arr[0][cy, cx].tolist())
    C.case("fill_has_paint_inside_the_cheek", arr[1][cy, cx].max() < 250 or arr[1][cy, cx].min() < 230, arr[1][cy, cx].tolist())
    C.case("light_view_is_not_the_painting", float(np.abs(arr[2].mean(-1) - arr[1].mean(-1)).mean()) > 5)
    cr, n = IN.cross_view(S); C.case("cross_sections_on_forms", n >= 3, n)
    ids0 = IN.Session(d, st)
    pm, bu = IN.render(ids0, (180, 100, 240, 240), 3); plain = IN.on_bg(pm); labelled = plain.copy(); shown = IN.draw_ids(ids0, labelled, bu, 3)
    C.case("ids_overlay_names_entities", "vesna.face" in shown and np.abs(np.asarray(plain, np.float32) - np.asarray(labelled, np.float32)).mean() > 0.3, shown[:8])


def SC_face(st):
    import scene as SC
    g = SC.geometry_of(st, "vesna.face", role=["base"], deep=False)
    q = g.representative_point(); return (q.x, q.y)


def revisions():
    d = mk(portrait_ops()); before = d.head
    d.append({"op": "recolor", "target": "vesna_arm_near", "color": "#3050c0"})
    m, out = pack(d, "change", vs=before, budget=20)
    ch = m["change"]
    C.case("change_page_in_package", any(g["type"] == "change" for g in m["pages"]))
    C.case("change_mask_has_pixels", ch["changed_px"] > 200, ch["changed_px"])
    C.case("change_names_entity", "vesna.arm_near" in ch["entities_changed"], ch["entities_changed"])
    C.case("change_leaves_others_out", "vesna.face" not in ch["entities_changed"] and "vesna.hair" not in ch["entities_changed"], ch["entities_changed"])
    C.case("change_names_item_and_op", "vesna_arm_near" in ch["items_edited"] and any(o["kind"] == "recolor" for o in ch["ops"]), (ch["items_edited"][:4], ch["ops"][:4]))
    C.case("change_region_on_arm", bool(ch["regions"]) and "vesna.arm_near" in ch["regions"][0]["entities_here"], ch["regions"][:1])
    S1 = IN.Session(d, d.state()); S0 = IN.Session(d, d.state(d.resolve(before)))
    _, same = IN.changes(S1, IN.Session(d, d.state()))
    C.case("no_revision_no_change", same["changed_px"] == 0 and not same["items_edited"], same["changed_px"])
    img, attr = IN.change_page(S0, S1, "before")
    C.case("change_page_has_before_after", img.width >= 1200, img.size)
    # a real amend through the CLI: the old tip survives as a branch, and the change view names what the rewrite altered
    recolor = d.head
    code, j, r = run_json(CLI, "amend", d.path, recolor, '{"op": "recolor", "target": "vesna_arm_near", "color": "pink"}')   # exit 1 only means replay reported a FAIL-severity drawing problem
    backup = j.get("backup_branch")
    C.case("amend_kept_old_tip", bool(backup) and backup in Doc(d.path).refs["branches"], (code, j.get("problems", [])[:2], r.stderr[-200:]))
    if backup:
        code2, j2, r2 = run_json(CLI, "look", d.path, "change", "--vs", backup, "--out", os.path.join(TD, "amend_change.png"))
        C.case("amend_change_names_entity", code2 == 0 and j2["stats"]["entities_changed"] == ["vesna.arm_near"], (code2, j2.get("stats", {}).get("entities_changed"), r2.stderr[-200:]))
        C.case("amend_change_mask_has_pixels", code2 == 0 and j2["stats"]["changed_px"] > 200 and os.path.exists(j2["png"]))


def budget_and_look():
    d = mk(portrait_ops())
    m, out = pack(d, "tiny", budget=6)
    C.case("small_budget_respected", len(m["pages"]) <= 6, len(m["pages"]))
    C.case("small_budget_reports_what_was_dropped", bool(m["budget"]["crops_dropped"]), m["budget"])
    st = d.state()
    before = chash(st)
    for v, kw in (("crops", {}), ("ids", {"crop": [200, 100, 200, 200]}), ("actual", {}), ("contour", {}), ("fill", {"crop": [200, 100, 200, 200]}), ("lighting", {}), ("alpha", {}), ("why", {"crop": [300, 200]}), ("cross", {})):
        p = os.path.join(TD, "look", f"{v}.png")
        r = LK.render_view(d, st, v, p, **kw)
        C.case(f"look_{v}", os.path.exists(r["png"]) and r["view"] == v, r["png"])
    r2 = LK.render_view(d, st, "change", os.path.join(TD, "look", "c.png"), vs=d.head)
    C.case("look_change", r2["stats"]["changed_px"] == 0, r2["stats"]["changed_px"])
    try: LK.render_view(d, st, "change", os.path.join(TD, "look", "c2.png")); C.case("change_needs_vs", False)
    except BadOp: C.case("change_needs_vs", True)
    try: LK.render_view(d, st, "nope", os.path.join(TD, "look", "x.png")); C.case("unknown_view_refused", False)
    except BadOp: C.case("unknown_view_refused", True)
    try: IN.build_package(d, st, os.path.join(TD, "bad"), case="R99"); C.case("unknown_case_refused", False)
    except BadOp: C.case("unknown_case_refused", True)
    legacy = LK.render_view(d, st, "value", os.path.join(TD, "look", "v.png"))
    C.case("legacy_views_still_work", os.path.exists(legacy["png"]) and "range" in legacy["stats"])
    C.case("looks_do_not_change_pixels", chash(d.state()) == before)
    code, out_j, r = run_json(CLI, "look", d.path, "inspect", "--out", os.path.join(TD, "cli", "pkg.png"))
    C.case("cli_look_inspect", code == 0 and out_j["png"].endswith("00_overview.png") and os.path.exists(out_j["stats"]["manifest"]), (code, r.stderr[-300:]))
    code2, j2, r2 = run_json(os.path.join(EASEL, "inspection.py"), d.path, "--why", "300,200", "--edge")
    C.case("cli_why", code2 == 0 and j2["trace"].get("top"), r2.stderr[-300:])
    code3, j3, r3 = run_json(os.path.join(EASEL, "inspection.py"), d.path, "--why", "9999,1")
    C.case("cli_bad_point_exit_2", code3 == 2 and j3["result"] == "FAIL", (code3, r3.stderr[-200:]))


for name, fn in (("module_is_safe", module_is_safe), ("synthetic", synthetic), ("portraits", portraits), ("planted_portrait", planted_portrait), ("planted_kai", planted_kai),
                 ("passes", passes), ("revisions", revisions), ("budget_and_look", budget_and_look)):
    C.guard(name, fn)
C.finish(scratch_dir=TD)
