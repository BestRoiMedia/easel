#!/usr/bin/env python3
"""Phase 22: delivery formats, colour tags, print sizing, AA, edge verification, readback and the portable package.
Prints one JSON verdict; exit 1 on FAIL."""
import copy, json, os, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import render as R, export as EX, package as PK  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_package")
PAL = {"ink": "#1d1830", "brass": "#c9a227", "sky": "#5588cc", "plum": "#7a3a6b", "paper": "#f3ead8"}
TD = scratch("easel_pkg_")
ROOT = os.path.join(TD, "docs"); os.makedirs(ROOT)


def mk(name, w, h, ppu, seed, ops, undo=None):
    p = os.path.join(ROOT, name + ".easel")
    d = Doc.create(p, w, h, ppu, seed)
    for op in ops: d.append(op)
    for t in undo or []: d.append({"op": "undo", "target": d.order[t]})
    return d


def ex_ops(path):
    return [json.loads(l) for l in open(path) if l.strip() and not l.startswith("#")]


def rgba_of(st, frame=None): return np.asarray(R.to_image(R.composite(st, frame)), np.uint8)


# ---------------------------------------------------------------- documents: varied canvases, ppu, content
ref_png = os.path.join(TD, "source_ref.png")
Image.fromarray((np.indices((96, 128)).sum(0) % 2 * 90 + 100).astype(np.uint8)).convert("RGBA").save(ref_png)

TRANS = [{"op": "palette", "colors": PAL},
         {"op": "reference", "layer": "ref", "path": ref_png, "at": [0, 0], "width": 120, "opacity": 0.4},
         {"op": "layer", "name": "G", "kind": "group", "opacity": 0.6, "blend": "normal"},
         {"op": "layer", "name": "in_group", "parent": "G"},
         {"op": "shape", "layer": "in_group", "id": "e", "shape": {"type": "ellipse", "c": [60, 60], "r": 40}, "fill": "brass", "line": None},
         {"op": "layer", "name": "paint", "kind": "raster"},
         {"op": "paint", "layer": "paint", "brush": "round", "color": "plum", "size": 14, "gesture": {"g": "line", "from": [20, 100], "to": [150, 20]}},
         {"op": "layer", "name": "top"},
         {"op": "shape", "layer": "top", "id": "r", "shape": {"type": "rect", "xywh": [12, 12, 30, 22]}, "fill": "sky", "line": None},
         {"op": "layer", "name": "mult", "blend": "multiply"},
         {"op": "shape", "layer": "mult", "id": "m", "shape": {"type": "ellipse", "c": [120, 80], "r": 28}, "fill": "sky", "line": None}]
PLAIN = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "bg"},
         {"op": "shape", "layer": "bg", "id": "b", "shape": {"type": "rect", "xywh": [0, 0, 90, 60]}, "fill": "paper", "line": None},
         {"op": "layer", "name": "a"}, {"op": "shape", "layer": "a", "id": "c", "shape": {"type": "ellipse", "c": [45, 30], "r": 18}, "fill": "plum", "line": None}]
TL = [{"op": "palette", "colors": PAL}, {"op": "timeline", "frames": 4, "fps": 12}, {"op": "layer", "name": "bg", "frame": None},
      {"op": "shape", "layer": "bg", "id": "w", "shape": {"type": "rect", "xywh": [0, 0, 100, 100]}, "fill": "paper", "line": None},
      {"op": "layer", "name": "b", "frame": 0}, {"op": "shape", "layer": "b", "id": "ball", "shape": {"type": "ellipse", "c": [50, 30], "r": 12}, "fill": "plum"}]
for k, y in enumerate([0, 8, 16, 8], 1):
    if k < 4: TL.append({"op": "cel", "from": "b", "to": f"b@{k}", "frame": k, "transform": {"translate": [0, y]}})

d_trans = mk("trans", 160, 120, 2.5, 3, TRANS)
d_plain = mk("plain", 90, 60, 3, 2, PLAIN)
d_tl = mk("tl", 100, 100, 2, 5, TL)
d_undo = mk("hist", 90, 60, 2, 7, PLAIN + [{"op": "shape", "layer": "a", "id": "x", "shape": {"type": "rect", "xywh": [5, 5, 10, 10]}, "fill": "sky", "line": None}], undo=[-1])
d_poker = mk("poker", 100, 210, 3, 4, ex_ops(os.path.join(EASEL, "examples/poker/poker.ops.jsonl")))
d_lantern = mk("lantern", 240, 280, 2, 7, ex_ops(os.path.join(EASEL, "examples/lantern/lantern.ops.jsonl")))
st_trans = d_trans.state(); st_plain = d_plain.state(); st_tl = d_tl.state(); st_poker = d_poker.state()
OUT = os.path.join(TD, "out"); os.makedirs(OUT)


def no_fail(probs): return not [p for p in probs if p["severity"] == "FAIL"]


# ---------------------------------------------------------------- formats
def formats():
    for label, st in (("opaque", st_plain), ("transparent", st_trans), ("poker", st_poker)):
        for fmt, ext in (("png", "png"), ("tiff", "tif"), ("jpeg", "jpg"), ("pdf", "pdf"), ("psd", "psd"), ("svg", "svg")):
            p = os.path.join(OUT, f"{label}.{ext}")
            r = EX.deliver(st, fmt, p)
            C.case(f"{label}_{fmt}_readback", os.path.getsize(p) > 0 and r["verification"]["match"] and no_fail(r["problems"]), r["problems"] or r["verification"].get("pixels"))
            C.case(f"{label}_{fmt}_limits_listed", len(r["limitations"]) >= 2 and r["size"] == [st.W, st.H], r["limitations"][:3])
        p = os.path.join(OUT, f"{label}.png")
        got = np.asarray(Image.open(p).convert("RGBA"), np.uint8); want = rgba_of(st)
        C.case(f"{label}_png_exact", (got == want).all(), EX.diff_stats(want, got))
        if label == "transparent":
            im = Image.open(p); im2 = Image.open(os.path.join(OUT, "transparent.tif"))
            C.case("alpha_kept_png_tiff", im.mode == "RGBA" and im2.mode == "RGBA" and int(np.asarray(im)[..., 3].min()) == 0, (im.mode, im2.mode))
            r = EX.read_pdf(os.path.join(OUT, "transparent.pdf"))
            C.case("alpha_kept_pdf_smask", r["array"].shape[-1] == 4 and r["array"][..., 3].min() == 0, r["array"].shape)
            r = EX.deliver(st, "jpeg", os.path.join(OUT, "t2.jpg"))
            C.case("jpeg_says_it_flattened", any("flattened" in x for x in r["limitations"]) and r["bg"] == "#ffffff", r["limitations"])


def group_regression():
    p = os.path.join(OUT, "grp.png"); EX.png(st_trans, p); got = np.asarray(Image.open(p).convert("RGBA"), np.uint8)
    C.case("png_keeps_layers_inside_groups", (got == rgba_of(st_trans)).all(), "png() used to drop grouped layers")
    want_cover = int((rgba_of(st_trans)[..., 3] > 25).sum()); C.case("group_content_present", int((got[..., 3] > 25).sum()) == want_cover, want_cover)


def icc_and_dpi():
    icc = EX.srgb_icc()
    from PIL import ImageCms
    import io
    prof = ImageCms.getOpenProfile(io.BytesIO(icc))
    C.case("icc_is_srgb_and_valid", "sRGB" in ImageCms.getProfileDescription(prof) and len(icc) > 128, ImageCms.getProfileDescription(prof))
    for fmt, ext in (("png", "png"), ("tiff", "tif"), ("jpeg", "jpg")):
        p = os.path.join(OUT, f"tag.{ext}"); r = EX.deliver(st_plain, fmt, p, dpi=240)
        i = Image.open(p).info; C.case(f"{fmt}_icc_and_dpi_on_disk", i.get("icc_profile") == icc and abs(i["dpi"][0] - 240) < 0.5 and no_fail(r["problems"]), {k: i.get(k) for k in ("dpi",)})
    p = os.path.join(OUT, "tag.pdf"); EX.deliver(st_plain, "pdf", p, dpi=300)
    r = EX.read_pdf(p); C.case("pdf_icc_embedded", r["profile"] == icc, len(r["profile"]))
    p = os.path.join(OUT, "tag.psd"); EX.deliver(st_plain, "psd", p, dpi=300)
    from psd_tools import PSDImage
    from psd_tools.constants import Resource
    ps = PSDImage.open(p); C.case("psd_icc_embedded", ps.image_resources.get_data(Resource.ICC_PROFILE) == icc, "resource 1039")


def print_sizing():
    p = os.path.join(OUT, "print.tif")
    r = EX.deliver(st_plain, "tiff", p, print_size="4x6in", dpi=200)   # 90x60 units, aspect 3:2 into a 4x6 box (contain)
    C.case("print_size_fits_box", r["size"][0] <= 4 * 200 + 1 and r["size"][1] <= 6 * 200 + 1 and max(r["size"][0] / 800, r["size"][1] / 1200) > 0.99, r["size"])
    C.case("print_fields", r["print"]["dpi"] == 200 and r["print"]["width_in"] > 0 and no_fail(r["problems"]), r["print"])
    p = os.path.join(OUT, "print.pdf"); r = EX.deliver(st_plain, "pdf", p, print_size="210mm", dpi=150)
    C.case("pdf_page_is_print_size", abs(r["page_pt"][0] - 210 / 25.4 * 72) < 1.0, r["page_pt"])
    p = os.path.join(OUT, "print.svg"); r = EX.deliver(st_plain, "svg", p, print_size="8in", dpi=300)
    s = open(p).read(); C.case("svg_physical_size", 'width="8.0' in s or 'width="7.9' in s, s[:200])
    r = EX.deliver(st_trans, "png", os.path.join(OUT, "up.png"), print_size="8in", dpi=300)
    C.case("raster_upscale_warned", any(x["code"] == "PRINT_RASTER_UPSCALED" for x in r["problems"]), [x["code"] for x in r["problems"]])
    try: EX.deliver(st_plain, "png", os.path.join(OUT, "huge.png"), print_size="200in", dpi=600); C.case("huge_print_refused", False)
    except BadOp as e: C.case("huge_print_refused", "pixel limit" in str(e), str(e))
    r = EX.deliver(st_plain, "png", os.path.join(OUT, "low.png"), dpi=72); C.case("low_dpi_warned", any(x["code"] == "PRINT_LOW_DPI" for x in r["problems"]), [x["code"] for x in r["problems"]])
    try: EX.parse_print_size("eight"); C.case("bad_print_size_refused", False)
    except BadOp: C.case("bad_print_size_refused", True)
    r = EX.deliver(st_plain, "png", os.path.join(OUT, "k.png"), scale=2.5)
    C.case("scale_exact_size", r["size"] == [int(round(st_plain.W * 2.5)), int(round(st_plain.H * 2.5))], r["size"])


def antialias():
    r = EX.aa_report(st_poker)
    C.case("aa_report_sane", r["result"] == "PASS" and r["edge_pixels"] > 100 and r["p99_error"] < EX.AA_WARN_P99, r)
    pm1, _, _ = EX.render_output(st_trans); pm4, s4, used = EX.render_output(st_trans, aa=4)
    C.case("aa_changes_edges_only", used == 4 and 0 < EX.diff_stats(np.asarray(R.to_image(pm1), np.uint8), np.asarray(R.to_image(pm4), np.uint8))["diff_px"] < st_trans.W * st_trans.H * 0.2, used)
    cached = s4.render_cache.get("paint")
    C.case("aa_leaves_raster_alone", cached is None or (cached[1] == st_trans.layer("paint").px).all(), "raster buffer")
    # planted: a hard-thresholded copy of the supersampled render must read as aliased
    a = np.asarray(R.to_image(pm4), np.uint8).copy(); hard = a.copy(); hard[..., 3] = (hard[..., 3] > 127) * 255
    good = EX.aa_compare(np.asarray(R.to_image(pm1), np.uint8), a); bad = EX.aa_compare(hard, a)
    C.case("planted_aliased_edges_flagged", bad["p99_error"] > EX.AA_WARN_P99 and good["p99_error"] < EX.AA_WARN_P99, (good, bad))
    big = EX.render_output(st_trans, 2.0)[0]; small = EX.render_output(st_trans, 2.0, aa=2)[0]
    c = EX.aa_compare(np.asarray(R.to_image(big), np.uint8), np.asarray(R.to_image(small), np.uint8))
    C.case("aa_two_scales", c["edge_pixels"] > 0 and c["p99_error"] < EX.AA_WARN_P99, c)


def edges():
    for label, st in (("clean_transparent", st_trans), ("clean_poker", st_poker)):
        e = EX.edge_report(rgba_of(st)); C.case(f"edge_{label}", e["result"] == "PASS" and "backgrounds" in e and len(e["backgrounds"]) >= 3, e.get("worst"))
    base = Image.new("RGBA", (120, 120), (0, 0, 0, 0)); ImageDraw.Draw(base).ellipse([20, 20, 100, 100], fill=(20, 20, 30, 255))
    clean = np.asarray(base.resize((60, 60), Image.LANCZOS), np.uint8).copy()
    C.case("edge_clean_circle_pass", EX.edge_report(clean)["result"] == "PASS", EX.edge_report(clean).get("worst"))
    # planted: a white fringe around dark art (a bad matte), seen on dark grounds only
    halo = clean.copy(); band = (halo[..., 3] > 0) & (halo[..., 3] < 255); halo[band, :3] = 255
    e = EX.edge_report(halo); C.case("planted_white_halo_caught", e["result"] == "FAIL" and e["backgrounds"]["#000000"]["bad_pixels"] > e["backgrounds"]["#ffffff"]["bad_pixels"], e.get("backgrounds"))
    # planted: premultiplied data stored as straight on light art gives a dark fringe on white
    base = Image.new("RGBA", (120, 120), (0, 0, 0, 0)); ImageDraw.Draw(base).ellipse([20, 20, 100, 100], fill=(240, 230, 210, 255))
    lt = np.asarray(base.resize((60, 60), Image.LANCZOS), np.uint8).copy(); b2 = (lt[..., 3] > 0) & (lt[..., 3] < 255)
    bad = lt.copy(); bad[b2, :3] = (bad[b2, :3] * (bad[b2, 3:4] / 255.0) * 0.4).astype(np.uint8)
    e = EX.edge_report(bad); C.case("planted_dark_fringe_caught", e["result"] == "FAIL", e.get("worst"))
    r = EX.deliver(st_trans, "png", os.path.join(OUT, "e.png")); C.case("deliver_reports_edges", r["edges"]["result"] == "PASS", r["edges"].get("worst"))
    r = EX.edge_files(st_trans, os.path.join(OUT, "edges"), 1.0); C.case("edge_files_written", len(r["files"]) == 4 and all(os.path.exists(f) for f in r["files"]), r["files"])


def tamper(path, fn):
    data = bytearray(open(path, "rb").read()); fn(data); open(path, "wb").write(bytes(data))


def readback_planted():
    """the readback must catch a wrong file for every format"""
    pm = R.composite(st_trans); ctx = {"dpi": None, "quality": 92, "limits": [], "ppu": st_trans.ppu}
    p = os.path.join(OUT, "t.png"); EX.deliver(st_trans, "png", p, verify=False); v, q = EX.verify_export(p, "png", pm, ctx)
    C.case("clean_png_passes", v["match"], q)
    arr = np.asarray(Image.open(p).convert("RGBA"), np.uint8).copy(); arr[30, 40, 3] ^= 0x40
    Image.fromarray(arr).save(p, icc_profile=EX.srgb_icc()); v, q = EX.verify_export(p, "png", pm, ctx)
    C.case("planted_png_pixel_caught", not v["match"] and any(x["code"] == "EXPORT_MISMATCH" for x in q), v["pixels"])
    Image.fromarray(np.asarray(Image.open(p).convert("RGBA"), np.uint8)).save(p); v, q = EX.verify_export(p, "png", pm, ctx)
    C.case("planted_profile_stripped_caught", any(x["code"] == "EXPORT_PROFILE_MISSING" for x in q), [x["code"] for x in q])
    p = os.path.join(OUT, "t2.png"); EX.deliver(st_plain, "png", p, dpi=300, verify=False)
    v, q = EX.verify_export(p, "png", R.composite(st_plain), {"dpi": 150, "limits": [], "ppu": st_plain.ppu, "quality": 92})
    C.case("planted_wrong_dpi_caught", any(x["code"] == "EXPORT_DPI_MISMATCH" for x in q), [x["code"] for x in q])
    p = os.path.join(OUT, "t.jpg"); EX.deliver(st_plain, "jpeg", p, verify=False)
    other = np.asarray(R.to_image(R.composite(st_trans), "#ffffff"), np.uint8)
    Image.fromarray(other).resize((st_plain.W, st_plain.H)).convert("RGB").save(p, icc_profile=EX.srgb_icc(), quality=92)
    v, q = EX.verify_export(p, "jpeg", R.composite(st_plain), {"bg": "#ffffff", "dpi": None, "quality": 92, "limits": [], "ppu": st_plain.ppu})
    C.case("planted_wrong_jpeg_caught", not v["match"], v["pixels"])
    ctx2 = {"dpi": None, "limits": [], "ppu": st_plain.ppu, "quality": 92}
    p = os.path.join(OUT, "t.pdf")
    wrong = np.asarray(R.to_image(R.composite(st_plain), "#ffffff"), np.uint8).copy(); wrong[10:40, 10:40] = (0, 200, 0)
    EX.write_pdf(p, Image.fromarray(wrong, "RGB")); v, q = EX.verify_export(p, "pdf", R.composite(st_plain), dict(ctx2, bg="#ffffff"))
    C.case("planted_pdf_samples_caught", not v["match"], v["pixels"])
    C.case("planted_pdf_seen_by_poppler", isinstance(v.get("poppler"), str) or v["poppler"]["outside_frac"] > EX.POPPLER_MAX_OUTSIDE, v.get("poppler"))
    p = os.path.join(OUT, "t.tif"); EX.deliver(st_plain, "tiff", p, verify=False); arr = np.asarray(Image.open(p).convert("RGBA"), np.uint8).copy(); arr[:, :, 1] = arr[:, :, 1] // 2
    Image.fromarray(arr).save(p, "TIFF", icc_profile=EX.srgb_icc()); v, q = EX.verify_export(p, "tiff", R.composite(st_plain), ctx2); C.case("planted_tiff_caught", not v["match"], v["pixels"])
    p = os.path.join(OUT, "t.psd"); EX.deliver(st_plain, "psd", p, verify=False)
    tamper(p, lambda d: d.__setitem__(len(d) - 5, (d[len(d) - 5] + 77) & 255)); v, q = EX.verify_export(p, "psd", R.composite(st_plain), ctx2)
    C.case("planted_psd_merged_caught", not v["match"], v["pixels"])
    p = os.path.join(OUT, "t.svg"); EX.deliver(st_plain, "svg", p, verify=False)
    txt = open(p).read().replace(PAL["plum"], "#00ff00"); open(p, "w").write(txt)
    v, q = EX.verify_export(p, "svg", R.composite(st_plain), ctx2)
    C.case("planted_svg_colour_caught", any(x["code"] == "EXPORT_MISMATCH" and x["severity"] == "FAIL" for x in q), v["pixels"])
    v, q = EX.verify_export(p, "svg", R.composite(st_plain), dict(ctx2, limits=["explained"]))
    C.case("known_limit_downgrades_to_warn", q and q[0]["severity"] == "WARN", q[:1])
    r = EX.deliver(st_trans, "psd", os.path.join(OUT, "g.psd"))
    C.case("psd_group_opacity_limit_named", any("G" in x and "group" in x for x in r["limitations"]), r["limitations"])
    C.case("psd_merged_correct_with_group", r["verification"]["pixels"]["diff_px"] == 0 and no_fail(r["problems"]), r["problems"][:2])
    r = EX.deliver(st_trans, "svg", os.path.join(OUT, "g.svg")); C.case("svg_group_opacity_limit_named", any("G" in x and "group" in x for x in r["limitations"]) and no_fail(r["problems"]), r["problems"][:2])
    r = EX.deliver(st_tl, "png", os.path.join(OUT, "tlf.png")); C.case("timeline_single_frame_limit", any("timeline" in x for x in r["limitations"]), r["limitations"])


def sizes_and_extension():
    r = EX.size_previews(st_poker, os.path.join(OUT, "sizes"))
    got = {s["size"]: max(Image.open(s["path"]).size) for s in r["sizes"]}
    C.case("size_previews_true_size", all(v == k for k, v in got.items()) and 32 in got, got)
    C.case("size_sheet_written", os.path.getsize(r["sheet"]) > 0, r["sheet"])
    # extension point: a curve or an entity is exported as soon as it exists
    st2 = copy.copy(st_plain)
    L = st2.layer("a"); L.items[0]["curve"] = {"type": "path", "subpaths": []}
    try:
        C.case("sidecar_curves_found", "curves" in EX.sidecars(st2) and list(EX.sidecars(st2)["curves"]["curves"]) == [L.items[0]["id"]], EX.sidecars(st2))
        EX.set_item_markup(lambda it: '<g id="native-curve"/>' if it.get("curve") else None)
        svg, _ = EX.vector_svg(st2, None, layered=True, rasters=False)
        C.case("item_markup_hook_used", "native-curve" in svg, svg[:160])
    finally:
        EX.set_item_markup(None); L.items[0].pop("curve", None)
    st2.entities = {"hero": {"kind": "character"}}
    C.case("sidecar_entities_found", EX.sidecars(st2).get("entities") == {"entities": {"hero": {"kind": "character"}}}, list(EX.sidecars(st2)))
    EX.register_sidecar("planted", lambda s, f: {"x": 1}); C.case("sidecar_registers", EX.sidecars(st_plain).get("planted") == {"x": 1}); EX.SIDECARS.pop("planted")


# ---------------------------------------------------------------- the package
def pkg(d, name, **kw):
    out = os.path.join(TD, "pkg", name); os.makedirs(os.path.dirname(out), exist_ok=True)
    r = PK.build(d.path, out, **kw)
    return out, r, json.load(open(os.path.join(out, "manifest.json")))


def package_cases():
    DOC_NAME = {"hist_with_undo": "hist", "timeline": "tl"}
    for label, d, opts in (("plain", d_plain, {}), ("trans", d_trans, {"dpi": 300}), ("poker", d_poker, {"scale": 2.0}), ("timeline", d_tl, {}), ("lantern", d_lantern, {}), ("hist_with_undo", d_undo, {})):
        out, r, m = pkg(d, label, **opts)
        v = m["rebuild_verification"]
        C.case(f"pkg_{label}_ok", r["result"] != "FAIL", [p for p in r["problems"] if p["severity"] == "FAIL"][:3])
        C.case(f"pkg_{label}_rebuild_pixels", v["result"] == "PASS" and v["engine_bundled"] and all(x["diff_px"] == 0 and x["size_match"] for x in v["pixels_vs_package"].values()), v.get("pixels_vs_package"))
        need = ("rebuild.py", "REBUILD.txt", "manifest.json", "requirements.txt", "ops", "previews/working.png", "resources/palettes.json", "resources/brushes.json", "resources/recipes", "engine/easel/core.py", f"{DOC_NAME.get(label, label)}.easel/log.jsonl")
        C.case(f"pkg_{label}_contents", all(os.path.exists(os.path.join(out, x)) for x in need), sorted(os.listdir(out)))
        C.case(f"pkg_{label}_no_cache_copied", not os.path.exists(os.path.join(out, f"{DOC_NAME.get(label, label)}.easel", "cache")), "cache")
        bad = [f["path"] for f in m["files"] if PK.sha256(os.path.join(out, f["path"])) != f["sha256"]]
        C.case(f"pkg_{label}_manifest_hashes", not bad, bad[:3])
        C.case(f"pkg_{label}_limits", m["exports"]["png"]["limitations"] and m["limitations_common"] and "curves_and_entities" in m, "manifest")
        for fmt in ("png", "tiff", "jpeg", "pdf", "svg", "psd"):
            C.case(f"pkg_{label}_{fmt}_verified", m["exports"][fmt].get("verification", {}).get("match") is True, m["exports"][fmt].get("verification", {}).get("pixels"))
        if d in (d_tl, d_lantern):
            C.case(f"pkg_{label}_frames", len(m["canvas_hashes"]["frames"]) == d.state().timeline["frames"] and os.path.exists(os.path.join(out, "exports/frames/png/000.png")), m["exports"]["frames"].get("onion", {}).get("result"))
            C.case(f"pkg_{label}_onion_recorded", "onion" in m["exports"]["frames"] and m["exports"]["frames"]["animation_cleared"] in (True, False), m["exports"]["frames"].get("onion", {}).get("result"))
        if d is d_trans:
            C.case("pkg_trans_ref_bundled", len(m["resources"]["references"]) == 1 and os.path.isfile(os.path.join(out, m["resources"]["references"][0]["bundled"])), m["resources"]["references"])
            C.case("pkg_trans_previews", all(os.path.exists(os.path.join(out, "previews", f"on_{n}.png")) for n in ("white", "black", "mid", "magenta")), os.listdir(os.path.join(out, "previews")))
            C.case("pkg_trans_dpi_on_export", abs(Image.open(os.path.join(out, "exports/trans.png")).info["dpi"][0] - 300) < 0.5, "dpi")
        if d is d_undo:
            C.case("pkg_undo_squash_same_pixels", m["ops"] == len(PLAIN) and v["native"] == v["from_ops"], m["ops"])


def resources_survive_move():
    out, r, m = pkg(d_trans, "moved")
    tmp = ref_png + ".hidden"; os.rename(ref_png, tmp)
    try:
        base = scratch("easel_pkg_far_"); moved = os.path.join(base, "elsewhere", "pkg copy"); shutil.copytree(out, moved)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        q = subprocess.run([sys.executable, os.path.join(moved, "rebuild.py"), "--out", os.path.join(base, "rb")], capture_output=True, text=True, env=env, cwd=base)
        j = json.loads(q.stdout); C.case("rebuild_without_original_resource", j["result"] == "PASS" and j["native"] == j["expected"] and j["from_ops"] == j["expected"], j.get("problems"))
        q = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "replay", os.path.join(moved, "trans.easel"), "--fresh"], capture_output=True, text=True, env=env, cwd=base)
        j2 = json.loads(q.stdout); C.case("packaged_doc_opens_with_cli_moved", j2["result"] == "PASS" and j2["canvas_hash"] == m["canvas_hashes"]["still"], q.stdout[-200:])
        shutil.rmtree(base, ignore_errors=True)
    finally: os.rename(tmp, ref_png)
    # planted: the package is tampered with after it was made
    base = scratch("easel_pkg_tam_"); t = os.path.join(base, "p"); shutil.copytree(out, t)
    lg = os.path.join(t, "trans.easel", "log.jsonl"); L = open(lg).read().splitlines()
    i = next(k for k, x in enumerate(L) if json.loads(x)["op"].get("op") == "paint")
    r0 = json.loads(L[i]); r0["op"]["size"] = 30; L[i] = json.dumps(r0); open(lg, "w").write("\n".join(L) + "\n")
    q = subprocess.run([sys.executable, os.path.join(t, "rebuild.py"), "--out", os.path.join(base, "rb")], capture_output=True, text=True, cwd=base)
    j = json.loads(q.stdout); C.case("planted_tampered_log_caught", q.returncode == 1 and j["result"] == "FAIL" and any(p["code"] == "REBUILD_MISMATCH" for p in j["problems"]), j["problems"][:2])
    shutil.rmtree(base, ignore_errors=True)


def bad_inputs():
    d = mk("missing", 40, 40, 2, 1, [{"op": "palette", "colors": PAL}, {"op": "reference", "layer": "ref", "path": os.path.join(TD, "no_such.png"), "at": [0, 0], "width": 40}])
    res = PK.build(d.path, os.path.join(TD, "pkg", "missing"))
    C.case("planted_missing_resource_names_op", res["result"] == "FAIL" and any(p["code"] == "RESOURCE_MISSING" and d.order[1] in p["where"] for p in res["problems"]), res["problems"][:1])
    C.case("failed_package_leaves_nothing", not os.path.exists(os.path.join(TD, "pkg", "missing")) and not any(x.startswith("missing.building") for x in os.listdir(os.path.join(TD, "pkg"))), os.listdir(os.path.join(TD, "pkg")))
    # a made-up key-style name: ops.safe_path refuses by name, so no real credential file is involved
    d = mk("secret", 40, 40, 2, 1, [{"op": "reference", "layer": "ref", "path": os.path.join(TD, "dummy.keystore"), "at": [0, 0]}])
    res = PK.build(d.path, os.path.join(TD, "pkg", "secret"))
    C.case("key_style_path_refused", res["result"] == "FAIL" and any(p["code"] == "RESOURCE_REFUSED" for p in res["problems"]), res["problems"][:1])
    other = os.path.join(TD, "pkg", "not_a_pkg"); os.makedirs(other); open(os.path.join(other, "keep.txt"), "w").write("x")
    try: PK.build(d_plain.path, other, force=True); C.case("force_only_replaces_packages", False)
    except BadOp: C.case("force_only_replaces_packages", open(os.path.join(other, "keep.txt")).read() == "x")
    try: PK.build(d_plain.path, os.path.join(TD, "pkg", "plain")); C.case("refuses_existing_out", False)
    except BadOp: C.case("refuses_existing_out", True)
    out, r, m = pkg(d_plain, "plain2", engine=False, formats=["png", "pdf"])
    C.case("no_engine_uses_home", r["result"] != "FAIL" and not os.path.exists(os.path.join(out, "engine")) and set(m["exports"]) == {"png", "pdf"} and m["rebuild_verification"]["result"] == "PASS", r["problems"][:2])
    q = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "package", d_plain.path, "--out", os.path.join(TD, "pkg", "cli"), "--formats", "png,tiff"], capture_output=True, text=True)
    j = json.loads(q.stdout); C.case("cli_package", j["result"] in ("PASS", "WARN") and j["package"].endswith("cli") and j["files"] > 10, j.get("problems"))
    q = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "export", d_plain.path, "jpeg", "--out", os.path.join(OUT, "cli.jpg"), "--dpi", "300"], capture_output=True, text=True)
    j = json.loads(q.stdout); C.case("cli_export_jpeg", j["result"] == "PASS" and j["verification"]["match"], q.stdout[-200:])
    q = subprocess.run([sys.executable, os.path.join(EASEL, "easel.py"), "export", d_trans.path, "sizes", "--out", os.path.join(OUT, "cli_sizes")], capture_output=True, text=True)
    j = json.loads(q.stdout); C.case("cli_export_sizes", j["result"] == "PASS" and j["sizes"], q.stdout[-200:])


for fn in (formats, group_regression, icc_and_dpi, print_sizing, antialias, edges, readback_planted, sizes_and_extension, package_cases, resources_survive_move, bad_inputs):
    C.guard(fn.__name__, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
