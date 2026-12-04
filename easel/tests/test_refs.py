#!/usr/bin/env python3
"""Reference understanding (phase 32, section 32). Run alone: prints one JSON verdict. Planted defects prove each check can fail.
Fixtures are synthetic or our own examples; every picture goes to scratch."""
import json, math, os, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); EASEL = os.path.dirname(HERE)
if EASEL not in sys.path: sys.path.insert(0, EASEL)
if HERE not in sys.path: sys.path.insert(0, HERE)
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from _harness import Cases, scratch
import refs as RF, core, ops as OPS, export as EX, render as R

C = Cases("easel.test_refs")
TMP = scratch("refs_test")
KAI = os.path.join(EASEL, "examples/kai"); RS_KAI = os.path.join(KAI, "refstudio_kai_staff"); RS_VESNA = os.path.join(EASEL, "examples/vesna/ref")
FIG = {"class": "figure"}


def path(n): return os.path.join(TMP, n)


def figure_image(name="fig.png", W=400, H=600, skew=0.0, arm=60, bg=(235, 230, 225), fg=(70, 90, 140), alpha=False, blur=0):
    """an asymmetric humanoid blob: head, torso, one raised arm, two legs"""
    im = Image.new("RGBA", (W, H), bg + (255,) if not alpha else (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = fg + (255,)
    d.ellipse([170 + skew, 40, 240 + skew, 120], fill=c); d.rectangle([160 + skew, 120, 250, 330], fill=c)
    d.polygon([(250, 140), (340, 80 - arm + 60), (355, 95 - arm + 60), (250, 190)], fill=c)
    d.polygon([(160, 140), (90, 290), (110, 300), (175, 190)], fill=c)
    d.polygon([(160, 330), (130, 560), (170, 560), (205, 340)], fill=c); d.polygon([(205, 340), (240, 560), (280, 560), (250, 330)], fill=c)
    if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
    p = path(name); im.save(p); return p


def transformed(src, name, angle, scale, W=500, H=700):
    im = Image.open(src).convert("RGBA")
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    bg = Image.new("RGBA", (W, H), (235, 230, 225, 255)); im2 = Image.new("RGBA", (W, H), (0, 0, 0, 0)); im2.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    rot = im2.rotate(angle, resample=Image.BICUBIC, fillcolor=(235, 230, 225, 255)); bg.alpha_composite(rot); p = path(name); bg.save(p); return p


def doll(kx=1.0, arm_r=1.0, arm_l=1.0, head=1.0, tilt=0.0):
    """a clean front pose in pixels"""
    P = {"crown": [200, 40], "head_c": [200, 40 + 45 * head], "neck": [200, 140], "pelvis": [200, 320], "sh_R": [130, 160], "sh_L": [270, 160], "el_R": [100, 250], "el_L": [300, 250],
         "wr_R": [100 - 20 * (arm_r - 1), 340 + 80 * (arm_r - 1)], "wr_L": [300 + 20 * (arm_l - 1), 340 + 80 * (arm_l - 1)], "hd_R": [100, 380], "hd_L": [300, 380], "hip_R": [160, 330], "hip_L": [240, 330],
         "kn_R": [150, 450], "kn_L": [250, 450], "an_R": [145, 560], "an_L": [255, 560], "toe_R": [130, 580], "toe_L": [270, 580]}
    P = {k: [200 + (v[0] - 200) * kx, v[1]] for k, v in P.items()}
    if tilt:
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt)); P = {k: [200 + (v[0] - 200) * c - (v[1] - 300) * s, 300 + (v[0] - 200) * s + (v[1] - 300) * c] for k, v in P.items()}
    return P


def pic(doll_=None, subject=FIG, png=None, yaw=None, view=None, rec=None):
    p = RF.Pic(png, subject=subject, yaw=yaw, view=view, name="t"); p.doll = doll_; p.rec = rec; return p


def fake_ref_rec(rs, png, roles, source="own", subject=None, id=None, view=None):
    return rs.add(png, roles, source=source, subject=subject if subject is not None else FIG, id=id, view=view)


def by(rep, fam, name):
    return [d for d in rep["families"][fam]["diffs"] if d["name"] == name][0]


def planted_ref_compare(draw_doll, ref_doll, intents=(), roles=("proportion", "pose"), yaw=None):
    png = figure_image("c.png")
    rs = RF.RefSet(); rec = fake_ref_rec(rs, png, list(roles), id="x")
    for i in intents: rs.intend(**i)
    ref = RF.pic_from_ref(rec); ref.doll = ref_doll
    # compare_ref builds its own Pic from the record, so route the numbers through a monkeypatch of pic_from_ref for this case
    orig = RF.pic_from_ref; RF.pic_from_ref = lambda r: ref
    try: return RF.compare_ref(pic(draw_doll, png=png, yaw=yaw), rec, rs)
    finally: RF.pic_from_ref = orig


# ===================================================================== provenance and storage
def t_import():
    a = figure_image("own_a.png"); b = figure_image("own_b.png", fg=(150, 60, 60)); rs = RF.RefSet()
    r1 = rs.add(a, "pose", source="own", id="a", author="Mitch", url=""); r2 = rs.add(b, ["palette", "value"], source="easel", id="b")
    C.case("import_records_source_and_sha", r1["sha256"] == RF.sha256(a) and r1["provenance"]["source"] == "own" and r2["provenance"]["source"] == "easel" and r1["sha256"] != r2["sha256"] and r1["size"] == [400, 600], r1)
    C.case("import_records_roles", r1["roles"] == ["pose"] and r2["roles"] == ["palette", "value"], (r1["roles"], r2["roles"]))
    try: rs.add(a, "nonsense"); ok = False
    except RF.RefError as e: ok = e.code == "BAD_ROLE"
    C.case("unknown_role_refused", ok)
    k = RF.RefSet(); rec = k.add(RS_KAI, ["pose", "proportion"], view="front", id="k")
    C.case("refstudio_first_class", rec["kind"] == "refstudio" and rec["provenance"]["source"] == "refstudio" and rec["provenance"]["copy_allowed"] and rec["sha256_easel_ref"], rec)
    k2 = RF.RefSet(); s = k2.add(RS_KAI, "pose", view="three_quarter", id="k3")
    C.case("refstudio_view_chosen", s["view"] == "three_quarter", s["view"])
    try: k2.add(RS_KAI, "pose", view="bogus", id="k4"); ok = False
    except RF.RefError as e: ok = e.code == "BAD_VIEW"
    C.case("refstudio_bad_view_refused", ok)
    fp = path("rs_copy"); shutil.copytree(RS_KAI, fp)
    rs3 = RF.RefSet(); rs3.add(fp, "pose", view="front", id="c")
    with open(os.path.join(fp, "joints.json"), "a") as f: f.write(" ")
    C.case("changed_source_detected", any(p["code"] == "REF_CHANGED" for p in rs3.verify()), rs3.verify())


def t_provenance_guard():
    book = os.path.join(TMP, "_research", "How-to-draw-books"); os.makedirs(book, exist_ok=True); pg = os.path.join(book, "page12.png"); shutil.copy(figure_image("page.png"), pg)
    rs = RF.RefSet()
    try: rs.add(pg, "pose", source="own", id="bad"); ok = False
    except RF.RefError as e: ok = e.code == "PROVENANCE_CONFLICT"
    C.case("book_cannot_be_declared_own", ok)
    r = rs.add(pg, "pose", source="book", id="bk")
    C.case("book_never_copyable", not r["provenance"]["copy_allowed"] and r["provenance"]["source"] == "book", r["provenance"])
    im = RF.RefSet().add(pg, "pose", id="implied")
    C.case("book_path_implied", im["provenance"]["source"] == "book", im["provenance"]["source"])
    w = figure_image("shutterstock_12.png")
    try: rs.add(w, "pose", source="own", id="wm"); ok = False
    except RF.RefError as e: ok = e.code == "PROVENANCE_CONFLICT"
    C.case("watermark_name_cannot_be_own", ok)
    wr = rs.add(w, "palette", source="web", id="wm2"); wr2 = rs.add(figure_image("wm.png"), "palette", source="web", watermarked=True, id="wm3")
    C.case("watermarked_not_copyable", not wr["provenance"]["copy_allowed"] and wr["provenance"]["watermarked"] and not wr2["provenance"]["copy_allowed"], wr["provenance"])
    # pictures of non-own sources are refused inside the repo; scratch and own are fine
    bad = os.path.join(EASEL, "examples", "_refs_should_not_exist.png")
    d = RF.Pic(figure_image("d.png"), subject=FIG); ref = RF.pic_from_ref(rs["bk"])
    try: RF.overlay(d, ref, RF.manual_transform(), out=bad); ok = False
    except RF.RefError as e: ok = e.code == "REPO_COPY"
    C.case("overlay_of_book_refused_in_repo", ok and not os.path.exists(bad))
    try: RF.contour_guide(ref, out_dir=os.path.join(EASEL, "examples")); ok = False
    except RF.RefError as e: ok = e.code == "REPO_COPY"
    C.case("guide_of_book_refused_in_repo", ok and not os.path.exists(os.path.join(EASEL, "examples", "bk.guide.png")))
    p = RF.overlay(d, ref, RF.manual_transform(), out=path("ok_scratch.png")); C.case("overlay_in_scratch_allowed", os.path.exists(p))
    g = RF.contour_guide(ref, out_dir=path("g1"))
    C.case("book_guide_stores_no_outline", not g["stored_polylines"] and "polylines" not in json.load(open(g["guide_json"])), g)
    own = RF.RefSet(); o = RF.pic_from_ref(own.add(figure_image("own3.png"), "contour", source="own", id="own"))
    g2 = RF.contour_guide(o, out_dir=path("g2")); C.case("own_guide_keeps_outline", g2["stored_polylines"] and g2["n_contours"] >= 1, g2)


def t_numbers_only():
    rs = RF.RefSet(); rs.add(figure_image("n.png"), "pose", source="own", id="n"); p = path("set.json"); rs.save(p)
    d = json.load(open(p)); txt = open(p).read()
    C.case("set_saved_and_reloaded", RF.RefSet.load(p).refs[0]["id"] == "n" and d["schema"] == RF.SCHEMA)
    C.case("set_is_small_text", len(txt) < 3000 and "base64" not in txt, len(txt))
    rs.refs[0]["pixels"] = [[1, 2, 3]]
    try: rs.save(path("bad.json")); ok = False
    except RF.RefError as e: ok = e.code == "PIXELS_IN_STORE"
    C.case("pixels_refused_on_save", ok); rs.refs[0].pop("pixels")
    rs.refs[0]["note"] = "data:image/png;base64,AAAA"
    try: rs.to_json(); ok = False
    except RF.RefError as e: ok = e.code == "PIXELS_IN_STORE"
    C.case("data_uri_refused", ok)
    pp = path("before.json"); r = RF.RefSet(); r.add(figure_image("m.png"), ["silhouette", "palette"], source="own", id="m"); r.save(pp)
    ex = RF.extract(RF.pic_from_ref(r["m"])); RF.assert_numbers_only(ex, "extract")
    C.case("extraction_is_numbers", "silhouette" in ex and "value" in ex and "palette" in ex and "edge" in ex, list(ex))


# ===================================================================== roles
def t_roles():
    d = figure_image("d2.png"); r = figure_image("r2.png", fg=(170, 40, 40), arm=120)
    rs = RF.RefSet(); fake_ref_rec(rs, r, ["palette"], id="p")
    rep = RF.compare_ref(pic(png=d), rs["p"], rs)
    C.case("palette_role_only_palette", list(rep["families"]) == ["palette"], list(rep["families"]))
    C.case("palette_role_sees_colour_change", by(rep, "palette", "weighted_dE")["delta"] > 8, by(rep, "palette", "weighted_dE")["delta"])
    rs2 = RF.RefSet(); fake_ref_rec(rs2, figure_image("r2b.png", fg=(170, 40, 40)), ["silhouette"], id="s")
    rep2 = RF.compare_ref(pic(png=d), rs2["s"], rs2)
    C.case("silhouette_role_only_shape", list(rep2["families"]) == ["silhouette"], list(rep2["families"]))
    C.case("silhouette_ignores_colour", by(rep2, "silhouette", "iou")["delta"] < 0.03, by(rep2, "silhouette", "iou"))
    rs3 = RF.RefSet(); fake_ref_rec(rs3, r, ["inspiration"], id="i")
    rep3 = RF.compare_ref(pic(png=d), rs3["i"], rs3)
    C.case("inspiration_scores_nothing", rep3["families"] == {} and rep3["fixes"] == [], rep3)
    rs4 = RF.RefSet(); fake_ref_rec(rs4, r, ["palette", "silhouette"], id="m")
    rep4 = RF.compare_ref(pic(png=d), rs4["m"], rs4)
    C.case("multiple_roles_on_one_ref", set(rep4["families"]) == {"palette", "silhouette"}, list(rep4["families"]))


def t_multi():
    d = figure_image("multi_d.png"); rs = RF.RefSet()
    fake_ref_rec(rs, figure_image("multi_a.png", fg=(170, 40, 40)), ["palette"], id="col")
    fake_ref_rec(rs, figure_image("multi_b.png", arm=30), ["silhouette"], id="shape")
    fake_ref_rec(rs, figure_image("multi_c.png", blur=4), ["edge"], id="edge")
    v = RF.compare_all(pic(png=d), rs); fams = {r["id"]: list(r["families"]) for r in v["refs"]}
    C.case("three_refs_three_jobs", fams == {"col": ["palette"], "shape": ["silhouette"], "edge": ["edge"]}, fams)
    C.case("responsibility_reported", v["responsibility"]["edge"] == ["edge"], v["responsibility"])


# ===================================================================== alignment and overlays
def t_align():
    base = figure_image("a_base.png"); rot = transformed(base, "a_rot.png", 18, 0.8)
    d = RF.Pic(base, subject=FIG); r = RF.Pic(rot, subject=FIG)
    T = RF.align(d, r, method="silhouette"); sc = T["scale"]; ro = T["rotate_deg"]
    C.case("silhouette_recovers_scale", abs(sc - 1 / 0.8) < 0.04, sc)
    C.case("silhouette_recovers_rotation", abs(wrap(ro + 18)) < 2.5 or abs(wrap(ro - 18)) < 2.5, ro)
    C.case("silhouette_iou_high", T["iou"] > 0.85, T["iou"])
    f = Image.open(base).convert("RGBA").transpose(Image.FLIP_LEFT_RIGHT); fp = path("a_flip.png"); f.save(fp)
    T2 = RF.align(d, RF.Pic(fp, subject=FIG), method="silhouette", allow_flip=True)
    C.case("flip_found_when_allowed", T2["flip"] and T2["iou"] > 0.85, (T2["flip"], T2["iou"]))
    P = doll(); M = RF.manual_transform(scale=1.3, rotate_deg=12, translate=(30, -20), about=(200, 300)); Q = {k: RF.apply_transform(M, [v])[0].tolist() for k, v in P.items()}
    T3 = RF.align_landmarks(P, Q)
    back = RF.apply_transform(T3, [Q["crown"]])[0]
    C.case("landmark_align_exact", np.linalg.norm(back - P["crown"]) < 0.5 and T3["rmse_px"] < 0.5, T3["rmse_px"])
    M2 = RF.manual_transform(scale=1.0, rotate_deg=30); y = RF.apply_transform(M2, [[100, 0]])[0]
    C.case("rotation_convention", y[1] < 0 and abs(M2["rotate_deg"] - 30) < 1e-6, (y.tolist(), M2["rotate_deg"]))
    Q["wr_R"] = [Q["wr_R"][0] + 90, Q["wr_R"][1]]; T4 = RF.align_landmarks(P, Q)
    C.case("bad_landmark_isolated", "wr_R" in T4["dropped"] and T4["rmse_px"] < 1.0, T4["dropped"])
    for mode in ("blend", "onion", "difference", "checker", "edges"):
        o = RF.overlay(d, r, T, mode=mode, out=path(f"ov_{mode}.png"))
        a = np.asarray(Image.open(o).convert("RGB")).astype(float)
        C.case(f"overlay_{mode}_written", a.shape[:2] == (600, 400) and a.std() > 3, a.std())
    a = np.asarray(Image.open(RF.overlay(d, r, T, mode="onion", out=path("ov_c.png"), crop=(0, 0, 100, 150), zoom=3))).shape
    C.case("overlay_crop_zoom", a[:2] == (450, 300), a)


def wrap(a): return (a + 180) % 360 - 180


# ===================================================================== extraction
def t_extract():
    alpha = figure_image("ex_alpha.png", alpha=True); m, s, c, n = RF.subject_mask(RF.load_rgba(alpha))
    opaque = figure_image("ex_opaque.png"); m2, s2, c2, n2 = RF.subject_mask(RF.load_rgba(opaque))
    C.case("silhouette_alpha", "alpha" in n and c > 0.9, n); C.case("silhouette_opaque_flood", "border_flood" in n2 and c2 > 0.9, n2)
    C.case("silhouette_alpha_and_flood_agree", RF.iou(m, m2) > 0.97, RF.iou(m, m2))
    # gradient background with an enclosed gap (the arm/body hole) and a soft vignette
    W, H = 500, 700; yy, xx = np.indices((H, W)); r = np.hypot((xx - 250) / 350, (yy - 350) / 350); bg = np.dstack([140 - 22 * r, 160 - 22 * r, 180 - 18 * r])
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGBA"); d = ImageDraw.Draw(im); d.ellipse([150, 200, 350, 500], fill=(190, 80, 90, 255)); d.ellipse([230, 310, 275, 370], fill=(int(bg[340, 252, 0]), int(bg[340, 252, 1]), int(bg[340, 252, 2]), 255))
    p = path("ex_grad.png"); im.save(p); M3, s3, c3, n3 = RF.subject_mask(RF.load_rgba(p))
    ks = s3; hole = M3[int(340 * ks), int(252 * ks)]; solid = M3[int(250 * ks), int(250 * ks)]; out = M3[int(40 * ks), int(40 * ks)]
    C.case("silhouette_gradient_bg_with_hole", solid and not out and not hole, (bool(solid), bool(out), bool(hole), c3))
    noise = (np.random.default_rng(3).random((500, 500, 3)) * 255).astype(np.uint8); Image.fromarray(noise).save(path("noise.png"))
    _, _, cn, nn = RF.subject_mask(RF.load_rgba(path("noise.png"))); C.case("noise_low_confidence", cn < 0.5, (cn, nn))
    S = RF.silhouette_stats(m); C.case("major_axis_near_vertical", abs(abs(S["axis_angle_deg"]) - 90) < 15 and S["elongation"] > 1.4, S)
    bar = np.zeros((300, 300), bool)
    for t in range(-120, 121):
        x, y = 150 + t * math.cos(math.radians(30)), 150 - t * math.sin(math.radians(30))
        bar[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4] = True
    C.case("axis_angle_measured", abs(RF.silhouette_stats(bar)["axis_angle_deg"] - 30) < 3, RF.silhouette_stats(bar)["axis_angle_deg"])
    # value masses: three stacked blocks at known values
    a = np.zeros((300, 300, 4), np.float32); a[..., 3] = 1; a[:100] = [.1, .1, .1, 1]; a[100:200] = [.5, .5, .5, 1]; a[200:] = [.92, .92, .92, 1]
    V = RF.value_stats(a); shares = [round(l["share"], 2) for l in V["levels"]]
    C.case("value_three_masses", shares == [0.33, 0.33, 0.33] or shares == [0.34, 0.33, 0.33] or shares == [0.33, 0.34, 0.33] or shares == [0.33, 0.33, 0.34], shares)
    top = V["masses"][0]; C.case("value_mass_located", 0 <= top["centroid_norm"][1] <= 1 and top["share"] > 0.3, top)
    ra = RF.RefSet(); rec = ra.add(RS_VESNA, ["pose"], view="front", id="v"); p2 = RF.pic_from_ref(rec); ex = RF.extract(p2)
    C.case("refstudio_landmarks_canonical_LR", all(k in p2.doll for k in ("sh_L", "sh_R", "wr_L", "an_R", "crown", "pelvis")) and "sh_n" not in p2.doll, list(p2.doll))
    er = json.load(open(os.path.join(RS_VESNA, "easel_ref.json")))["front"]; near = er["near_arm"]
    C.case("refstudio_near_maps_to_right_side", p2.doll[f"sh_{near}"] == er["doll_joints"]["sh_n"] and p2.doll[f"sh_{RF.other(near)}"] == er["doll_joints"]["sh_f"], near)
    C.case("refstudio_hands_21_points", len(p2.hands["L"]) == 21 and len(p2.hands["R"]) == 21, len(p2.hands["L"]))
    C.case("refstudio_hand_visibility_kept", isinstance(p2.visible["L"], dict) and any(not v for v in p2.visible["L"].values()), p2.visible["L"])
    C.case("refstudio_extract_without_render", "pixels" in ex and "proportions" in ex and "foreshortening" in ex, list(ex))
    kk = RF.pic_from_ref(RF.RefSet().add(RS_KAI, "pose", view="front", id="q"))
    fs = kk.foreshort
    C.case("refstudio_props_read", "staff" in kk.props, list(kk.props))
    C.case("foreshortening_flags_receding_forearm", fs.get("forearm_L", 1) < 0.6 and fs.get("thigh_R", 0) > 0.9, RF.round_all(fs, 2))
    m = RF.body_marks_to_doll({"crown": [1, 1], "sh_l": [2, 2], "sh_r": [3, 3]}); C.case("body_marks_image_left_is_R", m["sh_R"] == [2, 2] and m["sh_L"] == [3, 3], m)


def t_proportions():
    P = doll(); r = RF.doll_ratios(P)
    C.case("ratios_scale_invariant", all(abs(RF.doll_ratios({k: [v[0] * 3 + 7, v[1] * 3 - 11] for k, v in P.items()})[k] - r[k]) < 1e-9 for k in r))
    C.case("ratios_rotation_invariant", all(abs(RF.doll_ratios(doll(tilt=23))[k] - r[k]) < 1e-3 for k in ("torso", "thigh_L", "shoulder_width")))
    same = planted_ref_compare(doll(), doll()); C.case("identical_pose_no_errors", same["families"]["ratios"]["counts"]["error"] == 0 and same["families"]["joints"]["counts"]["error"] == 0, same["families"]["ratios"]["counts"])
    # planted defect: one forearm 40% long
    one = planted_ref_compare(doll(arm_r=1.4), doll()); d = by(one, "ratios", "forearm_R")
    C.case("one_sided_limb_is_error", d["class"] == "error", d)
    C.case("error_has_fix", any(f["name"] == "forearm_R" and f["class"] == "error" for f in one["fixes"]), one["fixes"])
    both = planted_ref_compare(doll(arm_r=1.4, arm_l=1.4), doll()); d = by(both, "ratios", "forearm_R")
    C.case("both_sides_alike_is_style", d["class"] == "consistent_style", d)
    intent = {"family": "ratios", "name": "forearm_*", "direction": "larger", "max_delta": 0.3, "reason": "long heroic arms"}
    ok = planted_ref_compare(doll(arm_r=1.4, arm_l=1.4), doll(), [intent]); d = by(ok, "ratios", "forearm_R")
    C.case("declared_intent_is_intentional", d["class"] == "intentional" and d["reason"] == "long heroic arms", d)
    C.case("intentional_gives_no_fix", not any(f["name"] == "forearm_R" for f in ok["fixes"]), ok["fixes"])
    tight = dict(intent, max_delta=0.01); bad = planted_ref_compare(doll(arm_r=1.4, arm_l=1.4), doll(), [tight]); d = by(bad, "ratios", "forearm_R")
    C.case("intent_exceeded_is_error", d["class"] == "error" and d["code"] == "INTENT_EXCEEDED", d)
    wrong = dict(intent, direction="smaller"); bad = planted_ref_compare(doll(arm_r=1.4, arm_l=1.4), doll(), [wrong]); d = by(bad, "ratios", "forearm_R")
    C.case("intent_wrong_direction_is_error", d["class"] == "error", d)
    unknown = planted_ref_compare(doll(head=1.6), doll()); d = by(unknown, "ratios", "head_height")
    C.case("unpaired_difference_is_unresolved", d["class"] == "unresolved", d)
    twist = planted_ref_compare(doll(), doll(), roles=("pose",)); C.case("pose_role_no_ratios", "ratios" not in twist["families"], list(twist["families"]))
    P2 = doll(); P2["el_L"] = [360, 170]; P2["wr_L"] = [430, 90]     # the arm thrown up: a real pose error against this mannequin
    ax = planted_ref_compare(P2, doll(), roles=("pose",)); d = by(ax, "axes", "upper_arm_L"); jd = by(ax, "joints", "wr_L")
    C.case("pose_error_found", d["class"] == "error" and d["delta"] > 12, d); C.case("pose_error_move_hint", jd["move_px"] is not None and jd["class"] == "error", jd)


def t_relation():
    d = figure_image("rel_d.png"); same_shape = figure_image("rel_chair.png", fg=(90, 60, 30))        # identical silhouette: a perfect numeric score
    # 1. Unrelated subject with a perfect silhouette
    rs = RF.RefSet(); rs.add(same_shape, ["silhouette"], source="own", id="chair", subject={"class": "furniture", "name": "chair"})
    rep = RF.compare_ref(pic(png=d), rs["chair"], rs); e = rep["families"]["silhouette"]; iou_d = by(rep, "silhouette", "iou")["delta"]
    C.case("unrelated_scored_perfect_numerically", iou_d < 0.02, iou_d)
    C.case("unrelated_score_ignored", e["score_ignored"] and not e["actionable"] and e["relation"] == RF.UNRELATED, e)
    C.case("unrelated_gives_no_fixes", rep["fixes"] == [], rep["fixes"])
    C.case("unrelated_says_why", any(p["code"] == "REF_UNRELATED" for p in rep["problems"]), rep["problems"])
    # 2. undeclared subject: never acted on
    rs2 = RF.RefSet(); rs2.add(figure_image("rel_u.png", arm=120), ["silhouette"], source="own", id="u")
    r2 = RF.compare_ref(pic(png=d, subject={}), rs2["u"], rs2); e2 = r2["families"]["silhouette"]
    C.case("undeclared_is_uncertain_not_actionable", e2["relation"] == RF.UNCERTAIN and not e2["actionable"] and r2["fixes"] == [], e2["relation"])
    # 3. An unrelated palette reference is still valid for palette
    rs3 = RF.RefSet(); rs3.add(figure_image("rel_p.png", fg=(170, 40, 40)), ["palette"], source="own", id="pal", subject={"class": "landscape"})
    r3 = RF.compare_ref(pic(png=d), rs3["pal"], rs3); C.case("palette_reference_crosses_subjects", r3["families"]["palette"]["actionable"] and r3["relation"] == RF.RELATED, r3["families"]["palette"]["relation"])
    # 4. Different view
    k = RF.RefSet(); rec = k.add(RS_KAI, ["pose"], view="three_quarter", id="v3"); P = doll()
    rep = RF.compare_ref(pic(P, yaw=-40.0, png=d), rec, k); C.case("different_view_not_actionable", rep["families"]["joints"]["relation"] == RF.UNRELATED and rep["fixes"] == [], rep["families"]["joints"]["reasons"])
    # 5. Mannequin in a totally different pose
    rng = np.random.default_rng(4); far = {k_: [v[0] + float(rng.uniform(-260, 260)), v[1] + float(rng.uniform(-260, 260))] for k_, v in doll().items()}     # joints scrambled: no relation to the mannequin's pose
    rep = planted_ref_compare(far, doll(), roles=("pose",)); C.case("different_pose_is_unrelated", rep["families"]["joints"]["relation"] == RF.UNRELATED and not rep["fixes"], rep["families"]["joints"]["reasons"])
    # 6. A named different character stays unrelated even with a matching shape, and a mannequin stays generic
    rs6 = RF.RefSet(); rs6.add(same_shape, ["silhouette"], source="own", id="c2", subject={"class": "figure", "name": "bob"})
    e6 = RF.compare_ref(pic(png=d, subject={"class": "figure", "name": "vesna"}), rs6["c2"], rs6)["families"]["silhouette"]
    C.case("different_named_character_unrelated", e6["relation"] == RF.UNRELATED, e6["reasons"])
    # 7. ranking: the related reference wins although the unrelated scores better
    rs7 = RF.RefSet(); rs7.add(same_shape, ["silhouette"], source="own", id="chair", subject={"class": "furniture"}); rs7.add(figure_image("rel_rel.png", arm=140, skew=12), ["silhouette"], source="own", id="fig", subject=FIG)
    rk = RF.rank_refs(pic(png=d), rs7, "silhouette")
    C.case("rank_excludes_unrelated_high_scorer", [r["id"] for r in rk["ranked"]] == ["fig"] and rk["skipped"][0]["id"] == "chair", rk)
    C.case("rank_records_chair_scored_higher", rk["skipped"][0]["score"] >= rk["ranked"][0]["score"], (rk["skipped"][0]["score"], rk["ranked"][0]["score"]))
    # 8. judge_change: an edit toward the unrelated reference is caught
    before = figure_image("j_before.png", arm=140, skew=12); after = figure_image("j_after.png")
    rs8 = RF.RefSet(); rs8.add(same_shape, ["silhouette"], source="own", id="chair", subject={"class": "furniture"})
    v = RF.judge_change(pic(png=before), pic(png=after), rs8)
    C.case("chasing_unrelated_ref_fails", v["result"] == "FAIL" and any(p["code"] == "REF_CHASE" for p in v["problems"]), v["problems"])
    rs9 = RF.RefSet(); rs9.add(same_shape, ["silhouette"], source="own", id="fig2", subject=FIG)
    v = RF.judge_change(pic(png=before), pic(png=after), rs9)
    C.case("following_related_ref_is_not_chase", not any(p["code"] == "REF_CHASE" for p in v["problems"]), v["problems"])
    # 9. numbers cannot promote: a near-perfect score leaves an undeclared reference uncertain
    C.case("numeric_score_cannot_accept", e2["relation"] != RF.RELATED, e2["relation"])
    # 10. bilateral false friend: the score of a related ref drops when an intent is exceeded, with an INTENT_LOST verdict
    png = figure_image("intent_d.png"); rs10 = RF.RefSet(); rec = rs10.add(png, ["proportion"], source="own", id="x", subject=FIG); rs10.intend("ratios", "forearm_*", "larger", 0.08, reason="long arms")
    a = pic(doll(arm_r=1.3, arm_l=1.3), png=png); b = pic(doll(arm_r=2.2, arm_l=2.2), png=png); ref = RF.Pic(png, subject=FIG, name="x"); ref.doll = doll(); ref.rec = rec
    orig = RF.pic_from_ref; RF.pic_from_ref = lambda r: ref
    try: v = RF.judge_change(a, b, rs10)
    finally: RF.pic_from_ref = orig
    C.case("intent_lost_detected", any(p["code"] == "INTENT_LOST" for p in v["problems"]) and v["result"] == "FAIL", v["problems"])


# ===================================================================== perspective
def t_perspective():
    def box_room(W=900, H=700, v1=(-300, 300), v2=(1250, 300)):
        im = Image.new("RGB", (W, H), (240, 238, 232)); d = ImageDraw.Draw(im)
        for x in range(180, 760, 58):      # vertical wall edges receding into two vanishing points (two-point)
            for vp in (v1, v2):
                for y in (120, 520):
                    d.line([(x, y), vp], fill=(30, 30, 40), width=3)
        for x in range(180, 760, 116): d.line([(x, 50), (x, 650)], fill=(30, 30, 40), width=2)
        return im
    p = path("persp2.png"); box_room().save(p); R2 = RF.analyze_perspective(p)
    fin = [v for v in R2["vanishing_points"] if v["xy"] is not None]
    d1 = min(np.hypot(v["xy"][0] + 300, v["xy"][1] - 300) for v in fin) if fin else 1e9
    d2 = min(np.hypot(v["xy"][0] - 1250, v["xy"][1] - 300) for v in fin) if fin else 1e9
    C.case("two_point_vps_found", d1 < 15 and d2 < 15, (d1, d2, R2["type"])); C.case("two_point_type", R2["type"] in ("two_point", "three_point"), R2["type"])
    C.case("horizon_recovered", R2["horizon"] and abs(R2["horizon"]["y_at_center"] - 300) < 8 and abs(R2["horizon"]["tilt_deg"]) < 2, R2["horizon"])
    im = Image.new("RGB", (800, 600), (240, 238, 232)); d = ImageDraw.Draw(im)
    for a in range(-170, 180, 18): d.line([(400, 260), (400 + 900 * math.cos(math.radians(a)), 260 + 900 * math.sin(math.radians(a)))], fill=(20, 20, 30), width=2)
    p1 = path("persp1.png"); im.save(p1); R1 = RF.analyze_perspective(p1)
    C.case("one_point", R1["type"] == "one_point" and R1["horizon"] and abs(R1["horizon"]["y_at_center"] - 260) < 6, (R1["type"], R1["horizon"]))
    blob = figure_image("persp_blob.png"); R0 = RF.analyze_perspective(blob); C.case("figure_has_no_invented_horizon", R0["type"] == "none" or R0["confidence"] < 0.6, (R0["type"], R0["confidence"]))
    rng = np.random.default_rng(1); a = (rng.random((400, 400, 3)) * 30 + 200).astype(np.uint8); Image.fromarray(a).save(path("noise_p.png")); Rn = RF.analyze_perspective(path("noise_p.png")); C.case("noise_gives_none", Rn["type"] == "none", Rn)
    im = Image.new("RGB", (900, 500), (225, 225, 220)); d = ImageDraw.Draw(im)
    for x in range(40, 880, 120): d.line([(x, 30), (x, 470)], fill=(20, 20, 30), width=3)
    for y in range(30, 480, 110): d.line([(30, y), (880, y)], fill=(20, 20, 30), width=3)
    for a, b, c in ((600, 70, 18), (610, 75, 22), (620, 78, 25)): d.line([(a, b), (a + 150, b + c)], fill=(20, 20, 30), width=2)     # three stray near-concurrent lines
    p = path("persp_elev.png"); im.save(p); Re = RF.analyze_perspective(p); C.case("frontal_elevation_gets_no_horizon", Re["horizon"] is None and Re["type"] == "parallel", (Re["type"], Re["horizon"]))
    jv = json.load(open(os.path.join(RS_KAI, "joints.json")))["views"]["front"]; cam = RF.refstudio_camera(jv)
    C.case("refstudio_camera_recovered", cam["reprojection_rms_px"] < 0.5 and np.linalg.norm(np.array(cam["camera_world"]) - jv["camera"]) < 0.02, cam["camera_world"])
    C.case("refstudio_horizon_is_camera_height", abs(cam["horizon"]["y_norm"] - 0.5) < 0.01 and abs(cam["camera_height_m"] - jv["camera"][2]) < 0.02, cam["horizon"])
    # comparison: shift a vanishing point and the horizon delta shows it
    box_room(v1=(-300, 380), v2=(1250, 380)).save(path("persp3.png")); r3 = RF.analyze_perspective(path("persp3.png"))
    d3 = {x["name"]: x for x in RF.cmp_perspective(r3, R2)}
    C.case("perspective_compare_detects_horizon_shift", abs(d3["horizon_y_norm"]["delta"] - 80 / 700) < 0.02, d3["horizon_y_norm"])


# ===================================================================== palette and edges
def t_palette_edges():
    a = figure_image("pal_a.png"); b = figure_image("pal_b.png", fg=(160, 50, 40)); c = figure_image("pal_c.png")
    Pa = RF.palette_stats(RF.load_rgba(a)); Pb = RF.palette_stats(RF.load_rgba(b)); Pc = RF.palette_stats(RF.load_rgba(c))
    same = {d["name"]: d for d in RF.cmp_palette(Pa, Pc)}; diff = {d["name"]: d for d in RF.cmp_palette(Pa, Pb)}
    C.case("palette_same_is_zero", same["weighted_dE"]["delta"] < 1.0, same["weighted_dE"]["delta"]); C.case("palette_change_measured", diff["weighted_dE"]["delta"] > 8, diff["weighted_dE"]["delta"])
    warm = RF.palette_stats(RF.load_rgba(figure_image("pal_w.png", bg=(240, 180, 120), fg=(200, 60, 30)))); cool = RF.palette_stats(RF.load_rgba(figure_image("pal_co.png", bg=(150, 190, 230), fg=(40, 60, 120))))
    C.case("warm_cool_measured", warm["warm_fraction"] > 0.7 and cool["warm_fraction"] < 0.3, (warm["warm_fraction"], cool["warm_fraction"]))
    hard = RF.edge_stats(RF.load_rgba(a)); soft = RF.edge_stats(RF.load_rgba(figure_image("edge_soft.png", blur=7)))
    C.case("hard_vs_soft_edges", hard["hard_fraction"] > soft["hard_fraction"] + 0.3 and soft["soft_fraction"] > hard["soft_fraction"] + 0.3, (hard["hard_fraction"], soft["hard_fraction"], hard["soft_fraction"], soft["soft_fraction"]))
    d = {x["name"]: x for x in RF.cmp_edge(hard, soft)}; C.case("edge_compare_reports_treatment", abs(d["hard_fraction"]["delta"]) > 0.3, d["hard_fraction"]["delta"])
    im = Image.new("RGB", (400, 400), "white"); dr = ImageDraw.Draw(im); im2 = im.copy(); dr2 = ImageDraw.Draw(im2)
    for y in range(40, 380, 34): dr.line([(30, y), (370, y + 12)], fill=(10, 10, 20), width=3); dr2.line([(30, y), (370, y + 12)], fill=(10, 10, 20), width=8)
    im.save(path("ln1.png")); im2.save(path("ln2.png")); L1 = RF.edge_stats(RF.load_rgba(path("ln1.png"))); L2 = RF.edge_stats(RF.load_rgba(path("ln2.png")))
    C.case("line_weight_measured", 1.8 < L2["line_width_rel"] / max(L1["line_width_rel"], 1e-3) < 5.0, (L1["line_width_rel"], L2["line_width_rel"]))
    render_like = {"hard_fraction": .4, "soft_fraction": .3, "lost_fraction": .0, "line_width_rel": 9.0, "ink_fraction": 0.004}; drawing = {"hard_fraction": .4, "soft_fraction": .3, "lost_fraction": .0, "line_width_rel": 3.0, "ink_fraction": 0.04}
    C.case("no_line_compare_against_shaded_render", not [x for x in RF.cmp_edge(drawing, render_like) if x["name"].startswith("line")], [x["name"] for x in RF.cmp_edge(drawing, render_like)])


# ===================================================================== contour guides
def t_guides():
    rs = RF.RefSet(); rec = rs.add(figure_image("guide_src.png"), "contour", source="own", id="own"); g = RF.contour_guide(RF.pic_from_ref(rec), out_dir=path("guides"))
    C.case("guide_is_separate_files", os.path.exists(g["guide_png"]) and os.path.exists(g["guide_json"]) and g["guide_json"] != g["guide_png"], g)
    J = json.load(open(g["guide_json"])); C.case("guide_marked_not_artwork", J["export"] is False and J["final_artwork"] is False, {k: J[k] for k in ("export", "final_artwork")})
    a = np.asarray(Image.open(g["guide_png"]))[..., 3]; C.case("guide_has_lines_only", a.max() > 200 and 0.002 < (a > 40).mean() < 0.12, (a > 40).mean())

    def doc(with_guide):
        st = core.State({"w": 200, "h": 300, "ppu": 2.0, "seed": 1}); OPS.apply(st, {"op": "palette", "colors": {"a": "#336699", "bg": "#ddddcc"}}, "1"); OPS.apply(st, {"op": "layer", "name": "art", "kind": "vector"}, "2")
        OPS.apply(st, {"op": "shape", "layer": "art", "id": "b", "shape": {"type": "rect", "xywh": [0, 0, 200, 300]}, "fill": "bg", "line": None}, "3"); OPS.apply(st, {"op": "shape", "layer": "art", "id": "s", "shape": {"type": "rect", "xywh": [60, 80, 80, 140]}, "fill": "a", "line": None}, "4")
        if with_guide:
            for i, op in enumerate(RF.guide_ops(g["guide_png"], width=200)): OPS.apply(st, op, f"g{i}")
        return st
    plain, guided = doc(False), doc(True)
    C.case("guide_layer_is_reference_kind", guided.layer("ref_guide").kind == "reference" and not guided.layer("ref_guide").export, guided.layer("ref_guide").kind)
    preview = R.composite(guided, guided.frame, include=lambda L: L.export or L.kind in ("guide", "reference")); exported = R.composite(guided, guided.frame); base = R.composite(plain, plain.frame)
    C.case("guide_visible_while_drawing", np.abs(preview - base).max() > 0.05, float(np.abs(preview - base).max()))
    C.case("guide_absent_from_composite_export", np.abs(exported - base).max() == 0.0, float(np.abs(exported - base).max()))
    C.case("guide_not_in_export_list", all(L.name != "ref_guide" for L in EX.exported(guided)), [L.name for L in EX.exported(guided)])
    p1, p2 = path("ex_plain.png"), path("ex_guided.png"); EX.png(plain, p1); EX.png(guided, p2)
    C.case("exported_png_identical", (np.asarray(Image.open(p1)) == np.asarray(Image.open(p2))).all())
    # trace check: planted tracing against a book, and an honest drawing
    book = RF.RefSet(); br = book.add(figure_image("trace_src.png"), "contour", source="book", id="bk"); ref = RF.pic_from_ref(br); d = RF.Pic(figure_image("trace_src2.png"), subject=FIG)
    t = RF.trace_check(d, ref, RF.manual_transform()); C.case("traced_copy_detected", t["traced"] and t["problem"]["severity"] == "FAIL" and t["problem"]["code"] == "TRACED_FROM_REF", t)
    d2 = RF.Pic(figure_image("trace_own.png", arm=150, skew=20), subject=FIG); t2 = RF.trace_check(d2, ref, RF.manual_transform()); C.case("redrawn_not_flagged", not t2["traced"], t2)


# ===================================================================== the real drawings
def t_kai():
    png = os.path.join(KAI, "kai_anime_v7@2x.png"); ops = os.path.join(KAI, "kai_anime_v7.ops.jsonl")
    rs = RF.RefSet(); rec = rs.add(RS_KAI, ["pose", "proportion"], view="front", id="mq")
    d = RF.drawing_pic(png, ops=ops, canvas=(400, 460), subject=FIG, yaw=0.0)
    C.case("kai_doll_from_ops", len(d.doll) >= 20 and all(k in d.doll for k in ("wr_R", "wr_L", "sh_R", "crown")), len(d.doll))
    C.case("kai_doll_scaled_to_png", 700 < d.doll["crown"][0] < 1000 and 500 < d.doll["crown"][1] < 700, d.doll["crown"])
    C.case("kai_head_landmarks_found", d.head and "eye_l_c" in d.head and "chin" in d.head and d.head["eye_l_c"][0] < d.head["eye_r_c"][0], list(d.head)[:6])
    v = RF.compare_all(d, rs); r = v["refs"][0]; j = r["families"]["joints"]
    C.case("kai_mannequin_is_related", j["relation"] == RF.RELATED and j["actionable"], j["reasons"])
    C.case("kai_refstudio_keeps_side_mapping", abs(d.doll["wr_L"][0] - d.doll["wr_R"][0]) > 200 and d.doll["wr_R"][1] < d.doll["wr_L"][1], (d.doll["wr_R"], d.doll["wr_L"]))     # R hand is high on the staff in the job
    C.case("kai_differences_classified", sum(j["counts"].values()) == len(j["diffs"]) and j["counts"]["match"] + j["counts"]["error"] > 5, j["counts"])
    rat = r["families"]["ratios"]; head = [x for x in rat["diffs"] if x["name"] == "head_height"][0]
    C.case("kai_anime_head_measured", head["drawing"] > head["ref"] + 0.03, head)
    rs.intend("ratios", "head_height", "larger", 0.08, reason="anime head", ref="mq"); rs.intend("ratios", "torso", "smaller", 0.2, reason="short anime torso, long legs"); rs.intend("ratios", "shoulder_width", "smaller", 0.2, reason="narrow anime build")
    v2 = RF.compare_all(d, rs); h2 = [x for x in v2["refs"][0]["families"]["ratios"]["diffs"] if x["name"] == "head_height"][0]
    C.case("kai_intent_recorded", h2["class"] == "intentional", h2)
    C.case("kai_style_counts_change", v2["refs"][0]["families"]["ratios"]["counts"]["intentional"] >= 3, v2["refs"][0]["families"]["ratios"]["counts"])
    Rv = RF.pic_from_ref(rs["mq"]); cam = Rv.camera; C.case("kai_refstudio_camera", cam["reprojection_rms_px"] < 0.5, cam["reprojection_rms_px"])
    P = dict(d.doll); P["wr_R"] = [P["wr_R"][0] - 200, P["wr_R"][1] + 300]; dd = RF.Pic(png, subject=FIG, yaw=0.0, name="planted"); dd.doll = P; dd.head = d.head
    vv = RF.compare_all(dd, RF.RefSet(refs=[copy_rec(rs["mq"])])); j2 = vv["refs"][0]["families"]["joints"]; w = [x for x in j2["diffs"] if x["name"] == "wr_R"][0]
    C.case("kai_planted_wrist_defect_flagged", w["class"] == "error" and w["delta"] > 0.1, w)
    far = RF.Pic(png, subject=FIG, yaw=70.0, name="wrong view"); far.doll = d.doll; e = RF.compare_all(far, RF.RefSet(refs=[copy_rec(rs["mq"])]))["refs"][0]["families"]["joints"]
    C.case("kai_wrong_view_not_actionable", e["relation"] == RF.UNRELATED and not e["actionable"], e["reasons"])


def copy_rec(r): return json.loads(json.dumps(r))


def t_vesna():
    rs = RF.RefSet(); rec = rs.add(RS_VESNA, ["pose"], view="front", id="v"); p = RF.pic_from_ref(rec)
    C.case("vesna_ref_stature_positive", RF.stature(p.doll) > 900, RF.stature(p.doll)); C.case("vesna_foreshort_values_valid", all(0 < v <= 1.0 for v in p.foreshort.values()), RF.round_all(p.foreshort, 2))
    q = rs.add(os.path.join(EASEL, "examples/vesna/portrait/vesna_front.png"), ["palette", "value", "edge"], source="easel", id="sib", subject={"class": "figure", "name": "vesna"})
    C.case("vesna_easel_drawing_copyable", q["provenance"]["copy_allowed"], q["provenance"])
    d = RF.Pic(os.path.join(EASEL, "examples/vesna/portrait/vesna_hero_3q_right.png"), subject={"class": "figure", "name": "vesna"}, name="d")
    rep = RF.compare_ref(d, q, rs); C.case("vesna_same_palette_is_close", by(rep, "palette", "weighted_dE")["delta"] < 5, by(rep, "palette", "weighted_dE")["delta"])
    C.case("vesna_sibling_silhouette_mask_conf", d.silhouette()[2] >= 0.7, d.silhouette()[2:])


CASES = [("import", t_import), ("provenance", t_provenance_guard), ("numbers", t_numbers_only), ("roles", t_roles), ("multi", t_multi), ("align", t_align), ("extract", t_extract), ("proportions", t_proportions), ("relation", t_relation),
         ("perspective", t_perspective), ("palette_edges", t_palette_edges), ("guides", t_guides), ("kai", t_kai), ("vesna", t_vesna)]
for name, fn in CASES: C.guard(name, fn)
shutil.rmtree(TMP, ignore_errors=True)
C.finish()
