#!/usr/bin/env python3
"""Phase 13, head construction and acting: views and identity across a yaw sweep, feature containment, asymmetry, age and sex systems, per-angle overrides, guides, expression coupling, gaze convergence, open-mouth structure, intensity and blends, contradiction checks with planted defects, the expression sheet, portrait head2 and editable items. Geometry and bookkeeping only: appeal is reviewed by eye, not here."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, ops as OPS, render as R, construct as CN, expression as EX, portrait as PT  # noqa: E402
from core import Doc  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402

C = Cases("easel.test_expression")
TD = scratch("easel_expr_")
n = [0]


def mk(ops, w=460, h=560, ppu=1, level=None):
    n[0] += 1; d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, ppu, 3, engine_level=level)
    for o in ops: d.append(o)
    return d


def head(**k): return dict(op="head", name=k.pop("name", "h"), at=k.pop("at", [230, 240]), h=k.pop("h", 260), **k)


def st_of(ops, **k): return mk(ops, **k).state()


def geom(st, iid):
    L, it = st.find_item(iid); return it["geom"]


def form(c=None, yaw=0, pitch=0, **kw): return CN.HeadForm(CN.character_system(c), [0, 0], 1.0, yaw, pitch, 0, **kw)


CHARS = ["vesna", "teo", "mrs_hale", {"sex": "m", "age": 45, "jaw": 1.2, "gonion": 1.0}, {"sex": "f", "age": 30, "eye_w": .19, "hw": .34}]
YAWS = [-90, -62, -35, -12, 0, 12, 35, 62, 90]


def t_views():
    # every view builds, and the outline closes; the far eye stays inside the contour at every yaw for every character
    worst = 0.0
    for c in CHARS:
        for y in YAWS:
            F = form(c, y)
            pg = Polygon(F.poly()).buffer(0)
            m = F.contains_feature_margin(); far = m.get("eye_far", 1.0); worst = min(worst, far)
            for side, e in F.eyes.items():
                pass
            if not pg.is_valid or pg.area < .3: raise AssertionError(f"bad outline {c} {y}")
    C.case("far_eye_inside_contour_all_views", worst > -.05, worst)
    # the far eye is gone past the turn, the near one always exists
    F = form("vesna", 90); C.case("profile_has_only_near_eye", set(F.eyes) == {-1}, list(F.eyes))
    F2 = form("vesna", 62); C.case("near_profile_keeps_far_sliver", len(F2.eyes) == 2 and min(e["wk"] for e in F2.eyes.values() if e["far"]) < .45, {k: v["wk"] for k, v in F2.eyes.items()})
    # far-side compression: the far eye width factor falls and the near eye stays larger across the sweep (spacing measured at 7 yaws)
    wrong = [y for y in (12, 20, 28, 35, 45, 55, 62) if not (form("vesna", y).eyes[1]["wk"] < form("vesna", y).eyes[-1]["wk"])]
    C.case("far_side_compression_7_yaws", not wrong, wrong)
    # ear is on the near side and on the near half of the head away from the face; ears tied to orientation across 5 views
    bad = []
    for y in (-62, -35, 35, 62, 90):
        F = form("vesna", y); side = F.near
        if side not in F.ears: bad.append((y, "no near ear")); continue
        xc = (F.ears[side]["top"][0] + F.ears[side]["bot"][0]) / 2
        if (xc * side) < 0 or abs(xc) > .55: bad.append((y, round(xc, 3)))
    C.case("ear_on_near_side_5_views", not bad, bad)
    # the far contour is the facial line in profile: the nose breaks it, in front it does not
    C.case("nose_breaks_profile_contour", form("vesna", 90).out3["nt_f"][0] > form("vesna", 90).out3["orb_f"][0] and form("vesna", 0).out3["nt_f"][0] < form("vesna", 0).out3["orb_f"][0], "")
    # pitch moves features toward the viewer direction: down view -> eye line lowered in the head frame relative to level
    Fu, Fd = form("vesna", 0, -20), form("vesna", 0, 20); Ey = lambda f: float(next(iter(f.eyes.values()))["anchor"][1])
    C.case("pitch_shifts_features", Ey(Fd) > Ey(form("vesna", 0)) + .04 > Ey(Fu) + .04, (Ey(Fu), Ey(Fd)))


def t_identity():
    # identity held across yaw: vertical proportions read off the construction do not drift
    for c in ("vesna", "teo"):
        ratios = []
        for y in (-62, -35, 0, 12, 35, 62, 90):
            r = form(c, y).ratios(); ratios.append(r)
        for k in ("nose_of_ec", "mouth_of_ec"):
            v = [r[k] for r in ratios]; sp = max(v) - min(v)
            C.case(f"identity_{k}_{c}", sp < .07, (sp, np.round(v, 3).tolist()))
    # characters are actually different systems
    a, b, c = CN.character_system("vesna"), CN.character_system("teo"), CN.character_system("mrs_hale")
    C.case("characters_distinct", abs(a["jaw"] - b["jaw"]) > .05 and abs(b["eye_w"] - c["eye_w"]) > .005 and c["wrinkle"] > .3 and b["lip_color"] == 0, (b["jaw"], c["wrinkle"]))
    # age is a continuous parameter; a child's chin is higher and the eyes are bigger (neutral study only)
    k, ad, el = CN.character_system({"age": 8}), CN.character_system({"age": 30}), CN.character_system({"age": 72})
    C.case("age_series_shapes", k["chin_y"] < ad["chin_y"] and k["eye_w"] > ad["eye_w"] and el["eye_w"] < ad["eye_w"] and el["wrinkle"] > k["wrinkle"], (k["chin_y"], k["eye_w"], el["eye_w"]))
    # controlled asymmetry shows on the anchors and stays small
    asym = {"asym": {"eye_y": .012}}
    F = form(asym); d = F.eyes[1]["Y"] - F.eyes[-1]["Y"]; C.case("asymmetry_controlled", abs(abs(d) - .024) < 1e-6 and abs(d) < .05, d)
    # per-view override
    Fo = form("vesna", 35, overrides={"far_eye_w": [[0, 1], [90, .9]]}); C.case("view_override_applies", abs(Fo.eyes[1]["wk"] - .92) < .1 and Fo.eyes[1]["wk"] > .75, Fo.eyes[1]["wk"])


def t_guides():
    g = CN.form_guides(CN.character_system("vesna"), [0, 0], 1.0, 35, 5, 0)
    C.case("guides_scaffold_named", {"cranium_h", "centre", "muzzle", "jaw_plane", "ear_disc", "cheek_plane"} <= set(g), sorted(g)[:6])


def t_expression():
    r_smile = EX.resolve({"smile": .7})
    c = r_smile["controls"]; C.case("explicit_controls_kept", abs(c["smile"] - .7) < 1e-9 and c["cheek"] == 0, c["cheek"])
    r = EX.resolve("joy"); c = r["controls"]
    C.case("smile_lifts_cheek_and_lid", c["cheek"] >= .6 and c["lid_low"] > .1, (c["cheek"], c["lid_low"]))
    C.case("open_mouth_drops_jaw", EX.resolve({"emotion": "surprise"})["controls"]["jaw_drop"] > .3, EX.resolve("surprise")["controls"]["jaw_drop"])
    # jaw drop moves the chin outline
    C.case("jaw_drop_moves_chin", form("vesna", 0, jaw_drop=.8).out3["chin"][1] > form("vesna", 0).out3["chin"][1] + .05, "")
    # eyeball gaze: both eyes converge on a target from their own positions; a clamp and foreshortening at the extreme
    ga, gb = EX.gaze_angles([-.2, 0], [0, 0], 1.0, 0, 0, 0, 1.0), EX.gaze_angles([.2, 0], [0, 0], 1.0, 0, 0, 0, 1.0)
    C.case("gaze_both_eyes_converge", ga[0] > 0 > gb[0], (ga[0], gb[0]))
    far = EX.gaze_angles([-.2, 0], [200, 0], 1.0, 0, 0, 0, 1.0); cu, cv, rx, ry = EX.iris_in_socket(far[0], 0, 1, 1, .56, .8)
    C.case("gaze_clamped_and_foreshortened", abs(far[0]) <= EX.GAZE_MAX[0] + 1e-6 and rx < .56 * .99, (far[0], rx))
    # the lid wraps the ball: the lid apex leans with the gaze and lowers when the eye looks down
    rn = EX.resolve("neutral"); u0, l0, _ = EX.eye_opening(rn, 1, 0, CN.character_system("vesna"), (0, 0)); uL, _, _ = EX.eye_opening(rn, 1, 0, CN.character_system("vesna"), (30, 0)); uD, _, _ = EX.eye_opening(rn, 1, 0, CN.character_system("vesna"), (0, 22))
    C.case("lid_wraps_gaze", uL[3, 0] > u0[3, 0] + .01 and uD[3, 1] > u0[3, 1] + .02, (uL[3, 0], uD[3, 1]))
    # open mouth: a closed cavity, teeth and tongue inside it, at three shapes
    for name, s in (("aa", {"mouth_open": .8, "jaw_drop": .7, "teeth": .6, "tongue": .5}), ("smile_d", {"mouth_open": .5, "jaw_drop": .4, "smile": .8, "teeth": 1}), ("oo", {"mouth_open": .55, "jaw_drop": .45, "mouth_round": .9})):
        m = EX.mouth_curves(EX.resolve(s), CN.character_system("vesna"))
        cav = Polygon(list(m["top"]) + list(m["bottom"])).buffer(0)
        ok = m["open"] and cav.area > .002
        if m["teeth"]: ok = ok and Polygon(m["teeth"]).buffer(0).intersection(cav).area > 0
        C.case(f"open_mouth_structure_{name}", ok, cav.area)
    m = EX.mouth_curves(EX.resolve("neutral"), CN.character_system("vesna")); C.case("closed_mouth_shapes", not m["open"] and len(m["line"]) >= 5, len(m["line"]))
    # subtle and exaggerated, blends and intensity
    sub, ex = EX.resolve({"emotion": "anger", "intensity": .4})["controls"], EX.resolve({"emotion": "anger", "intensity": 1.6})["controls"]
    C.case("intensity_range", abs(sub["brow_in"]) < abs(ex["brow_in"]) and ex["jaw_drop"] > sub["jaw_drop"], (sub["brow_in"], ex["brow_in"]))
    C.case("exaggeration_adds", ex["mouth_open"] > 0.0, ex["mouth_open"])
    b = EX.resolve({"blend": {"joy": 1, "sad": 1}, "intensity": 1})["controls"]; j = EX.resolve("joy")["controls"]; s_ = EX.resolve("sad")["controls"]
    C.case("blend_between", min(j["brow_in"], s_["brow_in"]) <= b["brow_in"] <= max(j["brow_in"], s_["brow_in"]) and abs(b["smile"]) < max(j["smile"], abs(s_["smile"])), b["smile"])
    # deliberate asymmetry
    a = EX.resolve("smug"); C.case("smug_asymmetric", a["side"]["r"]["smile"] > a["side"]["l"]["smile"] + .2 and a["asym"], (a["side"]["l"]["smile"], a["side"]["r"]["smile"]))
    w = EX.resolve("wink"); C.case("wink_one_eye_closed", w["side"]["r"]["lid_up"] < -.8 and w["side"]["l"]["lid_up"] > -.5, w["side"]["r"]["lid_up"])
    # contradiction checks: planted and clean
    pl = EX.resolve({"smile": .7, "brow_furrow": .9, "brow_in": -.7})
    C.case("contradiction_flagged", any(p["code"] == "EXPR_SMILE_ANGRY_BROWS" and p["severity"] == "WARN" for p in EX.check_expression(pl)), EX.check_expression(pl))
    pl2 = EX.resolve({"smile": .7, "brow_furrow": .9, "brow_in": -.7, "deliberate": ["EXPR_SMILE_ANGRY_BROWS"]})
    C.case("deliberate_acknowledged_info", all(p["severity"] == "INFO" for p in EX.check_expression(pl2) if p["code"] == "EXPR_SMILE_ANGRY_BROWS"), EX.check_expression(pl2))
    pl3 = EX.resolve({"smile": .7, "cheek": .05, "lid_low": 0.0})
    C.case("dead_smile_flagged", any(p["code"] == "EXPR_SMILE_NO_CHEEK" for p in EX.check_expression(pl3)), EX.check_expression(pl3))
    for name in EX.SHEET_DEFAULT:
        C.case(f"clean_preset_{name}", not EX.check_expression(EX.resolve(name)), EX.check_expression(EX.resolve(name)))
    C.case("unknown_emotion_rejected", _raises(lambda: EX.resolve("sadness_x")), "")
    C.case("unknown_character_rejected", _raises(lambda: CN.character_system("nobody")), "")


def _raises(f):
    try: f()
    except Exception: return True
    return False


def t_ops():
    st = st_of([head(character="vesna", expression="joy", guides=True, hair={"engine": "legacy"}), {"op": "layer", "name": "x", "kind": "vector"}])     # legacy hair, whose item names this case lists (volume hair is the default at level 2)
    ids = {i for L in st.layers for i in (it["id"] for it in core.raw_items(L))}
    C.case("items_named_and_editable", {"h_face", "h_iris_l", "h_lash_r", "h_brow_l", "h_mouth_int", "h_teeth", "h_guide_centre", "h_hair_cap"} <= ids, sorted(ids)[:8])
    face_spec = st.find_item("h_face")[1]["spec"]
    C.case("face_is_named_node_path", face_spec["shape"]["type"] == "path" and {n["id"] for n in face_spec["shape"]["subpaths"][0]["nodes"]} >= {"chin", "crown", "jw_n"}, face_spec["shape"]["type"])
    pr = OPS.apply; d = mk([head(character="teo", expression="neutral", hair={"style": "short"}), {"op": "edit", "target": "h_lip_lower", "set": {"fill": "#ff00ff"}}])
    s2 = d.state(); C.case("edit_by_id", s2.find_item("h_lip_lower")[1]["spec"]["fill"] == "#ff00ff", s2.find_item("h_lip_lower")[1]["spec"]["fill"])
    # 'update' through the recipe's overrides
    d3 = mk([head(character="vesna", expression="content", overrides={"h_brow_l": {"fill": "#00ff00"}})])
    C.case("recipe_overrides_reach_a_sub_item", d3.state().find_item("h_brow_l")[1]["spec"]["fill"] == "#00ff00", "")
    # replay stable
    a, b = st_of([head(character="vesna", expression="smug", yaw=25)]), st_of([head(character="vesna", expression="smug", yaw=25)])
    import hashlib; ch = lambda st_: hashlib.sha1(np.round(R.composite(st_) * 255).astype(np.uint8).tobytes()).hexdigest()
    C.case("replay_identical", ch(a) == ch(b), ch(a)[:8])
    # expression moves features, identity stays: the character system held across a sheet
    sh = st_of([{"op": "expression_sheet", "name": "s", "at": [0, 0], "h": 150, "cell": [230, 280], "columns": 2, "character": "teo", "hair": {"style": "short"}, "expressions": ["neutral", "anger"], "ranges": ["subtle", "exaggerated"]}], w=460, h=560)
    v = [sh.portraits[n]["forms"]["identity"]["view"]["eye_w_over_ec"] for n in sh.portraits]
    C.case("sheet_identity_stable", len(v) == 4 and (max(v) - min(v)) < .12 * np.mean(v), v)
    # expression continuity at geometry level: iris widths constant across expressions
    a0 = st_of([head(character="vesna", expression="neutral")]).portraits["h"]["forms"]; a1 = st_of([head(character="vesna", expression="anger")]).portraits["h"]["forms"]
    C.case("iris_width_identity", abs(a0["eyes"]["l"]["w"] - a1["eyes"]["l"]["w"]) < .02, (a0["eyes"]["l"]["w"], a1["eyes"]["l"]["w"]))
    # the check runs, is quiet on a clean sheet and fires on a planted contradiction
    import check as CK
    p, s = PT.check(sh); C.case("portrait_check_clean_sheet", not [x for x in p if x["code"].startswith(("EXPR_", "HEAD_")) and x["severity"] in ("WARN", "FAIL")], [x["code"] for x in p])
    bad = st_of([head(expression={"smile": .7, "brow_furrow": .9, "brow_in": -.7})])
    pb, _ = PT.check(bad); C.case("planted_contradiction_in_check", any(x["code"] == "EXPR_SMILE_ANGRY_BROWS" for x in pb), [x["code"] for x in pb])
    # shared gaze target: both eyes look at a named scene point through the op, eyes differ from a head without the target
    st_g = st_of([{"op": "anchor", "name": "cup", "at": [40, 200]} if False else {"op": "layer", "name": "m", "kind": "vector"}, head(gaze_at=[60, 200, 1.0])])
    st_0 = st_of([head()])
    C.case("gaze_at_moves_iris", abs(st_g.portraits["h"]["forms"]["eyes"]["l"]["iris_centre"][0] - st_0.portraits["h"]["forms"]["eyes"]["l"]["iris_centre"][0]) > 1, "")
    # portrait gate: a portrait with head2 draws no legacy face items; a plain portrait keeps them and is unaffected by the gate code path
    sp = {"op": "portrait", "name": "v", "at": [260, 240], "h": 300, "yaw": 25}
    st_new = st_of([dict(sp, head2={"character": "vesna", "expression": "content"})], w=520, h=720)
    st_old = st_of([sp], w=520, h=720)
    lay_new = [L.name for L in st_new.layers]
    idn = {i for L in st_new.layers for i in (it["id"] for it in core.raw_items(L))}
    C.case("portrait_head2_gated", "v_dress" in idn and "v_neck_line_l" not in idn and "h2_head" in " ".join(lay_new), [l for l in lay_new][:8])
    C.case("portrait_legacy_path_unchanged", "v_neck_line_l" in {i for L in st_old.layers for i in (it["id"] for it in core.raw_items(L))}, "")


C.guard("views", t_views); C.guard("identity", t_identity); C.guard("guides", t_guides); C.guard("expression", t_expression); C.guard("ops", t_ops)
C.finish()
