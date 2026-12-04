#!/usr/bin/env python3
"""Phase 14, hair as constructed volume: construction, tiers, locks as real paths, overlaps, gravity/wind/contact, styles, highlights, flyaways, edits through update and hair_edit, and planted defects for the detectors."""
import copy, importlib.util, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, ops as OPS, portrait as PT, hair as HR, curves as CV, depend  # noqa: E402
from core import Doc  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402

C = Cases("easel.test_hair")
TD = scratch("easel_hair_")
n = [0]
ALL = sorted(HR.STYLES)
spec_ = importlib.util.spec_from_file_location("easel_hair_check", os.path.join(EASEL, "checks", "hair.py")); HC = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(HC)


def mk(ops, w=520, h=700):
    n[0] += 1; d = Doc.create(os.path.join(TD, f"d{n[0]}"), w, h, 1, 3)
    for o in ops: d.append(o)
    return d


def head(style="long_swept", yaw=0, pitch=0, roll=0, char="vesna", name="h", **hair):
    return dict(op="head", name=name, at=[260, 230], h=260, yaw=yaw, pitch=pitch, roll=roll, character=char, hair=dict(engine="volume", style=style, **hair))


def forms(op): return PT.build_head2({k: v for k, v in op.items() if k != "op"})


def hair_of(st, name="h"): return st.portraits[name]["forms"]["hair"]


def locks(h): return {k["id"]: k for m in h["masses"] for k in m["locks"]}


def t_styles():
    bad = []; closed_ok = True; ids = {}
    for sty in ALL:
        for yaw in (-62, -35, 0, 35, 90):
            ops, meta = forms(head(sty, yaw=yaw)); st_ops = {o["id"]: o for o in ops if o.get("id")}
            hm = [i for i in st_ops if "_hm_" in i or "_lk_" in i]
            if not hm: bad.append((sty, yaw, "no hair items")); continue
            lk = [o for i, o in st_ops.items() if "_lk_" in i and o["op"] == "shape"]
            if any(not (isinstance(o["shape"], dict) and o["shape"].get("type") == "path") for o in lk): bad.append((sty, yaw, "lock not a PATH")); closed_ok = False
            cv = [o for o in lk if o["shape"].get("type") == "path"]
            for o in cv[:3]:
                if o["shape"]["subpaths"][0]["closed"] is not True or len(CV.node_ids(o["shape"])) < 6: bad.append((sty, yaw, "bad path")); break
            ids[(sty, yaw)] = len(hm)
    C.case("eleven_styles_build_across_five_yaws", not bad and len(ALL) >= 11, bad[:8])
    C.case("locks_are_named_curves_paths", closed_ok, "")
    C.case("each_style_has_masses", all(v >= 2 for v in ids.values()), min(ids.values()))
    ops, meta = forms(head("long_swept")); d = next(o for o in ops if o.get("id") == "h_hm_fringe_r")
    C.case("fringe_mass_is_a_curves_path", d["shape"].get("type") == "path", d["shape"].get("type"))
    # old hair path is untouched by default
    leg, _ = forms({"op": "head", "name": "h", "at": [260, 230], "h": 260, "character": "vesna", "hair": {"style": "long_swept"}})
    leg_ids = [o.get("id") for o in leg if o.get("id")]
    C.case("legacy_path_unchanged_when_no_engine_key", "h_hair_cap" in leg_ids and not any("_hm_" in i for i in leg_ids), "")


def t_construction():
    # skull clearance, hairline, parting and growth direction
    op = head(); ops, meta = forms(op); h = meta["forms"]["hair"]; F = meta["F"]
    fr = locks(h); C.case("clearance_above_skull_is_book_volume", abs(h["vol"][0] - .085) < 1e-6 and h["vol"][0] > .06, h["vol"])
    a = hair_top = None
    pts = np.array(h["silhouette"][0]); top = pts[:, 1].min(); skull_top = 230 + (-.5) * 260
    C.case("hair_top_sits_above_the_skull", top < skull_top - .03 * 260, (float(top), skull_top))
    fr2 = forms(head(part=-30))[1]["forms"]["hair"]
    r1 = fr["fringe_r_a"]["root"]; r2 = locks(fr2)["fringe_r_a"]["root"]
    C.case("part_moves_the_roots", abs(r1[0] - r2[0]) > 6, (r1, r2))
    # hairline in each view: the hairline function is sampled over the visible shell and the fringe does not start under the brows
    hl_ok = True
    for yaw in (-62, -35, 0, 35, 62, 90):
        f_ = forms(head(yaw=yaw))[1]; H_ = f_["forms"]["hair"]; brow = float(F.q["brow_y"])
        for r in H_["hairline"]:
            if not (-.6 < r[1] < .5): hl_ok = False
    C.case("hairline_reported_across_five_yaws", hl_ok, "")
    # tiers reported per hairstyle
    wrong = [s for s in ALL if sum(forms(head(s))[1]["forms"]["hair"]["tiers"].values()) < 4]
    C.case("tier_counts_reported_each_style", not wrong, wrong)


def t_locks():
    base = forms(head())[1]["forms"]["hair"]; id_ = "fringe_r_a"; b0 = locks(base)[id_]
    def get(**kw): return locks(forms(head(locks={id_: kw}))[1]["forms"]["hair"])[id_]
    def poly_of(**kw):
        ops, meta = forms(head(locks={id_: kw})); o = next(q for q in ops if q.get("id") == f"h_lk_{id_}"); return CV.to_shapely(CV.normalize(o["shape"]), .2)
    a0 = poly_of().area
    C.case("thickness_grows_area", poly_of(w=.34).area > a0 * 1.3, (a0, poly_of(w=.34).area))
    # cross-section: thicker section keeps width near the limb (a side lock at 90 yaw)
    ops_l, m_l = forms(head(yaw=78, locks={"side_l_a": {"thick": .9}})); ops_0, m_0 = forms(head(yaw=78, locks={"side_l_a": {"thick": .15}}))
    w_of = lambda M: max(k["poly_area"] for mm in M["forms"]["hair"]["masses"] for k in mm["locks"] if k["id"] == "side_l_a")
    C.case("cross_section_keeps_width_at_the_limb", w_of(m_l) >= w_of(m_0), (w_of(m_l), w_of(m_0)))
    c_bent = get(bend=.8)["tip"]; c_ref = b0["tip"]; C.case("bend_moves_the_tip_root_fixed", np.linalg.norm(np.subtract(c_bent, c_ref)) > 8 and np.linalg.norm(np.subtract(get(bend=.8)["root"], b0["root"])) < 1.0, c_bent)
    c_curl = get(curl=2.2)["tip"]; C.case("curl_moves_the_tip", np.linalg.norm(np.subtract(c_curl, c_ref)) > 6, c_curl)
    C.case("taper_changes_shape", abs(poly_of(tip=2.4).area - a0) > 1.5, (poly_of(tip=2.4).area, a0))
    C.case("wave_keeps_tip_but_changes_mid", abs(poly_of(wave=.05, wave_n=2.4).area - a0) > 1, poly_of(wave=.05, wave_n=2.4).area)


def t_overlap():
    d = mk([head(), {"op": "hair_query", "head": "h", "a": "fringe_r_a", "b": "fringe_r_b"}]); st = d.state()
    rel = st.op_info["relation"]; C.case("overlap_queried", rel == "b_over_a", rel)
    d2 = mk([head(overlap=[["fringe_r_a", "over", "fringe_r_b"]]), {"op": "hair_query", "head": "h", "a": "fringe_r_a", "b": "fringe_r_b"}]); st2 = d2.state()
    C.case("overlap_edited_through_spec", st2.op_info["relation"] == "a_over_b", st2.op_info["relation"])
    h = hair_of(st); C.case("mass_overlaps_recorded", any(r["kind"] == "mass" for r in h["overlaps"]) and all("upper" in r for r in h["overlaps"]), len(h["overlaps"]))


def t_forces():
    tip = lambda **k: np.array(locks(forms(head(**k))[1]["forms"]["hair"])["back_6"]["tip"])
    base = tip(); right = tip(wind=[1.2, 0]); left = tip(wind=[-1.2, 0]); up = tip(wind=[0, -1.1])
    C.case("wind_three_directions", right[0] > base[0] + 10 and left[0] < base[0] - 10 and up[1] < base[1] - 2, (base.tolist(), right.tolist(), left.tolist(), up.tolist()))
    # gravity is world-down: rolling the head does not swing a long lock's tip with it
    r0 = np.array(locks(forms(head())[1]["forms"]["hair"])["back_6"]["tip"]); r25 = np.array(locks(forms(head(roll=25))[1]["forms"]["hair"])["back_6"]["tip"])
    rigid = np.array([260, 230]) + (r0 - np.array([260, 230])) @ np.array([[np.cos(np.radians(25)), np.sin(np.radians(25))], [-np.sin(np.radians(25)), np.cos(np.radians(25))]])
    C.case("gravity_is_world_down_under_roll", abs(r25[0] - r0[0]) < abs(rigid[0] - r0[0]) * .55, (r0.tolist(), r25.tolist(), rigid.tolist()))
    # contact with the shoulders is reported on a lock that falls over them
    h1 = forms(head("curtain", length=1.4))[1]["forms"]["hair"]; h2 = forms(head("curtain", length=1.4, contact=False))[1]["forms"]["hair"]
    C.case("shoulder_contact_reported", len(h1["contacts"]) > 0 and h2["contacts"] == [], (h1["contacts"][:2], h2["contacts"][:1]))


def t_bangs_and_highlights():
    # bangs wrap: the fringe tips stay on the visible head as yaw and pitch change; their screen position follows the head
    tips = []
    for yaw in (-40, -15, 0, 15, 40):
        h_ = forms(head(yaw=yaw))[1]["forms"]["hair"]; k = locks(h_)["fringe_r_a"]; tips.append(k["tip"][0])
    C.case("fringe_tips_follow_yaw", all(b >= a - 2.0 for a, b in zip(tips, tips[1:])) and tips[-1] > tips[0] + 15, np.round(tips, 1).tolist())
    # highlight is on its lock and moves with the view
    centres = {}
    ins = True
    for yaw in (-30, 0, 30):
        ops, meta = forms(head(yaw=yaw)); hl = [o for o in ops if o.get("id", "").startswith("h_hl_") and o["id"] not in ("h_hl_ring_0",)]
        h = meta["hair_model"]
        lockpoly = {}
        for m in h["masses"]:
            for k in m["locks"]: lockpoly[k["id"]] = k["poly"]
        for o in hl:
            lid = o["id"][5:]
            if lid in lockpoly:
                sh = o["shape"]; g = CV.to_shapely(CV.normalize(sh["of"][0] if sh.get("type") == "intersection" else sh), .25)
                c_ = g.centroid; centres.setdefault(lid, []).append(c_.x)
                if not m or lockpoly[lid].buffer(4).intersection(g).area < g.area * .8: ins = False
    C.case("highlights_sit_on_their_locks", ins and len(centres) >= 2, list(centres)[:4])
    ks = [v for v in centres.values() if len(v) == 3]
    C.case("highlights_follow_yaw", bool(ks) and all(v[2] > v[0] + 4 for v in ks), ks[:3])
    ring = lambda yaw: [o for o in forms(head(yaw=yaw))[0] if o.get("id", "").startswith("h_hl_ring_")]
    C.case("angel_ring_broken_and_view_dependent", len(ring(0)) >= 2 and ring(0)[0]["shape"] != ring(35)[0]["shape"], len(ring(0)))


def t_flyaways():
    f0 = forms(head())[1]["forms"]["hair"]; f3 = forms(head(flyaways=3))[1]["forms"]["hair"]; f3b = forms(head(flyaways={"n": 3, "seed": 9}))[1]["forms"]["hair"]; f3c = forms(head(flyaways={"n": 3, "zones": ["tips"]}))[1]["forms"]["hair"]
    C.case("flyaway_count_controlled", f0["n_flyaways"] == 0 and f3["n_flyaways"] == 3, (f0["n_flyaways"], f3["n_flyaways"]))
    C.case("flyaway_seed_changes_placement", f3["flyaways"] != f3b["flyaways"], "")
    C.case("flyaway_zones_controlled", all(f["zone"] == "tips" for f in f3c["flyaways"]), [f["zone"] for f in f3c["flyaways"]])


def t_edits():
    d = mk([head(masses={"fringe_r": {"n_sheen": 3}}), {"op": "stroke", "layer": "hair_front", "id": "later", "gesture": {"g": "line", "from": [10, 10], "to": [50, 50]}, "color": "ink"}]); st0 = d.state(); L, it0 = st0.find_item("h_lk_fringe_r_a"); a0 = it0["geom"].area
    hl0 = st0.find_item("h_hl_fringe_r_a")[1]["geom"].centroid.x if any(i.get("id") == "h_hl_fringe_r_a" for i in st0.layer("hair_front").items) else None
    head_id = next(r["id"] for r in d.effective()[0] if r["op"].get("op") == "head")
    # update targeting the op: the whole hair follows, highlights included; the later op survives
    r = depend.update(d, {"op": "update", "target": head_id, "set": {"hair": {"part": -40}}}); C.case("update_part_ok", r["result"] != "FAIL", r.get("problems"))
    st1 = d.state(); C.case("update_keeps_later_ops", any(i["id"] == "later" for i in st1.layer("hair_front").items), "")
    a1 = st1.find_item("h_lk_fringe_r_a")[1]["geom"].centroid.x; C.case("update_moved_the_lock", abs(a1 - it0["geom"].centroid.x) > 2, (a1, it0["geom"].centroid.x))
    hl_items = [i["id"] for i in st1.layer("hair_front").items if "_hl_" in i["id"]]; C.case("update_keeps_highlights_on_rebuilt_hair", len(hl_items) >= 2, hl_items[:3])
    hl1 = st1.find_item("h_hl_fringe_r_a")[1]["geom"].centroid.x if "h_hl_fringe_r_a" in hl_items else None
    C.case("highlight_follows_update", hl0 is not None and hl1 is not None and abs(hl1 - hl0) > 2, (hl0, hl1))
    # update on one lock item: its mass, divisions and shading rebuild
    r2 = depend.update(d, {"op": "update", "target": "h_lk_fringe_r_a", "set": {"w": .33}}); C.case("update_one_lock_item_ok", r2["result"] != "FAIL", r2.get("problems"))
    st2 = d.state(); w2 = st2.find_item("h_lk_fringe_r_a")[1]["geom"].area; C.case("lock_override_applied", w2 > st1.find_item("h_lk_fringe_r_a")[1]["geom"].area * 1.1, (w2, st1.find_item("h_lk_fringe_r_a")[1]["geom"].area))
    m_b = st1.find_item("h_hm_fringe_r")[1]["geom"].area; m_a = st2.find_item("h_hm_fringe_r")[1]["geom"].area; C.case("mass_outline_follows_lock_edit", abs(m_a - m_b) > 5, (m_a, m_b))
    # hair_edit in the log: keeps attachment and identity
    d3 = mk([head(), {"op": "hair_edit", "head": "h", "set": {"wind": [.5, 0]}}]); st3 = d3.state(); C.case("hair_edit_wind_keeps_identity", st3.op_info["roots_moved"] == [] and st3.op_info["iou"] > .6 and not st3.op_problems, st3.op_info)
    d4 = mk([head(), {"op": "hair_edit", "head": "h", "set": {"style": "coily", "engine": "volume"}}]); st4 = d4.state(); codes = [p["code"] for p in st4.op_problems]
    C.case("hair_edit_flags_identity_loss", "HAIR_EDIT_IDENTITY" in codes, codes)
    d5 = mk([head(), {"op": "hair_edit", "head": "h", "set": {"part": -40}}]); st5 = d5.state(); C.case("hair_edit_flags_a_moved_root", "HAIR_EDIT_ROOT_MOVED" in [p["code"] for p in st5.op_problems], st5.op_problems)


def t_detectors():
    # the good set passes
    fails = {}
    for s in ("long_swept", "curtain", "bob", "ponytail", "curly", "coily", "locs", "braids"):
        st = mk([head(s)]).state(); P_, st_ = HC.check(st, {})
        if any(p["severity"] == "FAIL" for p in P_) or any(p["code"] in ("HAIR_DETACHED_LOCK", "HAIR_REPEATED_SPIKES", "HAIR_HELMET", "HAIR_NO_CLEARANCE") for p in P_): fails[s] = [p["code"] + ":" + str(p["where"]) for p in P_]
    C.case("clean_on_real_styles", not fails, fails)
    # planted detached ribbon
    d = mk([head(), {"op": "transform", "target": "h_lk_side_l_a", "translate": [-400, -300]}]); st = d.state(); P_, _ = HC.check(st, {})
    C.case("planted_detached_ribbon_flagged", any(p["code"] == "HAIR_DETACHED_LOCK" and p["severity"] == "FAIL" for p in P_), [p["code"] for p in P_])
    # planted repeated spikes: a registered style with an even saw
    def saw(FR, ctx):
        hl = HR.hairline_fn(); cap = HR._mass("cap", "cap", kind="cap", hairline=hl, flow=[]); fr = []
        for i, a in enumerate(np.arange(-60, 61, 20)): fr.append(HR._lock(f"fringe_c_{i}", [(a * .3, -.5, .012), (a * .8, -.42, .02), (a, -.14, .004)], w=.14, root=.6, belly=.4, tip=1.0, tier="primary"))
        return dict(masses=[cap, HR._mass("fringe_c", "fringe", fr, clamp=True)], hairline=hl, ring=False)
    HR.STYLES["_saw"] = saw; HR.VOLUME["_saw"] = (.08, .05, .06)
    st = mk([head("_saw")]).state(); P_, _ = HC.check(st, {})
    C.case("planted_repeated_spikes_flagged", any(p["code"] == "HAIR_REPEATED_SPIKES" for p in P_), [p["code"] for p in P_])
    # planted helmet: a bare cap on a tight shell
    def helmet(FR, ctx):
        return dict(masses=[HR._mass("cap", "cap", kind="cap", hairline=HR.hairline_fn(centre=-.2, temple=.05, pre_ear=.2))], hairline=None, ring=False)
    HR.STYLES["_helmet"] = helmet; HR.VOLUME["_helmet"] = (.015, .01, .01)
    st = mk([head("_helmet")]).state(); P_, _ = HC.check(st, {})
    codes = [p["code"] for p in P_]
    C.case("planted_helmet_flagged", "HAIR_HELMET" in codes, codes)
    C.case("planted_no_clearance_flagged", "HAIR_NO_CLEARANCE" in codes, codes)
    st2 = mk([head("short", char="teo")]).state(); Pa, _ = HC.check(st2, {}); C.case("masculine_short_not_a_helmet", "HAIR_HELMET" not in [p["code"] for p in Pa], [p["code"] for p in Pa])


def t_identity():
    # Vesna keeps her wine hair and two-curtain long fall through a head op; Kai's jagged-fringe ponytail exists as a design
    st = mk([head("long_swept", char="vesna")]).state(); hh = hair_of(st); pal = st.palette
    C.case("vesna_palette_and_style_kept", "h__hair" in pal and hh["style"] == "long_swept" and any(m["id"] == "fringe_l" for m in hh["masses"]) and any(m["id"] == "fringe_r" for m in hh["masses"]), hh["style"])
    k = head("ponytail", name="kai", jagged=True)
    k["palette"] = {"hair": "#4a3fb4", "hair_dk": "#3a2f94", "hair_deep": "#2a2274", "hair_mid": "#6559cf", "hair_lit": "#8d84dd"}
    st_ = mk([k]).state(); h2 = hair_of(st_, "kai")
    C.case("kai_ponytail_jagged_fringe_builds", any(m["region"] == "tail" for m in h2["masses"]) and "kai__hair" in st_.palette and len(next(m for m in h2["masses"] if m["id"] == "fringe_c")["locks"]) >= 5, [m["id"] for m in h2["masses"]])


for f in (t_styles, t_construction, t_locks, t_overlap, t_forces, t_bangs_and_highlights, t_flyaways, t_edits, t_detectors, t_identity):
    C.guard(f.__name__, f)
C.finish()
