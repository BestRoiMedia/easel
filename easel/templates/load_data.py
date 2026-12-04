"""Load the exhaustive book extraction (_research/How-to-draw-books/DATA/*) into these templates, with provenance.
Re-runnable: python templates/load_data.py. Numbers only (the DATA folder stores no book images)."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "..", "_research", "How-to-draw-books", "DATA")
CH = "DATA/characters/SUMMARY.md"


def load(n): return json.load(open(os.path.join(HERE, n)))
def save(n, d): json.dump(d, open(os.path.join(HERE, n), "w"), indent=1)
def data(*p): return json.load(open(os.path.join(DATA, *p)))
def m(v, sd, n, cite, **kw): return dict({"value": v, "spread": sd, "n": n, "source": "measured", "cites": [cite]}, **kw)
def e(v, cite, sd=None, **kw): return dict({"value": v, "spread": sd, "n": 0, "source": "estimated", "cites": [cite]}, **kw)
def frac(d): return {"mean": d["mean"], "sd": d["sd"], "n": d["n"], "min": d.get("min"), "max": d.get("max"), "provenance": f"measured(n={d['n']}) DATA/costumes"}


def heads():
    T = load("head.json"); S = T["styles"]
    A = S["anime_heroine"]
    # measurer spread: two passes over the same heads disagree on the horizontal readings, so these keep the earlier value with a wider spread
    A["eye_w"] = m(0.27, 0.044, 25, f"{CH}: 0.293 (7) and 0.244 (18); same heads read 0.29 and 0.25, not a real change", range=[0.25, 0.29])
    A["eye_gap"] = m(0.95, 0.29, 31, f"{CH}: 0.85 (7) and 0.99 (24); same heads read 0.84 and 1.05", range=[0.85, 1.05])
    A["WH"] = m(0.72, 0.083, 25, f"{CH}: 0.694 (7) and 0.739 (18); about half of the gap is measurer difference", range=[0.70, 0.74])
    # a difference between BOOKS, kept as a range and never averaged away
    A["mouth_in_nose_chin"] = m(0.33, 0.08, 17, f"{CH}: books A/B", by_book={"A/B": {"value": 0.34, "spread": 0.08, "n": 17}, "M2": {"value": 0.224, "spread": 0.055, "n": 5}})
    A.pop("mouth_y", None)
    A["eye_tilt"] = m(7.1, 6.0, 24, CH); A["eye_aspect"] = m(0.68, 0.10, 23, CH)
    A["ear_bot_y"] = m(0.713, 0.042, 19, CH)
    H = S["anime_hero"]
    H.update({"WH": m(0.704, 0.079, 13, CH), "eye_y": m(0.52, 0.072, 6, CH), "eye_tilt": m(5.3, 6.0, 20, CH), "eye_aspect": m(0.65, 0.12, 15, CH),
              "mouth_in_nose_chin": m(0.31, 0.095, 20, CH)}); H.pop("mouth_y", None)
    R = S["realistic"]
    R.update({"nose_y": m(0.69, 0.04, 12, f"{CH}: realistic 0.710 (4), semi_real 0.693 (8)"), "mouth_in_nose_chin": m(0.36, 0.03, 4, CH), "mouth_w": m(0.31, 0.02, 3, CH),
              "eye_y": m(0.503, 0.039, 8, CH), "brow_y": m(0.398, 0.065, 3, CH), "ear_top_y": m(0.479, 0.038, 8, CH), "ear_bot_y": m(0.690, 0.069, 8, CH),
              "eye_tilt": m(2.3, 3.8, 8, CH), "eye_aspect": m(0.45, 0.13, 8, CH)}); R.pop("mouth_y", None)
    C = S["child"]; C.update({"WH": m(0.80, 0.15, 8, CH), "eye_y": m(0.56, 0.065, 10, f"{CH} (crown estimated)"), "eye_aspect": m(1.38, 0.86, 10, CH), "eye_gap": m(1.26, 0.3, 11, CH)})
    B = S["chibi"]; B.update({"WH": m(0.89, 0.16, 4, CH), "eye_y": m(0.57, 0.09, 5, f"{CH} (crown estimated)"), "eye_aspect": m(2.06, 0.72, 5, CH)})
    S["exaggerated"].update({"WH": A["WH"], "mouth_in_nose_chin": A["mouth_in_nose_chin"], "eye_tilt": A["eye_tilt"], "ear_bot_y": A["ear_bot_y"]}); S["exaggerated"].pop("mouth_y", None)
    bs = json.loads(json.dumps(H)); bs.update({"WH": m(0.682, 0.07, 17, CH), "eye_y": m(0.543, 0.035, 14, f"{CH} (crown estimated)"), "eye_tilt": m(2.5, 5.0, 24, CH), "mouth_in_nose_chin": m(0.37, 0.09, 31, CH)})
    S["bishounen"] = bs
    T["far_eye_ratio"] = m(0.69, 0.18, 111, f"{CH}: 3/4 far eye / near eye width")
    T["tilt_table"] = {"looking_down": {"eye_line": m(0.645, 0.07, 65, CH), "eye_to_chin": 0.36}, "level": {"eye_line": m(0.538, None, 208, CH), "eye_to_chin": 0.46},
                       "looking_up": {"eye_line": m(0.417, 0.09, 41, CH), "eye_to_chin": 0.58}, "note": "stored evidence; the 3D head model produces its own shift"}
    T["eye_shape"] = {"anime_f": {"lash_reach": [1.20, 0.10], "upper_lid_peak": 0.23, "lower_lid": -0.38, "iris_w": 0.48, "n": 24, "cites": [CH]}}
    T["status"] = "measured: TEMPLATES/heads.md + DATA/characters (335 heads)"
    ev_r = "realistic W/H 0.643 +- 0.022 (7) = H/W 1.555, 3.9% off phi; an earlier pass of the same heads read 1.597. Inside measurer spread, not a demonstrated fit"
    ev_a = "anime_f W/H 0.739-0.747 (18-22) = H/W about 1.35, 4.5% off sqrt2; an earlier pass read 1.443. Not a demonstrated fit"
    T["ratio_systems"]["golden"]["default"]["head_hw"].update({"supported": "weak", "evidence": ev_r})
    T["ratio_systems"]["silver"]["default"]["head_hw"].update({"supported": "weak", "evidence": ev_a})
    save("head.json", T)


def bodies():
    T = load("body.json"); S = T["styles"]; A = S["anime"]
    A.update({"heads": m(7.54, 0.94, 11, CH), "crotch_frac": m(0.48, 0.05, 19, f"{CH}: leg fraction 0.52"),
              "knee_in_leg": m(0.49, 0.06, 46, f"{CH}: shin/thigh 0.99 +- 0.20 in anime (the template's 1.22x is replaced)"),
              "shoulder_line": m(1.437, 0.173, 54, CH), "shoulder_width": m(1.04, 0.24, 54, CH), "forearm_to_upper_arm": m(0.83, 0.18, 50, f"{CH}: 0.75-0.90"),
              "arm_widths_hu": {"upper_arm": m(0.30, 0.11, 12, CH), "forearm": m(0.29, 0.13, 12, CH)}})
    H = S["anime_hero"]; H.update({"heads": m(7.54, 0.73, 13, CH), "crotch_frac": m(0.49, 0.06, 15, CH), "knee_in_leg": m(0.49, 0.06, 19, CH), "shoulder_line": m(1.40, 0.17, 27, CH), "shoulder_width": m(1.42, 0.40, 27, CH), "forearm_to_upper_arm": m(0.83, 0.18, 19, CH)})
    R = S["realistic"]; R.update({"heads": m(8.0, 1.04, 14, f"{CH}: real is a RANGE 7.29 +- 1.04; 8.0 is the canon hero", allowed=[6.5, 9.0]), "crotch_frac": m(0.49, 0.04, 25, CH), "shoulder_line": m(1.45, 0.2, 25, CH), "shoulder_width": m(1.35, 0.24, 25, CH), "knee_in_leg": m(0.48, 0.05, 25, CH)})
    C = S["chibi"]; C.update({"heads": m(2.48, 0.73, 17, CH), "crotch_frac": m(0.65, 0.05, 6, CH), "shoulder_line": m(1.12, 0.1, 16, CH), "shoulder_width": m(0.57, 0.15, 16, CH)})
    T["balance_data"] = m(0.36, 0.54, 251, f"{CH}: standing centre-of-mass margin inside the support (H)")
    T["status"] = "measured: TEMPLATES/bodies.md + DATA/characters (291 bodies)"
    # hands stay book/estimated: the larger sample is one book's open hands and grips.json has n=11
    T["hand_range"] = {"palm_L": m(0.53, 0.10, 20, CH), "finger_over_palm": m(1.04, 0.39, 20, CH), "note": "stylised range; template values kept (nearly all open hands, one book)"}
    save("body.json", T)
    H_ = load("hand.json"); gr = data("weapons", "grips.json")
    H_["data"]["measured_range"] = T["hand_range"]
    H_["grips"] = {"source": "estimated", "n": len(gr["grips"]), "note": "DATA/weapons/grips.json is sparse (reverse dagger n=2, two-hand overhand staff n=2, low confidence): examples, not statistics", "recipes": gr.get("recipes_note")}
    save("hand.json", H_)
    F_ = load("foot.json"); F_["data"]["box"].update({"ankle_h": 0.26, "heel_back": 0.15, "toe_block": 0.24})
    F_["data"]["instep"] = {"at": 0.51, "h": 0.19}; F_["data"]["measured_side_barefoot"] = {"n": 20, "cites": [CH], "ankle_along": 0.15, "ankle_up": 0.26, "ball_along": 0.76, "toes": 0.24}
    save("foot.json", F_)


def poses():
    P = data("characters", "poses.json")["records"]; out = []
    for r in P:
        mt = r["meta"]
        if mt.get("flawed_example") or mt.get("coarse") or mt.get("partial") or mt.get("chin_est") or mt.get("foreshortened"): continue
        if abs(mt.get("tilt") or 0) > 12 or len(r["doll"]["angles"]) < 12: continue
        out.append({"id": r["id"], "label": r["pose"], "kind": r["pose"].split(":")[0].strip(), "style": mt.get("style"), "gender": mt.get("gender"), "view": mt.get("view"), "turn": mt.get("turn"),
                    "heads": round(r["doll"]["heads"], 2), "mirror": r["doll"].get("mirror", False), "world": {k: round(v, 1) for k, v in r["world_angles"].items()},
                    "com_inside_support": (r.get("balance") or {}).get("com_inside_support"), "cites": [f"DATA/characters/poses.json {mt.get('book')} p{mt.get('page')}"]})
    save("poses.json", {"id": "poses", "kind": "poses", "source_spec": "DATA/characters/poses.json", "note": f"{len(out)} of {len(P)} poses with confident joints (no flawed examples, coarse/partial marks, estimated chins, foreshortened or tilted-camera figures). Dynamic poses are few. Angles are WORLD degrees; near = image-left unless mirror.", "data": {"poses": out}})
    return len(out)


def garments():
    T = load("garments.json"); G = T["data"]; D = data("costumes", "garments.json"); L = D["pooled_landmarks"]; R = D["relations"]
    G["top"]["hem_H_frac"] = frac(L["top_hem"]["frac_H"]); G["skirt"]["hem_H_frac"] = frac(L["skirt_hem"]["frac_H"])
    G["canonical_unit"] = "fractions of total height (the book's figures are 5.83 +- 0.36 heads, so head units do not transfer)"
    G["relations"] = {"cardigan_hem": "cuff height", "coat_hem": "cuff + 0.04 H", "top_hem_width_hu": R["top_hem_width_front_hu"], "cites": ["DATA/costumes/SUMMARY.md"]}
    G["skirt"]["vp_above_waist_widths"] = {"value": 1.375, "provenance": "measured-weak(n=1) DATA/costumes p45"}
    save("garments.json", T)
    F = load("folds.json"); D = data("costumes", "folds.json")
    F["data"]["fold_count_by_theta"] = {"130-160": frac(D["fold_lines_by_theta_band"]["130-160"]), "100-130": frac(D["fold_lines_by_theta_band"]["100-130"]), "<100": frac(D["fold_lines_by_theta_band"]["<100"]), "max": 4}
    F["data"]["pull_off_axis_deg"] = frac(D["pull_angle_vs_limb_axis_deg"])
    F["data"]["pleats"] = {"open_face": {"value": 0.37, "n": 1, "provenance": "measured-weak(n=1); book rule 1/3"}, "fan_deg": frac(D["pleats"]["fan_spread_deg"])}
    save("folds.json", F)


GROUPS = {"sword": "ancient_swords_7_16", "sword/fantasy": "fantasy_blades_125_134", "dagger": "ancient_knives_17_19", "dagger/modern": "modern_knives_49_52",
          "spear": "ancient_polearms_20_22", "spear/fantasy": "fantasy_axes_polearms_135_138", "axe": "ancient_axes_maces_23_27", "axe/fantasy": "fantasy_axes_polearms_135_138", "staff/magic": "magic_staves_140_143"}


def props():
    T = load("props.json"); W = data("weapons", "weapon_parts.json")["aggregates_by_group"]; dist = {}
    for g, a in W.items():
        dist[g] = {"n_items": a["n_items"], "n_parsed": a.get("n_parsed")}
        for k, v in a.items():
            if isinstance(v, dict) and "median" in v: dist[g][k] = {x: v[x] for x in ("n", "mean", "sd", "median", "p10", "p90")}
    T["data"]["distributions"] = dist; T["data"]["type_groups"] = GROUPS
    T["data"]["distribution_note"] = "352 weapons profiled automatically (DATA/weapons/weapon_parts.json); medians feed construct_prop, p10-p90 is the allowed band"
    T["data"]["grips_source"] = "estimated (n=11, see hand.json)"
    save("props.json", T)


def drills():
    E = data("speed", "exercises.json")
    save("drills.json", {"id": "drills", "kind": "drills", "source_spec": "DATA/speed/exercises.json (Speed 1913, own words)", "data": {"conventions": E["conventions"], "exercises": E["exercises"]}})
    return len(E["exercises"])


if __name__ == "__main__":
    heads(); bodies(); n = poses(); garments(); props(); d = drills()
    print(json.dumps({"poses": n, "drills": d}))
