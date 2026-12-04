"""measure.py selftest: synthetic drawings with KNOWN geometry; measured values must match ground truth, planted wrong
marks must FAIL. No network, no source illustrations; everything is drawn here and written to a temp folder."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import measure as M

# ---------------------------------------------------------------- the procedural head (unit head: crown (0,0), chin (0,1))
EYE_TILT = 0.02
GT = {
    "crown": (0, 0), "chin": (0, 1), "head_l": (-0.36, 0.42), "head_r": (0.36, 0.42),
    "eye_l_out": (-0.27, 0.55 - EYE_TILT), "eye_l_in": (-0.09, 0.55), "eye_r_in": (0.09, 0.55), "eye_r_out": (0.27, 0.55 - EYE_TILT),
    "brow_l": (-0.19, 0.46), "brow_r": (0.19, 0.46), "nose": (0, 0.72), "mouth_l": (-0.09, 0.83), "mouth_r": (0.09, 0.83),
    "mouth_c": (0, 0.83),
}
TRUE = {"eye_line": 0.55 - EYE_TILT / 2, "eye_width": math.hypot(0.18, EYE_TILT), "eye_gap": 0.18, "head_width": 0.72,
        "nose_line": 0.72, "mouth_line": 0.83, "mouth_width": 0.18, "brow_line": 0.46,
        "eye_l_tilt_deg": math.degrees(math.atan2(EYE_TILT, 0.18)), "eye_r_tilt_deg": math.degrees(math.atan2(EYE_TILT, 0.18)),
        "eye_gap_in_eye_widths": 0.18 / math.hypot(0.18, EYE_TILT), "nose_between_brow_chin": (0.72 - 0.46) / (1 - 0.46)}


def xf(p, c, hh, rot):
    t = math.radians(rot); x, y = p[0] * hh, (p[1] - 0.5) * hh
    return (c[0] + x * math.cos(t) - y * math.sin(t), c[1] + x * math.sin(t) + y * math.cos(t))


def head_points(c=(320, 300), hh=340, rot=0.0):
    return {k: xf(v, c, hh, rot) for k, v in GT.items()}


def draw_head(path, c=(320, 300), hh=340, rot=0.0, size=(640, 600), thick=3):
    img = np.full((size[1], size[0], 3), 245, np.uint8)
    S = 16

    def poly(pts, closed=False, t=thick, fill=False):
        P = np.array([[round(x * S), round(y * S)] for x, y in (xf(p, c, hh, rot) for p in pts)], np.int32)
        if fill:
            cv2.fillPoly(img, [P], (25, 20, 40), cv2.LINE_AA, shift=4)
        else:
            cv2.polylines(img, [P], closed, (25, 20, 40), t, cv2.LINE_AA, shift=4)
    a = np.linspace(math.pi, 2 * math.pi, 120)                     # skull (upper half ellipse)
    up = [(0.36 * math.cos(t), 0.42 + 0.42 * math.sin(t)) for t in a]
    a2 = np.linspace(0, math.pi, 120)                              # jaw (lower half, taller)
    lo = [(0.36 * math.cos(t), 0.42 + 0.58 * math.sin(t)) for t in a2]
    poly(up + lo, closed=True)
    for s in (-1, 1):                                              # almond eyes, corners exact
        inn, out = np.array(GT[f"eye_{'l' if s < 0 else 'r'}_in"]), np.array(GT[f"eye_{'l' if s < 0 else 'r'}_out"])
        ts = np.linspace(0, 1, 40)
        top = [tuple(inn + (out - inn) * t + np.array([0, -0.05 * math.sin(math.pi * t)])) for t in ts]
        bot = [tuple(inn + (out - inn) * t + np.array([0, 0.035 * math.sin(math.pi * t)])) for t in ts]
        poly(top + bot[::-1], closed=True, t=2)
        m = (inn + out) / 2
        poly([(m[0] + 0.028 * math.cos(t), m[1] + 0.028 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 30)], fill=True)
        poly([(s * 0.1, 0.465), (s * 0.19, 0.455), (s * 0.28, 0.465)])
    poly([(-0.015, 0.68), (0.0, 0.72), (0.02, 0.715)], t=2)        # nose tick, tip at (0, .72)
    poly([GT["mouth_l"], GT["mouth_c"], GT["mouth_r"]], t=2)
    cv2.imwrite(str(path), img)
    return path


def noisy(pts, amp, seed):
    rng = np.random.default_rng(seed)
    return {k: (v[0] + rng.uniform(-amp, amp), v[1] + rng.uniform(-amp, amp)) for k, v in pts.items()}


def marks_doc(pts, schema="head", style=None, path="synthetic"):
    return {"kind": "measure_marks", "version": 1, "schema": schema, "source": {"path": path},
            "points": {k: [float(v[0]), float(v[1])] for k, v in pts.items()}, "meta": {"style": style}}


def run_cli(*args, timeout=180):
    r = subprocess.run([sys.executable, str(Path(M.__file__)), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    try:
        return r.returncode, json.loads(r.stdout)
    except Exception:
        return r.returncode, {"raw": r.stdout[-400:], "err": r.stderr[-400:]}


# ---------------------------------------------------------------- cases
def case_lines(tmp):
    img = np.full((400, 600, 3), 255, np.uint8)
    gt = [((50, 100), (550, 100), 3), ((300, 30), (300, 370), 3), ((60, 350), (400, 150), 3), ((80, 380), (560, 278), 1)]
    for p1, p2, t in gt:
        cv2.line(img, (p1[0] * 16, p1[1] * 16), (p2[0] * 16, p2[1] * 16), (0, 0, 0), t, cv2.LINE_AA, shift=4)
    p = tmp / "lines.png"; cv2.imwrite(str(p), img)
    code, v = run_cli("lines", p, "--ref-box", "0,0,600,400", "--out", tmp / "lines_ov.png")
    assert code == 0, v
    errs = []
    for p1, p2, _ in gt:
        ang = M.screen_angle(p1, p2); mid = np.add(p1, p2) / 2
        best = min(v["lines"], key=lambda l: abs(l["angle_deg"] - ang) + 0.05 * np.linalg.norm(np.add(l["p1"], l["p2"]) / 2 - mid))
        e_ang = abs(best["angle_deg"] - ang)
        e_end = max(min(np.linalg.norm(np.subtract(best["p1"], q)), np.linalg.norm(np.subtract(best["p2"], q))) for q in (p1, p2))
        errs.append((round(e_ang, 3), round(e_end, 2)))
        assert e_ang < 0.5 and e_end < 2.5, (p1, p2, best)
    h = [l for l in v["lines"] if l["orient"] == "h"][0]
    assert abs(h["y_norm"] - 0.25) < 0.005, h
    assert len(v["lines"]) == 4, f"expected 4 merged lines, got {len(v['lines'])}"
    return f"4 lines, max angle err {max(e[0] for e in errs)} deg, max end err {max(e[1] for e in errs)} px, y_norm {h['y_norm']}"


def case_ratios_truth(tmp):
    R = M.compute_ratios(marks_doc(head_points(rot=0)))
    for k, t in TRUE.items():
        assert abs(R["values"][k] - t) < 1e-6, (k, R["values"][k], t)
    return f"{len(TRUE)} analytic ratios exact (eye_line {R['values']['eye_line']:.4f}, tilt {R['values']['eye_l_tilt_deg']:.2f} deg)"


def case_tilt_invariance(tmp):
    base = M.compute_ratios(marks_doc(head_points(rot=0)))["values"]
    for rot, hh in ((17, 410), (-8, 150), (90, 300)):
        v = M.compute_ratios(marks_doc(head_points(c=(500, 500), hh=hh, rot=rot)))["values"]
        for k in base:
            assert abs(v[k] - base[k]) < 1e-6, (rot, k, v[k], base[k])
    return "rot 17/-8/90 deg and scale 0.44-1.2x give identical ratios"


def case_snap_rotated(tmp):
    rot, hh, c = 17.0, 340, (320, 300)
    img = draw_head(tmp / "head_rot.png", c, hh, rot)
    gt = head_points(c, hh, rot)
    pts = noisy(gt, 3.0, 1)
    modes = {k: "corner" if k.startswith(("eye_", "mouth_l", "mouth_r")) else "ink" for k in pts}
    arg = {k: [v[0], v[1], modes[k]] for k, v in pts.items()}
    code, v = run_cli("mark", img, "--schema", "head", "--snap", 6, "--points", json.dumps(arg), "--out", tmp / "rot.json",
                      "--overlay", tmp / "rot_marks.png")
    assert code == 0, v
    snapped = v["points"]
    perr = {k: float(np.hypot(snapped[k][0] - gt[k][0], snapped[k][1] - gt[k][1])) for k in gt}
    raw_err = {k: float(np.hypot(pts[k][0] - gt[k][0], pts[k][1] - gt[k][1])) for k in gt}
    code, r = run_cli("ratios", tmp / "rot.json")
    assert code == 0, r
    worst = {}
    for k, t in TRUE.items():
        got = r["measurements"][k]["value"]
        tol = 1.5 if k.endswith("_deg") else 0.015
        worst[k] = round(abs(got - t), 4)
        assert abs(got - t) < tol, (k, got, t, perr)
    assert abs(r["axis"]["tilt_deg"] + rot) < 1.0 or abs(r["axis"]["tilt_deg"] - rot) < 1.0, r["axis"]
    return (f"rot {rot} deg drawing, marks +-3 px: snap mean err {np.mean(list(perr.values())):.2f} px (raw {np.mean(list(raw_err.values())):.2f}); "
            f"worst ratio err {max(v for k, v in worst.items() if not k.endswith('_deg')):.4f}, tilt err {max(worst['eye_l_tilt_deg'], worst['eye_r_tilt_deg']):.2f} deg")


def case_snap_extreme(tmp):
    img = tmp / "head_rot.png"
    rgb, _ = M.load_image(img)
    gt = head_points((320, 300), 340, 17.0)
    # a mark 4.5 px off the skull line (along its normal) snaps back onto the stroke centre
    t = math.radians(17.0); nrm = np.array([math.cos(t), math.sin(t)])      # skull normal at head_l
    start = np.array(gt["head_l"]) - 4.5 * nrm
    p, info = M.snap_point(rgb, start, 8, "ink")
    assert info["found"] and np.hypot(p[0] - gt["head_l"][0], p[1] - gt["head_l"][1]) < 1.5, (p, gt["head_l"])
    p2, info2 = M.snap_point(rgb, (5, 5), 4, "ink")
    assert not info2["found"] and p2 == [5.0, 5.0]
    return "ink snap lands on the stroke centre (<1.5 px); empty window keeps the raw mark (SNAP_NONE)"


def case_compare(tmp):
    tmpl = tmp / "template.json"
    tmpl.write_text(json.dumps(marks_doc(head_points(rot=0))))
    T = M.load_marks(tmpl)
    good = marks_doc(noisy(head_points((400, 380), 260, -12), 2.0, 5))
    v = M.compare_marks(good, T, tol=0.04)
    assert v["result"] == "PASS", v
    bad_pts = head_points((400, 380), 260, -12)
    bad_pts["eye_r_out"] = (bad_pts["eye_r_out"][0] + 0.02 * 260, bad_pts["eye_r_out"][1] + 0.1 * 260)
    vb = M.compare_marks(marks_doc(noisy(bad_pts, 2.0, 6)), T, tol=0.04)
    fails = [p["where"] for p in vb["problems"] if p["severity"] == "FAIL"]
    assert vb["result"] == "FAIL" and fails == ["eye_r_out"], vb["problems"]
    sw = head_points((400, 380), 260, -12)
    sw2 = {(k.replace("_l_", "_X_").replace("_r_", "_l_").replace("_X_", "_r_") if k.startswith("eye_") else k): v for k, v in sw.items()}
    vs = M.compare_marks(marks_doc(sw2), T, tol=0.04)
    assert vs["result"] == "FAIL" and any("swapped" in p["fix"] for p in vs["problems"]), vs["problems"]
    # CLI path + exit code 1
    bp = tmp / "bad.json"; bp.write_text(json.dumps(marks_doc(noisy(bad_pts, 2.0, 6))))
    code, cv = run_cli("compare", bp, "--template", tmpl)
    assert code == 1 and cv["result"] == "FAIL", cv
    return (f"good marks PASS (rms {v['rms']}); planted eye_r_out +0.1 hh FAILs alone ({vb['landmarks']['eye_r_out']['error']} hh, "
            f"fix: {vb['problems'][0]['fix'][:60]}...); l/r swap FAILs with a swap hint; CLI exit 1")


def case_aggregate(tmp):
    d = tmp / "agg"; d.mkdir(exist_ok=True)
    files = []
    for i in range(10):
        pts = noisy(head_points((300 + 7 * i, 300), 250 + 9 * i, -10 + 2.3 * i), 1.5, 100 + i)
        if i == 7:   # planted: eyes marked far too low
            for k in ("eye_l_out", "eye_l_in", "eye_r_in", "eye_r_out"):
                pts[k] = (pts[k][0], pts[k][1] + 0.09 * (250 + 9 * i))
        f = d / f"ex{i:02d}.json"; f.write_text(json.dumps(marks_doc(pts, style="simple" if i < 6 else "anime", path=f"ex{i}")))
        files.append(f)
    code, v = run_cli("aggregate", *files, "--by", "style", "--out", tmp / "agg_out", "--template-out", tmp / "agg_t.json")
    assert code == 0, v
    simple = v["groups"]["head/simple"]["eye_line"]
    assert abs(simple["mean"] - TRUE["eye_line"]) < 0.01 and simple["n"] == 6, simple
    code, v2 = run_cli("aggregate", *files, "--by", "none", "--out", tmp / "agg_all")
    allg = v2["groups"]["head/all"]["eye_line"]
    assert any(o["file"].endswith("ex07.json") for o in allg["outliers"]), allg
    assert any(p["code"] == "OUTLIER" and p["where"].endswith("ex07.json") for p in v2["problems"])
    assert Path(v["plots"][0]).exists() and Path(tmp / "agg_t.json").exists()
    code, v3 = run_cli("aggregate", *files, "--by", "none", "--out", tmp / "agg_custom",
                       "--measure", json.dumps([{"name": "eye_drop_custom", "kind": "vd", "args": ["eye_l_in", "eye_r_in"]}]))
    assert code == 0 and "eye_drop_custom" in v3["groups"]["head/all"], list(v3["groups"]["head/all"])[:5]
    return (f"simple eye_line mean {simple['mean']} (true {TRUE['eye_line']:.3f}, ci95 {simple.get('ci95')}); "
            f"planted ex07 flagged as OUTLIER ({allg['outliers'][0]['value']} vs median {allg['median']}); {len(v['plots'])} dot plots")


def case_grid_mapping(tmp):
    img = np.full((200, 300, 3), 255, np.uint8); img[77, 123] = (0, 0, 255)
    p = tmp / "dot.png"; cv2.imwrite(str(p), img)
    code, v = run_cli("grid", p, "--crop", "100,50,60,60", "--out", tmp / "dot_grid.png", "--zoom", "110,60,30,30:8")
    assert code == 0, v
    m = v["mapping"]; s = m["scale"]
    ox = eval(m["out_x"].replace("src_x", "123.5")); oy = eval(m["out_y"].replace("src_y", "77.5"))
    out = cv2.imread(v["out"])
    px = out[int(oy), int(ox)]
    assert px[2] > 200 and px[0] < 80, (ox, oy, px)
    assert Path(v["zooms"][0]["out"]).exists()
    return f"pixel (123,77) lands at overlay ({ox:.0f},{oy:.0f}) scale {s}; zoom panel written"


def case_repo_guard(tmp):
    img = draw_head(tmp / "outside.png")
    code, v = run_cli("grid", img, "--out", M.REPO / "measure" / "_should_not_exist.png")
    assert code == 2 and v["problems"][0]["code"] == "REPO_COPY", v
    assert not (M.REPO / "measure" / "_should_not_exist.png").exists()
    return "overlay of an outside source into _tools refused (REPO_COPY, exit 2)"


def case_auto(tmp):
    img = draw_head(tmp / "head_up.png", rot=0)
    code, v = run_cli("auto", img, "--schema", "head", "--overlay", tmp / "auto.png")
    assert code == 0, v
    gt = head_points(); P = v["proposals"]; hh = 340
    ec = abs(P["crown"][1] - gt["crown"][1]) / hh; ech = abs(P["chin"][1] - gt["chin"][1]) / hh
    assert ec < 0.03 and ech < 0.03, (P["crown"], P["chin"])
    eye_c = (np.array(gt["eye_l_in"]) + gt["eye_l_out"]) / 2
    ee = float(np.hypot(*(np.array(P.get("eye_l_c", (0, 0))) - eye_c))) / hh
    assert ee < 0.03, P
    return f"heuristic proposals: crown {ec:.3f} hh, chin {ech:.3f} hh, eye_l_c {ee:.3f} hh off"


def case_bad_input(tmp):
    code, v = run_cli("grid", tmp / "nope.png", "--out", tmp / "x.png")
    assert code == 2 and v["problems"][0]["code"] == "BAD_INPUT"
    code, v = run_cli("ratios", tmp / "rot.json", "--ref", "custom", "nope,chin")
    assert code == 2 and v["problems"][0]["code"] == "REF_MISSING", v
    code, v = run_cli("ratios", tmp / "rot.json", "--ref", "custom", "eye_l_in,eye_r_in")
    assert code == 0 and abs(v["measurements"]["eye_width"]["value"] - TRUE["eye_width"] / 0.18) < 0.1, v["measurements"]["eye_width"]
    return "missing file / missing ref -> exit 2; --ref custom a,b works"


def case_body(tmp):
    hu = 100.0
    pts = {"crown": (300, 50), "chin": (300, 50 + hu), "sh_l": (230, 50 + 1.4 * hu), "sh_r": (370, 50 + 1.4 * hu),
           "crotch": (300, 50 + 3.6 * hu), "knee_l": (270, 50 + 5.2 * hu), "knee_r": (330, 50 + 5.2 * hu),
           "ground": (300, 50 + 7 * hu), "hip_l": (240, 50 + 3.2 * hu), "hip_r": (360, 50 + 3.2 * hu)}
    rot = {k: xf(((v[0] - 300) / 700, (v[1] - 50) / 700), (500, 500), 700, 9) for k, v in pts.items()}
    R = M.compute_ratios(marks_doc(rot, "body"))["values"]
    assert abs(R["heads_tall"] - 7) < 1e-6 and abs(R["crotch_line"] - 3.6) < 1e-6 and abs(R["shoulder_width"] - 1.4) < 1e-6, R
    return f"body: heads_tall {R['heads_tall']:.3f}, crotch {R['crotch_line']:.2f} hu, shoulders {R['shoulder_width']:.2f} hu (tilted 9 deg)"


def case_vs_phi(tmp):
    """aggregate --vs: precise data at phi fits; data near phi but too spread is inconclusive (never a fit)"""
    vals = {"tight_aspect": [1.61, 1.62, 1.615, 1.625, 1.618, 1.612], "wide_aspect": [1.2, 2.1, 1.5, 1.9, 1.3, 2.0],
            "silver_of_x": [1.41, 1.42, 1.415, 1.413], "angle_tilt_deg": [1.618] * 4}
    r = M.vs_targets(vals, "phi,silver")
    assert r["ratios"]["tight_aspect"]["ratio"]["phi"]["fits"], r["ratios"]["tight_aspect"]
    assert not r["ratios"]["wide_aspect"]["ratio"]["phi"]["fits"] and r["ratios"]["wide_aspect"]["ratio"]["phi"]["inconclusive"]
    assert r["ratios"]["silver_of_x"]["ratio"]["silver"]["fits"] and not r["ratios"]["silver_of_x"]["ratio"]["phi"]["fits"]
    assert "angle_tilt_deg" not in r["ratios"]
    try:
        M.vs_targets(vals, "bronze"); raise AssertionError("bad target accepted")
    except M.BadInput:
        pass
    return r["fits"]


CASES = [case_lines, case_ratios_truth, case_tilt_invariance, case_snap_rotated, case_snap_extreme, case_compare,
         case_aggregate, case_grid_mapping, case_repo_guard, case_auto, case_bad_input, case_body, case_vs_phi]


def run():
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="measure_selftest_"))
    import os
    os.environ["MEASURE_SCRATCH"] = str(tmp / "scratch")
    results, probs = [], []
    for c in CASES:
        try:
            results.append({"case": c.__name__[5:], "ok": True, "detail": c(tmp)})
        except AssertionError as e:
            results.append({"case": c.__name__[5:], "ok": False, "detail": repr(e)[:600]})
            probs.append({"code": "SELFTEST_FAIL", "where": c.__name__, "severity": "FAIL", "detail": repr(e)[:600],
                          "fix": f"debug measure.py with the files in {tmp}"})
        except Exception as e:
            results.append({"case": c.__name__[5:], "ok": False, "detail": f"{type(e).__name__}: {e}"[:600]})
            probs.append({"code": "SELFTEST_ERROR", "where": c.__name__, "severity": "FAIL", "detail": f"{type(e).__name__}: {e}"[:600],
                          "fix": f"debug measure.py with the files in {tmp}"})
    return M.verdict(probs, cases=results, passed=sum(r["ok"] for r in results), total=len(results), tmp=str(tmp),
                     seconds=round(time.time() - t0, 1))
