"""benchmark selftest: planted bad and good cases for every check, the record format and the CLI contract.

Planted cases are synthetic arrays, so no drawing has to be right for them to pass. The CLI block also replays the real Kai v3 and v4
op logs and requires the facing gate to separate them. No image generation, no paid calls.
"""
import json, os, re, shutil, subprocess, sys, tempfile

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk

import checks as K
import run as R

HAIR = "#6a3080"; SKIN = "#f0d0b0"; GOWN = "#205070"; COAT = "#708030"; INK = "#101018"; BG = "#ddd8d0"
PAL = {"hair": HAIR, "skin": SKIN, "gown": GOWN, "coat": COAT, "ink": INK, "bg": BG}
RESULTS = []


def ok(name, cond, note=""):
    RESULTS.append({"name": name, "ok": bool(cond), "note": str(note)[:200]})


def rgb_of(h):
    h = h.lstrip("#"); return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def canvas(n=600):
    a = np.zeros((n, n, 3), np.uint8); a[:] = rgb_of(BG); return a


def paint(a, m, colour):
    a[m] = rgb_of(colour)


def ctx(a, head_px=100, anchors=None, figure_alpha=None, engine=None, has_figure=False, has_portrait=False, marks=None, external=None):
    m = dict(marks or {})
    if head_px: m.setdefault("head_px", head_px)
    c = K.Ctx(a, np.ones(a.shape[:2], np.float32), sc=1.0, hu=None, anchors=anchors or {}, figure_alpha=figure_alpha, engine=engine, has_figure=has_figure, has_portrait=has_portrait, marks=m, external=external)
    c.set_palette(PAL); return c


def disc(shape, cx, cy, rx, ry=None):
    ry = ry or rx; yy, xx = np.ogrid[:shape[0], :shape[1]]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1


ANCH = {"head.x.eye_c": (300.0, 300.0)}


def planted_checks():
    # helmet: a smooth dome over the eye line, then the same dome broken into locks
    a = canvas(); paint(a, disc(a.shape, 300, 300, 80, 110) & (np.arange(600)[:, None] < 300), HAIR)
    r = K.hair_helmet(ctx(a, anchors=ANCH), {}); ok("helmet_bad_smooth_cap_warns", r["status"] == "WARN", r)
    b = canvas(); m = disc(b.shape, 300, 300, 80, 110) & (np.arange(600)[:, None] < 300); paint(b, m, HAIR)
    for i in range(200, 400, 8): b[210:300, i:i + 3] = rgb_of(INK)           # lock divisions
    for i in range(205, 400, 14): b[190:214, i:i + 6] = rgb_of(HAIR)           # broken crown outline
    for i in range(205, 400, 14): b[175:192, i:i + 3] = rgb_of(BG)
    r = K.hair_helmet(ctx(b, anchors=ANCH), {}); ok("helmet_good_locks_pass", r["status"] == "PASS", r)
    r = K.hair_helmet(ctx(a), {}); ok("helmet_no_anchor_unmeasured", r["status"] == "UNMEASURED", r)
    # ribbon: a hair mass plus thin strips
    a = canvas(); paint(a, disc(a.shape, 300, 300, 90), HAIR)
    for y in (60, 100, 500): a[y:y + 3, 100:300] = rgb_of(HAIR)
    r = K.hair_ribbon(ctx(a), {}); ok("ribbon_bad_thin_strips_warn", r["status"] == "WARN" and r["measured"]["count"] >= 3, r)
    a = canvas(); paint(a, disc(a.shape, 300, 300, 90), HAIR)
    r = K.hair_ribbon(ctx(a), {}); ok("ribbon_good_mass_pass", r["status"] == "PASS", r)
    # orphans: a body with a separated scrap of paint
    al = np.zeros((600, 600), np.float32); al[150:500, 250:350] = 1
    al2 = al.copy(); al2[120:128, 500:530] = 1
    r = K.orphan_fragments(ctx(canvas(), figure_alpha=al2), {}); ok("orphan_bad_floating_scrap_warns", r["status"] == "WARN" and r["measured"]["count"] == 1, r)
    r = K.orphan_fragments(ctx(canvas(), figure_alpha=al), {}); ok("orphan_good_one_body_pass", r["status"] == "PASS", r)
    r = K.orphan_fragments(ctx(canvas(), head_px=None, figure_alpha=al), {}); ok("orphan_no_head_size_unmeasured", r["status"] == "UNMEASURED", r)
    # body blob: one region of over 2 head areas
    a = canvas(); a[100:500, 150:450] = rgb_of(COAT)
    r = K.region_mass(ctx(a), {"max_heads2": 2.0}); ok("mass_bad_blob_warns", r["status"] == "WARN" and r["measured"]["largest_heads2"] >= 11, r)
    a = canvas(); a[100:170, 200:300] = rgb_of(COAT); a[200:240, 250:330] = rgb_of(GOWN)
    r = K.region_mass(ctx(a), {"max_heads2": 2.0}); ok("mass_good_small_regions_pass", r["status"] == "PASS", r)
    # neckline: a centred symmetric dip, a diagonal one, and a design declared asymmetric
    def gown(top_fn):
        a = canvas()
        for x in range(180, 421): a[int(top_fn(x)):560, x] = rgb_of(GOWN)
        return a
    anc = {"body.x.neck_pit": (300.0, 100.0)}
    good = gown(lambda x: 300 + 30 * np.exp(-((x - 300) / 40.0) ** 2))
    bad = gown(lambda x: 220 + (x - 180) * 0.55)
    r = K.neckline_shape(ctx(good, anchors=anc), {}); ok("neckline_good_centred_pass", r["status"] == "PASS", r)
    r = K.neckline_shape(ctx(bad, anchors=anc), {}); ok("neckline_bad_diagonal_warns", r["status"] == "WARN", r)
    r = K.neckline_shape(ctx(canvas(), anchors=anc), {}); ok("neckline_no_garment_unmeasured", r["status"] == "UNMEASURED", r)
    r = K.neckline_shape(ctx(bad, anchors=anc, marks={"asymmetric_neckline": True}), {}); ok("neckline_marked_asymmetric_unmeasured", r["status"] == "UNMEASURED", r)
    r = K.neckline_shape(ctx(good), {}); ok("neckline_no_sternum_unmeasured", r["status"] == "UNMEASURED", r)
    # engine codes and external verdicts
    prob = {"code": "FACING_MISMATCH", "severity": "FAIL", "detail": "x", "fix": "y"}
    e = ctx(canvas(), engine=[prob], has_figure=True); spec = {"codes": ["FACING_MISMATCH"], "applies_if": "figure"}
    ok("engine_code_present_fail", K.engine_codes(e, spec)["status"] == "FAIL")
    w = ctx(canvas(), engine=[{"code": "FACING_MISMATCH", "severity": "WARN", "detail": "x"}], has_figure=True)
    ok("engine_code_warn_warn", K.engine_codes(w, spec)["status"] == "WARN")
    ok("engine_code_absent_pass", K.engine_codes(ctx(canvas(), engine=[], has_figure=True), spec)["status"] == "PASS")
    ok("engine_code_no_figure_unmeasured", K.engine_codes(ctx(canvas(), engine=[prob], has_figure=False), spec)["status"] == "UNMEASURED")
    ok("engine_not_run_unmeasured", K.engine_codes(ctx(canvas(), engine=None), spec)["status"] == "UNMEASURED")
    ok("engine_gates_fail", K.engine_gates(e, {})["status"] == "FAIL")
    ok("engine_gates_pass", K.engine_gates(ctx(canvas(), engine=[{"code": "A", "severity": "WARN"}]), {})["status"] == "PASS")
    ok("external_absent_unmeasured", K.external_codes(ctx(canvas()), {"codes": ["LIMB_TORN"]})["status"] == "UNMEASURED")
    ok("external_hit_warns", K.external_codes(ctx(canvas(), external={"problems": [{"code": "LIMB_TORN", "detail": "x"}]}), {"codes": ["LIMB_TORN"]})["status"] == "WARN")
    ok("external_clean_pass", K.external_codes(ctx(canvas(), external={"problems": []}), {"codes": ["LIMB_TORN"]})["status"] == "PASS")


REC = lambda: {"status": "reviewed", "reviewer": {"kind": "ai", "name": "selftest"}, "looked_at": ["full.png", "crops/a.png"],
               "dimensions": {d: {"judgement": "mostly_sound", "evidence": "seen", "confidence": "medium"} for d in R.DIMENSIONS},
               "regression": {"defect": "absent", "note": "n"}, "section44": {q: {"answer": "unsure", "note": ""} for q in R.SECTION44}, "limits": "single still"}


def record_format():
    T = {"must_look_at": ["full.png", "crops/a.png"], "regression": {}}
    ok("assess_good_record_accepted", not R.validate_assessment(REC(), T), R.validate_assessment(REC(), T))
    r = REC(); r["overall_score"] = 7
    ok("assess_numeric_overall_rejected", any("no single beauty score" in e for e in R.validate_assessment(r, T)))
    r = REC(); r["dimensions"]["appeal"]["beauty_rating"] = 3
    ok("assess_nested_numeric_rejected", any("beauty_rating" in e for e in R.validate_assessment(r, T)))
    r = REC(); r["looked_at"] = ["full.png"]
    ok("assess_must_look_at_all_crops", any("crops/a.png" in e for e in R.validate_assessment(r, T)))
    r = REC(); r["dimensions"].pop("appeal")
    ok("assess_all_four_dimensions_required", any("appeal" in e for e in R.validate_assessment(r, T)))
    r = REC(); r["limits"] = ""
    ok("assess_limits_required", any("limits" in e for e in R.validate_assessment(r, T)))
    ok("assess_unreviewed_valid", not R.validate_assessment({"status": "unreviewed"}, T))
    r = REC(); r["regression"]["defect"] = None
    ok("assess_regression_verdict_required", any("regression.defect" in e for e in R.validate_assessment(r, T)))


def cases_valid():
    cases = R.load_cases()
    regs = [c for c in cases.values() if c["kind"] == "regression"]; briefs = [c for c in cases.values() if c["kind"] == "brief"]
    ok("six_regression_cases", len(regs) == 6, [c["id"] for c in regs])
    ok("regression_evidence_exists", all(os.path.exists(R.evidence_path(e["path"])) for c in regs for e in c["evidence"]))
    ok("regressions_state_automatic_and_looking", all(c["automatic"] and c["requires_looking"] for c in regs))
    ok("check_kinds_known", all(a["kind"] in K.KINDS for c in cases.values() for a in c["automatic"]))
    ok("no_case_has_a_score_field", all(not any(R.SCORE_KEY.search(k) for k in c) for c in cases.values()))
    ok("brief_tiers_1_to_4", {c["tier"] for c in briefs} == {1, 2, 3, 4}, sorted({c["tier"] for c in briefs}))
    need = {"head_angles", "hands_objects", "figure_weight", "garments_fitted", "garments_loose", "hairstyles", "animals_creatures", "interiors", "landscapes", "multi_character", "treatment_clean", "treatment_painterly"}
    have = {c["category"] for c in briefs}
    ok("brief_categories_cover_section_42", need <= have, need - have)
    hair = " ".join(" ".join(c["content"]) for c in briefs if c["category"] == "hairstyles")
    ok("six_named_hairstyles", all(s in hair for s in ("bob", "ponytail", "buzz cut", "afro", "braid", "wind-blown")))
    ok("every_brief_has_close_ups", all(c["required_crops"] for c in briefs))
    ok("held_out_briefs_present", 5 <= sum(c["held_out"] for c in briefs) < len(briefs))
    ok("clean_and_painterly_same_subject", len({c.get("subject") for c in briefs if c["category"].startswith("treatment_")}) == 1)
    ok("validate_rejects_missing_field", any("failure" in e for e in R.validate_case({"id": "X", "kind": "regression"})))
    ok("validate_rejects_bad_tier", any("tier" in e for e in R.validate_case(dict(next(iter(briefs)), tier=9))))


def cli(run_script):
    py = sys.executable; easel = os.path.join(R.EASEL, "easel.py")
    def run(*args):
        p = subprocess.run([py, run_script, *args], capture_output=True, text=True)
        try: j = json.loads(p.stdout)
        except Exception: j = {"_raw": p.stdout[-300:] + p.stderr[-300:]}
        return p.returncode, j
    def contract(j): return all(k in j for k in ("result", "problems", "next_actions")) and all(all(f in p for f in ("code", "where", "detail", "fix", "severity")) for p in j["problems"])
    code, j = run("list"); ok("cli_list_contract", code == 0 and contract(j) and j["count"] >= 30, j)
    code, j = run("show", "NOPE"); ok("cli_unknown_case_exit_2", code == 2 and contract(j), j)
    tmp = tempfile.mkdtemp(prefix="bench_selftest_")
    try:
        code, j = run("score", "R04", "--doc", os.path.join(tmp, "missing.easel"), "--out", os.path.join(tmp, "o")); ok("cli_missing_doc_exit_2", code == 2 and contract(j), j)
        docp = os.path.join(tmp, "plant")
        subprocess.run([py, easel, "new", docp, "--w", "300", "--h", "380", "--ppu", "2", "--seed", "3"], capture_output=True)
        ops = [{"op": "palette", "colors": {"hair": HAIR, "skin": SKIN, "gown": GOWN, "paper": "#e8e0d0"}},
               {"op": "layer", "name": "bg", "kind": "vector"}, {"op": "shape", "layer": "bg", "id": "p", "shape": {"type": "ellipse", "c": [150, 190], "r": 180}, "fill": "paper", "line": None},
               {"op": "layer", "name": "fig", "kind": "vector"},
               {"op": "shape", "layer": "fig", "id": "hair", "shape": {"type": "ellipse", "c": [150, 110], "r": 62}, "fill": "hair", "line": None},
               {"op": "shape", "layer": "fig", "id": "head", "shape": {"type": "ellipse", "c": [150, 125], "r": 44}, "fill": "skin", "line": None},
               {"op": "shape", "layer": "fig", "id": "gown", "shape": {"type": "ellipse", "c": [150, 300], "r": 70}, "fill": "gown", "line": None}]
        p = os.path.join(tmp, "ops.jsonl"); open(p, "w").write("\n".join(json.dumps(o) for o in ops))
        bat = subprocess.run([py, easel, "batch", docp, p, "--no-preview"], capture_output=True, text=True)
        ok("synthetic_doc_built", bat.returncode == 0, bat.stdout[-200:])
        out = os.path.join(tmp, "pkg"); marks = os.path.join(tmp, "marks.json"); json.dump({"head_px": 88}, open(marks, "w"))
        code, j = run("score", "R04", "--doc", docp + ".easel", "--out", out, "--marks", marks)
        ok("score_exit_and_contract", code == 0 and contract(j), j)
        ok("score_never_pass_while_unreviewed", j.get("result") == "WARN" and j.get("review_status") == "unreviewed")
        ok("score_review_pending_problem", any(p["code"] == "VISUAL_REVIEW_PENDING" for p in j.get("problems", [])))
        ok("score_states_uncertainty", "no combined score" in j.get("uncertainty", ""))
        ok("score_wrote_crops", all(os.path.exists(os.path.join(out, c)) for c in j.get("crops", [])) and len(j.get("crops", [])) == 3)
        ok("score_guessed_crops_are_flagged", any(p["code"] == "CROP_LOCATION_GUESSED" for p in j.get("problems", [])))
        from PIL import Image
        mk = os.path.join(tmp, "marks2.json"); json.dump({"head_px": 88, "crops": {"crown": [120, 280, 60, 40]}}, open(mk, "w"))
        code, j2 = run("score", "R04", "--doc", docp + ".easel", "--out", out + "_m", "--marks", mk)
        im = np.asarray(Image.open(os.path.join(out + "_m", "crops", "crown.png")).convert("RGB"), float)
        ok("crop_lands_on_the_marked_box", np.abs(im.mean((0, 1)) - rgb_of(GOWN)).max() < 12, im.mean((0, 1)))
        tmplp = os.path.join(out, "assessment.json"); tmpl = json.load(open(tmplp))
        ok("package_starts_unreviewed", tmpl["status"] == "unreviewed" and json.load(open(os.path.join(out, "package.json")))["review_status"] == "unreviewed")
        # a planted numeric record is refused, a proper record is stored, a defect is a FAIL
        rec = REC(); rec["looked_at"] = list(tmpl["must_look_at"]); recp = os.path.join(tmp, "rec.json")
        bad = dict(rec, overall_score=9); json.dump(bad, open(recp, "w"))
        code, j = run("assess", out, "--from", recp); ok("cli_assess_numeric_refused_exit_2", code == 2 and contract(j), j)
        json.dump(rec, open(recp, "w"))
        code, j = run("assess", out, "--from", recp); ok("cli_assess_good_record_exit_0", code == 0 and j.get("review_status") == "reviewed", j)
        code, j = run("score", "R04", "--doc", docp + ".easel", "--out", out); ok("rescore_refuses_to_overwrite_review", code == 2, j)
        code, j = run("report", out); ok("report_has_no_aggregate", code == 0 and not any(R.SCORE_KEY.search(k) for k in j["rows"][0]) and j["rows"][0]["review_status"] == "reviewed", j)
        rec["regression"]["defect"] = "present"; json.dump(rec, open(recp, "w"))
        code, j = run("assess", out, "--from", recp); ok("cli_defect_seen_exit_1", code == 1 and j["result"] == "FAIL", j)
        code, j = run("assess", out, "--mark-unreviewed"); ok("cli_mark_unreviewed", code == 0 and j.get("review_status") == "unreviewed" and json.load(open(tmplp))["status"] == "unreviewed", j)
        # real regression: the facing gate must separate Kai v3 from v4
        for ver, want_code, want in (("v3", 1, "FAIL"), ("v4", 0, "PASS")):
            dp = os.path.join(tmp, f"kai_{ver}")
            subprocess.run([py, easel, "new", dp, "--w", "320", "--h", "420", "--ppu", "2", "--seed", "31"], capture_output=True)
            subprocess.run([py, easel, "batch", dp, os.path.join(R.EASEL, "examples", "kai", f"kai_anime_{ver}.ops.jsonl"), "--no-preview"], capture_output=True)
            code, j = run("score", "R01", "--doc", dp + ".easel", "--out", os.path.join(tmp, f"kp_{ver}"))
            got = {a["id"]: a["status"] for a in j.get("automatic", [])}
            ok(f"real_kai_{ver}_facing_gate_{want}", code == want_code and got.get("facing_gate") == want, got)
            hip = np.asarray(Image.open(os.path.join(tmp, f"kp_{ver}", "crops", "hips.png")).convert("RGB"), float)
            bg_share = float((np.abs(hip - rgb_of("#f3ead8")).max(-1) < 8).mean())
            ok(f"real_kai_{ver}_hip_crop_is_on_the_figure", bg_share < .6, bg_share)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(run_script):
    planted_checks(); record_format(); cases_valid(); cli(run_script)
    fails = [r for r in RESULTS if not r["ok"]]
    out = {"tool": R.TOOL, "command": "selftest", "result": "FAIL" if fails else "PASS", "total": len(RESULTS), "passed": len(RESULTS) - len(fails), "failed": len(fails),
           "cases": RESULTS, "problems": [dict(code="SELFTEST_FAILED", where=r["name"], detail=r["note"], fix="see selftest.py", severity="FAIL") for r in fails],
           "next_actions": []}
    print(json.dumps(out, indent=1, default=str)); sys.exit(1 if fails else 0)
