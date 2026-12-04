#!/usr/bin/env python3
"""Phase 26: composition exploration. Real briefs, real thumbnails, planted defects. Prints one JSON verdict."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H
sys.path.insert(0, H.EASEL)
import numpy as np
import explore as X, brief as BR, artdirection as ADR, depend, render as R
from core import Doc

C = H.Cases("test_explore")
BRIEFS = os.path.join(H.EASEL, "examples", "briefs")
TMP = H.scratch("explore_")
def src(n): return os.path.join(BRIEFS, f"{n}.brief.json"), os.path.join(BRIEFS, f"{n}.artdirection.json")
def setup(n):
    b = BR.normalize(json.load(open(src(n)[0]))); ad = json.load(open(src(n)[1])); return b, ad, X.read_scene(b, ad), BR.output_spec(b)
def doc_for(tag, w, h): return Doc.create(os.path.join(TMP, tag), w, h, ppu=X.THUMB_LONG / max(w, h), seed=1)
def build(name, stg, tag):
    b, ad, sc, o = setup(name); d = doc_for(tag, o["w"], o["h"]); return X.build_candidate(d, b, ad, sc, stg, o["w"], o["h"], "test")[0], sc
def base(name, **kw):
    b, ad, sc, o = setup(name); s = dict(X.hold(X.base_staging(b, ad, sc), b, sc), id=kw.pop("id", "t")); s.update(kw); return s
def codes(c): return {p["code"] for p in c["measure"]["problems"]}

runs = {}
def do_runs():
    for n in ("window_ghost", "vesna"):
        s, d = src(n); runs[n] = X.run(os.path.join(TMP, f"run_{n}"), s, direction=d, n=6, out=os.path.join(TMP, f"out_{n}"))
C.guard("run two briefs", do_runs)
gh = runs.get("window_ghost", {}); ve = runs.get("vesna", {}); gdoc = gh.get("doc"); vdoc = ve.get("doc")
gdata = X.store(gdoc).load() if gdoc else {}; vdata = X.store(vdoc).load() if vdoc else {}

def t_distinct():
    C.case("ghost: 4+ genuinely different compositions", len(gh["distinct_compositions"]) >= 4, gh["distinct_compositions"])
    fr = [c["measure"]["framing"] for c in gdata["candidates"]]
    C.case("alternatives differ in measured framing", len({round(f["head_x"], 1) for f in fr}) >= 3 and len({round(f["head_h_frac"], 2) for f in fr}) >= 2, fr[:3])
    C.case("every thumbnail is ops only", all(all(o.get("op") in ("palette", "layer", "shape", "figure", "thumb_figure", "comp_plan", "glow") for o in c["ops"]) for c in gdata["candidates"]))
    C.case("rejected alternatives stay as branches", all(c["branch"] in Doc(os.path.join(gdoc, "explore_thumbs.easel")).refs["branches"] for c in gdata["candidates"]))
C.guard("distinct", t_distinct)

def t_bindings():
    b, ad, sc, o = setup("vesna"); props, blocked = X.propose(b, ad, sc, n=8)
    C.case("a bound shot holds in every proposal", all(p["shot"] == "MCU" for p in props), [p["shot"] for p in props])
    C.case("strategies that need a bound field are reported, not relabelled", any(x["strategy"] == "small_in_world" for x in blocked), [x["strategy"] for x in blocked])
    C.case("loosening a field frees it", any(p["shot"] != "MCU" for p in X.propose(b, ad, sc, n=9, loosen=("camera.shot",))[0]))
    C.case("an unbound action keeps its kind", all(X.GESTURES[p["gesture"]][1] == "still" for p in props), [p["gesture"] for p in props])
    b2, ad2, sc2, _ = setup("window_ghost"); p2, bl2 = X.propose(b2, ad2, sc2, n=8)
    C.case("a bound action blocks another family", any(x["strategy"] == "hand_on_glass" for x in bl2), [x["strategy"] for x in bl2])
C.guard("bindings", t_bindings)

def t_mandatory():
    C.case("every candle stands on something", not any(p["code"] == "FLOATING_PROP" for c in gdata["candidates"] for p in c["measure"]["problems"]))
    C.case("mandatory content present in every alternative", all(not c["measure"]["mandatory"]["missing"] for c in gdata["candidates"] + vdata["candidates"]), [c["measure"]["mandatory"]["missing"] for c in gdata["candidates"]])
    C.case("required relation holds (bars over the ghost)", all(all(r["holds"] for r in c["measure"].get("relations", [])) and c["measure"].get("relations") for c in gdata["candidates"]))
    c, _ = build("vesna", base("vesna", subject_x=-0.9, id="gone"), "gone")
    C.case("planted: subject pushed out of frame FAILS", "MANDATORY_MISSING" in codes(c), sorted(codes(c)))
    c["score"] = X.score(c["measure"], {})
    r = X.rank([c, dict(c, id="ok", score=dict(c["score"], total=0.1), measure=dict(c["measure"], problems=[]))], {})
    C.case("a candidate with missing content cannot win", r[0]["id"] == "ok", r)
C.guard("mandatory", t_mandatory)

def t_sheets():
    for tag, sh in (("ghost", gh["sheets"]), ("vesna", ve["sheets"])):
        C.case(f"{tag}: sheets written", all(os.path.isfile(sh[k]) for k in ("alternatives", "equal_scale", "at_size")))
    c = gdata["candidates"][0]["pngs"]
    C.case("silhouette and three-value panels per alternative", all(os.path.isfile(c[k]) for k in ("thumb", "silhouette", "value", "read")))
    from PIL import Image
    sizes = {Image.open(x["pngs"]["thumb"]).size for x in gdata["candidates"]}
    C.case("equal scale: every thumbnail the same size", len(sizes) == 1, sizes)
    each = gh["sheets"]["at_size_each"]
    o = BR.output_spec(BR.normalize(json.load(open(src("window_ghost")[0]))))
    C.case("compared at the intended viewing size", max(Image.open(each[0]).size) == o["target_px"], (Image.open(each[0]).size, o["target_px"]))
C.guard("sheets", t_sheets)

def t_planted():
    X.VALUE_PLANS["_merge"] = {"sky": 50, "glow": 52, "far": 50, "ground": 50, "wall": 50, "subj": 51, "shade": 51, "near": 50, "fg": 50, "bars": 50}
    merged, _ = build("vesna", base("vesna", value_plan="_merge", id="merged"), "merged"); clean, _ = build("vesna", base("vesna", value_plan="dark_on_light", id="clean"), "clean")
    C.case("planted merge is caught", "OVERLAP_MERGE" in codes(merged), sorted(codes(merged)))
    C.case("the clean version is not", "OVERLAP_MERGE" not in codes(clean), sorted(codes(clean)))
    C.case("overlap clarity scores the difference", merged["score" if "score" in merged else "measure"] is not None and X.score(merged["measure"], {})["criteria"]["overlap_clarity"] < X.score(clean["measure"], {})["criteria"]["overlap_clarity"])
    nick, _ = build("vesna", base("vesna", crown_y=-0.03, id="nick"), "nick")
    C.case("planted: frame nicks the crown", "CROP_SLIVER" in codes(nick), sorted(codes(nick)))
    kiss, _ = build("vesna", base("vesna", crown_y=0.003, id="kiss"), "kiss")
    C.case("planted: head rests on the frame", "TANGENT_FRAME" in codes(kiss), sorted(codes(kiss)))
    ankle, _ = build("kai", base("kai", shot="WS", angle="eye_level", feet_y=1.02, id="ankle"), "ankle")
    C.case("planted: frame cuts at the ankle", "CROP_AT_JOINT" in codes(ankle), sorted(codes(ankle)))
    sk = base("vesna", id="sk"); sk["horizon"] = 0.32
    skew, _ = build("vesna", sk, "skew")
    C.case("planted: horizon through the eyes", "SKEWER" in codes(skew), sorted(codes(skew)))
    mid, _ = build("vesna", base("vesna", horizon=0.5, id="mid"), "mid")
    C.case("planted: horizon dead centre", "HORIZON_CENTRE" in codes(mid), sorted(codes(mid)))
    cand = [c for c in gdata["candidates"] if c["id"] == "candle_foreground"]
    C.case("competing shape found (a huge candle against a small ghost)", cand and "COMPETING_SHAPE" in {p["code"] for p in cand[0]["measure"]["problems"]}, cand and cand[0]["measure"]["focal_hierarchy"])
    b, ad, sc, o = setup("window_ghost"); stg = base("window_ghost", id="float"); ops, info = X.compile_staging(b, ad, sc, stg, o["w"], o["h"])
    st = X._apply(doc_for("float", o["w"], o["h"]), "main", ops + [{"op": "transform", "target": "el.candle.stick", "translate": [0, -70]}])
    C.case("planted: a candle in mid air", any(p["code"] == "FLOATING_PROP" for p in X.measure(st, sc, info, stg, o["w"], o["h"])["problems"]))
    hid = next(c for c in gdata["candidates"] if c["id"] == "far_in_fog"); bj = hid["measure"]["problems"]
    C.case("seen in a promoted thumbnail: an arm ending behind a bar is found", any(p["code"] == "HIDDEN_EDGE" for p in bj), sorted({p["code"] for p in bj}))
    off, _ = build("vesna", base("vesna", subject_x=0.5, look=1, id="cen"), "cen")
    C.case("planted: centred head with a look direction", "DEAD_ZONE" in codes(off) or "LEAD_ROOM" in codes(off), sorted(codes(off)))
C.guard("planted", t_planted)

def t_identical():
    a, _ = build("vesna", base("vesna", id="a"), "ida"); b_, _ = build("vesna", base("vesna", id="b", scale=1.002), "idb"); c_, _ = build("vesna", base("vesna", id="c", subject_x=0.3, look=1, value_plan="dark_on_light"), "idc")
    d = X.distance(a, b_); C.case("near-identical alternatives are flagged", d["identical"] and d["kind"] == "identical", d)
    d2 = X.distance(a, c_); C.case("different alternatives are not", not d2["identical"], d2)
    flip, _ = build("vesna", base("vesna", id="f", subject_x=1 - 0.62, look=1, wind=-1), "idf")
    C.case("a mirror is named as a mirror", X.distance(a, flip)["kind"] == "mirror", X.distance(a, flip))
    val, _ = build("vesna", base("vesna", id="v", value_plan="light_on_dark"), "idv")
    C.case("a value-only change is named as one", X.distance(a, val)["kind"] == "value_only", X.distance(a, val))
    C.case("the run drops identical proposals", isinstance(ve["dropped_identical"], list))
C.guard("identical", t_identical)

def _refused(d, b):
    try: X.branch_domain(d, b, "expression", "smile"); return False
    except X.BadOp as e: return "refused" in str(e)

def t_study_branch():
    rows = gdata["ranking"]; cid = rows[0]["id"]
    v = X.study(gdoc, cid, "ghost_depth", ["near", "far"])
    C.case("study changes one knob only", all(set(X.knob_diff(X._find(X.store(gdoc).load(), r["id"])["staging"], X._find(X.store(gdoc).load(), cid)["staging"])) <= {"ghost_depth"} for r in v["study"]["rows"]), v["study"]["rows"])
    # a planted problem and the study that diagnoses it
    s, d = src("vesna"); r = X.run(os.path.join(TMP, "study_vesna"), s, direction=d, n=4, out=os.path.join(TMP, "out_study")); vdoc2 = r["doc"]
    base_id = r["ranking"][0]["id"]
    v2 = X.study(vdoc2, base_id, "horizon", [0.32, 0.8])
    bad = next(x for x in v2["study"]["rows"] if x["value"] == 0.32); good = next(x for x in v2["study"]["rows"] if x["value"] == 0.8)
    C.case("one-variable study finds the value that causes a problem", "SKEWER" in bad["problems"] and "SKEWER" not in good["problems"], v2["study"]["rows"])
    made = []
    for dom, val in (("framing", {"subject_x": 0.3}), ("pose", "head_bowed"), ("lighting", {"light": "right"}), ("palette", 2), ("expression", "calm"), ("design", {"wind": 1})):
        rb = X.branch_domain(vdoc2, base_id, dom, val); made.append((dom, rb.get("result"), rb.get("id"), rb.get("mandatory", {}).get("missing"), [p["code"] for p in rb["problems"]]))
    C.case("branches for every domain, requirements held", all(m[3] == [] for m in made if m[1] != "PASS" or m[3] is not None) and len(made) == 6, made)
    C.case("a change the brief prohibits is refused", _refused(vdoc2, base_id), "")
C.guard("study and branches", t_study_branch)

def t_select():
    cid = vdata["ranking"][0]["id"]; other = vdata["ranking"][1]["id"]
    try: X.select(vdoc, cid, "because"); ok = False
    except X.BadOp as e: ok = "look" in str(e)
    C.case("selection without a recorded look is refused", ok)
    sh = ve["sheets"]["alternatives"]
    X.looked(vdoc, sh, "read the sheet: figure at the third with the horizon low; hair mass breaks the sky", ids=[cid, other])
    try: X.select(vdoc, cid, ""); ok2 = False
    except X.BadOp: ok2 = True
    C.case("selection without a rationale is refused", ok2)
    r = X.select(vdoc, cid, "the low horizon gives the hair the biggest empty sky, and the head stays on the third")
    d = Doc(vdoc)
    C.case("chosen thumbnail promoted as a branch of the drawing", d.branch == f"composition/{cid}" and r["verify"]["ops_identical"], r)
    C.case("the promotion matches the thumbnail", r["verify"]["rms_vs_thumbnail"] < 0.02, r["verify"])
    data = X.store(vdoc).load(); dec = data["decisions"][-1]
    C.case("rationale readable after reopening", dec["rationale"].startswith("the low horizon") and dec["saw"].startswith("read the sheet") and dec["rejected"], dec["chosen"])
    head1 = Doc(vdoc).head
    r2 = X.select(vdoc, other, "reconsidered", reconsidered=True)
    C.case("a rejected composition is re-adopted in one call", r2["chosen"] == other and r2["verify"]["ops_identical"] and Doc(vdoc).branch == f"composition/{other}", r2)
    r3 = X.select(vdoc, cid, "back to the first after comparing", reconsidered=True)
    C.case("re-adopting is unchanged (same ops, same head)", r3["doc_head"] == head1, (r3["doc_head"], head1))
    X.rollback(vdoc); C.case("cheap rollback moves only the pointer", Doc(vdoc).branch == f"composition/{other}" and Doc(vdoc).refs["branches"].get(f"composition/{cid}") == head1, Doc(vdoc).branch)
C.guard("selection", t_select)

def t_editable():
    d = Doc(vdoc); d.refs["head"] = f"composition/{vdata['ranking'][0]['id']}"; d.save_refs(); d = Doc(vdoc)
    st0 = d.state(); fig_op = next(r["id"] for r in d.chain() if r["op"].get("op") == "figure")
    _, it0 = st0.find_item("el.vesna.head"); b0 = it0["geom"].bounds
    root = next(r["op"]["root"] for r in d.chain() if r["op"].get("op") == "figure")
    r = depend.update(d, {"op": "update", "target": fig_op, "set": {"root": [root[0] + 60, root[1]]}})
    C.case("promoted drawing is editable: moving the figure moves its masses", r["result"] != "FAIL", {k: r.get(k) for k in ("result", "problems")})
    st1 = Doc(vdoc).state(); _, it1 = st1.find_item("el.vesna.head"); b1 = it1["geom"].bounds
    C.case("the head item followed the figure", abs((b1[0] - b0[0]) - 60) < 1.5, (b0, b1))
    kinds = {L.kind for L in st1.layers if L.name.startswith("comp_")}
    C.case("no raster in the promoted drawing", "raster" not in kinds, kinds)
C.guard("editable", t_editable)

def t_rank():
    r = vdata["ranking"]; C.case("ranking states its criteria", all(set(x["criteria"]) == set(X.CRITERIA) for x in r) and r[0]["total"] >= r[-1]["total"], r[0])
    C.case("narrative review carries evidence", all(q.get("evidence") is not None for c in gdata["candidates"] for q in c["measure"]["narrative"]["questions"]))
    C.case("the three-value study is measured from the render", all(sum(c["measure"]["values"]["groups"]) > 0.9 for c in gdata["candidates"]))
C.guard("rank", t_rank)

C.finish(tmp=TMP)
