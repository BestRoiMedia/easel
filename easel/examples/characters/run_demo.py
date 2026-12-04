#!/usr/bin/env python3
"""Phase 15 proof: model sheets, new poses and angles for three characters, and planted identity breaks. Run from anywhere: python examples/characters/run_demo.py [OUT_DIR]
Writes {name}_sheet.png and {name}_poses.png (with their .ops.json logs) and identity_report.json. Every mark is an ordinary op; the numbers are measured from the drawings."""
import json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); EASEL = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, EASEL)
import charmodel as CM, look as LK
from core import Doc

OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
NAMES = ["vesna", "kai", "orrin"]
POSES = {   # new views the sheet does not contain, and body poses: heads at unusual yaw/pitch/roll, figures walking, reaching and twisting with the head turned off the body
    "vesna": dict(heads=[dict(yaw=17, pitch=-9, roll=-6, expression="content"), dict(yaw=-55, pitch=12, expression={"emotion": "sad", "intensity": .7}), dict(yaw=78, pitch=-6, roll=4, expression="surprise"), dict(yaw=-24, pitch=6, hair="up", expression="smug")],
                  figures=[dict(pose={"yaw": 28, "stance": {"type": "walk", "lead": "l"}}, head_turn=-14, costume="default", expression="joy"), dict(pose={"yaw": -18, "arm_r": {"abduct": 110, "elbow": 30}}, head_turn=20, costume="travel", expression="determined"), dict(pose={"yaw": 150, "spine": {"twist": 16}}, costume="default")]),
    "kai": dict(heads=[dict(yaw=12, pitch=8, roll=9, expression="determined"), dict(yaw=-48, pitch=-12, expression="anger"), dict(yaw=67, pitch=4, expression={"emotion": "smug", "intensity": 1.2}), dict(yaw=-14, hair="down", expression="joy")],
                figures=[dict(pose={"yaw": 32, "stance": {"type": "contrapposto", "weight": "r"}}, head_turn=-20, costume="default", expression="smug"), dict(pose={"yaw": -30, "arm_l": {"abduct": 130, "elbow": 50}, "arm_r": {"flex": 60, "elbow": 80}}, head_turn=16, costume="default", expression="determined"), dict(pose={"yaw": 80, "stance": {"type": "walk", "lead": "r"}}, costume="coat", expression="content")]),
    "orrin": dict(heads=[dict(yaw=-20, pitch=-6, expression="determined"), dict(yaw=42, pitch=10, roll=-5, expression="tired"), dict(yaw=-72, pitch=0, expression="anger"), dict(yaw=25, pitch=-14, hair="slick", expression="content")],
                  figures=[dict(pose={"yaw": 22, "stance": {"type": "walk", "lead": "l"}}, head_turn=8, costume="default", expression="determined"), dict(pose={"yaw": -40, "stance": {"type": "seated"}, "contacts": [{"part": "pelvis", "on": "seat"}, {"part": "foot_l", "on": "ground"}, {"part": "foot_r", "on": "ground"}]}, head_turn=18, costume="farm", expression="tired"), dict(pose={"yaw": 170}, costume="default")]),
}


def poses_doc(name, store):
    """the character in views and poses that are not on its sheet; the identity report for each is printed"""
    ops = [{"op": "palette", "colors": {"ink": "#221b2a", "skin": {"base": "#fbe2d0", "shadow": "#eab7a6", "line": "#a05a58"}}}, CM.use_op(store)]
    P = POSES[name]; H = 170
    for i, h in enumerate(P["heads"]):
        ops.append(dict(h, op="char_draw", model=name, id=f"nh{i}", at=[130 + 250 * i, 180], h=H))
    for i, f in enumerate(P["figures"]):
        ops.append(dict(f, op="char_figure", model=name, id=f"nf{i}", root=[150 + 320 * i, 520 + 56 * 3.95], hu=56))
    td = tempfile.mkdtemp(prefix="easel_poses_"); d = Doc.create(os.path.join(td, "poses"), 1100, 1180, 2, 3)
    for o in ops: d.append(o)
    st = d.state(); out = os.path.join(OUT, f"{name}_poses.png"); LK.render_view(d, st, "full", out, side=2360)
    with open(os.path.join(OUT, f"{name}_poses.ops.json"), "w") as f: json.dump(ops, f)
    reports, probs = CM.check_all(st)
    shutil.rmtree(td, ignore_errors=True)
    return reports, probs


def planted_doc(name, store):
    """correct head, then the same head with one identity break each, side by side, every one compared with version 1. Returns {break: (result, codes)}"""
    import copy
    v = CM.get_version(store); bad = copy.deepcopy(v["def"]); q = bad["system"]
    q["eye_w"] = float(q.get("eye_w", .19)) * 1.2; q["jaw"] = float(q.get("jaw", 1.0)) * 1.15
    s2 = CM.add_version(copy.deepcopy(store), bad, "planted proportion drift")
    feat = v["def"]["features"][0]["id"]; v1 = v["version"]; base = dict(op="char_draw", model=name, version=v1, yaw=25, h=170)
    labels = ["correct", "eye colour", "proportion drift", "hairstyle loss", "feature removed"]
    ops = [{"op": "palette", "colors": {"ink": "#221b2a"}}, CM.use_op(s2, v1), CM.use_op(s2, v1 + 1)]
    for i, lab in enumerate(labels):
        ops.append(dict(base, id=f"b{i}", at=[130 + 240 * i, 190], layer_prefix=f"b{i}.", **({"version": v1 + 1} if lab == "proportion drift" else {})))
    ops += [{"op": "edit", "target": f"b1_{part}_{s}", "set": {"fill": col}} for s in "lr" for part, col in (("iris", "#3f8f3a"), ("iris_top", "#1f5a22"), ("iris_ring", "#2f7a30"), ("iris_lit", "#a8e07a"))]     # every iris layer, as a real eye colour change would be
    td = tempfile.mkdtemp(prefix="easel_planted_"); d = Doc.create(os.path.join(td, "p"), 1240, 460, 2, 3)
    for o in ops: d.append(o)
    st = d.state()
    gone = [it["id"] for L in st.layers for it in L.items if it["id"].startswith(("b3_hm_", "b3_lk_"))]
    dels = [{"op": "delete", "target": t} for t in gone + [f"b4_cf_{feat}"]]; ops += dels
    for o in dels: d.append(o)
    st = d.state(); LK.render_view(d, st, "full", os.path.join(OUT, f"{name}_planted.png"), side=2480)
    with open(os.path.join(OUT, f"{name}_planted.ops.json"), "w") as f: json.dump(ops, f)
    mv1 = CM.model_version(st, name, v1); out = {}
    for i, lab in enumerate(labels):
        r, p = CM.compare(st, f"b{i}", mv=mv1); out[lab] = dict(result=r["result"], codes=sorted({x["code"] for x in p if x["severity"] in ("FAIL", "WARN")}))
    shutil.rmtree(td, ignore_errors=True)
    return out


def ensure_corrections():
    """review notes from reading the first sheets at full size, stored as corrections (idempotent: a correction id is added once). Only feature ink changes, which the approved tables do not measure"""
    notes = {"kai": ("scar-visible", "the cheek scar disappeared at reading size", "scar", dict(colour="#8e5a58", weight=2.4)), "orrin": ("brow-scar-visible", "the brow scar was too faint against the skin", "scar_brow", dict(colour="#8a5a4c", weight=2.2))}
    for name, (cid, note, fid, ch) in notes.items():
        p = os.path.join(HERE, f"{name}.model.json"); s = CM.load(p); feats = [dict(f, **ch) if f["id"] == fid else f for f in CM.get_version(s)["def"]["features"]]
        CM.save(CM.add_correction(s, cid, note, set_={"features": feats}, verify={"feature": fid}, keep_approved=True, date="2026-11-08"), p)


def main():
    from collections import Counter
    result = {}
    ensure_corrections()
    for name in NAMES:
        store = CM.load(os.path.join(HERE, f"{name}.model.json"))
        png = os.path.join(OUT, f"{name}_sheet.png")
        ops, cells, size = CM.sheet_ops(store, path=None)
        with open(os.path.join(OUT, f"{name}_sheet.ops.json"), "w") as f: json.dump(ops, f)
        _d, _st, reps, probs = CM.draw_sheet(store, png)
        s1 = Counter(r["result"] for r in reps.values())
        pr, pp = poses_doc(name, store)
        s2 = Counter(r["result"] for r in pr.values())
        result[name] = dict(sheet=dict(results=s1, problems=[(p["code"], p["where"], p["severity"], p["detail"][:160]) for p in probs]), poses=dict(results=s2, problems=[(p["code"], p["where"], p["severity"], p["detail"][:160]) for p in pp]),
                            worst_groups={k: max((r.get("group_ratio") or {}).items(), key=lambda kv: kv[1], default=None) for k, r in pr.items()})
        result[name]["planted"] = planted_doc(name, store)
        print(json.dumps({name: {"sheet": dict(s1), "poses": dict(s2), "planted": result[name]["planted"]}}))
    with open(os.path.join(OUT, "identity_report.json"), "w") as f: json.dump(result, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
