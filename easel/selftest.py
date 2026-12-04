"""easel selftest: good documents pass; every planted defect MUST FAIL with the right code. Free (no paid calls)."""
import copy, glob, hashlib, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core, ops as OPS, render as R, check as CK, export as EX, look as LK  # noqa: E402
from core import Doc, BadOp  # noqa: E402

PAL = {"ink": "#1d1520", "plum": "#8a4f9e", "cream": "#f2e3c4", "brass": "#c8963c", "dusk": "#2f2838"}
ROOM = "#2b2433"


def scratch():
    base = "/private/tmp/claude-501" if os.path.isdir("/private/tmp/claude-501") else None
    return tempfile.mkdtemp(prefix="easel_selftest_", dir=base)


def mk(td, name, ops, w=120, h=120, ppu=2):
    d = Doc.create(os.path.join(td, name), w, h, ppu, 3)
    st = d.state()
    for op in ops:
        rid = d.next_id(op); st.op_problems = []; OPS.apply(st, op, rid); d.append(op, rid)
        st.key = core._h(st.key + rid)[:16]
    d.snapshot(st, st.key)
    return d, st


def fails(probs): return {p["code"] for p in probs if p.get("severity") == "FAIL"}


# Fast mode: everything here is left out, and says so in the verdict. Seconds from a full run on 2026-11-08 on a loaded machine (28 minutes in all).
# The golden corpus, test_perf, test_schema and test_package stay in even though they are not the quickest: they guard replay, durability and the op contract.
FAST_SKIP = {"test_inspect.py": 139, "test_garment.py": 84, "test_light.py": 73, "test_drapery.py": 63, "test_depend.py": 58, "test_fills.py": 54, "test_hair.py": 40,
             "test_controller.py": 40, "test_scene.py": 33, "test_hands.py": 29, "test_explore.py": 27, "test_anatomy.py": 27, "test_creature.py": 23,
             "test_semantic.py": 253, "test_charmodel.py": 136}
FAST_SUBSET = {"test_correct.py": 643}   # runs with EASEL_TEST_FAST=1: its small-document cases, none of the portrait builds that cost the time


def is_fast(fast=None):
    """selftest.py --fast, or EASEL_SELFTEST_FAST=1 (which also reaches `easel.py selftest`). The default is always the full suite."""
    return bool(os.environ.get("EASEL_SELFTEST_FAST") == "1" or "--fast" in sys.argv) if fast is None else bool(fast)


def run_discovered(tests_dir=None, timeout=900, fast=False):
    """every tests/test_*.py runs alone in a fresh process and prints one JSON verdict {result, passed, total, problems}.
    A file that crashes, hangs or prints no verdict (say, mid-edit by another agent) is reported as one failed case
    without touching the others. fast=True leaves out FAST_SKIP and runs FAST_SUBSET in its reduced form."""
    tests_dir = tests_dir or os.path.join(HERE, "tests")
    out = []
    for f in sorted(glob.glob(os.path.join(tests_dir, "test_*.py"))):
        base = os.path.basename(f)
        if fast and base in FAST_SKIP:
            out.append({"file": "tests/" + base, "ok": True, "passed": 0, "total": 0, "problems": [], "skipped": "fast mode", "seconds": 0}); continue
        env = dict(os.environ, EASEL_TEST_FAST="1") if fast and base in FAST_SUBSET else None
        name = "tests/" + base + (" (fast subset)" if env else ""); t0 = time.time()
        rec = {"file": name, "ok": False, "passed": 0, "total": 1, "problems": []}
        def broken(code, detail):
            rec["problems"] = [{"code": code, "where": name, "detail": detail, "fix": "run the file alone to see the error; a test must print one JSON verdict", "severity": "FAIL"}]
        try:
            r = subprocess.run([sys.executable, f], capture_output=True, text=True, timeout=timeout, cwd=HERE, env=env)
        except subprocess.TimeoutExpired:
            broken("TEST_TIMEOUT", f"no verdict within {timeout}s")
        else:
            v = parse_verdict(r.stdout)
            if v is None:
                broken("TEST_DISCOVERY", f"no JSON verdict (exit {r.returncode}); stderr: {r.stderr.strip()[-400:] or '(empty)'}")
            elif r.returncode not in (0, 1) or (r.returncode == 1) != (v["result"] == "FAIL"):
                broken("TEST_DISCOVERY", f"exit {r.returncode} disagrees with verdict {v['result']}; stderr: {r.stderr.strip()[-400:] or '(empty)'}")
            else:
                probs = [dict(p, where=f"{name}: {p.get('where', '')}") for p in v["problems"]]
                rec.update(result=v["result"], passed=v["passed"], total=v["total"], problems=probs,
                           ok=v["result"] != "FAIL" and v["passed"] == v["total"])
                if not rec["ok"] and v["result"] != "FAIL":
                    broken("TEST_DISCOVERY", f"verdict {v['result']} but only {v['passed']} of {v['total']} passed")
        rec["seconds"] = round(time.time() - t0, 1)
        out.append(rec)
    return out


def parse_verdict(stdout):
    """the one JSON verdict a test prints (whole stdout, or its last line), or None if it is not usable"""
    text = stdout.strip()
    for candidate in (text, text.splitlines()[-1] if text else ""):
        try: v = json.loads(candidate)
        except ValueError: continue
        if isinstance(v, dict) and v.get("result") in ("PASS", "WARN", "FAIL") and isinstance(v.get("passed"), int) \
                and isinstance(v.get("total"), int) and isinstance(v.get("problems"), list):
            return v
    return None


def chash(st, frame=None):
    return hashlib.sha1(np.round(R.composite(st, frame) * 255).astype(np.uint8).tobytes()).hexdigest()[:16]


BALL = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink", "kind": "vector"},
        {"op": "stroke", "layer": "ink", "id": "ball", "gesture": {"g": "ellipse", "c": [60, 60], "r": [34, 34]}},
        {"op": "stroke", "layer": "ink", "id": "band", "gesture": {"g": "c_curve", "from": [27, 58], "to": [93, 58], "bulge": 0.12}, "snap_ends": 3},
        {"op": "flats", "layer": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[60, 45, "brass", "top"], [60, 80, "cream", "bottom"]]},
        {"op": "outline", "layer": "ink", "source": ["flats"], "weight": "outer"},
        {"op": "shade", "source": "flats", "mode": "two_tone", "forms": {"ball": ["top", "bottom"]}},
        {"op": "highlight", "source": "flats", "kind": "spec", "regions": ["top"]},
        {"op": "rim", "source": "flats", "forms": {"ball": ["top", "bottom"]}}]


def run():
    td = scratch(); cases = []

    def case(name, ok, detail=""):
        cases.append({"case": name, "ok": bool(ok), "detail": str(detail)[:300]})

    def guard(name, fn):
        try: fn()
        except Exception as e:  # a crash is a failed case, never a crashed selftest
            case(name, False, f"{type(e).__name__}: {e}")

    # ---------------------------------------------------------------- 1 the good drawing passes
    def good():
        d, st = mk(td, "good", BALL)
        probs, stats = CK.run(d, st, room=ROOM, target_px=64)
        case("good_ball_no_FAIL", not fails(probs), [(p["code"], p["detail"][:80]) for p in probs])
        case("good_ball_line_hierarchy", (stats.get("lint", {}).get("lines") or {}).get("hierarchy_ratio", 0) >= 1.25, stats.get("lint", {}).get("lines"))
        regs = [it for it in st.layer("flats").items if it.get("pieces")]
        case("flats_two_regions", len(regs) == 2, [(r["id"], r.get("name"), r["color"]) for r in regs])
        # determinism: a fresh replay in this process == the incrementally built canvas
        h1 = chash(st); shutil.rmtree(d.p("cache")); h2 = chash(Doc(d.path).state())
        case("replay_deterministic", h1 == h2, f"{h1} vs {h2}")
        return d
    guard("good", good)

    # ---------------------------------------------------------------- 2 op log: undo / redo / branch / amend
    def history():
        d, st = mk(td, "hist", BALL[:3])
        base = chash(st)
        op = {"op": "stroke", "layer": "ink", "id": "x", "gesture": {"g": "line", "from": [10, 10], "to": [100, 100]}}
        rid = d.next_id(op); OPS.apply(st, op, rid); d.append(op, rid)
        d.append({"op": "undo", "target": rid}); case("undo_restores", chash(d.state()) == base)
        d.append({"op": "redo", "target": rid}); case("redo_reapplies", chash(d.state()) != base)
        d.refs["branches"]["alt"] = d.head; d.refs["head"] = "alt"; d.save_refs()
        op2 = {"op": "stroke", "layer": "ink", "id": "y", "gesture": {"g": "line", "from": [100, 10], "to": [10, 100]}}
        d.append(op2); alt = chash(d.state())
        d.refs["head"] = "main"; d.save_refs(); case("branches_differ", chash(d.state()) != alt)
        ball = next(r["id"] for r in d.chain() if r["op"].get("id") == "ball")
        backup, recs = d.rewrite(ball, dict(d.records[ball]["op"], gesture={"g": "ellipse", "c": [60, 60], "r": [20, 20]}))
        st2 = d.state(); _, it = st2.find_item("ball")
        case("amend_replays_later_ops", backup in d.refs["branches"] and it["spec"]["gesture"]["r"] == [20, 20] and st2.find_item("x"), backup)
        try:
            OPS.apply(d.state(), {"op": "stroke", "layer": "nope", "gesture": {"g": "line", "from": [0, 0], "to": [1, 1]}}, "z")
            case("bad_op_rejected", False)
        except BadOp: case("bad_op_rejected", True)
    guard("history", history)

    # ---------------------------------------------------------------- 3 gestures and constraints
    def gest():
        d, st = mk(td, "gest", [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink"},
                                 {"op": "ruler", "name": "persp", "kind": "perspective", "vps": [[60, 0]]},
                                 {"op": "ruler", "name": "sym", "kind": "symmetry", "x": 60}])
        import gestures as GS
        rf = lambda r: OPS.region_of(st, r); il = lambda r: OPS.item_line(st, r)
        kinds = {"line": {"from": [0, 0], "to": [50, 10]}, "arc": {"c": [50, 50], "r": 20, "a0": 0, "a1": 120},
                 "ellipse": {"c": [50, 50], "r": [20, 12]}, "c_curve": {"from": [0, 0], "to": [40, 0]},
                 "s_curve": {"from": [0, 0], "to": [40, 0]}, "flick": {"from": [0, 0], "to": [40, 5]},
                 "hatch": {"region": {"shape": {"type": "ellipse", "c": [60, 60], "r": 20}}, "spacing": 4},
                 "contour_hatch": {"region": {"shape": {"type": "ellipse", "c": [60, 60], "r": 20}}},
                 "scribble": {"region": {"shape": {"type": "rect", "xywh": [20, 20, 30, 20]}}},
                 "persp": {"from": [10, 100], "vp": "persp.vp0", "to_y": 50}}
        for k, g in kinds.items():
            s = GS.build(dict(g, g=k), st, rf, il, 3)
            case(f"gesture_{k}", s and all(len(x["points"]) >= 2 for x in s), f"{len(s)} strokes")
        fl = GS.build({"g": "flick", "from": [0, 0], "to": [60, 0]}, st, rf, il, 1)[0]
        P = np.asarray(fl["points"]); sp = np.hypot(*np.diff(P, axis=0).T)
        case("flick_tapers_and_speeds_up", fl["pressure"][-1] < 0.3 * fl["pressure"][0] and sp[-3:].mean() > sp[:3].mean(), fl["pressure"][::6])
        b = GS.snap_direction(st, (60, 100), (75, 52), "persp")
        u, v = np.subtract(b, (60, 100)), np.subtract((60, 0), (60, 100))
        case("persp_snap_through_vp", abs(u[0] * v[1] - u[1] * v[0]) < 1e-6, b)
        OPS.apply(st, {"op": "stroke", "layer": "ink", "id": "m", "symmetry": "sym", "gesture": {"g": "line", "from": [10, 10], "to": [30, 40]}}, "s")
        _, it = st.find_item("m"); xs = sorted(c[0][0] for c in it["centre"])
        case("symmetry_mirrors", len(it["centre"]) == 2 and abs(xs[0] + xs[1] - 120) < 1.5, xs)
    guard("gestures", gest)

    # ---------------------------------------------------------------- 4 planted line-art defects
    def lineart():
        near = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink"},
                {"op": "stroke", "layer": "ink", "id": "a", "gesture": {"g": "line", "from": [10, 60], "to": [110, 60]}, "weight": 2.4},
                {"op": "stroke", "layer": "ink", "id": "b", "gesture": {"g": "line", "from": [60, 15], "to": [60, 57.2], "tremor": 0, "pressure": "even"},
                 "weight": 2.4, "taper": [0, 0]}]
        d, st = mk(td, "nearmiss", near)
        case("planted_near_miss_FAILS", "NEAR_MISS" in fails(CK.run(d, st, room=ROOM)[0]))
        fixed = copy.deepcopy(near); fixed[-1]["snap_ends"] = 3
        d2, st2 = mk(td, "nearfix", fixed)
        case("snap_ends_fixes_near_miss", "NEAR_MISS" not in fails(CK.run(d2, st2, room=ROOM)[0]))
        flat = [o for o in BALL if o["op"] != "outline"]
        flat = [dict(o, weight=2.6, taper=[0, 0], gesture=dict(o["gesture"], pressure="even", speed="even")) if o["op"] == "stroke" else o for o in flat]
        d3, st3 = mk(td, "nohier", flat + [{"op": "outline", "layer": "ink", "source": ["flats"], "weight": 2.4}])
        case("planted_no_hierarchy_FAILS", "LINE_NO_HIERARCHY" in fails(CK.run(d3, st3, room=ROOM)[0]))
        tg = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "v"},
              {"op": "shape", "layer": "v", "id": "a", "shape": {"type": "ellipse", "c": [40, 60], "r": 20}, "fill": "plum"},
              {"op": "layer", "name": "w"},
              {"op": "shape", "layer": "w", "id": "b", "shape": {"type": "ellipse", "c": [80.6, 60], "r": 20}, "fill": "cream"}]
        d4, st4 = mk(td, "tangent", tg)
        case("planted_tangent_FAILS", "TANGENT" in fails(CK.run(d4, st4, room=ROOM)[0]))
    guard("lineart", lineart)

    # ---------------------------------------------------------------- 5 flats: gap closing, leaks, leftovers
    def fl():
        gap = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink"},
               {"op": "stroke", "layer": "ink", "id": "c", "gesture": {"g": "arc", "c": [60, 60], "r": 35, "a0": 8, "a1": 356}, "weight": 2.4}]
        d, st = mk(td, "gap", gap + [{"op": "flats", "lineart": ["ink"], "close_gap": 10, "seeds": [[60, 60, "plum"]]}])
        r = [it for it in st.layer("flats").items if it.get("pieces")]
        case("close_gap_fills_open_circle", len(r) == 1 and r[0]["gap_closed"], [(x["id"], x["area"], x["gap_closed"]) for x in r])
        d2, st2 = mk(td, "leak", gap + [{"op": "flats", "lineart": ["ink"], "close_gap": 0.5, "seeds": [[60, 60, "plum"]]}])
        case("planted_leak_FAILS", any(p["code"] == "SEED_OUTSIDE" and p["severity"] == "FAIL" for p in st2.op_problems))
        d3, st3 = mk(td, "left", BALL[:4] + [{"op": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[60, 45, "brass"]]}])
        case("planted_leftover_FAILS", "FILL_LEFTOVER" in fails(CK.run(d3, st3, room=ROOM)[0]))
        d4, st4 = mk(td, "hole", BALL[:4] + [{"op": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[60, 45, "brass"], [60, 80, "none"]]}])
        case("hole_seed_not_leftover", "FILL_LEFTOVER" not in fails(CK.run(d4, st4, room=ROOM)[0]))
    guard("flats", fl)

    # ---------------------------------------------------------------- 6 composition: value, silhouette, palette
    def comp():
        mud = [{"op": "palette", "colors": {"ink": "#1d1520", "mid": "#8a8478"}}, {"op": "layer", "name": "v"},
               {"op": "shape", "layer": "v", "id": "a", "shape": {"type": "ellipse", "c": [60, 60], "r": 35}, "fill": "mid", "line": None}]
        d, st = mk(td, "mud", mud)
        case("planted_flat_value_FAILS", "VALUE_FLAT" in fails(CK.run(d, st, room=ROOM)[0]))
        dark = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "v"},
                {"op": "shape", "layer": "v", "id": "a", "shape": {"type": "ellipse", "c": [60, 60], "r": 35}, "fill": "dusk",
                 "shade": {"cel": 0.3}, "line": "inner"}]
        d2, st2 = mk(td, "dark", dark)
        f2 = fails(CK.run(d2, st2, room=ROOM)[0])
        case("planted_dark_on_dark_room_FAILS", {"SILHOUETTE_CONTRAST", "SILHOUETTE_LOCAL"} & f2, f2)
        thin = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "v"},
                {"op": "shape", "layer": "v", "id": "a", "shape": {"type": "ellipse", "c": [60, 20], "r": 10}, "fill": "cream", "line": None}]
        thin += [{"op": "stroke", "layer": "v", "id": f"leg{i}", "color": "cream", "weight": 1.0, "gesture": {"g": "line", "from": [60, 30], "to": [20 + 20 * i, 115]}} for i in range(5)]
        d3, st3 = mk(td, "thin", thin)
        case("planted_spindly_at_24px_FAILS", "SILHOUETTE_READ" in fails(CK.run(d3, st3, room="#ffffff", target_px=24)[0]))
        rs = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p", "kind": "raster", "palette_locked": True},
              {"op": "paint", "layer": "p", "brush": "round", "color": "plum", "size": 20, "gesture": {"g": "line", "from": [20, 60], "to": [100, 60]}},
              {"op": "paint", "layer": "p", "brush": "smudge", "size": 16, "gesture": {"g": "line", "from": [30, 40], "to": [60, 90]}}]
        d4, st4 = mk(td, "rpal", rs)
        L = st4.layer("p"); L.px = L.px.copy(); L.px[..., 1] = np.minimum(L.px[..., 1] + 0.5 * L.px[..., 3], L.px[..., 3])  # plant green
        L.touch()
        case("planted_raster_off_palette_FAILS", "PALETTE_OFF" in fails(CK.run(d4, st4, room="#ffffff")[0]))
        OPS.apply(st4, {"op": "palette_snap", "layer": "p"}, "snap")
        case("palette_snap_fixes", "PALETTE_OFF" not in fails(CK.run(d4, st4, room="#ffffff")[0]))
    guard("composition", comp)

    # ---------------------------------------------------------------- 7 raster engine + compositing
    def raster():
        d, st = mk(td, "rast", [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "p", "kind": "raster"}])
        for b in ("round", "soft", "oil", "watercolor", "dry", "pencil", "chalk"):
            OPS.apply(st, {"op": "paint", "layer": "p", "brush": b, "color": "plum", "gesture": {"g": "line", "from": [10, 20], "to": [110, 25]}}, b)
        a0 = float(st.layer("p").px[..., 3].sum())
        case("raster_brushes_paint", a0 > 500, a0)
        OPS.apply(st, {"op": "paint", "layer": "p", "brush": "eraser", "size": 12, "gesture": {"g": "line", "from": [10, 22], "to": [110, 22]}}, "er")
        case("eraser_removes", float(st.layer("p").px[..., 3].sum()) < a0 * 0.9)
        st.layer("p").lock_alpha = True; a1 = st.layer("p").px[..., 3].copy()
        OPS.apply(st, {"op": "paint", "layer": "p", "brush": "round", "color": "brass", "size": 30, "gesture": {"g": "line", "from": [0, 60], "to": [120, 60]}}, "la")
        case("lock_alpha_keeps_alpha", np.allclose(st.layer("p").px[..., 3], a1, atol=1e-4))
        a = np.zeros((4, 4, 4), np.float32); a[..., :] = [0.5, 0.5, 0.5, 1]; b = np.zeros_like(a); b[..., :] = [0.25, 0.25, 0.25, 0.5]
        m = R.blend_over(a, b, "multiply"); s = R.blend_over(a, b, "screen")
        case("blend_multiply_darker_screen_lighter", m[0, 0, 0] < 0.5 < s[0, 0, 0], (m[0, 0, 0], s[0, 0, 0]))
        d2, st2 = mk(td, "clip", [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "base"},
                                  {"op": "shape", "layer": "base", "id": "c", "shape": {"type": "ellipse", "c": [60, 60], "r": 20}, "fill": "plum", "line": None},
                                  {"op": "layer", "name": "top", "clip": True},
                                  {"op": "shape", "layer": "top", "id": "r", "shape": {"type": "rect", "xywh": [0, 0, 120, 120]}, "fill": "brass", "line": None}])
        pm = R.composite(st2)
        case("clip_to_layer_below", pm[0, 0, 3] < 0.01 and pm[120, 120, 3] > 0.99)
    guard("raster", raster)

    # ---------------------------------------------------------------- 8 doll, palette propagation, exports, timeline/onion
    def misc():
        import doll
        J, bones, hu = doll.pose((60, 80), 90, 6, {"arm_near_upper": -120})
        J2, _, _ = doll.pose((60, 80), 90, 6, {"arm_near_upper": -60})
        L1 = np.hypot(*np.subtract(J["el_n"], J["sh_n"])); L2 = np.hypot(*np.subtract(J2["el_n"], J2["sh_n"]))
        case("doll_keylib_joints_rigid_bones", {"pelvis", "neck", "crown", "sh_n", "wr_f", "an_n", "toe_f"} <= set(J) and abs(L1 - L2) < 1e-6 and J["el_n"] != J2["el_n"])
        d, st = mk(td, "pal", BALL)
        OPS.apply(st, {"op": "palette", "colors": {"brass": "#a0c040"}}, "p2")
        cols = {c for L in st.layers for it in L.items for _, c, _ in it["pieces"]}
        case("palette_edit_propagates", "#c8963c" not in cols and st.pal.get("brass") in cols)
        out = os.path.join(td, "x.psd"); r = EX.psd(st, out)
        v = r.get("verified_with_psd_tools")
        case("psd_layers_readback", isinstance(v, str) or (v["layers"] == len(r["layers"]) and v["names_match"]), v)
        svg, _ = EX.vector_svg(st, layered=False, rasters=False)
        case("vector_svg_pen_compatible", "<image" not in svg and "clipPath" not in svg and "<path" in svg)
        sj = os.path.join(td, "s.json"); EX.strokes(st, sj)
        S = json.load(open(sj))["strokes"]
        case("strokes_json_toonz_ctrl", S and all(len(p) == 3 for p in S[0]["ctrl"]), len(S))
        # timeline -> frames -> onion: a smooth bob passes; a planted pop FAILS
        def bob(name, ys):
            ops = [{"op": "palette", "colors": PAL}, {"op": "timeline", "frames": len(ys), "fps": 12},
                   {"op": "layer", "name": "b", "frame": 0},
                   {"op": "shape", "layer": "b", "id": "ball", "shape": {"type": "ellipse", "c": [60, ys[0]], "r": 14}, "fill": "plum"}]
            for k, y in enumerate(ys[1:], 1):
                ops.append({"op": "cel", "from": "b", "to": f"b@{k}", "frame": k, "transform": {"translate": [0, y - ys[0]]}})
            dd, ss = mk(td, name, ops)
            return EX.frames(ss, os.path.join(td, name + "_frames"), "svg", onion=True, name=name)["onion"]["result"]
        case("onion_smooth_cycle_PASS", bob("bob", [60, 54, 50, 48, 50, 54]) in ("PASS", "WARN"))
        case("planted_onion_pop_FAILS", bob("pop", [60, 58, 56, 20, 56, 58]) == "FAIL")
    guard("misc", misc)

    # ---------------------------------------------------------------- 10 MANUAL_SPEC P1 items in easel
    from shapely.geometry import Point as SP, LineString as SL, box as SB
    from shapely.ops import unary_union as UU
    base = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink"}]

    def spec_strokes():
        d, st = mk(td, "p1_strokes", base + [
            {"op": "stroke", "layer": "ink", "id": "ft", "gesture": {"g": "line", "from": [10, 20], "to": [90, 20], "pressure": [1, 1, 0.9, 0.5, 0.15], "tremor": 0},
             "follow_through": {"length": 12}},
            {"op": "stroke", "layer": "ink", "id": "nf", "gesture": {"g": "line", "from": [10, 40], "to": [90, 40], "pressure": "even", "tremor": 0},
             "follow_through": {"length": 12}},
            {"op": "stroke", "layer": "ink", "id": "pc", "post_correct": {"amount": 0.8, "sharp": 35},
             "gesture": {"g": "points", "points": [[10, 60], [50, 60], [50, 100]], "smooth": False, "tremor": 0.8}}])
        ft = st.find_item("ft")[1]["centre"][0]; nf = st.find_item("nf")[1]["centre"][0]
        case("easel_follow_through_extends_falling_stroke", ft[-1][0] > 93 and abs(nf[-1][0] - 90) < 1.0, (ft[-1], nf[-1]))
        pc = np.asarray(st.find_item("pc")[1]["centre"][0])
        case("easel_post_correct_keeps_corner", np.hypot(*(pc - [50, 60]).T).min() < 1.2, np.hypot(*(pc - [50, 60]).T).min())
        # vector magnet: a corner whose second line stops 2 units off the first line's END closes onto the end
        d2, st2 = mk(td, "p1_magnet", base + [
            {"op": "stroke", "layer": "ink", "id": "a", "gesture": {"g": "line", "from": [10, 10], "to": [60, 10], "tremor": 0}},
            {"op": "stroke", "layer": "ink", "id": "b", "gesture": {"g": "line", "from": [61.5, 11.5], "to": [61.5, 60], "tremor": 0}, "magnet": 3}])
        b0 = st2.find_item("b")[1]["centre"][0][0]
        case("easel_magnet_closes_corner_on_end", np.hypot(b0[0] - 60, b0[1] - 10) < 0.6, b0)
        # trim overshoots: a cross with 5-unit overshoots -> cut back to the crossings
        d3, st3 = mk(td, "p1_trim", base + [
            {"op": "stroke", "layer": "ink", "id": "h", "gesture": {"g": "line", "from": [5, 50], "to": [100, 50], "tremor": 0}},
            {"op": "stroke", "layer": "ink", "id": "v1", "gesture": {"g": "line", "from": [10, 20], "to": [10, 90], "tremor": 0}},
            {"op": "stroke", "layer": "ink", "id": "v2", "gesture": {"g": "line", "from": [95, 20], "to": [95, 90], "tremor": 0}}])
        before = SL(st3.find_item("h")[1]["centre"][0]).length
        OPS.apply(st3, {"op": "trim", "layer": "ink", "overshoot": 6}, "t")
        hc = st3.find_item("h")[1]["centre"][0]
        case("easel_trim_overshoot_to_intersection", abs(hc[0][0] - 10) < 0.6 and abs(hc[-1][0] - 95) < 0.6 and before > 90, (hc[0], hc[-1]))
        OPS.apply(st3, {"op": "trim", "layer": "ink", "at": [50, 50]}, "t2")
        left = [it for it in st3.layer("ink").items if it["id"] == "h"]
        case("easel_trim_at_removes_touched_segment", not left or SP(50, 50).distance(UU([g for g, _, _ in left[0]["pieces"]])) > 5,
             "segment between the two crossings removed")
        d4, st4 = mk(td, "p1_merge", base + [
            {"op": "stroke", "layer": "ink", "id": "m1", "gesture": {"g": "line", "from": [10, 30], "to": [50, 30], "tremor": 0}},
            {"op": "stroke", "layer": "ink", "id": "m2", "gesture": {"g": "line", "from": [51, 30.4], "to": [100, 30], "tremor": 0}}])
        OPS.apply(st4, {"op": "connect", "layer": "ink", "dist": 2, "merge": True}, "c")
        its = [it for it in st4.layer("ink").items]
        case("easel_connect_merge_one_stroke", len(its) == 1 and len(its[0]["centre"]) == 1, [it["id"] for it in its])
        OPS.apply(st4, {"op": "pinch", "target": its[0]["id"], "grab": [55, 30], "to": [55, 40], "fix": "both"}, "p")
        c = np.asarray(st4.find_item(its[0]["id"])[1]["centre"][0])
        case("easel_pinch_grab_drag", c[:, 1].max() > 39 and abs(c[0, 1] - 30) < 0.5 and abs(c[-1, 1] - 30) < 0.5, c[:, 1].max())
        w0 = st4.find_item(its[0]["id"])[1]["widths"][0][0]
        OPS.apply(st4, {"op": "rewidth", "target": its[0]["id"], "mode": "add", "amount": 1.5}, "w")
        case("easel_rewidth_add_rounds_tip", st4.find_item(its[0]["id"])[1]["widths"][0][0] >= w0 + 1.4)
        OPS.apply(st4, {"op": "fade", "target": its[0]["id"], "profile": [[0, 1], [1, 0.1]]}, "f")
        case("easel_fade_per_point_opacity", len({round(o, 2) for _, _, o in st4.find_item(its[0]["id"])[1]["pieces"]}) >= 4)
    guard("p1_strokes", spec_strokes)

    def spec_fill():
        # a U-shaped pocket 2.5 units wide inside a closed box: gap closing (6) swallows it; fill_narrow brings it back
        box = {"op": "stroke", "layer": "ink", "id": "box", "weight": 1.6, "gesture": {"g": "points", "points": [[20, 20], [100, 20], [100, 100], [20, 100]], "closed": True, "smooth": False, "tremor": 0, "pressure": "even"}}
        wall = {"op": "stroke", "layer": "ink", "id": "wall", "weight": 1.6, "gesture": {"g": "line", "from": [60, 20], "to": [60, 70], "tremor": 0, "pressure": "even"}, "taper": [0, 0]}
        wall2 = {"op": "stroke", "layer": "ink", "id": "wall2", "weight": 1.6, "gesture": {"g": "line", "from": [64, 20], "to": [64, 70], "tremor": 0, "pressure": "even"}, "taper": [0, 0]}
        bottom = {"op": "stroke", "layer": "ink", "id": "bot", "weight": 1.6, "gesture": {"g": "line", "from": [60, 70], "to": [64, 70], "tremor": 0, "pressure": "even"}, "taper": [0, 0]}
        lines = base + [box, wall, wall2, bottom]
        _, s1 = mk(td, "p1_narrow_off", lines + [{"op": "flats", "lineart": ["ink"], "close_gap": 6, "default": "cream"}])
        _, s2 = mk(td, "p1_narrow_on", lines + [{"op": "flats", "lineart": ["ink"], "close_gap": 6, "default": "cream", "fill_narrow": 4}])
        n1 = len(s1.layer("flats").items); n2 = len(s2.layer("flats").items)
        case("planted_narrow_swallowed_then_fill_narrow_restores", n2 == n1 + 1, (n1, n2))
        # grow to darkest pixel: no uncovered pixels between fill and ink
        dd, s3 = mk(td, "p1_dark", BALL[:4] + [{"op": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[60, 45, "brass"], [60, 80, "cream"]], "grow": "darkest"}])
        case("flats_grow_darkest_no_leftover", "FILL_LEFTOVER" not in fails(CK.run(dd, s3, room=ROOM)[0]))
        _, s4 = mk(td, "p1_enclose", BALL[:4] + [{"op": "flats", "lineart": ["ink"], "close_gap": 2.5, "enclose": [{"polygon": [[0, 0], [120, 0], [120, 120], [0, 120]], "color": "plum"}]}])
        case("flats_enclose_fills_all_inside", all(it.get("pieces") for it in s4.layer("flats").items) and len(s4.layer("flats").items) == 2)
        _, s5 = mk(td, "p1_vec", BALL[:4] + [{"op": "flats", "lineart": ["ink"], "boundary": "centreline", "close_gap": 2.5, "seeds": [[60, 45, "brass"], [60, 80, "cream"]]}])
        rv = s5.layer("flats").items
        case("flats_centreline_regions_exact", len(rv) == 2 and all(it.get("pieces") for it in rv) and abs(sum(it["area"] for it in rv) - math.pi * 34 * 34) < 0.05 * math.pi * 34 * 34,
             [(it["id"], it["area"]) for it in rv])
        draft = base + [{"op": "stroke", "layer": "ink", "id": "o", "gesture": {"g": "ellipse", "c": [60, 60], "r": 30}},
                        {"op": "layer", "name": "sketch", "kind": "vector", "draft": True},
                        {"op": "stroke", "layer": "sketch", "id": "split", "gesture": {"g": "line", "from": [20, 60], "to": [100, 60]}}]
        _, s6 = mk(td, "p1_draft", draft + [{"op": "flats", "lineart": ["ink", "sketch"], "close_gap": 2.5, "default": "cream"}])
        case("draft_layer_excluded_from_flats", len(s6.layer("flats").items) == 1 and any(p["code"] == "DRAFT_EXCLUDED" for p in s6.op_problems))
        nodraft = [dict(o, draft=False) if o.get("name") == "sketch" else o for o in draft]
        _, s7 = mk(td, "p1_nodraft", nodraft + [{"op": "flats", "lineart": ["ink", "sketch"], "close_gap": 2.5, "default": "cream"}])
        case("planted_sketch_as_lineart_splits_region", len(s7.layer("flats").items) == 2)
        case("draft_layer_not_exported", not s6.layer("sketch").export)
    guard("p1_fill", spec_fill)

    def spec_overflow_shading():
        two = BALL[:5]
        sh = {"op": "stroke", "layer": "hatch", "id": "h", "gesture": {"g": "line", "from": [40, 40], "to": [80, 75], "tremor": 0}, "weight": 3}
        _, s1 = mk(td, "p1_ovf", two + [{"op": "layer", "name": "hatch"}, dict(sh, anti_overflow="flats")])
        _, s2 = mk(td, "p1_ovf_planted", two + [{"op": "layer", "name": "hatch"}, sh])
        top = next(it["geom"] for it in s1.layer("flats").items if it.get("name") == "top").buffer(1.6)
        out1 = UU([g for g, _, _ in s1.find_item("h")[1]["pieces"]]).difference(top).area
        out2 = UU([g for g, _, _ in s2.find_item("h")[1]["pieces"]]).difference(top).area
        case("anti_overflow_stroke_stays_in_region", out1 < 0.5 and out2 > 20, (round(out1, 2), round(out2, 2)))
        _, s3 = mk(td, "p1_rovf", two + [{"op": "layer", "name": "paint", "kind": "raster"},
                   {"op": "paint", "layer": "paint", "brush": "round", "size": 12, "color": "plum", "anti_overflow": "flats", "gesture": {"g": "line", "from": [40, 40], "to": [80, 75], "tremor": 0}}])
        m = R.geom_mask(top, s3) > 0.5
        case("anti_overflow_raster_paint", float(s3.layer("paint").px[..., 3][~m].sum()) < 1.0)
        # shading assist
        _, s4 = mk(td, "p1_lv", BALL[:5] + [{"op": "shade", "source": "flats", "levels": [0.5, 0.32, 0.18, 0.08], "forms": {"b": ["top", "bottom"]}}])
        tones = {c for _, c, _ in s4.find_item("shade")[1]["pieces"]}
        case("shade_four_cel_levels", len(tones) == 8, len(tones))   # 4 levels x 2 region colours
        def shadow_x(light):
            _, s = mk(td, "p1_pt" + str(light["pos"][0]), BALL[:5] + [{"op": "shade", "source": "flats", "light": light, "forms": {"b": ["top", "bottom"]}}])
            return UU([g for g, _, _ in s.find_item("shade")[1]["pieces"]]).centroid.x
        lx, rx = shadow_x({"type": "point", "pos": [0, 60]}), shadow_x({"type": "point", "pos": [120, 60]})
        case("point_light_shadow_opposite_side", lx > 60 > rx, (lx, rx))
        _, s5 = mk(td, "p1_preset", BALL[:5] + [{"op": "shade", "source": "flats", "preset": "night"}])
        case("light_preset_applies_levels", len(s5.op_info.get("levels", [])) == 4 and s5.find_item("shade")[1]["pieces"], s5.op_info.get("levels"))
        a0 = UU([g for g, _, _ in s4.find_item("shade")[1]["pieces"]]).area
        _, s6 = mk(td, "p1_resp", BALL[:5] + [{"op": "shade", "source": "flats", "levels": [0.5, 0.32, 0.18, 0.08], "forms": {"b": ["top", "bottom"]}, "respect_lines": 0.8}])
        case("respect_lines_bends_terminator", UU([g for g, _, _ in s6.find_item("shade")[1]["pieces"]]).area > a0 + 5)
        # raster grain: canvas-fixed paper vs per-stamp; edge-only grain keeps the core solid
        def grain(tex, name):
            _, s = mk(td, name, base[:1] + [{"op": "layer", "name": "a", "kind": "raster"}, {"op": "layer", "name": "b", "kind": "raster"},
                      {"op": "paint", "layer": "a", "brush": {"base": "round", "hardness": 1.0, "texture": tex, "size_effector": None, "taper": None}, "size": 20, "color": "plum", "gesture": {"g": "line", "from": [10, 60], "to": [80, 60], "tremor": 0, "pressure": "even"}},
                      {"op": "paint", "layer": "b", "brush": {"base": "round", "hardness": 1.0, "texture": tex, "size_effector": None, "taper": None}, "size": 20, "color": "plum", "gesture": {"g": "line", "from": [40, 60], "to": [110, 60], "tremor": 0, "pressure": "even"}}])
            A = s.layer("a").px[..., 3]; B = s.layer("b").px[..., 3]; win = (slice(110, 130), slice(100, 140))
            return float(np.corrcoef(A[win].ravel(), B[win].ravel())[0, 1]), A
        cp, _ = grain({"density": 0.6, "holes": True}, "p1_gp"); cs, _ = grain({"density": 0.6, "holes": True, "per_stamp": True}, "p1_gs")
        # per-stamp grain moves with each dab, so overlapping dabs fill each other's holes (CSP per-plot build-up)
        case("raster_grain_canvas_fixed_vs_per_stamp", cp > 0.8 and (np.isnan(cs) or cs < cp - 0.2), (round(cp, 3), cs))
        _, Aall = grain({"density": 0.6, "holes": True}, "p1_ga"); _, Aedge = grain({"density": 0.6, "holes": True, "mode": "edge"}, "p1_ge")
        core = (slice(116, 124), slice(40, 140))
        case("raster_grain_edge_mode_solid_core", Aedge[core].std() < 0.02 and Aall[core].std() > 0.1, (round(float(Aedge[core].std()), 3), round(float(Aall[core].std()), 3)))
        a = np.zeros((2, 2, 4), np.float32); a[0, 0] = [0.5, 0, 0, 0.5]; b = np.zeros_like(a); b[...] = [0, 0, 1, 1]
        bh = R.blend_over(a, b, "behind")
        case("blend_behind_paints_under", abs(bh[0, 0, 2] - 0.5) < 1e-6 and bh[1, 1, 2] == 1.0)
    guard("p1_overflow_shading", spec_overflow_shading)

    # ---------------------------------------------------------------- 11 figures (NOTES_characters P1/P2)
    import figure as FG
    from core import pen
    from shapely.geometry import Point
    def Pk(*a, **k): return dict(code=a[0], where=a[1], detail=a[2], fix=a[3], severity=a[4] if len(a) > 4 else "WARN")
    good_pose = {"root": [168, 244], "hu": 49, "style": "hero", "build": "heroine", "facing": 1, "ground_y": 400,
                 "gesture": {"pts": [[150, 62], [180, 196], [228, 392]]}, "foreshorten": {"upper_arm_n": 0.62},
                 "angles": {"pelvis_tilt": -6, "shoulder_tilt": 22, "head": -98, "foot_near": 183, "foot_far": 6, "arm_near_upper": 98, "arm_near_lower": -84},
                 "ik": {"an_n": [106, 389], "bend_an_n": 1, "an_f": [226, 390], "bend_an_f": 1, "wr_f": [198, 244], "bend_wr_f": -1}}

    def figs():
        F = FG.pose(good_pose); J = F["joints"]
        pr, s = FG.pose_checks(J, F["meta"], Pk); codes_ = {p["code"] for p in pr}
        case("pose_good_guard_stance_passes", not ({"BALANCE", "CONTRAPPOSTO", "SYMMETRY_STIFF", "GESTURE_STRAIGHT", "CONTACT"} & codes_), (codes_, s))
        case("ik_reaches_target", np.hypot(J["an_n"][0] - 106, J["an_n"][1] - 389) < 0.5)
        stiff = {"root": [160, 230], "hu": 49, "style": "hero", "facing": 1, "ground_y": 400,
                 "angles": {"arm_near_upper": 100, "arm_near_lower": 100, "arm_far_upper": 80, "arm_far_lower": 80,
                            "leg_near_upper": 92, "leg_near_lower": 90, "leg_far_upper": 88, "leg_far_lower": 90, "foot_near": 180, "foot_far": 0}}
        F2 = FG.pose(stiff); c2 = {p["code"] for p in FG.pose_checks(F2["joints"], F2["meta"], Pk)[0]}
        case("planted_paper_doll_WARNs", {"SYMMETRY_STIFF", "GESTURE_STRAIGHT", "CONTRAPPOSTO"} <= c2, c2)
        lean = dict(good_pose, root=[60, 244], gesture=None, ik={"an_n": [180, 389], "an_f": [226, 390], "bend_an_n": 1, "bend_an_f": 1})
        F3 = FG.pose(lean); p3 = [p for p in FG.pose_checks(F3["joints"], F3["meta"], Pk)[0] if p["code"] == "BALANCE"]
        case("planted_off_balance_FAILS", p3 and p3[0]["severity"] == "FAIL", p3)
        poly, o, i = FG.limb_polygon((0, 0), (0, 60), "upper_arm", 49, (40, 30))
        cap = pen.tube([(0, 0), (0, 60)], [20, 20])[0]; cb = list(cap.exterior.coords)
        oc = [c for c in cb if c[0] > 0.1][:20]; ic = [c for c in cb if c[0] < -0.1][:20]
        case("limb_contours_asymmetric", not FG.limb_symmetric(o, i, (0, 0), (0, 60)))
        case("planted_capsule_is_LIMB_SYMMETRIC", FG.limb_symmetric([(10, y) for y in range(0, 60, 5)], [(-10, y) for y in range(0, 60, 5)], (0, 0), (0, 60)))
        fx = FG.face({"at": [100, 100], "hu": 50, "yaw": -30, "style": "simple", "type": "heroine"})
        near = fx["shapes"]["eye_white_r"].area; far = fx["shapes"]["eye_white_l"].area
        case("face_far_eye_foreshortened", far < near * 0.95 and "mouth_c" in fx["anchors"], (far, near))
        ex = FG.face({"at": [100, 100], "hu": 50, "style": "exaggerated"})["anchors"]["eye_l"][1]
        rl = FG.face({"at": [100, 100], "hu": 50, "style": "real"})["anchors"]["eye_l"][1]
        case("face_style_moves_eye_line", ex > rl + 3, (ex, rl))
        sk = pen.ellipse(100, 100, 20, 25)
        m0, _, tips = FG.hair({"hu": 50, "volume": 0.12, "mass": [[80, 90], [150, 120], [170, 200], [140, 160], [100, 120]], "tufts": 9}, sk)
        case("hair_tufts_never_split_mass", len(pen._polys(m0)) == 1 and len(tips) >= 3, len(tips))
        fl = FG.folds_for(J, F["meta"], Point(J["el_f"]).buffer(30), ["el_f"], "soft")
        case("folds_wedges_at_bent_elbow_max_4", 1 <= sum(1 for _, k in fl if k == "v") / 2 <= 4, [k for _, k in fl])
        case("proportion_chibi_shrinks_legs_not_torso", FG.STYLES["chibi"]["chest"] / FG.STYLES["hero"]["chest"] > FG.STYLES["chibi"]["thigh"] / FG.STYLES["hero"]["thigh"] * 1.5)
    guard("figures", figs)

    def fig_doc():
        ops = [{"op": "palette", "colors": dict(PAL, skin="#f2cdb8", vest="#1f838a", pants="#4d4672")},
               dict(good_pose, op="figure", name="k", layer="pose"),
               {"op": "layer", "name": "body"}, {"op": "torso", "figure": "k", "layer": "body", "id": "torso", "fill": "skin"},
               {"op": "limb", "figure": "k", "bone": "upper_arm_n", "layer": "body", "id": "ua", "fill": "skin", "flex": 0.8},
               {"op": "limb", "figure": "k", "bone": "forearm_n", "layer": "body", "id": "fa", "fill": "skin"},
               {"op": "face", "figure": "k", "name": "k", "layer": "face", "head_layer": "body", "yaw": -20},
               {"op": "hair", "layer": "hairL", "id": "hair", "skull": "k", "volume": 0.12, "fill": "plum"},
               {"op": "forms_to_flats", "layer": "flats", "sources": ["body", "hairL"]},
               {"op": "ink_forms", "layer": "ink", "sources": ["body", "hairL"]},
               {"op": "spot_blacks", "source": "flats", "regions": ["hair"], "amount": 0.3, "drop_detail": ["face_ink"]}]
        d, st = mk(td, "p1_fig", ops, w=320, h=420)
        runs = [it for it in st.layer("ink").items if it["id"] == "ink_ua"]
        kicked = any(len(w) > 8 and max(w[0], w[-1]) > float(np.median(w)) * 1.15 for it in runs for w in it["widths"])
        case("ink_forms_occlusion_kick_at_t_junction", kicked)
        case("forms_to_flats_regions", {"torso", "ua", "fa", "hair"} <= {it["id"] for it in st.layer("flats").items})
        case("spot_blacks_paint_black_masses", st.layer("blacks").items and st.layer("blacks").items[0]["pieces"])
        probs, stats = CK.run(d, st, room="#cfc6b8", target_px=128)
        case("figure_doc_reports_pose_stats", "pose_k" in stats, list(stats)[:8])
    guard("fig_doc", fig_doc)

    # ---------------------------------------------------------------- 12 inking lints, hatch ladder, effects, horror
    def inking():
        # TIP_BLUNT + LINE_FAMILY_MONO: 10 free, blunt, even strokes
        ops = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "ink"}]
        ops += [{"op": "stroke", "layer": "ink", "id": f"e{i}", "family": "even", "weight": 2.0, "gesture": {"g": "line", "from": [10 + 10 * i, 10], "to": [14 + 10 * i, 60], "tremor": 0}} for i in range(10)]
        d, st = mk(td, "p1_blunt", ops)
        cs = {p["code"] for p in CK.run(d, st, room="#ffffff")[0]}
        case("planted_blunt_even_strokes_WARN_TIP_BLUNT_and_MONO", {"TIP_BLUNT", "LINE_FAMILY_MONO"} <= cs, cs)
        ops2 = [o if o["op"] != "stroke" else dict(o, family="taper") for o in ops]
        ops2 = ops2[:2] + ops2[2:7] + [dict(o, family="even", id=o["id"] + "x", gesture=dict(o["gesture"], **{"from": [o["gesture"]["from"][0], 70], "to": [o["gesture"]["to"][0] + 30, 100]}), magnet=40) for o in ops[2:6]]
        d2, st2 = mk(td, "p1_taper", ops2)
        cs2 = {p["code"] for p in CK.run(d2, st2, room="#ffffff")[0]}
        case("tapered_mixed_strokes_pass_tip_and_family", not ({"TIP_BLUNT", "LINE_FAMILY_MONO"} & cs2), cs2)
        # LINE_LIGHT_SIDE: an even-width ring silhouette vs pen's light-weighted outline
        ring = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "v"},
                {"op": "shape", "layer": "v", "id": "b", "shape": {"type": "ellipse", "c": [60, 60], "r": 40}, "fill": "cream", "line": None},
                {"op": "layer", "name": "ink"},
                {"op": "stroke", "layer": "ink", "id": "o", "weight": 4.0, "family": "even", "gesture": {"g": "ellipse", "c": [60, 60], "r": [40, 40], "tremor": 0, "pressure": "even", "speed": "even"}}]
        d3, st3 = mk(td, "p1_lightside", ring)
        p3, s3 = CK.run(d3, st3, room="#ffffff")
        case("planted_even_outline_WARN_LINE_LIGHT_SIDE", "LINE_LIGHT_SIDE" in {p["code"] for p in p3}, s3.get("line_shadow_lit_ratio"))
        d4, st4 = mk(td, "p1_lightside_ok", ring[:3] + [{"op": "layer", "name": "ink"}, {"op": "outline", "layer": "ink", "source": ["v"], "items": ["b"], "weight": 4.0}])
        p4, s4 = CK.run(d4, st4, room="#ffffff")
        case("outline_op_heavier_on_shadow_side", "LINE_LIGHT_SIDE" not in {p["code"] for p in p4}, s4.get("line_shadow_lit_ratio"))
        # hatch value ladder + HATCH_SCALE
        hl = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "h"},
              {"op": "stroke", "layer": "h", "id": "hv", "weight": 1.0, "gesture": {"g": "hatch", "region": {"shape": {"type": "rect", "xywh": [10, 10, 100, 100]}}, "value": 0.45}}]
        d5, st5 = mk(td, "p1_hatch", hl)
        p5, s5 = CK.run(d5, st5, room="#ffffff", target_px=40)
        case("planted_dense_hatch_at_40px_FAILS_HATCH_SCALE", any(p["code"] == "HATCH_SCALE" and p["severity"] == "FAIL" for p in p5), s5.get("hatch_px"))
        p6, s6 = CK.run(d5, st5, room="#ffffff", target_px=400)
        case("hatch_ladder_renders_near_value", not any(p["code"] == "HATCH_SCALE" for p in p6), s6.get("hatch_value"))
        # effects
        rng = np.random.default_rng(1)
        import fx as FX
        from shapely.geometry import box as _box
        ls = FX.speedlines(_box(0, 0, 200, 120), 10, 60, rng)
        tr, span = FX._groups(60, (3, 8), (1.5, 3.0), np.random.default_rng(2)); gaps = np.diff(tr)
        case("speedlines_come_in_bundles_with_gaps", len(ls) > 30 and gaps.max() > 2.0 * np.median(gaps))
        fls = FX.focuslines((100, 100), 40, 200, 80, rng)
        case("focuslines_centre_stays_empty", min(np.hypot(p[0][2][0] - 100, p[0][2][1] - 100) for p in fls) > 40 * 0.7)
        b = FX.burst((100, 100), (20, 50), 11, rng); r = np.hypot(*(np.asarray(b.exterior.coords) - 100).T)
        case("burst_spikes_uneven", b.area > 0 and np.std(r) > 3)
        fg = FX.fog_bands(_box(0, 0, 120, 60), 3, 0.6, 4, 2)
        case("fog_quantised_bands", 1 <= len(fg) <= 3 and all(g.area > 0 for g, _ in fg))
        import gestures as GS_
        dd, sst = mk(td, "p1_build", [{"op": "palette", "colors": PAL}])
        bl = GS_.build({"g": "build", "points": [[0, 0], [60, 20], [120, 0]], "count": 4}, sst, None, None, 3)
        case("build_gesture_overlapping_strokes", 3 <= len(bl) <= 5)
    guard("inking", inking)

    def horror():
        base = [{"op": "palette", "colors": dict(PAL, wall="#2b2331", glass="#1b2a46", ghostc="#e6f3ff", eyes="#f2f6c8")},
                {"op": "layer", "name": "wall"}, {"op": "shape", "layer": "wall", "id": "wall", "shape": {"type": "rect", "xywh": [0, 0, 120, 120]}, "fill": "wall", "line": None},
                {"op": "layer", "name": "win"}, {"op": "shape", "layer": "win", "id": "glass", "shape": {"type": "rect", "xywh": [30, 20, 60, 70]}, "fill": "glass", "line": None},
                {"op": "layer", "name": "bars"}, {"op": "shape", "layer": "bars", "id": "bar", "shape": {"type": "rect", "xywh": [58, 20, 4, 70]}, "fill": "plum", "line": None}]
        G = {"op": "ghost", "layer": "g", "id": "gh", "shape": {"type": "ellipse", "c": [60, 55], "r": [18, 28]}, "color": "ghostc", "alpha": 0.45, "halo": 0}
        d, st = mk(td, "p1_ghost", base + [G, {"op": "layer_move", "name": "g", "below": "bars"}])
        p, s = CK.run(d, st, room="#1a1520")
        case("ghost_is_see_through", "GHOST_SEE_THROUGH" not in {x["code"] for x in p}, s.get("ghost_see_through"))
        opaque = [{"op": "palette", "colors": dict(PAL, wall="#2b2331", glass="#1b2a46", ghostc="#e6f3ff")}] + base[1:5] + [
            {"op": "layer", "name": "tex"}] + [{"op": "stroke", "layer": "tex", "id": f"t{i}", "color": "cream", "weight": 1.2, "gesture": {"g": "line", "from": [32, 24 + 6 * i], "to": [88, 26 + 6 * i], "tremor": 0}} for i in range(10)] + [
            {"op": "layer", "name": "g2"}, {"op": "shape", "layer": "g2", "id": "blob", "shape": {"type": "ellipse", "c": [60, 55], "r": [18, 28]}, "fill": "ghostc", "line": None, "form": False}]
        d2, st2 = mk(td, "p1_ghost_opaque", opaque)
        it = st2.find_item("blob")[1]; it["ghost"] = True
        p2, s2 = CK.run(d2, st2, room="#1a1520")
        case("planted_opaque_ghost_FAILS_SEE_THROUGH", "GHOST_SEE_THROUGH" in {x["code"] for x in p2 if x["severity"] == "FAIL"}, s2.get("ghost_see_through"))
        try:
            mk(td, "p1_anom_bright", [{"op": "palette", "colors": dict(PAL, eyes="#f2f6c8", light="#f0ecd8")}, {"op": "layer", "name": "w"},
                                      {"op": "shape", "layer": "w", "id": "lit", "shape": {"type": "rect", "xywh": [0, 0, 60, 120]}, "fill": "light", "line": None},
                                      {"op": "shape", "layer": "w", "id": "dark", "shape": {"type": "rect", "xywh": [60, 0, 60, 120]}, "fill": "ink", "line": None},
                                      {"op": "anomaly", "anchor": {"shape": {"type": "rect", "xywh": [5, 40, 40, 40]}}, "kind": "eyes", "size": 14, "color": "eyes"}])
            case("planted_anomaly_on_lit_wall_REFUSED", False)
        except BadOp: case("planted_anomaly_on_lit_wall_REFUSED", True)
        d3, st3 = mk(td, "p1_anom_dark", [{"op": "palette", "colors": dict(PAL, eyes="#f2f6c8", light="#f0ecd8")}, {"op": "layer", "name": "w"},
                                          {"op": "shape", "layer": "w", "id": "lit", "shape": {"type": "rect", "xywh": [0, 0, 60, 120]}, "fill": "light", "line": None},
                                          {"op": "shape", "layer": "w", "id": "dark", "shape": {"type": "rect", "xywh": [60, 0, 60, 120]}, "fill": "ink", "line": None},
                                          {"op": "anomaly", "anchor": {"shape": {"type": "rect", "xywh": [65, 40, 40, 40]}}, "kind": "eyes", "size": 14, "color": "eyes"}])
        case("anomaly_in_dark_anchor_placed", any(it.get("anomaly") for L in st3.layers for it in L.items))
        bright = [{"op": "palette", "colors": dict(PAL, day="#f4efe0")}, {"op": "layer", "name": "w"},
                  {"op": "shape", "layer": "w", "id": "day", "shape": {"type": "rect", "xywh": [0, 0, 120, 120]}, "fill": "day", "line": None},
                  {"op": "forms_to_flats", "layer": "flats", "sources": ["w"]},
                  {"op": "shade", "source": "flats", "light": {"type": "point", "pos": [60, 110]}, "levels": [0.3]}]
        d4, st4 = mk(td, "p1_midday", bright)
        c4 = {x["code"]: x["severity"] for x in CK.run(d4, st4, room="#1a1520", mood="horror")[0]}
        case("planted_midday_horror_FAILS_VALUE_KEY", c4.get("VALUE_KEY") == "FAIL", c4)
        case("planted_sourceless_point_light_FAILS", c4.get("HORROR_LIGHT_SOURCE") == "FAIL", c4)
        sb = [{"op": "palette", "colors": PAL}, {"op": "layer", "name": "v"},
              {"op": "shape", "layer": "v", "id": "solid", "shape": {"type": "ellipse", "c": [60, 60], "r": 45}, "fill": "ink", "line": None}]
        d5, st5 = mk(td, "p1_allblack", sb)
        case("planted_all_black_WARN_SPOT_BLACKS", "SPOT_BLACKS" in {x["code"] for x in CK.run(d5, st5, room="#ffffff", mood="dramatic")[0]})
        grey = [{"op": "palette", "colors": {"ink": "#1d1520", "mid": "#8a8478"}}, {"op": "layer", "name": "v"},
                {"op": "shape", "layer": "v", "id": "g", "shape": {"type": "ellipse", "c": [60, 60], "r": 45}, "fill": "mid", "line": None}]
        d6, st6 = mk(td, "p1_grey_horror", grey)
        case("planted_flat_grey_horror_WARN_SPOT_BLACKS", "SPOT_BLACKS" in {x["code"] for x in CK.run(d6, st6, room="#ffffff", mood="horror")[0]})
    guard("horror", horror)

    # ---------------------------------------------------------------- 13 weapons, grips, props, folds, anime preset (NOTES_costumes_weapons)
    def costume_weapons():
        import weapons as WP, figure as FG
        W = WP.build({"axis": [[0, 0], [0, 200]], "parts": [{"part": "pommel", "len": 0.05, "width": 0.03}, {"part": "grip", "len": 0.2, "width": 0.025},
                     {"part": "guard", "len": 0.03, "span": 0.25}, {"part": "blade", "len": 0.72, "width": [0.04, 0.035, 0.0], "fuller": {"from": 0.1, "to": 0.6}}]})
        case("weapon_parts_on_one_axis_with_bands", [p["kind"] for p in W["parts"]] == ["pommel", "grip", "guard", "blade"] and len(W["bands"]) >= 2 and W["lines"]["bevel"] and W["lines"]["fuller"])
        pal = dict(PAL, skin="#f2cdb8", steel="#9aa3ad", leather="#7a4a2c", brass="#c8963c")
        base = [{"op": "palette", "colors": pal}, dict(good_pose, op="figure", name="k", layer="pose"), {"op": "layer", "name": "body"},
                {"op": "torso", "figure": "k", "layer": "body", "id": "torso", "fill": "skin"}]
        def sword(**kw):
            parts = [{"part": "pommel", "len": 0.05, "width": 0.028, "material": "brass", "color": "brass"},
                     {"part": "grip", "len": 0.2, "width": kw.get("gw", 0.027), "material": "leather_wrap", "color": "leather", "wrap": "spiral"},
                     {"part": "guard", "len": 0.03, "span": 0.25, "material": "brass", "color": "brass"},
                     {"part": "blade", "len": 0.72, "width": [kw.get("bw", 0.04), kw.get("bw", 0.04) * 0.9, 0.0], "material": "steel", "color": "steel"}]
            return {"op": "weapon", "layer": "weapon", "id": "sw", "attach": {"figure": "k", "grips": [{"hand": "f", "at": kw.get("at", 0.15)}], "dir": -60, "length": 170},
                    "parts": parts, "edge_color": kw.get("edge", "steel.highlight")}
        d, st = mk(td, "cw_good", base + [sword()], w=320, h=420)
        p, s = CK.run(d, st, room="#cfc6b8", target_px=128); cs = {x["code"] for x in p}
        case("good_sword_grip_fits", not ({"GRIP_DIAMETER", "GRIP_SEAT", "GRIP_THROUGH"} & cs), (cs, s.get("props")))
        d2, st2 = mk(td, "cw_fat", base + [sword(gw=0.06)], w=320, h=420)
        case("planted_fat_grip_FAILS_GRIP_DIAMETER", any(x["code"] == "GRIP_DIAMETER" and x["severity"] == "FAIL" for x in CK.run(d2, st2, room="#cfc6b8")[0]))
        d3, st3 = mk(td, "cw_blade", base + [sword(at=0.6)], w=320, h=420)
        case("planted_hand_on_blade_FAILS_GRIP_SEAT", any(x["code"] == "GRIP_SEAT" and x["severity"] == "FAIL" for x in CK.run(d3, st3, room="#cfc6b8")[0]))
        d4, st4 = mk(td, "cw_through", base + [sword(), {"op": "layer_move", "name": "hand_front", "below": "weapon"}], w=320, h=420)
        case("planted_handle_over_fingers_FAILS_GRIP_THROUGH", any(x["code"] == "GRIP_THROUGH" for x in CK.run(d4, st4, room="#cfc6b8")[0]))
        d5, st5 = mk(td, "cw_thin", base + [sword(bw=0.004)], w=320, h=420)
        case("planted_needle_blade_FAILS_PROP_MIN_WIDTH", any(x["code"] == "PROP_MIN_WIDTH" and x["severity"] == "FAIL" for x in CK.run(d5, st5, room="#cfc6b8", target_px=48)[0]))
        d6, st6 = mk(td, "cw_edge", base + [sword(edge="steel.shadow")], w=320, h=420)
        case("planted_invisible_edge_WARN_EDGE_HIGHLIGHT_READ", "EDGE_HIGHLIGHT_READ" in {x["code"] for x in CK.run(d6, st6, room="#cfc6b8", target_px=128)[0]})
        merge = base + [{"op": "layer", "name": "bg"}, {"op": "shape", "layer": "bg", "id": "slab", "shape": {"type": "rect", "xywh": [60, 60, 200, 260]}, "fill": "steel", "line": None},
                        {"op": "layer_move", "name": "bg", "bottom": True}, dict(sword(), parts=[dict(p, color="steel", material="steel") for p in sword()["parts"]])]
        d7, st7 = mk(td, "cw_merge", merge, w=320, h=420)
        case("planted_prop_on_same_colour_WARN_PROP_MERGE", "PROP_MERGE" in {x["code"] for x in CK.run(d7, st7, room="#cfc6b8", target_px=128)[0]})
        F = FG.pose(good_pose); J = F["joints"]
        fl = FG.folds_for(J, F["meta"], Point(J["el_f"]).buffer(60), ["el_f", {"pull": ["sh_f", "el_f"], "n": 2}], "soft")
        case("folds_v_on_concave_side_and_pull_lines", sum(1 for _, k in fl if k == "v") in (2, 4, 6) and sum(1 for _, k in fl if k == "pull") >= 1, [k for _, k in fl])
        ops_f = base + [{"op": "limb", "figure": "k", "bone": "upper_arm_f", "layer": "body", "id": "ua", "fill": "skin"},
                        {"op": "folds", "figure": "k", "garment": "ua", "pins": ["el_f", {"pull": ["sh_f", "el_f"], "peak": list(np.asarray(J["sh_f"]) + (np.asarray(J["el_f"]) - np.asarray(J["sh_f"])) * 0.5), "n": 2, "overshoot": 1.6}], "layer": "fl", "id": "f1"}]
        d8, st8 = mk(td, "cw_pull", ops_f, w=320, h=420)
        case("planted_pull_past_peak_WARN_PULL_OVERSHOOT", "PULL_OVERSHOOT" in {x["code"] for x in CK.run(d8, st8, room="#cfc6b8")[0]})
        lam = WP.armor_plate((50, 50), 30, 4, 12)
        case("armor_lames_overlap_in_order", len(lam) == 4 and lam[0][0].intersects(lam[1][0]))
        r = LK.render_view(d8, st8, "turnaround", os.path.join(td, "turn.png"))
        case("look_turnaround_renders", os.path.exists(r["png"]))
        d9, st9 = mk(td, "cw_anime", [{"op": "palette", "colors": pal}, {"op": "style", "name": "anime"}, dict(good_pose, op="figure", name="a", layer="pose", style=None, build=None),
                                      {"op": "face", "figure": "a", "name": "a", "layer": "face", "head_layer": "body"}], w=320, h=420)
        case("anime_preset_weights_proportions_eyes", st9.weights["outer"] < 2.5 and st9.figures["a"]["meta"]["style"] == "anime" and any(it["id"].startswith("a_lash") for it in st9.layer("face").items),
             (st9.weights, st9.figures["a"]["meta"]["style"]))
    guard("costume_weapons", costume_weapons)

    # ---------------------------------------------------------------- 14 Harold Speed fundamentals (speed.py, WARN only)
    def speed_fund():
        import speed as SP, gestures as GS
        codes = lambda ps: {p["code"] for p in ps}
        rect = lambda i, x, y, w, h, f: {"op": "shape", "layer": "s", "id": i, "shape": {"type": "rect", "xywh": [x, y, w, h]}, "fill": f, "line": None}
        pal = {"ink": "#1d1520", "lt": "#e8dcc4", "md": "#8a7a6a", "dk": "#3a2a2a"}
        PS = [{"op": "palette", "colors": pal}, {"op": "layer", "name": "s", "kind": "vector"}]
        # measles: a checkerboard of small value spots vs two big masses
        spots = PS + [rect(f"c{i}_{j}", 10 + i * 12.5, 10 + j * 12.5, 12.5, 12.5, ("lt", "md", "dk")[(i + 2 * j) % 3]) for i in range(8) for j in range(8)]
        d1, s1 = mk(td, "sp_measles", spots)
        calm = PS + [rect("a", 10, 10, 100, 62, "md"), rect("b", 10, 72, 100, 38, "dk"), rect("c", 30, 24, 30, 30, "lt")]
        d2, s2 = mk(td, "sp_calm", calm)
        p1, _ = SP.value_masses(R.composite(s1), "#ffffff"); p2, _ = SP.value_masses(R.composite(s2), "#ffffff")
        case("planted_measles_WARN_VALUE_MASSES", "VALUE_MASSES" in codes(p1) and not any(p["where"] == "subject" for p in p2), (codes(p1), [p["detail"][:60] for p in p2]))
        pr, _ = CK.run(d1, s1, room="#ffffff", ignore=["VALUE_GROUPING"])
        case("VALUE_GROUPING_alias_ignores_VALUE_MASSES", "VALUE_MASSES" not in codes(pr))
        # cut-out: one flat shape with hard edges all round
        _, sx = mk(td, "sp_cut", PS + [{"op": "shape", "layer": "s", "id": "cut", "shape": {"type": "ellipse", "c": [60, 60], "r": [40, 48]}, "fill": "dk", "line": None}])
        pe, se = SP.edges(R.composite(sx), "#ffffff")
        case("planted_cutout_WARN_EDGE_MONO", "EDGE_MONO" in codes(pe), se)
        # compass arc vs Speed arc
        circ = [(60 + 40 * math.cos(t), 60 + 40 * math.sin(t)) for t in np.linspace(0, 1.6 * math.pi, 120)]
        good_arc = GS.dense_arc((60, 60), 40, 0, 288, k=120)
        bad_r = [r for r in SP.curvature_runs(circ) if r["cv"] < SP.SPEED_CAL["circ_cv"]]
        ok_r = [r for r in SP.curvature_runs(good_arc) if r["cv"] < SP.SPEED_CAL["circ_cv"]]
        case("planted_compass_arc_CURVE_CIRCULAR_vs_arc_bias", bad_r and not ok_r, (bad_r[:1], ok_r[:1]))
        # identical, equally spaced shapes
        dots = PS + [{"op": "shape", "layer": "s", "id": f"d{i}", "shape": {"type": "ellipse", "c": [14 + i * 13, 60], "r": [5, 5]}, "fill": "dk", "line": None} for i in range(8)]
        d3, s3 = mk(td, "sp_repeat", dots)
        pr3, _ = SP.repeat_family(s3)
        case("planted_identical_equal_spacing_WARN_REPEAT", "REPEAT" in codes(pr3) and all("PATTERN_REPEAT" in p.get("aliases", []) for p in pr3))
        # dead symmetry (organic only)
        yy, xx = np.mgrid[0:120, 0:120]; blob = (((xx - 60) / 30.0) ** 2 + ((yy - 60) / 45.0) ** 2 < 1).astype(np.float32)
        pm = np.dstack([blob * 0.3] * 3 + [blob])
        case("planted_mirror_figure_WARN_SYMMETRY_DEAD", "SYMMETRY_DEAD" in codes(SP.symmetry_dead(pm, True)[0]) and not SP.symmetry_dead(pm, False)[0])
        # rhythm: lines that hand on vs disconnected sticks; a right-angle crossing
        def ln(i, pts, smooth=True):
            pts = [q for a_, b_ in zip(pts, pts[1:]) for q in (a_, [(a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2])] + [pts[-1]] if len(pts) == 2 else pts
            return {"op": "stroke", "layer": "ink", "id": i, "gesture": {"g": "points", "points": pts, "smooth": smooth}}
        flow = [{"op": "palette", "colors": pal}, {"op": "layer", "name": "ink", "kind": "vector"},
                ln("f1", [[10, 100], [30, 70], [55, 55]]), ln("f2", [[55, 55], [80, 42], [105, 20]]), ln("f3", [[20, 110], [60, 95], [100, 60]]), ln("f4", [[100, 60], [108, 40], [110, 15]])]
        sticks = [{"op": "palette", "colors": pal}, {"op": "layer", "name": "ink", "kind": "vector"},
                  ln("s1", [[10, 20], [40, 20]]), ln("s2", [[70, 40], [70, 75]]), ln("s3", [[15, 100], [45, 85]]), ln("s4", [[85, 100], [110, 110]])]
        cross = [{"op": "palette", "colors": pal}, {"op": "layer", "name": "ink", "kind": "vector"},
                 ln("x1", [[10, 60], [110, 60]]), ln("x2", [[60, 10], [60, 110]]), ln("x3", [[10, 112], [110, 104]])]
        rf = SP.rhythm(mk(td, "sp_flow", flow)[1])[:2]; rs = SP.rhythm(mk(td, "sp_sticks", sticks)[1])[:2]; rx = SP.rhythm(mk(td, "sp_cross", cross)[1], (100, 100))[:2]
        case("planted_sticks_WARN_RHYTHM_CONTINUITY_flow_passes", "RHYTHM_CONTINUITY" in codes(rs[0]) and "RHYTHM_CONTINUITY" not in codes(rf[0]), (rf[1], rs[1]))
        case("planted_right_angle_cross_WARN_CROSS_HARSH", "CROSS_HARSH" in codes(rx[0]) and "CROSS_HARSH" not in codes(rf[0]), rx[1])
        # shadow mud: deep tone at the far edge vs `core`
        disc = [{"op": "palette", "colors": {"ink": "#1d1520", "clay": {"base": "#c08a5a", "shadow": "#7a4a30"}}}, {"op": "layer", "name": "ink", "kind": "vector"},
                {"op": "stroke", "layer": "ink", "id": "o", "gesture": {"g": "ellipse", "c": [60, 60], "r": [40, 44]}},
                {"op": "flats", "layer": "flats", "lineart": ["ink"], "seeds": [[60, 60, "clay", "body"]]}]
        _, sm = mk(td, "sp_mud", disc + [{"op": "shade", "source": "flats", "levels": [0.55, 0.25]}])
        _, sc = mk(td, "sp_core", disc + [{"op": "shade", "source": "flats", "levels": [0.55, 0.25], "core": True}])
        case("planted_far_edge_deep_WARN_SHADOW_MUD_core_fixes", "SHADOW_MUD" in codes(SP.light_form(sm)[0]) and "SHADOW_MUD" not in codes(SP.light_form(sc)[0]))
        _, sh = mk(td, "sp_hl", disc + [{"op": "highlight", "source": "flats", "kind": "spec", "size": 0.12, "light": [-1, -1]}])
        hl_ok = "HIGHLIGHT_EDGE" not in codes(SP.light_form(sh)[0])
        it = next(i for L in sh.layers for i in L.items if i["kind"] == "highlight")
        it["pieces"] = [(Point(60, 17.5).buffer(3), c, o) for _, c, o in it["pieces"][:1]]   # plant it on the rim
        case("planted_rim_highlight_WARN_HIGHLIGHT_EDGE", hl_ok and "HIGHLIGHT_EDGE" in codes(SP.light_form(sh)[0]))
        # equal division at 1/2 vs 0.38
        def split(y):
            return [{"op": "palette", "colors": pal}, {"op": "layer", "name": "ink", "kind": "vector"},
                    ln("box", [[20, 10], [100, 10], [100, 110], [20, 110], [20, 10]], False), ln("cut", [[18, y], [102, y]]),
                    {"op": "flats", "layer": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[60, 10 + (y - 10) / 2, "lt", "top"], [60, (y + 110) / 2, "dk", "bot"]]}]
        for nm, y, want in (("sp_half", 60, True), ("sp_unev", 48, False)):
            _, s_ = mk(td, nm, split(y))
            got = SP.division_equal(s_, R.composite(s_))
            case(f"division_{'half_WARN' if want else 'unequal_ok'}_DIVISION_EQUAL", ("DIVISION_EQUAL" in codes(got[0])) == want, got[1])
        # balance: all weight on one side with nothing against it
        bw = np.zeros((120, 120, 4), np.float32); bw[30:110, 80:118] = [0.05, 0.05, 0.05, 1]; bw[100:110, 2:118] = [0.85, 0.85, 0.85, 1]
        case("planted_lopsided_WARN_BALANCE_WEIGHT", "BALANCE_WEIGHT" in codes(SP.balance_weight(None, bw, "#ffffff", True)[0]))
        # mood: a low-key horror picture may be one dark mass
        lk = PS + [rect("bg", 0, 0, 120, 120, "dk"), rect("glow", 34, 30, 52, 62, "md"), rect("lamp", 52, 52, 16, 22, "lt")]
        _, sl = mk(td, "sp_lowkey", lk)
        pl, _ = SP.value_masses(R.composite(sl), "#ffffff"); ph, _ = SP.value_masses(R.composite(sl), "#ffffff", "horror")
        case("lowkey_dominance_allowed_for_horror_mood", any(p["where"] == "dominance" for p in pl) and not any(p["where"] == "dominance" for p in ph))
        # edges op never touches the silhouette; plan / mass / thumb
        d4, s4 = mk(td, "sp_edges", BALL)
        a0 = R.composite(s4)[..., 3] > 0.5
        _, s5 = mk(td, "sp_edges2", BALL + [{"op": "edges", "target": "ball", "spans": [{"at": [0.1, 0.4], "mode": "lost"}]}, {"op": "edges", "target": "band", "auto": True, "focal": [60, 40]}])
        a1 = R.composite(s5)[..., 3] > 0.5
        case("edges_op_keeps_silhouette", (a0 & a1).sum() / max(1, (a0 | a1).sum()) > 0.99 and chash(s4) != chash(s5))
        _, s6 = mk(td, "sp_plan", BALL + [{"op": "plan", "values": {"light": 0.8, "half": 0.5, "dark": 0.2}}, {"op": "mass", "tone": "dark", "from": "silhouette"},
                                          {"op": "thumb", "size": 32}])
        case("plan_mass_thumb_ops", getattr(s6, "plan", {}).get("values", {}).get("dark") == 0.2 and any(L.name == "thumb" for L in s6.layers) and any(L.name == "masses" for L in s6.layers),
             [L.name for L in s6.layers])
    guard("speed", speed_fund)

    # ---------------------------------------------------------------- 15 anime face + hair recipes (Kai rounds A/B)
    def anime_rounds():
        import figure as FG
        f = FG.face({"at": [100, 100], "hu": 50, "style": "anime", "type": "anime_fierce", "yaw": 0, "light_side": -1})
        S_ = f["shapes"]; el, er = S_["eye_white_l"], S_["eye_white_r"]
        case("anime_eyes_matched_pair", abs(el.area - er.area) / er.area < 0.02 and abs(el.centroid.y - er.centroid.y) < 0.3 and abs((el.centroid.x + er.centroid.x) / 2 - 100) < 0.3,
             (el.area, er.area, el.centroid.y, er.centroid.y))
        hl, hr = S_["eye_hi_l"].centroid.x - S_["iris_l"].centroid.x, S_["eye_hi_r"].centroid.x - S_["iris_r"].centroid.x
        case("anime_highlights_follow_light_not_mirror", hl < 0 and hr < 0, (hl, hr))
        lash = S_["lash_r"]; b = er.bounds; mid = (b[0] + b[2]) / 2
        from shapely.geometry import box as _box
        inner_half = lash.intersection(_box(b[0] - 9, b[1] - 9, mid, b[3])).area; outer_half = lash.intersection(_box(mid, b[1] - 9, b[2] + 9, b[3])).area
        case("anime_lash_mass_thickens_outward", outer_half > inner_half * 1.5, (inner_half, outer_half))
        case("anime_iris_layers", all(not S_[k].is_empty for k in ("iris_top_r", "iris_glow_r", "pupil_r", "iris_ring_r")) and S_["iris_top_r"].centroid.y < S_["iris_glow_r"].centroid.y)
        f3 = FG.face({"at": [100, 100], "hu": 50, "style": "anime", "type": "anime_fierce", "yaw": -25, "light_side": -1})
        case("anime_far_eye_narrower_by_projection", f3["shapes"]["eye_white_l"].area < f3["shapes"]["eye_white_r"].area)
        g, ed = FG.hair_lock([[0, 0], [4, 30]], 4, 0.15)
        from shapely.geometry import Point as _Pt
        case("hair_lock_two_curves_sharp_tip", g.is_valid and len(ed) == 2 and np.allclose(ed[0][-1], ed[1][-1]) and g.buffer(0.5).contains(_Pt(4, 30)) and not g.contains(_Pt(4, 29.0).buffer(1.2)))
        ring, core_ = FG.angel_ring((0, 0), 30, 26, 5, n=4)
        case("angel_ring_broken_dashes_with_core", len(pen._polys(ring)) == 4 and core_.within(ring.buffer(0.01)), len(pen._polys(ring)))
    guard("anime_rounds", anime_rounds)

    # ---------------------------------------------------------------- 16 construction templates (construct.py)
    def construction():
        import construct as CN
        pal = {"ink": "#1d1830", "skinline": "#6b3a2e", "skin": {"base": "#f6d9c8", "shadow": "#e2a99a"}, "hair": {"base": "#4a3fb4", "shadow": "#2a2272", "highlight": "#9b90f0"},
               "iris": {"base": "#f0a52a", "deep": "#9a4a12", "light": "#ffe08a"}, "lip": "#e0707e", "white": "#fffaf6"}
        T = CN.load_templates()
        case("templates_load_with_provenance", {"head", "body"} <= set(T) and all(set(v) >= {"value", "spread", "n", "source", "cites"} for v in T["head"]["styles"]["anime_heroine"].values() if isinstance(v, dict) and "value" in v))
        k = [0]
        def head(view="3q", style="anime", face=None, tilt=0):
            k[0] += 1
            ops = [{"op": "palette", "colors": pal}, {"op": "construct_head", "name": "h", "at": [60, 60], "h": 50, "view": view, "style": style, "tilt": tilt},
                   {"op": "layer", "name": "body", "kind": "vector"}, dict({"op": "face", "on": "@head.h", "name": "h", "layer": "face", "detail_layer": "face_ink", "head_layer": "body"}, **(face or {}))]
            d, st_ = mk(td, f"cons{k[0]}", ops); p, s = CN.construction_check(st_)
            return d, st_, {(x["code"]) for x in p if x["severity"] == "FAIL"}, s, p
        perfect = [(v, sty, head(v, sty)[2]) for v in ("front", "3q", "profile") for sty in ("anime", "realistic", "chibi")]
        case("template_perfect_faces_PASS_construction", all(not f for _, _, f in perfect), [x for x in perfect if x[2]])
        d0, s0, _, st0, p0 = head()
        case("construct_head_named_anchors", all(f"head.h.{a}" in s0.anchors for a in ("eye_l.inner", "eye_r.outer", "nose_tip", "mouth_l", "mouth_r", "chin", "jaw_l", "hairline", "crown", "ear_r.top")))
        case("estimated_template_values_reported", "TEMPLATE_ESTIMATED" in {x["code"] for x in p0} and st0["estimated_values_used"])
        case("planted_eye_off_line_FAIL_EYE_LINE", "EYE_LINE" in head(face={"offsets": {"eye_r": [0, 0.16]}})[2])
        case("planted_nose_off_centre_FAIL_CENTRE_LINE", "CENTRE_LINE" in head(face={"offsets": {"nose": [0.2, 0]}})[2])
        case("planted_mouth_drop_FAIL_LANDMARK", "LANDMARK" in head(face={"offsets": {"mouth": [0, 0.16]}})[2])
        case("planted_wide_eyes_FAIL_FEATURE_SPACING", "FEATURE_SPACING" in head(face={"geom": {"eye_x": 0.75}})[2])
        # body: template-perfect anime doll passes; a comic doll judged as anime fails PROPORTION
        def body(style_fig, style_t):
            k[0] += 1
            ops = [{"op": "palette", "colors": pal}, {"op": "figure", "name": "a", "layer": "pose", "root": [100, 180], "hu": 30, "style": style_fig, "build": "anime_heroine", "facing": 1},
                   {"op": "construct_body", "figure": "a", "style": style_t}]
            d, st_ = mk(td, f"body{k[0]}", ops, w=200, h=340); p, s = CN.construction_check(st_)
            return d, st_, {x["code"] for x in p if x["severity"] == "FAIL"}
        db, sb, fb = body("anime", "anime")
        case("template_perfect_body_PASS_PROPORTION", "PROPORTION" not in fb, fb)
        case("planted_comic_doll_as_anime_FAIL_PROPORTION", "PROPORTION" in body("comic", "anime")[2])
        case("construct_body_steps_and_landmarks", all(sb.layer(f"construct_a_{s_}", required=False) is not None for s_ in ("box", "robot", "masses", "landmarks"))
             and all(f"body.a.{a}" in sb.anchors for a in ("collarbone_l", "collarbone_r", "waist_l", "knee_l_out", "crotch", "elbow_r")))
        r = LK.render_view(db, sb, "construction", os.path.join(td, "cons.png"))
        case("look_construction_renders", os.path.exists(r["png"]) and "box" in r.get("stats", r).get("steps", r.get("steps", ["box"])))
        # workflow: ink on a figure without construction warns
        k[0] += 1
        d9, s9 = mk(td, f"wf{k[0]}", [{"op": "palette", "colors": pal}, {"op": "figure", "name": "a", "layer": "pose", "root": [100, 180], "hu": 30, "style": "anime", "build": "anime_heroine"},
                                    {"op": "limb", "figure": "a", "bone": "thigh_n", "layer": "body", "id": "t", "fill": "skin"},
                                    {"op": "ink_forms", "layer": "ink", "sources": ["body"]}], w=200, h=340)
        case("ink_without_construction_WARN_CONSTRUCTION_MISSING", "CONSTRUCTION_MISSING" in {x["code"] for x in CN.workflow_check(s9)})
        # points on the head surface + hair on the construct
        k[0] += 1
        d8, s8 = mk(td, f"hp{k[0]}", [{"op": "palette", "colors": pal}, {"op": "construct_head", "name": "h", "at": [60, 60], "h": 50, "view": "3q"},
                                    {"op": "layer", "name": "body", "kind": "vector"}, {"op": "face", "on": "@head.h", "name": "h", "layer": "face", "head_layer": "body"},
                                    {"op": "hair", "on": "@head.h", "layer": "hair", "id": "hr", "volume": 0.12, "tufts": 0,
                                     "bangs": [{"root": {"head": "h", "uv": [0, -0.6]}, "tip": {"head": "h", "uv": [0.05, -0.1]}, "w": 4}]}])
        cpt = s8.anchors["head.h.centre"]
        case("hair_on_construct_and_head_uv_points", s8.find_item("hr")[1]["geom"].area > 100 and abs(cpt[0] - 60) < 0.01)
    guard("construction", construction)

    # ---------------------------------------------------------------- 17 ratio systems (golden / silver as OPTIONS) + composition aids
    def ratios():
        import construct as CN, composition as CP
        g = CN.head_geometry({"style": "anime", "ratio_system": "golden"}); sv = CN.head_geometry({"style": "anime", "ratio_system": "silver"})
        m0 = CN.head_geometry({"style": "anime"})
        case("golden_silver_default_set_only_skull_hw", abs(g["wh"] - 0.618) < 0.001 and abs(sv["wh"] - 0.7071) < 0.001 and g["eye_y"] == m0["eye_y"] and g["divisions"] == ["head_hw"],
             (g["wh"], sv["wh"], g["divisions"]))
        used = {}; g2 = CN.head_geometry({"style": "anime", "ratio_system": "golden", "divisions": ["eye_line"]}, used)
        case("golden_eye_line_opt_in_labelled_unsupported", abs(g2["eye_y"] - 0.618) < 0.001 and used["ratio.golden.eye_line"]["source"] == "unsupported"
             and used["ratio.golden.head_hw"]["source"] == "weak")
        pal = {"ink": "#1d1830", "skin": {"base": "#f6d9c8", "shadow": "#e2a99a"}, "iris": {"base": "#f0a52a", "deep": "#9a4a12", "light": "#ffe08a"}, "lip": "#e0707e", "white": "#fffaf6", "hair": "#4a3fb4"}
        d1, s1 = mk(td, "rs_head", [{"op": "palette", "colors": pal}, {"op": "construct_head", "name": "h", "at": [60, 60], "h": 50, "view": "3q", "ratio_system": "golden", "divisions": ["eye_line"]},
                                     {"op": "layer", "name": "body", "kind": "vector"}, {"op": "face", "on": "@head.h", "name": "h", "layer": "face", "head_layer": "body"}])
        p1, _ = CN.construction_check(s1)
        case("construction_on_golden_passes_and_notes_unsupported", not {x["code"] for x in p1 if x["severity"] == "FAIL"} and "UNSUPPORTED_DIVISION" in {x["code"] for x in p1},
             [(x["code"], x["severity"]) for x in p1])
        hd = s1.faces["h"]["head"]; b = hd.bounds
        case("face_skull_follows_ratio_system", s1.constructs["head.h"]["geom"]["wh"] < 0.62)
        d2, s2 = mk(td, "rs_body", [{"op": "palette", "colors": pal}, {"op": "figure", "name": "a", "layer": "pose", "root": [100, 150], "hu": 26, "style": "anime", "build": "anime_heroine", "crotch_frac": 0.382},
                                     {"op": "construct_body", "figure": "a", "style": "anime", "ratio_system": "golden", "divisions": ["legs"]}], w=200, h=340)
        p2, st2 = CN.construction_check(s2)
        cf = st2["body.a.proportions"]["crotch_frac"]
        case("golden_legs_doll_hits_target_and_is_labelled", abs(cf["measured"] - 0.382) < 0.01 and cf["template"] == 0.382 and "UNSUPPORTED_DIVISION" in {x["code"] for x in p2}, cf)
        case("composition_thirds_point_ok_far_warns", not CP.check((640 / 3, 420 / 3), 640, 420, ["thirds"])[0] and CP.check((320, 210), 640, 420, ["thirds", "phi", "spiral"])[0])
        r = LK.render_view(d1, s1, "composition", os.path.join(td, "comp.png"))
        case("look_composition_renders", os.path.exists(r["png"]))
    guard("ratios", ratios)

    # ---------------------------------------------------------------- 18 template families: hand, foot, garment, prop, effect, horror, scene
    def families():
        import construct2 as C2, construct as CN
        for nm in ("hand", "foot", "garments", "props", "effects", "horror", "scene", "folds"):
            C2.T(nm)
        case("family_templates_load", True)
        used = {}
        _, hs, A, rep = C2.build_hand((50, 20), 90, 30, "relaxed", used=used)
        case("hand_template_measured_finger_order", rep["lengths_L"]["middle"] > rep["lengths_L"]["ring"] > rep["lengths_L"]["index"] > rep["lengths_L"]["little"]
             and abs(rep["palm_L"] - 0.447) < 0.01 and all(f"tip_{f}" in A for f in C2.FINGERS) and hs.area > 50, rep)
        _, hf, Af, _ = C2.build_hand((50, 20), 90, 30, "fist")
        case("hand_fist_curls_tips_toward_palm", np.hypot(*(np.asarray(Af["tip_middle"]) - np.asarray(Af["wrist"]))) < np.hypot(*(np.asarray(A["tip_middle"]) - np.asarray(A["wrist"]))))
        case("planted_huge_hand_FAIL_HAND_SIZE", "HAND_SIZE" in {p["code"] for p in C2.hand_checks(dict(rep, L=60), 40)} and not C2.hand_checks(dict(rep, L=28), 40))
        _, fs, Afoot, _ = C2.build_foot((50, 50), 0, 40)
        case("foot_template_anchors", fs.area > 100 and Afoot["malleolus_in"][1] < Afoot["malleolus_out"][1])
        pal = {"ink": "#1d1830", "skin": {"base": "#f6d9c8", "shadow": "#e2a99a"}, "cloth": "#3f7f8f", "brass": "#d4a245", "steel": {"base": "#b9c1cc", "shadow": "#7d8794", "highlight": "#ffffff"},
               "leather": {"base": "#6b4430", "shadow": "#3f281c"}, "wood": {"base": "#8a5a36", "shadow": "#5a3920"}, "white": "#ffffff"}
        fig = {"op": "figure", "name": "a", "layer": "pose", "root": [80, 150], "hu": 22, "style": "anime", "build": "anime_heroine", "facing": 1, "ground_y": 265}
        d1, s1 = mk(td, "fam_g", [{"op": "palette", "colors": pal}, fig, {"op": "construct_garment", "figure": "a", "type": "skirt", "fill": "cloth", "layer": "costume"},
                                   {"op": "construct_garment", "figure": "a", "type": "top", "fill": "cloth", "layer": "costume"}], w=200, h=280)
        rep_s = s1.constructs["garment.skirt"]["report"]
        case("garment_skirt_hem_at_measured_0549H", abs(rep_s["hem_H_frac"] - 0.549) < 0.01 and s1.find_item("garment_skirt")[1]["geom"].area > 200, rep_s)
        case("planted_low_hem_WARN_HEM_H", "HEM_H" in {p["code"] for p in C2.garment_checks({"kind": "skirt", "hem_H_frac": 0.75})})
        parts, r_h = C2.prop_parts("sword"); parts_f, r_f = C2.prop_parts("sword", "fantasy")
        case("prop_sword_from_profiled_weapons_historical_vs_fantasy", abs(r_h["hilt_frac"] - 0.225) < 0.01 and r_f["hilt_frac"] > r_h["hilt_frac"] and r_f["guard_span_frac"] > r_h["guard_span_frac"] and abs(sum(p["len"] for p in parts) - 1) < 0.04, (r_h, r_f))
        case("planted_fantasy_hilt_as_historical_WARN_PROP_RATIO", "PROP_RATIO" in {p["code"] for p in C2.prop_checks("sword", {"hilt_frac": 0.6})})
        d2, s2 = mk(td, "fam_p", [{"op": "palette", "colors": pal}, {"op": "construct_prop", "type": "spear", "name": "sp", "at": [50, 250], "angle": -90, "length": 200},
                                   {"op": "construct_prop", "type": "lantern", "name": "ln", "at": [120, 250], "size": 60}], w=200, h=280)
        case("prop_ops_build_weapon_and_shape_props", "sp" in getattr(s2, "weapons", {}) and "prop.ln.flame" in s2.anchors and "prop.sp.tip" in s2.anchors)
        rng = np.random.default_rng(3)
        for kind in ("sparkle", "debris", "lightning", "fire", "water", "wind", "aura"):
            st_, fi_, rp_ = C2.build_effect(kind, (100, 100), 40, np.random.default_rng(3))
            case(f"effect_{kind}_builds", (st_ or fi_), rp_ if not (st_ or fi_) else "")
        _, _, rp = C2.build_effect("sparkle", (100, 100), 40, rng)
        case("sparkle_passes_anti_stamp", not C2.stamp_check(rp, "sparkle"), C2.stamp_check(rp, "sparkle"))
        grid_rep = {"positions": [[x * 10, y * 10] for x in range(5) for y in range(5)], "sizes": [3] * 25}
        case("planted_stamped_grid_WARN_EFFECT_STAMP", "EFFECT_STAMP" in {p["code"] for p in C2.stamp_check(grid_rep, "sparkle")})
        pcs, rep_e = C2.build_eye_glow((50, 50), 60)
        g0 = Point(0, 0).buffer(10); g1 = C2.distort(g0, "elongate")
        case("horror_eye_glow_and_distort", len(pcs) >= 4 and (g1.bounds[3] - g1.bounds[1]) > 1.4 * (g0.bounds[3] - g0.bounds[1]))
        d3, s3 = mk(td, "fam_s", [{"op": "palette", "colors": pal}, {"op": "construct_scene", "kind": "room", "name": "rm", "camera": "eye"},
                                   {"op": "construct_scene", "kind": "perspective", "name": "lo", "camera": "low", "points": 2}], w=400, h=280)
        case("scene_room_anchors_and_ruler", all(f"scene.rm.{k}" in s3.anchors for k in ("vp0", "back_wall_tl", "focal_feature", "horizon_l")) and "rm" in s3.rulers)
        case("scene_low_camera_horizon_high_in_frame", s3.constructs["scene.lo"]["report"]["horizon_frac"] > 0.667)
        case("planted_eye_camera_horizon_at_top_WARN_CAMERA_HORIZON", "CAMERA_HORIZON" in {p["code"] for p in C2.camera_check({"horizon_frac": 0.1}, "eye")})
        pc, sc = CN.construction_check(s2)
        case("construction_check_collects_family_reports", "prop.sp.report" in sc)
    guard("families", families)

    # ---------------------------------------------------------------- 19 DATA recalibration (exhaustive book extraction)
    def data_round():
        import construct as CN, construct2 as C2, speed as SP, composition as CP, figure as FG, drills as DR, check2 as C2K
        T = CN.load_templates()
        Ah = T["head"]["styles"]["anime_heroine"]
        case("head_mouth_kept_per_book_not_averaged", Ah["mouth_in_nose_chin"]["by_book"]["M2"]["value"] == 0.224 and Ah["mouth_in_nose_chin"]["by_book"]["A/B"]["value"] == 0.34)
        g0 = CN.head_geometry({"style": "anime"}); g1 = CN.head_geometry({"style": "anime", "book": "M2"})
        case("head_book_option_moves_mouth", g1["mouth_y"] < g0["mouth_y"] - 0.02, (g0["mouth_y"], g1["mouth_y"]))
        case("head_measurer_spread_keeps_eye_w_wider", Ah["eye_w"]["value"] == 0.27 and Ah["eye_w"]["spread"] >= 0.04 and Ah["eye_w"]["range"] == [0.25, 0.29])
        case("head_far_eye_and_tilt_tables_loaded", T["head"]["far_eye_ratio"]["n"] == 111 and T["head"]["tilt_table"]["looking_up"]["eye_line"]["n"] == 41)
        B = T["body"]["styles"]
        case("body_real_heads_is_a_range", B["realistic"]["heads"]["allowed"] == [6.5, 9.0] and abs(B["anime"]["shoulder_line"]["value"] - 1.437) < 1e-6 and B["anime"]["knee_in_leg"]["value"] > 0.47)
        F = FG.pose({"root": [100, 180], "hu": 30, "style": "anime", "build": "anime_heroine", "facing": 1}); m_ = CN.body_measure(F)
        case("anime_doll_shoulder_line_about_1_4_heads", abs(m_["shoulder_line"] - 1.44) < 0.1, m_["shoulder_line"])
        L_ = C2.T("hand"); 
        case("hand_grips_marked_estimated", json.load(open(os.path.join(HERE, "templates", "hand.json")))["grips"]["source"] == "estimated")
        P_ = json.load(open(os.path.join(HERE, "templates", "poses.json")))["data"]["poses"]
        Fp = FG.pose({"root": [100, 180], "hu": 30, "style": "anime", "build": "anime_heroine", "facing": 1, "from_pose": P_[0]["id"]})
        case("pose_library_loads_and_drives_the_doll", len(P_) >= 100 and abs(Fp["meta"]["angles"]["arm_near_upper"] - P_[0]["world"]["arm_near_upper"]) < 1e-6, len(P_))
        case("garment_data_cuff_relations", C2.T("garments")["relations"]["coat_hem"] == "cuff + 0.04 H" and abs(C2.T("garments")["top"]["hem_H_frac"]["mean"] - 0.455) < 0.01)
        fc = C2.T("folds")
        case("fold_engine_data_loaded", abs(fc["pull_off_axis_deg"]["mean"] - 12.8) < 0.1 and fc["pleats"]["open_face"]["value"] == 0.37 and fc["fold_count_by_theta"]["max"] == 4)
        import figure as FG2
        J0 = {"sh_f": (0, 0), "el_f": (40, 0), "wr_f": (45, 39)}   # about 97 deg at the elbow
        n_v = sum(1 for _, k in FG2.folds_for(J0, {"hu": 30}, Point(40, 0).buffer(60), ["el_f"], "soft") if k == "v") / 2
        case("fold_count_by_joint_angle", n_v in (2, 3), n_v)
        case("weapon_distributions_feed_props", C2.T("props")["distributions"]["ancient_swords_7_16"]["blade_frac"]["n"] == 51)
        # recalibrated Speed checks
        case("cal_constants", SP.SPEED_CAL["edge_mono"] == 0.70 and SP.SPEED_CAL["edge_focus"] == 0.5 and SP.SPEED_CAL["rhythm_min"] == 0.10 and SP.SPEED_CAL["div_third"] == 0.01 and CP.WARN_DIST == 0.16)
        pal = {"ink": "#1d1520", "lt": "#e8dcc4", "md": "#8a7a6a", "dk": "#3a2a2a"}
        rect = lambda i, x, y, w, h, f: {"op": "shape", "layer": "s", "id": i, "shape": {"type": "rect", "xywh": [x, y, w, h]}, "fill": f, "line": None}
        PS = [{"op": "palette", "colors": pal}, {"op": "layer", "name": "s", "kind": "vector"}]
        cells = PS + [rect(f"c{i}", 10 + i * 25, 10 + j * 33, 25, 33, ("lt", "md", "dk")[(i + j) % 3]) for i, j in [(a_, b_) for a_ in range(4) for b_ in range(3)]]
        _, s6 = mk(td, "cal_cells", cells); pm6 = R.composite(s6)
        r_sub = SP.value_masses(pm6, "#ffffff", None, False)[1]; r_sc = SP.value_masses(pm6, "#ffffff", None, True)[1]
        case("value_masses_subject_8_scene_by_range", r_sub["n_max"] == 8 and r_sc["n_max"] in (7, 9, 11), (r_sub["n_max"], r_sc["n_max"]))
        bw = np.zeros((120, 120, 4), np.float32); bw[..., 3] = 1; bw[..., :3] = 0.6; bw[:, 80:, :3] = 0.1
        pB = SP.balance_weight(None, bw, "#ffffff", True)
        class _F: pass
        stB = _F(); stB.ppu = 1.0; from shapely.geometry import box as _bx; stB.faces = {"f": {"head": _bx(4, 50, 18, 70)}}
        pB2 = SP.balance_weight(stB, bw, "#ffffff", True)
        case("balance_faces_carry_interest_weight", pB2[1]["weight_offset"] < pB[1]["weight_offset"] - 0.05, (pB[1], pB2[1]))
        case("composition_centre_reported_as_info", CP.check((320, 210), 640, 420, ["phi"])[1]["dead_centre"] is True)
        case("spot_blacks_horror_no_12pct_minimum", C2K.SPOT_BANDS["horror"][0] == 0.0)
        focus_ops = PS + [{"op": "focuslines", "center": [60, 60], "layer": "fx", "id": "f", "count": 24, "seed": 3}]
        _, s7 = mk(td, "cal_focus", focus_ops)
        cs = s7.find_item("f")[1]; dmin = min(np.hypot(*(np.asarray(c[-1]) - 60)) for c in cs["centre"]); w_ = cs["widths"][0] if cs.get("widths") else None
        case("focus_lines_empty_centre_027_diag", 0.27 * math.hypot(120, 120) * 0.65 < dmin < 0.27 * math.hypot(120, 120) * 1.3, dmin)
        d8, s8 = mk(td, "cal_preset", [{"op": "style", "name": "book"}])
        case("book_ink_preset_1_073_044", abs(s8.weights["inner"] / s8.weights["outer"] - 0.73) < 0.01 and abs(s8.weights["detail"] / s8.weights["outer"] - 0.44) < 0.01, s8.weights)
        L1 = DR.run(); one = DR.run("SPD-EX-24")
        case("drills_37_listed_and_shown", L1["count"] == 37 and one["drill"]["id"] == "SPD-EX-24" and "REPEAT" in one["checks"], one.get("checks"))
        _, s9 = mk(td, "cal_drill", BALL)
        sc_ = DR.score("SPD-EX-24", os.path.join(td, "cal_drill.easel"))
        case("drill_scores_a_document", sc_["runnable"] and sc_["result"] in ("PASS", "WARN"), sc_.get("result"))
    guard("data_round", data_round)

    # ---------------------------------------------------------------- 20 per-segment facing (Mitch's hips bug: front upper body, hips drawn from behind)
    def facing():
        import construct as CN, figure as FG
        pal = {"ink": "#1d1830", "skin": {"base": "#f6d9c8", "shadow": "#e2a99a"}, "iris": {"base": "#f0a52a", "deep": "#9a4a12", "light": "#ffe08a"}, "lip": "#e0707e", "white": "#fffaf6", "hair": "#4a3fb4"}
        base = {"op": "figure", "name": "a", "layer": "pose", "root": [100, 180], "hu": 30, "style": "anime", "build": "anime_heroine", "facing": 1, "ground_y": 330}
        def build(nm, fig, extra=()):
            ops = [{"op": "palette", "colors": pal}, dict(base, **fig), {"op": "layer", "name": "body", "kind": "vector"}, {"op": "torso", "figure": "a", "layer": "body", "id": "torso"},
                   {"op": "limb", "figure": "a", "bone": "thigh_n", "layer": "body", "id": "tn"}, {"op": "limb", "figure": "a", "bone": "thigh_f", "layer": "body", "id": "tf"},
                   {"op": "face", "figure": "a", "name": "a", "layer": "face", "head_layer": "body"}] + list(extra)
            d, st_ = mk(td, nm, ops, w=200, h=340); return d, st_, {x["code"]: x for x in CN.facing_check(st_)}, {x["severity"] for x in CN.facing_check(st_)}
        _, s0, c0, sv0 = build("face_bug", {})
        case("planted_kai_hips_bug_FAILS_FACING_MISMATCH", "FACING_MISMATCH" in c0 and "FAIL" in sv0, list(c0))
        _, s1, c1, _ = build("face_ok", {"yaw": {"pelvis": -25, "chest": -15, "head": -20, "thigh_n": -35, "thigh_f": 10, "foot_n": -80, "foot_f": 50}})
        case("declared_front_pelvis_passes_facing", not c1, list(c1))
        F1 = s1.figures["a"]; Y1 = F1["meta"]["yaw"]
        case("yaw_chain_inherits_and_normalises", Y1["shin_n"] == -35 and Y1["shin_f"] == 10 and FG.norm_yaw(190) == -170)
        torso = s1.find_item("torso")[1]["geom"]; J = F1["joints"]; a_, cr, b_ = FG.groin_points(J, F1["meta"], FG.BUILDS["anime_heroine"])
        px = Point(J["pelvis"][0], J["pelvis"][1] + 0.75 * 30)
        case("front_pelvis_has_no_arc_below_the_groin", not torso.buffer(0.5).contains(px) and torso.bounds[3] <= max(cr[1], a_[1], b_[1]) + 2, (torso.bounds, cr))
        t_n = s1.find_item("tn")[1]["geom"]; waist_y = J["waist"][1]
        case("thigh_starts_at_the_crease_no_wrap", t_n.bounds[1] > J["pelvis"][1] - 0.45 * 30 and "inguinal" in {c["cue"] for c in F1["cues"]}, t_n.bounds)
        _, _, c2, _ = build("face_twist", {"yaw": {"pelvis": 0, "chest": 90}})
        case("over_twist_FAILS", "FACING_MISMATCH" in c2, list(c2))
        _, _, c3, _ = build("face_soft", {"yaw": {"pelvis": 0, "chest": 52}})
        case("moderate_over_twist_WARNS_SEGMENT_TWIST", "SEGMENT_TWIST" in c3 and "FACING_MISMATCH" not in c3, list(c3))
        d4, s4, c4, _ = build("face_back", {"yaw": {"pelvis": 180, "chest": 180, "head": 180}}, [{"op": "anatomy", "figure": "a", "layer": "anat"}])
        kinds = {c["cue"] for c in s4.figures["a"]["cues"]}
        case("back_view_draws_only_back_cues", {"spine", "glute"} <= kinds and not ({"navel", "sternum", "hip_bones"} & kinds), kinds)
        d5, s5, c5, _ = build("face_front", {"yaw": {"pelvis": -10, "chest": -10, "head": -10}}, [{"op": "anatomy", "figure": "a", "layer": "anat"}])
        kinds5 = {c["cue"] for c in s5.figures["a"]["cues"]}
        case("front_view_draws_only_front_cues", {"navel", "hip_bones"} <= kinds5 and not ({"spine", "glute"} & kinds5) and not c5, (kinds5, list(c5)))
        s5.figures["a"]["cues"].append({"segment": "pelvis", "cue": "glute", "side": "back"})
        case("planted_navel_plus_glute_FAILS", "FACING_MISMATCH" in {x["code"] for x in CN.facing_check(s5)})
        fr = FG.pose(dict(base, yaw={"pelvis": 0, "foot_n": 0, "foot_f": 0})); sd = FG.pose(dict(base, yaw={"pelvis": 0, "foot_n": -80, "foot_f": 0}))
        ln = lambda F_, s_: np.hypot(*(np.asarray(F_["joints"][f"toe_{s_}"]) - np.asarray(F_["joints"][f"an_{s_}"])))
        case("foot_length_follows_its_yaw", ln(fr, "n") < 0.5 * ln(sd, "n") and sd["joints"]["toe_n"][0] < sd["joints"]["an_n"][0])
        w0 = abs(fr["joints"]["hip_n"][0] - fr["joints"]["hip_f"][0]); w1 = abs(FG.pose(dict(base, yaw={"pelvis": 60}))["joints"]["hip_n"][0] - FG.pose(dict(base, yaw={"pelvis": 60}))["joints"]["hip_f"][0])
        case("pelvis_width_foreshortens_with_yaw", w1 < 0.75 * w0, (w0, w1))
    guard("facing", facing)

    def hip_raster():
        import rasterfacing as RF
        yy, xx = np.mgrid[0:300, 0:400]; arc = np.ones((300, 400), float); v_ = np.ones((300, 400), float)
        t = np.linspace(-1, 1, 400)
        for q in t:   # planted: one long bowed arc vs a V of two straight creases meeting at the centre
            x_, y_ = int(200 + 100 * q), int(185 - 60 * q * q + 0); arc[y_ - 1:y_ + 2, x_ - 1:x_ + 2] = 0
            x2, y2 = int(200 + 100 * q), int(120 + 85 * (1 - abs(q))); v_[y2 - 1:y2 + 2, x2 - 1:x2 + 2] = 0
        pa, sa = RF.check(arc, 200, 150); pv, sv = RF.check(v_, 200, 150)
        case("hip_arc_heuristic_flags_arc_not_V_and_says_n4", [p["code"] for p in pa] == ["HIP_ARC_REAR"] and pa[0]["severity"] == "WARN" and "n=4" in pa[0]["detail"] and not pv, (sa, sv))
        F_ = "/private/tmp/claude-501/facing_fixtures/"
        if os.path.isdir(F_):   # the four reference renders live outside git; skipped when absent
            C = {"front_202": (425, 664, False), "front_505": (477, 740, False), "kai_qwen_202": (479, 739, True), "front_404": (482, 739, True)}
            got = {n: bool(RF.check_file(F_ + n + ".png", c[0], c[1])[0]) for n, c in C.items()}
            case("hip_arc_matches_mitchs_four_verdicts_n4", all(got[n] == C[n][2] for n in C), got)
    guard("hip_raster", hip_raster)

    def smooth_contours():
        import ops_fig as OF, math as m_
        from shapely.geometry import Polygon
        facet = Polygon([(50 + 40 * m_.cos(a), 50 + 40 * m_.sin(a)) for a in np.linspace(0, 2 * m_.pi, 9)[:-1]])   # octagon: 8 hard facets
        sm = OF.smooth_geom(facet, 4.0, 70)
        def worst(g):
            P = np.asarray(g.exterior.coords)[:-1]; a = np.roll(P, 1, 0) - P; b = np.roll(P, -1, 0) - P
            ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.hypot(*a.T) * np.hypot(*b.T) + 1e-9), -1, 1))); return float((180 - ang).max())
        case("smooth_forms_removes_facets", worst(sm) < 8 and worst(facet) > 40 and abs(sm.area / facet.area - 1) < 0.08, (worst(facet), worst(sm), sm.area / facet.area))
        spike = Polygon([(0, 0), (60, 0), (60, 40), (30, 120), (0, 40)]); sp = OF.smooth_geom(spike, 3.0, 70)
        case("smooth_forms_keeps_a_true_corner", max(q[1] for q in sp.exterior.coords) > 118, max(q[1] for q in sp.exterior.coords))
        import numpy as np_
        fold = Polygon([(0, 0), (100, 0), (100, 12), (54, 12), (51, 60), (49, 60), (46, 12), (0, 12)])   # thin notch-like detail that can self-cross
        fs = OF.smooth_geom(fold, 6.0, 70)
        case("smooth_forms_never_loses_a_shape", fs.area > fold.area * 0.9, fs.area / fold.area)
    guard("smooth_contours", smooth_contours)

    # ---------------------------------------------------------------- 20 colour schemes + harmony (harmony.py, WARN only)
    def harmony():
        import harmony as HM, colorsys
        def hx(h, s, v): return core.pen.to_hex(colorsys.hsv_to_rgb((h % 360) / 360, s, v))
        def codes(ps): return {x["code"] for x in ps}
        def pm_of(bands, W=160, H=120):   # bands = [(hex, frac)] left to right
            out = np.zeros((H, W, 4), np.float32); x = 0
            for c, fr in bands:
                nx = min(W, x + max(1, round(fr * W))); rgb = np.asarray(core.pen._hex(c), np.float32)
                out[:, x:nx, :3] = rgb; out[:, x:nx, 3] = 1.0; x = nx
            return out
        def tones(hb, hl, hd, s, v, sl=None, sd=None): return {"base": hx(hb, s, v), "light": hx(hl, sl if sl is not None else s * 0.7, min(1, v + 0.2)), "shadow": hx(hd, sd if sd is not None else s, v * 0.7)}
        # the ladder the article builds (p14-16) comes back within 2/255 per channel, step by step
        lad = dict(zip(HM.STOPS, ("#0a0c09", "#283325", "#3b5923", "#51800e", "#8aa637", "#c3cc55", "#f3eeb6")))
        got = dict(HM.ramp_stops("#51800e")); err = max(abs(int(got[k][i:i + 2], 16) - int(lad[k][i:i + 2], 16)) for k in lad for i in (1, 3, 5))
        case("scheme_reproduces_measured_green_ladder", err <= 4, (err, got))
        def hue(c): return colorsys.rgb_to_hsv(*core.pen._hex(c))[0] * 360
        r = HM.ramp_stops("#51800e"); h = [hue(c) for _, c in r]
        case("scheme_light_and_shadow_shift_opposite_ways", h[4] < h[3] < h[2] and h[5] < h[4], h)
        rc = HM.ramp_stops("#51800e", "cool"); hc = [hue(c) for _, c in rc]
        case("scheme_cool_light_reverses_direction", hc[4] > hc[3] and hc[2] < hc[3], hc)
        def sat(c): return colorsys.rgb_to_hsv(*core.pen._hex(c))[1]
        ss = [sat(c) for _, c in r]; case("scheme_saturation_peaks_at_halftone", ss[3] == max(ss) and ss[0] < ss[3] and ss[6] < ss[3], ss)
        case("ryb_wheel_round_trip", abs((HM.pos_hue(float(HM.hue_pos(210.0))) - 210 + 180) % 360 - 180) < 0.5 and abs(HM.pos_hue(6) - 117) < 0.5, HM.pos_hue(6))
        cp = HM.pos_hue(float(HM.hue_pos(84.7)) + 6); case("ryb_complement_of_article_green_is_near_its_magenta", abs((cp - 349.5 + 180) % 360 - 180) <= 12, cp)
        # the op
        dsch, ssch = mk(td, "sch", [{"op": "palette", "colors": PAL}, {"op": "scheme", "name": "moss", "base": "#51800e", "type": "complementary", "light": "warm"},
                                    {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "stroke", "layer": "ink", "id": "a", "color": "moss.shadow", "gesture": {"g": "ellipse", "c": [60, 60], "r": [30, 30]}}])
        case("scheme_op_builds_named_tones_and_partner", "moss_comp" in ssch.palette and ssch.color("moss.shadow").startswith("#") and sat(ssch.pal.c["moss_comp"]["base"]) <= 0.33 and ssch.op_info is not None, ssch.palette.get("moss_comp"))
        h1_ = chash(ssch); shutil.rmtree(dsch.p("cache")); case("scheme_op_is_deterministic", h1_ == chash(Doc(dsch.path).state()))
        try: OPS.apply(ssch, {"op": "scheme", "name": "x", "base": "#112233", "type": "nope"}, "zz"); case("scheme_bad_type_refused", False)
        except BadOp: case("scheme_bad_type_refused", True)
        # planted defects (every one WARN, never FAIL)
        d, st = mk(td, "harm", [{"op": "palette", "colors": PAL}])
        def run_(pm, focal=None): return HM.run(st, pm, focal)
        # 4 loud hue families equal in area = the crossed-out panel (p23) -> COLOR_LOUD; muted or one loud voice -> not
        loud = [hx(12, 0.85, 0.9), hx(58, 0.75, 0.97), hx(136, 0.6, 0.75), hx(265, 0.7, 0.6)]
        pl, sl = run_(pm_of([(c, 0.25) for c in loud])); case("planted_loud_hues_WARN_COLOR_LOUD", "COLOR_LOUD" in codes(pl) and all(x["severity"] == "WARN" for x in pl), (codes(pl), sl.get("harmony", {}).get("loud_count")))
        muted = [hx(12, 0.3, 0.75), hx(58, 0.28, 0.8), hx(136, 0.25, 0.65), hx(265, 0.25, 0.55)]
        case("muted_voices_no_COLOR_LOUD", "COLOR_LOUD" not in codes(run_(pm_of([(c, 0.25) for c in muted]))[0]))
        case("one_loud_voice_no_COLOR_LOUD", "COLOR_LOUD" not in codes(run_(pm_of([(hx(58, 0.8, 0.95), 0.2), (hx(12, 0.3, 0.75), 0.4), (hx(136, 0.28, 0.65), 0.4)]))[0]))
        even = [hx(HM.pos_hue(i), 0.6, 0.8) for i in range(12)]
        case("planted_equal_hues_WARN_COLOR_EQUAL_HUES", "COLOR_EQUAL_HUES" in codes(run_(pm_of([(c, 1 / 12) for c in even]))[0]))
        case("dominant_hue_no_COLOR_EQUAL_HUES", "COLOR_EQUAL_HUES" not in codes(run_(pm_of([(hx(200, 0.5, 0.7), 0.8), (hx(20, 0.5, 0.7), 0.2)]))[0]))
        # ramps: planted palettes, painted as bands of their tones
        def ramp_bands(name_tones): return [(st.pal.c[n][t], fr) for n, t, fr in name_tones]
        OPS.apply(st, {"op": "palette", "colors": {"flat": tones(120, 120, 120, 0.6, 0.7), "same": tones(30, 40, 42, 0.6, 0.7), "ws": tones(210, 180, 230, 0.6, 0.7), "cs": tones(30, 12, 48, 0.6, 0.7), "over": tones(90, 80, 100, 0.4, 0.7, sl=0.8)}}, "p2")
        pf = run_(pm_of(ramp_bands([("flat", "base", 0.4), ("flat", "shadow", 0.3), ("flat", "light", 0.3)])))[0]
        case("planted_same_hue_shadow_WARN_COLOR_NO_HUE_SHIFT", "COLOR_NO_HUE_SHIFT" in codes(pf), codes(pf))
        ps_ = run_(pm_of(ramp_bands([("same", "base", 0.4), ("same", "shadow", 0.3), ("same", "light", 0.3)])))[0]
        case("planted_light_shadow_same_way_WARN_COLOR_TEMP_SAME", "COLOR_TEMP_SAME" in codes(ps_), codes(ps_))
        pm_ = run_(pm_of(ramp_bands([("ws", "base", 0.2), ("ws", "shadow", 0.15), ("ws", "light", 0.15), ("cs", "base", 0.2), ("cs", "shadow", 0.15), ("cs", "light", 0.15)])))
        case("planted_mixed_light_temperature_WARN_COLOR_TEMP_MIXED", "COLOR_TEMP_MIXED" in codes(pm_[0]), (codes(pm_[0]), pm_[1].get("harmony_light")))
        po = run_(pm_of(ramp_bands([("over", "base", 0.4), ("over", "shadow", 0.3), ("over", "light", 0.3)])))[0]
        case("planted_saturated_light_WARN_COLOR_SAT_RAMP", "COLOR_SAT_RAMP" in codes(po), codes(po))
        pg, sg = run_(pm_of([(st.pal.c["ws"]["base"], 0.5), (st.pal.c["ws"]["shadow"], 0.25), (st.pal.c["ws"]["light"], 0.25)])); case("harmony_ramp_warm_light_passes", not ({"COLOR_NO_HUE_SHIFT", "COLOR_TEMP_SAME", "COLOR_TEMP_MIXED"} & codes(pg)), codes(pg))
        # focal contrast: a focal point in the flat part of the picture
        pmf = np.zeros((120, 160, 4), np.float32); pmf[..., :3] = 0.5; pmf[..., 3] = 1.0
        pmf[10:50, 10:50, :3] = np.tile(np.array([0.1, 0.9], np.float32), (40, 20))[..., None]    # a high-contrast corner
        pc1, sc1 = HM.run(st, pmf, (70.0, 45.0)); pc2, sc2 = HM.run(st, pmf, (15.0, 15.0))
        case("planted_flat_focal_WARN_FOCAL_CONTRAST", "FOCAL_CONTRAST" in codes(pc1) and "FOCAL_CONTRAST" not in codes(pc2), (sc1.get("composition2"), sc2.get("composition2")))
        # background layers are excluded from the subject; check runs harmony and adds no FAIL
        dbg, sbg = mk(td, "harmbg", [{"op": "palette", "colors": dict(PAL, wash="#3355aa")}, {"op": "layer", "name": "bg", "kind": "vector"},
                                     {"op": "shape", "layer": "bg", "id": "w", "shape": {"type": "poly", "points": [[0, 0], [120, 0], [120, 120], [0, 120]]}, "fill": "wash"},
                                     {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "stroke", "layer": "ink", "id": "b", "gesture": {"g": "ellipse", "c": [60, 60], "r": [20, 20]}}])
        pmb = R.composite(sbg, None); pmbs, sub = HM.subject_pm(sbg, pmb); case("harmony_excludes_background_layers", sub and pmbs[..., 3].mean() < pmb[..., 3].mean(), float(pmbs[..., 3].mean()))
        dg, sg_ = mk(td, "harm_good", BALL); pb, stb = CK.run(dg, sg_, room=ROOM, target_px=64)
        hcodes = {"COLOR_LOUD", "COLOR_EQUAL_HUES", "COLOR_NO_HUE_SHIFT", "COLOR_TEMP_SAME", "COLOR_TEMP_MIXED", "COLOR_SAT_RAMP", "FOCAL_CONTRAST"}
        case("harmony_runs_in_check_and_never_FAILs", "harmony" in stb and not [x for x in pb if x["code"] in hcodes and x["severity"] == "FAIL"], stb.get("harmony", {}).get("scope"))
    guard("harmony", harmony)

    def colour_lookups():
        import colorbook as CB
        r, c = CB.lookup("emotion", name="love", case=1); case("palettes_emotion_returns_base_and_accent", c == 0 and r["case"]["base"][0].startswith("#") and r["case"]["accent"], r["case"]["title"])
        r, c = CB.lookup("emotion", name="nope"); case("palettes_unknown_name_is_bad_input", c == 2 and r["problems"][0]["code"] == "BAD_INPUT", c)
        r, c = CB.lookup("hair-eye", name="red"); case("palettes_hair_eye_has_personality", c == 0 and r["pairs"][0]["personality"], len(r["pairs"]))
        r, c = CB.lookup("world", name="spring"); case("palettes_world_has_colours", c == 0 and len(r["colors"]) >= 4, len(r["colors"]))
    guard("colour_lookups", colour_lookups)

    def portrait_recipe():
        import portrait as PT
        SP = {"op": "portrait", "name": "v", "at": [400, 335], "h": 430, "yaw": 28, "pitch": 2, "roll": -3}
        def build(**kw):
            d, st = mk(td, f"pt_{len(cases)}_{abs(hash(json.dumps(kw, sort_keys=True))) % 99999}", [dict(SP, **kw)], w=800, h=1000, ppu=1)
            return d, st
        d1, st1 = build()
        ids = {it["id"] for L in st1.layers for it in L.items}
        case("portrait_items_editable_by_id", {"v_face", "v_iris_l", "v_dress", "v_lock_fr_a", "v_arm_near"} <= ids, len(ids))
        k = chash(st1)
        _, st2 = build(); case("portrait_replay_identical", chash(st2) == k, chash(st2))
        pr, stt = PT.check(st1)
        case("portrait_good_no_FAIL", not [p for p in pr if p["severity"] == "FAIL"], [(p["code"], p["severity"]) for p in pr])
        d, st = mk(td, "pt_edit", [SP, {"op": "edit", "target": "v_lip_upper", "set": {"fill": "#ff00ff"}}], w=800, h=1000, ppu=1)
        case("portrait_edit_by_id_regenerates", st.find_item("v_lip_upper")[1]["spec"]["fill"] == "#ff00ff", "lip")
        # garment is derived from the body: moving the neckline moves the dress and its trim together
        _, sa = build(garment={"dip": .66}); _, sb = build(garment={"dip": .86})
        da = PT._geom(sa, "v_dress").bounds[1]; db = PT._geom(sb, "v_dress").bounds[1]
        ta = np.asarray(sa.find_item("v_dress_trim")[1]["centre"][0])[:, 1].max(); tb = np.asarray(sb.find_item("v_dress_trim")[1]["centre"][0])[:, 1].max()
        case("portrait_neckline_moves_dress_and_trim", tb > ta + 30 and PT._geom(sa, "v_dress").area > PT._geom(sb, "v_dress").area, (ta, tb, da, db))
        # the far eye narrows by projection; the head turns as one object
        _, st0 = build(yaw=0); _, st3 = build(yaw=-30)
        w0 = st0.portraits["v"]["forms"]["eyes"]; w3 = st3.portraits["v"]["forms"]["eyes"]
        case("portrait_far_eye_narrows_with_turn", abs(w0["l"]["w"] - w0["r"]["w"]) < 2 and w3["l"]["w"] < .85 * w3["r"]["w"], (w0["l"]["w"], w3["l"]["w"], w3["r"]["w"]))
        # planted relationship defects
        def planted(extra):
            base = [SP] + extra
            d_, s_ = mk(td, f"pt_pl_{len(cases)}", base, w=800, h=1000, ppu=1)
            return PT.check(s_)[0]
        def has(pr_, code, sev=None): return any(p["code"] == code and (sev is None or p["severity"] == sev) for p in pr_)
        small_box = {"type": "rect", "xywh": [340, 690, 80, 40]}
        p_ = planted([{"op": "edit", "target": "v_dress", "set": {"shape": small_box}}]); case("planted_torso_exposed_FAIL", has(p_, "PORTRAIT_TORSO_EXPOSED", "FAIL"), [x["code"] for x in p_])
        nl = np.asarray(st1.find_item("v_dress_trim")[1]["centre"][0]) + np.array([95.0, 0]); gest = {"g": "points", "points": nl.round(2).tolist(), "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"}
        p_ = planted([{"op": "edit", "target": "v_dress_trim", "set": {"gesture": gest}}]); case("planted_neckline_off_sternum_WARN", has(p_, "PORTRAIT_NECKLINE_STERNUM", "WARN"), [x["code"] for x in p_])
        escape = {"type": "poly", "points": [[50, 60], [760, 60], [760, 120], [50, 120]]}
        p_ = planted([{"op": "edit", "target": "v_face_shade", "set": {"shape": escape}}]); case("planted_shade_escapes_owner_FAIL", has(p_, "PORTRAIT_SHADE_ESCAPE", "FAIL"), [x["code"] for x in p_])
        narrow = {"type": "poly", "points": [[150, 660], [172, 660], [168, 1000], [150, 1000]]}
        p_ = planted([{"op": "edit", "target": "v_arm_near", "set": {"shape": narrow}}]); case("planted_arm_width_mismatch", has(p_, "PORTRAIT_ARM_WIDTH"), [x["code"] for x in p_])
        cover = {"op": "shape", "layer": "hair_front", "id": "v_lock_cover", "shape": {"type": "poly", "points": [[200, 300], [620, 300], [620, 400], [200, 400]]}, "fill": "#771144", "line": None}
        p_ = planted([cover]); case("planted_brow_hidden_WARN", has(p_, "PORTRAIT_BROW_HIDDEN", "WARN"), [x["code"] for x in p_])
        out_iris = {"type": "ellipse", "c": [60, 60], "r": [20, 30]}
        p_ = planted([{"op": "edit", "target": "v_iris_l", "set": {"shape": out_iris}}]); case("planted_iris_outside_FAIL", has(p_, "PORTRAIT_IRIS_OUTSIDE", "FAIL"), [x["code"] for x in p_])
        stray = {"op": "shape", "layer": "hair_front", "id": "v_lock_stray", "shape": {"type": "poly", "points": [[300, 380], [520, 470], [522, 473], [302, 384]]}, "fill": "#771144", "line": None}
        p_ = planted([stray]); case("planted_stray_strand_WARN", has(p_, "PORTRAIT_STRAND_ACROSS", "WARN"), [x["code"] for x in p_])
        neck_slim = {"type": "poly", "points": [[390, 480], [410, 480], [410, 640], [390, 640]]}
        p_ = planted([{"op": "edit", "target": "v_neck", "set": {"shape": neck_slim}}]); case("planted_neck_too_thin_WARN", has(p_, "PORTRAIT_NECK_WIDTH", "WARN"), [x["code"] for x in p_])
        # check runs portrait rules without failing good documents, and plain documents get none
        pb, stb = CK.run(*mk(td, "pt_ck", [SP], w=800, h=1000, ppu=1))
        case("portrait_rules_run_in_check", "v_neck_w_h" in stb and not [p for p in pb if p["code"].startswith("PORTRAIT_") and p["severity"] == "FAIL"], stb.get("v_neck_w_h"))
        d_ball, s_ball = mk(td, "pt_plain", BALL); pc_, _ = PT.check(s_ball); case("portrait_rules_ignore_other_docs", pc_ == [], pc_)
    guard("portrait_recipe", portrait_recipe)

    # ---------------------------------------------------------------- 9 pen is unharmed (easel builds on it)
    def pen_ok():
        r = subprocess.run([sys.executable, os.path.join(core.TOOLS, "pen", "cli.py"), "selftest"], capture_output=True, text=True)
        try: res = json.loads(r.stdout)["result"]
        except ValueError: res = "ERROR"
        case("pen_selftest_still_passes", res == "PASS", res)
    guard("pen", pen_ok)

    # ---------------------------------------------------------------- 10 tests/test_*.py, each in its own process
    fast = is_fast()
    discovered = run_discovered(fast=fast)

    bad = [c for c in cases if not c["ok"]]
    problems = [{"code": "SELFTEST", "where": c["case"], "detail": c["detail"], "fix": "easel regression", "severity": "FAIL"} for c in bad]
    for d in discovered: problems += d["problems"]
    failed = bad or any(not d["ok"] for d in discovered)
    passed = len(cases) - len(bad) + sum(d["passed"] for d in discovered)
    total = len(cases) + sum(d["total"] for d in discovered)
    skipped = [d["file"] for d in discovered if d.get("skipped")]
    return {"tool": "easel.selftest", "result": "FAIL" if failed else "WARN" if problems else "PASS", "passed": passed, "total": total,
            "mode": "fast" if fast else "full", "skipped": skipped, "subset": [f"tests/{b}" for b in FAST_SUBSET] if fast else [],
            "builtin": {"passed": len(cases) - len(bad), "total": len(cases)}, "discovered": discovered,
            "cases": cases, "dir": td, "problems": problems,
            "next_actions": ["this was the FAST selftest: run the full suite (without --fast or EASEL_SELFTEST_FAST) before calling a phase done"] if fast else []}


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
