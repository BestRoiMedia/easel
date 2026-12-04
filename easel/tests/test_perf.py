#!/usr/bin/env python3
"""Phase 34: tiled raster storage, incremental and windowed rendering, previews, crash safety, recovery, migrations, stress.
Interruption tests really kill a child process (SIGKILL at random moments, and os._exit at planted points inside a write).
Timings go in the verdict's "timings" (measured on a machine that also runs other work; they are for orientation, only generous bounds are asserted).
One JSON verdict; exit 1 on FAIL."""
import copy, hashlib, json, os, random, shutil, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, render as R, ops as OPS  # noqa: E402
from core import Doc, Tiles, BadOp, Layer  # noqa: E402

C = Cases("easel.test_perf")
TD = scratch("easel_perf_")
PY = sys.executable
EX = os.path.join(EASEL, "examples")
TIMES = {}
n_doc = [0]
PAL = {"op": "palette", "colors": {"ink": "#1d1520", "skin": "#e3b48c", "dress": "#334488", "paper": "#f4efe6", "gold": "#c8963c"}}


def timed(name, fn):
    t = time.perf_counter(); r = fn(); TIMES[name] = round(time.perf_counter() - t, 4); return r


def newpath(prefix="d"):
    n_doc[0] += 1
    return os.path.join(TD, f"{prefix}{n_doc[0]}")


def mk(ops, w=200, h=200, ppu=2, seed=3, level=None):
    d = Doc.create(newpath(), w, h, ppu, seed, engine_level=level)
    d.begin()
    for op in ops: d.append(op)
    d.commit()
    return d


def rect_op(layer, iid, x, y, w, h, fill="dress"):
    return {"op": "shape", "layer": layer, "id": iid, "shape": {"type": "rect", "xywh": [x, y, w, h]}, "fill": fill, "line": None}


def read_ops(path):
    return [json.loads(l) for l in open(path) if l.strip() and l.strip()[0] not in "#/"]


def corpus_doc(name):
    table = {"lantern": ("lantern/lantern.ops.jsonl", 240, 280, 2, 7), "poker": ("poker/poker.ops.jsonl", 100, 210, 3, 4), "kai": ("kai/kai_anime_v7.ops.jsonl", 400, 460, 2, 31)}
    f, w, h, ppu, seed = table[name]
    return lambda level=1: mk(read_ops(os.path.join(EX, f)), w, h, ppu, seed, level)


def hash8(pm): return hashlib.sha1(np.round(pm * 255).astype(np.uint8).tobytes()).hexdigest()[:16]


# ===================================================================== tiles
def tiles():
    rng = np.random.default_rng(5)
    variants = {"random_rgba": rng.random((130, 200, 4)).astype(np.float32), "empty": np.zeros((130, 200, 4), np.float32), "uniform": np.full((96, 96, 4), .5, np.float32),
                "tiny": rng.random((3, 2, 4)).astype(np.float32), "mask": rng.random((70, 40)).astype(np.float32), "one_tile_edge": rng.random((64, 65, 4)).astype(np.float32)}
    weird = np.zeros((130, 200, 4), np.float32); weird[0, 0] = -0.0; weird[1, 1] = np.nan; weird[80, 100, 2] = 1e-40; variants["negzero_nan_denormal"] = weird
    for name, a in variants.items():
        b = Tiles.from_array(a).to_array()
        C.case(f"tiles_roundtrip_exact_{name}", b.tobytes() == a.tobytes() and b.shape == a.shape and b.dtype == a.dtype, str(a.shape))
    a = variants["random_rgba"]; t = Tiles.from_array(a)
    for box in [(0, 0, 7, 9), (60, 60, 70, 70), (199, 129, 200, 130), (1, 120, 200, 130)]:
        C.case(f"tiles_crop_equals_slice_{box}", t.crop(*box).tobytes() == a[box[1]:box[3], box[0]:box[2]].tobytes())
    sparse = np.zeros((1024, 1024, 4), np.float32); sparse[5, 5] = 1
    t = Tiles.from_array(sparse)
    C.case("sparse_tiles_cost_a_tiny_fraction", t.nbytes < sparse.nbytes / 100, f"{t.nbytes} vs {sparse.nbytes}")
    uni = np.full((640, 640, 4), .25, np.float32)
    C.case("uniform_tiles_store_one_pixel", Tiles.from_array(uni).nbytes < uni.nbytes / 50, Tiles.from_array(uni).nbytes)
    d = a.copy(); C.case("diff_bbox_none_when_identical", Tiles.from_array(a).diff_bbox(d) is None)
    d[100, 150, 1] += .1
    bb = Tiles.from_array(a).diff_bbox(d)
    C.case("diff_bbox_is_tile_aligned_around_the_change", bb is not None and bb[0] <= 150 < bb[2] and bb[1] <= 100 < bb[3] and bb[2] - bb[0] == 64 and bb[3] - bb[1] <= 64, bb)
    pl = rng.random((10, 10, 3)).astype(np.float32); t2 = Tiles.from_array(np.zeros((10, 10, 4), np.float32))
    C.case("diff_bbox_shape_mismatch_is_whole_canvas", t2.diff_bbox(pl) == (0, 0, 10, 10), t2.diff_bbox(pl))


def layer_parking():
    L = Layer("p", "raster"); a = (np.random.default_rng(1).random((90, 90, 4)) * 0).astype(np.float32); a[3:9, 3:9] = np.array([.4, .3, .2, .5], np.float32)
    L.px = a; ref = a.copy()
    freed = L.park()
    C.case("park_freed_memory", freed > 0 and L._arr is None and L.has_px(), freed)
    got = L.px
    C.case("parked_layer_reads_back_exactly", got.tobytes() == ref.tobytes() and L._arr is not None and L._tiles is None)
    L.px[10, 10] = 1.0; L.touch(); L.park()
    C.case("in_place_edit_survives_parking", (L.px[10, 10] == 1.0).all() and L.px.tobytes() != ref.tobytes())
    L2 = copy.copy(L); L2.px = None
    C.case("shallow_copy_is_independent_of_original_rasters", L.px is not None and L2.px is None)
    d = mk([PAL, {"op": "layer", "name": "bg", "kind": "raster"}]); st = d.state(); B = st.layer("bg")
    B.px = np.zeros((st.H, st.W, 4), np.float32); B.px[10:30, 10:30] = np.array([.2, .4, .6, 1.0], np.float32); B.touch(); before = hash8(R.composite(st))
    d.snapshot(st, "probe"); import gzip, pickle
    C.case("snapshot_stores_tiles_not_a_live_array", (lambda s: s.layer("bg")._tiles is not None and s.layer("bg")._arr is None)(pickle.load(gzip.open(d.p("cache", "probe.pkl.gz")))))
    st2 = pickle.load(gzip.open(d.p("cache", "probe.pkl.gz")))
    C.case("snapshot_roundtrip_same_pixels", hash8(R.composite(st2)) == before)
    sz = os.path.getsize(d.p("cache", "probe.pkl.gz"))
    C.case("snapshot_of_sparse_raster_stays_small", sz < st.W * st.H * 16 / 200, sz)
    C.case("live_tile_snapshot_did_not_disturb_the_open_state", B._arr is not None and hash8(R.composite(st)) == before)


def budget():
    d = mk([PAL] + [{"op": "layer", "name": f"v{i}", "kind": "vector"} for i in range(6)] + [rect_op(f"v{i}", f"r{i}", 10 + i * 8, 20, 30, 40) for i in range(6)], 900, 800, 2)
    st = d.state(keep=False); full = hash8(R.composite(st)); bytes_full = R.layer_buffers_bytes(st)[0]
    old = core.RASTER_BUDGET_MB; core.RASTER_BUDGET_MB = 40
    try:
        st2 = d.state(keep=False); h = hash8(R.composite(st2)); live, parked = R.layer_buffers_bytes(st2)
        C.case("over_budget_render_buffers_are_parked", live <= 40 << 20 and parked > 0, (live, parked, bytes_full))
        C.case("parked_buffers_do_not_change_the_composite", h == full, (h, full))
        C.case("parked_again_composite_same", hash8(R.composite(st2)) == full)
    finally: core.RASTER_BUDGET_MB = old
    # raster layers between ops
    d2 = mk([PAL], 512, 512, 1); st3 = d2.state(keep=False)
    for i in range(6):
        L = Layer(f"r{i}", "raster"); L.px = np.zeros((st3.H, st3.W, 4), np.float32); L.px[100 + i, 100:140] = .5; st3.layers.append(L)
    h0 = hash8(R.composite(st3)); freed = core.park_rasters(st3, budget_mb=5)
    live2 = sum(L._arr.nbytes for L in st3.layers if L._arr is not None)
    C.case("park_rasters_enforces_budget", live2 <= 5 << 20 and freed > 0, (live2, freed))
    C.case("parked_rasters_same_composite", hash8(R.composite(st3)) == h0)
    # a whole replay under a tiny budget in a fresh process matches an unconstrained one
    code = ("import sys,hashlib,json;sys.path.insert(0,%r);import numpy as np,core,render as R;d=core.Doc(%r);st=d.state(keep=False);print(hashlib.sha1(np.round(R.composite(st)*255).astype(np.uint8).tobytes()).hexdigest()[:16])" % (EASEL, d.path))
    a = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=dict(os.environ, EASEL_RASTER_BUDGET_MB="8")).stdout.strip()
    b = subprocess.run([PY, "-c", code], capture_output=True, text=True).stdout.strip()
    C.case("fresh_process_replay_hash_independent_of_budget", a and a == b == full, (a, b, full))


# ===================================================================== windows and views
def windows():
    rng = random.Random(9)
    for nm, lvl in [("poker", 1), ("lantern", 1), ("kai", 1), ("lantern", 2), ("kai", 2)]:
        d = corpus_doc(nm)(lvl); st = d.state(keep=False); full = R.composite(st); bad = 0
        for _ in range(5):
            x0 = rng.randrange(0, st.W - 20); y0 = rng.randrange(0, st.H - 20); x1 = min(st.W, x0 + rng.randrange(10, 300)); y1 = min(st.H, y0 + rng.randrange(10, 300))
            w = R.composite(st, rect=(x0, y0, x1, y1))
            if w.tobytes() != full[y0:y1, x0:x1].tobytes(): bad += 1
        C.case(f"rect_composite_is_exactly_the_full_slice_{nm}_l{lvl}", bad == 0, f"{bad} of 5 windows differ")
    d = mk([PAL, {"op": "layer", "name": "a", "kind": "vector"}, rect_op("a", "x", 5, 5, 20, 20)]); st = d.state(keep=False)
    try: R.composite(st, rect=(0, 0, st.W + 5, 10)); ok = False
    except ValueError: ok = True
    C.case("rect_outside_canvas_refused", ok)
    # empty-source and masks stay exact through the content box path (planted: mask + blend modes)
    from shapely.geometry import Point
    d2 = mk([PAL], 320, 320, 2); st2 = d2.state(keep=False)
    for i, (mode, op_) in enumerate([("normal", 1.0), ("multiply", .7), ("screen", .5), ("erase", 1.0), ("behind", .6), ("soft_light", .8), ("add", .9), ("color", .5)]):
        L = Layer(f"b{i}", "vector", blend=mode, opacity=op_); st2.layers.append(L)
        L.items.append({"id": f"c{i}", "kind": "shape", "spec": {}, "pieces": [(Point(40 + i * 28, 60 + 13 * i).buffer(16 + 3 * i), "#%02x7040" % (40 + 20 * i), 1.0)], "centre": None, "geom": None}); L.touch()
    masked = st2.layers[3]; masked.mask = np.zeros((st2.H, st2.W), np.float32); masked.mask[:300, :] = .5; masked.touch()
    # content-box blending against the plain full-canvas blend
    a = R.composite(st2); saved = R._blend_in; R._blend_in = lambda o, b, m, op, box="unknown": R.blend_over(o, b, m, op)
    try: b = R.composite(st2)
    finally: R._blend_in = saved
    C.case("content_box_blending_equals_full_canvas_blending_all_modes", a.tobytes() == b.tobytes(), hash8(a) + " vs " + hash8(b))


def views():
    d = corpus_doc("lantern")(1); st = d.state(keep=False)
    v = R.View(st); r0 = v.update()
    C.case("view_first_update_is_full", r0["full"] and r0["pm"].tobytes() == R.composite(st).tobytes())
    r1 = v.update()
    C.case("view_no_change_means_no_work", r1["dirty"] is None and not r1["layers"], r1["dirty"])
    rng = random.Random(4); from shapely.geometry import Point; ids = 0; ok = True; sizes = []
    vec = [L for L in st.layers if L.kind in core.VECTOR_KINDS and L.export]
    for i in range(14):
        L = rng.choice(vec); action = rng.choice(("add", "add", "recolour", "remove", "move"))
        items = list(core.raw_items(L))
        if action == "add" or not items:
            ids += 1; L.items.append({"id": f"v{ids}", "kind": "shape", "spec": {}, "pieces": [(Point(rng.uniform(20, 220), rng.uniform(20, 260)).buffer(rng.uniform(2, 20)), "#ff3344", 1.0)], "centre": None, "geom": None})
        elif action == "recolour":
            it = rng.choice(items); it["pieces"] = [(g, "#22ccaa", o) for g, c, o in it["pieces"]]
        elif action == "remove":
            L.items.remove(rng.choice(items))
        else:
            it = rng.choice(items)
            from shapely import affinity
            it["pieces"] = [(affinity.translate(g, 3, -2), c, o) for g, c, o in it["pieces"]]
        L.touch()
        r = v.update(); ok = ok and r["pm"].tobytes() == R.composite(st).tobytes()
        if r["dirty"]: sizes.append(((r["dirty"][2] - r["dirty"][0]) * (r["dirty"][3] - r["dirty"][1])) / (st.W * st.H))
    C.case("view_exact_after_random_item_edits", ok)
    C.case("view_dirty_windows_are_small", sizes and float(np.median(sizes)) < .5, [round(s, 3) for s in sizes])
    # order, blend, opacity, visibility: the whole canvas repaints
    L = vec[0]; L.opacity = .5
    r = v.update()
    C.case("view_stack_change_repaints_everything", r["full"] and r["pm"].tobytes() == R.composite(st).tobytes())
    L.opacity = 1.0; r = v.update(); C.case("view_opacity_restored", r["pm"].tobytes() == R.composite(st).tobytes())
    # raster layer change
    d2 = mk([PAL, {"op": "layer", "name": "bg", "kind": "raster"}], 256, 256, 2); st2 = d2.state(keep=False)
    B = st2.layer("bg"); B.px = np.zeros((st2.H, st2.W, 4), np.float32); v2 = R.View(st2); v2.update()
    B.px[100:110, 50:60] = np.array([.2, .4, .6, 1.0], np.float32); B.touch()
    r2 = v2.update()
    C.case("view_raster_change_window_covers_the_edit", r2["dirty"] and r2["dirty"][0] <= 50 and r2["dirty"][1] <= 100 and r2["dirty"][2] >= 60 and (r2["dirty"][2] - r2["dirty"][0]) <= 128, r2["dirty"])
    C.case("view_raster_change_matches_composite", r2["pm"].tobytes() == R.composite(st2).tobytes())
    # fast (draft) mode: close to the final, and it cannot leak into the final path
    d3 = corpus_doc("kai")(1); st3 = d3.state(keep=False); v3 = R.View(st3, fast=True); v3.update()
    L3 = [L for L in st3.layers if L.kind in core.VECTOR_KINDS and L.export][-1]
    ids3 = 0
    for i in range(10):
        ids3 += 1; L3.items.append({"id": f"f{ids3}", "kind": "shape", "spec": {}, "pieces": [(Point(30 + 18 * i, 50 + 9 * i).buffer(11), "#ff3344", 1.0)], "centre": None, "geom": None}); L3.touch()
        rf = v3.update()
    chk = v3.check()
    C.case("fast_view_is_labelled_draft", rf["exact"] is False)
    C.case("fast_view_within_a_few_levels_of_final", chk["max_8bit"] <= 12 and chk["pixels"] < 400, chk)
    C.case("fast_view_buffers_do_not_enter_the_final_cache", all(not isinstance(c[1], np.ndarray) or id(c[1]) not in {id(b) for b in v3.bufs.values()} for c in st3.render_cache.values()))
    TIMES["fast_view_vs_final_max_8bit"] = chk["max_8bit"]; TIMES["fast_view_vs_final_pixels"] = chk["pixels"]


def previews():
    d = corpus_doc("kai")(1); st = d.state(keep=False)
    p, k = R.preview(st, scale=.5)
    C.case("preview_half_is_half_size", k == 2 and p.shape[:2] == (st.H // 2, st.W // 2), (k, p.shape))
    full = R.composite(st)
    from PIL import Image
    small = np.asarray(Image.fromarray(((np.clip(full[..., :3], 0, 1)) * 255 + .5).astype(np.uint8)).resize((p.shape[1], p.shape[0]), Image.BOX), np.float32) / 255
    C.case("preview_resembles_the_final", float(np.abs(small - np.clip(p[..., :3], 0, 1)).mean()) < .03, float(np.abs(small - np.clip(p[..., :3], 0, 1)).mean()))
    w, k = R.preview(st, scale=.5, rect=(100, 120, 500, 640))
    C.case("preview_window_size", k == 2 and w.shape[:2] == (260, 200), w.shape)
    p1, k1 = R.preview(st, scale=1.0)
    C.case("scale_one_preview_is_the_final_composite", k1 == 1 and p1.tobytes() == full.tobytes())


def store():
    d = corpus_doc("poker")(1); st = d.state();
    h = hash8(R.composite(st)); files = os.listdir(d.p("cache", "raster"))
    C.case("store_written_for_a_kept_state", len(files) >= 1, len(files))
    d2 = Doc(d.path); st2 = d2.state()
    calls = [0]; orig = R.svg_to_premult
    def counted(*a, **k): calls[0] += 1; return orig(*a, **k)
    R.svg_to_premult = counted
    try:
        h2 = hash8(R.composite(st2))
        C.case("second_run_reads_every_layer_from_disk_no_resvg", calls[0] == 0 and h2 == h, (calls[0], h2, h))
        for f in os.listdir(d.p("cache", "raster"))[:1]:
            open(os.path.join(d.p("cache", "raster"), f), "wb").write(b"garbage")
        st3 = Doc(d.path).state(); h3 = hash8(R.composite(st3))
        C.case("damaged_store_file_is_only_a_cache_miss", h3 == h and calls[0] >= 1, (h3, calls[0]))
    finally: R.svg_to_premult = orig
    d4 = corpus_doc("poker")(1); st4 = d4.state(keep=False); R.composite(st4)
    C.case("keep_false_never_touches_the_store", not os.path.exists(d4.p("cache", "raster")))


# ===================================================================== interruption and recovery
WRITER = r'''
import json, os, sys
sys.path.insert(0, %(easel)r)
import core
from core import Doc
mode = sys.argv[1]; path = sys.argv[2]
if mode == "append":
    d = Doc(path)
    i = 0
    while True:
        i += 1
        d.append({"op": "note", "text": "x" * (20 + i %% 900), "seq": i}); print(i, flush=True)
if mode == "die_between_log_and_refs":       # the log is synced, refs.json is not replaced yet
    d = Doc(path); real = core.atomic_json
    def boom(*a, **k): os._exit(9)
    d.append({"op": "note", "text": "kept"}); core.atomic_json = boom
    d.append({"op": "note", "text": "orphan"}); os._exit(1)
if mode == "die_mid_refs_write":             # the temp file is complete, the rename never happens
    d = Doc(path); real = os.replace
    def boom(a, b):
        if b.endswith("refs.json"): os._exit(9)
        return real(a, b)
    os.replace = boom
    d.append({"op": "note", "text": "x"}); os._exit(1)
if mode == "die_mid_log_write":              # a partial record reaches the file, like a kill inside write()
    d = Doc(path)
    fd = os.open(d.p("log.jsonl"), os.O_WRONLY | os.O_APPEND); os.write(fd, b'{"id":"partial","parent"'); os.close(fd); os._exit(9)
if mode == "die_mid_snapshot":               # killed while the snapshot file is being written
    d = Doc(path); st = d.state(keep=False); real = os.replace
    def boom(a, b):
        if ".pkl.gz" in b: os._exit(9)
        return real(a, b)
    os.replace = boom; d.snapshot(st, "probe"); os._exit(1)
if mode == "die_mid_create":
    real = os.rename
    def boom(a, b): os._exit(9)
    os.rename = boom; Doc.create(path, 100, 100); os._exit(1)
if mode == "replay_slow":                    # a long replay: killed from outside after its checkpoint
    core.CHECKPOINT_SECONDS = 0.0
    real_snapshot = Doc.snapshot
    def snap(self, st, key):
        real_snapshot(self, st, key); print("checkpoint", flush=True)
    Doc.snapshot = snap
    import ops as OPS
    real_apply = OPS.apply
    def slow(*a):
        import time; time.sleep(.05); return real_apply(*a)
    OPS.apply = slow
    d = Doc(path); d.state(); print("done", flush=True)
'''


def writer_file():
    f = os.path.join(TD, "writer.py")
    if not os.path.exists(f): open(f, "w").write(WRITER % {"easel": EASEL})
    return f


def child(mode, path, wait=False):
    return subprocess.run([PY, writer_file(), mode, path], capture_output=True, text=True) if wait else subprocess.Popen([PY, writer_file(), mode, path], stdout=subprocess.PIPE, text=True)


def good_doc(d, expect_notes_at_least=0):
    d2 = Doc(d if isinstance(d, str) else d.path); st = d2.state(keep=False)
    ok = isinstance(json.load(open(d2.p("refs.json"))), dict)
    return ok and len(d2.effective()[0]) >= expect_notes_at_least, d2


def sigkill_loop():
    d = mk([PAL]); path = d.path; rng = random.Random(77); survived = 0; counts = []
    for round_ in range(7):
        p = child("append", path)
        target = rng.randrange(20, 120); n = 0
        for line in p.stdout:
            n = int(line);
            if n >= target: break
        time.sleep(rng.random() * .01)
        p.send_signal(signal.SIGKILL); p.wait()
        ok, d2 = good_doc(path)
        survived += 1 if ok else 0; counts.append(n)
        C.case(f"sigkill_round_{round_}_document_opens_and_replays", ok, (n, d2.torn))
        # the counted ops are on disk; only the very last may be torn or an orphan
        notes = sum(1 for r in d2.chain() if r["op"].get("op") == "note")
        before = 0 if round_ == 0 else counts_sum[0]
        C.case(f"sigkill_round_{round_}_no_acknowledged_op_lost", notes >= before + n, (notes, before, n))
        counts_sum[0] = notes
    TIMES["sigkill_rounds"] = len(counts); TIMES["sigkill_ops_per_round"] = counts
counts_sum = [0]


def planted_kills():
    for mode, label in (("die_between_log_and_refs", "a_crash_between_log_and_refs"), ("die_mid_refs_write", "killed_inside_refs_write"), ("die_mid_log_write", "partial_log_record")):
        d = mk([PAL]); path = d.path; head0 = Doc(path).head
        r = child(mode, path, wait=True)
        C.case(f"{label}_child_really_died", r.returncode == 9, r.returncode)
        ok, d2 = good_doc(path); C.case(f"{label}_document_opens_and_replays", ok, d2.torn)
        if mode == "die_between_log_and_refs":
            C.case("orphan_op_kept_in_the_log", d2.head != "" and len(d2.orphans()) == 1, d2.orphans())
            C.case("orphan_not_on_the_branch", all(r2["op"].get("text") != "orphan" for r2 in d2.chain()))
            rep = d2.recover(pin=True)
            C.case("recover_pins_the_lost_op_as_a_branch", rep["branches_added"] and d2.refs["branches"][rep["branches_added"][0]] == rep["orphan_tips"][0], rep)
            d3 = Doc(path); C.case("recovered_branch_survives_reopen", rep["branches_added"][0] in d3.refs["branches"] and d3.head == d2.head)
            name = rep["branches_added"][0]; d3.refs["head"] = name; d3.save_refs(); notes = [r2["op"]["text"] for r2 in d3.chain() if r2["op"].get("op") == "note"]
            C.case("the_orphan_op_is_reachable_on_its_branch", notes == ["kept", "orphan"], notes)
        if mode == "die_mid_refs_write":
            C.case("refs_parse_after_kill_during_refs_write", isinstance(json.load(open(d2.p("refs.json"))).get("branches"), dict))
            C.case("temp_file_of_dead_writer_removed_on_open", not [x for x in os.listdir(d2.path) if ".tmp" in x], os.listdir(d2.path))
        if mode == "die_mid_log_write":
            C.case("torn_tail_reported", d2.torn is not None and d2.torn["text"].startswith('{"id":"partial"'), d2.torn)
            d2.append({"op": "note", "text": "after"}); d3 = Doc(path)
            C.case("next_write_recovers_the_log", d3.torn is None and [r2["op"]["text"] for r2 in d3.chain() if r2["op"].get("op") == "note"][-1] == "after")
    # snapshot and create
    d = mk([PAL, {"op": "layer", "name": "v", "kind": "vector"}, rect_op("v", "a", 5, 5, 40, 40)])
    Doc(d.path).state()
    r = child("die_mid_snapshot", d.path, wait=True)
    C.case("killed_during_snapshot_child_really_died", r.returncode == 9, r.returncode)
    d2 = Doc(d.path); st = d2.state(); C.case("killed_snapshot_leaves_the_document_usable", st.layer("v") is not None)
    C.case("no_half_written_snapshot_is_ever_named_pkl_gz", not [x for x in os.listdir(d.p("cache")) if x.endswith(".pkl.gz.tmp")], os.listdir(d.p("cache"))[:6])
    p = newpath("create_")
    r = child("die_mid_create", p, wait=True)
    C.case("killed_during_create_child_really_died", r.returncode == 9, r.returncode)
    C.case("half_created_document_is_never_a_document", not os.path.exists(p + ".easel"), os.listdir(TD)[:20])
    d3 = Doc.create(p, 80, 80)
    C.case("create_again_after_killed_create_works", os.path.isdir(d3.path) and d3.head is None)
    # checkpoint resume
    d = mk([PAL] + [{"op": "layer", "name": "v", "kind": "vector"}] + [rect_op("v", f"a{i}", i % 80, 5, 10, 10) for i in range(40)])
    p = child("replay_slow", d.path); seen = 0
    for line in p.stdout:
        if line.strip() == "checkpoint":
            seen += 1
            if seen >= 3: break
    p.send_signal(signal.SIGKILL); p.wait()
    d2 = Doc(d.path); C.case("interrupted_replay_left_a_checkpoint", len([f for f in os.listdir(d.p("cache")) if f.endswith(".pkl.gz")]) >= 1)
    st = d2.state(); C.case("resumed_replay_applied_only_the_tail", len(st.replayed) < 40 and len(st.replayed) >= 1, len(st.replayed))
    C.case("resumed_replay_has_all_items", len(list(core.raw_items(st.layer("v")))) == 40)


def planted_files():
    d = mk([PAL]); path = d.path; d.append({"op": "note", "text": "one"})
    open(d.p("refs.json"), "w").write('{"head": "main", "bran')
    d2 = Doc(path)
    C.case("torn_refs_rebuilt_from_the_log", d2.recovered.get("refs_rebuilt") and d2.head == d2.order[-1], d2.recovered)
    C.case("torn_refs_kept_for_inspection", os.path.exists(d2.p("refs.json.corrupt")))
    open(d2.p("log.jsonl.tmp999999"), "w").write("x"); dead = 999999
    d3 = Doc(path)
    C.case("dead_writers_temp_file_removed", dead and "log.jsonl.tmp999999" not in os.listdir(d3.path), d3.recovered)
    open(d2.p("log.jsonl.tmp%d" % os.getpid()), "w").write("x")
    d4 = Doc(path)
    C.case("a_live_writers_temp_file_is_never_removed", f"log.jsonl.tmp{os.getpid()}" in os.listdir(d4.path))
    os.remove(d2.p("log.jsonl.tmp%d" % os.getpid()))
    # rewrite is one transaction
    d = mk([PAL, {"op": "layer", "name": "v", "kind": "vector"}, rect_op("v", "a", 1, 1, 9, 9), rect_op("v", "b", 2, 2, 9, 9)])
    before = open(d.p("log.jsonl"), "rb").read(), open(d.p("refs.json"), "rb").read(); target = d.chain()[2]["id"]
    real = d.append; calls = [0]
    def flaky(op, rid=None):
        calls[0] += 1
        if calls[0] == 2: raise RuntimeError("planted crash inside rewrite")
        return real(op, rid)
    d.append = flaky
    try: d.rewrite(target, rect_op("v", "a", 5, 5, 9, 9)); C.case("rewrite_planted_crash_raised", False)
    except RuntimeError: C.case("rewrite_planted_crash_raised", True)
    C.case("failed_rewrite_left_no_trace_on_disk", (open(d.p("log.jsonl"), "rb").read(), open(d.p("refs.json"), "rb").read()) == before)
    del d.__dict__["append"]; d2 = Doc(d.path)
    C.case("failed_rewrite_document_still_replays", len(d2.chain()) == 4 and d2.state(keep=False) is not None)
    bk, _ = d2.rewrite(target, rect_op("v", "a", 5, 5, 9, 9)); d3 = Doc(d.path)
    C.case("rewrite_keeps_backup_branch", bk in d3.refs["branches"] and d3.state(keep=False).find_item("b") is not None)


def migrations():
    d = mk([PAL, {"op": "layer", "name": "v", "kind": "vector"}, rect_op("v", "a", 10, 10, 30, 30)]); path = d.path; h0 = hash8(R.composite(d.state(keep=False)))
    old_v = core.FORMAT_VERSION; ran = []
    def step(p, meta):
        ran.append(p); meta["upgraded"] = True; return meta
    try:
        core.FORMAT_VERSION = 2; core.MIGRATIONS.clear(); core.MIGRATIONS[1] = step
        d2 = Doc(path)
        C.case("v1_document_auto_migrates", d2.format == 2 and d2.migrated == [2] and len(ran) == 1, (d2.format, d2.migrated))
        C.case("migration_keeps_a_meta_backup", json.load(open(d2.p("meta.v1.json")))["easel"] == 1)
        C.case("migrated_meta_recorded_on_disk", json.load(open(d2.p("meta.json")))["easel"] == 2 and json.load(open(d2.p("meta.json")))["upgraded"])
        C.case("migrated_document_replays_the_same_pixels", hash8(R.composite(d2.state(keep=False))) == h0)
        d3 = Doc(path)
        C.case("migration_runs_once", d3.migrated == [] and len(ran) == 1, (d3.migrated, len(ran)))
        core.MIGRATIONS.clear(); core.FORMAT_VERSION = old_v; p2 = mk([PAL]).path; core.FORMAT_VERSION = 2    # a format-1 document, with no step registered
        try: Doc(p2); C.case("gap_in_migrations_refused", False)
        except BadOp as e: C.case("gap_in_migrations_refused", e.code == "MIGRATION_MISSING" and "no migration" in str(e), str(e))
    finally:
        core.FORMAT_VERSION = old_v; core.MIGRATIONS.clear()
    p3 = mk([PAL]).path; meta = json.load(open(os.path.join(p3, "meta.json"))); meta["easel"] = old_v + 1; json.dump(meta, open(os.path.join(p3, "meta.json"), "w"))
    try: Doc(p3); C.case("newer_format_refused", False)
    except BadOp as e: C.case("newer_format_refused", "only understands up to" in str(e), str(e))


def missing_resource():
    png = os.path.join(TD, "ref.png")
    from PIL import Image
    Image.new("RGB", (20, 20), "#804020").save(png)
    d = mk([PAL, {"op": "reference", "path": png, "layer": "refl", "at": [0, 0], "width": 50}])
    st = d.state(); C.case("resource_present_replays", st.layer("refl") is not None)
    shutil.rmtree(d.p("cache")); os.remove(png)
    try: Doc(d.path).state(keep=False); C.case("missing_image_precise_error", False, "no error raised")
    except BadOp as e:
        C.case("missing_image_precise_error", e.code == "RESOURCE_MISSING" and png in str(e) and "reference" in str(e) and e.fix and e.path == png, f"{e} | fix: {e.fix}")
    except Exception as e: C.case("missing_image_precise_error", False, f"{type(e).__name__}: {e}")
    d2 = mk([PAL, {"op": "reference", "path": os.path.join(TD, "nope.png"), "layer": "refl"}])
    r = subprocess.run([PY, os.path.join(EASEL, "easel.py"), "log", d2.path], capture_output=True, text=True, timeout=300)
    C.case("log_of_a_document_with_a_missing_resource_still_lists_its_ops", r.returncode == 0 or "RESOURCE" in r.stdout, (r.returncode, r.stdout[-200:]))


# ===================================================================== id index
def index_matches():
    d = mk([PAL, {"op": "layer", "name": "a", "kind": "vector"}, {"op": "layer", "name": "b", "kind": "vector"}]); st = d.state(keep=False); rng = random.Random(21)
    A = st.layer("a"); B = st.layer("b"); bad = 0
    def brute_new(base):
        ids = {it["id"] for L in st.layers for it in core.raw_items(L)}
        if base not in ids: return base
        k = 2
        while f"{base}_{k}" in ids: k += 1
        return f"{base}_{k}"
    for step_ in range(3000):
        L = rng.choice((A, B)); act = rng.random(); items = list(core.raw_items(L))
        if act < .55:
            L.items.append({"id": f"i{rng.randrange(400)}", "pieces": [], "kind": "x"}); L.touch()
        elif act < .7 and items:
            L.items.remove(rng.choice(items)); L.touch()
        elif act < .8 and items:
            it = rng.choice(items); list.remove(L.items, it); L.touch()              # around the class, as depend.py does
        elif act < .9 and items:
            i = rng.randrange(len(items)); list.__setitem__(L.items, i, dict(items[i], tag=step_)); L.touch()       # same id, new dict, as put_item does
        else:
            L.items = [dict(x) for x in items]; L.touch()
        probe = f"i{rng.randrange(420)}"
        if st.new_item_id(probe) != brute_new(probe): bad += 1
        hit = any(probe == it["id"] for Lx in st.layers for it in core.raw_items(Lx))
        try: got = st.find_item(probe); ok2 = hit and got[1]["id"] == probe
        except BadOp: ok2 = not hit
        if not ok2: bad += 1
    C.case("id_index_agrees_with_brute_force_under_random_mutation", bad == 0, bad)
    # a cel renames copied items in place: the document keeps no duplicate ids
    d2 = mk([PAL, {"op": "layer", "name": "cel", "kind": "vector"}, rect_op("cel", "x", 5, 5, 5, 5), rect_op("cel", "x@1", 9, 9, 5, 5)])
    st2 = d2.state(keep=False)
    OPS.apply(st2, {"op": "cel", "from": "cel", "to": "cel@2", "frame": 2}, "c1")
    ids = [it["id"] for L in st2.layers for it in core.raw_items(L)]
    C.case("cel_rename_produces_no_duplicate_ids", len(ids) == len(set(ids)) and any("@2" in i for i in ids), ids)


# ===================================================================== engine level
def engine_level():
    d = Doc.create(newpath(), 60, 60); C.case("new_documents_are_level_2", d.engine_level == 2 and d.meta["engine_level"] == 2, d.engine_level)
    C.case("engine_level_constant_is_2", core.ENGINE_LEVEL == 2)
    meta_path = d.p("meta.json"); m = json.load(open(meta_path)); m.pop("engine_level"); json.dump(m, open(meta_path, "w"))
    C.case("absent_key_still_means_level_1", Doc(d.path).state(keep=False).engine_level == 1)
    import colour as CL
    ops1 = [PAL, {"op": "layer", "name": "base", "kind": "fill"}, {"op": "layer", "name": "shade", "kind": "shading"}, rect_op("base", "b", 40, 40, 100, 100, "skin"), rect_op("shade", "s", 60, 40, 60, 100, "dress")]
    d1 = mk(ops1, level=2); st1 = d1.state(keep=False)
    C.case("clip_fringe_none_at_level_2", CL.clip_fringe(st1) == (0, 0.0), CL.clip_fringe(st1))
    d0 = mk(ops1, level=1); st0 = d0.state(keep=False)
    C.case("clip_fringe_still_computed_at_level_1", isinstance(CL.clip_fringe(st0)[1], float))
    out_ops = [PAL, {"op": "layer", "name": "f", "kind": "fill"}, {"op": "shape", "layer": "f", "id": "blob", "shape": {"type": "ellipse", "c": [100, 100], "r": 60}, "fill": "skin", "line": None}, {"op": "layer", "name": "ink", "kind": "vector"}, {"op": "outline", "layer": "ink", "source": ["f"], "weight": 4}]
    a = mk(out_ops, level=1).state(keep=False); b = mk(out_ops, level=2).state(keep=False)
    ga = a.layer("ink").items[0]["pieces"][0][0]; gb = b.layer("ink").items[0]["pieces"][0][0]
    C.case("outline_level_1_is_the_legacy_kernel", abs(ga.area - gb.area) > 1e-3 or ga.equals_exact(gb, 1e-6) is False, (ga.area, gb.area))
    C.case("outline_level_2_is_valid_and_near_the_legacy_area", gb.is_valid and abs(ga.area - gb.area) / ga.area < .15, (ga.area, gb.area, gb.is_valid))


# ===================================================================== stress
def stress_10k():
    n = 10000; layers = 5
    ops = [PAL] + [{"op": "layer", "name": f"v{k}", "kind": "vector"} for k in range(layers)]
    d = Doc.create(newpath(), 1600, 1200, 1.5, 3, engine_level=2); d.begin()
    rng = random.Random(8)
    for op in ops: d.append(op)
    t0 = time.perf_counter()
    for i in range(n):
        x, y = rng.uniform(0, 1590), rng.uniform(0, 1190)
        d.append(rect_op(f"v{i % layers}", f"it{i}", x, y, rng.uniform(.5, 6), rng.uniform(.5, 6), rng.choice(("dress", "skin", "gold"))))
    d.commit(); TIMES["stress_log_write_10k_s"] = round(time.perf_counter() - t0, 3)
    st = timed("stress_replay_10k_s", lambda: d.state(keep=False))
    N = len(list(core.raw_items(st.layer("v0")))) * layers
    C.case("stress_document_really_has_10k_items", N == n, N)
    C.case("stress_replay_under_budget", TIMES["stress_replay_10k_s"] < 900, TIMES["stress_replay_10k_s"])
    t = time.perf_counter(); iid = st.new_item_id("fresh"); TIMES["stress_new_item_id_us"] = round((time.perf_counter() - t) * 1e6, 1)
    C.case("stress_new_item_id_cheap", iid == "fresh" and TIMES["stress_new_item_id_us"] < 20000, TIMES["stress_new_item_id_us"])
    t = time.perf_counter(); st.find_item("it9999"); TIMES["stress_find_item_ms"] = round((time.perf_counter() - t) * 1e3, 3)
    pm = timed("stress_full_composite_s", lambda: R.composite(st))
    C.case("stress_composite_interactive_budget", TIMES["stress_full_composite_s"] < 30, TIMES["stress_full_composite_s"])
    w = timed("stress_rect_composite_cached_s", lambda: R.composite(st, rect=(200, 200, 500, 500)))
    C.case("stress_crop_rerender_under_target", TIMES["stress_rect_composite_cached_s"] < 1.0 and w.tobytes() == pm[200:500, 200:500].tobytes(), TIMES["stress_rect_composite_cached_s"])
    L = st.layer("v3"); box = (100, 100, 800, 700)
    r = timed("stress_vector_render_rect_s", lambda: R.render_rect(st, L, box))
    C.case("stress_render_rect_of_a_tenth_of_the_items", r.shape[:2] == (600, 700) and TIMES["stress_vector_render_rect_s"] < 15, TIMES["stress_vector_render_rect_s"])
    v = R.View(st); v.update()
    from shapely.geometry import Point
    L.items.append({"id": "edit", "kind": "shape", "spec": {}, "pieces": [(Point(800, 600).buffer(5), "#ff0000", 1.0)], "centre": None, "geom": None}); L.touch()
    t = time.perf_counter(); up = v.update(); TIMES["stress_view_one_item_edit_s"] = round(time.perf_counter() - t, 4)
    C.case("stress_view_one_item_edit", not up["full"] and up["dirty"] and (up["dirty"][2] - up["dirty"][0]) < 100, (up["dirty"], up["full"]))
    C.case("stress_view_one_item_edit_matches_composite", up["pm"].tobytes() == R.composite(st).tobytes())
    prev, k = timed("stress_preview_quarter_s", lambda: R.preview(st, scale=.25))
    C.case("stress_preview_budget", TIMES["stress_preview_quarter_s"] < 30 and prev.shape[0] == st.H // 4, (TIMES["stress_preview_quarter_s"], prev.shape))


def stress_big_canvas():
    W = 3000; layers = 10
    ops = [PAL] + [{"op": "layer", "name": f"v{k}", "kind": "vector"} for k in range(layers)] + [rect_op(f"v{k}", f"r{k}", 40 * k + 20, 40, 300, 600 - k * 15) for k in range(layers)]
    d = mk(ops, W, 2200, 1, 3, 2); st = d.state(keep=False)
    naive = st.W * st.H * 16 * layers
    old = core.RASTER_BUDGET_MB; core.RASTER_BUDGET_MB = 256
    try:
        t = time.perf_counter(); pm = R.composite(st); TIMES["big_canvas_composite_s"] = round(time.perf_counter() - t, 2)
        live, parked = R.layer_buffers_bytes(st)
        C.case("big_canvas_memory_bounded_by_budget", live <= (256 << 20) + st.W * st.H * 16 and parked < naive / 4, (live, parked, naive))
        TIMES["big_canvas_naive_mb"] = round(naive / 1e6); TIMES["big_canvas_live_mb"] = round(live / 1e6); TIMES["big_canvas_parked_mb"] = round(parked / 1e6)
        t = time.perf_counter(); w = R.composite(st, rect=(100, 100, 400, 500)); TIMES["big_canvas_rect_s"] = round(time.perf_counter() - t, 3)
        C.case("big_canvas_rect_exact", w.tobytes() == pm[100:500, 100:400].tobytes())
        C.case("big_canvas_rect_fast_from_parked_tiles", TIMES["big_canvas_rect_s"] < 2.0, TIMES["big_canvas_rect_s"])
    finally: core.RASTER_BUDGET_MB = old


for name, fn in (("tiles", tiles), ("layer_parking", layer_parking), ("budget", budget), ("windows", windows), ("views", views), ("previews", previews), ("store", store),
                 ("planted_files", planted_files), ("sigkill_loop", sigkill_loop), ("planted_kills", planted_kills), ("migrations", migrations), ("missing_resource", missing_resource),
                 ("index_matches", index_matches), ("engine_level", engine_level), ("stress_10k", stress_10k), ("stress_big_canvas", stress_big_canvas)):
    C.guard(name, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish(timings=TIMES)
