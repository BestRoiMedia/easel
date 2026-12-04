#!/usr/bin/env python3
"""Document-format safety net: format version, engine level, torn log tails, engine_version coverage, import guard, the
drift gate end to end, and test discovery. Planted defects happen in a throwaway copy of the engine, never in the live tree."""
import json, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, copy_engine, run_json, run_py, scratch  # noqa: E402
import core  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_doc_safety")
TD = scratch("easel_docsafety_")
BALL = [{"op": "palette", "colors": {"ink": "#1d1520", "brass": "#c8963c"}}, {"op": "layer", "name": "ink", "kind": "vector"},
        {"op": "stroke", "layer": "ink", "id": "ball", "gesture": {"g": "ellipse", "c": [60, 60], "r": [34, 34]}}]
CLI = os.path.join(EASEL, "easel.py")


def mkdoc(name, ops=BALL, **kw):
    d = Doc.create(os.path.join(TD, name), 120, 120, 2, 3, **kw)
    for op in ops: d.append(op)
    return d


def rewrite_meta(d, **set_keys):
    m = json.load(open(d.p("meta.json")))
    for k, v in set_keys.items():
        if v is None: m.pop(k, None)
        else: m[k] = v
    json.dump(m, open(d.p("meta.json"), "w"))


def refuses(fn, needle):
    try: fn()
    except BadOp as e: return needle in str(e), str(e)
    return False, "accepted"


def fp(doc):
    """fast content fingerprint of a replay: layers and their items' ids and colours (no resvg)"""
    st = doc.state(keep=False)
    return [(L.name, [(it["id"], str(it.get("color"))) for it in L.items]) for L in st.layers], st


def format_versions():
    d = mkdoc("fmt")
    m = json.load(open(d.p("meta.json")))
    C.case("new_doc_writes_format_version", m.get("easel") == core.FORMAT_VERSION and d.format == core.FORMAT_VERSION, m)
    rewrite_meta(d, easel=core.FORMAT_VERSION + 1)
    ok, why = refuses(lambda: Doc(d.path), "easel"); C.case("newer_format_refused", ok, why)
    rewrite_meta(d, easel="one")
    ok, why = refuses(lambda: Doc(d.path), "not a version"); C.case("nonsense_format_refused", ok, why)
    rewrite_meta(d, easel=None)
    C.case("missing_format_reads_as_1", Doc(d.path).format == 1)


def engine_levels():
    d = mkdoc("lvl")
    m = json.load(open(d.p("meta.json")))
    C.case("new_doc_writes_engine_level", m.get("engine_level") == core.ENGINE_LEVEL, m)
    C.case("create_can_pin_engine_level", json.load(open(mkdoc("lvl1", engine_level=1).p("meta.json")))["engine_level"] == 1)
    rewrite_meta(d, engine_level=None)
    legacy = Doc(d.path)
    C.case("missing_engine_level_reads_as_1", legacy.engine_level == 1 and legacy.state(keep=False).engine_level == 1)
    rewrite_meta(d, engine_level=core.ENGINE_LEVEL + 1)
    ok, why = refuses(lambda: Doc(d.path), "engine_level"); C.case("newer_engine_level_refused", ok, why)
    rc, j, _ = run_json(CLI, "new", os.path.join(TD, "cli_lvl"), "--w", "50", "--h", "50")
    C.case("cli_new_reports_format_and_level", rc == 0 and j.get("format") == core.FORMAT_VERSION and j.get("engine_level") == core.ENGINE_LEVEL, j)


def torn_tail():
    clean = mkdoc("torn_ref")
    want, _ = fp(clean)
    d = mkdoc("torn")
    with open(d.p("log.jsonl"), "ab") as f: f.write(b'{"id":"abc","parent":"x","op":{"op":"str')      # a crash mid-append
    size_before = os.path.getsize(d.p("log.jsonl"))
    r = Doc(d.path)
    C.case("torn_tail_is_reported", r.torn and r.torn["line"] == len(BALL) + 1, r.torn)
    C.case("torn_tail_is_not_a_record", len(r.order) == len(BALL), len(r.order))
    got, _ = fp(r)
    C.case("torn_tail_replays_identically", got == want, got == want)
    C.case("reading_never_rewrites_the_log", os.path.getsize(d.p("log.jsonl")) == size_before)
    rc, j, _ = run_json(CLI, "layers", d.path)
    C.case("cli_reports_torn_tail", rc == 0 and j["result"] == "WARN" and any(p["code"] == "LOG_TORN_TAIL" for p in j["problems"]), j.get("problems"))
    # the next write moves the fragment aside and the new record starts cleanly
    op = {"op": "stroke", "layer": "ink", "id": "after", "gesture": {"g": "line", "from": [5, 5], "to": [40, 40]}}
    r.append(op)
    again = Doc(d.path)
    C.case("append_after_tear_is_clean", again.torn is None and [x["op"].get("id") for x in again.chain()][-1] == "after", [x["op"].get("op") for x in again.chain()])
    C.case("torn_fragment_preserved", os.path.exists(d.p("log.torn")) and b'"op":{"op":"str' in open(d.p("log.torn"), "rb").read())
    # a complete last record with its newline lost is kept, and the next write does not glue onto it
    u = mkdoc("unterminated")
    data = open(u.p("log.jsonl"), "rb").read(); open(u.p("log.jsonl"), "wb").write(data.rstrip(b"\n"))
    u2 = Doc(u.path)
    C.case("unterminated_last_record_is_kept", u2.torn is None and len(u2.order) == len(BALL))
    u2.append(op); u3 = Doc(u.path)
    C.case("append_after_unterminated_is_clean", len(u3.order) == len(BALL) + 1 and u3.torn is None, len(u3.order))
    # a bad line in the middle cannot come from a crash
    m = mkdoc("midbad")
    lines = open(m.p("log.jsonl")).read().splitlines(); lines[1] = lines[1][:12]
    open(m.p("log.jsonl"), "w").write("\n".join(lines) + "\n")
    ok, why = refuses(lambda: Doc(m.path), "line 2"); C.case("mid_file_corruption_refused_clearly", ok, why)


def engine_version_coverage():
    root = scratch("easel_engver_"); copy = copy_engine(root)
    try:
        def ver():
            code = f"import sys; sys.path.insert(0, {copy!r}); import core; print(core.engine_version())"
            return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
        v0 = ver()
        t = os.path.join(copy, "templates", "poses.json"); keep = open(t, "rb").read()
        open(t, "ab").write(b"\n")
        C.case("engine_version_covers_template_json", ver() != v0)
        open(t, "wb").write(keep)
        C.case("engine_version_is_reproducible", ver() == v0)
        os.makedirs(os.path.join(copy, "zz_newpkg")); open(os.path.join(copy, "zz_newpkg", "extra.py"), "w").write("X = 1\n")
        C.case("engine_version_covers_new_subpackages", ver() != v0)
        shutil.rmtree(os.path.join(copy, "zz_newpkg"))
        open(os.path.join(copy, "tests", "test_zzz.py"), "w").write("X = 1\n")
        open(os.path.join(copy, "golden", "changes.jsonl"), "a").write("\n")
        os.makedirs(os.path.join(copy, "benchmark"), exist_ok=True); open(os.path.join(copy, "benchmark", "b.py"), "w").write("X = 1\n")
        C.case("tests_and_golden_do_not_change_engine_version", ver() == v0)

        # a template change must not serve a stale snapshot: the second replay after the change replays everything again
        doc = os.path.join(root, "stale")
        code = f"""
import json, sys
sys.path.insert(0, {copy!r})
import core
from core import Doc
d = Doc({doc!r}) if __import__('os').path.isdir({doc + '.easel'!r}) else Doc.create({doc!r}, 60, 60, 2, 1)
if not d.order:
    d.append({{"op": "palette", "colors": {{"ink": "#000000"}}}})
    d.append({{"op": "layer", "name": "ink", "kind": "vector"}})
st = d.state()
print(json.dumps(len(st.replayed)))
"""
        def replayed(): return json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
        first = replayed(); second = replayed()
        open(t, "ab").write(b"\n")
        third = replayed()
        C.case("stale_template_snapshot_not_served", first == 2 and second == 0 and third == 2, [first, second, third])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def import_guard():
    root = scratch("easel_guard_"); copy = copy_engine(root)
    try:
        cli = os.path.join(copy, "easel.py")
        with open(os.path.join(copy, "portrait.py"), "a") as f: f.write("\ndef broken(:\n")
        doc = os.path.join(root, "g")
        run_json(cli, "new", doc, "--w", "120", "--h", "120")
        for op in BALL[:2]: run_json(cli, "op", doc, json.dumps(op), "--no-preview")
        rc, j, _ = run_json(cli, "op", doc, json.dumps(BALL[2]), "--no-preview")
        probs = [p for p in j["problems"] if p["code"] == "MODULE_IMPORT_FAILED"]
        C.case("basic_op_survives_broken_portrait", rc == 0 and j["result"] == "WARN", j)
        C.case("broken_module_error_is_visible", probs and "portrait" in probs[0]["where"] and "SyntaxError" in probs[0]["detail"] and "portrait.py" in probs[0]["detail"], probs)
        rc2, j2, _ = run_json(cli, "op", doc, json.dumps({"op": "portrait", "style": "x"}), "--no-preview")
        detail = j2["problems"][0]["detail"] if j2.get("problems") else ""
        C.case("portrait_op_explains_the_real_cause", rc2 == 2 and "failed to import" in detail and "portrait" in detail, detail)
        r = run_py(cli, "ops")
        C.case("ops_command_lists_what_works_and_what_does_not", r.returncode == 0 and "UNAVAILABLE" in r.stdout and "stroke" in r.stdout, r.stdout[-200:] + r.stderr[-200:])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def drift_gate():
    """a real pixel-changing engine edit in a copy: drift fails; only a reasoned change entry clears it; reverting fails again"""
    root = scratch("easel_drift_"); copy = copy_engine(root)
    try:
        test = os.path.join(copy, "tests", "test_golden.py"); changes = os.path.join(copy, "golden", "changes.jsonl")
        render = os.path.join(copy, "render.py"); orig = open(render).read()
        rc, j, r = run_json(test, "--only", "poker", timeout=300)
        C.case("golden_passes_before_the_defect", rc == 0 and j["result"] != "FAIL", (j["problems"], r.stderr[-200:]))
        with open(render, "a") as f:
            f.write("\n_orig_composite = composite\ndef composite(st, frame=None, include=None, parent=None):\n"
                    "    out = _orig_composite(st, frame, include, parent).copy()\n    if parent is None: out[0, 0, :3] = out[0, 0, :3] * 0.5 + 0.25; out[0, 0, 3] = 1\n    return out\n")
        rc, j, _ = run_json(test, "--only", "poker", timeout=300)
        C.case("planted_pixel_change_fails_golden", rc == 1 and any(p["code"] == "GOLDEN_DRIFT" for p in j["problems"]), j["problems"])
        got = next(p["detail"].split("got ")[1].split(";")[0] for p in j["problems"] if p["code"] == "GOLDEN_DRIFT")
        with open(changes, "a") as f: f.write(json.dumps({"doc": "poker", "from": "c32af449b435cf09", "to": got, "reason": ""}) + "\n")
        rc, j, _ = run_json(test, "--only", "poker", timeout=300)
        C.case("change_entry_without_reason_still_fails", rc == 1 and any(p["code"] == "GOLDEN_CHANGE_INVALID" for p in j["problems"]), j["problems"])
        open(changes, "w").close()
        r = run_py(test, "--accept", "deliberate test change", "--only", "poker", timeout=300)
        C.case("accept_records_a_reasoned_entry", r.returncode == 0 and json.loads(r.stdout)["added"], r.stdout[-300:])
        rc, j, _ = run_json(test, "--only", "poker", timeout=300)
        C.case("reasoned_change_entry_clears_the_drift", rc == 0 and j["result"] != "FAIL", j["problems"])
        open(render, "w").write(orig)
        rc, j, _ = run_json(test, "--only", "poker", timeout=300)
        C.case("reverting_after_accepting_fails_again", rc == 1 and any(p["code"] == "GOLDEN_DRIFT" for p in j["problems"]), j["problems"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def discovery():
    import selftest
    tests = os.path.join(TD, "discover"); os.makedirs(tests)
    verdict = "import json; print(json.dumps({'result': 'PASS', 'passed': 2, 'total': 2, 'problems': []}))"
    open(os.path.join(tests, "test_a_good.py"), "w").write(verdict)
    open(os.path.join(tests, "test_b_syntax.py"), "w").write("def broken(:\n")
    open(os.path.join(tests, "test_c_noverdict.py"), "w").write("print('hello')\n")
    open(os.path.join(tests, "test_d_good.py"), "w").write(verdict)
    open(os.path.join(tests, "helper.py"), "w").write("raise SystemExit(9)\n")
    res = {os.path.basename(d["file"]): d for d in selftest.run_discovered(tests)}
    C.case("discovery_finds_every_test_file_and_nothing_else", sorted(res) == ["test_a_good.py", "test_b_syntax.py", "test_c_noverdict.py", "test_d_good.py"], sorted(res))
    C.case("discovery_runs_tests_around_a_broken_file", res["test_a_good.py"]["ok"] and res["test_d_good.py"]["ok"] and res["test_a_good.py"]["passed"] == 2)
    C.case("broken_file_reported_clearly", not res["test_b_syntax.py"]["ok"] and res["test_b_syntax.py"]["problems"][0]["code"] == "TEST_DISCOVERY"
           and "SyntaxError" in res["test_b_syntax.py"]["problems"][0]["detail"], res["test_b_syntax.py"]["problems"])
    C.case("missing_verdict_reported_clearly", not res["test_c_noverdict.py"]["ok"] and "no JSON verdict" in res["test_c_noverdict.py"]["problems"][0]["detail"], res["test_c_noverdict.py"]["problems"])


for name, fn in (("format_versions", format_versions), ("engine_levels", engine_levels), ("torn_tail", torn_tail),
                 ("engine_version_coverage", engine_version_coverage), ("import_guard", import_guard), ("drift_gate", drift_gate), ("discovery", discovery)):
    C.guard(name, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish()
