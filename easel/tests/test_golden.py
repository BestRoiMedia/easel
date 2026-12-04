#!/usr/bin/env python3
"""Golden replay corpus: every example document is rebuilt from its ops in a fresh process and its canvas hash is compared
with golden/manifest.json. Any difference is a FAIL unless golden/changes.jsonl has an entry that explains it.

  test_golden.py                                   verify the corpus; one JSON verdict; exit 1 on FAIL
  test_golden.py --only poker,kai                  verify a subset
  test_golden.py --accept "why the pixels changed" [--only ...]
                                                   record the current drift as change entries (the only legitimate way past a drift)
  test_golden.py --one NAME                        worker: replay NAME in this process, print its hashes

Prefer gating a pixel-changing fix behind st.engine_level: golden documents replay at level 1, so a gated fix causes no drift.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, scratch  # noqa: E402

GOLDEN = os.path.join(EASEL, "golden")
MANIFEST = os.path.join(GOLDEN, "manifest.json")
CHANGES = os.path.join(GOLDEN, "changes.jsonl")
MIN_REASON = 12


def load_manifest():
    return json.load(open(MANIFEST))


def load_changes():
    """(entries in file order, problems for lines that are not valid entries)"""
    entries = []; bad = []
    if not os.path.exists(CHANGES): return entries, bad
    for i, line in enumerate(open(CHANGES), 1):
        if not line.strip() or line.lstrip().startswith("#"): continue
        try: e = json.loads(line)
        except ValueError as err:
            bad.append(f"line {i}: not JSON ({err})"); continue
        why = str(e.get("reason", "")).strip()
        missing = [k for k in ("doc", "from", "to") if not e.get(k)]
        if missing: bad.append(f"line {i}: missing {', '.join(missing)}"); continue
        if len(why) < MIN_REASON or why.upper().startswith("TODO"):
            bad.append(f"line {i} ({e['doc']}): needs a real reason, got {why!r}"); continue
        entries.append(dict(e, key=e.get("key", "canvas")))
    return entries, bad


def expected_hash(base, doc, key, changes):
    """walk the change entries of one doc/key from the baseline; the last 'to' is what the engine must produce now"""
    now = base
    for c in changes:
        if c["doc"] != doc or c["key"] != key: continue
        if c["from"] != now: return None, f"change entry {c['from']}->{c['to']} does not follow the chain (expected from={now})"
        now = c["to"]
    return now, None


def canvas_hash(st, frame=None):
    import render as R
    return hashlib.sha1(np.round(R.composite(st, frame) * 255).astype(np.uint8).tobytes()).hexdigest()[:16]


def read_ops(path):
    out = []
    for line in open(path):
        s = line.strip()
        if s and not s.startswith("#") and not s.startswith("//"): out.append(json.loads(s))
    return out


def replay(entry, workdir):
    """rebuild one entry from its ops file(s) at its recorded canvas and engine level"""
    from core import Doc
    c = entry["canvas"]
    d = Doc.create(os.path.join(workdir, entry["name"]), c["w"], c["h"], c["ppu"], c["seed"], engine_level=entry.get("engine_level", 1))
    n = 0
    for f in entry["ops"]:
        for op in read_ops(os.path.join(EASEL, f)):
            d.append(op); n += 1
    st = d.state(keep=False)
    hashes = {"canvas": canvas_hash(st)}
    if st.timeline:   # the canvas shows frame 0; the other cels are pinned one by one
        for k in range(1, st.timeline["frames"]): hashes[f"frame:{k}"] = canvas_hash(st, k)
    return {"name": entry["name"], "ops_applied": n, "hashes": hashes}


def worker(name):
    entry = next(e for e in load_manifest()["docs"] if e["name"] == name)
    td = scratch("easel_golden_")
    try: print(json.dumps(replay(entry, td)))
    finally: shutil.rmtree(td, ignore_errors=True)


def replay_fresh(name):
    """one document in its own interpreter: a hash can never depend on what another document left behind"""
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", name], capture_output=True, text=True, timeout=900)
    if r.returncode != 0: return None, r.stderr.strip()[-500:] or f"exit {r.returncode}"
    return json.loads(r.stdout.strip().splitlines()[-1]), None


def sha1_file(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def env_differences(pinned):
    import core
    return {k: (core.versions().get(k), v) for k, v in pinned.items() if core.versions().get(k) != v}


def covered_files(manifest):
    return {f for d in manifest["docs"] for f in d["ops"]} | {x["path"] for x in manifest.get("excluded", [])}


def all_example_logs():
    out = []
    for root, _, files in os.walk(os.path.join(EASEL, "examples")):
        for f in files:
            if f.endswith(".jsonl"): out.append(os.path.relpath(os.path.join(root, f), EASEL))
    return sorted(out)


def verify(only=None):
    C = Cases("easel.test_golden")
    manifest = load_manifest(); docs = manifest["docs"]
    if only: docs = [d for d in docs if d["name"] in only]
    C.case("selection_not_empty", docs, f"--only matched nothing: {only}")
    changes, bad = load_changes()
    C.case("change_entries_valid", not bad, "; ".join(bad), code="GOLDEN_CHANGE_INVALID",
           fix=f"each line of golden/changes.jsonl needs doc, from, to and a reason of at least {MIN_REASON} characters")
    envdiff = env_differences(manifest.get("environment", {}))
    if not only:
        missing = sorted(set(all_example_logs()) - covered_files(manifest))
        C.case("every_example_log_accounted_for", not missing, missing, code="GOLDEN_UNCOVERED",
               fix="add the new log to golden/manifest.json docs, or to excluded with a reason")
    for e in docs:
        def one():
            for f, want in zip(e["ops"], e["ops_sha1"]):
                if sha1_file(os.path.join(EASEL, f)) != want:
                    C.case(f"{e['name']}:ops_file_unchanged", False, f"{f} differs from the file the hash was pinned from", code="GOLDEN_OPS_CHANGED",
                           fix="restore the ops file; the corpus pins existing logs, do not edit them"); return
            res, err = replay_fresh(e["name"])
            if res is None:
                C.case(f"{e['name']}:replays", False, err, code="GOLDEN_REPLAY_FAILED", fix="a golden document must rebuild from its ops alone"); return
            drift = []
            for key, base in e["hashes"].items():
                exp, chain_err = expected_hash(base, e["name"], key, changes)
                got = res["hashes"].get(key)
                if chain_err: drift.append(f"{key}: {chain_err}")
                elif got != exp: drift.append(f"{key}: expected {exp}, got {got}")
            detail = "; ".join(drift) + (f"; library versions differ from the pinned ones: {envdiff}" if envdiff and drift else "")
            C.case(f"{e['name']}:replay_matches_golden", not drift, detail, code="GOLDEN_DRIFT",
                   fix='unintended: find the engine change that moved pixels. Intended: gate it behind st.engine_level, or record it with '
                       '`tests/test_golden.py --accept "why"`')
        C.guard(e["name"], one)
    C.case("library_versions_match_pins", not envdiff, envdiff, code="ENV_DRIFT", severity="WARN",
           fix="install the pinned versions from golden/manifest.json environment, or expect drift on this install")
    C.finish(corpus=len(docs))


def accept(reason, only):
    if len(reason.strip()) < MIN_REASON or reason.strip().upper().startswith("TODO"):
        sys.exit(f"--accept needs a real reason (at least {MIN_REASON} characters)")
    manifest = load_manifest(); changes, bad = load_changes()
    if bad: sys.exit("fix golden/changes.jsonl first: " + "; ".join(bad))
    added = []
    for e in manifest["docs"]:
        if only and e["name"] not in only: continue
        res, err = replay_fresh(e["name"])
        if res is None: sys.exit(f"{e['name']} did not replay: {err}")
        for key, base in e["hashes"].items():
            exp, chain_err = expected_hash(base, e["name"], key, changes)
            if chain_err: sys.exit(f"{e['name']} {key}: {chain_err}")
            got = res["hashes"][key]
            if got != exp:
                added.append({"doc": e["name"], "key": key, "from": exp, "to": got, "reason": reason.strip(), "date": time.strftime("%Y-%m-%d")})
    with open(CHANGES, "a") as f:
        for a in added: f.write(json.dumps(a) + "\n")
    print(json.dumps({"tool": "easel.test_golden.accept", "added": added}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--one"); ap.add_argument("--only"); ap.add_argument("--accept")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    if a.one: worker(a.one)
    elif a.accept is not None: accept(a.accept, only)
    else: verify(only)
