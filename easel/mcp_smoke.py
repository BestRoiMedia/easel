#!/usr/bin/env python3
"""Smoke test for easel/mcp_server.py over a real stdio MCP connection (official SDK client). Free: no paid calls.

  <TOOLS_DIR>/anim/mcp/.venv/bin/python <TOOLS_DIR>/easel/mcp_smoke.py
Prints one JSON object: result PASS|FAIL, the tools listed and each call's verdict. Exit 0 = PASS. The test document
lives in a temp folder inside Games/_tools/easel/ (paths must be inside Games) and is deleted afterwards.
Takes about a minute. It does NOT run the easel selftest: `easel_doctor(selftest=true)` runs every tests/test_*.py and takes about 15 minutes.
"""
import asyncio, json, os, shutil, subprocess, sys, tempfile

from mcp import Client
from mcp.client.stdio import StdioServerParameters

HERE = os.path.dirname(os.path.abspath(__file__))
GAMES = os.path.dirname(os.path.dirname(HERE))
CLI_PY = os.path.join(os.path.dirname(HERE), ".venv", "bin", "python")
EXPECTED = {"easel_new", "easel_op", "easel_batch", "easel_history", "easel_amend", "easel_look", "easel_check",
            "easel_export", "easel_docs", "easel_doctor", "easel_find", "easel_schema", "easel_example", "easel_validate", "easel_update", "easel_preview", "easel_deps", "easel_scene",
            "easel_query", "easel_explain", "easel_critique", "easel_correct", "easel_package", "easel_inspect", "easel_refs", "easel_explore"}
OPS = [{"op": "palette", "colors": {"brass": "#c8963c", "cream": "#f2e3c4"}},
       {"op": "layer", "name": "ink", "kind": "vector"},
       {"op": "stroke", "layer": "ink", "id": "ball", "gesture": {"g": "ellipse", "c": [50, 50], "r": [30, 28]}},
       {"op": "stroke", "layer": "ink", "id": "band", "gesture": {"g": "c_curve", "from": [21, 50], "to": [79, 50], "bulge": 0.1}, "snap_ends": 3},
       {"op": "flats", "lineart": ["ink"], "close_gap": 2.5, "seeds": [[50, 38, "brass", "top"], [50, 66, "cream", "bottom"]]},
       {"op": "outline", "layer": "ink", "source": ["flats"], "weight": "outer"},
       {"op": "shade", "source": "flats", "mode": "two_tone"}]
KEYFILE = "api" + ".env"   # only used to prove the server REFUSES key files; nothing is ever opened


def payload(res):
    sc = getattr(res, "structured_content", None)
    if sc:
        return sc.get("result", sc) if isinstance(sc.get("result"), dict) else sc
    for c in res.content:
        if getattr(c, "text", None):
            try: return json.loads(c.text)
            except ValueError: return {"raw": c.text[:400]}
    return {}


async def main():
    tmp = tempfile.mkdtemp(prefix="_smoke_tmp_", dir=HERE); rel = os.path.relpath(tmp, GAMES); doc = f"{rel}/ball"
    out = {"calls": {}}
    params = StdioServerParameters(command=sys.executable, args=[os.path.join(HERE, "mcp_server.py")], cwd=GAMES)
    try:
        async with Client(params, read_timeout_seconds=600) as c:
            names = sorted(t.name for t in (await c.list_tools()).tools)
            out["tools"] = names; out["missing_tools"] = sorted(EXPECTED - set(names))

            async def call(label, name, args):
                p = payload(await c.call_tool(name, args)); out["calls"][label] = p; return p

            await call("doctor", "easel_doctor", {})
            await call("new", "easel_new", {"doc": doc, "w": 100, "h": 100})
            await call("batch", "easel_batch", {"doc": doc, "ops": OPS})
            await call("op", "easel_op", {"doc": doc, "op": {"op": "rim", "source": "flats", "width": 0.05}})
            await call("look", "easel_look", {"doc": doc, "view": "sheet", "bg": "#2b2433"})
            await call("check", "easel_check", {"doc": doc, "room": "#2b2433", "target_px": 64})
            await call("export_psd", "easel_export", {"doc": doc, "format": "psd", "out": f"{rel}/ball.psd"})
            await call("export_svg", "easel_export", {"doc": doc, "format": "svg", "out": f"{rel}/ball.svg", "vector_only": True})
            await call("undo", "easel_history", {"doc": doc, "action": "undo"})
            await call("log", "easel_history", {"doc": doc, "action": "log"})
            await call("check_after_undo", "easel_check", {"doc": doc, "room": "#2b2433", "target_px": 64})
            await call("docs", "easel_docs", {"topic": "gestures"})
            await call("find", "easel_find", {"query": "how do I change a neckline"})
            await call("schema", "easel_schema", {"op": "stroke"})
            await call("validate", "easel_validate", {"ops": [{"op": "stroke", "layer": "ink", "weigth": 2, "gesture": {"g": "line", "from": [1, 1], "to": [9, 9]}}]})
            await call("preview", "easel_preview", {"doc": doc, "ops": [{"op": "note", "text": "x"}]})
            await call("update", "easel_update", {"doc": doc, "target": "ball", "set": {"weight": 2.0}, "dry_run": True})
            await call("deps", "easel_deps", {"doc": doc, "item": "ball"})
            await call("scene", "easel_scene", {"doc": doc})
            await call("query", "easel_query", {"doc": doc, "what": "bounds", "item": "ball"})
            await call("explain", "easel_explain", {"doc": doc, "item": "ball"})
            await call("guard_outside", "easel_new", {"doc": "/etc/evil", "w": 10, "h": 10})
            await call("guard_secret_op", "easel_op", {"doc": doc, "op": {"op": "palette", "from_bible": KEYFILE}})
            await call("guard_secret_path", "easel_op", {"doc": doc, "op": {"op": "reference", "path": "Grimwood Manors/AuthKey_X.p8"}})
            await call("guard_flag", "easel_export", {"doc": doc, "format": "png", "out": "-rf"})
        direct = json.loads(subprocess.run([CLI_PY, os.path.join(HERE, "easel.py"), "check", os.path.join(GAMES, doc), "--room", "#2b2433",
                                            "--target-px", "64"], cwd=GAMES, capture_output=True, text=True).stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    C = out["calls"]
    checks = {
        "tools_listed": not out["missing_tools"],
        "doctor_ok": C["doctor"].get("result") in ("PASS", "WARN"),
        "new_ok": C["new"].get("result") == "PASS",
        "batch_ok": C["batch"].get("result") in ("PASS", "WARN") and len(C["batch"].get("ops", [])) == len(OPS),
        "op_preview": bool(C["op"].get("preview_png")),
        "look_png": str(C["look"].get("png", "")).endswith(".png"),
        "check_has_verdict": C["check"].get("result") in ("PASS", "WARN", "FAIL") and "problems" in C["check"],
        "check_identical_to_cli": [p["code"] for p in C["check_after_undo"].get("problems", [])] == [p["code"] for p in direct.get("problems", [])],
        "psd_ok": C["export_psd"].get("result") == "PASS",
        "svg_ok": C["export_svg"].get("result") in ("PASS", "WARN"),
        "undo_ok": C["undo"].get("result") == "PASS",
        "log_ok": len(C["log"].get("ops", [])) == len(OPS) + 2,
        "docs_ok": "contour_hatch" in C["docs"].get("text", ""),
        "find_ok": C["find"].get("results", [{}])[0].get("name") == "garment" and "how_to_change" in C["find"],
        "schema_ok": "gesture" in C["schema"].get("schema", {}).get("properties", {}),
        "validate_catches_typo": any("weight" in " ".join(p.get("suggestions", [])) for p in C["validate"].get("problems", [])) and C["validate"].get("committed") is False,
        "preview_ok": C["preview"].get("doc_changed") is False,
        "update_dry_ok": C["update"].get("result") in ("PASS", "WARN") and C["update"].get("doc_changed") is False,
        "deps_ok": "item" in C["deps"], "scene_ok": "summary" in C["scene"],
        "query_ok": (C["query"].get("answer") or {}).get("bbox") is not None, "explain_ok": C["explain"].get("result") in ("PASS", "WARN"),
        "guards_refuse": all(C[g].get("result") == "REFUSED" for g in ("guard_outside", "guard_secret_op", "guard_secret_path", "guard_flag")),
    }
    summary = {"result": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "tools": out["tools"],
               "calls": {k: {kk: v.get(kk) for kk in ("result", "problems") if kk in v} for k, v in C.items() if k != "docs"}}
    print(json.dumps(summary, indent=1, default=str))
    return 0 if summary["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
