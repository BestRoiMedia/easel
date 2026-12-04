"""shared plumbing for tests/test_*.py: the verdict contract, a scratch dir, and a throwaway copy of the engine."""
import json, os, shutil, subprocess, sys, tempfile

TESTS = os.path.dirname(os.path.abspath(__file__))
EASEL = os.path.dirname(TESTS)
TOOLS = os.path.dirname(EASEL)
if EASEL not in sys.path: sys.path.insert(0, EASEL)


def scratch(prefix):
    base = "/private/tmp/claude-501" if os.path.isdir("/private/tmp/claude-501") else None
    return tempfile.mkdtemp(prefix=prefix, dir=base)


class Cases:
    """collects cases; finish() prints the one JSON verdict selftest.py expects and exits 1 on FAIL"""
    def __init__(self, tool): self.tool = tool; self.cases = []; self.problems = []

    def case(self, name, ok, detail="", code="TEST", fix="regression in easel", severity="FAIL"):
        self.cases.append({"case": name, "ok": bool(ok), "detail": str(detail)[:300]})
        if not ok: self.problems.append({"code": code, "where": name, "detail": str(detail)[:600], "fix": fix, "severity": severity})

    def guard(self, name, fn):
        try: fn()
        except Exception as e:  # a crash is a failed case, never a crashed test file
            self.case(name, False, f"{type(e).__name__}: {e}", code="TEST_CRASH")

    def finish(self, **extra):
        passed = sum(1 for c in self.cases if c["ok"])
        failed = any(p["severity"] == "FAIL" for p in self.problems)
        result = "FAIL" if failed else "WARN" if self.problems else "PASS"
        print(json.dumps({"tool": self.tool, "result": result, "passed": passed, "total": len(self.cases),
                          "cases": self.cases, "problems": self.problems, **extra}, indent=1))
        sys.exit(1 if failed else 0)


def copy_engine(dest):
    """a runnable copy of easel at dest/_tools/easel (pen and examples linked, the rest copied) to plant defects in"""
    root = os.path.join(dest, "_tools"); os.makedirs(root)
    os.symlink(os.path.join(TOOLS, "pen"), os.path.join(root, "pen"))
    copy = os.path.join(root, "easel"); os.makedirs(copy)
    for name in os.listdir(EASEL):
        src = os.path.join(EASEL, name)
        if name == "examples": os.symlink(src, os.path.join(copy, name))
        elif name in ("__pycache__", "benchmark", ".DS_Store") or name.startswith("spec_"): continue
        elif os.path.isdir(src): shutil.copytree(src, os.path.join(copy, name), ignore=shutil.ignore_patterns("__pycache__"))
        else: shutil.copy2(src, os.path.join(copy, name))
    return copy


def run_py(path, *args, timeout=600):
    return subprocess.run([sys.executable, path, *args], capture_output=True, text=True, timeout=timeout)


def run_json(path, *args, timeout=600):
    r = run_py(path, *args, timeout=timeout)
    return r.returncode, json.loads(r.stdout), r
