"""recipe op: a compiled recipe applied as one undoable step. The op carries its own compiled ops (spec_status decision: semantic commands compile to ordinary ops), so replay never reads the recipe library.
Compile with recipes/run.py. `overrides` on the op edits a sub-op by id (handled by ops.apply), so `update` keeps working."""
import hashlib, json
from core import BadOp

OP_DOC = r"""
RECIPE (Phase 33: reviewed recipe library, recipes/run.py compiles a recipe id, version and parameters to ordinary ops)
 recipe {"recipe": "heads.constructed_head", "version": "1.0.0", "params": {...}, "compiled": [ORDINARY OPS], "sha": "COMPILE_SHA", "id": "my_head"}
  applies the embedded compiled ops as one undoable step. Replay never reads the library. Make the op with:
  `python recipes/run.py compile RECIPE_ID --params '{...}' --embed` and paste it, or `python recipes/run.py apply DOC RECIPE_ID --params '{...}'`.
  Find recipes with `recipes/run.py list`; a recipe's stages, ranges, failures and provenance with `recipes/run.py show RECIPE_ID`.
"""


def compiled_sha(ops):
    return hashlib.sha1(json.dumps(ops, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()[:16]


def h_recipe(st, op, oid):
    import ops as OPS
    sub = op.get("compiled")
    if not isinstance(sub, list):
        raise BadOp(f"recipe {op.get('recipe', '?')}: no compiled ops", "compile it: python recipes/run.py compile RECIPE_ID --params '{...}' --embed (a recipe op holds its own compiled ops so replay never depends on the library)")
    if op.get("sha") and compiled_sha(sub) != op["sha"]:
        raise BadOp(f"recipe {op.get('recipe', '?')}: compiled ops do not match their recorded sha", "recompile with recipes/run.py; do not hand-edit the compiled list (use overrides or a project correction)")
    for s in sub: OPS.apply(st, s, oid)
    st.op_info = dict(getattr(st, "op_info", None) or {}, recipe=op.get("recipe"), version=op.get("version"), compiled_ops=len(sub))


HANDLERS = {"recipe": h_recipe}
