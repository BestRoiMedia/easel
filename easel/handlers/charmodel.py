"""character model ops (Phase 15). See charmodel.py for the model format and what the identity check compares."""
import charmodel as CM
from core import BadOp

OP_DOC = r"""
CHARACTER MODEL (Phase 15: a persistent visual model; drawings compile to ordinary head/figure/garment ops, so replay does not need the model file)
 char_model  {"name": "vesna", "version": 2, "sha": "...", "def": {...definition...}, "approved": {...}|"path": "examples/characters/vesna.model.json"}   declares one immutable version to the document (build it with charmodel.use_op(store)); several versions may be declared
 char_draw   {"model": "vesna", "version"?: n, "id": NAME, "at": [x, y], "h": HEAD_H, "yaw": 0, "pitch": 0, "roll": 0, "expression": name|spec, "gaze"?: [x, y], "gaze_at"?: ..., "hair": VARIANT, "hair_over"?: {"wind": [.4, 0]}, "exaggerate"?: {"eye_w": 1.1}, "exceed"?: "reason", "ignore_corrections"?: [id], "layer_prefix"?: "x.", "light"?: [x, y]}
              one head from the model. Expression outside the model's range and exaggeration outside its bounds are refused unless "exceed" gives a reason (then logged and reported). |yaw| >= 115 draws the back of the head (hair, skull, neck).
 char_figure {"model": "vesna", "id": NAME, "root": [x, y], "hu": 60, "yaw": 0, "pose": RIG, "costume": VARIANT, "hair": VARIANT, "expression": ..., "head_turn"?: deg, "head_pitch"?: deg, "head_roll"?: deg}   figure + body + the costume's garments and sashes + the model's head on the rig; body proportions come from the model
 char_check  {"id"?: NAME, "version"?: n}   identity report for one drawn head (default: every instance) against the model version it was drawn from, or a forced "version"; report in op_info. The same comparison runs as the charmodel check (codes CHAR_*).
"""


def h_char_model(st, op, oid):
    for k in ("name", "version", "def"):
        if k not in op: raise BadOp(f"char_model needs '{k}'", 'use charmodel.use_op(store)')
    CM.declare(st, op)


def h_char_draw(st, op, oid):
    for k in ("model", "id", "at", "h"):
        if k not in op: raise BadOp(f"char_draw needs '{k}'", "see `easel.py ops` (CHARACTER MODEL)")
    rec = CM.draw_head(st, op, oid, name=op["id"], at=op["at"], h=float(op["h"]), yaw=float(op.get("yaw", 0.0)), pitch=float(op.get("pitch", 0.0)), roll=float(op.get("roll", 0.0)), expression=op.get("expression"), gaze=op.get("gaze"), gaze_at=op.get("gaze_at"), hair=op.get("hair"), hair_over=op.get("hair_over"), exaggerate=op.get("exaggerate"), exceed=op.get("exceed"), ignore_corrections=tuple(op.get("ignore_corrections", ())), layer_prefix=op.get("layer_prefix", ""), light=op.get("light"), notch=op.get("notch"))
    st.op_info = {"char_draw": rec["id"], "model": rec["model"], "version": rec["version"], "hair": rec["hair"], "back": rec["back"], "features": [f["id"] for f in rec["features"] if f.get("visible")]}


def h_char_figure(st, op, oid):
    for k in ("model", "id"):
        if k not in op: raise BadOp(f"char_figure needs '{k}'", "see `easel.py ops` (CHARACTER MODEL)")
    CM.compile_figure(st, op, oid)


def h_char_check(st, op, oid):
    inst = getattr(st, "char_instances", {})
    names = [op["id"]] if op.get("id") else sorted(inst)
    if op.get("id") and op["id"] not in inst: raise BadOp(f"no char instance '{op['id']}'", f"instances: {sorted(inst)}")
    reports = {}; res = "PASS"
    for n in names:
        mv = CM.model_version(st, inst[n]["model"], op.get("version")) if op.get("version") is not None else None
        r, _p = CM.compare(st, n, mv=mv, inst=inst[n]); reports[n] = r
        res = {"FAIL": "FAIL"}.get(r["result"], res if res == "FAIL" else ("WARN" if r["result"] == "WARN" else res))
    st.op_info = {"char_check": names, "result": res, "reports": reports}


HANDLERS = {"char_model": h_char_model, "char_draw": h_char_draw, "char_figure": h_char_figure, "char_check": h_char_check}
