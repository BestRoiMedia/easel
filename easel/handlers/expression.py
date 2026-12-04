"""head construction and acting as ops (phase 13). The head is built in portrait.build_head2 from construct.HeadForm and expression.resolve."""
OP_DOC = r"""
HEAD (portrait.py build_head2 + construct.HeadForm + expression.py: one op; hair, neck, a plain bust, every feature; every part an editable item named {name}_{part})
 head {"name": "mira", "at": [cx, cy], "h": HEAD_H, "yaw": deg (+ turns the face to image right), "pitch": deg (+ nods down), "roll": deg, "character": NAME in templates/head.json characters | {inline system: sex, age, hw, jaw, chin_w, gonion, cheek, eye_y, eye_cx, eye_w, eye_h, eye_tilt, iris, wing, lash, brow_y, brow_w, brow_thick, brow_arch, nose_y, nose_len, nose_size, mouth_y, mouth_w, lip_full, ear_size, neck_w, neck_len, wrinkle, droop, asym: {eye_y, eye_w, brow_y, mouth_x}, palette},
       "expression": "joy" | {"emotion": name, "intensity": 0..1.8} | {"blend": {"joy": .6, "sad": .4}, "intensity": 1} | explicit controls (brow_in, brow_out, brow_furrow, lid_up, lid_low, squint, cheek, smile, mouth_open, mouth_w, mouth_round, teeth, tongue, jaw_drop, closed_happy, blush, nose_wrinkle); "asym": {"l"|"r": {control: delta}}, "deliberate": [EXPR_CODE, ...] acknowledges a contradiction,
       "gaze": [x, y] (-1..1 head frame) | top-level "gaze_at": [x, y, depth] canvas point or an anchor name (eyeballs rotate in their sockets, both aim from their own positions), "look_at_viewer": 0.55, "hair": {"style": "long_swept|short|bun", "part": lon, "volume": 1, "lock_w": 1}, "palette": {...}, "guides": true, "view_overrides": {"far_eye_dx": [[35, -.03], ...] construct.VIEW_CHEATS}, "neck_lean": [x, y], "light": [x, y], "collar": bool, "overrides": {ITEM_ID: {...}}}
 expression_sheet {"name": "mira", "at": [x, y], "cell": [w, h], "h": HEAD_H, "columns": 4, "character": ..., "expressions": [names or expression specs], "ranges": ["subtle", "exaggerated"] (repeat each name at those intensities), "yaw": 0, "pitch": 0, "hair": ..., "palette": ...}   one heads per cell (layers head_{i}.*), the same character system throughout; the op's report carries the identity spread across cells
 Part names follow portrait (face, face_shade, eye_l, iris_l, pupil_l, lash_l, brow_l, lip_upper, lip_lower, mouth_line, mouth_int, teeth, tongue, ear, nose_shade, nose_tip, hair_cap, lock_fr_a, ...). The face is a PATH shape with named nodes (crown, fh_f ... chin ...), edit by id or by node. check adds EXPR_* contradiction warnings (acknowledged ones stay INFO), HEAD_FAR_EYE_OUTSIDE, HEAD_IDENTITY.
"""
import portrait as PT


def h_head(st, op, oid): return PT.h_head(st, op, oid)


def h_expression_sheet(st, op, oid):
    import expression as EX, ops as OPS
    from core import BadOp
    for k in ("name", "at", "h"):
        if k not in op: raise BadOp(f"expression_sheet needs '{k}'", "see `easel.py ops` (HEAD)")
    h = float(op["h"]); cw, ch = [float(x) for x in op.get("cell", [h * 1.5, h * 1.9])]; cols = int(op.get("columns", 4)); names = list(op.get("expressions", EX.SHEET_DEFAULT))
    ranges = dict(EX.RANGE_LABELS); rng = op.get("ranges")
    cells = []
    for nm in names:
        if rng and isinstance(nm, str):
            for rg in rng: cells.append((f"{nm}:{rg}", dict(emotion=nm, intensity=ranges[rg])))
        else: cells.append((nm if isinstance(nm, str) else str(nm.get("label", "cell")), nm))
    x0, y0 = op["at"]; report = []; base_keys = ("character", "hair", "palette", "yaw", "pitch", "roll", "look_at_viewer", "view_overrides", "collar_color", "light", "guides")
    for i, (lab, ex) in enumerate(cells):
        cx = x0 + (i % cols) * cw + cw / 2; cy = y0 + (i // cols) * ch + ch * .42
        sub = {k: op[k] for k in base_keys if k in op}; sub.setdefault("collar", False); sub.update(name=f"{op['name']}_{i}", at=[cx, cy], h=h, expression=ex, layer_prefix=f"s{i}.")
        PT.h_head(st, dict(sub, op="head"), oid)
        report.append({"cell": lab, "name": sub["name"]})
    st.op_info = {"expression_sheet": op["name"], "cells": report, "n": len(cells), "cols": cols}
    if not hasattr(st, "expression_sheets"): st.expression_sheets = {}
    st.expression_sheets[op["name"]] = report


HANDLERS = {"head": h_head, "expression_sheet": h_expression_sheet}
