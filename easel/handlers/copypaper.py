"""copypaper's two ops. Neither draws a visible mark. `copypaper_underlay` places the locked tracing-paper layer and records where the picture came from; `copypaper_part` records one named part.
Only for images we generated or Mitch owns; never book pages. Easel never calls an image model."""
import os
import numpy as np
from core import BadOp

OP_DOC = r"""
COPYPAPER (only for images we generated or Mitch owns; never book pages; see copypaper.py)
 copypaper_underlay {"path": PNG, "sha256": HEX, "generated": true, "owned": false, "prompt": "...", "w": 1024, "h": 1536, "scale": 1.0}   the locked, never-exporting tracing paper plus provenance. A missing picture is reported, never an error: replay does not need it.
 copypaper_fill     {"layer": L, "path": PATH, "color": "skin", "opacity": 1.0, "soft": 0.5}   one explicit filled curve painted onto a raster layer, antialiased (raster flats and cel shadows); soft feathers the edge in units
 copypaper_clear    {"layer": L}   empty a part's raster layer before it is redrawn by `rework`
 copypaper_layer    {"layer": L, "part": "hair", "paint_role": "flat|line|shade|light", "construction": GUIDE_ITEM_OR_LAYER, "edge": "crisp|soft|any"}   sets the layer's meta.part, meta.role, meta.construction and meta.edge, read by pixelcheck
 copypaper_part     {"name": "top", "layer": "cp_top", "material": "top", "budget": 40, "items": [ID...], "state": "drawn|pending|reworked", "nodes": 37}   records one named, separately editable part
"""


def h_underlay(st, op, oid):
    import copypaper as CP
    import ops as OPS
    if getattr(st, "copypaper", None) is not None: raise BadOp("this document already has an underlay", "one picture per document")
    for k in ("path", "sha256"):
        if not op.get(k): raise BadOp(f"copypaper_underlay needs {k}", "copypaper ingest writes this op")
    if not (op.get("generated") or op.get("owned")): raise BadOp(f"copypaper needs provenance: {CP.LIMIT_TEXT}", "set generated or owned")
    L = CP.UnderlayLayer(CP.UNDERLAY, "reference", opacity=float(op.get("opacity", 0.45)))
    st.layers.insert(0, L)
    p = OPS.safe_path(op["path"])
    meta = {k: op.get(k) for k in ("path", "sha256", "generated", "owned", "prompt", "w", "h", "scale")}
    meta["finish"] = op.get("finish", "raster")
    meta["parts"] = {}; meta["present"] = False
    if os.path.isfile(p) and CP.sha256_of(p) == op["sha256"]:
        from PIL import Image
        import render as R
        im = Image.open(p).convert("RGBA").resize((st.W, st.H), Image.LANCZOS)
        L.px = R.to_premult(np.asarray(im, np.float32) / 255.0); L.touch()
        meta["present"] = True; meta["px_sha"] = _px_sha(L)
    else:
        st.op_info["underlay"] = "picture not found; the art replays without it"
    st.copypaper = meta


def h_fill(st, op, oid):
    """raster flat: one explicit filled curve painted onto a raster layer, antialiased, in a named palette colour"""
    import curves as CV, cv2
    from core import pen
    import ops as OPS
    L = OPS.ensure_layer(st, op["layer"], "raster")
    if L.kind != "raster": raise BadOp(f"copypaper_fill needs a raster layer ('{L.name}' is {L.kind})", "this fill paints pixels")
    if L.name == "copypaper_underlay": raise BadOp("the underlay is locked", "paint on a part's raster layer")
    col = np.asarray(pen._hex(st.color(op.get("color", "ink"))), np.float32)
    if L.px is None: L.px = np.zeros((st.H, st.W, 4), np.float32)
    k = st.ppu; rings = []
    for sp in CV.flatten(op["path"], 0.05):
        P = np.asarray(sp["points"], float) * k
        if len(P) >= 3: rings.append(P)
    if not rings: return
    all_p = np.vstack(rings); x0, y0 = np.maximum(np.floor(all_p.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(all_p.max(0)).astype(int) + 3, (st.W, st.H))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((r - (x0, y0)) * 16).astype(np.int32)[:, None, :] for r in rings], 255, lineType=cv2.LINE_AA, shift=4)
    a = np.asarray(m, np.float32) / 255.0
    soft = float(op.get("soft", 0))
    if soft > 0: a = cv2.GaussianBlur(a, (0, 0), soft * k)
    a = a * float(op.get("opacity", 1.0))
    patch = L.px[y0:y1, x0:x1]; A = a[..., None]
    L.px[y0:y1, x0:x1] = np.concatenate([col * A, A], -1) + patch * (1 - A)
    L.touch()


def h_layer(st, op, oid):
    """labels a raster layer for checks that compare paint against construction"""
    L = st.layer(op["layer"])
    if op.get("paint_role") not in ("flat", "line", "shade", "light"): raise BadOp(f"copypaper_layer paint_role {op.get('paint_role')!r}", "flat, line, shade or light")
    if not getattr(L, "meta", None): L.meta = {}
    if op.get("edge") not in (None, "crisp", "soft", "any"): raise BadOp(f"copypaper_layer edge {op.get('edge')!r}", "crisp, soft or any")
    L.meta.update(part=op["part"], role=op["paint_role"], construction=op.get("construction"))
    if op.get("edge"): L.meta["edge"] = op["edge"]


def h_clear(st, op, oid):
    """empty a part's raster layer, ready for it to be drawn again"""
    L = st.layer(op["layer"])
    if L.kind != "raster": raise BadOp(f"copypaper_clear needs a raster layer ('{L.name}' is {L.kind})", "vector parts are edited through their items")
    if L.name == "copypaper_underlay": raise BadOp("the underlay is locked", "clear a part's layer instead")
    L.px = None; L.touch()


def _px_sha(L):
    import hashlib
    return hashlib.sha1(np.asarray(L.px).tobytes()).hexdigest()


def h_part(st, op, oid):
    cp = getattr(st, "copypaper", None)
    if cp is None: raise BadOp("no copypaper underlay in this document", "copypaper ingest first")
    n = op.get("name")
    if not n: raise BadOp("copypaper_part needs a name", '{"name": "top", ...}')
    prev = cp["parts"].get(n, {})
    items = op.get("items")
    if items is None:      # a feature drew whatever its fit found: take the layer's items
        from core import raw_items
        items = [it["id"] for it in raw_items(st.layer(op["layer"]))]
    cp["parts"][n] = {"layer": op.get("layer"), "material": op.get("material"), "budget": int(op.get("budget") or prev.get("budget") or 0), "items": list(items), "state": op.get("state", "drawn"), "nodes": op.get("nodes"), "layers": list(op.get("layers") or [op.get("layer")]), "path": op.get("path")}


HANDLERS = {"copypaper_underlay": h_underlay, "copypaper_part": h_part, "copypaper_fill": h_fill, "copypaper_clear": h_clear, "copypaper_layer": h_layer}
