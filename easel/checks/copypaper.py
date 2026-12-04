"""copypaper audit, only on documents that have an underlay. The tracing paper stays private, the art stays vector and few-pointed, the palette stays small."""
import numpy as np
from core import raw_items
import curves as CV

MAX_COLOURS = 72        # estimated: a dozen materials times a few tones plus inks
MIN_SHAPE_MEAN_AREA = 3.0   # estimated: a mosaic of pixels averages about one unit of area per shape
MAX_PALETTE = 90        # estimated: ramps of a dozen materials plus their inks
TILE, TILE_MIN_PX = 64, 800   # estimated: a tile with this much flat source is enough for a correlation to mean something
PASTE_CORR = 0.6        # estimated: a painted flat has no relation to the source grain (about 0); a paste is near 1
WOBBLE_PER_100 = 4.5    # calibrated on the Kai proof: its busiest fitted parts run 1.3-3.3 reversals per 100 units; a zigzag trace runs well above 5


def P(code, where, detail, fix, sev="FAIL", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def wobble(path):
    """curvature sign changes per 100 units of a smooth run (corners do not count)"""
    flips = 0; total = 0.0
    for sp in path.get("subpaths", []):
        nodes = sp["nodes"]; n = len(nodes)
        if n < 3: continue
        rng = range(n) if sp.get("closed") else range(1, n - 1)
        prev = 0
        for i in rng:
            a = nodes[(i - 1) % n]; b = nodes[i]; c = nodes[(i + 1) % n]
            pa, pb, pc = np.array(a["p"], float), np.array(b["p"], float), np.array(c["p"], float)
            total += float(np.hypot(*(pc - pb)))
            if b.get("join") not in ("smooth", "symmetric"): prev = 0; continue
            s = float(np.sign((pb[0] - pa[0]) * (pc[1] - pb[1]) - (pb[1] - pa[1]) * (pc[0] - pb[0])))
            if prev and s and s != prev: flips += 1
            if s: prev = s
    return flips * 100.0 / max(total, 1.0), flips, total


def _grain_correlation(st, L, CPM):
    """correlation of fine grain between art and source, measured only where the source is flat (no lines): a traced line correlates, source texture must not"""
    import cv2, render as R
    src = np.asarray(R.to_straight(L.px), np.float32)[..., :3].mean(2)
    art = np.asarray(R.composite(st), np.float32); rgb = art[..., :3] / np.maximum(art[..., 3:], 1e-4); art = rgb.mean(2)
    res = lambda a: a - cv2.GaussianBlur(a, (0, 0), 3.0)
    a, b = res(src), res(art)
    flat = (np.abs(cv2.GaussianBlur(src, (0, 0), 1.0) - cv2.GaussianBlur(src, (0, 0), 4.0)) < 0.006) & (np.abs(a) < 0.02)
    if int(flat.sum()) < 2000 or float(a[flat].std()) < 1e-4: return None
    if float(b[flat].std()) < 1e-5: return 0.0
    best = float(np.corrcoef(a[flat], b[flat])[0, 1])
    # a paste can cover only part of the picture (a background layer, one element), where a whole-picture correlation is diluted by honest flat paint; judge tiles too, on the pixels that have any fine grain in the art
    H, W = flat.shape
    for y0 in range(0, H, TILE):
        for x0 in range(0, W, TILE):
            m = flat[y0:y0 + TILE, x0:x0 + TILE]
            if int(m.sum()) < TILE_MIN_PX: continue
            ta, tb = a[y0:y0 + TILE, x0:x0 + TILE][m], b[y0:y0 + TILE, x0:x0 + TILE][m]
            if float(tb.std()) < 1e-4 or float(ta.std()) < 1e-4 or float(np.mean(np.abs(tb) > 0.002)) < 0.5: continue       # grain everywhere in the tile, the mark of pasted source; an isolated painted edge is not
            best = max(best, float(np.corrcoef(ta, tb)[0, 1]))
    return best


def check(st, ctx):
    import copypaper as CPM
    cp = getattr(st, "copypaper", None)
    if cp is None: return [], {}
    probs = []
    for k in ("sha256", "path"):
        if not cp.get(k): probs.append(P("CP_PROVENANCE", k, f"provenance lacks {k}", "copypaper ingest records it"))
    if not (cp.get("generated") or cp.get("owned")): probs.append(P("CP_PROVENANCE", "generated", "the document does not say the picture is ours", "copypaper is only for images we generated or Mitch owns"))
    L = st.layer(CPM.UNDERLAY, required=False)
    if L is None: probs.append(P("CP_UNDERLAY_GONE", CPM.UNDERLAY, "the underlay layer is missing", "it is the document's record; do not delete it"))
    else:
        if L.export or L.kind != "reference": probs.append(P("CP_UNDERLAY_EXPORT", L.name, f"the underlay would export (kind {L.kind}, export {L.export})", "the tracing paper never exports"))
        if cp.get("px_sha") and L.has_px() and not getattr(st, "replaying", False):
            import hashlib
            if hashlib.sha1(np.asarray(L.px).tobytes()).hexdigest() != cp["px_sha"]:
                probs.append(P("CP_UNDERLAY_EDITED", L.name, "the locked underlay's pixels changed", "undo the edit"))
    finish = cp.get("finish", "raster")
    n_shapes = n_small = 0; colours = set(); total_area = 0.0
    if finish == "vector":
        probs.append(P("CP_VECTOR_FINISH", "finish", "this is the vector comparison copy, not final art", "the final copypaper art is the raster finish", "WARN"))
    for lay in st.layers:
        if lay.name == CPM.UNDERLAY: continue
        if lay.export and lay.kind == "reference" and lay.has_px() and bool((np.asarray(lay.px)[..., 3] > 0.01).any()):
            probs.append(P("CP_PIXEL_PASTE", lay.name, "an exporting reference layer holds pixels", "delete it; the art is painted by explicit ops"))
        if lay.kind in ("vector", "fill", "shading"):
            drawn = False
            for it in raw_items(lay):
                g = it.get("geom")
                if it.get("pieces"): drawn = True
                if it.get("kind") == "shape" and g is not None and not g.is_empty:
                    n_shapes += 1; total_area += g.area
                    if g.area < 2.0: n_small += 1
                for p in it.get("pieces") or []:
                    if isinstance(p[1], str) and p[1].startswith("#"): colours.add(p[1].lower())
            if drawn and lay.export and finish == "raster":
                probs.append(P("CP_VECTOR_ART", lay.name, f"a {lay.kind} layer holds visible art; copypaper's final line and colour are painted on raster layers", "paint it: copypaper redraw --finish raster, or draw on a part's raster layers"))
    if n_shapes > 400 and total_area / n_shapes < MIN_SHAPE_MEAN_AREA or n_small > 400:
        probs.append(P("CP_PIXEL_PASTE", "shapes", f"{n_shapes} shapes averaging {total_area / max(n_shapes, 1):.1f} units of area, {n_small} tiny: this is a pixel mosaic", "colour by named parts, not by sampling"))
    if len(colours) > MAX_COLOURS:
        probs.append(P("CP_PALETTE_SIZE", "palette", f"{len(colours)} distinct colours in the art, more than the {MAX_COLOURS} a small palette allows", "colours are sampled to a small palette only, never per pixel"))
    if len(st.palette) > MAX_PALETTE:
        probs.append(P("CP_PALETTE_SIZE", "palette", f"{len(st.palette)} palette entries, more than {MAX_PALETTE}", "colours are reduced to a small palette, a few per material"))
    corr = _grain_correlation(st, L, CPM) if L is not None and cp.get("present") else None
    if corr is not None and corr > PASTE_CORR:
        probs.append(P("CP_PIXEL_PASTE", "composite", f"the source image's fine grain shows up in the art (correlation {corr:.2f} where the picture is flat)", "no source pixels in the art: paint only with explicit ops"))
    parts = cp.get("parts", {})
    for name, p in sorted(parts.items()):
        if p["state"] == "pending":
            probs.append(P("CP_PENDING_EASEL", name, "flagged for easel's own drawing and not drawn yet", f"copypaper rework with a replace for '{name}'")); continue
        layers = [st.layer(n, required=False) for n in p.get("layers") or []]
        if finish == "vector":
            if not p["items"]:
                probs.append(P("CP_PART_MISSING", name, "this named part has no drawn items", "redraw it")); continue
            have = {it["id"] for lay in layers if lay is not None for it in raw_items(lay)}
            gone = [i for i in p["items"] if i not in have]
            if gone: probs.append(P("CP_PART_MISSING", name, f"{len(gone)} of its items are gone ({gone[:3]})", "redraw this part so its record matches"))
        else:
            live = [lay for lay in layers if lay is not None]
            if not live or not any(lay.kind == "raster" and lay.has_px() and bool((np.asarray(lay.px)[..., 3] > 0.01).any()) for lay in live):
                probs.append(P("CP_PART_MISSING", name, "this named part has nothing painted", "redraw it")); continue
        shp = p.get("path"); nodes = sum(len(s["nodes"]) for s in shp["subpaths"]) if shp else 0
        wob = wobble(shp)[0] if shp and wobble(shp)[2] > 60 else 0.0
        if p["budget"] and nodes > p["budget"]:
            probs.append(P("CP_OVER_BUDGET", name, f"{nodes} points against a budget of {p['budget']}", "fair it: more tolerance, or split the part"))
        if wob > WOBBLE_PER_100:
            probs.append(P("CP_WOBBLE", name, f"{wob:.1f} curvature reversals per 100 units", "smooth the part or give it fewer points"))
    return probs, {"parts": len(parts), "shapes": n_shapes, "colours": len(colours), "underlay_present": bool(cp.get("present"))}


CHECKS = {"copypaper": check}
