"""easel renderer: vector layers -> resvg (exactly what the SVG export shows), raster layers as premultiplied float
buffers, composited with blend modes, opacity, masks, clipping to the layer below and groups.

composite() is the final-quality path: whole layers, every pixel, bit-for-bit what the golden corpus pins. Everything added in
phase 34 is either exact by construction (rect= windows, the on-disk store keyed by the SVG text, buffer parking, skipping
blends where a layer is empty) or labelled draft (preview() at reduced resolution, View(fast=True), whose vector crops can
differ from a full render by a few 8-bit levels on a few antialiased pixels, measured: never in the final path).
"""
import hashlib, io, os, pickle, shutil, subprocess, tempfile, time
import numpy as np
from PIL import Image, ImageDraw
import core
from core import pen, VECTOR_KINDS, Tiles, untraced

RESVG = shutil.which("resvg") or "/opt/homebrew/bin/resvg"
RASTER_STORE_MB = 300       # estimated: cap on NAME.easel/cache/raster (least recently used files removed first)


# ===================================================================== SVG of vector items
def items_svg(st, items, w=None, h=None, background=None):
    w = st.w if w is None else w; h = st.h if h is None else h
    body = []
    if background: body.append(f'<rect width="{w}" height="{h}" fill="{background}"/>')
    for it in items:
        body.append(item_group(it, native=True))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" width="{w:g}" height="{h:g}">'
            + "".join(body) + "</svg>\n")


def item_group(it, native=False):
    """an item's SVG. A gradient item is a real gradient element only for our own raster path (native=True, items_svg -> resvg). Everywhere else (SVG export,
    pen lint) it is baked to plain filled paths: gradient elements do not survive onion.py or a clean Illustrator import (pen critique COMPAT). Either way no palette entries."""
    out = []; paint = it.get("paint")            # paint: an optional gradient (colourmgmt); the piece hex stays the flat stand-in for everything else
    if paint and native: out.append(paint_defs(paint, it["id"]))
    for g, col, op in it["pieces"]:
        if g is None or g.is_empty: continue
        if paint and not native:
            for g2, c2, o2 in paint_bands(paint, g, op):
                d = pen.path_d(g2, simplify=0.03)
                if d: out.append(f'<path d="{d}" fill="{c2}"' + (f' fill-opacity="{o2:.3f}"' if o2 < 0.999 else "") + "/>")
            continue
        d = pen.path_d(g, simplify=0.03)
        if not d: continue
        o = f' fill-opacity="{op:.3f}"' if op < 0.999 else ""
        fill = f'url(#{paint_id(it["id"])})' if paint else col
        out.append(f'<path d="{d}" fill="{fill}"{o}/>')
    return f'<g id="{it["id"]}">' + "".join(out) + "</g>" if (out and not (paint and native and len(out) == 1)) else ""


BAKE_BANDS = 96     # estimated: one band step stays under about 4 levels in 8 bits on a full-range sky


def paint_bands(paint, g, opacity=1.0):
    """a gradient as plain filled shapes in painter's order. Bands overlap everything still to come so antialiased seams cannot show; with alpha the overlap uses
    incremental opacities that compound to the target (the low-alpha end goes down first). A non-monotonic alpha falls back to adjacent strips, which can show faint seams."""
    from shapely.geometry import Point, Polygon
    pts = paint["stops"]; ts = np.array([p[0] for p in pts], float); rgb = np.array([pen._hex(p[1]) for p in pts], float); al = np.array([p[2] for p in pts], float)
    t = np.linspace(ts[0], ts[-1], max(BAKE_BANDS, len(pts)) + 1)
    C = np.stack([np.interp(t, ts, rgb[:, k]) for k in range(3)], -1); A = np.interp(t, ts, al); n = len(t) - 1
    cols = [pen.to_hex(np.clip((C[i] + C[i + 1]) / 2, 0, 1)) for i in range(n)]; alpha = (A[:-1] + A[1:]) / 2
    x0, y0, x1, y1 = g.bounds; bw, bh = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6); big = 4 * (bw + bh + 1)
    up = bool(np.all(np.diff(A) >= -1e-6)); down = bool(np.all(np.diff(A) <= 1e-6))
    out = []; prev = 0.0
    def emit(piece, i):
        nonlocal prev
        a = float(alpha[i]); x = 1.0 if prev >= 0.999 else max(0.0, (a - prev) / (1 - prev)); prev = max(prev, a)
        if x > 1e-4 and not piece.is_empty: out.append((piece, cols[i], opacity * x))
    if paint["type"] == "linear":
        (fx, fy), (tx, ty) = paint["from"], paint["to"]
        if paint.get("units") == "bbox": fx, fy, tx, ty = x0 + fx * bw, y0 + fy * bh, x0 + tx * bw, y0 + ty * bh
        dx, dy = tx - fx, ty - fy; L = max(1e-6, (dx * dx + dy * dy) ** 0.5); nx, ny = -dy / L * big, dx / L * big; ext = big / L
        def strip(a, b):
            p = (fx + dx * a, fy + dy * a); q = (fx + dx * b, fy + dy * b)
            return Polygon([(p[0] + nx, p[1] + ny), (q[0] + nx, q[1] + ny), (q[0] - nx, q[1] - ny), (p[0] - nx, p[1] - ny)])
        if up:
            for i in range(n): emit(g.intersection(strip(t[i] if i else t[0] - ext, t[-1] + ext)), i)
        elif down:
            for i in range(n - 1, -1, -1): emit(g.intersection(strip(t[0] - ext, t[i + 1] if i < n - 1 else t[-1] + ext)), i)
        else:
            for i in range(n):
                piece = g.intersection(strip(t[i] if i else t[0] - ext, t[i + 1] if i < n - 1 else t[-1] + ext))
                if not piece.is_empty: out.append((piece, cols[i], opacity * float(alpha[i])))
    else:
        cx, cy = paint["center"]; r = paint["r"]
        if paint.get("units") == "bbox": cx, cy, r = x0 + cx * bw, y0 + cy * bh, r * max(bw, bh)
        def disc(v): return Point(cx, cy).buffer(max(1e-3, r * v), quad_segs=32)
        if down:         # outermost first, each disc over the last
            for i in range(n - 1, -1, -1): emit(g if i == n - 1 else g.intersection(disc(t[i + 1])), i)
        else:            # alpha grows outward: no overlap order works, so annuli
            for i in range(n):
                piece = (g if i == n - 1 else g.intersection(disc(t[i + 1]))).difference(disc(t[i])) if i else g.intersection(disc(t[1]))
                if not piece.is_empty: out.append((piece, cols[i], opacity * float(alpha[i])))
    return out


def paint_id(item_id): return "pg_" + "".join(c if c.isalnum() else "_" for c in str(item_id))


def paint_defs(paint, item_id):
    """an SVG gradient element for an item's paint: {"type": "linear"|"radial", "units": "bbox"|"user", geometry, "stops": [[t, hex, alpha]]}"""
    units = "objectBoundingBox" if paint.get("units") == "bbox" else "userSpaceOnUse"
    stops = "".join(f'<stop offset="{t:.4f}" stop-color="{c}"' + (f' stop-opacity="{a:.3f}"' if a < 0.999 else "") + "/>" for t, c, a in paint["stops"])
    gid = paint_id(item_id)
    if paint["type"] == "radial":
        cx, cy = paint["center"]; r = paint["r"]; f = paint.get("focal") or paint["center"]
        return f'<defs><radialGradient id="{gid}" gradientUnits="{units}" cx="{cx:g}" cy="{cy:g}" r="{r:g}" fx="{f[0]:g}" fy="{f[1]:g}">{stops}</radialGradient></defs>'
    (x1, y1), (x2, y2) = paint["from"], paint["to"]
    return f'<defs><linearGradient id="{gid}" gradientUnits="{units}" x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}">{stops}</linearGradient></defs>'


def svg_to_premult(svg_text, W, H, zoom):
    """resvg -> premultiplied float32 HxWx4"""
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.svg"), os.path.join(td, "out.png")
        open(a, "w").write(svg_text)
        r = subprocess.run([RESVG, "--zoom", f"{zoom:g}", a, b], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError("resvg failed: " + r.stderr.strip()[:300])
        im = Image.open(b).convert("RGBA")
    if im.size != (W, H):
        im2 = Image.new("RGBA", (W, H)); im2.paste(im, (0, 0)); im = im2
    return to_premult(np.asarray(im, np.float32) / 255.0)


def to_premult(rgba):
    out = rgba.copy(); out[..., :3] *= out[..., 3:4]; return out


def to_straight(pm):
    a = pm[..., 3:4]; out = pm.copy()
    out[..., :3] = np.where(a > 1e-6, pm[..., :3] / np.maximum(a, 1e-6), 0)
    return np.clip(out, 0, 1)


# ===================================================================== raster of a finished layer, kept on disk between runs
_RESVG_VER = None
def _resvg_version():
    global _RESVG_VER
    if _RESVG_VER is None:
        try: _RESVG_VER = subprocess.run([RESVG, "--version"], capture_output=True, text=True).stdout.strip() or "?"
        except OSError: _RESVG_VER = "?"
    return _RESVG_VER


def _store_path(st, svg):
    """the file for this exact SVG at this exact raster size; a different SVG or a different resvg is a different file, so a hit is always right"""
    key = hashlib.sha1(f"{svg}\n{st.W}x{st.H}@{st.ppu:.6g}\n{_resvg_version()}".encode()).hexdigest()
    return os.path.join(st.raster_store, key + ".tiles")


def _store_get(st, svg):
    if not getattr(st, "raster_store", None): return None
    f = _store_path(st, svg)
    try:
        with open(f, "rb") as fh: t = pickle.load(fh)
        if not isinstance(t, Tiles) or t.shape != (st.H, st.W, 4): return None
        try: os.utime(f)
        except OSError: pass
        return t.to_array()
    except (OSError, pickle.PickleError, EOFError, ValueError, AttributeError): return None    # a damaged cache file is only a miss


def _store_put(st, svg, buf):
    if not getattr(st, "raster_store", None): return
    os.makedirs(st.raster_store, exist_ok=True)
    f = _store_path(st, svg)
    if os.path.exists(f): return
    tmp = f"{f}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as fh: pickle.dump(Tiles.from_array(buf), fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, f)
    except OSError:
        try: os.remove(tmp)
        except OSError: pass
        return
    files = [os.path.join(st.raster_store, x) for x in os.listdir(st.raster_store) if x.endswith(".tiles")]
    sizes = {p: os.path.getsize(p) for p in files}; total = sum(sizes.values())
    if total > RASTER_STORE_MB * (1 << 20):
        for p in sorted(files, key=os.path.getmtime):
            if p == f: continue
            total -= sizes[p]
            try: os.remove(p)
            except OSError: pass
            if total <= RASTER_STORE_MB * (1 << 20): break


def _cache_entry_bytes(v): return v.nbytes if isinstance(v, np.ndarray) else 0


def trim(st, budget_mb=None):
    """over budget, the least recently used rendered layers in st.render_cache become Tiles (exact; rebuilt on the next read). Rendered buffers only:
    this runs inside composite, where a raster layer's array may be in a caller's hands"""
    limit = (core.RASTER_BUDGET_MB if budget_mb is None else budget_mb) * (1 << 20)
    total = sum(_cache_entry_bytes(c[1]) for c in st.render_cache.values())
    if total <= limit: return 0
    freed = 0
    for name, c in list(st.render_cache.items()):
        if not isinstance(c[1], np.ndarray): continue
        n = c[1].nbytes; st.render_cache[name] = (c[0], Tiles.from_array(c[1])); total -= n; freed += n
        if total <= limit: break
    return freed


def layer_buffer(st, L):
    """premultiplied HxWx4 for one layer's own content (no opacity/blend/mask applied)"""
    key = (L.version, st.ppu, L.kind, len(L.items))
    c = st.render_cache.get(L.name)
    if c is not None and c[0] == key:
        if isinstance(c[1], Tiles):
            buf = c[1].to_array(); st.render_cache[L.name] = (key, buf); return buf
        st.render_cache[L.name] = st.render_cache.pop(L.name)     # most recently used goes last (trim parks from the front)
        return c[1]
    if L.kind in VECTOR_KINDS:
        if L.items:
            svg = items_svg(st, L.items); buf = _store_get(st, svg)
            if buf is None:
                buf = svg_to_premult(svg, st.W, st.H, st.ppu); _store_put(st, svg, buf)
        else: buf = np.zeros((st.H, st.W, 4), np.float32)
    elif L.px is not None: return L.px       # a raster layer is its own buffer: nothing to cache (a parked layer would stay in memory through the cache)
    else: buf = np.zeros((st.H, st.W, 4), np.float32)
    st.render_cache[L.name] = (key, buf)
    return buf


def _layer_rect(st, L, rect):
    """layer_buffer of a window, without rebuilding a whole parked layer"""
    c = st.render_cache.get(L.name)
    if c is not None and isinstance(c[1], Tiles) and c[0] == (L.version, st.ppu, L.kind, len(L.items)): return c[1].crop(*rect)
    return _crop(layer_buffer(st, L), rect)


def _crop(buf, rect):
    x0, y0, x1, y1 = rect
    return buf[y0:y1, x0:x1]


# ===================================================================== blending (W3C compositing, premultiplied)
def _lum(c): return c[..., 0:1] * 0.3 + c[..., 1:2] * 0.59 + c[..., 2:3] * 0.11


def _blend_fn(mode, cb, cs):
    if mode == "multiply": return cb * cs
    if mode == "screen": return cb + cs - cb * cs
    if mode == "overlay": return np.where(cb <= 0.5, 2 * cb * cs, 1 - 2 * (1 - cb) * (1 - cs))
    if mode == "add": return np.minimum(1, cb + cs)
    if mode == "darken": return np.minimum(cb, cs)
    if mode == "lighten": return np.maximum(cb, cs)
    if mode == "soft_light":
        d = np.where(cb <= 0.25, ((16 * cb - 12) * cb + 4) * cb, np.sqrt(cb))
        return np.where(cs <= 0.5, cb - (1 - 2 * cs) * cb * (1 - cb), cb + (2 * cs - 1) * (d - cb))
    if mode == "color":   # source hue/sat, backdrop luminosity
        c = cs + (_lum(cb) - _lum(cs))
        l = _lum(c); n = c.min(-1, keepdims=True); x = c.max(-1, keepdims=True)
        c = np.where(n < 0, l + (c - l) * l / np.maximum(l - n, 1e-6), c)
        c = np.where(x > 1, l + (c - l) * (1 - l) / np.maximum(x - l, 1e-6), c)
        return np.clip(c, 0, 1)
    return cs


def blend_over(dst, src, mode="normal", opacity=1.0):
    """composite premultiplied src over premultiplied dst"""
    if opacity < 1: src = src * opacity
    sa = src[..., 3:4]; da = dst[..., 3:4]
    if mode == "erase":
        return dst * (1 - sa)
    if mode == "behind":   # CSP Background: paint only shows where the layers below are transparent/translucent
        return dst + src * (1 - da)
    if mode == "normal":
        return src + dst * (1 - sa)
    cs = np.where(sa > 1e-6, src[..., :3] / np.maximum(sa, 1e-6), 0); cb = np.where(da > 1e-6, dst[..., :3] / np.maximum(da, 1e-6), 0)
    B = _blend_fn(mode, cb, cs)
    rgb = (1 - sa) * dst[..., :3] + (1 - da) * src[..., :3] + sa * da * B
    a = sa + da * (1 - sa)
    return np.concatenate([rgb, a], -1)


# ===================================================================== linear light (engine_level >= 2 only)
def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)


def pm_recode(pm, fn):
    """re-encode premultiplied colour through fn (on the straight colour), alpha untouched"""
    a = pm[..., 3:4]; s = np.where(a > 1e-6, pm[..., :3] / np.maximum(a, 1e-6), 0)
    return np.concatenate([fn(s) * a, a], -1).astype(np.float32)


def blend_space(dst, src, mode="normal", opacity=1.0, linear=False):
    """blend_over in the working encoding: linear=True blends in linear light and hands back sRGB-encoded premultiplied"""
    if not linear: return blend_over(dst, src, mode, opacity)
    return pm_recode(blend_over(pm_recode(dst, srgb_to_linear), pm_recode(src, srgb_to_linear), mode, opacity), linear_to_srgb)


def _linear_layer(st, L):
    """a layer composites in linear light when the op asked for it, or the document's working space is linear (colour_space)"""
    cm = getattr(st, "colour_model", None) or {}
    return L.meta.get("composite_space") == "linear" or cm.get("space", {}).get("working") == "linear"


def group_clip(base, clips):
    """clipped layers painted on the base as if the base were opaque, then the base's coverage applied ONCE (no antialiased fringe).
    Same recipe as colour.clip_stack, plus an erasing clip keeps its alpha. clips: [(premultiplied, blend, opacity, linear)] bottom to top"""
    a = base[..., 3:4]
    g = np.concatenate([np.where(a > 1e-6, base[..., :3] / np.maximum(a, 1e-6), 0), np.ones_like(a)], -1)
    for buf, blend, opacity, lin in clips: g = blend_space(g, buf, blend, opacity, lin)
    return np.concatenate([g[..., :3] * a, g[..., 3:4] * a], -1).astype(np.float32)


# ===================================================================== compositing
def visible_on(L, frame):
    if not L.visible: return False
    if frame is None: return L.frame is None or L.frame == 0
    return L.frame is None or L.frame == frame


def _content_box(buf):
    """(x0, y0, x1, y1) around every pixel that is not exactly zero in any channel, or None. Every blend mode leaves the backdrop bit-identical where the source is zero."""
    a = buf.any(-1); ys = a.any(1); xs = a.any(0)
    if not ys.any(): return None
    y0 = int(ys.argmax()); y1 = len(ys) - int(ys[::-1].argmax()); x0 = int(xs.argmax()); x1 = len(xs) - int(xs[::-1].argmax())
    return x0, y0, x1, y1


def _box_for(st, L, buf0):
    """the content box of a cached vector raster, kept beside the cache so the scan happens once per rendered buffer. Cached rasters never change after they are made, so the box cannot go stale; raster-layer arrays can be written in place and are not boxed."""
    c = st.render_cache.get(L.name)
    if c is None or c[1] is not buf0: return "unknown"
    boxes = st.__dict__.setdefault("_boxes", {})
    b = boxes.get(L.name)
    if b is None or b[0] != c[0]:
        b = (c[0], _content_box(buf0)); boxes[L.name] = b
    return b[1]


def _blend_in(out, buf, mode, opacity, box="unknown"):
    """blend_over limited to the source's content box (exact: outside it the source is zero and the backdrop is unchanged by every mode). A mask or clip can only remove content from the box."""
    if isinstance(box, str): return blend_over(out, buf, mode, opacity)
    if box is None: return out
    x0, y0, x1, y1 = box; H, W = out.shape[:2]
    if (x1 - x0) * (y1 - y0) > 0.8 * W * H: return blend_over(out, buf, mode, opacity)
    out[y0:y1, x0:x1] = blend_over(out[y0:y1, x0:x1], buf[y0:y1, x0:x1], mode, opacity)
    return out


def _rect_size(st, rect): return (st.H, st.W) if rect is None else (rect[3] - rect[1], rect[2] - rect[0])


def composite(st, frame=None, include=None, parent=None, rect=None):
    """layer stack -> premultiplied HxWx4, whole canvas. include(L) filters layers (default: exported layers).
    rect=(x0, y0, x1, y1) in raster pixels returns just that window, exactly equal to the same slice of the full composite (only blending is restricted)."""
    include = include or (lambda L: L.export)
    if rect is not None: rect = tuple(int(v) for v in rect); _check_rect(st, rect)
    if st.engine_level >= 2: return _composite_v2(st, frame, include, parent, rect)
    H, W = _rect_size(st, rect); out = np.zeros((H, W, 4), np.float32); base_alpha = None
    for L in st.layers:
        if L.parent != parent: continue
        if not visible_on(L, frame) or not include(L): continue
        box = "unknown"
        if L.kind == "group":
            buf = composite(st, frame, include, L.name, rect)
        elif rect is None:
            buf = layer_buffer(st, L); box = _box_for(st, L, buf)
        else:
            buf = _layer_rect(st, L, rect)
        if L.mask is not None: buf = buf * (L.mask if rect is None else _crop(L.mask, rect))[..., None]
        if L.clip and base_alpha is not None:
            buf = buf * base_alpha[..., None]
        elif not L.clip:
            base_alpha = buf[..., 3]
        out = _blend_in(out, buf, L.blend, L.opacity, box)
        if st.W * st.H * 16 * len(st.render_cache) > core.RASTER_BUDGET_MB * (1 << 20): trim(st)
    return out


def _check_rect(st, rect):
    x0, y0, x1, y1 = rect
    if not (0 <= x0 < x1 <= st.W and 0 <= y0 < y1 <= st.H): raise ValueError(f"rect {rect} is outside the {st.W}x{st.H} canvas")


def _composite_v2(st, frame, include, parent, rect=None):
    """engine_level >= 2. Clip runs are composited as one group (base + clipped layers, coverage applied once, the group blended with the base's mode
    and opacity); layers can composite in linear light. Older documents never come here, so their pixels cannot change."""
    runs = []
    for L in st.layers:
        if L.parent != parent: continue
        if not visible_on(L, frame) or not include(L): continue
        buf = composite(st, frame, include, L.name, rect) if L.kind == "group" else (layer_buffer(st, L) if rect is None else _layer_rect(st, L, rect))
        if L.mask is not None: buf = buf * (L.mask if rect is None else _crop(L.mask, rect))[..., None]
        if L.clip and runs and runs[-1]["based"]:
            runs[-1]["clips"].append((buf, L.blend, L.opacity, _linear_layer(st, L)))
        else:
            runs.append({"L": L, "buf": buf, "clips": [], "based": not L.clip})   # a clip with no base below it paints as a normal layer, as at level 1
    H, W = _rect_size(st, rect); out = np.zeros((H, W, 4), np.float32)
    for r in runs:
        L = r["L"]; buf = group_clip(r["buf"], r["clips"]) if r["clips"] else r["buf"]; linear = _linear_layer(st, L)
        out = blend_space(out, buf, L.blend, L.opacity, True) if linear else _blend_in(out, buf, L.blend, L.opacity)   # the linear round trip is not the identity, so linear layers are never windowed
        if st.W * st.H * 16 * len(st.render_cache) > core.RASTER_BUDGET_MB * (1 << 20): trim(st)
    return out


def flat_rgb(pm, bg=(1, 1, 1)):
    bg = np.asarray(bg, np.float32)
    return pm[..., :3] + bg * (1 - pm[..., 3:4])


def to_image(pm, bg=None):
    """premultiplied -> PIL image (RGBA, or RGB on a background colour)"""
    if bg is not None:
        rgb = flat_rgb(pm, np.asarray(pen._hex(bg), np.float32) if isinstance(bg, str) else bg)
        return Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    s = to_straight(pm)
    return Image.fromarray((np.clip(s, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


# ===================================================================== geometry -> raster mask (doc units)
def geom_mask(g, st, ss=2):
    """shapely geometry in drawing units -> float HxW coverage (anti-aliased by supersampling)"""
    H, W = st.H, st.W; k = st.ppu * ss
    im = Image.new("L", (W * ss, H * ss), 0); dr = ImageDraw.Draw(im)
    for p in pen._polys(g):
        dr.polygon([(x * k, y * k) for x, y in p.exterior.coords], fill=255)
        for r in p.interiors: dr.polygon([(x * k, y * k) for x, y in r.coords], fill=0)
    if ss > 1: im = im.resize((W, H), Image.BOX)
    return np.asarray(im, np.float32) / 255.0


def save_png(img, path, max_side=None):
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size); img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); img.save(path); return path


# ===================================================================== interactive rendering (phase 34)
def preview(st, frame=None, include=None, scale=0.5, rect=None):
    """a fast draft: the composite at 1/k resolution (k = round(1/scale), so layers are rasterised and blended on k*k fewer pixels), optionally only a window
    (rect in full raster pixels). Final work uses composite(); the numbers differ (rasterising at another size). -> premultiplied array, k"""
    k = max(1, int(round(1 / float(scale)))) if scale < 1 else 1
    if k == 1: return composite(st, frame, include, rect=rect), 1
    import export as EX
    s = EX.scaled_state(st, 1.0 / k)
    r = None if rect is None else (rect[0] // k, rect[1] // k, max(rect[0] // k + 1, (rect[2] + k - 1) // k), max(rect[1] // k + 1, (rect[3] + k - 1) // k))
    return composite(s, frame, include, rect=r), k


def _item_sig(it):
    """identity of an item's drawing: the geometry objects themselves (shapely geometry is immutable) with colour and opacity"""
    return (tuple((id(g), c, o) for g, c, o in it["pieces"]), id(it.get("paint")))


def _item_bounds(it):
    """(x0, y0, x1, y1) in drawing units, or None for an item with nothing drawn"""
    bs = [g.bounds for g, _, _ in it["pieces"] if g is not None and not g.is_empty]
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)) if bs else None


def render_rect(st, L, rect):
    """the layer's items intersecting the raster window, rasterised alone: for draft updates (see View). Only those items are written to the SVG, so a tiny window on a 10k-item layer is cheap.
    Not the final path: translating the viewBox can move an antialiased pixel by a few 8-bit levels (measured: 3/255 at worst on 3 pixels in 12 crops of a 1,187-op document)."""
    x0, y0, x1, y1 = rect; k = st.ppu
    ux0, uy0, ux1, uy1 = x0 / k, y0 / k, x1 / k, y1 / k
    with untraced(): items = list(core.raw_items(L))
    keep = [it for it in items if (b := _item_bounds(it)) is not None and b[2] >= ux0 - 1 and b[0] <= ux1 + 1 and b[3] >= uy0 - 1 and b[1] <= uy1 + 1]
    body = "".join(item_group(it, native=True) for it in keep)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{ux0:.6f} {uy0:.6f} {ux1 - ux0:.6f} {uy1 - uy0:.6f}" width="{ux1 - ux0:.6f}" height="{uy1 - uy0:.6f}">{body}</svg>\n'
    return svg_to_premult(svg, x1 - x0, y1 - y0, k) if keep else np.zeros((y1 - y0, x1 - x0, 4), np.float32)


class View:
    """an incrementally updated canvas of one State. update() re-composites only the window that actually changed since the last update, found by diffing items and layers.
    fast=False (default): changed vector layers are re-rasterised whole, so the picture equals composite() exactly.
    fast=True: only the dirty window of a changed vector layer is rasterised (draft: see render_rect); check() gives the honest difference from a full composite."""
    PAD = 2      # raster pixels around a changed item: antialiasing can reach one pixel past its bounds

    def __init__(self, st, frame=None, include=None, fast=False):
        self.st = st; self.frame = frame; self.include = include or (lambda L: L.export); self.fast = fast
        self.pm = None; self.items = {}; self.raster = {}; self.stack = None; self.bufs = {}

    def _stack_sig(self):
        out = []
        with untraced():
            for L in self.st.layers:
                out.append((L.name, L.kind, L.blend, L.opacity, L.visible, L.clip, L.parent, L.frame, L.export, id(L.mask), visible_on(L, self.frame) and bool(self.include(L)) and L.kind != "guide"))
        return out

    def _seen_layers(self): return [L for L in self.st.layers if visible_on(L, self.frame) and self.include(L)]

    def _vec_sig(self, L):
        with untraced(): return {it["id"]: (_item_sig(it), _item_bounds(it), it) for it in core.raw_items(L)}

    def _remember(self):
        self.stack = self._stack_sig(); self.items = {}; self.raster = {}
        for L in self._seen_layers():
            if L.kind in VECTOR_KINDS: self.items[L.name] = (L.version, self._vec_sig(L))
            elif L.px is not None: self.raster[L.name] = (L.version, Tiles.from_array(L.px))

    def _full(self):
        self.pm = composite(self.st, self.frame, self.include).copy()
        if self.fast: self.bufs = {L.name: layer_buffer(self.st, L).copy() for L in self._seen_layers() if L.kind in VECTOR_KINDS}
        self._remember()
        return {"pm": self.pm, "dirty": (0, 0, self.st.W, self.st.H), "full": True, "layers": []}

    def _dirty(self):
        """(box in raster pixels or None for nothing, changed vector layers). A stack change (order, blend, opacity, mask, visibility) means the whole canvas."""
        if self._stack_sig() != self.stack: return "full", []
        st = self.st; k = st.ppu; bx0, by0, bx1, by1 = None, None, None, None; changed = []
        def grow(b, scale):
            nonlocal bx0, by0, bx1, by1
            x0, y0, x1, y1 = [v * scale for v in b]
            bx0 = x0 if bx0 is None else min(bx0, x0); by0 = y0 if by0 is None else min(by0, y0); bx1 = x1 if bx1 is None else max(bx1, x1); by1 = y1 if by1 is None else max(by1, y1)
        for L in self._seen_layers():
            if L.kind == "group": continue
            if L.kind in VECTOR_KINDS:
                old = self.items.get(L.name)
                if old is not None and old[0] == L.version: continue
                new = self._vec_sig(L); changed.append(L); olds = old[1] if old else {}
                for iid, (sig, b, it) in new.items():
                    o = olds.get(iid)
                    if (o is None or o[0] != sig) and b: grow(b, k)
                    if o is not None and o[0] != sig and o[1]: grow(o[1], k)
                for iid, o in olds.items():
                    if iid not in new and o[1]: grow(o[1], k)
                # z-order changes with identical items would not show in the box: treat a changed id order as a full repaint of the layer's extent
                if [i for i in olds if i in new] != [i for i in new if i in olds]: return "full", []
            else:
                old = self.raster.get(L.name); cur = L.px
                if old is None or old[0] != L.version or cur is None:
                    if cur is None: continue
                    bb = old[1].diff_bbox(cur) if old is not None else (0, 0, st.W, st.H)
                    if bb is not None: grow(bb, 1)
        if bx0 is None: return None, changed
        P = self.PAD
        x0 = max(0, int(np.floor(bx0)) - P); y0 = max(0, int(np.floor(by0)) - P); x1 = min(st.W, int(np.ceil(bx1)) + P + 1); y1 = min(st.H, int(np.ceil(by1)) + P + 1)
        return (None if x1 <= x0 or y1 <= y0 else (x0, y0, x1, y1)), changed

    def update(self):
        """-> {"pm": the canvas, "dirty": (x0,y0,x1,y1) or None, "full": bool, "layers": rasterised layer names, "exact": bool, "seconds": s}"""
        t0 = time.perf_counter()
        if self.pm is None: r = self._full()
        else:
            box, changed = self._dirty()
            if box == "full": r = self._full()
            elif box is None:
                r = {"pm": self.pm, "dirty": None, "full": False, "layers": []}; self._remember()
            else:
                x0, y0, x1, y1 = box; rasterised = [L.name for L in changed]
                if self.fast:
                    for L in changed:
                        if L.name in self.bufs: self.bufs[L.name][y0:y1, x0:x1] = render_rect(self.st, L, box)
                    patch = self._compose_fast(box)
                else:
                    patch = composite(self.st, self.frame, self.include, rect=box)
                self.pm[y0:y1, x0:x1] = patch
                self._remember()
                r = {"pm": self.pm, "dirty": box, "full": False, "layers": rasterised}
        r["exact"] = not self.fast; r["seconds"] = time.perf_counter() - t0
        return r

    def _compose_fast(self, box):
        """composite() of a window using this view's own patched buffers (draft buffers never enter st.render_cache, so final renders cannot see them)"""
        st = self.st; saved = st.render_cache; fake = {}
        try:
            for L in self._seen_layers():
                if L.name in self.bufs: fake[L.name] = ((L.version, st.ppu, L.kind, len(L.items)), self.bufs[L.name])
            st.render_cache = fake
            return composite(st, self.frame, self.include, rect=box)
        finally:
            st.render_cache = saved

    def check(self):
        """how far this view is from a full composite right now: {"max_8bit": largest channel difference in 8-bit levels, "pixels": count that differ}"""
        full = composite(self.st, self.frame, self.include); d = np.abs(np.round(self.pm * 255).astype(int) - np.round(full * 255).astype(int))
        return {"max_8bit": int(d.max()), "pixels": int((d.max(-1) > 0).sum())}


def layer_buffers_bytes(st):
    """live bytes of rendered layer buffers + raster layers, and parked bytes (what the memory budget measures). -> (live, parked)"""
    live = sum(c[1].nbytes for c in st.render_cache.values() if isinstance(c[1], np.ndarray)); parked = sum(c[1].nbytes for c in st.render_cache.values() if isinstance(c[1], Tiles))
    for L in st.layers:
        if L._arr is not None: live += L._arr.nbytes
        elif L._tiles is not None: parked += L._tiles.nbytes
    return live, parked
