"""Export: layered SVG, PNG at any scale, PSD with layers (own writer; psd-tools reads it back), toonz-compatible
strokes.json, and timeline frames (+ xsheet) that go straight into anim/onion.py.

Delivery (phase 22, `deliver`): PNG/TIFF/JPEG/PDF/SVG/PSD tagged sRGB, with print sizing, supersampled antialiasing and a
readback of the written file against the intended artwork. Every result names its format's limitations."""
import base64, copy, io, json, os, re, shutil, struct, subprocess, sys, tempfile, zlib
import numpy as np
from PIL import Image
from shapely.ops import unary_union
from core import pen, BadOp, VECTOR_KINDS, TOOLS
import curves as CV
import render as R

PSD_BLEND = {"normal": b"norm", "multiply": b"mul ", "screen": b"scrn", "overlay": b"over", "add": b"lddg",
             "soft_light": b"sLit", "darken": b"dark", "lighten": b"lite", "color": b"colr", "erase": b"norm", "behind": b"norm"}


def exported(st, frame=None, guides=False):
    def ok(L):
        if L.kind == "group": return False
        if not (L.export or (guides and L.kind in ("guide",))): return False
        if not R.visible_on(L, frame): return False
        p = L.parent
        while p:
            G = st.layer(p)
            if not R.visible_on(G, frame) or not G.export: return False
            p = G.parent
        return True
    return [L for L in st.layers if ok(L)]


def clip_bases(st, layers):
    """layer name -> the base layer it clips to (nearest non-clip layer below in the same parent)"""
    out = {}; base = {}
    for L in st.layers:
        if L.kind == "group": continue
        if not L.clip: base[L.parent] = L
        else: out[L.name] = base.get(L.parent)
    return out


def base_geom(st, L):
    if L.kind == "fill": return unary_union([it["geom"] for it in L.items if it.get("pieces")])
    return unary_union([g for it in L.items for g, c, o in it["pieces"] if o > 0.5])


# ===================================================================== SVG
def vector_svg(st, frame=None, layered=True, rasters=True, guides=False, skip=None, curves=None):
    """SVG with one <g> per layer. Clipping is baked in GEOMETRY (no clipPath) so vector-only output stays pen/onion
    compatible; raster layers are embedded as <image> only when rasters=True (layered export, not frames). curves=True writes retained
    Beziers (default: layered exports only; frames and the lint keep polygons)."""
    curves = layered if curves is None else curves
    layers = exported(st, frame, guides); bases = clip_bases(st, layers); body = []; notes = []
    for L in layers:
        if skip and skip(L): continue
        if L.kind in VECTOR_KINDS:
            items = L.items
            if L.clip and bases.get(L.name) is not None and bases[L.name].kind in VECTOR_KINDS:
                bg = base_geom(st, bases[L.name])
                items = [dict(it, pieces=[(g.intersection(bg), c, o) for g, c, o in it["pieces"]]) for it in items]
            inner = "".join(item_markup(it) if curves else R.item_group(it) for it in items)
            if L.mask is not None: notes.append(f"{L.name}: layer mask not representable in vector SVG (dropped)")
            if L.blend not in ("normal",):
                notes.append(f"{L.name}: blend {L.blend} kept as CSS mix-blend-mode") if layered else None
        elif rasters:
            b = R.layer_buffer(st, L)
            if L.mask is not None: b = b * L.mask[..., None]
            if L.clip and bases.get(L.name) is not None:
                b = b * R.layer_buffer(st, bases[L.name])[..., 3:4]
            bio = io.BytesIO(); R.to_image(b).save(bio, "PNG")
            inner = (f'<image x="0" y="0" width="{st.w:g}" height="{st.h:g}" href="data:image/png;base64,'
                     f'{base64.b64encode(bio.getvalue()).decode()}"/>')
        else:
            notes.append(f"{L.name}: raster layer skipped in vector-only SVG"); continue
        if not inner: continue
        attrs = f' id="{L.name}"'
        if layered: attrs += f' inkscape:groupmode="layer" inkscape:label="{L.name}"'
        if L.opacity < 0.999: attrs += f' opacity="{L.opacity:.3f}"'
        if layered and L.blend not in ("normal", "erase"):
            attrs += f' style="mix-blend-mode:{L.blend.replace("_", "-").replace("add", "plus-lighter")}"'
        body.append(f"<g{attrs}>{inner}</g>")
    ns = ' xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"' if layered else ""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg"{ns} viewBox="0 0 {st.w:g} {st.h:g}" width="{st.w:g}" height="{st.h:g}">'
           + "".join(body) + "</svg>\n")
    return svg, notes


# ===================================================================== PNG at any scale
def scaled_state(st, scale):
    if abs(scale - 1) < 1e-6: return st
    s2 = copy.copy(st); s2.ppu = st.ppu * scale; s2.render_cache = {}
    s2.layers = []
    for L in st.layers:
        L2 = copy.copy(L)
        if L.px is not None:
            im = R.to_image(L.px).resize((s2.W, s2.H), Image.LANCZOS)
            L2.px = R.to_premult(np.asarray(im, np.float32) / 255.0)
        if L.mask is not None:
            L2.mask = np.asarray(Image.fromarray((L.mask * 255).astype(np.uint8)).resize((s2.W, s2.H), Image.BILINEAR), np.float32) / 255
        s2.layers.append(L2)
    return s2


def png(st, out, scale=1.0, frame=None, bg=None):
    # composite()'s default filter, not `L in exported()`: exported() never lists group layers, so that filter dropped every
    # layer inside a group from the file. The working render is the artwork; this writes it. (Export-only: replay is unchanged.)
    pm = R.composite(scaled_state(st, scale), frame)
    img = R.to_image(pm, bg) if bg else R.to_image(pm)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    _save_raster(img, out, "png"); return {"png": out, "size": list(img.size), "profile": "sRGB"}


# ===================================================================== PSD (layered)
def _pascal(name, mult=4):
    b = name.encode("latin-1", "replace")[:255]; s = bytes([len(b)]) + b
    return s + b"\0" * ((mult - len(s) % mult) % mult)


def _psd_resource(rid, data):
    if len(data) % 2: data += b"\0"
    return b"8BIM" + struct.pack(">H", rid) + b"\0\0" + struct.pack(">I", len(data)) + data


def write_psd(path, W, H, layers, merged, icc=None, dpi=None):
    """layers bottom->top: {"name", "rgba" uint8 HxWx4 (straight), "blend", "opacity" 0..1, "clip", "visible"}"""
    recs = b""; chans = b""
    for L in layers:
        a = L["rgba"]; ys, xs = np.nonzero(a[..., 3] > 0)
        if len(xs): t, l, b, r = int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1
        else: t, l, b, r = 0, 0, 1, 1
        crop = np.ascontiguousarray(a[t:b, l:r])
        chd = [(cid, struct.pack(">H", 0) + np.ascontiguousarray(crop[..., i]).tobytes()) for cid, i in ((-1, 3), (0, 0), (1, 1), (2, 2))]
        rec = struct.pack(">4i", t, l, b, r) + struct.pack(">H", 4)
        for cid, d in chd: rec += struct.pack(">hI", cid, len(d))
        rec += b"8BIM" + PSD_BLEND.get(L["blend"], b"norm")
        rec += struct.pack(">BBBB", int(round(L["opacity"] * 255)), 1 if L["clip"] else 0, 0 if L["visible"] else 2, 0)
        nm = L["name"]; uni = nm.encode("utf-16-be"); ld = struct.pack(">I", len(nm)) + uni
        if len(ld) % 4: ld += b"\0" * (4 - len(ld) % 4)
        extra = struct.pack(">I", 0) + struct.pack(">I", 0) + _pascal(nm) + b"8BIMluni" + struct.pack(">I", len(ld)) + ld
        rec += struct.pack(">I", len(extra)) + extra
        recs += rec; chans += b"".join(d for _, d in chd)
    li = struct.pack(">h", -len(layers)) + recs + chans
    if len(li) % 2: li += b"\0"
    lmi = struct.pack(">I", len(li)) + li + struct.pack(">I", 0)
    out = b"8BPS" + struct.pack(">H", 1) + b"\0" * 6 + struct.pack(">HIIHH", 4, H, W, 8, 3)
    res = b""
    if icc: res += _psd_resource(1039, icc)
    if dpi:   # ResolutionInfo: 16.16 fixed pixels per inch, units 1 = inches
        fx = int(round(dpi * 65536)); res += _psd_resource(1005, struct.pack(">IHHIHH", fx, 1, 1, fx, 1, 1))
    out += struct.pack(">I", 0) + struct.pack(">I", len(res)) + res + struct.pack(">I", len(lmi)) + lmi
    stored = _psd_matte(np.asarray(merged, np.uint8))
    out += struct.pack(">H", 0) + b"".join(np.ascontiguousarray(stored[..., i]).tobytes() for i in range(4))
    open(path, "wb").write(out)


def psd(st, out, scale=1.0, frame=None, dpi=None):
    s2 = scaled_state(st, scale); layers = []
    bases = clip_bases(s2, None)
    for L in exported(s2, frame):
        b = R.layer_buffer(s2, L)
        if L.mask is not None: b = b * L.mask[..., None]
        if L.blend == "erase": continue
        rgba = np.asarray(R.to_image(b), np.uint8)
        path = []; p = L.parent
        while p: path.append(p); p = s2.layer(p).parent
        layers.append({"name": "/".join(path[::-1] + [L.name]), "rgba": rgba, "blend": L.blend, "opacity": L.opacity,
                       "clip": bool(L.clip and bases.get(L.name) is not None), "visible": True})
    pm = R.composite(s2, frame)   # with groups: see png()
    merged = np.asarray(R.to_image(pm), np.uint8)
    write_psd(out, s2.W, s2.H, layers, merged, icc=srgb_icc(), dpi=dpi)
    res = {"psd": out, "layers": [l["name"] for l in layers], "size": [s2.W, s2.H], "profile": "sRGB"}
    try:
        from psd_tools import PSDImage
        p = PSDImage.open(out)
        res["verified_with_psd_tools"] = {"layers": len(list(p.descendants())), "size": list(p.size),
                                          "names_match": [l.name for l in p.descendants()] == [l["name"] for l in layers]}
    except ImportError:
        res["verified_with_psd_tools"] = "psd-tools not installed (skipped)"
    return res


# ===================================================================== toonz strokes.json
def strokes(st, out, layers=None, frame=None):
    S = []
    for L in exported(st, frame):
        if L.kind != "vector" or (layers and L.name not in layers): continue
        for it in L.items:
            for k, c in enumerate(it.get("centre") or []):
                ws = (it.get("widths") or [None] * (k + 1))[k] if it.get("widths") else None
                if ws is None: ws = [st.weights["outer"]] * len(c)
                wi = np.interp(np.linspace(0, 1, len(c)), np.linspace(0, 1, len(ws)), ws)
                closed = bool((it.get("closed") or [False] * (k + 1))[k]) if it.get("closed") else it["kind"] == "outline"
                S.append({"id": f"{it['id']}.{k}", "layer": L.name, "closed": closed,
                          "color": it["pieces"][0][1] if it["pieces"] else st.color("ink"),
                          "ctrl": [[round(x, 2), round(y, 2), round(float(w), 2)] for (x, y), w in zip(c, wi)]})
    json.dump({"canvas": [st.w, st.h], "source": "easel", "strokes": S}, open(out, "w"), separators=(",", ":"))
    return {"strokes_json": out, "strokes": len(S)}


# ===================================================================== timeline frames (+ onion)
def frames(st, outdir, fmt="svg", scale=1.0, onion=False, layers=None, name="frames", loop=True):
    if not st.timeline: raise BadOp("no timeline", "add {\"op\": \"timeline\", \"frames\": N, \"fps\": 12}")
    os.makedirs(outdir, exist_ok=True); n = st.timeline["frames"]; files = []; notes = set()
    for k in range(n):
        p = os.path.join(outdir, f"{k:03d}.{fmt}")
        if fmt == "svg":
            sub = st
            if layers:
                sub = copy.copy(st); sub.layers = [L for L in st.layers if L.name in layers or L.name.split("@")[0] in layers]
            svg, nt = vector_svg(sub, k, layered=False, rasters=False); notes.update(nt)
            open(p, "w").write(svg)
        else: png(st, p, scale, k)
        files.append(p)
    res = {"dir": outdir, "files": files, "frames": n, "notes": sorted(notes)}
    xs = st.timeline.get("xsheet")
    if xs:
        xp = os.path.join(outdir, "xsheet.json"); json.dump(xs, open(xp, "w"), indent=1); res["xsheet"] = xp
    if onion:
        cmd = [sys.executable, os.path.join(TOOLS, "anim", "onion.py"), "frames", outdir, "--name", name,
               "--out", os.path.join(outdir, "onion")]
        cmd += ["--xsheet", res["xsheet"]] if xs else ["--fps", str(st.timeline["fps"])] + (["--loop"] if loop else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        try: v = json.loads(r.stdout)
        except ValueError: v = {"result": "ERROR", "stderr": r.stderr[-800:]}
        res["onion"] = {"result": v.get("result"), "issues": v.get("issues", [])[:8], "outputs": v.get("outputs"),
                        "command": " ".join(cmd[1:])}
    return res


# ===================================================================== delivery: tags, print sizing, AA, readback
# Extension point for phases 3 and 6. Nothing below knows what a curve or an entity is:
#   set_item_markup(fn): fn(item) -> SVG string or None; used by vector_svg before the sampled polygons, so an item carrying
#                        item["curve"] can write real Beziers (None falls back to R.item_group).
#   register_sidecar(name, fn): fn(st, frame) -> JSON-able or None; each non-None result is packaged as exports/sidecars/NAME.<name>.json.
# The two sidecars registered here already pick up item["curve"] and st.entities the moment those exist.
SIDECARS = {}
_ITEM_MARKUP = None


def set_item_markup(fn):
    global _ITEM_MARKUP
    _ITEM_MARKUP = fn


def item_markup(it):
    if _ITEM_MARKUP is not None:
        m = _ITEM_MARKUP(it)
        if m is not None: return m
    return R.item_group(it)


def register_sidecar(name, fn): SIDECARS[name] = fn


def sidecars(st, frame=None):
    out = {}
    for name, fn in SIDECARS.items():
        v = fn(st, frame)
        if v is not None: out[name] = v
    return out


def _curve_markup(it):
    """SVG for an item with a retained curve: the fill as one real Bezier path, every other piece (shading, line) as drawn. A stroke's outline is a
    swept shape, so it stays geometry and carries its centreline in data-easel-curve. None = no curve (the default polygon path)."""
    cur = it.get("curve")
    if not cur: return None
    if it["kind"] == "stroke":
        return f'<g id="{it["id"]}" data-easel-curve="{CV.to_svg(cur)}">' + "".join(_piece_svg(*p) for p in it["pieces"]) + "</g>"
    geom = it.get("geom"); done = False; out = []
    for g, col, op in it["pieces"]:
        if g is None or g.is_empty: continue
        if not done and geom is not None and abs(g.area - geom.area) <= 1e-3 * max(geom.area, 1) and g.symmetric_difference(geom).area <= 1e-3 * max(geom.area, 1):
            done = True
            o = f' fill-opacity="{op:.3f}"' if op < 0.999 else ""
            out.append(f'<path d="{CV.to_svg(cur)}" fill-rule="{cur.get("fill_rule", "evenodd")}" fill="{col}"{o}/>')
        else: out.append(_piece_svg(g, col, op))
    return f'<g id="{it["id"]}">' + "".join(out) + "</g>" if out else ""


def _piece_svg(g, col, op):
    if g is None or g.is_empty: return ""
    d = pen.path_d(g, simplify=0.03)
    if not d: return ""
    return f'<path d="{d}" fill="{col}"' + (f' fill-opacity="{op:.3f}"' if op < 0.999 else "") + "/>"


set_item_markup(_curve_markup)


def _curve_sidecar(st, frame):
    C = {}; W = {}; K = {}; links = []
    for L in exported(st, frame):
        if L.kind not in VECTOR_KINDS: continue
        for it in L.items:
            if not it.get("curve"): continue
            C[it["id"]] = it["curve"]
            if it.get("curve_width"): W[it["id"]] = it["curve_width"]
            if it.get("curve_constraints"): K[it["id"]] = it["curve_constraints"]
            for lk in it.get("curve_links") or ():
                if lk not in links: links.append(lk)
    if not C: return None
    out = {"curves": C}
    if W: out["widths"] = W
    if K: out["constraints"] = K
    if links: out["links"] = links
    return out


def _entity_sidecar(st, frame):
    E = getattr(st, "entities", None)
    return {"entities": E} if E else None


register_sidecar("curves", _curve_sidecar)
register_sidecar("entities", _entity_sidecar)

_ICC = None


def srgb_icc():
    """the one output profile: every easel colour is sRGB-encoded and composited in that encoding (render.py), so sRGB is the
    truthful tag. Conversion to another working space is not implemented; a tag must never claim one."""
    global _ICC
    if _ICC is None:
        from PIL import ImageCms
        raw = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        raw[24:36] = bytes(12); raw[84:100] = bytes(16)   # creation date and profile id: identical files from identical documents
        _ICC = bytes(raw)
    return _ICC


def problem(code, where, detail, fix="", severity="WARN"):
    return {"code": code, "where": where, "detail": detail, "fix": fix, "severity": severity}


_UNITS = {"in": 1.0, "cm": 1 / 2.54, "mm": 1 / 25.4}
LOW_PRINT_DPI = 150   # estimated: common print-shop floor; 300 is the usual target


def parse_print_size(spec):
    """'8x10in', '21x29.7cm' or one side '8in' (width) -> (width, height) in inches; height may be None"""
    m = re.fullmatch(r"\s*([\d.]+)(?:\s*[x×]\s*([\d.]+))?\s*(in|cm|mm)\s*", str(spec).lower())
    if not m: raise BadOp(f"bad print size {spec!r}", "use WxHin, WxHcm, WxHmm or a single width such as 8in")
    k = _UNITS[m.group(3)]; w = float(m.group(1)) * k; h = float(m.group(2)) * k if m.group(2) else None
    if w <= 0 or (h is not None and h <= 0): raise BadOp(f"bad print size {spec!r}", "sizes must be positive")
    return w, h


def resolve_output(st, scale=1.0, dpi=None, print_size=None):
    """-> scale, dpi, print info, problems. print_size fits the canvas inside the box (aspect kept) at dpi (default 300)."""
    probs = []; info = None
    if dpi is not None and dpi <= 0: raise BadOp(f"bad dpi {dpi}", "dpi must be positive")
    if print_size:
        dpi = dpi or 300.0; w_in, h_in = parse_print_size(print_size)
        k = w_in * dpi / st.W
        if h_in is not None: k = min(k, h_in * dpi / st.H)
        scale = k
        px = [int(round(st.W * k)), int(round(st.H * k))]
        info = {"requested": print_size, "fit": "contain"}
        if h_in is not None and abs(px[0] / dpi - w_in) > 0.02 and abs(px[1] / dpi - h_in) > 0.02: info["letterboxed"] = True
    if dpi:
        W, H = int(round(st.W * scale)), int(round(st.H * scale))
        info = dict(info or {}, dpi=round(float(dpi), 3), width_in=round(W / dpi, 3), height_in=round(H / dpi, 3),
                    width_cm=round(W / dpi * 2.54, 2), height_cm=round(H / dpi * 2.54, 2))
        if dpi < LOW_PRINT_DPI:
            probs.append(problem("PRINT_LOW_DPI", "print", f"{dpi:g} dpi is below {LOW_PRINT_DPI} (estimated print floor)", "export at a higher dpi or a smaller print size"))
        if scale > 1.001 and any(L.kind not in VECTOR_KINDS and L.px is not None and L.export for L in st.layers):
            probs.append(problem("PRINT_RASTER_UPSCALED", "print", f"raster layers are enlarged {scale:.2f}x for this size; their true detail is {dpi / scale:.0f} dpi",
                                 "repaint raster layers at a higher ppu, or print smaller"))
    return scale, dpi, info, probs


EXPORT_MAX_PIXELS = 100_000_000   # estimated: one float32 RGBA render of this size is 1.6 GB; larger needs tiled rendering (section 40)
AA_MAX_PIXELS = 40_000_000   # estimated memory bound: one float32 RGBA buffer of this size is 640 MB


def render_output(st, scale=1.0, frame=None, aa=1):
    """the intended artwork at output size, premultiplied -> (pm, scaled state, aa used). aa > 1 renders VECTOR layers aa times
    larger and box-averages them in premultiplied space; raster layers are unchanged (no resampling loss)."""
    s2 = scaled_state(st, scale); aa = max(1, int(aa or 1))
    if aa > 1 and s2.W * s2.H * aa * aa > AA_MAX_PIXELS:
        aa = max(1, int((AA_MAX_PIXELS / (s2.W * s2.H)) ** 0.5))
    if aa > 1:
        s2 = copy.copy(s2); s2.render_cache = {}
        for L in s2.layers:
            if L.kind in VECTOR_KINDS and L.items:
                big = R.svg_to_premult(R.items_svg(s2, L.items), s2.W * aa, s2.H * aa, s2.ppu * aa)
                small = big.reshape(s2.H, aa, s2.W, aa, 4).mean(axis=(1, 3))
                s2.render_cache[L.name] = ((L.version, s2.ppu, L.kind, len(L.items)), small.astype(np.float32))
    return R.composite(s2, frame), s2, aa


def has_alpha(pm): return bool((pm[..., 3] < 0.999).any())


# ---- writers
def _save_raster(img, out, fmt, dpi=None, quality=92):
    kw = {"icc_profile": srgb_icc()}
    if dpi: kw["dpi"] = (dpi, dpi)
    if fmt == "png": img.save(out, "PNG", **kw)
    elif fmt == "tiff": img.save(out, "TIFF", compression="tiff_lzw", **kw)
    elif fmt == "jpeg": img.convert("RGB").save(out, "JPEG", quality=int(quality), subsampling=0, optimize=True, **kw)   # 4:4:4: chroma subsampling smears coloured line art
    else: raise BadOp(f"no raster writer for {fmt}")


def write_pdf(path, img, dpi=None):
    """one page, one image at exactly W/dpi x H/dpi inches (dpi None = 72, 1 px = 1 pt): Flate RGB, ICCBased sRGB, alpha as /SMask"""
    d = float(dpi or 72.0); W, H = img.size; wpt = W * 72.0 / d; hpt = H * 72.0 / d
    rgba = np.asarray(img.convert("RGBA"), np.uint8); alpha = rgba[..., 3]; icc = srgb_icc()
    rgb_z = zlib.compress(rgba[..., :3].tobytes(), 9)
    transparent = img.mode == "RGBA" and bool((alpha < 255).any())
    img_ref = 5; icc_ref = 6; next_ref = 7
    objs = {}
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[2] = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"
    group = b" /Group << /S /Transparency /CS /DeviceRGB /I true >>" if transparent else b""
    objs[3] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wpt:.4f} {hpt:.4f}] /Contents 4 0 R "
               f"/Resources << /XObject << /Im0 {img_ref} 0 R >> >>").encode() + group + b" >>"
    content = f"q {wpt:.4f} 0 0 {hpt:.4f} 0 0 cm /Im0 Do Q".encode()
    objs[4] = b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream"
    smask = b""
    if transparent:
        a_z = zlib.compress(alpha.tobytes(), 9)
        objs[next_ref] = (f"<< /Type /XObject /Subtype /Image /Width {W} /Height {H} /ColorSpace /DeviceGray /BitsPerComponent 8 "
                          f"/Filter /FlateDecode /Length {len(a_z)} >>\nstream\n").encode() + a_z + b"\nendstream"
        smask = f" /SMask {next_ref} 0 R".encode()
    objs[img_ref] = (f"<< /Type /XObject /Subtype /Image /Width {W} /Height {H} /ColorSpace [/ICCBased {icc_ref} 0 R] /BitsPerComponent 8 "
                     f"/Filter /FlateDecode /Length {len(rgb_z)}").encode() + smask + b" >>\nstream\n" + rgb_z + b"\nendstream"
    icc_z = zlib.compress(icc, 9)
    objs[icc_ref] = f"<< /N 3 /Alternate /DeviceRGB /Filter /FlateDecode /Length {len(icc_z)} >>\nstream\n".encode() + icc_z + b"\nendstream"
    info = max(objs) + 1
    objs[info] = b"<< /Producer (easel) >>"
    out = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n"; offs = {}
    for k in sorted(objs):
        offs[k] = len(out); out += f"{k} 0 obj\n".encode() + objs[k] + b"\nendobj\n"
    xref = len(out); out += f"xref\n0 {info + 1}\n0000000000 65535 f \n".encode()
    for k in range(1, info + 1): out += f"{offs[k]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {info + 1} /Root 1 0 R /Info {info} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    open(path, "wb").write(out)


# ---- limitations: named in every result, static per format plus what THIS document loses
FORMAT_LIMITS = {
    "png": ["flattened: one image, no layers", "sRGB only"],
    "tiff": ["flattened: one image, no layers", "sRGB, 8 bits per channel"],
    "jpeg": ["lossy", "no alpha: flattened on a background colour", "sRGB only"],
    "pdf": ["raster page: the artwork is an image, not vector paths", "one page, one frame, no layers", "sRGB only, no CMYK, no bleed or trim marks"],
    "svg": ["vector layers as sampled polygons (original curves connect after phases 3 and 6)", "raster layers embedded as PNG", "group opacity and group blend are not written", "sRGB by definition, no ICC"],
    "psd": ["groups flattened into layer names (a/b)", "group opacity and group blend are lost in the layer stack", "layer masks baked into pixels", "8-bit RGB"],
}


def doc_limits(st, fmt, frame=None, pm=None):
    out = []
    layers = exported(st, frame)
    if st.timeline and fmt != "frames": out.append(f"timeline document: one frame only ({0 if frame is None else frame} of {st.timeline['frames']}); use frames for all")
    masked = [L.name for L in layers if L.mask is not None]
    grouped = [L.name for L in layers if L.parent]
    dropped_groups = [L.name for L in st.layers if L.kind == "group" and (L.opacity < 0.999 or L.blend != "normal")]
    erase = [L.name for L in layers if L.blend == "erase"]
    behind = [L.name for L in layers if L.blend == "behind"]
    if fmt == "svg":
        vmask = [n for n in masked if st.layer(n).kind in VECTOR_KINDS]
        if vmask: out.append(f"layer masks dropped on vector layers: {vmask}")
        if dropped_groups: out.append(f"group opacity/blend not written: {dropped_groups}")
        if erase: out.append(f"erase layers written as normal paint: {erase}")
        if behind: out.append(f"behind layers written as normal paint: {behind}")
    if fmt == "psd":
        if erase: out.append(f"erase layers are absent from the layer stack (merged image is correct): {erase}")
        if behind: out.append(f"behind layers export as normal blend in the layer stack: {behind}")
        if dropped_groups: out.append(f"group opacity/blend lost in the layer stack (merged image is correct): {dropped_groups}")
        if grouped and not dropped_groups: out.append("group structure flattened into layer names")
    if fmt == "jpeg" and pm is not None and has_alpha(pm): out.append("this artwork has transparency; it is flattened in the JPEG")
    return out


# ---- readback
def diff_stats(a, b):
    """8-bit images of equal mode; alpha-0 pixels agree whatever their RGB"""
    if a.shape != b.shape: return {"size_match": False, "a": list(a.shape), "b": list(b.shape)}
    d = np.abs(a.astype(np.int32) - b.astype(np.int32))
    if a.shape[-1] == 4: d[(a[..., 3] == 0) & (b[..., 3] == 0)] = 0
    per = d.max(-1); i = int(per.argmax()); y, x = np.unravel_index(i, per.shape)
    return {"size_match": True, "diff_px": int((per > 0).sum()), "big_diff_px": int((per > 16).sum()), "diff_frac": round(float((per > 0).mean()), 6),
            "max": int(per.max()), "mean": round(float(d.mean()), 4), "worst": [int(x), int(y)]}


def local_range_stats(want, got, r=1, tol=6):
    """fraction of pixels of `got` outside the min..max of `want` in a (2r+1) square, by more than tol levels: finds wrong content
    and wrong colour, and allows the small resampling and sub-pixel placement of a page renderer"""
    from scipy.ndimage import maximum_filter, minimum_filter
    if want.shape != got.shape: return {"size_match": False}
    k = (2 * r + 1, 2 * r + 1, 1); w = want.astype(np.float32); g = got.astype(np.float32)
    over = np.maximum(g - maximum_filter(w, size=k), 0) + np.maximum(minimum_filter(w, size=k) - g, 0)
    per = over.max(-1); y, x = np.unravel_index(int(per.argmax()), per.shape)
    return {"size_match": True, "mean": round(float(np.abs(g - w).mean()), 4), "outside_px": int((per > tol).sum()), "outside_frac": round(float((per > tol).mean()), 6), "worst": [int(x), int(y)]}


def _read_raster(path):
    bomb, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None    # our own file; a large print must not trip Pillow's guard
    try: im = Image.open(path); im.load()
    finally: Image.MAX_IMAGE_PIXELS = bomb
    with im:
        info = dict(im.info); mode = im.mode; arr = np.asarray(im.convert("RGBA" if "A" in mode else "RGB"), np.uint8).copy()
    d = info.get("dpi")
    return {"array": arr, "profile": info.get("icc_profile"), "dpi": float(d[0]) if d else None, "mode": mode}


def _pdf_objects(path):
    data = open(path, "rb").read(); objs = {}
    for m in re.finditer(rb"(\d+) 0 obj\n", data):
        end = data.find(b"\nendobj", m.end())
        objs[int(m.group(1))] = data[m.end():end]
    return objs, data


def _pdf_stream(body):
    head, _, rest = body.partition(b"stream\n")
    n = int(re.search(rb"/Length (\d+)", head).group(1)); raw = rest[:n]
    return head, (zlib.decompress(raw) if b"FlateDecode" in head else raw)


def read_pdf(path):
    """structural readback of the file itself: page box, the image's samples, profile, soft mask"""
    objs, data = _pdf_objects(path)
    if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-16:]: raise BadOp(f"{path} is not a complete PDF")
    page = next(b for b in objs.values() if b"/Type /Page " in b or b.startswith(b"<< /Type /Page "))
    box = [float(v) for v in re.search(rb"/MediaBox \[([^\]]+)\]", page).group(1).split()]
    img = next(b for b in objs.values() if b"/Subtype /Image" in b and b"ICCBased" in b)
    head, samples = _pdf_stream(img)
    W = int(re.search(rb"/Width (\d+)", head).group(1)); H = int(re.search(rb"/Height (\d+)", head).group(1))
    rgb = np.frombuffer(samples, np.uint8).reshape(H, W, 3)
    icc = _pdf_stream(objs[int(re.search(rb"/ICCBased (\d+) 0 R", head).group(1))])[1]
    sm = re.search(rb"/SMask (\d+) 0 R", head)
    arr = np.dstack([rgb, np.frombuffer(_pdf_stream(objs[int(sm.group(1))])[1], np.uint8).reshape(H, W)]) if sm else rgb
    return {"array": arr, "profile": icc, "page_pt": box[2:], "width": W, "height": H}


def _poppler(path, dpi, W, H):
    """an independent reader: poppler renders the page on white paper at 1 output pixel per image pixel. None when not installed."""
    tool = shutil.which("pdftoppm")
    if not tool: return None
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([tool, "-r", f"{dpi:g}", "-png", "-singlefile", path, os.path.join(td, "p")], capture_output=True, text=True)
        if r.returncode != 0: return {"error": r.stderr.strip()[:200]}
        arr = np.asarray(Image.open(os.path.join(td, "p.png")).convert("RGB"), np.uint8).copy()
    if arr.shape[:2] != (H, W): return {"error": f"poppler page raster {arr.shape[1]}x{arr.shape[0]}, expected {W}x{H}"}
    return {"array": arr}


# tolerances, estimated from the measured spread of correct files in tests/test_package.py (levels of 255)
JPEG_MAX_MEAN = {90: 3.0, 75: 6.0, 0: 12.0}
POPPLER_MAX_OUTSIDE = 0.01    # poppler enlarges an image's box by up to 1 px and resamples, so its page is compared against each pixel's 3x3 neighbourhood; the bit-exact check is the sample stream
RESVG_MAX_MEAN, RESVG_MAX_BIG_FRAC = 1.5, 0.002


def _jpeg_limit(q): return next(v for k, v in sorted(JPEG_MAX_MEAN.items(), reverse=True) if q >= k)


def _check_tags(res, expect_dpi, where):
    probs = []
    icc_ok = res.get("profile") == srgb_icc()
    if not icc_ok: probs.append(problem("EXPORT_PROFILE_MISSING", where, "the sRGB profile is not in the file as written", "report: writer did not embed the profile", "FAIL"))
    if expect_dpi and (res.get("dpi") is None or abs(res["dpi"] - expect_dpi) > 0.5):
        probs.append(problem("EXPORT_DPI_MISMATCH", where, f"file reads {res.get('dpi')} dpi, intended {expect_dpi:g}", "report: writer did not store the resolution", "FAIL"))
    return probs


def _rasterize_svg(path, st_ppu, W, H):
    return R.svg_to_premult(open(path).read(), W, H, st_ppu)


def verify_export(path, fmt, intended, ctx):
    """read the WRITTEN file back and compare it with the intended artwork -> (verdict dict, problems).
    intended = premultiplied float HxWx4; ctx: bg, dpi, quality, scale (for SVG), limits (document-specific)."""
    fmt = {"jpg": "jpeg", "tif": "tiff"}.get(fmt, fmt)
    bg = ctx.get("bg"); dpi = ctx.get("dpi"); limits = list(ctx.get("limits") or [])
    want_rgba = np.asarray(R.to_image(intended), np.uint8)
    probs = []; v = {"format": fmt, "reader": None}
    if fmt in ("png", "tiff"):
        v["reader"] = "PIL"; res = _read_raster(path)
        want = np.asarray(R.to_image(intended, bg), np.uint8) if bg else want_rgba
        got = res["array"]
        if got.shape[-1] == 3 and want.shape[-1] == 4 and not has_alpha(intended): want = want[..., :3]
        v["pixels"] = diff_stats(want, got)
        v["alpha"] = "RGBA" if got.shape[-1] == 4 else "none"
        if not v["pixels"].get("size_match") or v["pixels"]["diff_px"]:
            probs.append(problem("EXPORT_MISMATCH", path, f"pixels differ from the artwork: {v['pixels']}", "the writer changed the image", "FAIL"))
        probs += _check_tags(res, dpi, path)
        if fmt == "tiff":
            try:
                import tifffile
                with tifffile.TiffFile(path) as t:
                    v["tifffile_shape"] = list(t.pages[0].shape)
                    try: second = t.pages[0].asarray()
                    except ValueError as e: second = None; v["tifffile"] = f"structure read only: {str(e)[:80]}"   # LZW needs imagecodecs
                    if second is not None:
                        v["reader"] = "PIL+tifffile"
                        if not (second[..., :want.shape[-1]] == want).all():
                            probs.append(problem("EXPORT_MISMATCH", path, "tifffile (second reader) sees different pixels", "the writer changed the image", "FAIL"))
            except ImportError: v["tifffile"] = "not installed"
    elif fmt == "jpeg":
        v["reader"] = "PIL"; res = _read_raster(path); q = int(ctx.get("quality", 92))
        want = np.asarray(R.to_image(intended, bg or "#ffffff"), np.uint8)
        v["pixels"] = diff_stats(want, res["array"]); lim = _jpeg_limit(q); v["max_mean_allowed"] = lim
        if not v["pixels"].get("size_match") or v["pixels"]["mean"] > lim:
            probs.append(problem("EXPORT_MISMATCH", path, f"JPEG further from the artwork than quality {q} allows ({lim} levels mean): {v['pixels']}", "raise --quality; if that does not help this is an easel bug", "FAIL"))
        probs += _check_tags(res, dpi, path)
    elif fmt == "pdf":
        res = read_pdf(path); v["reader"] = "easel-structural"; v["page_pt"] = res["page_pt"]
        H, W = want_rgba.shape[:2]; d = float(dpi or 72.0); exp = [W * 72.0 / d, H * 72.0 / d]
        v["expected_page_pt"] = [round(x, 4) for x in exp]
        if max(abs(a - b) for a, b in zip(res["page_pt"], exp)) > 0.01: probs.append(problem("EXPORT_PAGE_MISMATCH", path, f"page {res['page_pt']} pt, intended {exp}", "report: bad MediaBox", "FAIL"))
        want = np.asarray(R.to_image(intended, bg), np.uint8) if bg else want_rgba
        got = res["array"]
        if got.shape[-1] == 3 and want.shape[-1] == 4 and not has_alpha(intended): want = want[..., :3]
        v["pixels"] = diff_stats(want, got)
        if not v["pixels"].get("size_match") or v["pixels"]["diff_px"]:
            probs.append(problem("EXPORT_MISMATCH", path, f"PDF samples differ from the artwork: {v['pixels']}", "the writer changed the image", "FAIL"))
        probs += _check_tags(res, None, path)
        pop = _poppler(path, d, W, H)
        if pop is None: v["poppler"] = "pdftoppm not installed (independent page render skipped)"
        elif pop.get("error"): v["poppler"] = pop["error"]; probs.append(problem("EXPORT_PDF_UNREADABLE", path, pop["error"], "report: poppler could not render this PDF", "FAIL"))
        else:
            v["reader"] = "easel-structural+poppler"
            paper = np.asarray(R.to_image(intended, bg or "#ffffff"), np.uint8); v["poppler"] = local_range_stats(paper, pop["array"])
            if not v["poppler"].get("size_match") or v["poppler"]["outside_frac"] > POPPLER_MAX_OUTSIDE:
                probs.append(problem("EXPORT_MISMATCH", path, f"poppler's page differs from the artwork: {v['poppler']}", "the PDF does not display as intended", "FAIL"))
    elif fmt == "svg":
        v["reader"] = "resvg"; H, W = want_rgba.shape[:2]
        got = np.asarray(R.to_image(_rasterize_svg(path, ctx["ppu"], W, H)), np.uint8); v["pixels"] = diff_stats(want_rgba, got)
        big = v["pixels"].get("big_diff_px", 1 << 30) / (W * H)
        if not v["pixels"].get("size_match") or v["pixels"]["mean"] > RESVG_MAX_MEAN or big > RESVG_MAX_BIG_FRAC:
            sev = "WARN" if limits else "FAIL"
            probs.append(problem("EXPORT_MISMATCH", path, f"the SVG renders differently from the artwork: {v['pixels']}" + (f"; explained by: {limits}" if limits else ""),
                                 "see limitations" if limits else "an unexplained SVG difference is an easel bug", sev))
    elif fmt == "psd":
        try:
            from psd_tools import PSDImage
            from psd_tools.constants import Resource
        except ImportError:
            v["reader"] = "none"; probs.append(problem("EXPORT_READBACK_SKIPPED", path, "psd-tools not installed", "uv pip install psd-tools")); return v, probs
        p = PSDImage.open(path); v["reader"] = "psd-tools"; v["layers"] = len(list(p.descendants()))
        raw = _psd_merged_raw(path)               # the stored merged image, matted on white (see _psd_matte)
        v["pixels"] = diff_stats(_psd_matte(want_rgba), raw)
        if not v["pixels"].get("size_match") or v["pixels"]["diff_px"]:
            probs.append(problem("EXPORT_MISMATCH", path, f"merged image differs from the artwork: {v['pixels']}", "the writer changed the image", "FAIL"))
        v["psd_tools_merged_on_white"] = diff_stats(np.asarray(R.to_image(intended, "#ffffff"), np.uint8), np.asarray(_on_white(p.topil()), np.uint8))
        icc = p.image_resources.get_data(Resource.ICC_PROFILE)
        res_dpi = None
        ri = p.image_resources.get_data(Resource.RESOLUTION_INFO)
        if ri is not None: res_dpi = float(getattr(ri, "horizontal", 0)) / (65536.0 if float(getattr(ri, "horizontal", 0)) > 2000 else 1.0)
        probs += _check_tags({"profile": icc, "dpi": res_dpi}, dpi, path)
        v["stack"] = _psd_stack_diff(p, want_rgba)
        st_ = v["stack"]
        if not st_.get("size_match") or st_["mean"] > 1.5 or st_["big_diff_px"] / max(1, want_rgba.shape[0] * want_rgba.shape[1]) > RESVG_MAX_BIG_FRAC:
            sev = "WARN" if limits else "FAIL"
            probs.append(problem("EXPORT_LAYERS_DIFFER", path, f"recompositing the PSD layers differs from the artwork: {st_}" + (f"; explained by: {limits}" if limits else ""),
                                 "see limitations" if limits else "an unexplained layer difference is an easel bug", sev))
    else: raise BadOp(f"no readback for {fmt}")
    v["match"] = not any(p_["severity"] == "FAIL" for p_ in probs)
    return v, probs


def _on_white(pil):
    rgba = np.asarray(pil.convert("RGBA"), np.float32) / 255.0
    return (np.clip(rgba[..., :3] * rgba[..., 3:4] + (1 - rgba[..., 3:4]), 0, 1) * 255 + 0.5).astype(np.uint8)


def _psd_matte(rgba):
    """the merged image as PSD stores it: colour already composited on white (psd-tools removes that matte when it reads),
    alpha alongside. Straight colour there shows dark fringes in other readers."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = np.clip(rgba[..., :3] * a + 255.0 * (1 - a), 0, 255) + 0.5
    return np.dstack([rgb.astype(np.uint8), rgba[..., 3]])


def _psd_merged_raw(path):
    d = open(path, "rb").read()
    H_, W_ = struct.unpack(">II", d[14:22]); off = 26
    for _ in range(3): off += 4 + struct.unpack(">I", d[off:off + 4])[0]
    comp = struct.unpack(">H", d[off:off + 2])[0]
    if comp != 0: raise BadOp(f"{path}: merged image is compressed ({comp}); easel writes raw")
    return np.frombuffer(d, np.uint8, H_ * W_ * 4, off + 2).reshape(4, H_, W_).transpose(1, 2, 0)


PSD_NAMES = {v: k for k, v in PSD_BLEND.items() if k not in ("erase", "behind")}


def _psd_stack_diff(p, want):
    H, W = want.shape[:2]; out = np.zeros((H, W, 4), np.float32); base = None
    for layer in p.descendants():
        if layer.is_group(): continue
        pil = layer.topil(); buf = np.zeros((H, W, 4), np.float32)
        if pil is not None and pil.width and pil.height:
            cropped = R.to_premult(np.asarray(pil.convert("RGBA"), np.float32) / 255.0)
            l, t = layer.left, layer.top; buf[t:t + pil.height, l:l + pil.width] = cropped
        mode = PSD_NAMES.get(layer._record.blend_mode.value.encode("latin-1") if isinstance(layer._record.blend_mode.value, str) else layer._record.blend_mode.value, "normal")
        if layer._record.clipping and base is not None: buf = buf * base[..., None]
        else: base = buf[..., 3].copy()
        out = R.blend_over(out, buf, mode, layer.opacity / 255.0 if layer.opacity > 1 else layer.opacity)
    return diff_stats(want, np.asarray(R.to_image(out), np.uint8))


# ---- transparent edges
EDGE_BGS = ("#ffffff", "#000000", "#808080", "#ff00ff")
EDGE_TOL = 6          # levels; estimated: 8-bit rounding of straight colour on a partly transparent pixel stays within about 2
EDGE_MAX_BAD = 0.01   # estimated: 1 % of judged edge pixels


def edge_report(rgba, bgs=EDGE_BGS):
    """Composite the file on each background and look at the antialiasing band: pixels that touch solid artwork and bare
    canvas. Such a pixel must lie between its local solid colours and the background; outside that range is a halo."""
    from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter
    if rgba.shape[-1] != 4: return {"result": "PASS", "note": "no alpha channel"}
    a = rgba[..., 3].astype(np.float32); solid = a >= 254; bare = a <= 5
    partial = (a > 5) & (a < 254); st8 = np.ones((3, 3), bool)
    band = partial & binary_dilation(solid, st8, 2) & binary_dilation(bare, st8, 2)
    n = int(band.sum())
    if not solid.any() or n == 0:
        return {"result": "PASS", "edge_pixels": n, "note": "no antialiased band between solid artwork and bare canvas"}
    # local colour authorities: solid pixels and translucent plateaus (group opacity, soft paint), never the ramp being judged
    core = (solid | (partial & ~binary_dilation(bare, st8, 3)))[..., None]   # a ramp rarely runs 4 px in from bare canvas
    rgb = rgba[..., :3].astype(np.float32); k = 9
    high = maximum_filter(np.where(core, rgb, -1.0), size=(k, k, 1))
    low = minimum_filter(np.where(core, rgb, 256.0), size=(k, k, 1))
    per = {}; worst_all = None
    for hx in bgs:
        B = np.asarray(pen._hex(hx), np.float32) * 255.0; al = a[..., None] / 255.0
        comp = rgb * al + B * (1 - al)
        lo = np.minimum(low, B); hi = np.maximum(high, B)
        over = np.maximum(comp - hi, 0) + np.maximum(lo - comp, 0)
        o = over.max(-1) * band
        bad = o > EDGE_TOL; nb = int(bad.sum())
        y, x = np.unravel_index(int(o.argmax()), o.shape)
        e = {"bg": hx, "bad_pixels": nb, "bad_frac": round(nb / n, 5), "max_overshoot": round(float(o.max()), 2), "worst": [int(x), int(y)]}
        per[hx] = e
        if worst_all is None or e["bad_frac"] > worst_all["bad_frac"]: worst_all = e
    res = "FAIL" if worst_all["bad_frac"] > EDGE_MAX_BAD and worst_all["bad_pixels"] >= 8 else "PASS"
    return {"result": res, "edge_pixels": n, "backgrounds": per, "worst": worst_all}


def edge_files(st, outdir, scale=1.0, frame=None):
    """the edge verdict on the artwork, its composites on each background (to Read), and the AA report"""
    os.makedirs(outdir, exist_ok=True)
    pm, _, _ = render_output(st, scale, frame); rgba = np.asarray(R.to_image(pm), np.uint8); out = {"edges": edge_report(rgba), "aa": aa_report(st, scale, frame), "files": []}
    for hx in EDGE_BGS:
        p = os.path.join(outdir, f"on_{hx[1:]}.png"); _save_raster(R.to_image(pm, hx), p, "png"); out["files"].append(p)
    probs = []
    if out["edges"]["result"] == "FAIL": probs.append(problem("EDGE_HALO", outdir, f"antialiased edge pixels leave the local colour range: {out['edges']['worst']}", "inspect the edge at that point", "FAIL"))
    if out["aa"]["result"] == "WARN": probs.append(problem("AA_ROUGH", outdir, f"edges differ from a {out['aa']['reference_aa']}x reference: {out['aa']}", "export with --aa 4"))
    out["problems"] = probs; return out


# ---- antialiasing quality
AA_REF = 4
AA_WARN_P99 = 96    # levels; estimated: a hard-stepped edge sits near 128 from a supersampled one, resvg measured well below (tests/test_package.py)


def aa_compare(test8, ref8):
    """two 8-bit RGBA renders of the same artwork -> error at the edge pixels (where the reference differs from its neighbours)"""
    a = np.asarray(ref8, np.float32); t = np.asarray(test8, np.float32)
    pa = a[..., :3] * a[..., 3:4] / 255.0; pt = t[..., :3] * t[..., 3:4] / 255.0
    pa = np.concatenate([pa, a[..., 3:4]], -1); pt = np.concatenate([pt, t[..., 3:4]], -1)
    g = np.zeros(pa.shape[:2], np.float32)
    g[:-1] = np.maximum(g[:-1], np.abs(pa[1:] - pa[:-1]).max(-1)); g[:, :-1] = np.maximum(g[:, :-1], np.abs(pa[:, 1:] - pa[:, :-1]).max(-1))
    edge = g > 12
    if not edge.any(): return {"edge_pixels": 0}
    err = np.abs(pt - pa).max(-1)[edge]
    return {"edge_pixels": int(edge.sum()), "mean_error": round(float(err.mean()), 2), "p99_error": round(float(np.percentile(err, 99)), 2)}


def aa_report(st, scale=1.0, frame=None):
    """resvg's antialiasing at this size against a 4x supersampled render of the same vector layers (raster layers are identical in both)"""
    a, _, _ = render_output(st, scale, frame, 1); b, _, used = render_output(st, scale, frame, AA_REF)
    r = aa_compare(np.asarray(R.to_image(a), np.uint8), np.asarray(R.to_image(b), np.uint8))
    r.update({"reference_aa": used, "scale": scale, "warn_p99": AA_WARN_P99})
    r["result"] = "WARN" if r.get("p99_error", 0) > AA_WARN_P99 else "PASS"
    return r


# ---- output-size previews
def size_previews(st, outdir, sizes=(1024, 512, 256, 128, 64, 32), frame=None, bg=None):
    """the artwork re-rendered at each output size (vectors really re-rasterised, not a shrunk PNG), plus one side-by-side sheet at true pixel size"""
    os.makedirs(outdir, exist_ok=True); native = max(st.W, st.H); out = []; ims = []
    for sz in sorted(set(s for s in sizes if s <= native) | {native}, reverse=True):
        k = sz / native
        pm, _, _ = render_output(st, k, frame)
        img = R.to_image(pm, bg) if bg else R.to_image(pm)
        p = os.path.join(outdir, f"size_{sz}.png"); _save_raster(img, p, "png")
        out.append({"size": sz, "pixels": list(img.size), "path": p}); ims.append(img)
    W = sum(i.width + 8 for i in ims) + 8; H = max(i.height for i in ims) + 16
    sheet = Image.new("RGB", (W, H), (128, 128, 128)); x = 8
    cell = 8; chk = Image.fromarray((np.indices((H // cell + 1, W // cell + 1)).sum(0) % 2 * 40 + 96).astype(np.uint8)).resize((W, H), Image.NEAREST).convert("RGB")
    sheet.paste(chk, (0, 0))
    for i in ims:
        rgba = i.convert("RGBA"); sheet.paste(rgba, (x, H - 8 - i.height), rgba); x += i.width + 8
    sp = os.path.join(outdir, "sizes_sheet.png"); sheet.save(sp)
    return {"sizes": out, "sheet": sp}


# ---- one call
DELIVERY_FORMATS = ("png", "tiff", "tif", "jpeg", "jpg", "pdf", "svg", "psd")


def deliver(st, fmt, out, scale=1.0, frame=None, bg=None, dpi=None, print_size=None, quality=92, aa=1, verify=True, vector_only=False, edges=True):
    """write one delivery file: tags + print sizing + readback + limitations. -> result dict with `problems` (never raises on a mismatch)."""
    fmt0 = fmt; fmt = {"jpg": "jpeg", "tif": "tiff"}.get(fmt, fmt)
    if fmt not in DELIVERY_FORMATS: raise BadOp(f"unknown delivery format {fmt0}", f"one of {', '.join(DELIVERY_FORMATS)}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    scale, dpi, print_info, probs = resolve_output(st, scale, dpi, print_size)
    if st.W * st.H * scale * scale > EXPORT_MAX_PIXELS:
        raise BadOp(f"{int(st.W * scale)}x{int(st.H * scale)} px is over the {EXPORT_MAX_PIXELS} pixel limit for one render", "reduce the print size or dpi")
    raster = fmt in ("png", "tiff", "jpeg", "pdf")
    pm, s2, aa_used = render_output(st, scale, frame, aa if raster else 1)
    W, H = s2.W, s2.H; lost = doc_limits(st, fmt, frame, pm); limits = list(FORMAT_LIMITS[fmt]) + lost   # only `lost` (what THIS document loses) can excuse a mismatch
    if aa_used != max(1, int(aa or 1)) and raster:
        limits.append(f"antialiasing capped at {aa_used}x by the {AA_MAX_PIXELS} pixel limit")
    if not raster and (aa or 1) > 1: limits.append(f"aa ignored for {fmt}: it stores layers, not this render")
    flatten = bg or ("#ffffff" if fmt == "jpeg" else None)
    res = {"format": fmt, "path": out, "size": [W, H], "profile": "sRGB", "scale": round(scale, 6), "aa": aa_used if raster else 1, "print": print_info}
    if fmt in ("png", "tiff"):
        img = R.to_image(pm, flatten) if flatten else R.to_image(pm)
        _save_raster(img, out, fmt, dpi)
    elif fmt == "jpeg":
        img = R.to_image(pm, flatten); _save_raster(img, out, fmt, dpi, quality); res["quality"] = int(quality); res["bg"] = flatten
    elif fmt == "pdf":
        img = R.to_image(pm, flatten) if flatten else R.to_image(pm); write_pdf(out, img, dpi); res["page_pt"] = [round(W * 72.0 / (dpi or 72.0), 3), round(H * 72.0 / (dpi or 72.0), 3)]
    elif fmt == "svg":
        svg, notes = vector_svg(st, frame, layered=not vector_only, rasters=not vector_only, curves=True)
        if print_info:
            svg = re.sub(r'width="[\d.]+" height="[\d.]+">', f'width="{W / dpi:.4f}in" height="{H / dpi:.4f}in">', svg, count=1)
        open(out, "w").write(svg); res["notes"] = notes; limits += notes; lost += notes; res["bytes"] = len(svg)
        if vector_only: limits.append("vector-only: raster layers omitted"); lost.append("vector-only: raster layers omitted")
    elif fmt == "psd":
        r = psd(st, out, scale, frame, dpi=dpi); res["layers"] = r["layers"]; res["verified_with_psd_tools"] = r["verified_with_psd_tools"]
    res["bytes"] = os.path.getsize(out); res["limitations"] = limits
    if flatten and fmt != "jpeg": res["bg"] = flatten
    if verify:
        v, vp = verify_export(out, fmt, pm, {"bg": flatten, "dpi": dpi, "quality": quality, "limits": lost, "ppu": (dpi / 96.0 if print_info and fmt == "svg" else s2.ppu), "vector_only": vector_only})
        res["verification"] = v; probs += vp
    if raster and fmt != "jpeg" and not flatten and edges and has_alpha(pm):
        written = read_pdf(out)["array"] if fmt == "pdf" else _read_raster(out)["array"]   # judge the file, not the buffer it came from
        e = edge_report(written); res["edges"] = e
        if e["result"] == "FAIL":
            probs.append(problem("EDGE_HALO", out, f"antialiased edge pixels leave the local colour range: {e['worst']}", "inspect the edge at that point: a colour fringe was written", "FAIL"))
    res["problems"] = probs
    return res
