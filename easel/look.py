"""AI eyes: PNG views Claude Reads instead of looking at a screen, each with numbers attached.

views: full, crop, value, silhouette, flip, squint, weights, palette, focal, diff, onion, layers, sheet (all-in-one);
inspection packages and pass views: inspect, crops, ids, actual, contour, fill, lighting, alpha, change, why, cross (see inspection.py)"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage as ndi
from core import pen, BadOp, VECTOR_KINDS
import render as R

VIEWS = ("full", "crop", "value", "silhouette", "flip", "squint", "weights", "palette", "focal", "diff", "onion", "layers", "sheet", "turnaround", "masses", "rhythm", "weight", "construction", "composition")
INSPECT_VIEWS = ("inspect", "crops", "ids", "actual", "contour", "fill", "lighting", "alpha", "change", "why", "cross")   # inspection.py (spec section 33)
PAPER = "#f3ead8"


def _font(sz=12):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try: return ImageFont.truetype(f, sz)
        except Exception: pass
    return ImageFont.load_default()


def label(im, text, sz=13):
    im = im.convert("RGB"); d = ImageDraw.Draw(im); f = _font(sz)
    w = d.textlength(text, font=f) + 8
    d.rectangle([0, 0, w, sz + 6], fill=(20, 18, 24)); d.text((4, 2), text, fill=(240, 236, 228), font=f)
    return im


def fit(im, side):
    s = side / max(im.size)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS if s < 1 else Image.NEAREST)


def grid(ims, cols=3, pad=6, bg=(40, 38, 46)):
    w = max(i.width for i in ims); h = max(i.height for i in ims); rows = (len(ims) + cols - 1) // cols
    out = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), bg)
    for k, im in enumerate(ims):
        out.paste(im.convert("RGB"), (pad + (k % cols) * (w + pad), pad + (k // cols) * (h + pad)))
    return out


def lstar(rgb):
    return pen.lab(np.clip(rgb, 0, 1))[..., 0]


def subject(pm, thresh=0.5): return pm[..., 3] > thresh


# ===================================================================== analyses (shared with check)
def value_stats(pm):
    m = subject(pm)
    if m.sum() < 10: return {"subject_px": int(m.sum())}
    L = lstar(R.flat_rgb(pm, (1, 1, 1)))[m]
    g = [float((L < 35).mean()), float(((L >= 35) & (L < 68)).mean()), float((L >= 68).mean())]
    return {"subject_px": int(m.sum()), "L_p5": round(float(np.percentile(L, 5)), 1), "L_p50": round(float(np.median(L)), 1),
            "L_p95": round(float(np.percentile(L, 95)), 1), "range": round(float(np.percentile(L, 95) - np.percentile(L, 5)), 1),
            "groups_dark_mid_light": [round(x, 3) for x in g]}


def focal_map(pm, ppu):
    """edge-contrast + saturation-contrast map -> (map 0..1, peaks [(x, y, strength)] in drawing units)"""
    rgb = R.flat_rgb(pm, np.asarray(pen._hex(PAPER))); lab = pen.lab(rgb); m = subject(pm, 0.2)
    sig = max(1.0, 1.2 * ppu)
    gl = np.hypot(*np.gradient(ndi.gaussian_filter(lab[..., 0], sig)))
    ch = np.hypot(lab[..., 1], lab[..., 2])
    sat_c = np.abs(ch - ndi.gaussian_filter(ch, 8 * ppu))
    val_c = np.abs(lab[..., 0] - ndi.gaussian_filter(lab[..., 0], 8 * ppu))
    f = gl / (gl.max() + 1e-6) * 0.35 + sat_c / (sat_c.max() + 1e-6) * 0.3 + val_c / (val_c.max() + 1e-6) * 0.35
    f = ndi.gaussian_filter(f * m, 6 * ppu); f /= (f.max() + 1e-6)
    peaks = []; ff = f.copy(); r = int(18 * ppu)
    for _ in range(3):
        y, x = np.unravel_index(np.argmax(ff), ff.shape); s = float(ff[y, x])
        if s < 0.2: break
        peaks.append((round((x + 0.5) / ppu, 1), round((y + 0.5) / ppu, 1), round(s, 3)))
        ff[max(0, y - r):y + r, max(0, x - r):x + r] = 0
    return f, peaks


def silhouette_read(pm, target_px):
    """IoU of the silhouette after a round trip through the in-game size (thin parts that vanish)"""
    m = subject(pm)
    if m.sum() < 10: return None, None
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = m[y0:y1, x0:x1]; s = target_px / max(crop.shape)
    im = Image.fromarray((crop * 255).astype(np.uint8))
    small = im.resize((max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))), Image.BOX)
    back = np.asarray(small.point(lambda v: 255 if v >= 128 else 0).resize(im.size, Image.NEAREST)) > 127
    iou = float((back & crop).sum() / max(1, (back | crop).sum()))
    return round(iou, 3), small


def weight_map(st, pm_ink, ink_hex):
    """line-weight heatmap of the ink: width (drawing units) along each line"""
    rgb = R.to_straight(pm_ink)[..., :3]; a = pm_ink[..., 3]
    ink = (a > 0.5) & (np.abs(lstar(rgb) - float(pen.lab(np.array(pen._hex(ink_hex)))[0])) < 18)
    if ink.sum() < 10: return None, {}
    from skimage.morphology import skeletonize
    dt = ndi.distance_transform_edt(ink); sk = skeletonize(ink)
    w = np.where(sk, 2 * dt / st.ppu, 0)
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    wf = w[iy, ix] * ink
    vals = w[sk]
    return wf, {"median": round(float(np.median(vals)), 2), "p10": round(float(np.percentile(vals, 10)), 2),
                "p90": round(float(np.percentile(vals, 90)), 2), "max": round(float(vals.max()), 2)}


def palette_usage(st, pm, top=14):
    m = subject(pm, 0.5)
    if m.sum() < 10: return [], np.zeros(m.shape, bool)
    rgb = R.to_straight(pm)[..., :3][m]
    cols = st.pal.colors(); C = np.array([pen._hex(c) for c in cols], np.float32)
    lab = pen.lab(rgb); CL = pen.lab(C)
    d = np.sqrt(((lab[:, None, :] - CL[None]) ** 2).sum(-1)); idx = d.argmin(1); dmin = d.min(1)
    off = dmin > 12
    use = []
    for i in np.argsort(-np.bincount(idx[~off], minlength=len(cols)))[:top]:
        n = int((idx[~off] == i).sum())
        if n: use.append({"hex": cols[i], "share": round(n / len(idx), 4)})
    offmask = np.zeros(m.shape, bool); offmask[m] = off
    return use, offmask


# ===================================================================== views
def render_view(doc, st, view, out, crop=None, zoom=None, frame=None, target_px=96, bg=None, vs=None, side=640,
                include_guides=False):
    if view in INSPECT_VIEWS:   # imported here because inspection imports this module
        import inspection
        return inspection.look_view(doc, st, view, out, crop, zoom, frame, target_px, bg, vs, side, include_guides)
    if view not in VIEWS: raise BadOp(f"unknown view '{view}'", f"views: {', '.join(VIEWS + INSPECT_VIEWS)}")
    inc = (lambda L: L.export or (include_guides and L.kind in ("guide", "reference")))
    pm = R.composite(st, frame, include=inc)
    bgc = bg or PAPER; stats = {}
    base = R.to_image(pm, bgc)
    if view == "full": img = fit(base, side) if not zoom else base.resize((round(base.width * zoom / st.ppu), round(base.height * zoom / st.ppu)), Image.LANCZOS)
    elif view == "crop":
        if not crop: raise BadOp("crop view needs --crop x,y,w,h (drawing units)")
        x, y, w, h = crop; k = st.ppu
        c = base.crop((int(x * k), int(y * k), int((x + w) * k), int((y + h) * k)))
        img = c.resize((max(1, round(c.width * (zoom or side / max(c.size)))), max(1, round(c.height * (zoom or side / max(c.size))))), Image.NEAREST if (zoom or 2) >= 2 else Image.LANCZOS)
        stats["crop"] = crop
    elif view == "value":
        L = lstar(R.flat_rgb(pm, np.asarray(pen._hex(bgc))))
        q = np.digitize(L, [35, 68]); pal = np.array([[40, 40, 40], [128, 128, 128], [222, 222, 222]], np.uint8)
        grey = Image.fromarray((np.clip(L / 100, 0, 1) * 255).astype(np.uint8)).convert("RGB")
        post = Image.fromarray(pal[q])
        img = grid([label(fit(grey, side // 2), "value"), label(fit(post, side // 2), "3 value groups")], 2)
        stats = value_stats(pm)
    elif view == "silhouette":
        m = subject(pm); sil = Image.fromarray(np.where(m, 25, 235).astype(np.uint8)).convert("RGB")
        iou, small = silhouette_read(pm, target_px)
        ims = [label(fit(sil, side // 2), "silhouette")]
        if small is not None:
            ims.append(label(fit(small.convert("RGB").point(lambda v: 255 - v * 0.9), side // 2), f"at {target_px}px (IoU {iou})"))
        img = grid(ims, 2); stats["read_iou"] = iou; stats["target_px"] = target_px
    elif view == "flip": img = label(fit(base.transpose(Image.FLIP_LEFT_RIGHT), side), "flipped (fresh eyes)")
    elif view == "squint":
        m = subject(pm); ys, xs = np.nonzero(m) if m.any() else (np.array([0, st.H - 1]), np.array([0, st.W - 1]))
        c = base.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        s = target_px / max(c.size); small = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.LANCZOS)
        blur = small.filter(ImageFilter.GaussianBlur(max(0.6, target_px / 90)))
        img = grid([label(fit(small, side // 2), f"game size {target_px}px (x{side // 2 / max(small.size):.1f})"),
                    label(fit(blur, side // 2), "squint")], 2)
        stats["target_px"] = target_px
    elif view == "weights":
        ink_layers = [L for L in st.layers if L.kind == "vector" and L.export and R.visible_on(L, frame)]
        pmi = R.composite(st, frame, include=lambda L: L in ink_layers)
        wf, ws = weight_map(st, pmi, st.color("ink"))
        if wf is None: raise BadOp("no ink lines to measure", "draw strokes on a vector layer first")
        mx = max(ws["p90"] * 1.3, 1e-3); t = np.clip(wf / mx, 0, 1)
        col = np.stack([t, 1 - np.abs(t - 0.5) * 2, 1 - t], -1)
        rgb = np.where((wf > 0)[..., None], col, 0.93)
        img = label(fit(Image.fromarray((rgb * 255).astype(np.uint8)), side), f"line weight: blue thin ... red {mx:.1f}u+")
        stats = ws
    elif view == "palette":
        use, off = palette_usage(st, pm)
        g = np.asarray(base.convert("L").convert("RGB"), np.float32) * 0.6 + 90
        g[off] = [255, 0, 200]
        im = fit(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)), side // 2 + 120)
        sw = Image.new("RGB", (220, im.height), (36, 34, 40)); d = ImageDraw.Draw(sw); f = _font(12)
        for i, u in enumerate(use):
            y = 8 + i * 22
            if y > sw.height - 20: break
            d.rectangle([8, y, 34, y + 16], fill=u["hex"], outline=(0, 0, 0)); d.text((42, y + 1), f"{u['hex']} {u['share'] * 100:.1f}%", fill=(230, 230, 230), font=f)
        img = grid([label(im, "off-palette = magenta"), sw], 2)
        stats = {"used": use, "off_palette_px": int(off.sum())}
    elif view == "focal":
        f, peaks = focal_map(pm, st.ppu)
        heat = np.stack([f, f * 0.4, 1 - f], -1)
        rgb = np.asarray(base, np.float32) / 255 * 0.45 + heat * 0.55
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
        for i, (x, y, s) in enumerate(peaks):
            X, Y = x * st.ppu, y * st.ppu; r = 10 * st.ppu
            d.ellipse([X - r, Y - r, X + r, Y + r], outline=(255, 255, 255), width=3); d.text((X + r, Y - r), str(i + 1), fill=(255, 255, 255), font=_font(16))
        img = label(fit(im, side), "focal pull (1 = strongest)"); stats["peaks"] = [{"x": x, "y": y, "strength": s} for x, y, s in peaks]
    elif view == "diff":
        if vs is None: raise BadOp("diff needs --vs REF (op id, HEAD~1, or a branch)")
        st2 = doc.state(doc.resolve(vs))
        pm2 = R.composite(st2, frame, include=inc)
        a = R.flat_rgb(pm, (1, 1, 1)); b = R.flat_rgb(pm2, (1, 1, 1))
        dd = np.abs(a - b).max(-1); changed = dd > 0.04
        hm = np.asarray(base, np.float32) / 255 * 0.35 + 0.6; hm[changed] = [1, 0.1, 0.3]
        img = grid([label(fit(R.to_image(pm2, bgc), side // 2), f"before ({vs})"), label(fit(base, side // 2), "now"),
                    label(fit(Image.fromarray((np.clip(hm, 0, 1) * 255).astype(np.uint8)), side // 2), "changed")], 3)
        ys, xs = np.nonzero(changed)
        stats = {"changed_px": int(changed.sum()), "changed_bbox": None if not len(xs) else
                 [round(xs.min() / st.ppu, 1), round(ys.min() / st.ppu, 1), round((xs.max() + 1) / st.ppu, 1), round((ys.max() + 1) / st.ppu, 1)]}
    elif view == "onion":
        if not st.timeline: raise BadOp("no timeline", "add {\"op\": \"timeline\", \"frames\": N}")
        n = st.timeline["frames"]; k = frame or 0
        cur = R.composite(st, k); acc = np.asarray(R.to_image(cur, "#ffffff"), np.float32) / 255
        for kk, tint in (((k - 1) % n, (1, 0.25, 0.3)), ((k + 1) % n, (0.3, 0.85, 0.35))):
            g = R.composite(st, kk); a = g[..., 3:4] * 0.45
            acc = acc * (1 - a) + np.asarray(tint) * a
        acc = acc * (1 - cur[..., 3:4] * 0.6) + R.flat_rgb(cur, (1, 1, 1)) * cur[..., 3:4] * 0.6
        img = label(fit(Image.fromarray((np.clip(acc, 0, 1) * 255).astype(np.uint8)), side), f"frame {k}: red = {(k - 1) % n}, green = {(k + 1) % n}")
    elif view == "layers":
        ims = []
        for L in st.layers:
            if L.kind == "group" or not R.visible_on(L, frame): continue
            b = R.layer_buffer(st, L)
            ims.append(label(fit(R.to_image(b, "#cfcfcf" if L.kind != "raster" else bgc), 220), f"{L.name} ({L.kind}{', clip' if L.clip else ''})", 11))
        img = grid(ims or [Image.new("RGB", (64, 64))], 4)
    elif view in ("masses", "rhythm", "weight"):
        import speed as SP
        if view == "masses":   # Speed's black glass: 3 and 5 value groups, connected masses outlined with their area %
            Ls, ms, k = SP.small_L(pm, bgc, 200); panels = []
            for nq in (3, 5):
                q, comps, th = SP.masses(Ls, ms, nq)
                pal = np.linspace(40, 225, nq).astype(np.uint8); im = np.full(Ls.shape + (3,), 235, np.uint8)
                for g_ in range(1, nq + 1): im[q == g_] = pal[g_ - 1]
                pi = Image.fromarray(im).resize((Ls.shape[1] * 3, Ls.shape[0] * 3), Image.NEAREST); dr = ImageDraw.Draw(pi)
                for cc in comps:
                    if cc["share"] >= 0.015: dr.text((cc["at"][0] * 3, cc["at"][1] * 3), f"{cc['share'] * 100:.0f}%", fill=(255, 40, 40), font=_font(12))
                panels.append(label(fit(pi, side // 2), f"{nq} value groups"))
            img = grid(panels, 2); stats = SP.value_masses(pm, bgc)[1]
        elif view == "rhythm":   # major lines, their tangent extensions (green = hands the eye on, red = dead end)
            p_, s_, segs = SP.rhythm(st)
            im = R.to_image(pm, bgc).convert("RGB"); dr = ImageDraw.Draw(im); k = st.ppu
            maj, _ = SP.major_lines(st)
            for _, c in maj: dr.line([tuple(p * k) for p in c], fill=(40, 90, 230), width=3)
            for a_, b_, ok in segs: dr.line([tuple(np.asarray(a_) * k), tuple(np.asarray(b_) * k)], fill=(30, 170, 60) if ok else (220, 50, 50), width=2)
            img = label(fit(im, side), "rhythm: blue = major lines, green = hand-off, red = dead end"); stats = s_
        else:   # weight map: what pulls the eye, with the weight centroid
            Ls, ms, k = SP.small_L(pm, bgc, 200); Lb = float(pen.lab(np.array(pen._hex(bgc)))[0])
            gy, gx = np.gradient(Ls); ed = ndi.uniform_filter(np.hypot(gx, gy), 5); w = (np.abs(Ls - Lb) / 100 + ed / (ed.max() + 1e-6) * 0.5) * ms
            h = (w / (w.max() + 1e-6) * 255).astype(np.uint8); im = Image.fromarray(np.stack([h, h // 3, 255 - h], -1)).resize((Ls.shape[1] * 3, Ls.shape[0] * 3))
            yy, xx = np.mgrid[0:Ls.shape[0], 0:Ls.shape[1]]; cx, cy = float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())
            dr = ImageDraw.Draw(im); dr.ellipse([cx * 3 - 8, cy * 3 - 8, cx * 3 + 8, cy * 3 + 8], outline=(255, 255, 255), width=3)
            dr.line([(im.width / 2, 0), (im.width / 2, im.height)], fill=(255, 255, 255), width=1)
            img = label(fit(im, side), "visual weight (white ring = weight centre)"); stats = {"weight_centre": [round(cx / Ls.shape[1], 3), round(cy / Ls.shape[0], 3)]}
    elif view == "composition":   # thirds / phi grid / golden spiral (4 orientations) / silver: aids to test against, not rules
        import composition as CP
        sch = [x for x in (vs or "thirds,phi,spiral,silver").split(",") if x]
        panels = [label(fit(CP.overlay(base.convert("RGB"), [s_]), side // 2), s_) for s_ in sch]
        img = grid(panels, 2); stats["schemes"] = sch
    elif view == "construction":   # the construction guide layers over a faded drawing, one panel per step + all together
        cl = [L for L in st.layers if L.kind == "guide" and L.name.startswith("construct_")]
        if not cl: raise BadOp("no construction layers", "run construct_head / construct_body first")
        faded = Image.blend(base.convert("RGB"), Image.new("RGB", base.size, (255, 255, 255)), 0.62)
        def over(layers):
            g = R.composite(st, frame, include=lambda L: L in layers)
            im = faded.copy().convert("RGBA"); im.alpha_composite(R.to_image(g)); return im.convert("RGB")
        steps = {}
        for L in cl: steps.setdefault(L.name.rsplit("_", 1)[-1], []).append(L)
        panels = [label(fit(over(v), side // 2), k) for k, v in steps.items()] + [label(fit(over(cl), side // 2), "all")]
        if crop:
            x, y, w, h = crop; k = st.ppu; panels = [label(fit(over(v).crop((int(x * k), int(y * k), int((x + w) * k), int((y + h) * k))), side // 2), kk) for kk, v in list(steps.items()) + [("all", cl)]]
        img = grid(panels, 3); stats["steps"] = list(steps)
    elif view == "turnaround":   # the figure re-posed front / back (mirrored, far limbs nearer) / side, same proportions
        import figure as FG
        figs = getattr(st, "figures", {})
        if not figs: raise BadOp("turnaround needs a figure op")
        spec = dict(next(iter(figs.values()))["spec"]); panels = []
        for title, mod in (("front", {}), ("back", {"facing": -spec.get("facing", 1)}), ("side", {"shoulder_scale": 0.28, "far_shoulder": 0.9, "far_hip": 0.3})):
            sp = dict(spec, **mod); F = FG.pose(sp); J = F["joints"]; hu = F["meta"]["hu"]
            im = Image.new("RGB", (int(st.w * 2), int(st.h * 2)), (238, 232, 220)); d = ImageDraw.Draw(im)
            for nm, a, b in F["meta"]["bones"]:
                far = nm.endswith("_f"); col = (190, 120, 115) if far else (200, 70, 60)
                d.line([tuple(np.asarray(J[a]) * 2), tuple(np.asarray(J[b]) * 2)], fill=col, width=int(hu * 0.45))
            hc = np.asarray(J["head_c"]) * 2; d.ellipse([hc[0] - hu * 0.78, hc[1] - hu, hc[0] + hu * 0.78, hc[1] + hu], outline=(200, 70, 60), width=3)
            if sp.get("ground_y"): d.line([(0, sp["ground_y"] * 2), (st.w * 2, sp["ground_y"] * 2)], fill=(80, 120, 200), width=2)
            panels.append(label(fit(im if title != "back" else im.transpose(Image.FLIP_LEFT_RIGHT), side // 2), title))
        img = grid(panels, 3); stats["note"] = "construction turnaround (2D re-pose: front, back = mirrored facing, side = narrowed shoulders/hips)"
    elif view == "sheet":
        f, peaks = focal_map(pm, st.ppu)
        sub = {}
        for v in ("value", "silhouette", "squint"):
            p = os.path.join(os.path.dirname(out), f"_tmp_{v}.png")
            r = render_view(doc, st, v, p, frame=frame, target_px=target_px, bg=bg, side=side // 2 * 2)
            sub[v] = Image.open(p); os.remove(p); stats[v] = r["stats"]
        row1 = grid([label(fit(base, side // 2), "full"), label(fit(base.transpose(Image.FLIP_LEFT_RIGHT), side // 2), "flipped (fresh eyes)")], 2)
        img = grid([row1, sub["value"], sub["silhouette"], sub["squint"]], 2)
        stats["focal_peaks"] = [{"x": x, "y": y, "strength": s} for x, y, s in peaks]
    R.save_png(img, out)
    return {"view": view, "png": out, "stats": stats}
