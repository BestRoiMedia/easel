"""Raster brush engine for painterly layers (numpy/scipy). Reuses pen/brushes.py's effector model (size/flow x
curve(pressure|tilt|velocity|random)), length-based taper and stabiliser, so a raster brush and a vector pen preset
read the same synthetic hand data from easel gestures.

RASTER PRESET (built-ins in RASTER_PRESETS; any key may be overridden inline: {"brush": "oil", "size": 14}):
  size (units), size_effector, opacity (whole stroke), flow (per dab), flow_effector, hardness 0..1 (0 = airbrush),
  spacing (fraction of size), taper {"in","out","unit"}, stabilize {"amount","by_speed"},
  texture {"density": 0..1, "scale": 1, "stress"|"emphasize": 0..1, "paper": "paper"|"canvas"|"rough"|"fibre",
          "holes": false, "per_stamp": false (true = grain moves with each stamp), "mode": "all"|"edge" (edge-only grain)}
          (grain modulates the paint; holes=true lets the paper tooth break dry media; pressure pushes into the grain), bristles 0..1 (streaks along the stroke), jitter {"size": 0.1, "angle": 0},
  buildup (dabs accumulate like an airbrush; default: one wet stroke, max-combined, no overlap blotches),
  mix 0..1 + pickup 0..1 (oil: colour mixes with what is already on the layer and is dragged along),
  smudge 0..1 (no paint: smears what is there), wet_edge 0..1 + granulate 0..1 (watercolour pooled edge + pigment in
  the paper tooth), erase (true = eraser)
"""
import math, random
import numpy as np
from scipy import ndimage as ndi
from core import pen, BadOp
import render as R

RASTER_PRESETS = {
    "round": {"size": 6, "hardness": 0.85, "flow": 1.0, "spacing": 0.1,
              "size_effector": {"min": 0.25, "pressure": [[0, 0.25], [1, 1]]}, "taper": {"in": 4, "out": 6}},
    "soft": {"size": 24, "hardness": 0.0, "opacity": 0.35, "flow": 0.22, "spacing": 0.08, "buildup": True},
    "oil": {"size": 10, "hardness": 0.75, "flow": 0.9, "mix": 0.45, "pickup": 0.3, "bristles": 0.55, "spacing": 0.08,
            "texture": {"density": 0.3, "scale": 1.0, "stress": 0.6}, "size_effector": {"min": 0.5, "pressure": 0.5}},
    "watercolor": {"size": 16, "hardness": 0.45, "opacity": 0.7, "flow": 0.8, "wet_edge": 0.8, "granulate": 0.3,
                   "texture": {"density": 0.15, "stress": 0.3}, "size_effector": {"min": 0.6, "pressure": 0.6}},
    "dry": {"size": 9, "hardness": 0.9, "flow": 1.0, "bristles": 0.8, "texture": {"density": 0.45, "stress": 0.55, "scale": 1.3, "holes": True},
            "size_effector": {"min": 0.4, "pressure": 0.4}, "taper": {"in": 3, "out": 12}},
    "smudge": {"size": 10, "hardness": 0.35, "smudge": 0.85, "spacing": 0.08},
    "eraser": {"size": 8, "hardness": 0.8, "erase": True},
    "pencil": {"size": 1.8, "hardness": 0.7, "opacity": 0.85, "texture": {"density": 0.4, "scale": 0.7, "stress": 0.7, "holes": True},
               "size_effector": {"min": 0.5, "pressure": 0.5}, "taper": {"in": 2, "out": 3}},
    "chalk": {"size": 7, "hardness": 0.6, "opacity": 0.8, "texture": {"density": 0.5, "scale": 1.6, "stress": 0.45, "paper": "rough", "holes": True}},
}

_PAPER = {}


def paper(H, W, seed=7, kind="paper", scale=1.0):
    """deterministic paper height field 0..1 (rank-normalised), cached"""
    key = (H, W, seed, kind, round(scale, 2))
    if key in _PAPER: return _PAPER[key]
    rng = np.random.default_rng(seed)
    n1 = ndi.gaussian_filter(rng.standard_normal((H, W)), 0.7 * scale)
    n2 = ndi.gaussian_filter(rng.standard_normal((H, W)), 2.6 * scale)
    f = n1 / (n1.std() + 1e-9) * 0.65 + n2 / (n2.std() + 1e-9) * 0.35
    if kind == "canvas":
        y, x = np.mgrid[0:H, 0:W]; p = 3.2 * scale
        f = f * 0.45 + (np.sin(x / p * math.pi) * np.sin(y / p * math.pi)) * 1.2
    elif kind == "rough":
        n3 = ndi.gaussian_filter(rng.standard_normal((H, W)), 6 * scale); f = f * 0.6 + n3 / (n3.std() + 1e-9) * 0.6
    elif kind == "fibre":
        n4 = ndi.gaussian_filter(rng.standard_normal((H, W)), (0.6 * scale, 5 * scale)); f = f * 0.5 + n4 / (n4.std() + 1e-9) * 0.7
    r = np.argsort(np.argsort(f.ravel())).reshape(H, W) / float(H * W - 1)
    _PAPER[key] = r.astype(np.float32)
    return _PAPER[key]


def preset(spec):
    if isinstance(spec, str):
        if spec not in RASTER_PRESETS: raise BadOp(f"no raster brush '{spec}'", f"built-ins: {', '.join(RASTER_PRESETS)}")
        return dict(RASTER_PRESETS[spec])
    if isinstance(spec, dict):
        base = dict(RASTER_PRESETS.get(spec.get("base", spec.get("brush", "round")), RASTER_PRESETS["round"]))
        base.update({k: v for k, v in spec.items() if k not in ("base", "brush")}); return base
    raise BadOp(f"bad raster brush {spec!r}", "a built-in name or {\"base\": name, ...overrides}")


def _sample(px, x0, x1, y0, y1, wmask):
    patch = px[y0:y1, x0:x1]; a = patch[..., 3] * wmask; s = a.sum()
    if s < 1e-4: return None, 0.0
    rgb = (patch[..., :3] * wmask[..., None]).sum((0, 1)) / s     # premult sum / alpha sum = straight mean
    return np.clip(rgb, 0, 1), float(s / (wmask.sum() + 1e-6))


def paint(st, L, stroke, pre, color_hex, seed=0, size=None, opacity=None):
    """paint one gesture stroke (points/pressure/tilt in drawing units) onto raster layer L. Returns stats."""
    import brushes, media
    if media.is_media(pre): return media.paint(st, L, stroke, pre, color_hex, seed, size, opacity)   # natural-media engine
    pre = preset(pre); H, W = st.H, st.W; k = st.ppu
    if L.px is None: L.px = np.zeros((H, W, 4), np.float32)
    S = float(size if size is not None else pre.get("size", 6))
    pts = stroke["points"]
    P, t, inp = brushes.prepare(pts, stroke.get("pressure"), stroke.get("tilt"), max(0.25, S * pre.get("spacing", 0.1)))
    if len(P) < 2: P = np.vstack([P, P]); t = np.array([0.0, 1.0]); inp = {kk: np.repeat(v[:1], 2) for kk, v in inp.items()}
    rnd = random.Random(seed)
    stb = pre.get("stabilize") or {}
    P = brushes.stabilize(P, stb.get("amount", 0.0), stb.get("by_speed", 0.0), inp["velocity"])
    Ltot = float(np.hypot(*np.diff(P, axis=0).T).sum())
    w = S * brushes.effector(pre.get("size_effector"), inp, rnd)
    flow = pre.get("flow", 1.0) * brushes.effector(pre.get("flow_effector"), inp, rnd)
    tp = pre.get("taper")
    if tp: w = w * brushes.taper_mult(t, Ltot, tp, float(np.mean(inp["velocity"])))
    jit = pre.get("jitter") or {}
    col = np.asarray(pen._hex(color_hex), np.float32)
    hard = float(pre.get("hardness", 0.8)); tex = pre.get("texture") or {}
    T = paper(H, W, st.seed + 7, tex.get("paper", "paper"), tex.get("scale", 1.0)) if (tex.get("density", 0) > 0 or pre.get("granulate")) else None
    bristle = pre.get("bristles", 0.0); brs = np.array([rnd.random() for _ in range(64)]) if bristle else None
    if brs is not None: brs = ndi.gaussian_filter1d(brs, 0.8); brs = (brs - brs.min()) / (np.ptp(brs) + 1e-6)
    seq = pre.get("buildup") or pre.get("mix") or pre.get("smudge")
    acc = np.zeros((H, W), np.float32) if not seq else None
    erase = bool(pre.get("erase")); old_alpha = L.px[..., 3].copy() if L.lock_alpha else None
    carried = None; carried_a = 1.0
    d = np.gradient(P, axis=0); ang = np.arctan2(d[:, 1], d[:, 0])
    n_dabs = 0
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); s = 0.0
    while s <= cum[-1] + 1e-9:
        i = min(int(np.searchsorted(cum, s)), len(P) - 1)
        wi = max(0.05, float(w[i]) * (1 + jit.get("size", 0) * rnd.uniform(-1, 1)))
        r = wi * k / 2; cx, cy = P[i, 0] * k, P[i, 1] * k
        x0, x1 = max(0, int(cx - r - 2)), min(W, int(cx + r + 3)); y0, y1 = max(0, int(cy - r - 2)), min(H, int(cy + r + 3))
        s += max(0.15, pre.get("spacing", 0.1) * wi)
        if x1 <= x0 or y1 <= y0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
        dd = np.hypot(dx, dy) / max(r, 0.5)
        a = (1 - pen.smoothstep(hard, 1.0, dd)) if hard > 0.02 else np.clip(1 - dd * dd, 0, 1) ** 2
        if r < 1.2: a = np.clip(1.2 - dd, 0, 1)   # tiny dabs: keep coverage (anti-aliased point)
        if brs is not None:
            q = (-dx * math.sin(ang[i]) + dy * math.cos(ang[i])) / max(r, 0.5)
            idx = np.clip(((q + 1) / 2 * 63).astype(int), 0, 63)
            a = a * (1 - bristle * 0.75 * (1 - brs[idx]))
        if T is not None and tex.get("density", 0) > 0:
            dn = tex["density"] * (1 - tex.get("stress", tex.get("emphasize", 0.5)) * float(inp["pressure"][min(i, len(inp["pressure"]) - 1)]))
            if tex.get("per_stamp"):   # grain moves WITH the stamp (bristle marks) instead of staying on the paper
                oy, ox = (n_dabs * 37) % max(1, H - (y1 - y0)), (n_dabs * 61) % max(1, W - (x1 - x0))
                Tp = T[oy:oy + (y1 - y0), ox:ox + (x1 - x0)]
            else: Tp = T[y0:y1, x0:x1]                                # canvas-fixed paper (default)
            if tex.get("mode") == "edge": dn = dn * pen.smoothstep(0.45, 1.0, dd)   # grain only near the dab edge
            if tex.get("holes"):   # dry media: the paper tooth breaks the stroke (pressure pushes paint into the grain)
                a = a * (1 - (1 - pen.smoothstep(dn - 0.1, dn + 0.1, Tp)) * (np.ones_like(dd) if np.isscalar(dn) else (dn > 0)))
            else:                  # wet/soft media: the grain modulates the paint, never punches white specks
                a = a * (1 - dn * (1 - Tp) ** 1.6)
        a = a * float(flow[i])
        n_dabs += 1
        if acc is not None:
            np.maximum(acc[y0:y1, x0:x1], a, out=acc[y0:y1, x0:x1]); continue
        # sequential dabs: airbrush build-up, oil colour mixing, smudge
        patch = L.px[y0:y1, x0:x1]
        if pre.get("smudge"):
            smp, sa = _sample(L.px, x0, x1, y0, y1, a)
            if carried is None:
                carried, carried_a = (smp, sa) if smp is not None else (None, 0.0)
                continue
            src_a = a[..., None] * pre["smudge"] * carried_a
            L.px[y0:y1, x0:x1] = np.concatenate([carried * src_a, src_a], -1) + patch * (1 - src_a)
            if smp is not None:
                m = 1 - pre["smudge"]; carried = carried * (1 - m) + smp * m; carried_a = carried_a * (1 - m) + sa * m
            continue
        c = col
        if pre.get("mix"):
            smp, sa = _sample(L.px, x0, x1, y0, y1, a)
            if carried is None: carried = col.copy()
            if smp is not None: carried = carried * (1 - pre.get("pickup", 0.3) * sa) + smp * pre.get("pickup", 0.3) * sa
            c = col * (1 - pre["mix"]) + carried * pre["mix"]
        src_a = (a * (opacity if opacity is not None else pre.get("opacity", 1.0)))[..., None]
        if erase: L.px[y0:y1, x0:x1] = patch * (1 - src_a)
        else: L.px[y0:y1, x0:x1] = np.concatenate([c * src_a, src_a], -1) + patch * (1 - src_a)
    if acc is not None:
        op = opacity if opacity is not None else pre.get("opacity", 1.0)
        alpha = acc; rgb = np.broadcast_to(col, (H, W, 3)).copy()
        if pre.get("wet_edge"):   # pooled edge: pigment collects where the wet area ends
            wet = pen.smoothstep(0.08, 0.3, acc); sig = max(1.0, S * k * 0.12)
            ring = np.clip(wet - ndi.gaussian_filter(wet, sig), 0, 1); ring = ring / (ring.max() + 1e-6)
            alpha = wet * (0.45 + 0.2 * acc) + ring * pre["wet_edge"] * 0.75
            rgb = rgb * (1 - 0.4 * ring[..., None])
        if pre.get("granulate"):
            G = paper(H, W, st.seed + 11, "paper", 2.2)
            alpha = alpha * (1 - pre["granulate"] * (1 - G) ** 2)
        alpha = np.clip(alpha, 0, 1) * op
        src = np.concatenate([rgb * alpha[..., None], alpha[..., None]], -1).astype(np.float32)
        L.px = R.blend_over(L.px, src, "erase" if erase else "normal")
    if old_alpha is not None:
        s_ = R.to_straight(L.px); L.px = np.concatenate([s_[..., :3] * old_alpha[..., None], old_alpha[..., None]], -1)
    L.px = L.px.astype(np.float32); L.touch()
    return {"dabs": n_dabs, "length": round(Ltot, 1)}
