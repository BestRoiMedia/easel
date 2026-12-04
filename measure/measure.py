#!/usr/bin/env python3
"""measure: a ruler for reference drawings (AI-facing; one JSON verdict on stdout, exit 0 PASS/WARN, 1 FAIL, 2 bad input).

Extract EXACT proportions and angles from reference drawings (how-to-draw book pages, our own easel drawings) instead of
eyeballing them. Only numbers are stored (marks JSON = landmark coordinates + source path/sha256); overlays are small
PNGs for Claude to Read and belong in scratch. A PNG overlay of a source from OUTSIDE _tools is refused inside _tools
(REPO_COPY): never copy, trace or store book illustrations in the repo.

Run with <TOOLS_DIR>/.venv/bin/python.
  measure.py grid IMG [--page N] [--crop x,y,w,h] [--step PX] [--zoom x,y,w,h[:S]]... --out PNG
  measure.py lines IMG [--crop ...] [--ref-box x,y,w,h|ink] [--min-len PX] [--orient h|v|d|all] [--hough] --out PNG
  measure.py mark IMG --points '{"crown":[x,y],...}'|@pts.json [--schema head|body|hand|custom] [--snap N]
                 [--snap-mode ink|edge|corner|end|line|top|bottom|left|right] [--style S] --out M.json [--overlay PNG]
  measure.py ratios M.json [--ref head_height|body_height|hand_length|custom:a,b] [--axis a,b|none] [--measure SPEC.json]
  measure.py aggregate M1.json M2.json ... [--by style] [--out DIR] [--template-out T.json] [--vs phi,silver] [--measure JSON]
  measure.py auto IMG [--model heuristic|vitpose] [--schema head|body] [--download] [--overlay PNG]
  measure.py compare M.json --template T.json [--tol 0.04] [--align robust|similarity|axis]
  measure.py doctor | selftest

Coordinates are always SOURCE pixels of the full image (or of the rendered PDF page at --dpi), x right, y down, even
when --crop is used. `_l`/`_r` point names mean IMAGE left/right. Angles: degrees, 0 = horizontal, + = rising to the
right (counter-clockwise on screen). Ratios are tilt-corrected: points are rotated into the schema axis frame
(head: crown->chin) and divided by the reference length (head_height = crown-chin distance).
Python API: load_marks, compute_ratios, compare_marks, normalised_points, compare (easel `check --construction` hook).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from schemas import REFS, SCHEMAS  # noqa: E402

SCRATCH = Path(os.environ.get("MEASURE_SCRATCH", Path(tempfile.gettempdir()) / "measure"))
VITPOSE_ID = "usyd-community/vitpose-base-simple"


# ============================================================================ contract helpers
class BadInput(Exception):
    def __init__(self, detail, fix, code="BAD_INPUT", where="argv"):
        super().__init__(detail); self.p = {"code": code, "where": where, "detail": detail, "fix": fix}


def verdict(problems, **kw):
    sev = [p.get("severity", "FAIL") for p in problems]
    res = "FAIL" if "FAIL" in sev else ("WARN" if sev else "PASS")
    out = {"result": res, "problems": problems}
    out.update(kw); out.setdefault("next_actions", [])
    return out


def emit(obj, code=None):
    print(json.dumps(obj, indent=1, default=_jsonable))
    if code is None:
        code = {"PASS": 0, "WARN": 0, "FAIL": 1}.get(obj.get("result"), 2)
    sys.exit(code)


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def r3(v):
    return None if v is None else round(float(v), 4)


def parse_box(s, what="--crop"):
    try:
        v = [float(t) for t in s.split(",")]
        assert len(v) == 4 and v[2] > 0 and v[3] > 0
        return v
    except Exception:
        raise BadInput(f"{what} '{s}' is not x,y,w,h with w,h > 0", f"pass {what} like 120,40,300,260 (source pixels)")


def parse_json_arg(s, what):
    try:
        if s.startswith("@"):
            return json.loads(Path(s[1:]).read_text())
        return json.loads(s)
    except Exception as e:
        raise BadInput(f"{what} is not valid JSON ({e})", f"pass {what} as inline JSON or @file.json")


# ============================================================================ images
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_image(path, page=None, dpi=150):
    """-> (rgb uint8 HxWx3, info). PDFs are rendered (pdftoppm) into scratch; coordinates = rendered page pixels."""
    p = Path(path)
    if not p.exists():
        raise BadInput(f"image not found: {path}", "check the path (absolute paths are safest)")
    info = {"path": str(p.resolve()), "sha256": sha256(p), "page": page, "dpi": None}
    src = p
    if p.suffix.lower() == ".pdf":
        if page is None:
            raise BadInput("PDF source needs --page N", "add --page N (1-based PDF page index)")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        stem = SCRATCH / f"pdf_{info['sha256'][:12]}_p{page}_{dpi}"
        out = Path(str(stem) + ".png")
        if not out.exists():
            r = subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-png", "-singlefile",
                                str(p), str(stem)], capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                raise BadInput(f"pdftoppm failed for page {page}: {r.stderr.strip()[:200]}", "check --page is within the PDF")
        src = out; info["dpi"] = dpi; info["rendered"] = str(out)
    try:
        im = Image.open(src)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
        rgb = np.asarray(im.convert("RGB"))
    except Exception as e:
        raise BadInput(f"cannot read image {src}: {e}", "pass a PNG/JPG/WebP or a PDF with --page")
    info["size"] = [int(rgb.shape[1]), int(rgb.shape[0])]
    return rgb, info


def lum(rgb):
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def ink_mask(rgb, thresh=None):
    """ink = pixels within 45 levels of the darkest 2% (line art is the darkest thing on a drawing)."""
    L = lum(rgb)
    if thresh is None:
        lo = float(np.percentile(L, 2)); med = float(np.median(L))
        thresh = min(lo + 45.0, (lo + med) / 2.0)
    return L < thresh, float(thresh)


def clip_box(box, W, H):
    x, y, w, h = box
    x0, y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
    x1, y1 = min(W, int(math.ceil(x + w))), min(H, int(math.ceil(y + h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise BadInput(f"box {box} is outside the {W}x{H} image", "pick a crop inside the image (source pixels)")
    return x0, y0, x1 - x0, y1 - y0


def guard_out(out, info):
    """overlays show the source picture: never write one of an outside source into the _tools repo."""
    o = Path(out).resolve()
    src = Path(info["path"]).resolve()
    if REPO in o.parents and REPO not in src.parents:
        raise BadInput(f"{o} is inside _tools but the source ({src.name}) is not ours: overlays copy the illustration",
                       "write overlays to scratch (default $TMPDIR/measure) and keep only marks JSON in the repo",
                       code="REPO_COPY", where=str(o))
    o.parent.mkdir(parents=True, exist_ok=True)
    return o


def default_out(info, suffix):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return str(SCRATCH / f"{Path(info['path']).stem}_{suffix}.png")


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ============================================================================ grid renderer (shared by every overlay)
NICE = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000]


class Canvas:
    """crop of the source scaled up with rulers; to_out() maps source px -> overlay px."""

    def __init__(self, rgb, box, scale=None, target=1400, step=None, grid=True, dim=0.0):
        H, W = rgb.shape[:2]
        x, y, w, h = clip_box(box, W, H)
        self.x0, self.y0, self.w, self.h = x, y, w, h
        if scale is None:
            scale = target / max(w, h)
            scale = float(min(16, max(1, round(scale))) if scale >= 1 else scale)
        self.s = scale
        if step is None:
            step = next((n for n in NICE if n * scale >= 14), NICE[-1])
        self.step = step; self.major = step * (5 if step not in (25, 250) else 4)
        self.ml, self.mt, self.mr, self.mb = 58, 30, 58, 30
        crop = Image.fromarray(rgb[y:y + h, x:x + w])
        ow, oh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        crop = crop.resize((ow, oh), Image.NEAREST if scale >= 2 else Image.LANCZOS)
        if dim:
            crop = Image.blend(crop, Image.new("RGB", crop.size, (255, 255, 255)), dim)
        self.img = Image.new("RGBA", (ow + self.ml + self.mr, oh + self.mt + self.mb), (250, 250, 250, 255))
        self.img.paste(crop, (self.ml, self.mt))
        self.ow, self.oh = ow, oh
        self.ov = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.ov)
        if grid:
            self._grid()

    def to_out(self, px, py):
        return (self.ml + (px - self.x0) * self.s, self.mt + (py - self.y0) * self.s)

    def mapping(self):
        return {"out_x": f"{self.ml} + (src_x - {self.x0}) * {self.s:g}", "out_y": f"{self.mt} + (src_y - {self.y0}) * {self.s:g}",
                "src_x": f"{self.x0} + (out_x - {self.ml}) / {self.s:g}", "src_y": f"{self.y0} + (out_y - {self.mt}) / {self.s:g}",
                "scale": self.s, "minor_step_px": self.step, "major_step_px": self.major}

    def _grid(self):
        f = font(11); d = self.d
        x_end, y_end = self.x0 + self.w, self.y0 + self.h
        for axis in ("x", "y"):
            lo, hi = (self.x0, x_end) if axis == "x" else (self.y0, y_end)
            v = math.ceil(lo / self.step) * self.step
            while v <= hi:
                major = v % self.major == 0
                if axis == "x":
                    ox, _ = self.to_out(v, 0)
                    d.line([(ox, self.mt), (ox, self.mt + self.oh)], fill=(255, 0, 140, 120) if major else (0, 150, 255, 55), width=1)
                    for yy, t in ((self.mt, -1), (self.mt + self.oh, 1)):
                        d.line([(ox, yy), (ox, yy + t * (9 if major else 4))], fill=(30, 30, 30, 255))
                    if major:
                        d.text((ox, 2), str(int(v)), fill=(20, 20, 20, 255), font=f, anchor="ma")
                        d.text((ox, self.mt + self.oh + 12), str(int(v)), fill=(20, 20, 20, 255), font=f, anchor="ma")
                else:
                    _, oy = self.to_out(0, v)
                    d.line([(self.ml, oy), (self.ml + self.ow, oy)], fill=(255, 0, 140, 120) if major else (0, 150, 255, 55), width=1)
                    for xx, t in ((self.ml, -1), (self.ml + self.ow, 1)):
                        d.line([(xx, oy), (xx + t * (9 if major else 4), oy)], fill=(30, 30, 30, 255))
                    if major:
                        d.text((self.ml - 12, oy), str(int(v)), fill=(20, 20, 20, 255), font=f, anchor="rm")
                        d.text((self.ml + self.ow + 12, oy), str(int(v)), fill=(20, 20, 20, 255), font=f, anchor="lm")
                v += self.step

    def label(self, xy, text, col=(220, 0, 60, 255), size=13):
        f = font(size); x, y = xy
        placed = self.__dict__.setdefault("_labels", [])
        ty = y - 6
        for _ in range(8):   # step down past labels already placed so names never overprint
            bb = self.d.textbbox((x + 6, ty), text, font=f, anchor="lb")
            if not any(bb[0] < q[2] and q[0] < bb[2] and bb[1] < q[3] and q[1] < bb[3] for q in placed):
                break
            ty += bb[3] - bb[1] + 3
        placed.append(bb)
        if ty != y - 6:
            self.d.line([(x, y), (x + 6, ty - 4)], fill=col[:3] + (140,), width=1)
        self.d.rectangle([bb[0] - 2, bb[1] - 1, bb[2] + 2, bb[3] + 1], fill=(255, 255, 255, 200))
        self.d.text((x + 6, ty), text, fill=col, font=f, anchor="lb")

    def save(self, out):
        Image.alpha_composite(self.img, self.ov).convert("RGB").save(out)
        return str(out)


def cmd_grid(a):
    rgb, info = load_image(a.img, a.page, a.dpi)
    H, W = rgb.shape[:2]
    box = parse_box(a.crop) if a.crop else [0, 0, W, H]
    out = guard_out(a.out or default_out(info, "grid"), info)
    cv = Canvas(rgb, box, scale=a.scale, step=a.step)
    res = {"out": cv.save(out), "mapping": cv.mapping(), "source": info, "crop": [cv.x0, cv.y0, cv.w, cv.h], "zooms": []}
    for i, z in enumerate(a.zoom or []):
        zs, _, sc = z.partition(":")
        zb = parse_box(zs, "--zoom")
        zout = guard_out(str(Path(out).with_name(Path(out).stem + f"_zoom{i + 1}.png")), info)
        zc = Canvas(rgb, zb, scale=float(sc) if sc else 4.0, step=a.zoom_step)
        res["zooms"].append({"out": zc.save(zout), "box": [zc.x0, zc.y0, zc.w, zc.h], "mapping": zc.mapping()})
    nxt = [f"Read {res['out']}"] + [f"Read {z['out']}" for z in res["zooms"]]
    if not a.zoom:
        nxt.append(f"zoom on a detail: measure.py grid {a.img} --zoom x,y,w,h:4 --out {out}")
    emit(verdict([], next_actions=nxt, **res))


# ============================================================================ lines
def _seg_geom(s):
    x1, y1, x2, y2 = s
    d = np.array([x2 - x1, y2 - y1], float); L = float(np.hypot(*d))
    u = d / (L + 1e-12)
    if u[0] < 0 or (abs(u[0]) < 1e-9 and u[1] < 0):
        u = -u
    return u, L


def _fit(points, weights):
    P = np.asarray(points, float); w = np.asarray(weights, float)
    c = (P * w[:, None]).sum(0) / w.sum()
    C = ((P - c) * w[:, None]).T @ (P - c)
    ev, evec = np.linalg.eigh(C)
    u = evec[:, -1]
    if u[0] < 0 or (abs(u[0]) < 1e-9 and u[1] < 0):
        u = -u
    t = (P - c) @ u
    return c, u, float(t.min()), float(t.max())


def merge_segments(segs, ang_tol=2.0, dist_tol=8.0, gap_tol=12.0):
    """greedy collinear merge: the two LSD edges of an inked stroke and broken dashes become one centre line."""
    items = []
    for s in segs:
        u, L = _seg_geom(s)
        if L < 1:
            continue
        items.append({"pts": [s[:2], s[2:]], "w": [L, L], "L": L})
    items.sort(key=lambda it: -it["L"])
    changed = True
    while changed:
        changed = False
        out = []
        for it in items:
            P = np.asarray(it["pts"], float)
            hit = None
            for cl in out:
                c, u = cl["c"], cl["u"]
                c2, u2, _, _ = _fit(P, it["w"])
                dang = math.degrees(math.acos(min(1.0, abs(float(u @ u2)))))
                if dang > ang_tol:
                    continue
                n = np.array([-u[1], u[0]])
                if np.abs((P - c) @ n).max() > dist_tol:
                    continue
                t = (P - c) @ u
                if t.min() > cl["t1"] + gap_tol or t.max() < cl["t0"] - gap_tol:
                    continue
                hit = cl; break
            if hit is None:
                c, u, t0, t1 = _fit(P, it["w"])
                out.append({"pts": list(map(tuple, P)), "w": list(it["w"]), "c": c, "u": u, "t0": t0, "t1": t1, "n": it.get("n", 1)})
            else:
                hit["pts"] += list(map(tuple, P)); hit["w"] += list(it["w"]); hit["n"] += it.get("n", 1)
                hit["c"], hit["u"], hit["t0"], hit["t1"] = _fit(hit["pts"], hit["w"])
                changed = True
        items = [{"pts": cl["pts"], "w": cl["w"], "L": cl["t1"] - cl["t0"], "n": cl["n"]} for cl in out]
        items.sort(key=lambda it: -it["L"])
    res = []
    for it in items:
        c, u, t0, t1 = _fit(it["pts"], it["w"])
        n = np.array([-u[1], u[0]]); off = (np.asarray(it["pts"], float) - c) @ n
        res.append({"p1": c + u * t0, "p2": c + u * t1, "length": t1 - t0, "width": float(off.max() - off.min()),
                    "parts": it.get("n", 1)})
    return res


def screen_angle(p1, p2):
    a = math.degrees(math.atan2(-(p2[1] - p1[1]), p2[0] - p1[0]))
    while a <= -90:
        a += 180
    while a > 90:
        a -= 180
    return a


def detect_lines(rgb, box, min_len=None, hough=False, merge_dist=8.0, ang_tol=2.0, gap=12.0):
    import cv2
    x0, y0, w, h = clip_box(box, rgb.shape[1], rgb.shape[0])
    g = lum(rgb[y0:y0 + h, x0:x0 + w]).astype(np.uint8)
    if min_len is None:
        min_len = max(15.0, 0.04 * math.hypot(w, h))
    if hough:
        e = cv2.Canny(g, 50, 150)
        hl = cv2.HoughLinesP(e, 1, np.pi / 720, threshold=max(15, int(min_len / 2)), minLineLength=min_len / 2, maxLineGap=4)
        segs = [] if hl is None else hl.reshape(-1, 4).astype(float)
    else:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        segs = lsd.detect(g)[0]
        segs = [] if segs is None else segs.reshape(-1, 4).astype(float)
    segs = [s for s in segs if math.hypot(s[2] - s[0], s[3] - s[1]) >= 3]
    lines = merge_segments(segs, ang_tol=ang_tol, dist_tol=merge_dist, gap_tol=gap)
    out = []
    for ln in lines:
        if ln["length"] < min_len:
            continue
        p1 = ln["p1"] + [x0, y0]; p2 = ln["p2"] + [x0, y0]
        if (p2[0], p2[1]) < (p1[0], p1[1]) and abs(p2[0] - p1[0]) > 1e-6:
            p1, p2 = p2, p1
        ang = screen_angle(p1, p2)
        orient = "h" if abs(ang) <= 5 else ("v" if abs(ang) >= 85 else "d")
        out.append({"p1": p1, "p2": p2, "length": ln["length"], "angle_deg": ang, "orient": orient,
                    "edge_spread_px": ln["width"], "parts": ln["parts"]})
    out.sort(key=lambda d: -d["length"])
    return out, (x0, y0, w, h), min_len


def intersect(l1, l2):
    p, r = np.asarray(l1["p1"], float), np.asarray(l1["p2"], float) - np.asarray(l1["p1"], float)
    q, s = np.asarray(l2["p1"], float), np.asarray(l2["p2"], float) - np.asarray(l2["p1"], float)
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den
    return p + t * r


def cmd_lines(a):
    rgb, info = load_image(a.img, a.page, a.dpi)
    H, W = rgb.shape[:2]
    box = parse_box(a.crop) if a.crop else [0, 0, W, H]
    lines, cb, min_len = detect_lines(rgb, box, a.min_len, a.hough, a.merge_dist, a.ang_tol, a.gap)
    if a.orient != "all":
        lines = [l for l in lines if l["orient"] == a.orient]
    lines = lines[:a.top]
    if a.ref_box == "ink":
        m, _ = ink_mask(rgb[cb[1]:cb[1] + cb[3], cb[0]:cb[0] + cb[2]])
        ys, xs = np.nonzero(m)
        ref = [cb[0] + xs.min(), cb[1] + ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1] if len(xs) else list(cb)
    elif a.ref_box:
        ref = parse_box(a.ref_box, "--ref-box")
    else:
        ref = list(cb)
    rx, ry, rw, rh = [float(v) for v in ref]
    nrm = lambda p: [r3((p[0] - rx) / rw), r3((p[1] - ry) / rh)]
    rows = []
    for i, l in enumerate(lines):
        mid = (np.asarray(l["p1"]) + l["p2"]) / 2
        row = {"id": i, "p1": [r3(v) for v in l["p1"]], "p2": [r3(v) for v in l["p2"]], "length": r3(l["length"]),
               "angle_deg": r3(l["angle_deg"]), "orient": l["orient"], "p1_norm": nrm(l["p1"]), "p2_norm": nrm(l["p2"]),
               "mid_norm": nrm(mid), "edge_spread_px": r3(l["edge_spread_px"]), "lsd_parts": l["parts"]}
        if l["orient"] == "h":
            row["y_norm"] = r3((mid[1] - ry) / rh)
        if l["orient"] == "v":
            row["x_norm"] = r3((mid[0] - rx) / rw)
        rows.append(row)
    inter = []
    if a.intersections:
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                da = abs(lines[i]["angle_deg"] - lines[j]["angle_deg"]); da = min(da, 180 - da)
                if da < 15:
                    continue
                p = intersect(lines[i], lines[j])
                if p is not None and rx - 0.05 * rw <= p[0] <= rx + 1.05 * rw and ry - 0.05 * rh <= p[1] <= ry + 1.05 * rh:
                    inter.append({"lines": [i, j], "xy": [r3(p[0]), r3(p[1])], "norm": nrm(p), "angle_between": r3(da)})
    out = guard_out(a.out or default_out(info, "lines"), info)
    cv = Canvas(rgb, cb, dim=0.35)
    cols = [(230, 0, 60), (0, 140, 255), (0, 170, 60), (240, 130, 0), (160, 0, 220), (0, 170, 170)]
    for i, l in enumerate(lines):
        c = cols[i % len(cols)] + (230,)
        cv.d.line([cv.to_out(*l["p1"]), cv.to_out(*l["p2"])], fill=c, width=2)
        mid = cv.to_out(*((np.asarray(l["p1"]) + l["p2"]) / 2))
        cv.label(mid, f"{i}: {l['angle_deg']:.1f}°", col=c)
    rxo, ryo = cv.to_out(rx, ry); rxo2, ryo2 = cv.to_out(rx + rw, ry + rh)
    cv.d.rectangle([rxo, ryo, rxo2, ryo2], outline=(0, 0, 0, 160), width=1)
    for it in inter:
        o = cv.to_out(*it["xy"]); cv.d.ellipse([o[0] - 4, o[1] - 4, o[0] + 4, o[1] + 4], outline=(0, 0, 0, 255), width=2)
    probs = []
    if not rows:
        probs.append({"code": "NO_LINES", "where": f"crop {list(cb)}", "severity": "WARN",
                      "detail": f"no straight line >= {min_len:.0f} px found",
                      "fix": "lower --min-len, try --hough, or crop tighter around the guide lines"})
    emit(verdict(probs, out=cv.save(out), source=info, crop=list(cb), ref_box=[rx, ry, rw, rh], min_len=r3(min_len),
                 lines=rows, intersections=inter, mapping=cv.mapping(),
                 conventions="angle_deg: 0 = horizontal, + = rising to the right; *_norm = (p - ref_box.xy) / ref_box.wh",
                 next_actions=[f"Read {out}"]))


# ============================================================================ point expressions
def resolve(expr, pts):
    """'name' | 'mid:a,b' | 'avg:a,b,...' | alternatives 'x|y' -> np.array or None (missing)."""
    for alt in str(expr).split("|"):
        alt = alt.strip()
        if alt.startswith("mid:"):
            names = alt[4:].split(",")
            if all(n in pts for n in names):
                return np.mean([pts[n] for n in names], axis=0)
        elif alt.startswith("avg:"):
            got = [pts[n] for n in alt[4:].split(",") if n in pts]
            if got:
                return np.mean(got, axis=0)
        elif alt in pts:
            return np.asarray(pts[alt], float)
    return None


def expr_names(expr):
    out = []
    for alt in str(expr).split("|"):
        alt = alt.split(":", 1)[-1]
        out += [n for n in alt.split(",") if n]
    return out


# ============================================================================ snapping
def snap_point(rgb, xy, radius, mode, ink=None, cache=None):
    """refine xy within radius px; returns (new_xy, info). Never moves farther than radius."""
    import cv2
    H, W = rgb.shape[:2]
    x, y = float(xy[0]), float(xy[1])
    R = int(math.ceil(radius)); pad = R + 9
    x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
    x1, y1 = min(W, int(x) + pad + 1), min(H, int(y) + pad + 1)
    if ink is None:
        ink, _ = ink_mask(rgb)
    win = ink[y0:y1, x0:x1]
    g = lum(rgb[y0:y1, x0:x1])
    cand = None
    if mode == "ink":
        from skimage.morphology import skeletonize
        sk = skeletonize(win)
        ys, xs = np.nonzero(sk)
        cand = np.stack([xs + x0, ys + y0], 1).astype(float) if len(xs) else None
    elif mode == "end":
        from scipy.ndimage import convolve
        from skimage.morphology import skeletonize
        sk = skeletonize(win).astype(np.uint8)
        nb = convolve(sk, np.ones((3, 3), np.uint8), mode="constant") - sk
        ys, xs = np.nonzero(sk & ((nb == 1) | (nb >= 3)))
        cand = np.stack([xs + x0, ys + y0], 1).astype(float) if len(xs) else None
    elif mode == "edge":
        e = cv2.Canny(g.astype(np.uint8), 40, 120)
        ys, xs = np.nonzero(e)
        cand = np.stack([xs + x0, ys + y0], 1).astype(float) if len(xs) else None
    elif mode == "corner":
        # line-art corner: the skeleton pixel whose neighbours at distance k all lie on ONE side (|mean direction|
        # ~1 at a sharp turn or a stroke end, ~0 along a straight or gently curved line); sub-pixel = mean of the peak
        from skimage.morphology import skeletonize
        k = 5.0
        sk = skeletonize(win); ys, xs = np.nonzero(sk)
        if len(xs):
            P = np.stack([xs + x0, ys + y0], 1).astype(float)
            near = np.hypot(P[:, 0] - x, P[:, 1] - y) <= radius
            sc = np.zeros(len(P))
            for i in np.nonzero(near)[0]:
                d = P - P[i]; r = np.hypot(d[:, 0], d[:, 1])
                ring = (r > k - 0.75) & (r < k + 0.75)
                if ring.sum() >= 1:
                    u = d[ring] / r[ring][:, None]
                    sc[i] = np.linalg.norm(u.mean(0))
            if sc.max() > 0.5:
                top = np.nonzero(sc >= sc.max() - 0.05)[0]
                best = top[np.argmin(np.hypot(P[top, 0] - x, P[top, 1] - y))]
                grp = top[np.hypot(P[top, 0] - P[best, 0], P[top, 1] - P[best, 1]) <= 2.0]
                cand = P[grp].mean(0, keepdims=True)
    elif mode == "line":
        lines, _, _ = detect_lines(rgb, [x - 3 * R, y - 3 * R, 6 * R + 1, 6 * R + 1], min_len=max(6, R))
        pts = []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                da = abs(lines[i]["angle_deg"] - lines[j]["angle_deg"]); da = min(da, 180 - da)
                if da >= 15:
                    p = intersect(lines[i], lines[j])
                    if p is not None:
                        pts.append(p)
        cand = np.array(pts, float) if pts else None
    elif mode in ("top", "bottom", "left", "right"):
        ys, xs = np.nonzero(win)
        if len(xs):
            P = np.stack([xs + x0, ys + y0], 1).astype(float)
            P = P[np.hypot(P[:, 0] - x, P[:, 1] - y) <= radius]
            if len(P):
                k = {"top": (1, 1), "bottom": (1, -1), "left": (0, 1), "right": (0, -1)}[mode]
                ext = (P[:, k[0]] * k[1]).min()
                edge = P[(P[:, k[0]] * k[1]) == ext]
                cand = edge
                if mode in ("top", "bottom"):
                    cand = np.array([[float(np.mean(edge[:, 0])) if np.ptp(edge[:, 0]) <= 2 else edge[np.argmin(abs(edge[:, 0] - x)), 0], edge[0, 1]]])
                else:
                    cand = np.array([[edge[0, 0], float(np.mean(edge[:, 1])) if np.ptp(edge[:, 1]) <= 2 else edge[np.argmin(abs(edge[:, 1] - y)), 1]]])
    else:
        raise BadInput(f"unknown snap mode {mode}", "use ink|edge|corner|end|line|top|bottom|left|right")
    if cand is None or not len(cand):
        return [x, y], {"mode": mode, "moved_px": 0.0, "found": False}
    dd = np.hypot(cand[:, 0] - x, cand[:, 1] - y)
    k = int(np.argmin(dd))
    if dd[k] > radius:
        return [x, y], {"mode": mode, "moved_px": 0.0, "found": False, "nearest_px": r3(dd[k])}
    return [float(cand[k, 0]), float(cand[k, 1])], {"mode": mode, "moved_px": r3(dd[k]), "found": True}


# ============================================================================ mark
def parse_points(obj):
    """{"name": [x,y] | [x,y,"mode"] | {"xy":[x,y],"snap":"mode"}} -> (pts, per-point snap mode)"""
    if not isinstance(obj, dict) or not obj:
        raise BadInput("--points must be a JSON object of name -> [x, y]", "e.g. --points '{\"crown\":[300,98],\"chin\":[262,540]}'")
    pts, modes = {}, {}
    for k, v in obj.items():
        try:
            if isinstance(v, dict):
                xy = v["xy"]; m = v.get("snap")
            else:
                xy = v[:2]; m = v[2] if len(v) > 2 else None
            pts[k] = [float(xy[0]), float(xy[1])]
            if m:
                modes[k] = m
        except Exception:
            raise BadInput(f"point {k!r} = {v!r} is not [x, y]", "give each point as [x, y], [x, y, \"snapmode\"] or {\"xy\": [x, y], \"snap\": mode}")
    return pts, modes


def draw_points(cv, pts, col=(220, 0, 60, 255), cross=7, raw=None, axis=None):
    if axis and all(n in pts for n in axis[:2]):
        a, b = np.asarray(pts[axis[0]]), np.asarray(pts[axis[1]])
        u = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        cv.d.line([cv.to_out(*(a - u * 0.15 * np.linalg.norm(b - a))), cv.to_out(*(b + u * 0.15 * np.linalg.norm(b - a)))],
                  fill=(0, 120, 255, 150), width=1)
    for k, (x, y) in pts.items():
        o = cv.to_out(x, y)
        if raw and k in raw and np.hypot(raw[k][0] - x, raw[k][1] - y) > 0.5:
            ro = cv.to_out(*raw[k]); cv.d.line([ro, o], fill=(255, 150, 0, 220), width=1)
            cv.d.ellipse([ro[0] - 3, ro[1] - 3, ro[0] + 3, ro[1] + 3], outline=(255, 150, 0, 220))
        cv.d.line([(o[0] - cross, o[1]), (o[0] + cross, o[1])], fill=col, width=2)
        cv.d.line([(o[0], o[1] - cross), (o[0], o[1] + cross)], fill=col, width=2)
        cv.label(o, k, col=col, size=12)


def overlay_box(pts, W, H, pad=0.12):
    P = np.asarray(list(pts.values()), float)
    x0, y0 = P.min(0); x1, y1 = P.max(0)
    m = pad * max(x1 - x0, y1 - y0, 20)
    x0, y0 = max(0, x0 - m), max(0, y0 - m); x1, y1 = min(W, x1 + m), min(H, y1 + m)
    return [x0, y0, max(4, x1 - x0), max(4, y1 - y0)]


def cmd_mark(a):
    rgb, info = load_image(a.img, a.page, a.dpi)
    H, W = rgb.shape[:2]
    if a.schema not in SCHEMAS:
        raise BadInput(f"unknown schema {a.schema}", f"use one of {', '.join(SCHEMAS)}")
    pts, modes = parse_points(parse_json_arg(a.points, "--points"))
    sch = SCHEMAS[a.schema]
    probs = []
    for k, (x, y) in pts.items():
        if not (0 <= x <= W and 0 <= y <= H):
            raise BadInput(f"point {k} {[x, y]} is outside the {W}x{H} image", "coordinates are source pixels of the full image")
    if sch["points"]:
        unknown = [k for k in pts if k not in sch["points"]]
        if unknown:
            probs.append({"code": "UNKNOWN_POINT", "where": ",".join(unknown), "severity": "WARN",
                          "detail": f"not in schema {a.schema}: kept, but no standard measurement uses them",
                          "fix": f"check the spelling (schema names: measure.py ratios --list {a.schema}) or use --schema custom"})
        miss = [k for k in sch["core"] if k not in pts]
        if miss:
            probs.append({"code": "MISSING_CORE", "where": ",".join(miss), "severity": "WARN",
                          "detail": f"schema {a.schema} needs {sch['core']} for its axis and reference",
                          "fix": "mark them too, or pass --ref custom:a,b and --axis a,b to ratios"})
    raw = {k: list(v) for k, v in pts.items()}
    snaps = {}
    if a.snap:
        ink, thr = ink_mask(rgb, a.ink_thresh)
        for k in pts:
            mode = modes.get(k, a.snap_mode)
            if mode == "none":
                continue
            pts[k], snaps[k] = snap_point(rgb, pts[k], a.snap, mode, ink=ink)
            if not snaps[k]["found"]:
                probs.append({"code": "SNAP_NONE", "where": k, "severity": "WARN",
                              "detail": f"no {mode} feature within {a.snap} px of {raw[k]}; the raw mark is kept",
                              "fix": f"check the mark on the overlay, raise --snap, or use another mode for it ([x, y, \"edge\"])"})
    doc = {"kind": "measure_marks", "version": 1, "schema": a.schema,
           "source": {"path": info["path"], "sha256": info["sha256"], "size": info["size"], "page": info["page"], "dpi": info["dpi"]},
           "crop": parse_box(a.crop) if a.crop else None,
           "points": {k: [round(v[0], 2), round(v[1], 2)] for k, v in pts.items()},
           "raw_points": raw, "snap": {"radius": a.snap, "mode": a.snap_mode, "per_point": snaps} if a.snap else None,
           "meta": {"style": a.style, "label": a.label, "note": a.note}}
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(doc, indent=1))
    ov = guard_out(a.overlay or str(SCRATCH / f"{outp.stem}_marks.png"), info)
    box = parse_box(a.crop) if a.crop else overlay_box(pts, W, H)
    cv = Canvas(rgb, box, target=1100, dim=0.25)
    draw_points(cv, pts, raw=raw, axis=sch["axis"][:2] if sch["axis"] else None)
    emit(verdict(probs, out=str(outp), overlay=cv.save(ov), points=doc["points"], snap=doc["snap"],
                 next_actions=[f"Read {ov} and confirm every label sits on its feature",
                               f"measure.py ratios {outp}"]))


# ============================================================================ ratios
def load_marks(path):
    try:
        d = json.loads(Path(path).read_text())
    except Exception as e:
        raise BadInput(f"cannot read marks {path}: {e}", "pass a M.json written by measure.py mark", where=str(path))
    if d.get("kind") not in ("measure_marks", "measure_template", "measure_template_set"):
        raise BadInput(f"{path} is not a measure marks/template file", "create it with measure.py mark (or aggregate --template-out)", where=str(path))
    return d


def axis_frame(pts, axis_spec):
    """axis_spec: [a, b, a2, b2, ...] alternatives in pairs, or None -> identity. -> (origin, xdir, ydir, used, tilt)"""
    if axis_spec:
        for i in range(0, len(axis_spec) - 1, 2):
            A, B = resolve(axis_spec[i], pts), resolve(axis_spec[i + 1], pts)
            if A is not None and B is not None and np.linalg.norm(B - A) > 1e-6:
                yd = (B - A) / np.linalg.norm(B - A)
                xd = np.array([yd[1], -yd[0]])
                tilt = math.degrees(math.atan2(yd[0], yd[1]))   # + = axis leans to image-right at its far end
                return A, xd, yd, [axis_spec[i], axis_spec[i + 1]], -tilt
    return np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]), None, 0.0


def compute_ratios(marks, ref=None, axis=None, extra=None):
    """-> dict(values, missing, ref_px, axis, tilt_deg, canon). ref: name in REFS | 'custom:a,b' | None (schema default)."""
    schema = SCHEMAS.get(marks.get("schema", "custom"), SCHEMAS["custom"])
    pts = {k: np.asarray(v, float) for k, v in marks["points"].items()}
    ref = ref or schema["ref"]
    if not ref:
        raise BadInput("no reference length", "pass --ref custom:a,b (two point names) or a schema with a default ref")
    ax_spec = schema["axis"] if axis is None else (None if axis == "none" else axis.split(","))
    o, xd, yd, used, tilt = axis_frame(pts, ax_spec)
    C = lambda p: np.array([(p - o) @ xd, (p - o) @ yd])

    def raw(kind, args):
        if kind == "d":
            A, B = resolve(args[0], pts), resolve(args[1], pts)
            return None if A is None or B is None else float(np.linalg.norm(B - A))
        if kind == "dm":
            vals = [raw("d", args[i:i + 2]) for i in (0, 2)]
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else None
        if kind in ("v", "x"):
            P = resolve(args[0], pts)
            return None if P is None else float(C(P)[1 if kind == "v" else 0])
        if kind in ("vd", "h"):
            A, B = resolve(args[0], pts), resolve(args[1], pts)
            if A is None or B is None:
                return None
            dv = C(B) - C(A)
            return float(dv[1]) if kind == "vd" else float(abs(dv[0]))
        if kind == "ang":
            A, B = resolve(args[0], pts), resolve(args[1], pts)
            if A is None or B is None:
                return None
            dv = C(B) - C(A); s = float(args[2]) if len(args) > 2 else 1.0
            return math.degrees(math.atan2(-dv[1], s * dv[0]))
        raise BadInput(f"unknown measurement kind {kind}", "kinds: v x vd h d dm ang ratio")

    if ref.startswith("custom"):
        nm = ref.split(":", 1)[1] if ":" in ref else ""
        ab = nm.split(",")
        if len(ab) != 2:
            raise BadInput(f"--ref {ref} needs two points", "use --ref custom:a,b (point names or mid:/avg: expressions joined by ',')")
        ref_px = raw("d", ab); ref_name = f"custom:{nm}"
    elif ref in REFS:
        ref_px = raw(*REFS[ref]); ref_name = ref
    else:
        raise BadInput(f"unknown ref {ref}", f"use {', '.join(REFS)} or custom:a,b")
    if not ref_px or ref_px <= 1e-6:
        need = expr_names(",".join(REFS[ref][1])) if ref in REFS else ref
        raise BadInput(f"reference {ref_name} cannot be measured (points missing or coincident)",
                       f"mark {need} or choose another --ref", code="REF_MISSING", where=str(marks.get("_path", "marks")))
    specs = list(schema["measurements"]) + list(extra or [])
    values, missing, desc = {}, {}, {}
    for name, kind, args, *d in specs:
        desc[name] = d[0] if d else ""
        if kind == "ratio":
            continue
        v = raw(kind, args)
        if v is None:
            missing[name] = sorted(set(expr_names(",".join(str(x) for x in args[:2 if kind != "dm" else 4]))) - set(pts))
            continue
        values[name] = v if kind == "ang" else v / ref_px
    for _ in range(3):   # ratios may reference ratios
        for name, kind, args, *d in specs:
            if kind != "ratio" or name in values:
                continue
            a_, b_ = values.get(args[0]), values.get(args[1])
            if a_ is not None and b_ not in (None, 0):
                values[name] = a_ / b_; missing.pop(name, None)
            else:
                missing[name] = [x for x in args if x not in values]
    canon = {k: [r3(c / ref_px) for c in C(p)] for k, p in pts.items()}
    return {"values": values, "missing": missing, "desc": desc, "ref": ref_name, "ref_px": ref_px, "axis": used,
            "tilt_deg": tilt, "canon": canon, "frame": (o, xd, yd)}


def load_extra(spec):
    if not spec:
        return []
    d = parse_json_arg(spec, "--measure")
    out = []
    for m in d if isinstance(d, list) else [d]:
        try:
            out.append((m["name"], m["kind"], m["args"], m.get("desc", "custom")))
        except Exception:
            raise BadInput(f"bad measurement {m}", 'each item: {"name": "eye_drop", "kind": "vd", "args": ["eye_l_in", "eye_r_in"]}')
    return out


def cmd_ratios(a):
    if a.list:
        s = SCHEMAS.get(a.list)
        if not s:
            raise BadInput(f"unknown schema {a.list}", f"use one of {', '.join(SCHEMAS)}")
        emit(verdict([], schema=a.list, desc=s["desc"], points=s["points"], axis=s["axis"], ref=s["ref"],
                     measurements=[{"name": m[0], "kind": m[1], "args": m[2], "desc": m[3] if len(m) > 3 else ""} for m in s["measurements"]]))
    if not a.marks:
        raise BadInput("ratios needs a marks file", "measure.py ratios M.json (or --list head)")
    m = load_marks(a.marks); m["_path"] = a.marks
    R = compute_ratios(m, a.ref, a.axis, load_extra(a.measure))
    probs = []
    if R["axis"] is None and a.axis != "none":
        probs.append({"code": "NO_AXIS", "where": a.marks, "severity": "WARN", "detail": "axis points missing: no tilt correction",
                      "fix": f"mark {SCHEMAS[m.get('schema', 'custom')]['axis'][:2]} or pass --axis a,b"})
    unit = R["ref"]
    vals = {k: {"value": r3(v), "unit": "deg" if k.endswith("_deg") else ("ratio" if k in {x[0] for x in SCHEMAS[m.get("schema", 'custom')]['measurements'] if x[1] == 'ratio'} else unit),
                "desc": R["desc"].get(k, "")} for k, v in R["values"].items()}
    emit(verdict(probs, marks=a.marks, schema=m.get("schema"), ref={"name": R["ref"], "px": r3(R["ref_px"])},
                 axis={"points": R["axis"], "tilt_deg": r3(R["tilt_deg"])}, measurements=vals, missing=R["missing"],
                 normalised_points=R["canon"],
                 conventions="v/x/vd/h/d values are in ref units along/across the tilt-corrected axis; _deg = degrees (+ = outer/far end up)",
                 next_actions=[f"measure.py compare {a.marks} --template T.json", "measure.py aggregate *.json --by style"]))


# ============================================================================ aggregate
def robust_outliers(vals, z=3.5):
    v = np.asarray(vals, float)
    if len(v) < 4:
        return []
    med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826
    sc = mad if mad > 1e-9 else (np.std(v) if np.std(v) > 1e-9 else None)
    if sc is None:
        return []
    return [i for i, x in enumerate(v) if abs(x - med) / sc > z]


def stats(vals, files):
    from scipy import stats as st
    v = np.asarray(vals, float); n = len(v)
    out = {"n": n, "mean": r3(v.mean()), "median": r3(np.median(v)), "std": r3(v.std(ddof=1)) if n > 1 else 0.0,
           "min": {"value": r3(v.min()), "file": files[int(v.argmin())]}, "max": {"value": r3(v.max()), "file": files[int(v.argmax())]}}
    if n > 1:
        hw = float(st.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n))
        out["ci95"] = [r3(v.mean() - hw), r3(v.mean() + hw)]
    cv = (v.std(ddof=1) / abs(v.mean())) if n > 1 and abs(v.mean()) > 1e-9 else 0.0
    out["cv"] = r3(cv)
    out["confidence"] = "high" if n >= 8 and cv < 0.1 else ("medium" if n >= 4 and cv < 0.2 else "low")
    out["outliers"] = [{"file": files[i], "value": r3(v[i])} for i in robust_outliers(v)]
    return out


def dot_plot(name, groups, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 0.6 + 0.45 * len(groups)), dpi=110)
    for i, (g, rows) in enumerate(sorted(groups.items())):
        v = np.array([r[1] for r in rows]); jit = (np.arange(len(v)) % 5 - 2) * 0.05
        ol = set(robust_outliers(v))
        ax.scatter(v, i + jit, s=18, c=["#d0103a" if k in ol else "#2a6fdb" for k in range(len(v))], zorder=3)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], c="#111", lw=2)
    ax.set_yticks(range(len(groups))); ax.set_yticklabels(sorted(groups)); ax.set_title(name, fontsize=10)
    ax.grid(axis="x", alpha=.3); fig.tight_layout(); fig.savefig(out); plt.close(fig)


TARGETS = {"phi": (1 + 5 ** 0.5) / 2, "silver": 2 ** 0.5}


def vs_targets(values, spec):
    """evidence, not belief: for every measured ratio, how far it sits from phi (1.618) / silver (1.414).
    Two readings per ratio: `ratio` = max(v, 1/v); for a fraction 0<v<1 also `division` = the larger part / the smaller
    part of the split it makes. fits = median within 3% of the target with n >= 3 and a 95% CI half-width under 5%."""
    names = [t.strip() for t in str(spec).split(",") if t.strip()]
    bad = [t for t in names if t not in TARGETS]
    if bad: raise BadInput(f"unknown --vs target(s) {bad}", f"use {', '.join(TARGETS)}")
    out = {}
    for k, vals in sorted(values.items()):
        if k.endswith("_deg") or "tilt" in k or "offset" in k: continue          # angles / offsets are not proportions
        v = np.asarray(vals, float); v = v[np.isfinite(v) & (np.abs(v) > 1e-9)]
        if not len(v): continue
        frac = bool(np.all((v > 0) & (v < 1)))
        forms = {}
        if not frac or any(t in k for t in ("aspect", "_of_", "_to_", "_in_", "fraction")):   # a quotient of two lengths
            forms["ratio"] = np.maximum(np.abs(v), 1 / np.abs(v))
        if frac: forms["division"] = np.maximum(v, 1 - v) / np.minimum(v, 1 - v)        # a position splitting a length
        row = {}
        for fn, f in forms.items():
            n = len(f); med = float(np.median(f)); sd = float(f.std(ddof=1)) if n > 1 else 0.0
            from scipy import stats as st_
            hw = float(st_.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
            mean = float(f.mean()); ci = [mean - hw, mean + hw]
            for t in names:
                T = TARGETS[t]; rel = abs(med - T) / T
                row.setdefault(fn, {"n": n, "median": r3(med), "sd": r3(sd), "ci95": [r3(ci[0]), r3(ci[1])]})[t] = {
                    "rel_err": r3(rel), "z": r3(abs(mean - T) / sd) if sd > 1e-9 else None,
                    # fits = the median is within 3% AND the data are precise enough to say so (95% CI half-width < 5%);
                    # a wide CI that merely contains the target is "inconclusive", never a fit
                    "fits": bool(rel < 0.03 and n >= 3 and hw / T < 0.05),
                    "inconclusive": bool(ci[0] <= T <= ci[1] and not (rel < 0.03 and n >= 3 and hw / T < 0.05))}
        out[k] = row
    fits = {t: sorted(f"{k}.{fn}" for k, row in out.items() for fn, d in row.items() if d.get(t, {}).get("fits")) for t in names}
    return {"ratios": out, "fits": fits, "tested": len(out) * 1}


def cmd_aggregate(a):
    files = []
    for f in a.marks:
        p = Path(f)
        files += sorted(p.glob("*.json")) if p.is_dir() else [p]
    if not files:
        raise BadInput("no marks files", "pass M1.json M2.json ... or a folder of them")
    groups, canon, probs = {}, {}, []
    extra = load_extra(getattr(a, "measure", None))   # custom measurement keys, same syntax as `ratios --measure`
    for f in files:
        m = load_marks(f)
        if m["kind"] != "measure_marks":
            continue
        m["_path"] = str(f)
        try:
            R = compute_ratios(m, a.ref, a.axis, extra)
        except BadInput as e:
            probs.append(dict(e.p, severity="WARN", where=str(f), fix=e.p["fix"] + " (file skipped)")); continue
        g = str((m.get("meta") or {}).get(a.by) or m.get(a.by) or "all") if a.by else "all"
        g = f"{m.get('schema')}/{g}"
        for k, v in R["values"].items():
            groups.setdefault(g, {}).setdefault(k, []).append((str(f), v))
        for k, c in R["canon"].items():
            canon.setdefault(g, {}).setdefault(k, []).append(c)
    outd = Path(a.out) if a.out else SCRATCH / "aggregate"
    outd.mkdir(parents=True, exist_ok=True)
    res, plots = {}, []
    for g, meas in groups.items():
        res[g] = {}
        for k, rows in sorted(meas.items()):
            s = stats([r[1] for r in rows], [r[0] for r in rows]); res[g][k] = s
            for o in s["outliers"]:
                probs.append({"code": "OUTLIER", "where": o["file"], "severity": "WARN",
                              "detail": f"{g} {k} = {o['value']} vs median {s['median']} (n={s['n']})",
                              "fix": f"re-check that file's marks (Read its overlay; measure.py mark ... --snap) or it is a real style variant"})
            if s["n"] < 3 and not any(p["code"] == "LOW_N" and p["where"] == g for p in probs):
                probs.append({"code": "LOW_N", "where": g, "severity": "WARN", "detail": f"only {s['n']} example(s) in {g}",
                              "fix": "mark more examples before trusting the means"})
    names = sorted({k for m in groups.values() for k in m})
    for k in names:
        gg = {g: groups[g][k] for g in groups if k in groups[g]}
        p = outd / f"{k}.png"; dot_plot(k, gg, p); plots.append(str(p))
    tmpl = None
    if a.template_out:
        tmpl = {}
        for g, pts in canon.items():
            tmpl[g] = {"kind": "measure_template", "version": 1, "schema": g.split("/")[0], "group": g, "n": len(files),
                       "points_norm": {k: np.mean(v, 0).round(4).tolist() for k, v in pts.items()},
                       "spread": {k: r3(np.linalg.norm(np.std(v, 0))) for k, v in pts.items()}}
        T = next(iter(tmpl.values())) if len(tmpl) == 1 else {"kind": "measure_template_set", "templates": tmpl}
        Path(a.template_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.template_out).write_text(json.dumps(T, indent=1))
    vs = None
    if getattr(a, "vs", None):
        vs = {g: vs_targets({k: [r[1] for r in rows] for k, rows in meas.items()}, a.vs) for g, meas in groups.items()}
        (outd / "vs.json").write_text(json.dumps(vs, indent=1, default=_jsonable))
    (outd / "aggregate.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    emit(verdict(probs, groups=res, vs=vs, plots=plots, out=str(outd / "aggregate.json"), template=a.template_out,
                 next_actions=[f"Read {p}" for p in plots[:6]]))


# ============================================================================ compare
def umeyama(src, dst, scale=True):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        E[1, 1] = -1
    Rm = U @ E @ Vt
    var = (S ** 2).sum() / len(src)
    s = float((sig * np.diag(E)).sum() / var) if scale and var > 1e-12 else 1.0
    t = mu_d - s * Rm @ mu_s
    return s, Rm, t


def normalised_points(marks, ref=None, axis=None):
    if marks["kind"] == "measure_template":
        return {k: np.asarray(v, float) for k, v in marks["points_norm"].items()}, None
    R = compute_ratios(marks, ref, axis)
    return {k: np.asarray(v, float) for k, v in R["canon"].items()}, R


def compare_marks(marks, template, tol=0.04, align="robust", ref=None, axis=None):
    """landmark error of `marks` vs `template` in template ref units (head heights). -> verdict dict (no emit)."""
    if template.get("kind") == "measure_template_set":
        sch = marks.get("schema")
        cands = [t for g, t in template["templates"].items() if g.startswith(f"{sch}/")]
        if not cands:
            raise BadInput(f"template set has no {sch} template", "pass a template made from the same schema")
        template = cands[0]
    if template.get("schema") and marks.get("schema") and template["schema"] != marks["schema"]:
        raise BadInput(f"schema mismatch: marks {marks['schema']} vs template {template['schema']}", "compare like with like")
    P, R = normalised_points(marks, ref, axis)
    T, _ = normalised_points(template, ref, axis)
    common = [k for k in T if k in P]
    if len(common) < 3:
        raise BadInput(f"only {len(common)} landmarks in common with the template", "mark at least 3 of the template's points")
    A = np.array([P[k] for k in common]); B = np.array([T[k] for k in common])
    used = list(range(len(common)))
    if align == "axis":
        s, Rm, t = 1.0, np.eye(2), np.zeros(2)
    else:
        s, Rm, t = umeyama(A, B)
        if align == "robust":
            for _ in range(len(common) // 2):
                err = np.linalg.norm((s * (Rm @ A.T)).T + t - B, axis=1)
                worst = max(used, key=lambda i: err[i])
                if err[worst] <= tol or len(used) <= max(3, (len(common) + 1) // 2):
                    break
                used.remove(worst)
                s, Rm, t = umeyama(A[used], B[used])
    Aal = (s * (Rm @ A.T)).T + t
    err = np.linalg.norm(Aal - B, axis=1)
    probs, rows = [], {}
    # mapping template-space correction back to source pixels (for the fix text)
    o, xd, yd = R["frame"] if R else (np.zeros(2), np.array([1., 0]), np.array([0., 1]))
    ref_px = R["ref_px"] if R else 1.0
    Rinv = np.linalg.inv(s * Rm)
    for i, k in enumerate(common):
        dv = B[i] - Aal[i]
        dc = Rinv @ dv * ref_px                                  # canonical px
        dsrc = dc[0] * xd + dc[1] * yd
        src = np.asarray(marks["points"][k], float) if marks["kind"] == "measure_marks" else None
        rows[k] = {"error": r3(err[i]), "dx": r3(-dv[0]), "dy": r3(-dv[1]), "fit": i in used}
        if err[i] > tol * 0.6:
            sev = "FAIL" if err[i] > tol else "WARN"
            where = k
            dirs = ("right" if -dv[0] > 0 else "left", "low" if -dv[1] > 0 else "high")
            fix = (f"move {k} by ({dsrc[0]:+.1f}, {dsrc[1]:+.1f}) px to ({src[0] + dsrc[0]:.1f}, {src[1] + dsrc[1]:.1f}) in the source"
                   if src is not None else f"move {k} toward the template")
            probs.append({"code": "LANDMARK_OFF", "where": where, "severity": sev,
                          "detail": f"{k} is {err[i]:.3f} ref units off the template ({abs(dv[0]):.3f} too far {dirs[0]}, {abs(dv[1]):.3f} too {dirs[1]})",
                          "fix": fix + " (or, if the drawing is right, the mark is wrong: re-mark it)"})
    # l/r swap hint
    for k in common:
        if k.endswith(("_l", "_r")) or "_l_" in k or "_r_" in k:
            sw = k.replace("_l", "\0").replace("_r", "_l").replace("\0", "_r")
            if sw in T and k in rows and rows[k]["error"] > tol:
                alt = np.linalg.norm(Aal[common.index(k)] - T[sw])
                if alt < tol:
                    for p in probs:
                        if p["where"] == k:
                            p["fix"] += f"; it sits where the template has {sw}: _l/_r are IMAGE left/right, the names look swapped"
    miss = [k for k in T if k not in P]
    if miss:
        probs.append({"code": "MISSING", "where": ",".join(miss), "severity": "WARN",
                      "detail": f"{len(miss)} template landmark(s) not marked", "fix": "mark them for a complete comparison"})
    rot = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0]))
    return verdict(probs, landmarks=rows, tol=tol, align={"mode": align, "scale": r3(s), "rot_deg": r3(rot), "fit_points": [common[i] for i in used]},
                   rms=r3(float(np.sqrt((err ** 2).mean()))), max_error={"point": common[int(err.argmax())], "error": r3(err.max())})


def compare(measured, template, scale, align=None):
    """easel `check --construction` hook: {name: [x, y]} vs {name: [x, y]} in the SAME space -> {name: error / scale}.
    align="similarity" first removes position/rotation/size (robust fit) when the two sets live in different spaces."""
    common = [k for k in measured if k in template]
    A = np.array([measured[k] for k in common], float); B = np.array([template[k] for k in common], float)
    if align == "similarity" and len(common) >= 3:
        s, Rm, t = umeyama(A, B); A = (s * (Rm @ A.T)).T + t
    return {k: float(np.linalg.norm(A[i] - B[i])) / float(scale) for i, k in enumerate(common)}


def cmd_compare(a):
    m = load_marks(a.marks); t = load_marks(a.template)
    if m["kind"] != "measure_marks":
        raise BadInput(f"{a.marks} is a template, not marks", "compare a marks file against a template")
    v = compare_marks(m, t, a.tol, a.align, a.ref, a.axis)
    v["next_actions"] = [f"measure.py mark {m['source']['path']} --points ... (fix the flagged marks, then rerun compare)"] if v["problems"] else []
    emit(v)


# ============================================================================ auto
def auto_heuristic(rgb, schema="head", box=None):
    """model-free proposals for a single drawn head/figure on a plain background."""
    import cv2
    from scipy import ndimage as ndi
    H, W = rgb.shape[:2]
    x0, y0, w, h = clip_box(box or [0, 0, W, H], W, H)
    sub = rgb[y0:y0 + h, x0:x0 + w]
    L = lum(sub)
    bgv = float(np.median(np.concatenate([L[0], L[-1], L[:, 0], L[:, -1]])))
    fg = np.abs(L - bgv) > 25
    fg = ndi.binary_closing(fg, iterations=2)
    fg = ndi.binary_fill_holes(fg)
    lab, n = ndi.label(fg)
    if n == 0:
        return {}, {}, "no figure found against the background"
    sizes = ndi.sum(fg, lab, range(1, n + 1)); big = lab == (int(np.argmax(sizes)) + 1)
    ys, xs = np.nonzero(big)
    props, conf = {}, {}
    # symmetry axis: best horizontal mirror of the silhouette
    cx0 = xs.mean(); best = (1e18, cx0)
    for c in np.linspace(cx0 - 0.15 * np.ptp(xs), cx0 + 0.15 * np.ptp(xs), 61):
        m2 = np.zeros_like(big)
        xm = np.round(2 * c - xs).astype(int); ok = (xm >= 0) & (xm < w)
        m2[ys[ok], xm[ok]] = True
        d = np.logical_xor(m2, big).sum()
        if d < best[0]:
            best = (d, c)
    axc = best[1]; sym = 1 - best[0] / (2 * big.sum())
    top = ys.min(); row = xs[ys == top]
    props["crown"] = [float(np.median(row)) + x0, float(top) + y0]
    conf["crown"] = 0.1 if top <= 1 else round(0.3 + 0.4 * sym, 2)   # hair tufts sit above the skull: confirm on the overlay
    if schema == "head":
        col = ys[np.abs(xs - axc) <= 2]
        props["chin"] = [axc + x0, float(col.max()) + y0]
        conf["chin"] = 0.1 if col.max() >= h - 5 else round(0.2 + 0.3 * sym, 2)   # touching the frame = neck/collar, not chin
        props["head_l"] = [float(xs.min()) + x0, float(np.median(ys[xs == xs.min()])) + y0]
        props["head_r"] = [float(xs.max()) + x0, float(np.median(ys[xs == xs.max()])) + y0]
        conf["head_l"] = conf["head_r"] = 0.4
        # eyes: FILLED dark masses (pupils/irises, not thin brow or lid lines) in the middle band, paired across the axis
        ink, _ = ink_mask(sub)
        hh = props["chin"][1] - props["crown"][1]
        band = np.zeros_like(ink); b0, b1 = int(top + 0.3 * hh), int(top + 0.8 * hh)
        band[max(0, b0):max(0, b1)] = True
        dark = ink & band & big
        dt = ndi.distance_transform_edt(dark)
        bl, bn = ndi.label(dark)
        blobs = []
        for i, sl in enumerate(ndi.find_objects(bl), 1):
            if sl is None:
                continue
            m_ = bl[sl] == i
            thick = float(dt[sl][m_].max())
            if thick >= max(2.5, 0.012 * hh) and (sl[1].stop - sl[1].start) < 0.3 * hh:
                cy, cx = ndi.center_of_mass(bl == i)
                blobs.append((cx, cy, float(m_.sum()), thick))
        best_pair = None
        for bi in blobs:
            for bj in blobs:
                if bi[0] >= axc or bj[0] <= axc:
                    continue
                cost = abs((axc - bi[0]) - (bj[0] - axc)) / hh + abs(bi[1] - bj[1]) / hh + abs(math.log(bi[2] / bj[2])) * 0.2
                if best_pair is None or cost < best_pair[0]:
                    best_pair = (cost, bi, bj)
        if best_pair and best_pair[0] < 0.25:
            for side, b in (("l", best_pair[1]), ("r", best_pair[2])):
                props[f"eye_{side}_c"] = [float(b[0]) + x0, float(b[1]) + y0]
                conf[f"eye_{side}_c"] = round(max(0.1, 0.7 - 2 * best_pair[0]), 2)
    else:
        props["ground"] = [axc + x0, float(ys.max()) + y0]; conf["ground"] = 0.5
    return props, conf, f"silhouette symmetry {sym:.2f}, axis x={axc + x0:.1f}"


COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
PAIRS = {"eye": "eye_{}_c", "ear": "ear_{}", "shoulder": "sh_{}", "elbow": "el_{}", "wrist": "wr_{}", "hip": "hip_j_{}",
         "knee": "knee_{}", "ankle": "ankle_{}"}


def vitpose_cached():
    try:
        from huggingface_hub import try_to_load_from_cache
        r = try_to_load_from_cache(VITPOSE_ID, "config.json")
        return isinstance(r, str)
    except Exception:
        return False


def auto_vitpose(rgb, box=None, download=False):
    if not vitpose_cached() and not download:
        raise BadInput(f"{VITPOSE_ID} is not in the local HF cache", "rerun with --download (about 350 MB, once) or use --model heuristic",
                       code="MODEL_MISSING", where="auto")
    if vitpose_cached():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(VITPOSE_ID)
    model = VitPoseForPoseEstimation.from_pretrained(VITPOSE_ID).to(dev).eval()
    H, W = rgb.shape[:2]
    x0, y0, w, h = clip_box(box or [0, 0, W, H], W, H)
    inp = proc(Image.fromarray(rgb), boxes=[[[x0, y0, w, h]]], return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    r = proc.post_process_pose_estimation(out, boxes=[[[x0, y0, w, h]]])[0][0]
    kp = r["keypoints"].cpu().numpy(); sc = r["scores"].cpu().numpy()
    named = {COCO[i]: (kp[i], float(sc[i])) for i in range(len(COCO))}
    props, conf = {"nose": [float(v) for v in named["nose"][0]]}, {"nose": round(named["nose"][1], 3)}
    for part, fmt in PAIRS.items():
        a_, b_ = named[f"left_{part}"], named[f"right_{part}"]
        lo, hi = (a_, b_) if a_[0][0] <= b_[0][0] else (b_, a_)    # image-left gets _l
        for side, (p, s) in (("l", lo), ("r", hi)):
            props[fmt.format(side)] = [float(p[0]), float(p[1])]; conf[fmt.format(side)] = round(s, 3)
    return props, conf, f"ViTPose (COCO-17, {dev}); low scores on stylised drawings are common"


def cmd_auto(a):
    rgb, info = load_image(a.img, a.page, a.dpi)
    box = parse_box(a.crop) if a.crop else None
    if a.model == "vitpose":
        props, conf, note = auto_vitpose(rgb, box, a.download)
    else:
        props, conf, note = auto_heuristic(rgb, a.schema, box)
    probs = []
    if not props:
        probs.append({"code": "NO_PROPOSALS", "where": a.img, "severity": "WARN", "detail": note,
                      "fix": "crop to the figure (--crop) or mark by hand with grid + mark"})
    low = [k for k, c in conf.items() if c < 0.35]
    if low:
        probs.append({"code": "LOW_CONFIDENCE", "where": ",".join(low), "severity": "WARN",
                      "detail": "these proposals are guesses", "fix": "check them on the overlay before using them in mark"})
    H, W = rgb.shape[:2]
    ov = None
    if props:
        ov = guard_out(a.overlay or default_out(info, f"auto_{a.model}"), info)
        cv = Canvas(rgb, box or overlay_box(props, W, H, 0.3), target=1000, dim=0.25)
        draw_points(cv, {k: v for k, v in props.items()}, col=(0, 110, 230, 255))
        ov = cv.save(ov)
    pts_json = json.dumps({k: [round(v[0], 1), round(v[1], 1)] for k, v in props.items()})
    emit(verdict(probs, proposals={k: [r3(v[0]), r3(v[1])] for k, v in props.items()}, confidence=conf, note=note,
                 overlay=ov, status="PROPOSALS ONLY: confirm with mark",
                 next_actions=([f"Read {ov}"] if ov else []) + [f"measure.py mark {a.img} --schema {a.schema} --snap 6 --points '{pts_json}' --out M.json"]))


# ============================================================================ doctor
def cmd_doctor(a):
    probs, deps = [], {}
    for mod in ("cv2", "scipy", "skimage", "matplotlib", "torch", "transformers"):
        try:
            __import__(mod); deps[mod] = "ok"
        except Exception as e:
            deps[mod] = f"missing ({e.__class__.__name__})"
            probs.append({"code": "DEP_MISSING", "where": mod, "severity": "FAIL" if mod in ("cv2", "scipy", "skimage") else "WARN",
                          "detail": f"python module {mod} not importable", "fix": f"run with _tools/.venv/bin/python (or pip install {mod})"})
    try:
        import cv2
        cv2.createLineSegmentDetector(); deps["lsd"] = "ok"
    except Exception:
        probs.append({"code": "NO_LSD", "where": "cv2", "severity": "WARN", "detail": "LSD unavailable", "fix": "use lines --hough"})
    deps["pdftoppm"] = "ok" if subprocess.run(["which", "pdftoppm"], capture_output=True).returncode == 0 else "missing"
    if deps["pdftoppm"] != "ok":
        probs.append({"code": "NO_PDF", "where": "pdftoppm", "severity": "WARN", "detail": "PDF pages cannot be rendered",
                      "fix": "brew install poppler"})
    deps["vitpose_cached"] = vitpose_cached()
    if not deps["vitpose_cached"]:
        probs.append({"code": "MODEL_MISSING", "where": VITPOSE_ID, "severity": "WARN", "detail": "auto --model vitpose needs a download",
                      "fix": "measure.py auto IMG --model vitpose --download (once)"})
    emit(verdict(probs, deps=deps, scratch=str(SCRATCH), next_actions=["measure.py selftest"]))


# ============================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="measure.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def img_args(p):
        p.add_argument("img"); p.add_argument("--page", type=int); p.add_argument("--dpi", type=int, default=150)
        p.add_argument("--crop")

    p = sub.add_parser("grid"); img_args(p)
    p.add_argument("--step", type=float); p.add_argument("--scale", type=float); p.add_argument("--out")
    p.add_argument("--zoom", action="append", help="x,y,w,h[:scale] (default scale 4)"); p.add_argument("--zoom-step", type=float)
    p = sub.add_parser("lines"); img_args(p)
    p.add_argument("--ref-box"); p.add_argument("--min-len", type=float); p.add_argument("--orient", default="all", choices=["h", "v", "d", "all"])
    p.add_argument("--hough", action="store_true"); p.add_argument("--merge-dist", type=float, default=8.0)
    p.add_argument("--gap", type=float, default=12.0, help="max gap (px) bridged along a line"); p.add_argument("--ang-tol", type=float, default=2.0)
    p.add_argument("--top", type=int, default=60); p.add_argument("--intersections", action="store_true"); p.add_argument("--out")
    p = sub.add_parser("mark"); img_args(p)
    p.add_argument("--points", required=True); p.add_argument("--schema", default="head")
    p.add_argument("--snap", type=float, default=0.0); p.add_argument("--snap-mode", default="ink")
    p.add_argument("--ink-thresh", type=float); p.add_argument("--style"); p.add_argument("--label"); p.add_argument("--note")
    p.add_argument("--out", required=True); p.add_argument("--overlay")
    p = sub.add_parser("ratios")
    p.add_argument("marks", nargs="?")
    p.add_argument("--ref", nargs="+", help="head_height|body_height|hand_length|custom a,b|custom:a,b"); p.add_argument("--axis"); p.add_argument("--measure"); p.add_argument("--list")
    p = sub.add_parser("aggregate")
    p.add_argument("marks", nargs="+"); p.add_argument("--by", default="style"); p.add_argument("--ref"); p.add_argument("--axis")
    p.add_argument("--out"); p.add_argument("--template-out")
    p.add_argument("--vs", help="phi,silver: report each measured ratio's distance from 1.618 / 1.414 (with spread)")
    p.add_argument("--measure", help='custom measurement keys (JSON list or @file), as for `ratios --measure`')
    p = sub.add_parser("auto"); img_args(p)
    p.add_argument("--model", default="heuristic", choices=["heuristic", "vitpose"]); p.add_argument("--schema", default="head")
    p.add_argument("--download", action="store_true"); p.add_argument("--overlay")
    p = sub.add_parser("compare")
    p.add_argument("marks"); p.add_argument("--template", required=True); p.add_argument("--tol", type=float, default=0.04)
    p.add_argument("--align", default="robust", choices=["robust", "similarity", "axis"]); p.add_argument("--ref"); p.add_argument("--axis")
    sub.add_parser("doctor"); sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd is None:
        ap.print_help(); sys.exit(2)
    try:
        if a.cmd == "ratios" and a.ref:
            a.ref = a.ref[0] if len(a.ref) == 1 else f"{a.ref[0]}:{a.ref[1]}"
        if a.cmd == "selftest":
            import selftest
            emit(selftest.run())
        {"grid": cmd_grid, "lines": cmd_lines, "mark": cmd_mark, "ratios": cmd_ratios, "aggregate": cmd_aggregate,
         "auto": cmd_auto, "compare": cmd_compare, "doctor": cmd_doctor}[a.cmd](a)
    except BadInput as e:
        emit({"result": "FAIL", "problems": [dict(e.p, severity="FAIL")], "next_actions": []}, 2)


if __name__ == "__main__":
    main()
