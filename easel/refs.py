#!/usr/bin/env python3
"""Reference understanding (phase 32, section 32). References guide construction and evaluation; they never become artwork.

A REFERENCE SET is a JSON file beside the drawing: one record per reference with its provenance, sha256, role(s), subject and
view, plus the declared intentional differences. Stored data is numbers and source paths only. Pixels are read when needed and
nothing here writes a reference image into the _tools repo unless its source is Mitch's own work, an easel drawing or a refstudio
render: book pages, web images and anything watermarked stay in scratch (`REPO_COPY`, exit 2).

Every comparison is scoped by the reference's ROLE: a palette reference says nothing about shape, a pose mannequin nothing about
colour. Every construction role also needs the reference to be RELATED to the drawing. Relation comes from declared subject and
view; numeric similarity may only reject a reference, never accept one, so a shape that happens to score well cannot pull a
drawing toward it (`score_ignored`, no fixes, `REF_CHASE` when a change moved toward it).

Differences are classified: match, intentional (a declared intent covers it), consistent_style (both sides of the body agree,
so it looks like a choice: confirm it), error, or unresolved (no evidence either way). Checks do not prove a drawing is good.

  refs.py import SET PATH --role pose[,proportion] --source own|refstudio|easel|book|photo|web|unknown [--view front] [--subject-class figure]
  refs.py intent SET --family ratios --name 'head_height' --direction larger --max-delta 0.06 --reason 'anime head'
  refs.py extract SET ID | compare SET DRAWING.png [--ops O.jsonl --canvas W,H --subject-class figure --view front]
  refs.py align SET ID DRAWING.png | overlay SET ID DRAWING.png --mode onion [--out PNG] | guide SET ID [--out DIR]
  refs.py perspective IMG | judge SET BEFORE.png AFTER.png

Numbers marked `estimated` are ours, chosen against the fixtures in tests/test_refs.py; they are not measured from any source.
"""
import argparse, copy, fnmatch, hashlib, json, math, os, re, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
SCHEMA = "easel.refs/1"

# ===================================================================== provenance and roles
COPYABLE_SOURCES = ("own", "easel", "refstudio")     # brief: only Mitch's own work or refstudio output may enter the repo
SOURCES = COPYABLE_SOURCES + ("book", "photo", "web", "unknown")
BOOK_PATH = re.compile(r"(_research/|How-to-draw-books|\.pdf$)", re.I)
WATERMARK_PATH = re.compile(r"watermark|shutterstock|adobestock|gettyimages|istock|dreamstime|123rf", re.I)

# which comparison families each role is responsible for; a reference is never scored outside its roles
ROLES = {
    "pose": ("joints", "axes"), "proportion": ("ratios",), "head": ("head",), "hand": ("hand",), "anatomy": ("ratios", "head", "hand"),
    "silhouette": ("silhouette",), "perspective": ("perspective",), "palette": ("palette",), "value": ("value",), "edge": ("edge",),
    "composition": ("composition",),
    "contour": (), "design": (), "inspiration": (),   # looked at, or used as a guide layer; nothing here scores them
}
# these describe the drawn subject itself, so they need the reference to be of the same thing; the others carry over between subjects
CONSTRUCTION = {"joints", "axes", "ratios", "head", "hand", "silhouette"}

# tolerances, all estimated except `joints`, which starts from measure's default compare tolerance (0.04 head heights, measure/README.md)
TOL = {"joints": 0.035, "ratios": 0.02, "axes": 12.0, "head": 0.04, "hand": 0.10, "silhouette": 0.16, "palette": 16.0, "value": 0.12,
       "edge": 0.18, "composition": 0.14, "perspective": 0.05}
UNITS = {"joints": "stature", "ratios": "stature", "axes": "deg", "head": "head heights", "hand": "hand lengths", "silhouette": "1-IoU",
         "palette": "deltaE76", "value": "L 0..1", "edge": "fraction", "composition": "L 0..1", "perspective": "image height"}
JOINT_STYLE_RANGE = 0.12  # estimated, in stature: a stylised build moves a joint this far with the pose unchanged, so only a limb's direction or a larger shift is an error
VIEW_TOL_DEG = 25.0      # estimated: past this a 2D measurement no longer carries between views
FORESHORTENED = 0.7      # estimated: a limb shown under this fraction of its true length is measured with 1.6x the tolerance
MIN_VP_LINES = 8          # estimated: a few lines nearly meet by chance in any drawing (the Vesna portrait gave 5-line bundles); a frontal elevation or figure must not grow a false horizon
MIN_VP_SPREAD = 0.08      # estimated, fraction of the image: a finite VP needs lines from across the picture
RELATED, UNCERTAIN, UNRELATED = "related", "uncertain", "unrelated"


class RefError(Exception):
    """bad input or a refused write: becomes problems[] and exit 2"""
    def __init__(self, code, detail, fix="", where=""):
        super().__init__(detail); self.code, self.detail, self.fix, self.where = code, detail, fix, where
    def problem(self): return {"code": self.code, "where": self.where, "detail": self.detail, "fix": self.fix, "severity": "FAIL"}


def problem(code, where, detail, fix="", severity="WARN"): return {"code": code, "where": where, "detail": detail, "fix": fix, "severity": severity}


def verdict(problems, **kw):
    bad = any(p["severity"] == "FAIL" for p in problems); warn = any(p["severity"] == "WARN" for p in problems)
    out = {"tool": "easel.refs", "result": "FAIL" if bad else "WARN" if warn else "PASS", "problems": problems}
    out.update(kw); out.setdefault("next_actions", [p["fix"] for p in problems if p.get("fix")][:8])
    return out


def scratch_dir():
    d = Path(os.environ.get("REFS_SCRATCH") or (Path(tempfile.gettempdir()) / "easel_refs")); d.mkdir(parents=True, exist_ok=True); return d


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def round_all(o, n=4):
    if isinstance(o, dict): return {k: round_all(v, n) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [round_all(v, n) for v in o]
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, (float, np.floating)): return round(float(o), n)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.ndarray): return round_all(o.tolist(), n)
    return o


def resolve_provenance(path, declared=None, watermarked=False, author="", licence="", url="", note=""):
    """what this file is and may do. A declaration cannot override a path that is evidently a book or a stock image."""
    s = str(path); implied = "book" if BOOK_PATH.search(s) else None
    wm = bool(watermarked or WATERMARK_PATH.search(s))
    src = declared or implied or "unknown"
    if src not in SOURCES: raise RefError("BAD_SOURCE", f"unknown source {src!r}", f"use one of {', '.join(SOURCES)}", s)
    if implied and src in COPYABLE_SOURCES:
        raise RefError("PROVENANCE_CONFLICT", f"{s} is under a book/research path but was declared {src!r}", "declare source book; book pages stay in scratch", s)
    if wm and src in COPYABLE_SOURCES:
        raise RefError("PROVENANCE_CONFLICT", f"{s} is watermarked but was declared {src!r}", "a watermarked image is never Mitch's own; declare its real source", s)
    return {"source": src, "watermarked": wm, "copy_allowed": src in COPYABLE_SOURCES and not wm, "author": author, "licence": licence, "url": url, "note": note,
            "imported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def guard_write(out, rec):
    """every picture this module writes passes here. Scratch is always fine; inside _tools needs a copyable source."""
    o = Path(out).resolve()
    if TOOLS in o.parents and not rec.get("provenance", {}).get("copy_allowed"):
        raise RefError("REPO_COPY", f"{o} is inside _tools but {rec.get('id')} ({rec.get('provenance', {}).get('source')}) may not be copied into the repo",
                       "write to scratch (default $TMPDIR/easel_refs) and keep only numbers in the repo", str(o))
    o.parent.mkdir(parents=True, exist_ok=True)
    return o


FORBIDDEN_KEYS = {"pixels", "image", "image_data", "png", "bitmap", "raster", "thumbnail", "b64", "base64"}


def assert_numbers_only(o, where="set"):
    """stored data is numbers and paths; a picture or a long encoded blob anywhere is refused"""
    if isinstance(o, dict):
        for k, v in o.items():
            if str(k).lower() in FORBIDDEN_KEYS: raise RefError("PIXELS_IN_STORE", f"key {k!r} at {where}", "store measurements only", where)
            assert_numbers_only(v, f"{where}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o): assert_numbers_only(v, f"{where}[{i}]")
    elif isinstance(o, str) and (len(o) > 1500 or o.startswith("data:")):
        raise RefError("PIXELS_IN_STORE", f"long or encoded string at {where}", "store measurements only", where)


# ===================================================================== reference sets
class RefSet:
    """the references of one drawing. Holds no pixels."""
    def __init__(self, drawing=None, refs=None, intents=None):
        self.drawing, self.refs, self.intents = drawing or {}, refs or [], intents or []

    def __getitem__(self, rid):
        for r in self.refs:
            if r["id"] == rid: return r
        raise RefError("NO_SUCH_REF", f"no reference {rid!r}", f"ids: {[r['id'] for r in self.refs]}", rid)

    def add(self, path, role, source=None, view=None, subject=None, id=None, render_dir=None, marks=None, watermarked=False, scope=None, page=None, **prov):
        """import one reference: records where it came from and its hash; copies nothing. refstudio output is a directory or a joints.json."""
        p = Path(path).expanduser().resolve()
        if not p.exists(): raise RefError("NO_FILE", f"{p} does not exist", "pass a real image, marks JSON or refstudio folder", str(p))
        roles = [role] if isinstance(role, str) else list(role)
        bad = [r for r in roles if r not in ROLES]
        if bad or not roles: raise RefError("BAD_ROLE", f"unknown roles {bad}" if bad else "a reference needs a role", f"roles: {', '.join(ROLES)}", str(p))
        js = p if p.suffix == ".json" else p / "joints.json"
        is_rs = js.name == "joints.json" and js.exists()
        rec = {"id": id or f"r{len(self.refs) + 1}", "roles": roles, "subject": dict(subject or {}), "view": view, "scope": scope, "page": page}
        if any(r["id"] == rec["id"] for r in self.refs): raise RefError("DUP_ID", f"id {rec['id']} already used", "pick another id", rec["id"])
        if is_rs:
            d = js.parent; er = d / "easel_ref.json"
            if not er.exists(): raise RefError("NOT_REFSTUDIO", f"{d} has joints.json but no easel_ref.json", "pass a folder written by refstudio.py render", str(d))
            views = list(json.loads(js.read_text())["views"])
            view = view or views[0]
            if view not in views: raise RefError("BAD_VIEW", f"view {view!r} not in {views}", "pick a rendered view", str(d))
            rec.update(kind="refstudio", path=str(d), view=view, sha256=sha256(js), sha256_easel_ref=sha256(er), render_dir=str(Path(render_dir).resolve()) if render_dir else None)
            rec["provenance"] = resolve_provenance(d, source or "refstudio", watermarked, **prov)
            rec["subject"].setdefault("class", "figure"); rec["subject"].setdefault("generic", True)     # a mannequin stands in for whoever is posed
        elif p.suffix == ".json":
            m = json.loads(p.read_text())
            if m.get("kind") != "measure_marks": raise RefError("BAD_JSON", f"{p.name} is neither refstudio output nor measure marks", "pass joints.json or a measure mark file", str(p))
            src = m.get("source", {})
            rec.update(kind="marks", path=str(p), sha256=sha256(p), source_image=src.get("path"), source_sha256=src.get("sha256"))
            rec["provenance"] = resolve_provenance(src.get("path") or p, source, watermarked, **prov)
        else:
            with Image.open(p) as im: size = list(im.size)
            rec.update(kind="image", path=str(p), sha256=sha256(p), size=size)
            rec["provenance"] = resolve_provenance(p, source, watermarked, **prov)
        if marks: rec["marks"] = {str(k): str(Path(v).resolve()) for k, v in dict(marks).items()}
        self.refs.append(rec)
        return rec

    def intend(self, family, name="*", direction="any", max_delta=None, reason="", ref="*", region=None):
        """declare a difference as a choice. direction: larger|smaller|any is the drawing relative to the reference."""
        if direction not in ("larger", "smaller", "any"): raise RefError("BAD_INTENT", f"direction {direction}", "larger, smaller or any", family)
        if not reason: raise RefError("BAD_INTENT", "an intent needs a reason", "say why the drawing differs on purpose", family)
        it = {"family": family, "name": name, "direction": direction, "max_delta": max_delta, "reason": reason, "ref": ref, "region": region}
        self.intents.append(it); return it

    def to_json(self):
        out = {"schema": SCHEMA, "drawing": self.drawing, "refs": self.refs, "intents": self.intents}
        assert_numbers_only(out); return out

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(round_all(self.to_json()), indent=1)); return str(path)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("schema") != SCHEMA: raise RefError("BAD_SET", f"{path} is not a {SCHEMA} file", "create it with refs.py import", str(path))
        assert_numbers_only(d, str(path))
        return cls(d.get("drawing"), d.get("refs"), d.get("intents"))

    def verify(self):
        """has any source changed since import?"""
        probs = []
        for r in self.refs:
            f = Path(r["path"]) / "joints.json" if r["kind"] == "refstudio" else Path(r["path"])
            if not f.exists(): probs.append(problem("REF_MISSING", r["id"], f"{f} is gone", "re-import or restore it"))
            elif sha256(f) != r["sha256"]: probs.append(problem("REF_CHANGED", r["id"], f"{f} no longer matches its recorded sha256", "re-import it if the change is wanted", "FAIL"))
        return probs


# ===================================================================== pixels
def lab_of(rgb01):
    import cv2
    return cv2.cvtColor(np.clip(rgb01, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


def load_rgba(path):
    with Image.open(path) as im: return np.asarray(im.convert("RGBA"), np.float32) / 255.0


def over_white(rgba): return rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])


def _resized(a, scale):
    import cv2
    if scale >= 0.999: return a
    return cv2.resize(a, (max(1, round(a.shape[1] * scale)), max(1, round(a.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def subject_mask(rgba, long_side=720):
    """the drawn subject's silhouette -> (bool mask at working scale, scale, confidence 0..1, notes).
    Transparency is used when present. Otherwise background is whatever is smooth, reaches the border, and (for enclosed gaps
    such as between an arm and the body) matches the colour of the nearby background."""
    import cv2
    scale = min(1.0, long_side / max(rgba.shape[:2])); small = _resized(rgba, scale)
    a = small[..., 3]; notes = []
    if 0.02 < (a < 0.5).mean():
        m = a >= 0.5; notes.append("alpha")
    else:
        lab = lab_of(small[..., :3])
        g = sum(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3) ** 2 for c in range(3))
        g = np.sqrt(g) / 8.0
        thr = max(2.2, 2.5 * float(np.median(g)))            # Lab units per pixel, estimated: over flat paper, gradients and banding
        free = ~ndi.binary_dilation(g > thr, iterations=1)
        lab_id, n = ndi.label(free)
        rim = np.concatenate([lab_id[0], lab_id[-1], lab_id[:, 0], lab_id[:, -1]]); rim = rim[rim > 0]
        sizes = ndi.sum(free, lab_id, range(1, n + 1)) if n else []
        bg_ids = []
        if len(rim):      # a figure cropped by the frame also reaches the border, so only the longest contact seeds the background
            top = int(np.argmax(np.bincount(rim)))
            if sizes[top - 1] >= 0.005 * free.size: bg_ids = [top]
        bg = np.isin(lab_id, bg_ids) if bg_ids else np.zeros_like(free)
        if bg.any():      # other flat regions join only if they match the background inpainted around them: split backgrounds and gaps such as arm-to-body
            sigma = 0.08 * max(lab.shape[:2]); w = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), sigma) + 1e-5
            model = np.dstack([cv2.GaussianBlur(lab[..., c] * bg, (0, 0), sigma) / w for c in range(3)])
            for i in range(1, n + 1):
                if i in bg_ids or sizes[i - 1] < 0.0004 * free.size: continue
                cm = lab_id == i
                if np.median(np.linalg.norm(lab[cm] - model[cm], axis=1)) < 7.0: bg |= cm
            d = np.linalg.norm(lab - model, axis=2)       # the edge band is split at half the local background-to-subject contrast, so the outline lands on the stroke
            band = ndi.binary_dilation(bg, iterations=3) & ~bg
            bg |= band & (d < 0.5 * ndi.maximum_filter(d, 7))
        m = ~bg; notes.append("border_flood")
    lab_id, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab_id, range(1, n + 1)); m = np.isin(lab_id, [i + 1 for i, s in enumerate(sizes) if s >= max(0.0005 * m.size, 0.04 * sizes.max())])
    edge_touch = float(np.mean(np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]))) if m.any() else 1.0
    frac = float(m.mean()); conf = 1.0
    if frac < 0.004 or frac > 0.9: conf = 0.1; notes.append("implausible_area")
    elif edge_touch > 0.45: conf = 0.35; notes.append("touches_most_of_frame")
    elif edge_touch > 0.2: conf = 0.7; notes.append("touches_frame")
    return m, scale, conf, notes


def silhouette_stats(mask):
    import cv2
    ys, xs = np.nonzero(mask)
    if len(xs) < 4: return {"area_fraction": 0.0, "bbox_norm": [0, 0, 0, 0], "centroid_norm": [0, 0], "axis_angle_deg": 0, "elongation": 1, "solidity": 0, "hu": [0] * 7}
    H, W = mask.shape; c = np.array([xs.mean(), ys.mean()])
    ev, V = np.linalg.eigh(np.cov(np.vstack([xs, ys]).astype(float)))
    major = V[:, 1]; ang = math.degrees(math.atan2(-major[1], major[0]))
    ang = ((ang + 90) % 180) - 90                         # measure's convention: 0 horizontal, + rises to the right; an axis has no direction
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull_a = sum(cv2.contourArea(cv2.convexHull(c_)) for c_ in cnt) or 1.0
    hu = cv2.HuMoments(cv2.moments(mask.astype(np.uint8), True)).ravel()
    hu = [float(-math.copysign(1.0, h) * math.log10(abs(h))) if abs(h) > 1e-30 else 0.0 for h in hu]
    return {"area_fraction": float(mask.mean()), "bbox_norm": [xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H], "centroid_norm": [c[0] / W, c[1] / H],
            "axis_angle_deg": ang, "elongation": float(math.sqrt(ev[1] / max(ev[0], 1e-9))), "solidity": float(mask.sum() / hull_a), "hu": hu}


def value_stats(rgba, mask=None, levels=3):
    """value masses: posterise luminance into `levels` by multi-Otsu, report each level's share and its biggest connected masses (positions normalised)"""
    from skimage.filters import threshold_multiotsu
    rgb = over_white(rgba); s = min(1.0, 256 / max(rgb.shape[:2])); small = _resized(rgb, s)
    L = lab_of(small)[..., 0] / 100.0
    roi = np.ones_like(L, bool)
    if mask is not None:
        import cv2
        roi = cv2.resize(mask.astype(np.uint8), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    vals = L[roi]
    if vals.size < 16 or vals.max() - vals.min() < 0.02: return {"levels": [], "key": float(vals.mean()) if vals.size else 0.0, "range": 0.0, "masses": [], "grid": [], "flat": True}
    try: th = list(threshold_multiotsu(vals, classes=levels))
    except ValueError: th = [float(np.median(vals))]
    q = np.digitize(L, th); H, W = L.shape; masses = []; out_lv = []
    for lv in range(len(th) + 1):
        m = (q == lv) & roi; share = float(m.sum() / max(1, roi.sum()))
        out_lv.append({"level": lv, "share": share, "mean_L": float(L[m].mean()) if m.any() else 0.0})
        lab_id, n = ndi.label(m)
        if not n: continue
        sizes = ndi.sum(m, lab_id, range(1, n + 1))
        for i in np.argsort(-sizes)[:4]:
            if sizes[i] / roi.sum() < 0.015: continue
            ys, xs = np.nonzero(lab_id == i + 1)
            masses.append({"level": lv, "share": float(sizes[i] / roi.sum()), "centroid_norm": [float(xs.mean() / W), float(ys.mean() / H)], "bbox_norm": [xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]})
    masses.sort(key=lambda d: -d["share"])
    return {"levels": out_lv, "thresholds": th, "key": float(vals.mean()), "range": float(np.percentile(vals, 98) - np.percentile(vals, 2)), "masses": masses[:10], "grid": _grid(L)}


def _grid(L, n=6):
    H, W = L.shape
    return [[float(L[i * H // n:(i + 1) * H // n, j * W // n:(j + 1) * W // n].mean()) for j in range(n)] for i in range(n)]


def palette_stats(rgba, mask=None, k=6):
    """dominant colours by k-means in Lab. warm_fraction: hue angle in the yellow-red half, estimated (Lab, not the PCCS circle of DATA/master_color/rules.json)"""
    import cv2
    rgb = over_white(rgba); s = min(1.0, 256 / max(rgb.shape[:2])); small = _resized(rgb, s); lab = lab_of(small)
    if mask is not None:
        roi = cv2.resize(mask.astype(np.uint8), (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool); pts = lab[roi]
    else: pts = lab.reshape(-1, 3)
    if len(pts) < k: return {"swatches": [], "chroma": 0.0, "key": 0.0, "warm_fraction": 0.0}
    cv2.setRNGSeed(7)
    k = min(k, len(np.unique(np.round(pts).astype(np.int16), axis=0)))
    _, labs, cen = cv2.kmeans(pts.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(labs.ravel(), minlength=k) / len(pts); order = np.argsort(-w)
    sw = []
    for i in order:
        rgb_ = cv2.cvtColor(cen[i].reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(3)
        sw.append({"lab": cen[i].tolist(), "weight": float(w[i]), "hex": "#%02x%02x%02x" % tuple(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb_)})
    chroma = np.hypot(pts[..., 1], pts[..., 2]); hue = np.degrees(np.arctan2(pts[..., 2], pts[..., 1]))
    return {"swatches": sw, "chroma": float(chroma.mean()), "key": float(pts[..., 0].mean() / 100.0), "warm_fraction": float((((hue > -45) & (hue < 115)) & (chroma > 8)).mean())}


def edge_stats(rgba, mask=None, target_h=800):
    """edge treatment measured at a common subject height: how sharp edges are, how often the outline is lost, and the line weight"""
    import cv2
    from skimage.morphology import skeletonize
    rgb = over_white(rgba); H, W = rgb.shape[:2]; box = (0, 0, W, H); m_full = None
    if mask is not None:
        m_full = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        ys, xs = np.nonzero(m_full)
        if len(xs): box = (max(0, xs.min() - 4), max(0, ys.min() - 4), min(W, xs.max() + 5), min(H, ys.max() + 5))
    crop = rgb[box[1]:box[3], box[0]:box[2]]; s = target_h / max(1, crop.shape[0]); s = min(s, 4.0)
    crop = cv2.resize(crop, (max(8, round(crop.shape[1] * s)), max(8, round(crop.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR); crop = np.clip(crop, 0, 1)
    L = lab_of(crop)[..., 0] / 100.0
    G = cv2.magnitude(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)) / 4.0     # about the per-pixel rise: 1.0 = a step across one pixel
    span = ndi.maximum_filter(L, 11) - ndi.minimum_filter(L, 11)
    cand = (span > 0.08) & (G == ndi.maximum_filter(G, 3)) & (G > 0.02)
    sharp = G[cand] / (span[cand] + 1e-4)
    if sharp.size < 20: return {"hard_fraction": 0.0, "soft_fraction": 0.0, "median_sharpness": 0.0, "edge_density": 0.0, "line_width_rel": 0.0, "line_width_cv": 0.0, "lost_fraction": 0.0, "n_edge_pixels": int(sharp.size)}
    out = {"hard_fraction": float((sharp > 0.55).mean()), "soft_fraction": float((sharp < 0.22).mean()), "median_sharpness": float(np.median(sharp)), "edge_density": float(cand.mean()), "n_edge_pixels": int(sharp.size)}
    rgb8 = (crop * 255).astype(np.uint8); from_measure = _measure(); lum8 = from_measure.lum(rgb8)
    lo, med = float(np.percentile(lum8, 2)), float(np.median(lum8))                   # width is read at half height of the stroke, not at measure's darker ink threshold
    ink, _ = from_measure.ink_mask(rgb8, min(lo + 95.0, (lo + med) / 2.0))
    d = ndi.distance_transform_edt(ink); thick = 0.02 * crop.shape[0]             # estimated: wider than 4% of the subject height is a filled black, not a line
    if (d > thick).any(): ink = ink & ~ndi.binary_dilation(d > thick, iterations=int(thick) + 2)
    skel = skeletonize(ink); d = ndi.distance_transform_edt(ink)
    ridge = skel & (d >= 0.6 * ndi.maximum_filter(d, 13)) & (d >= 1.0)           # staircase edges grow skeleton spurs; only the stroke's own ridge carries its width
    w = np.maximum(2 * d[ridge] - 0.5, 1.0) if ridge.any() else np.zeros(1)
    out.update({"line_width_rel": float(np.median(w) / crop.shape[0] * 1000.0), "line_width_cv": float(w.std() / max(w.mean(), 1e-6)), "ink_fraction": float(ink.mean())})
    lost = 0.0
    if m_full is not None:
        m = cv2.resize(m_full[box[1]:box[3], box[0]:box[2]].astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        ring_out = ndi.binary_dilation(m, iterations=7) & ~ndi.binary_dilation(m, iterations=2)
        bound = m & ~ndi.binary_erosion(m, iterations=1)
        if bound.any() and ring_out.any():
            near_out = ndi.gaussian_filter((L * ring_out).astype(np.float32), 5) / (ndi.gaussian_filter(ring_out.astype(np.float32), 5) + 1e-4)
            near_in = ndi.gaussian_filter((L * (m & ~bound)).astype(np.float32), 5) / (ndi.gaussian_filter((m & ~bound).astype(np.float32), 5) + 1e-4)
            lost = float((np.abs(near_out - near_in)[bound] < 0.06).mean())
    out["lost_fraction"] = lost
    return out


def _measure():
    d = str(TOOLS / "measure")
    if d not in sys.path: sys.path.insert(0, d)
    import measure as M
    return M


# ===================================================================== perspective
def _homog(seg): return np.cross([seg[0], seg[1], 1.0], [seg[2], seg[3], 1.0])


def _vp_error(v, segs):
    """angle (deg) between each segment and the line from its midpoint to v; v is homogeneous, w~0 = a direction"""
    mid = (segs[:, :2] + segs[:, 2:]) / 2; d = segs[:, 2:] - segs[:, :2]
    if abs(v[2]) > 1e-9: to = v[:2] / v[2] - mid
    else: to = np.tile(v[:2], (len(segs), 1))
    a = np.arctan2(d[:, 1], d[:, 0]) - np.arctan2(to[:, 1], to[:, 0]); a = (a + np.pi / 2) % np.pi - np.pi / 2
    return np.abs(np.degrees(a))


def _refit_vp(segs):
    """least squares VP of the segments (smallest singular vector of length-weighted line equations)"""
    L = np.array([_homog(s) for s in segs]); L /= np.linalg.norm(L[:, :2], axis=1, keepdims=True) + 1e-9
    w = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) ** 0.5
    return np.linalg.svd(L * w[:, None])[2][-1]


def analyze_perspective(path_or_rgb, min_len=None, max_vps=3, seed=5):
    """vanishing points from ruled lines. An image with too few straight lines answers `none`: it never invents a horizon."""
    M = _measure()
    if isinstance(path_or_rgb, (str, Path)):
        rgb = (over_white(load_rgba(path_or_rgb)) * 255).astype(np.uint8)
    else: rgb = path_or_rgb
    H, W = rgb.shape[:2]; lines, _, _ = M.detect_lines(rgb, (0, 0, W, H), min_len=min_len or max(24.0, 0.05 * math.hypot(W, H)))
    if len(lines) < 6: return {"type": "none", "vanishing_points": [], "n_lines": len(lines), "confidence": 0.0, "horizon": None, "note": "too few straight lines to read perspective"}
    norm = float(max(W, H)); centre = np.array([W / 2, H / 2])                      # fit in centred, unit-scale coordinates: the line equations stay well conditioned
    segs = (np.array([[*l["p1"], *l["p2"]] for l in lines], float) - np.r_[centre, centre]) / norm; rng = np.random.default_rng(seed); keep = np.ones(len(segs), bool); vps = []
    for _ in range(max_vps):
        idx = np.nonzero(keep)[0]
        if len(idx) < 3: break
        best, best_in = None, None; hom = np.array([_homog(s) for s in segs[idx]])
        for _t in range(600):
            a, b = rng.choice(len(idx), 2, replace=False); v = np.cross(hom[a], hom[b])
            if np.abs(v).max() < 1e-12: continue
            inl = _vp_error(v, segs[idx]) < 1.2      # estimated: degrees
            if best_in is None or inl.sum() > best_in.sum(): best, best_in = v, inl
        if best_in is None or best_in.sum() < 3: break
        v = _refit_vp(segs[idx[best_in]]); inl = _vp_error(v, segs[idx]) < 1.2
        if inl.sum() >= 3: v = _refit_vp(segs[idx[inl]]); inl = _vp_error(v, segs[idx]) < 1.2
        keep[idx[inl]] = False; d = v[:2] / (v[2] if abs(v[2]) > 1e-9 else 1e-9)
        infinite = np.hypot(*d) > 20.0
        ang = math.degrees(math.atan2(-v[1], v[0])) if infinite else None
        support = segs[idx[inl]]; mids = (support[:, :2] + support[:, 2:]) / 2
        spread = float(np.std(_bundle_spread(mids, d)))
        vps.append({"spread": spread, "xy": None if infinite else (d * norm + centre).tolist(), "direction_deg": ang, "n_lines": int(inl.sum()), "rms_deg": float(np.sqrt(np.mean(_vp_error(v, segs[idx][inl]) ** 2)))})
    vps = [v for v in vps if v["n_lines"] >= (3 if v["xy"] is None else MIN_VP_LINES) and (v["xy"] is None or v.pop("spread", 1.0) >= MIN_VP_SPREAD)]
    for v in vps: v.pop("spread", None)
    if not vps: return {"type": "none", "vanishing_points": [], "n_lines": len(lines), "confidence": 0.0, "horizon": None, "note": "lines found but none converge"}
    def is_vert(v):
        if v["xy"] is None: return abs(abs(v["direction_deg"]) % 180 - 90) < 20
        dx, dy = v["xy"][0] - W / 2, v["xy"][1] - H / 2
        return abs(dy) > 1.2 * H and abs(dx) < abs(dy) * 0.5
    verts = [v for v in vps if is_vert(v)]; others = [v for v in vps if v not in verts]
    finite = [v for v in others if v["xy"] is not None]
    horizon = None
    if len(finite) >= 2:
        a, b = sorted(finite, key=lambda v: v["xy"][0])[:2]; slope = (b["xy"][1] - a["xy"][1]) / (b["xy"][0] - a["xy"][0] + 1e-9)
        horizon = {"y_at_center": a["xy"][1] + slope * (W / 2 - a["xy"][0]), "tilt_deg": math.degrees(math.atan(-slope))}
    elif len(finite) == 1: horizon = {"y_at_center": finite[0]["xy"][1], "tilt_deg": 0.0}
    n_in = sum(v["n_lines"] for v in vps)
    typ = {0: "parallel", 1: "one_point", 2: "two_point"}.get(len(finite), "two_point")
    if len(finite) and any(v["xy"] is not None for v in verts): typ = "three_point"
    conf = min(1.0, n_in / 16.0) * (0.5 + 0.5 * n_in / max(len(lines), 1))
    if horizon: horizon["y_norm"] = horizon["y_at_center"] / H
    out = {"type": typ, "vanishing_points": vps, "n_lines": len(lines), "confidence": conf, "horizon": horizon, "size": [W, H]}
    out["vertical_vanishing_point"] = bool(verts)
    return out


def _bundle_spread(mids, vp):
    """how far apart the lines of a bundle sit, measured across the direction to the VP: lines bunched in one place do not locate a vanishing point"""
    u = vp - mids.mean(0); u = u / (np.linalg.norm(u) + 1e-9); n = np.array([-u[1], u[0]])
    return (mids - mids.mean(0)) @ n


def refstudio_camera(view):
    """the render's true projection from its joints (DLT over 3D<->2D pairs): horizon, focal length in pixels, camera height. Numbers, not an estimate from lines."""
    from scipy.linalg import rq
    X, x = [], []
    for j in view["joints"].values():
        for e in ("head", "tail"):
            X.append(j[e]["world"]); x.append(j[e]["xy"])
    X = np.array(X, float); x = np.array(x, float); W, H = view["size"]
    mx, sx = X.mean(0), X.std() + 1e-9; mu, su = x.mean(0), x.std() + 1e-9
    Xn = (X - mx) / sx; xn = (x - mu) / su; A = []
    for (Xi, Yi, Zi), (u, v) in zip(Xn, xn):
        A.append([Xi, Yi, Zi, 1, 0, 0, 0, 0, -u * Xi, -u * Yi, -u * Zi, -u]); A.append([0, 0, 0, 0, Xi, Yi, Zi, 1, -v * Xi, -v * Yi, -v * Zi, -v])
    P = np.linalg.svd(np.array(A))[2][-1].reshape(3, 4)
    Tu = np.array([[1 / su, 0, -mu[0] / su], [0, 1 / su, -mu[1] / su], [0, 0, 1.0]]); TX = np.eye(4); TX[:3, :3] /= sx; TX[:3, 3] = -mx / sx
    P = np.linalg.inv(Tu) @ P @ TX
    pr = (P @ np.c_[X, np.ones(len(X))].T).T; rms = float(np.sqrt(np.mean(np.sum((pr[:, :2] / pr[:, 2:] - x) ** 2, axis=1))))
    K, R_ = rq(P[:3, :3]); K = K / K[2, 2]
    C = -np.linalg.solve(P[:3, :3], P[:3, 3])
    l = np.cross(P[:3, 0], P[:3, 1])                    # the image of the world's horizontal plane at infinity
    y_c = -(l[0] * W / 2 + l[2]) / l[1] if abs(l[1]) > 1e-12 else None
    tilt = math.degrees(math.atan(l[0] / l[1])) if abs(l[1]) > 1e-12 else 90.0
    return {"horizon": {"y_at_center": y_c, "tilt_deg": tilt, "y_norm": y_c / H if y_c is not None else None}, "focal_px": float(abs(K[0, 0])), "camera_world": C.tolist(), "camera_height_m": float(C[2]),
            "reprojection_rms_px": rms, "type": "camera", "confidence": 1.0 if rms < 2.0 else 0.4, "size": [W, H]}


# ===================================================================== landmarks
DOLL_LR = ("sh", "el", "wr", "hd", "hip", "kn", "an", "toe")
LEGS = ("hip", "kn", "an", "toe")
BONES = [("upper_arm", "sh", "el"), ("forearm", "el", "wr"), ("hand", "wr", "hd"), ("thigh", "hip", "kn"), ("shin", "kn", "an"), ("foot", "an", "toe")]
FORESHORT_BONES = {"upper_arm": ("upperarm01", "lowerarm01"), "forearm": ("lowerarm01", "wrist"), "thigh": ("upperleg01", "lowerleg01"), "shin": ("lowerleg01", "foot")}


def other(s): return "R" if s == "L" else "L"


def doll_from_refstudio(er):
    """easel_ref n/f mean nearer/farther the camera; canonical names use the character's L/R so they compare across files"""
    out = {}
    for k, v in er["doll_joints"].items():
        if k[-2:] in ("_n", "_f"):
            base = k[:-2]; near = er["near_leg"] if base in LEGS else er["near_arm"]
            out[f"{base}_{near if k.endswith('_n') else other(near)}"] = [float(v[0]), float(v[1])]
        else: out[k] = [float(v[0]), float(v[1])]
    return out


def doll_from_figure(J, facing=1):
    """portrait yaw + turns the face to the viewer's right, refstudio camera yaw + to the viewer's left: pass yaw=-portrait_yaw for a portrait drawing.
    easel figure limbs: `n` is image-left = the character's R on a front-facing figure (examples/kai/gen_kai5.py, facing 1)"""
    n_side = "R" if facing >= 0 else "L"; out = {}
    for k, v in J.items():
        if k[-2:] in ("_n", "_f"): out[f"{k[:-2]}_{n_side if k.endswith('_n') else other(n_side)}"] = [float(v[0]), float(v[1])]
        else: out[k] = [float(v[0]), float(v[1])]
    return out


class Pic:
    """one image or pose under comparison: lazily loaded pixels plus landmark sets by family. Never serialised."""
    def __init__(self, path=None, subject=None, view=None, yaw=None, marks=None, name=""):
        self.path = str(path) if path else None; self.subject = dict(subject or {}); self.view = view; self.yaw = yaw; self.name = name
        self.props = {}; self.doll = None; self.head = None; self.hands = {}; self.foreshort = {}; self.camera = None; self.tips = {}; self.visible = {}
        self._rgba = None; self._sil = None; self.rec = None
        for k, v in (marks or {}).items(): self.add_marks(v, k)

    @property
    def rgba(self):
        if self._rgba is None:
            if not self.path: raise RefError("NO_PIXELS", f"{self.name or 'source'} has no image", "render it, or pass render_dir for refstudio", self.name)
            self._rgba = load_rgba(self.path)
        return self._rgba

    def has_pixels(self): return self.path is not None and Path(self.path).exists()

    def size(self):
        if self._rgba is not None: return self._rgba.shape[1], self._rgba.shape[0]
        with Image.open(self.path) as im: return im.size

    def silhouette(self):
        if self._sil is None: self._sil = subject_mask(self.rgba)
        return self._sil

    def add_marks(self, path, key=None):
        M = _measure()
        try: d = M.load_marks(path)
        except M.BadInput as e: raise RefError("BAD_MARKS", str(e), "pass a file written by measure.py mark", str(path))
        pts = {k: [float(v[0]), float(v[1])] for k, v in d["points"].items()}
        sch = d.get("schema"); key = key or sch
        if key == "head": self.head = pts
        elif key.startswith("hand"): self.hands[key.split(".")[1] if "." in key else "R"] = pts
        elif key in ("body", "doll"): self.doll = {**(self.doll or {}), **body_marks_to_doll(pts)}
        else: raise RefError("BAD_MARKS", f"cannot use a {sch} marks file as {key!r}", "use key head, doll, hand.L or hand.R", str(path))


def body_marks_to_doll(p):
    """measure's body schema, whose _l/_r are IMAGE sides; on a front view image-left is the character's R"""
    pairs = {"sh": "sh", "el": "el", "wr": "wr", "hip_j": "hip", "knee": "kn", "ankle": "an"}; out = {}
    for k in ("crown", "pelvis"):
        if k in p: out[k] = p[k]
    if "neck_base" in p: out["neck"] = p["neck_base"]
    for a, b in pairs.items():
        for src, dst in (("l", "R"), ("r", "L")):
            if f"{a}_{src}" in p: out[f"{b}_{dst}"] = p[f"{a}_{src}"]
    return out


def pic_from_ref(rec):
    """the Pic for a stored reference; loads its numbers and locates any render"""
    p = Pic(subject=rec.get("subject"), view=rec.get("view"), name=rec["id"]); p.rec = rec
    if rec["kind"] == "image": p.path = rec["path"]
    elif rec["kind"] == "marks":
        p.add_marks(rec["path"]); p.path = rec.get("source_image") if rec.get("source_image") and Path(rec["source_image"]).exists() else None
    else:
        d = Path(rec["path"]); er = json.loads((d / "easel_ref.json").read_text())[rec["view"]]
        jr = json.loads((d / "joints.json").read_text())["views"][rec["view"]]
        p.doll = doll_from_refstudio(er); p.yaw = float(er["facing"]["yaw_deg"]); p.camera = refstudio_camera(jr); p.subject.setdefault("view_label", er["facing"]["label"])
        for side in ("L", "R"):
            h = er["hands"].get(side)
            if h:
                p.hands[side] = {k: [float(v[0]), float(v[1])] for k, v in h["points"].items()}; p.visible[side] = h.get("visible", {}); p.tips[side] = h.get("tips_near_to_far")
        p.foreshort = foreshortening(jr, p.camera); p.props = {k: {"a": v["a"], "b": v["b"], "angle_deg": _ang(v["a"], v["b"])} for k, v in (jr.get("props") or {}).items()}
        for base in [rec.get("render_dir"), str(d)]:
            if base and (Path(base) / f"{rec['view']}.ref.png").exists(): p.path = str(Path(base) / f"{rec['view']}.ref.png"); break
    for k, v in (rec.get("marks") or {}).items(): p.add_marks(v, k)
    return p


def foreshortening(jv, cam):
    """2D length over 3D length at that bone's depth, per limb: under 1 means the limb points toward or away from the camera"""
    f = cam["focal_px"]; J = jv["joints"]; out = {}
    for name, (a, b) in FORESHORT_BONES.items():
        for s in ("L", "R"):
            A, B = J.get(f"{a}.{s}"), J.get(f"{b}.{s}")
            if not A or not B: continue
            d3 = np.linalg.norm(np.array(A["head"]["world"]) - B["head"]["world"]); depth = (A["head"]["depth"] + B["head"]["depth"]) / 2
            d2 = np.linalg.norm(np.array(A["head"]["xy"]) - B["head"]["xy"])
            if d3 > 1e-6: out[f"{name}_{s}"] = float(min(1.0, d2 / (d3 * f / depth)))
    return out


def replay_anchors(ops_path, canvas):
    """replay a drawing's ops only to read its anchors. No pixels are kept."""
    import core, ops as OPS
    st = core.State({"w": float(canvas[0]), "h": float(canvas[1]), "ppu": 2.0, "seed": 1})
    n = 0
    with open(ops_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            OPS.apply(st, json.loads(line), f"op{n}"); n += 1
    return {k: (float(v[0]), float(v[1])) for k, v in st.anchors.items()}, {k: v for k, v in st.dolls.items()}


HEAD_ANCHORS = {"crown": "crown", "chin": "chin", "hairline": "hairline", "brow_l": "brow_l", "brow_r": "brow_r", "eye_l.outer": "eye_l_out", "eye_l.inner": "eye_l_in", "eye_r.outer": "eye_r_out",
                "eye_r.inner": "eye_r_in", "eye_l": "eye_l_c", "eye_r": "eye_r_c", "eye_l.top": "eye_l_top", "eye_l.bottom": "eye_l_bot", "eye_r.top": "eye_r_top", "eye_r.bottom": "eye_r_bot",
                "nose_tip": "nose", "mouth_l": "mouth_l", "mouth_r": "mouth_r", "mouth_c": "mouth_c", "jaw_l": "jaw_l", "jaw_r": "jaw_r", "cheek_l": "cheek_l", "cheek_r": "cheek_r",
                "ear_r.top": "ear_r_top", "ear_r.bottom": "ear_r_bot", "neck_l": "neck_l", "neck_r": "neck_r"}


def drawing_pic(png, ops=None, canvas=None, figure=None, subject=None, view=None, yaw=None, facing=1, marks=None):
    """a rendered drawing with landmarks read from its op log when that is given. subject {"name":..,"class":..} and view are declared by the caller."""
    p = Pic(png, subject=subject, view=view, yaw=yaw, name="drawing")
    if ops:
        if not canvas: raise RefError("NO_CANVAS", "ops without canvas size", "pass canvas=(w,h) in drawing units", str(ops))
        A, dolls = replay_anchors(ops, canvas)
        W, _ = p.size(); k = W / float(canvas[0])
        names = sorted({a.split(".")[1] for a in A if a.startswith("fig.")})
        name = figure or (names[0] if names else None)
        if name:
            J = {a.split(".", 2)[2]: [v[0] * k, v[1] * k] for a, v in A.items() if a.startswith(f"fig.{name}.")}
            p.doll = doll_from_figure(J, facing)
        hname = name if name and any(a.startswith(f"head.{name}.") for a in A) else next((a.split(".")[1] for a in sorted(A) if a.startswith("head.")), None)
        hd = {HEAD_ANCHORS[a.split(".", 2)[2]]: [v[0] * k, v[1] * k] for a, v in A.items() if hname and a.startswith(f"head.{hname}.") and a.split(".", 2)[2] in HEAD_ANCHORS}
        if len(hd) >= 2 and "crown" in hd and "chin" in hd: p.head = hd
        for sd in ("L", "R"):       # the hand op's 21 points (handlers/hands.py); names are MediaPipe-style, as cmp_hand reads them
            h21 = {a.split(".", 2)[2]: [v[0] * k, v[1] * k] for a, v in A.items() if a.startswith(f"hand21.{sd}.")}
            if len(h21) >= 4 and sd not in p.hands: p.hands[sd] = h21
    for kk, v in (marks or {}).items(): p.add_marks(v, kk)
    return p


# ===================================================================== doll measures
def _d(a, b): return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def stature(P):
    if "crown" not in P or "an_L" not in P or "an_R" not in P: return None
    return _d(P["crown"], ((P["an_L"][0] + P["an_R"][0]) / 2, (P["an_L"][1] + P["an_R"][1]) / 2))


def doll_ratios(P):
    """limb lengths and widths in units of stature (crown to the point between the ankles)"""
    st = stature(P); out = {}
    if not st: return out
    if "crown" in P and "head_c" in P: out["head_height"] = 2 * _d(P["crown"], P["head_c"]) / st
    if "neck" in P and "pelvis" in P: out["torso"] = _d(P["neck"], P["pelvis"]) / st
    for nm, a, b in (("shoulder_width", "sh_L", "sh_R"), ("hip_width", "hip_L", "hip_R")):
        if a in P and b in P: out[nm] = _d(P[a], P[b]) / st
    for nm, a, b in BONES:
        for s in "LR":
            if f"{a}_{s}" in P and f"{b}_{s}" in P: out[f"{nm}_{s}"] = _d(P[f"{a}_{s}"], P[f"{b}_{s}"]) / st
    return out


def _ang(a, b): return math.degrees(math.atan2(-(b[1] - a[1]), b[0] - a[0]))


def doll_axes(P):
    """major axes in screen degrees (0 = right, + = up). Direction is part of the pose, so these are not folded to 180."""
    out = {}
    for nm, a, b in (("spine", "pelvis", "neck"), ("head_axis", "neck", "crown"), ("shoulder_line", "sh_R", "sh_L"), ("hip_line", "hip_R", "hip_L")):
        if a in P and b in P: out[nm] = _ang(P[a], P[b])
    for nm, a, b in BONES:
        if nm in ("hand", "foot"): continue
        for s in "LR":
            if f"{a}_{s}" in P and f"{b}_{s}" in P: out[f"{nm}_{s}"] = _ang(P[f"{a}_{s}"], P[f"{b}_{s}"])
    return out


def wrap180(a): return (a + 180.0) % 360.0 - 180.0


def similarity_fit(src, dst, robust_tol=None, min_keep=4):
    """src->dst similarity; with robust_tol the worst point is dropped until the rest fit (measure's approach: one bad mark is isolated instead of smeared)"""
    M = _measure(); src, dst = np.asarray(src, float), np.asarray(dst, float); keep = list(range(len(src)))
    while True:
        s, R_, t = M.umeyama(src[keep], dst[keep], True); e = np.linalg.norm((s * (R_ @ src[keep].T)).T + t - dst[keep], axis=1)
        if robust_tol is None or e.max() <= robust_tol or len(keep) <= max(min_keep, int(0.6 * len(src))): break
        keep.pop(int(np.argmax(e)))
    return s, R_, t, keep


def transform_dict(s, R_, t, method, keep=None, n=None, rmse=None, flip=False):
    A = (s * R_).tolist(); return {"matrix": [[A[0][0], A[0][1], float(t[0])], [A[1][0], A[1][1], float(t[1])]], "scale": float(s), "rotate_deg": -math.degrees(math.atan2(R_[1, 0], R_[0, 0])), "flip": bool(flip), "method": method, "n_used": len(keep) if keep is not None else n, "rmse_px": rmse}


def apply_transform(T, pts):
    m = np.array(T["matrix"], float); pts = np.asarray(pts, float)
    return (m[:, :2] @ pts.T).T + m[:, 2]


def manual_transform(scale=1.0, rotate_deg=0.0, translate=(0, 0), about=(0, 0), flip=False):
    """+ rotate_deg is counter-clockwise on screen, as in measure; the reported rotate_deg uses the same sign"""
    a = math.radians(-rotate_deg); R_ = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    if flip: R_ = R_ @ np.diag([-1.0, 1.0])
    ab = np.asarray(about, float); t = ab + np.asarray(translate, float) - scale * R_ @ ab
    return transform_dict(scale, R_, t, "manual", n=0, flip=flip)


def align_landmarks(draw_pts, ref_pts, robust=True):
    """ref -> drawing pixels from the landmarks both share"""
    com = sorted(set(draw_pts) & set(ref_pts))
    if len(com) < 3: raise RefError("TOO_FEW_LANDMARKS", f"{len(com)} shared landmarks", "mark at least 3 of the same points on both", "align")
    src = np.array([ref_pts[k] for k in com], float); dst = np.array([draw_pts[k] for k in com], float)
    span = np.linalg.norm(dst.max(0) - dst.min(0)) + 1e-6
    s, R_, t, keep = similarity_fit(src, dst, robust_tol=0.03 * span if robust else None)
    e = np.linalg.norm((s * (R_ @ src.T)).T + t - dst, axis=1)
    out = transform_dict(s, R_, t, "landmarks", keep=keep, rmse=float(np.sqrt((e[keep] ** 2).mean())))
    out["shared"] = com; out["dropped"] = [com[i] for i in range(len(com)) if i not in keep]
    return out


def _warp_nn(mask, m, size):
    import cv2
    return cv2.warpAffine(mask.astype(np.uint8), np.array(m, np.float32), size, flags=cv2.INTER_NEAREST).astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def align_silhouettes(draw_mask, ref_mask, allow_flip=False, rot_range=25.0):
    """ref mask -> drawing mask. Moments give the start; a coarse grid then coordinate descent maximise IoU. Masks are at their own scales: the result maps ref mask pixels to drawing mask pixels."""
    import cv2
    def info(m):
        ys, xs = np.nonzero(m); C = np.array([xs.mean(), ys.mean()]); ev, V = np.linalg.eigh(np.cov(np.vstack([xs, ys]).astype(float)))
        return C, math.sqrt(m.sum()), math.degrees(math.atan2(V[1, 1], V[0, 1])) % 180.0
    k = 256.0 / max(draw_mask.shape); kr = 256.0 / max(ref_mask.shape)
    D = cv2.resize(draw_mask.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST).astype(bool)
    F = cv2.resize(ref_mask.astype(np.uint8), None, fx=kr, fy=kr, interpolation=cv2.INTER_NEAREST).astype(bool)
    Cd, ad, angd = info(D); Cf, af, angf = info(F); size = (D.shape[1], D.shape[0]); best = (-1, None)
    def mat(s, rot, flip, dx, dy):
        a = math.radians(rot); R_ = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        if flip: R_ = R_ @ np.diag([-1.0, 1.0])
        return np.c_[s * R_, Cd + np.array([dx, dy]) - s * R_ @ Cf]
    s0 = ad / af; fl = [False, True] if allow_flip else [False]
    for flip in fl:
        ang0 = angd - (180.0 - angf if flip else angf)
        for base in (ang0, ang0 + 180.0, 0.0):
            for dr in np.arange(-rot_range, rot_range + 0.1, 2.5):
                for ds in (0.85, 0.92, 1.0, 1.08, 1.16):
                    m = mat(s0 * ds, base + dr, flip, 0, 0); v = iou(D, _warp_nn(F, m, size))
                    if v > best[0]: best = (v, (s0 * ds, base + dr, flip, 0.0, 0.0))
    s_, r_, flip, dx, dy = best[1]; steps = [0.03, 2.0, 2.0]
    for _ in range(4):
        improved = True
        while improved:
            improved = False
            for what, st_ in zip(("s", "r", "t"), steps):
                cands = [(s_ * (1 + st_), r_, dx, dy), (s_ * (1 - st_), r_, dx, dy)] if what == "s" else [(s_, r_ + st_, dx, dy), (s_, r_ - st_, dx, dy)] if what == "r" else [(s_, r_, dx + st_, dy), (s_, r_, dx - st_, dy), (s_, r_, dx, dy + st_), (s_, r_, dx, dy - st_)]
                for c in cands:
                    v = iou(D, _warp_nn(F, mat(c[0], c[1], flip, c[2], c[3]), size))
                    if v > best[0] + 1e-5: best = (v, (c[0], c[1], flip, c[2], c[3])); s_, r_, dx, dy = c; improved = True
        steps = [x / 2 for x in steps]
    m = mat(s_, r_, flip, dx, dy)
    scale_fix = np.diag([1 / k, 1 / k]); A = scale_fix @ m[:, :2] @ np.diag([kr, kr]); t = scale_fix @ m[:, 2]
    sc = math.sqrt(abs(np.linalg.det(A)))
    Rm = A / sc
    return {"matrix": [[float(A[0, 0]), float(A[0, 1]), float(t[0])], [float(A[1, 0]), float(A[1, 1]), float(t[1])]], "scale": float(sc), "rotate_deg": float(-math.degrees(math.atan2(Rm[1, 0], Rm[0, 0]))), "flip": bool(flip), "method": "silhouette", "iou": float(best[0])}


def align(drawing, ref, method="auto", allow_flip=False):
    """-> transform dict mapping reference pixels to drawing pixels. Alignment moves nothing; it only says how the two sit together."""
    if method in ("auto", "landmarks"):
        for a, b in ((drawing.doll, ref.doll), (drawing.head, ref.head)):
            if a and b and len(set(a) & set(b)) >= 3: return align_landmarks(a, b)
        if method == "landmarks": raise RefError("TOO_FEW_LANDMARKS", "no landmark set shared with this reference", "mark points on both, or align by silhouette", ref.name)
    dm, ds, dc, _ = drawing.silhouette(); rm, rs, rc, _ = ref.silhouette()
    t = align_silhouettes(dm, rm, allow_flip=allow_flip)
    A = np.array(t["matrix"], float); A[:, :2] = A[:, :2] * (rs / ds); A[:, 2] = A[:, 2] / ds   # mask pixels back to source pixels
    t["matrix"] = A.tolist(); t["scale"] = float(t["scale"] * rs / ds); t["silhouette_confidence"] = min(dc, rc)
    return t


# ===================================================================== overlays (scratch by default, guarded)
def _to8(a): return (np.clip(a, 0, 1) * 255).astype(np.uint8)


def overlay(drawing, ref, transform, mode="onion", opacity=0.5, out=None, crop=None, zoom=1, landmarks=True):
    """transparency overlays, always a picture for reading, never content for a drawing. mode: blend, onion (drawing red, reference cyan), difference, checker, edges (reference edges over the drawing)."""
    import cv2
    rec = ref.rec or {"id": "ref", "provenance": {"copy_allowed": False}}
    out = guard_write(out or scratch_dir() / f"overlay_{rec.get('id')}_{mode}.png", rec)
    A = over_white(drawing.rgba); B = over_white(ref.rgba); H, W = A.shape[:2]
    Bw = cv2.warpAffine(B, np.array(transform["matrix"], np.float32), (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1))
    gA = lab_of(A)[..., 0][..., None] / 100.0; gB = lab_of(Bw)[..., 0][..., None] / 100.0
    if mode == "blend": im = A * (1 - opacity) + Bw * opacity
    elif mode == "onion": im = np.dstack([gB[..., 0], gA[..., 0], gA[..., 0]])       # the drawing's darks print red, the reference's cyan; where both are dark, near black
    elif mode == "difference": im = 1 - np.abs(A - Bw).max(axis=2, keepdims=True).repeat(3, axis=2)
    elif mode == "checker":
        n = 16; yy, xx = np.indices((H, W)); c = (((xx * n // W) + (yy * n // H)) % 2)[..., None]; im = A * c + Bw * (1 - c)
    elif mode == "edges":
        e = cv2.Canny(_to8(gB[..., 0]), 50, 130)[..., None].astype(np.float32) / 255.0
        im = gA.repeat(3, axis=2) * (1 - e) + e * np.array([0.0, 0.75, 1.0])
    else: raise RefError("BAD_MODE", mode, "blend, onion, difference, checker or edges", "overlay")
    pm = Image.fromarray(_to8(im)).convert("RGB")
    if landmarks:
        dr = ImageDraw.Draw(pm); r = max(3, W // 300); w = max(1, W // 800)
        for a, b in ((drawing.doll, ref.doll), (drawing.head, ref.head)):
            if not a or not b: continue
            for k in sorted(set(a) & set(b)):
                pa = np.asarray(a[k], float); pb = apply_transform(transform, [b[k]])[0]
                dr.line([tuple(pa), tuple(pb)], fill=(255, 150, 0), width=w)
                dr.ellipse([pb[0] - r, pb[1] - r, pb[0] + r, pb[1] + r], outline=(0, 120, 255), width=w); dr.ellipse([pa[0] - r, pa[1] - r, pa[0] + r, pa[1] + r], outline=(255, 0, 60), width=w)
                dr.text((pa[0] + r + 1, pa[1] - r), k, fill=(40, 40, 40))
    if crop:
        pm = pm.crop((crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3]))
    if zoom != 1: pm = pm.resize((pm.width * zoom, pm.height * zoom), Image.NEAREST if zoom >= 2 else Image.LANCZOS)
    pm.save(out)
    return str(out)


# ===================================================================== contour guides (never final artwork)
def contour_guide(ref, out_dir=None, interior=False, width=2, color=(40, 120, 255)):
    """a separate guide sidecar: a transparent line PNG and a JSON describing it. Goes to scratch unless the source may enter the repo; polylines are stored only for those sources."""
    import cv2
    rec = ref.rec or {"id": "ref", "provenance": {"copy_allowed": False}}
    d = Path(out_dir) if out_dir else scratch_dir() / "guides"
    png = guard_write(d / f"{rec['id']}.guide.png", rec); W, H = ref.size(); scale = None; lines = None
    if rec.get("kind") == "refstudio" and interior:
        lp = Path(ref.path).with_name(Path(ref.path).name.replace(".ref.png", ".lines.png"))
        if lp.exists(): lines = lp
    if lines:
        g = np.asarray(Image.open(lines).convert("L"), np.float32) / 255.0; a = (g < 0.65).astype(np.float32); polys = []
        rgba = np.dstack([np.full((H, W), c / 255.0, np.float32) for c in color] + [a])
    else:
        m, scale, _c, _n = ref.silhouette()
        full = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
        cnt, _ = cv2.findContours(full, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cnt = [cv2.approxPolyDP(c, 1.2, True) for c in cnt if len(c) > 12]
        canvas = np.zeros((H, W), np.uint8); cv2.polylines(canvas, cnt, True, 255, max(1, width), cv2.LINE_AA)
        rgba = np.dstack([np.full((H, W), c / 255.0, np.float32) for c in color] + [canvas.astype(np.float32) / 255.0])
        polys = [c.reshape(-1, 2).tolist() for c in cnt]
    Image.fromarray(_to8(rgba)).save(png)
    side = {"kind": "easel.contour_guide", "ref": rec["id"], "ref_sha256": rec.get("sha256"), "export": False, "final_artwork": False, "guide_png": str(png), "size": [W, H]}
    if rec.get("provenance", {}).get("copy_allowed"): side["polylines"] = [[[int(x), int(y)] for x, y in p] for p in polys]
    else: side["polylines_withheld"] = "source may not be traced or stored"
    js = png.with_suffix(".json"); js.write_text(json.dumps(side))
    return {"guide_png": str(png), "guide_json": str(js), "n_contours": len(polys), "stored_polylines": bool(side.get("polylines"))}


def guide_ops(guide_png, layer="ref_guide", at=(0, 0), width=None, opacity=0.35):
    """ops to show a guide while drawing: a `reference` layer, a kind core.NO_EXPORT keeps out of every export"""
    op = {"op": "reference", "layer": layer, "path": str(guide_png), "at": list(at), "opacity": opacity}
    if width: op["width"] = width
    return [{"op": "layer", "name": layer, "kind": "reference", "opacity": opacity}, op]


def trace_check(drawing, ref, transform, tol_px=1.6, min_len=80):
    """is the drawing's outline the reference's outline, point for point? Learning from a reference leaves differences; tracing does not."""
    import cv2
    dm, ds, _, _ = drawing.silhouette(); rm, rs, _, _ = ref.silhouette()
    H, W = dm.shape; A = np.array(transform["matrix"], float); A[:, :2] = A[:, :2] * (ds / rs); A[:, 2] = A[:, 2] * ds
    rw = _warp_nn(rm, A, (W, H))
    cd = dm & ~ndi.binary_erosion(dm); cr = rw & ~ndi.binary_erosion(rw)
    if cd.sum() < min_len or cr.sum() < min_len: return {"traced": False, "note": "contours too short to judge"}
    dd = ndi.distance_transform_edt(~cd); dr = ndi.distance_transform_edt(~cr)
    a = float((dr[cd] <= tol_px).mean()); b = float((dd[cr] <= tol_px).mean())
    src = (ref.rec or {}).get("provenance", {}).get("source", "unknown")
    traced = a > 0.9 and b > 0.9
    p = None
    if traced:
        own = (ref.rec or {}).get("provenance", {}).get("copy_allowed")
        p = problem("TRACED_FROM_REF", (ref.rec or {}).get("id", "ref"), f"{a:.0%} of the drawing's outline lies on the reference's and {b:.0%} of the reverse (source {src})", "redraw from construction; a guide is for checking, not for following point by point", "WARN" if own else "FAIL")
    return {"traced": traced, "drawing_on_ref": a, "ref_on_drawing": b, "problem": p}


# ===================================================================== relation: may this reference constrain this drawing?
def relation(drawing, ref, family, align_info=None):
    """(status, reasons). Declared subject and view decide; numbers can only reject (a pose too far apart) and never accept."""
    reasons = []
    if family not in CONSTRUCTION: return RELATED, ["this role carries over between subjects"]
    ds, rs = drawing.subject, ref.subject
    dc, rc = ds.get("class"), rs.get("class")
    if not dc or not rc:
        return UNCERTAIN, [f"subject class not declared (drawing {dc!r}, reference {rc!r})"]
    if dc != rc: return UNRELATED, [f"different subject class: drawing is {dc!r}, reference is {rc!r}"]
    if ds.get("name") and rs.get("name") and ds["name"] != rs["name"] and not rs.get("generic"): return UNRELATED, [f"reference is of {rs['name']!r}, the drawing is {ds['name']!r}"]
    if ds.get("excludes") and (rs.get("name") in ds["excludes"]): return UNRELATED, [f"{rs.get('name')} is excluded by the drawing's subject"]
    if drawing.yaw is not None and ref.yaw is not None:
        gap = abs(wrap180(drawing.yaw - ref.yaw))
        if gap > VIEW_TOL_DEG: return UNRELATED, [f"view differs by {gap:.0f} deg (over {VIEW_TOL_DEG:.0f}): 2D measures do not carry across views"]
    if drawing.view and ref.view and str(drawing.view) != str(ref.view) and (drawing.yaw is None or ref.yaw is None):
        return UNRELATED, [f"declared views differ: {drawing.view} vs {ref.view}"]
    if family in ("joints", "axes") and drawing.doll and ref.doll:
        com = sorted(set(drawing.doll) & set(ref.doll))
        if len(com) >= 6:
            s, R_, t, keep = similarity_fit([ref.doll[k] for k in com], [drawing.doll[k] for k in com])
            src = np.array([ref.doll[k] for k in com], float); dst = np.array([drawing.doll[k] for k in com], float)
            st_ = stature(drawing.doll) or np.linalg.norm(dst.max(0) - dst.min(0)); e = np.linalg.norm((s * (R_ @ src.T)).T + t - dst, axis=1) / st_
            reasons.append(f"joint residual median {np.median(e):.3f} stature")
            if np.median(e) > 0.22:                    # estimated: a different pose altogether, so its joints say nothing here
                return UNRELATED, reasons + ["pose too different: this mannequin is not a reference for this pose"]
    reasons.append("declared the same subject" + (f" ({rs['name']})" if rs.get("name") else f" (class {rc})"))
    return RELATED, reasons


# ===================================================================== comparison families
def _diff(family, name, drawing_v, ref_v, tol=None, unit=None, delta=None, where=None, **kw):
    delta = (drawing_v - ref_v) if delta is None else delta
    return {"family": family, "name": name, "drawing": drawing_v, "ref": ref_v, "delta": delta, "tol": tol if tol is not None else TOL[family], "unit": unit or UNITS[family], "where": where, **kw}


def cmp_ratios(draw, ref):
    a, b = doll_ratios(draw.doll or {}), doll_ratios(ref.doll or {}); out = []
    for k in sorted(set(a) & set(b)):
        tol = TOL["ratios"]; fs = ref.foreshort.get(k)
        if fs is not None and fs < FORESHORTENED: tol *= 1.6
        out.append(_diff("ratios", k, a[k], b[k], tol=tol, foreshortened=fs if fs is not None and fs < FORESHORTENED else None))
    return out


def cmp_axes(draw, ref):
    a, b = doll_axes(draw.doll or {}), doll_axes(ref.doll or {}); out = []
    for k in sorted(set(a) & set(b)):
        fs = ref.foreshort.get(k); tol = TOL["axes"] * (1.6 if fs is not None and fs < FORESHORTENED else 1.0)
        out.append(_diff("axes", k, a[k], b[k], delta=wrap180(a[k] - b[k]), tol=tol, foreshortened=fs if fs is not None and fs < FORESHORTENED else None))
    return out


def cmp_joints(draw, ref, T):
    com = sorted(set(draw.doll or {}) & set(ref.doll or {})); st_ = stature(draw.doll) or 1.0; out = []
    P = apply_transform(T, [ref.doll[k] for k in com]); D = np.array([draw.doll[k] for k in com], float)
    for i, k in enumerate(com):
        e = float(np.linalg.norm(P[i] - D[i])) / st_
        out.append({**_diff("joints", k, [float(D[i][0]), float(D[i][1])], [float(P[i][0]), float(P[i][1])], delta=e), "move_px": [float(P[i][0] - D[i][0]), float(P[i][1] - D[i][1])]})
    return out


def cmp_head(draw, ref):
    M = _measure(); out = []
    mk = lambda p: M.compute_ratios({"kind": "measure_marks", "schema": "head", "points": p})
    if not draw.head or not ref.head: return out
    a, b = mk(draw.head)["values"], mk(ref.head)["values"]
    for k in sorted(set(a) & set(b)):
        if k.endswith("_deg"): out.append(_diff("head", k, a[k], b[k], delta=wrap180(a[k] - b[k]), tol=6.0, unit="deg"))
        else: out.append(_diff("head", k, a[k], b[k]))
    return out


def cmp_hand(draw, ref, side):
    """the hand's visible landmarks, after a robust fit; occluded points in the render are not compared at all"""
    a, b = draw.hands.get(side), ref.hands.get(side)
    if not a or not b: return []
    vis = ref.visible.get(side, {}); com = [k for k in sorted(set(a) & set(b)) if vis.get(k, True)]
    if len(com) < 4: return []
    src = np.array([b[k] for k in com], float); dst = np.array([a[k] for k in com], float)
    ln = (_d(a["wrist"], a.get("middle_tip", a.get("middle_mcp"))) if "wrist" in a and ("middle_tip" in a or "middle_mcp" in a) else np.linalg.norm(dst.max(0) - dst.min(0))) or 1.0
    s, R_, t, keep = similarity_fit(src, dst, robust_tol=0.1 * ln); e = np.linalg.norm((s * (R_ @ src.T)).T + t - dst, axis=1) / ln
    return [_diff("hand", f"{side}.{k}", float(e[i]), 0.0, delta=float(e[i]), used=bool(i in keep)) for i, k in enumerate(com)]


def blobs(mask, min_frac=0.01):
    lab_id, n = ndi.label(mask); out = []; H, W = mask.shape
    if not n: return out
    for i, sz in enumerate(ndi.sum(mask, lab_id, range(1, n + 1))):
        if sz / mask.size < min_frac: continue
        ys, xs = np.nonzero(lab_id == i + 1); out.append({"share": float(sz / mask.size), "centroid_norm": [float(xs.mean() / W), float(ys.mean() / H)], "bbox_norm": [float(xs.min() / W), float(ys.min() / H), float((xs.max() + 1) / W), float((ys.max() + 1) / H)]})
    return out


def cmp_silhouette(draw, ref, T):
    dm, ds, dc, _ = draw.silhouette(); rm, rs, rc, _ = ref.silhouette()
    A = np.array(T["matrix"], float); A[:, :2] = A[:, :2] * (ds / rs); A[:, 2] = A[:, 2] * ds
    rw = _warp_nn(rm, A, (dm.shape[1], dm.shape[0])); v = iou(dm, rw)
    out = [{**_diff("silhouette", "iou", v, 1.0, delta=1.0 - v), "confidence": min(dc, rc)}]
    for kind, m in (("extra", dm & ~rw), ("missing", rw & ~dm)):
        open_ = ndi.binary_opening(m, iterations=2)
        for b in blobs(open_, 0.003):
            out.append({**_diff("silhouette", f"{kind}_mass", b["share"], 0.0, tol=0.012, unit="canvas fraction"), "where": b["bbox_norm"], "centroid_norm": b["centroid_norm"], "kind": kind})
    return out


def cmp_palette(a, b):
    from scipy.optimize import linear_sum_assignment
    A, B = np.array([s["lab"] for s in a["swatches"]]), np.array([s["lab"] for s in b["swatches"]])
    Wa, Wb = np.array([s["weight"] for s in a["swatches"]]), np.array([s["weight"] for s in b["swatches"]])
    if not len(A) or not len(B): return []
    C = np.linalg.norm(A[:, None] - B[None, :], axis=2) + 18.0 * np.abs(Wa[:, None] - Wb[None, :])
    i, j = linear_sum_assignment(C); w = Wa[i]; de = np.linalg.norm(A[i] - B[j], axis=1)
    out = [_diff("palette", "weighted_dE", float((de * w).sum() / w.sum()), 0.0, delta=float((de * w).sum() / w.sum()), pairs=[{"drawing": a["swatches"][x]["hex"], "ref": b["swatches"][y]["hex"], "dE": float(d), "weight": float(Wa[x])} for x, y, d in zip(i, j, de)])]
    out += [_diff("palette", "chroma", a["chroma"], b["chroma"], tol=10.0, unit="Lab chroma"), _diff("palette", "key", a["key"], b["key"], tol=0.1, unit="L 0..1"), _diff("palette", "warm_fraction", a["warm_fraction"], b["warm_fraction"], tol=0.2, unit="fraction")]
    return out


def cmp_value(a, b):
    out = [_diff("value", "key", a["key"], b["key"]), _diff("value", "range", a["range"], b["range"], tol=0.15)]
    for x, y in zip(a.get("levels", []), b.get("levels", [])):
        out.append(_diff("value", f"share_level{x['level']}", x["share"], y["share"], tol=0.15, unit="fraction"))
    return out


def cmp_composition(a, b):
    ga, gb = np.array(a.get("grid") or []), np.array(b.get("grid") or [])
    if not ga.size or ga.shape != gb.shape: return []
    out = [_diff("composition", "value_layout_rms", float(np.sqrt(((ga - gb) ** 2).mean())), 0.0, delta=float(np.sqrt(((ga - gb) ** 2).mean())))]
    ma, mb = a.get("masses") or [], b.get("masses") or []
    if ma and mb:
        ca, cb = np.array(ma[0]["centroid_norm"]), np.array(mb[0]["centroid_norm"]); d = float(np.linalg.norm(ca - cb))
        out.append(_diff("composition", "largest_mass_shift", d, 0.0, delta=d, tol=0.18))
    return out


def cmp_edge(a, b):
    out = [_diff("edge", k, a.get(k, 0.0), b.get(k, 0.0), tol=0.18, unit="fraction") for k in ("hard_fraction", "soft_fraction", "lost_fraction")]
    la, lb = a.get("line_width_rel", 0.0), b.get("line_width_rel", 0.0)
    if la > 0 and lb > 0 and min(a.get("ink_fraction", 0.0), b.get("ink_fraction", 0.0)) >= 0.012:    # estimated: a shaded render has no line work to compare
        out.append(_diff("edge", "line_width_log_ratio", math.log(la / lb), 0.0, delta=math.log(la / lb), tol=0.35, unit="log ratio"))
    return out


def cmp_perspective(a, b):
    """horizon height and, when both have them, the leading vanishing point"""
    out = []; ha, hb = a.get("horizon"), b.get("horizon")
    if ha and hb and ha.get("y_norm") is not None and hb.get("y_norm") is not None:
        out.append(_diff("perspective", "horizon_y_norm", ha["y_norm"], hb["y_norm"]))
        out.append(_diff("perspective", "horizon_tilt_deg", ha.get("tilt_deg", 0.0), hb.get("tilt_deg", 0.0), tol=3.0, unit="deg"))
    if a.get("type") and b.get("type") and a.get("type") != "camera" and b.get("type") != "camera":
        out.append({**_diff("perspective", "type", 0 if a["type"] == b["type"] else 1, 0, tol=0.5, unit="match"), "drawing_type": a["type"], "ref_type": b["type"]})
    return out


def classify(diffs, intents, ref_id):
    """Marks every difference; a covered intent is intentional, an intent overstepped is an error, agreement across both sides reads as style."""
    side = re.compile(r"^(.+)_([LR])$")
    by_name = {d["name"]: d for d in diffs}
    for d in diffs:
        d["class"] = "match"
        if abs(d["delta"]) <= d["tol"]: continue
        mine = [i for i in intents if i["family"] == d["family"] and fnmatch.fnmatch(d["name"], i["name"]) and (i.get("ref", "*") == "*" or i.get("ref") == ref_id)]
        if mine:
            i = mine[0]; ok_dir = i["direction"] == "any" or (i["direction"] == "larger") == (d["delta"] > 0)
            ok_size = i.get("max_delta") is None or abs(d["delta"]) <= i["max_delta"]
            if ok_dir and ok_size:
                if i.get("region") and d.get("centroid_norm") and not _in_box(d["centroid_norm"], i["region"]): pass
                else:
                    d["class"] = "intentional"; d["reason"] = i["reason"]; continue
            else:
                d["class"] = "error"; d["reason"] = (f"intent '{i['reason']}' asks {i['direction']} up to {i.get('max_delta')}; found {d['delta']:+.3f}"); d["code"] = "INTENT_EXCEEDED"; continue
        m = side.match(d["name"])
        if m and d["family"] in ("ratios", "axes"):
            o = by_name.get(f"{m.group(1)}_{other(m.group(2))}")
            if o is not None:
                o_out = abs(o["delta"]) > o["tol"]
                if o_out and (o["delta"] > 0) == (d["delta"] > 0) and abs(abs(d["delta"]) - abs(o["delta"])) <= max(d["tol"], o["tol"]) and d["family"] == "ratios":
                    d["class"] = "consistent_style"; d["reason"] = f"both sides differ alike ({d['delta']:+.3f} and {o['delta']:+.3f}): reads as a choice, confirm or declare it"; continue
                if not o_out and d["family"] == "ratios":
                    d["class"] = "error"; d["reason"] = f"this side is off ({d['delta']:+.3f}) and the other side is not ({o['delta']:+.3f})"; continue
        if d["family"] == "joints" and abs(d["delta"]) < JOINT_STYLE_RANGE:
            d["class"] = "unresolved"; d["reason"] = "within what different proportions can move a joint; the limb's direction is the better test of the pose"
        elif d["family"] in ("joints", "axes", "hand"):
            d["class"] = "error"; d["reason"] = "the reference is responsible for this and nothing explains the difference"
        else:
            d["class"] = "unresolved"; d["reason"] = "differs from the reference with no evidence that it is intended or wrong"
    return diffs


def _in_box(c, box): return box[0] <= c[0] <= box[2] and box[1] <= c[1] <= box[3]


def _extract(pic, family):
    """the numbers the family needs from this pic; pixels are only touched here"""
    if family == "silhouette": return None
    rgba = pic.rgba; m = pic.silhouette()[0]
    if family == "palette": return palette_stats(rgba, m)
    if family == "value": return value_stats(rgba, m)
    if family == "edge": return edge_stats(rgba, m)
    if family == "composition": return value_stats(rgba)
    if family == "perspective": return pic.camera if pic.camera else analyze_perspective(pic.path)
    return None


def extract(pic):
    """every extraction this source allows, as numbers: silhouette, value masses, palette, edges, landmarks, major axes, proportions, camera"""
    out = {"landmarks": {}, "proportions": {}, "axes": {}}
    if pic.doll:
        out["landmarks"]["doll"] = pic.doll; out["proportions"] = doll_ratios(pic.doll); out["axes"] = doll_axes(pic.doll)
    if pic.head:
        out["landmarks"]["head"] = pic.head; M = _measure(); out["proportions_head"] = M.compute_ratios({"kind": "measure_marks", "schema": "head", "points": pic.head})["values"]
    if pic.hands: out["landmarks"]["hands"] = pic.hands; out["hand_visibility"] = pic.visible; out["tips_near_to_far"] = pic.tips
    if pic.foreshort: out["foreshortening"] = pic.foreshort
    if pic.props: out["props"] = pic.props
    if pic.camera: out["camera"] = pic.camera
    if pic.has_pixels():
        m, s, c, n = pic.silhouette()
        out["silhouette"] = {**silhouette_stats(m), "confidence": c, "notes": n, "working_scale": s}
        out["value"] = value_stats(pic.rgba, m); out["palette"] = palette_stats(pic.rgba, m); out["edge"] = edge_stats(pic.rgba, m)
    else: out["pixels"] = "no render available; silhouette, value, palette and edge need one"
    return round_all(out)


def _score(diffs):
    """fraction of differences within tolerance, with intentional ones forgiven. A convenience number for ranking related references, never a reason to change a drawing."""
    n = sum(1 for d in diffs if d["class"] != "intentional")
    return 1.0 if n == 0 else sum(1 for d in diffs if d["class"] == "match") / n


def compare_ref(drawing, rec, refset):
    """one reference against the drawing: what its roles ask, classified. Only a related reference produces fixes."""
    ref = pic_from_ref(rec); report = {"id": rec["id"], "roles": rec["roles"], "provenance": rec["provenance"]["source"], "families": {}, "not_applicable": [], "problems": [], "fixes": []}
    if rec.get("scope"): report["scope"] = rec["scope"]
    fams = [f for r in rec["roles"] for f in ROLES[r]]; fams = list(dict.fromkeys(fams))
    T = None
    if {"joints", "silhouette"} & set(fams):
        try:
            if (drawing.doll and ref.doll and len(set(drawing.doll) & set(ref.doll)) >= 3) or (drawing.head and ref.head) or (drawing.has_pixels() and ref.has_pixels()):
                T = align(drawing, ref); report["align"] = {k: v for k, v in T.items() if k != "shared"}
        except RefError as e: report["problems"].append(problem(e.code, rec["id"], e.detail, e.fix))
    worst_rel = RELATED
    for fam in fams:
        status, reasons = relation(drawing, ref, fam)
        try:
            diffs = _family(drawing, ref, fam, T)
        except RefError as e:
            report["not_applicable"].append({"family": fam, "why": e.detail}); continue
        if diffs is None:
            report["not_applicable"].append({"family": fam, "why": "this source lacks the data the family needs"}); continue
        classify(diffs, refset.intents, rec["id"])
        entry = {"relation": status, "reasons": reasons, "score": _score(diffs), "actionable": status == RELATED, "score_ignored": status != RELATED}
        entry["counts"] = {c: sum(1 for d in diffs if d["class"] == c) for c in ("match", "intentional", "consistent_style", "error", "unresolved")}
        entry["diffs"] = round_all(diffs); report["families"][fam] = entry
        if status != RELATED: worst_rel = UNRELATED if status == UNRELATED or worst_rel == UNRELATED else status
        low_conf = fam == "silhouette" and any(d.get("confidence", 1) < 0.5 for d in diffs)
        if low_conf:
            entry["actionable"] = False; entry["score_ignored"] = True; report["problems"].append(problem("LOW_CONFIDENCE", f"{rec['id']}.silhouette", "the subject could not be separated from its background reliably", "use a cleaner render or give the reference an alpha channel", "WARN"))
        if not entry["actionable"]: continue
        for d in diffs:
            if d["class"] in ("error", "unresolved", "consistent_style"):
                sev = "FAIL" if (d["class"] == "error" and abs(d["delta"]) > d["tol"] * 1.5) else "WARN"
                code = d.get("code") or {"error": "REF_DIFF_ERROR", "unresolved": "REF_DIFF_UNRESOLVED", "consistent_style": "REF_STYLE_CONFIRM"}[d["class"]]
                detail = f"{d['name']}: drawing {_fmt(d['drawing'])} vs reference {_fmt(d['ref'])} ({d['unit']}, delta {d['delta']:+.3f}, tol {d['tol']:.3f}). {d['reason']}"
                fix = _fix(d, fam)
                report["problems"].append(problem(code, f"{rec['id']}.{fam}.{d['name']}", detail, fix, sev)); report["fixes"].append({"family": fam, "name": d["name"], "class": d["class"], "fix": fix})
    if worst_rel != RELATED:
        code = "REF_UNRELATED" if worst_rel == UNRELATED else "REF_SUBJECT_UNDECLARED"
        why = "; ".join(str(e["reasons"][0]) for e in report["families"].values() if e["relation"] != RELATED)
        report["problems"].append(problem(code, rec["id"], f"not used to judge shape: {why}. Its score is ignored and it produces no fixes.", "declare the subject and view if it really is a reference for this drawing, or leave it unscored", "WARN" if worst_rel == UNCERTAIN else "INFO"))
    report["relation"] = worst_rel
    return report


def _fmt(v): return f"[{v[0]:.0f},{v[1]:.0f}]" if isinstance(v, (list, tuple)) else f"{v:.3f}"


def _fix(d, fam):
    if fam == "joints" and d.get("move_px"): return f"move {d['name']} by ({d['move_px'][0]:+.0f},{d['move_px'][1]:+.0f}) px, or declare the change as intended"
    if fam == "axes": return f"rotate {d['name']} {d['delta']:+.0f} deg relative to the reference, or declare the change as intended"
    if fam == "ratios": return f"adjust {d['name']} ({d['delta']:+.3f} stature), or declare the style choice"
    return f"review {d['name']} against reference; declare it with `intent` if the drawing is right"


def _family(drawing, ref, fam, T):
    if fam in ("ratios", "axes", "joints") and not (drawing.doll and ref.doll): return None
    if fam == "ratios": return cmp_ratios(drawing, ref)
    if fam == "axes": return cmp_axes(drawing, ref)
    if fam == "joints": return cmp_joints(drawing, ref, T) if T else None
    if fam == "head": return cmp_head(drawing, ref) or None
    if fam == "hand":
        d = [x for s in ("L", "R") for x in cmp_hand(drawing, ref, s)]; return d or None
    if fam == "silhouette":
        return cmp_silhouette(drawing, ref, T) if T and drawing.has_pixels() and ref.has_pixels() else None
    if not (drawing.has_pixels() and ref.has_pixels()) and not (fam == "perspective" and ref.camera): return None
    if fam == "perspective":
        if not drawing.has_pixels(): return None
        a, b = _extract(drawing, fam), _extract(ref, fam)
        if a.get("type") == "none" or b.get("type") == "none":
            raise RefError("NO_PERSPECTIVE", f"too few straight lines (drawing {a.get('n_lines')}, reference {b.get('n_lines')})", "needs ruled edges", ref.name)
        return cmp_perspective(a, b) or None
    a, b = _extract(drawing, fam), _extract(ref, fam)
    if fam == "edge" and (ref.rec or {}).get("kind") == "refstudio": b = {**b, "line_width_rel": 0.0}    # a shaded mannequin has no line work; its dark creases only look like ink
    if fam == "palette": return cmp_palette(a, b)
    if fam == "value": return cmp_value(a, b)
    if fam == "edge": return cmp_edge(a, b)
    if fam == "composition": return cmp_composition(a, b)
    return None


def compare_all(drawing, refset):
    """all references, each doing only its job -> verdict with per-reference reports"""
    reports = [compare_ref(drawing, r, refset) for r in refset.refs]; probs = refset.verify()
    for r in reports: probs += r["problems"]
    return round_all(verdict(probs, drawing=drawing.path, refs=reports, responsibility={r["id"]: r["roles"] for r in reports}))


def rank_refs(drawing, refset, family):
    """which reference to learn from for a family: related ones only, then by score. An unrelated reference is left out however well it scores."""
    rows, skipped = [], []
    for rec in refset.refs:
        if family not in [f for r in rec["roles"] for f in ROLES[r]]: continue
        rep = compare_ref(drawing, rec, refset); e = rep["families"].get(family)
        if not e: continue
        (rows if e["relation"] == RELATED and e["actionable"] else skipped).append({"id": rec["id"], "score": e["score"], "relation": e["relation"], "reasons": e["reasons"]})
    rows.sort(key=lambda r: -r["score"])
    return {"family": family, "ranked": rows, "skipped": skipped}


def judge_change(before, after, refset):
    """did an edit get closer to a reference it had no business following, or break a declared intent?"""
    probs = []; a_rep = compare_all(after, refset); b_rep = compare_all(before, refset); rows = []
    for ra, rb in zip(a_rep["refs"], b_rep["refs"]):
        for fam in set(ra["families"]) & set(rb["families"]):
            ea, eb = ra["families"][fam], rb["families"][fam]; gain = ea["score"] - eb["score"]; rows.append({"ref": ra["id"], "family": fam, "before": eb["score"], "after": ea["score"], "relation": ea["relation"]})
            if gain > 0.02 and ea["relation"] != RELATED:
                probs.append(problem("REF_CHASE", f"{ra['id']}.{fam}", f"the change moved {fam} toward a reference that is {ea['relation']} ({ea['reasons'][0]}); score {eb['score']:.2f} -> {ea['score']:.2f}", "revert unless it was made for reasons that have nothing to do with this reference", "FAIL"))
            if ea["relation"] == RELATED:
                was = {d["name"] for d in eb["diffs"] if d["class"] in ("intentional", "match")}
                for d in ea["diffs"]:
                    if d["class"] == "error" and d["name"] in was and d.get("code") == "INTENT_EXCEEDED":
                        probs.append(problem("INTENT_LOST", f"{ra['id']}.{fam}.{d['name']}", d["reason"], "the edit overstepped a declared choice; restore it", "FAIL"))
    return round_all(verdict(probs, changes=rows))


# ===================================================================== CLI
def _subject(a):
    out = {}
    if getattr(a, "subject_class", None): out["class"] = a.subject_class
    if getattr(a, "subject_name", None): out["name"] = a.subject_name
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="refs.py"); sp = p.add_subparsers(dest="cmd", required=True)
    def common(s): s.add_argument("--subject-class"); s.add_argument("--subject-name")
    q = sp.add_parser("import"); q.add_argument("set"); q.add_argument("path"); q.add_argument("--role", required=True); q.add_argument("--source"); q.add_argument("--view"); q.add_argument("--id"); q.add_argument("--watermarked", action="store_true"); q.add_argument("--render-dir"); q.add_argument("--author", default=""); q.add_argument("--licence", default=""); q.add_argument("--url", default=""); common(q)
    q = sp.add_parser("intent"); q.add_argument("set"); q.add_argument("--family", required=True); q.add_argument("--name", default="*"); q.add_argument("--direction", default="any"); q.add_argument("--max-delta", type=float); q.add_argument("--reason", required=True); q.add_argument("--ref", default="*")
    q = sp.add_parser("extract"); q.add_argument("set"); q.add_argument("id")
    def dr(s): s.add_argument("drawing"); s.add_argument("--ops"); s.add_argument("--canvas"); s.add_argument("--figure"); s.add_argument("--view"); s.add_argument("--yaw", type=float); common(s)
    q = sp.add_parser("compare"); q.add_argument("set"); dr(q)
    q = sp.add_parser("align"); q.add_argument("set"); q.add_argument("id"); dr(q); q.add_argument("--flip", action="store_true")
    q = sp.add_parser("overlay"); q.add_argument("set"); q.add_argument("id"); dr(q); q.add_argument("--mode", default="onion"); q.add_argument("--out"); q.add_argument("--opacity", type=float, default=0.5)
    q = sp.add_parser("guide"); q.add_argument("set"); q.add_argument("id"); q.add_argument("--out"); q.add_argument("--interior", action="store_true")
    q = sp.add_parser("perspective"); q.add_argument("image")
    q = sp.add_parser("judge"); q.add_argument("set"); q.add_argument("before"); q.add_argument("after"); common(q)
    a = p.parse_args(argv)

    def load_set(path): return RefSet.load(path) if Path(path).exists() else RefSet()
    def drawing():
        canvas = tuple(float(x) for x in a.canvas.split(",")) if a.canvas else None
        return drawing_pic(a.drawing, ops=a.ops, canvas=canvas, figure=a.figure, subject=_subject(a), view=a.view, yaw=a.yaw)
    if a.cmd == "import":
        rs = load_set(a.set); subj = _subject(a)
        rec = rs.add(a.path, a.role.split(","), source=a.source, view=a.view, subject=subj, id=a.id, watermarked=a.watermarked, render_dir=a.render_dir, author=a.author, licence=a.licence, url=a.url); rs.save(a.set)
        return verdict([], ref=rec, set=a.set)
    if a.cmd == "intent":
        rs = RefSet.load(a.set); it = rs.intend(a.family, a.name, a.direction, a.max_delta, a.reason, a.ref); rs.save(a.set); return verdict([], intent=it)
    if a.cmd == "extract":
        rs = RefSet.load(a.set); return verdict([], extraction=extract(pic_from_ref(rs[a.id])))
    if a.cmd == "compare": return compare_all(drawing(), RefSet.load(a.set))
    if a.cmd == "align":
        rs = RefSet.load(a.set); return verdict([], transform=round_all(align(drawing(), pic_from_ref(rs[a.id]), allow_flip=a.flip)))
    if a.cmd == "overlay":
        rs = RefSet.load(a.set); d = drawing(); r = pic_from_ref(rs[a.id]); T = align(d, r)
        return verdict([], overlay=overlay(d, r, T, mode=a.mode, opacity=a.opacity, out=a.out), transform=round_all(T))
    if a.cmd == "guide":
        rs = RefSet.load(a.set); return verdict([], guide=contour_guide(pic_from_ref(rs[a.id]), a.out, a.interior))
    if a.cmd == "perspective": return verdict([], perspective=round_all(analyze_perspective(a.image)))
    if a.cmd == "judge":
        rs = RefSet.load(a.set); s = _subject(a); return judge_change(Pic(a.before, subject=s), Pic(a.after, subject=s), rs)


if __name__ == "__main__":
    try:
        out = main()
        print(json.dumps(out, indent=1)); sys.exit(1 if out["result"] == "FAIL" else 0)
    except RefError as e:
        print(json.dumps({"tool": "easel.refs", "result": "FAIL", "problems": [e.problem()], "next_actions": [e.fix] if e.fix else []}, indent=1)); sys.exit(2)
