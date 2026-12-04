"""WARN-only raster aid for finished (e.g. image-model) renders: does the hip area show the one big bowed arc that reads as a rear?

Calibrated on n=4 images only (2 right, 2 wrong, Mitch's verdicts on our own Kai renders): do NOT over-trust it. The real gate is the vector-side
FACING_MISMATCH from the figure spec. Signal: an edge chain near the hips that is long, close to horizontal and strongly bowed (sag/span >= 0.28).
On the fixtures the wrong images reach 0.36-0.44 and the right ones stay at or below 0.19 among near-horizontal chains."""
import numpy as np
from scipy import ndimage as ndi

REF_HEAD_PX = 114.0; MIN_LEN = 150; MAX_TILT = 20.0; MIN_BOW = 0.28; MIN_CURVED = 0.02; CALIBRATION_N = 4   # MIN_CURVED: each half must stay curved, so a V of two straight creases is not an arc


def hip_arcs(gray, cx, cy, head_px=REF_HEAD_PX):
    """gray 0..1, (cx, cy) = pelvis centre in image px, head_px = head height there"""
    from skimage.feature import canny
    from PIL import Image
    k = REF_HEAD_PX / float(head_px)
    if abs(k - 1) > 0.02:
        im = Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8)); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        gray = np.asarray(im, float) / 255; cx, cy = cx * k, cy * k
    H, W = gray.shape; x0, x1, y0, y1 = max(0, int(cx - 120)), min(W, int(cx + 120)), max(0, int(cy - 45)), min(H, int(cy + 90))
    roi = gray[y0:y1, x0:x1]
    e = canny(roi, sigma=1.6, low_threshold=0.02, high_threshold=0.08)
    lab, n = ndi.label(e, structure=np.ones((3, 3))); out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < MIN_LEN: continue
        P = np.c_[xs, ys].astype(float); P -= P.mean(0); _, _, vt = np.linalg.svd(P, full_matrices=False); t = P @ vt[0]; o = P @ vt[1]
        c = np.polyfit(t, o, 2); span = float(t.max() - t.min()) or 1.0; bow = abs(float(c[0])) * (span / 2) ** 2 / span
        ang = float(np.degrees(np.arctan2(vt[0][1], vt[0][0])) % 180); tilt = min(ang, 180 - ang)
        def half_bow(mask):   # a V is two straight halves meeting at a corner; a rear's arc stays curved inside each half
            q = np.polyfit(t[mask], o[mask], 1); return float(np.std(o[mask] - np.polyval(q, t[mask])))
        vtx = (t.max() + t.min()) / 2
        curved = (half_bow(t <= vtx) + half_bow(t > vtx)) / 2 / span if (t <= vtx).sum() > 5 and (t > vtx).sum() > 5 else 0.0
        out.append({"len": int(len(ys)), "bow": round(bow, 3), "tilt": round(tilt, 1), "curved": round(curved, 4)})
    return out


def check(gray, cx, cy, head_px=REF_HEAD_PX):
    arcs = hip_arcs(gray, cx, cy, head_px); bad = [a for a in arcs if a["tilt"] <= MAX_TILT and a["bow"] >= MIN_BOW and a.get("curved", 0) >= MIN_CURVED]
    best = max((a["bow"] for a in arcs if a["tilt"] <= MAX_TILT), default=0.0)
    probs = []
    if bad:
        probs.append({"code": "HIP_ARC_REAR", "where": "finished image", "severity": "WARN", "n": CALIBRATION_N, "detail": f"a long bowed arc near the hips (bow {bad[0]['bow']}) can read as buttocks; heuristic calibrated on n={CALIBRATION_N} images only",
                      "fix": "look at the hips yourself: front hips show thigh-top creases meeting at the centre, a centre seam and the belly continuing into the hips"})
    return probs, {"calibration_n": CALIBRATION_N, "max_horizontal_bow": best, "chains": len(arcs)}


def check_file(path, cx, cy, head_px=REF_HEAD_PX):
    from PIL import Image
    return check(np.asarray(Image.open(path).convert("L"), float) / 255, cx, cy, head_px)
