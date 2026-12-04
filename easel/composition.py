"""Composition aids (WARN-only, never truth): rule of thirds, the phi grid, the golden spiral in 4 orientations and
silver rectangles. The golden ratio is often over-claimed in art; these are options to test a layout against, and
`check --composition` only reports how far the focal point sits from the nearest power point / spiral eye."""
import math
import numpy as np
from PIL import ImageDraw

PHI = (1 + 5 ** 0.5) / 2
SILVER = 2 ** 0.5
SCHEMES = ("thirds", "phi", "spiral", "silver")
WARN_DIST = 0.16            # fraction of the frame diagonal: 33/57 of Speed's masters are within 8%, p90 is 15.5% (DATA/speed)
DEAD_CENTRE = 0.03          # reported (info) when the focal point sits this close to the frame centre


def power_points(scheme):
    """normalised (0..1) points a focal point may sit on"""
    if scheme == "thirds":
        return [(x, y) for x in (1 / 3, 2 / 3) for y in (1 / 3, 2 / 3)]
    if scheme == "phi":
        a = 1 / PHI ** 2
        return [(x, y) for x in (a, 1 - a) for y in (a, 1 - a)]
    if scheme == "spiral":   # the eye of a golden spiral, in its 4 orientations
        ex, ey = PHI ** 2 / (PHI ** 2 + 1), 1 - PHI ** 2 / (PHI ** 2 + 1)
        return [(ex, ey), (1 - ex, ey), (ex, 1 - ey), (1 - ex, 1 - ey)]
    if scheme == "silver":   # a silver rectangle split into a square + a silver rectangle, both ways
        b = 1 - 1 / SILVER          # the square cut off a silver rectangle leaves the split at 1/sqrt2
        return [(x, y) for x in (b, 1 - b) for y in (b, 1 - b)]
    raise ValueError(scheme)


def focal_report(focal, W, H, schemes):
    fx, fy = focal[0] / W, focal[1] / H; diag = math.hypot(1, H / W)
    out = {}
    for s in schemes:
        pts = power_points(s)
        d = [math.hypot((fx - x), (fy - y) * H / W) / diag for x, y in pts]
        i = int(np.argmin(d)); out[s] = {"nearest": [round(pts[i][0], 3), round(pts[i][1], 3)], "dist": round(float(d[i]), 3)}
    return out


def check(focal, W, H, schemes):
    if focal is None:
        return [{"code": "COMPOSITION", "where": "focal", "detail": "no --focal given", "fix": "pass --focal x,y", "severity": "WARN"}], {}
    rep = focal_report(focal, W, H, schemes); probs = []
    for s, r in rep.items():
        if r["dist"] > WARN_DIST:
            probs.append({"code": "COMPOSITION", "where": s, "severity": "WARN",
                          "detail": f"the focal point is {r['dist'] * 100:.0f}% of the diagonal from the nearest {s} point {r['nearest']} (an aid, not a rule)",
                          "fix": "move the focal point or the crop toward it, or ignore: this is a composition option, not truth"})
    fx_, fy_ = focal[0] / W - 0.5, (focal[1] / H - 0.5) * H / W
    rep["dead_centre"] = bool(math.hypot(fx_, fy_) / math.hypot(1, H / W) < DEAD_CENTRE)
    return probs, rep


def _spiral(W, H, flip_x=False, flip_y=False, turns=4.5):
    """golden (logarithmic) spiral: the radius shrinks by phi every quarter turn around the spiral eye; drawn in the
    golden rectangle's normalised frame and stretched to the picture"""
    ex, ey = PHI ** 2 / (PHI ** 2 + 1), 1 - PHI ** 2 / (PHI ** 2 + 1)
    hx, hy = ex, ey / PHI * PHI          # eye in unit-square coordinates
    c0 = np.array([0.0, 1.0]); v = c0 - np.array([hx, hy]); r0 = float(np.hypot(*v)); th0 = math.atan2(v[1], v[0])
    t = np.linspace(0, turns * 2 * math.pi, 400); r = r0 * PHI ** (-t / (math.pi / 2)); th = th0 + t
    P = np.c_[hx + r * np.cos(th), hy + r * np.sin(th)]
    if flip_x: P[:, 0] = 1 - P[:, 0]
    if flip_y: P[:, 1] = 1 - P[:, 1]
    return [(float(x * W), float(y * H)) for x, y in P]


def overlay(img, schemes, focal_px=None):
    """draw the composition aids over a PIL image (RGB)"""
    im = img.convert("RGBA"); W, H = im.size; d = ImageDraw.Draw(im, "RGBA"); lw = max(1, W // 400)
    col = {"thirds": (230, 60, 60, 200), "phi": (240, 180, 30, 220), "spiral": (40, 160, 230, 220), "silver": (160, 90, 220, 200)}
    for s in schemes:
        c = col[s]
        if s in ("thirds", "phi", "silver"):
            xs = sorted({p[0] for p in power_points(s)}); ys = sorted({p[1] for p in power_points(s)})
            for x in xs: d.line([(x * W, 0), (x * W, H)], fill=c, width=lw)
            for y in ys: d.line([(0, y * H), (W, y * H)], fill=c, width=lw)
        if s == "spiral":
            for fx in (False, True):
                for fy in (False, True):
                    d.line(_spiral(W, H, fx, fy), fill=c[:3] + (110 if (fx or fy) else 230,), width=lw)
        for x, y in power_points(s):
            r = max(3, W // 120); d.ellipse([x * W - r, y * H - r, x * W + r, y * H + r], outline=c, width=lw)
    if focal_px is not None:
        r = max(5, W // 60); d.ellipse([focal_px[0] - r, focal_px[1] - r, focal_px[0] + r, focal_px[1] + r], outline=(255, 255, 255, 255), width=lw * 2)
    return im.convert("RGB")
