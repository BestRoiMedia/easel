#!/usr/bin/env python3
"""One still life per medium plus a mixed-media study, painted only with `paint` ops (no image generation).
`make_studies.py OUT_DIR [name ...]` writes <name>.ops.json and PNGs; viewing is the point, not any score."""
import json, math, os, random, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); EASEL = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, EASEL)
import core, media, ops as OPS, render as R
from PIL import Image
from shapely.geometry import LineString, Polygon, Point, box
from shapely.affinity import translate, scale as sscale

W, H = 300, 240
HORIZON = 158
PAL = {"black": "#141216", "white": "#f6f2e8", "graph": "#2d2d33", "charc": "#1b191c", "sepia": "#3f2d22", "cream": "#f4ecd8",
       "yellow": "#e7bb2a", "ochre": "#c4902e", "gold": "#dca52a", "green": "#6f8f3a", "olive": "#4e5f2a", "viridian": "#23695c", "red": "#b8362a", "umber": "#5a3a24",
       "sienna": "#a2552c", "ultra": "#2c3f9e", "cobalt": "#3567ae", "violet": "#4d3d78", "grey": "#7a7a82", "warm": "#b9a98f", "slate": "#2e3340", "wall": "#b7c3cf", "cloth": "#8c5e4a", "dark": "#23202a", "paper": "#f2ead6"}


def pear(cx, cy, s=1.0, tilt=-8):
    pts = []
    for i in range(72):
        t = i / 72 * 2 * math.pi
        y = -math.cos(t); w = math.sin(t)
        lower = (y + 1) / 2                 # 0 top, 1 bottom
        r = (.42 + .58 * lower ** 1.15) * (1 + .18 * math.sin(2.1 * t + .4) ** 2)
        pts.append((cx + 40 * s * r * w, cy + 62 * s * y))
    pts = [(x + (cy - y) * math.tan(math.radians(tilt)) * .35, y) for x, y in pts]
    return Polygon(pts).buffer(0)


def apple(cx, cy, r):
    return Polygon([(cx + r * 1.02 * math.cos(a) * (1 - .1 * math.cos(2 * a) * .3), cy + r * .92 * math.sin(a) + r * .08 * math.cos(a) ** 2)
                    for a in [i / 60 * 2 * math.pi for i in range(60)]]).buffer(0)


PEAR = pear(130, 124, 1.0)
APPLE = apple(214, 142, 34)
TABLE = box(-14, HORIZON - 3, W + 14, H + 14)     # runs off the canvas and overlaps the wall: no paper slit at the edges or the horizon
WALL = box(-14, -14, W + 14, HORIZON + 3)
SHADOW = Polygon([(120, 182), (162, 176), (246, 176), (276, 188), (230, 198), (150, 197)]).buffer(0)


def shade_of(poly, dx=-12, dy=-14): return poly.difference(translate(poly, dx, dy)).buffer(0)    # the shape minus a copy moved toward the light (upper-left source) = the crescent away from it
def light_of(poly, dx=-11, dy=-13): return poly.intersection(translate(sscale(poly, .86, .86), dx, dy)).buffer(0)


PEAR_SHADE = shade_of(PEAR)
PEAR_LIGHT = light_of(PEAR)
HIGHLIGHT = Point(110, 118).buffer(11)
APPLE_SHADE = shade_of(APPLE, -10, -12)


def outline_pts(poly, jitter=.4, seed=3):
    rnd = random.Random(seed)
    return [[round(x + rnd.uniform(-jitter, jitter), 1), round(y + rnd.uniform(-jitter, jitter), 1)] for x, y in list(poly.exterior.coords)[::2]]


def rows(geom, angle=0.0, step=8.0, seed=1, jitter=.7):
    """clip parallel strokes to a shape -> list of (P, P)"""
    rnd = random.Random(seed); minx, miny, maxx, maxy = geom.bounds; cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    R0 = math.hypot(maxx - minx, maxy - miny) / 2 + 6; ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    out = []; d = -R0; i = 0
    while d < R0:
        dj = d + rnd.uniform(-jitter, jitter)
        a = (cx - sa * dj - ca * R0, cy + ca * dj - sa * R0); b = (cx - sa * dj + ca * R0, cy + ca * dj + sa * R0)
        g = geom.intersection(LineString([a, b]))
        for s in getattr(g, "geoms", [g]):
            if s.geom_type == "LineString" and s.length > 1.5:
                c = list(s.coords); p0, p1 = c[0], c[-1]
                if i % 2: p0, p1 = p1, p0
                out.append(([round(p0[0], 1), round(p0[1], 1)], [round(p1[0], 1), round(p1[1], 1)]))
        d += step; i += 1
    return out


class Paint:
    def __init__(self): self.ops = []

    def lay(self, name, ground_color, surface):
        self.ops.append({"op": "layer", "name": "paint", "kind": "raster"})
        self.ops.append({"op": "paint", "layer": "paint", "brush": {"medium": "ground", "surface": surface}, "color": ground_color, "gesture": {"g": "line", "from": [0, 0], "to": [1, 1]}})

    def p(self, b, color, g, **k):
        self.ops.append({"op": "paint", "layer": "paint", "brush": b, "color": color, "gesture": g, **k})

    def line(self, b, color, a, c, pressure="ease", bow=0.0, tilt=None, tremor=None):
        g = {"g": "line", "from": a, "to": c, "pressure": pressure, "bow": bow}
        if tilt is not None: g["tilt"] = tilt
        if tremor is not None: g["tremor"] = tremor
        self.p(b, color, g)

    def trace(self, b, color, pts, pressure="swell"):
        self.p(b, color, {"g": "points", "points": pts, "pressure": pressure})

    def fill(self, b, color, geom, angle=0, step=8, pressure="even", bow=0.03, tilt=None, tremor=None, seed=1, contour=None):
        """rows clipped to the shape. A wide brush paints an inset shape and then follows its edge, so the silhouette is a brush line, not stair steps."""
        md = str(b.get("medium", "")); wide = md.startswith(("gouache", "oil", "watercolour", "marker")) if contour is None else contour
        size = float(b.get("size", media.resolve(md)["size"]))
        target = geom.buffer(-size * .45) if wide else geom
        for g in (getattr(target, "geoms", [target]) if not target.is_empty else []):
            if g.area < 4: continue
            for a, c in rows(g, angle, step, seed): self.line(b, color, a, c, pressure, bow, tilt, tremor)
            if wide:
                pts = [[round(x, 1), round(y, 1)] for x, y in list(g.exterior.coords)[::3]]
                if len(pts) > 3: self.trace(dict(b, reach=1800) if "reach" not in b else b, color, pts, "even")

    def dry(self): self.p({"medium": "dry"}, "ink", {"g": "line", "from": [0, 0], "to": [1, 1]})


# ------------------------------------------------------------------- one painter per medium
def pencil(P):
    P.lay("paint", "#ffffff", "cartridge")
    hb, b4 = {"medium": "pencil.hb"}, {"medium": "pencil.4b"}
    P.fill(hb, "graph", WALL, 62, 9, [.18, .18], .02, seed=2)
    P.fill(hb, "graph", TABLE, 4, 11, [.15, .15], .02, seed=5)
    P.trace(hb, "graph", outline_pts(PEAR), "even"); P.trace(b4, "graph", outline_pts(PEAR, seed=5), "swell")
    P.trace(hb, "graph", outline_pts(APPLE, seed=6), "even"); P.trace(b4, "graph", outline_pts(APPLE, seed=7), "swell")
    P.fill(hb, "graph", PEAR_SHADE, 40, 3.2, [.55, .55], .06, seed=7); P.fill(b4, "graph", PEAR_SHADE.buffer(-4), 100, 3.8, [.75, .75], .06, seed=9)
    P.fill(hb, "graph", PEAR.difference(PEAR_LIGHT).difference(PEAR_SHADE), 40, 5, [.35, .35], .04, seed=11)
    P.fill(hb, "graph", APPLE_SHADE, 30, 3.0, [.6, .6], .06, seed=13); P.fill(b4, "graph", APPLE_SHADE.buffer(-3), 110, 3.8, [.8, .8], .06, seed=14)
    P.fill(b4, "graph", SHADOW, 12, 2.8, [.85, .85], .02, seed=15); P.fill(hb, "graph", SHADOW, 70, 3.6, [.5, .5], .02, seed=16)
    P.line(b4, "graph", [132, 68], [136, 44], "press", .1); P.line(b4, "graph", [135, 46], [150, 40], [.2, .9], .15)


def graphite(P):
    P.lay("paint", "#fbf9f2", "cartridge")
    stick = {"medium": "graphite.stick", "size": 14, "opacity": .55}; sharp = {"medium": "graphite", "size": 3}
    P.fill(dict(stick, opacity=.28), "graph", WALL, 60, 14, [.3, .3], .02, tilt=.7, seed=2)
    P.fill(dict(stick, opacity=.2), "graph", TABLE, 0, 14, [.25, .25], .0, tilt=.7, seed=3)
    P.fill(stick, "graph", PEAR.difference(PEAR_LIGHT), 50, 7, [.5, .5], .06, tilt=.6, seed=4)
    P.fill(stick, "graph", APPLE.difference(light_of(APPLE)), 30, 7, [.55, .55], .06, tilt=.6, seed=5)
    P.fill(dict(stick, opacity=.8), "graph", SHADOW, 8, 6, [.7, .7], .0, tilt=.7, seed=6)
    for a, c in rows(PEAR.difference(PEAR_LIGHT), 50, 16, seed=7): P.line({"medium": "blend", "size": 16, "diffuse": 4, "strength": .7}, "graph", a, c, "press")
    P.trace(sharp, "graph", outline_pts(PEAR, .25, 2), "swell"); P.trace(sharp, "graph", outline_pts(APPLE, .25, 3), "swell")
    P.fill(dict(sharp, size=2.2), "graph", PEAR_SHADE.buffer(-5), 110, 3.5, [.85, .85], .08, seed=8)
    P.fill(dict(sharp, size=2.4), "graph", SHADOW.buffer(-4), 6, 3.2, [.95, .95], .02, seed=9)
    P.line({"medium": "eraser", "size": 7, "hardness": .3, "strength": .7}, "graph", [105, 115], [114, 126], "press", .1)
    P.line(sharp, "graph", [132, 68], [136, 44], "press", .1)


def charcoal(P):
    P.lay("paint", "#e8e2d2", "laid")
    vine = {"medium": "charcoal.vine", "size": 14}; comp = {"medium": "charcoal.compressed", "size": 9}
    P.fill(dict(vine, size=20, opacity=.42), "charc", WALL.difference(PEAR.buffer(3)).difference(APPLE.buffer(3)), 58, 14, [.32, .32], .03, tilt=.8, seed=2)
    P.fill(dict(vine, size=18, opacity=.3), "charc", TABLE.difference(SHADOW), 2, 16, [.22, .22], .0, tilt=.8, seed=3)
    for i in range(9): P.line({"medium": "blend", "size": 40, "diffuse": 5, "strength": .6}, "charc", [0, 12 + i * 18], [W, 16 + i * 18], "press")
    for i in range(4): P.line({"medium": "blend", "size": 40, "diffuse": 5, "strength": .5}, "charc", [0, HORIZON + 12 + i * 22], [W, HORIZON + 14 + i * 22], "press")
    P.fill(vine, "charc", PEAR.difference(PEAR_LIGHT), 48, 8, [.6, .6], .05, tilt=.5, seed=4)
    P.fill(vine, "charc", APPLE.difference(light_of(APPLE)), 32, 8, [.6, .6], .05, tilt=.5, seed=5)
    for a, c in rows(PEAR.difference(PEAR_LIGHT), 48, 18, seed=6): P.line({"medium": "smudge", "size": 16, "strength": .8}, "charc", a, c, "press")
    P.fill(comp, "charc", SHADOW, 6, 6, [.9, .9], .0, seed=7); P.fill(comp, "charc", PEAR_SHADE.buffer(-3), 100, 5, [.85, .85], .05, seed=8); P.fill(comp, "charc", APPLE_SHADE.buffer(-3), 120, 5, [.85, .85], .05, seed=9)
    P.trace(dict(comp, size=4), "charc", outline_pts(PEAR, .5, 3), "swell"); P.trace(dict(comp, size=4), "charc", outline_pts(APPLE, .5, 4), "swell")
    P.line({"medium": "lift", "size": 14, "strength": .9}, "charc", [104, 112], [114, 124], "press", .08); P.line({"medium": "lift", "size": 8, "strength": .9}, "charc", [193, 123], [201, 128], "press")
    P.line(dict(comp, size=3), "charc", [132, 68], [136, 44], "press", .1)


def ink(P):
    P.lay("paint", "#fdfbf4", "cartridge")
    nib = {"medium": "ink.nib"}; brush = {"medium": "ink.brush"}
    P.fill(nib, "black", WALL.difference(PEAR.buffer(4)).difference(APPLE.buffer(4)), 62, 6, "swell", .02, seed=2)
    P.fill(nib, "black", WALL.intersection(box(0, 0, 90, HORIZON)), 118, 7, "swell", .02, seed=3)
    P.trace(dict(nib, size=2.6), "black", outline_pts(PEAR, .3, 2), "swell"); P.trace(dict(nib, size=2.6), "black", outline_pts(APPLE, .3, 3), "swell")
    P.fill(nib, "black", PEAR_SHADE, 44, 3.2, "flick", .05, seed=4); P.fill(nib, "black", APPLE_SHADE, 32, 3.2, "flick", .05, seed=5)
    P.fill(nib, "black", PEAR.difference(PEAR_LIGHT).difference(PEAR_SHADE), 44, 5.5, "flick", .05, seed=6)
    P.fill(brush, "black", SHADOW, 5, 5, "press", .0, seed=7)
    P.fill(dict(brush, size=5), "black", PEAR_SHADE.buffer(-7), 100, 4, "press", .0, seed=8)
    P.line(dict(nib, size=2.2), "black", [132, 68], [136, 44], "press", .1); P.line(dict(nib, size=2.2), "black", [135, 46], [150, 40], [.3, .9], .15)
    P.line(dict(nib, size=3), "black", [0, HORIZON], [W, HORIZON - 1], "even", .0)


def marker(P):
    P.lay("paint", "#fbfaf4", "hot_press")
    M = {"medium": "marker.chisel", "size": 20, "angle": 30.0}
    P.fill(M, "warm", WALL.difference(PEAR.buffer(1)).difference(APPLE.buffer(1)), 4, 6.5, "even", .0, seed=2, contour=False)
    P.fill(M, "#c9bda6", TABLE, 0, 7, "even", .0, seed=3, contour=False)
    P.fill(dict(M, size=14), "yellow", PEAR, 8, 5, "even", .02, seed=4)
    P.fill(dict(M, size=14), "red", APPLE, 12, 5, "even", .02, seed=5)
    P.fill(dict(M, size=11, opacity=.75), "green", PEAR.difference(PEAR_LIGHT), 48, 5, "even", .04, seed=6)
    P.fill(dict(M, size=9, opacity=.7), "dark", APPLE_SHADE, 50, 5, "even", .04, seed=7)
    P.fill(dict(M, size=14, opacity=.7), "#5e5560", SHADOW, 4, 6, "even", .0, seed=8)
    P.fill(dict(M, size=9, opacity=.8), "violet", PEAR_SHADE, 110, 5, "even", .05, seed=9)
    fine = {"medium": "marker.fine", "size": 3}
    P.trace(fine, "black", outline_pts(PEAR, .2, 2), "even"); P.trace(fine, "black", outline_pts(APPLE, .2, 3), "even"); P.line(dict(fine, size=4), "black", [132, 68], [136, 44], "press", .1)


def pastel(P):
    P.lay("paint", "#3b4256", "cold_press")
    side = {"medium": "pastel", "size": 22}; stick = {"medium": "pastel", "size": 10}; soft = {"medium": "pastel.soft", "size": 14}
    P.fill(dict(side, opacity=.7), "#566479", WALL.difference(PEAR.buffer(2)).difference(APPLE.buffer(2)), 55, 11, [.5, .5], .03, tilt=.7, seed=2)
    P.fill(side, "#7a5a44", TABLE, 3, 12, [.55, .55], .0, tilt=.6, seed=3)
    P.fill(side, "dark", SHADOW, 4, 6, [.8, .8], .0, seed=4)
    P.fill(side, "olive", PEAR, 50, 9, [.55, .55], .05, tilt=.4, seed=5)
    P.fill(stick, "green", PEAR_LIGHT, 62, 7, [.65, .65], .05, seed=6); P.fill(soft, "gold", PEAR_LIGHT.buffer(-6), 56, 6, [.8, .8], .05, seed=7)
    P.fill(side, "red", APPLE, 40, 9, [.6, .6], .05, tilt=.4, seed=8); P.fill(stick, "#7a1e22", APPLE_SHADE, 70, 6, [.75, .75], .05, seed=9); P.fill(soft, "#dd6e4a", light_of(APPLE, -10, -12).buffer(-8), 30, 6, [.75, .75], .05, seed=10)
    for a, c in rows(PEAR_SHADE, 50, 12, seed=11): P.line({"medium": "blend", "size": 10, "strength": .5, "diffuse": 2}, "ink", a, c, "press")
    P.line(dict(soft, size=9), "#f8f0c8", [105, 113], [113, 124], "flick", .08); P.line(dict(soft, size=6), "#fce8dc", [194, 125], [201, 130], "flick")
    P.line({"medium": "pastel", "size": 4}, "#3b2a1e", [132, 68], [136, 44], "press", .1)


def chalk(P):
    P.lay("paint", "#272b33", "rough")
    c = {"medium": "chalk.white", "size": 12}; thin = {"medium": "chalk", "size": 3.5}
    P.fill(dict(c, size=18, opacity=.18), "white", WALL.difference(PEAR.buffer(2)).difference(APPLE.buffer(2)), 56, 18, [.3, .3], .03, tilt=.7, seed=2)
    P.fill(dict(c, size=14, opacity=.14), "warm", TABLE.difference(SHADOW), 2, 14, [.3, .3], .0, tilt=.7, seed=3)
    for i in range(7): P.line({"medium": "blend", "size": 44, "diffuse": 5, "strength": .6}, "ink", [0, 14 + i * 24], [W, 18 + i * 24], "press")
    P.fill(dict(c, opacity=.55), "gold", PEAR_LIGHT, 50, 9, [.6, .6], .04, seed=4); P.fill(c, "white", light_of(PEAR, -22, -26).buffer(-4), 50, 7, [.75, .75], .05, seed=5)
    P.fill(dict(c, opacity=.5), "#d96a55", light_of(APPLE, -10, -12), 35, 8, [.6, .6], .04, seed=6)
    P.trace(thin, "white", outline_pts(PEAR, .7, 2), "swell"); P.trace(thin, "white", outline_pts(APPLE, .7, 3), "swell")
    P.line(dict(thin, size=4), "ochre", [132, 68], [136, 44], "press", .1)


def gouache(P):
    P.lay("paint", "#ece4cf", "cold_press")
    F = {"medium": "gouache.flat", "size": 22}; S = {"medium": "gouache", "size": 10}
    P.fill(F, "#384553", WALL, 4, 13, "even", .0, seed=2, contour=False)
    P.fill(F, "#6e4a3a", TABLE, 0, 13, "even", .0, seed=3, contour=False)
    P.fill(dict(F, size=9), "#242028", SHADOW, 3, 5, "even", .0, seed=4, contour=False)
    P.fill(dict(F, size=14), "#3a3f24", PEAR, 60, 8, "even", .05, seed=5)
    P.fill(dict(F, size=14), "#7a1c20", APPLE, 40, 8, "even", .05, seed=6)
    P.fill(F, "#57702c", PEAR.difference(PEAR_SHADE), 58, 8, "even", .05, seed=7)
    P.fill(F, "#9ca03a", PEAR_LIGHT, 50, 8, "even", .05, seed=8)
    P.fill(F, "#b73a2e", APPLE.difference(APPLE_SHADE), 40, 8, "even", .05, seed=9)
    P.fill(S, "#e0c95a", PEAR_LIGHT.buffer(-10), 50, 5, "even", .05, seed=10, contour=False)            # lights go on top, over the darks: opaque correction
    P.fill(S, "#df6b4e", light_of(APPLE, -10, -12).buffer(-6), 30, 6, "even", .05, seed=11)
    P.line(dict(S, size=7, taper={"in": 2, "out": 5}), "#fff6cf", [106, 113], [113, 124], "flick", .08); P.line(dict(S, size=5, taper={"in": 2, "out": 4}), "#ffe8d6", [194, 125], [201, 130], "flick")
    P.line({"medium": "gouache", "size": 4}, "#1d1a1c", [132, 70], [136, 44], "press", .1)


def watercolour(P):
    P.lay("paint", "#fbf7ec", "cold_press")
    W_ = {"medium": "watercolour.wash", "size": 26}; Wd = {"medium": "watercolour", "size": 12, "dilution": .18}
    for i, (a, c) in enumerate(rows(WALL, 2, 11, seed=2, jitter=.3)):                     # background wash, graded, and let bleed together
        P.line(dict(W_, dilution=min(.75, .35 + i * .03)), "cobalt", a, c, "even", .0)
    P.p({"medium": "water", "size": 42}, "ink", {"g": "line", "from": [230, 44], "to": [234, 48], "pressure": "press"})    # bloom into the damp wall
    P.line({"medium": "watercolour.wash", "size": 18, "dilution": .25}, "ultra", [20, 100], [80, 95], "even", .02)
    P.dry()
    for i, (a, c) in enumerate(rows(TABLE, 1, 10, seed=3, jitter=.3)):
        P.line(dict(W_, dilution=.5), "sienna", a, c, "even", .0)
    P.dry()
    P.fill(dict(W_, size=22, dilution=.5), "yellow", PEAR, 10, 12, "even", .03, seed=4)
    P.fill(dict(Wd, size=14, dilution=.3), "olive", PEAR.difference(PEAR_LIGHT), 56, 9, "even", .03, seed=5, contour=False)   # wet in wet on the shadow side
    P.dry()
    P.fill(dict(W_, size=20, dilution=.4), "red", APPLE, 20, 11, "even", .03, seed=6); P.dry()
    P.fill(dict(Wd, size=9, dilution=.25), "violet", PEAR_SHADE, 76, 4.5, "even", .05, seed=7, contour=False); P.fill(dict(Wd, size=9, dilution=.2), "#6a1a2a", APPLE_SHADE, -55, 4.5, "even", .05, seed=8, contour=False); P.dry()
    P.fill(dict(Wd, size=14, dilution=.2), "violet", SHADOW, 5, 7, "even", .0, seed=9, contour=False)
    P.p({"medium": "water", "size": 18}, "ink", {"g": "line", "from": [200, 188], "to": [204, 190], "pressure": "press"})
    P.dry()
    P.line({"medium": "lift", "size": 11, "strength": .7, "hardness": .2}, "ink", [105, 113], [114, 125], "press", .08)
    P.line({"medium": "watercolour.detail"}, "umber", [132, 68], [136, 44], "press", .1)


def oil(P):
    P.lay("paint", "#c9b48f", "canvas")
    F = {"medium": "oil", "size": 26}; S = {"medium": "oil.filbert", "size": 14}
    P.fill(F, "#3b4750", WALL, 5, 14, "even", .03, seed=2, contour=False)
    P.fill(F, "#4a3a2c", TABLE, 0, 14, "even", .02, seed=3, contour=False)
    P.fill(dict(F, size=11), "#1f1c22", SHADOW, 4, 6, "even", .0, seed=4, contour=False)
    P.fill(F, "#2d3a1e", PEAR, 60, 9, "even", .05, seed=5); P.fill(F, "#5a1418", APPLE, 40, 9, "even", .05, seed=6)
    P.fill(F, "#667a2a", PEAR.difference(PEAR_SHADE), 58, 9, "even", .05, seed=7); P.fill(F, "#a8322a", APPLE.difference(APPLE_SHADE), 40, 9, "even", .05, seed=8)
    P.fill(S, "#a8a33a", PEAR_LIGHT, 50, 7, "even", .05, seed=9); P.fill(S, "#d0d060", PEAR_LIGHT.buffer(-8), 50, 6, "even", .05, seed=10, contour=False)
    P.fill(S, "#d4623f", light_of(APPLE, -10, -12).buffer(-3), 30, 7, "even", .05, seed=11)
    P.line({"medium": "oil.filbert", "size": 7, "relief": 1.4, "load": 1.4, "taper": {"in": 2, "out": 5}}, "#fff8d0", [106, 113], [113, 123], "flick", .08)
    P.line({"medium": "oil.filbert", "size": 5.5, "relief": 1.4, "load": 1.4, "taper": {"in": 2, "out": 4}}, "#ffe9d8", [194, 125], [201, 130], "flick")
    P.line({"medium": "oil", "size": 5, "load": 1.2}, "#1a1414", [132, 70], [136, 44], "press", .1)


def mixed(P):
    P.lay("paint", "#f7f1e0", "cold_press")
    W_ = {"medium": "watercolour.wash", "size": 28, "dilution": .5}; Wd = {"medium": "watercolour", "size": 14, "dilution": .2}
    for i, (a, c) in enumerate(rows(WALL, 3, 13, seed=2, jitter=.4)): P.line(dict(W_, dilution=min(.8, .42 + i * .025)), "cobalt", a, c, "even", .0)
    P.p({"medium": "water", "size": 36}, "ink", {"g": "line", "from": [224, 40], "to": [228, 44], "pressure": "press"}); P.dry()
    for i, (a, c) in enumerate(rows(TABLE, 2, 13, seed=3, jitter=.4)): P.line(dict(W_, dilution=.55), "sienna", a, c, "even", .0)
    P.dry()
    P.fill(dict(W_, size=20, dilution=.45), "yellow", PEAR, 10, 11, "even", .03, seed=4); P.fill(dict(Wd, dilution=.3), "olive", PEAR.difference(PEAR_LIGHT), 56, 9, "even", .03, seed=5, contour=False); P.dry()
    P.fill(dict(W_, size=18, dilution=.35), "red", APPLE, 20, 10, "even", .03, seed=6); P.dry()
    P.fill(dict(Wd, size=14), "violet", SHADOW, 4, 7, "even", .0, seed=7, contour=False); P.dry()
    # dry-brushed gouache lights over the dried washes, ink over all, pencil notes last
    P.fill({"medium": "gouache", "size": 8}, "#f1dd8a", PEAR_LIGHT.buffer(-12), 50, 7, "even", .05, seed=8)
    P.line({"medium": "gouache", "size": 5.5, "taper": {"in": 2, "out": 5}}, "#fff8d8", [106, 113], [113, 124], "flick", .08); P.line({"medium": "gouache", "size": 4, "taper": {"in": 2, "out": 4}}, "#ffe9dd", [194, 125], [201, 130], "flick")
    nib = {"medium": "ink.nib", "size": 2.4}
    P.trace(nib, "#201816", outline_pts(PEAR, .35, 2), "swell"); P.trace(nib, "#201816", outline_pts(APPLE, .35, 3), "swell")
    P.fill(dict(nib, size=1.8), "#201816", PEAR_SHADE, 44, 4, "flick", .05, seed=9); P.line(nib, "#201816", [132, 68], [136, 44], "press", .1)
    P.fill({"medium": "m:pencil" if False else "pencil.4b"}, "#3a2c22", SHADOW.buffer(-2), 8, 3.4, [.8, .8], .02, seed=10)
    P.line({"medium": "pencil.hb"}, "#3a2c22", [0, HORIZON + 3], [W, HORIZON + 1], "even", .0)


STUDIES = {"pencil": pencil, "graphite": graphite, "charcoal": charcoal, "ink": ink, "marker": marker, "pastel": pastel, "chalk": chalk, "gouache": gouache, "watercolour": watercolour, "oil": oil, "mixed": mixed}


def render(ops, ppu, seed=7):
    tmp = tempfile.mkdtemp(prefix="study", dir="/private/tmp/claude-501" if os.path.isdir("/private/tmp/claude-501") else None)
    d = core.Doc.create(os.path.join(tmp, "x.easel"), W, H, ppu, seed); st = d.state()
    pal = {"op": "palette", "colors": PAL, "lock": False}; OPS.apply(st, pal, "pal")
    for i, o in enumerate(ops): OPS.apply(st, o, f"o{i}")
    for p in st.op_problems:
        if p["severity"] == "FAIL": print("PROBLEM", p)
    pm = R.composite(st); shutil.rmtree(tmp); return R.to_image(pm, "#ffffff")


if __name__ == "__main__":
    out = sys.argv[1]; names = sys.argv[2:] or list(STUDIES)
    for name in names:
        P = Paint(); STUDIES[name](P)
        dd = os.path.join(out, name); os.makedirs(dd, exist_ok=True)
        json.dump({"canvas": [W, H], "seed": 7, "palette": PAL, "ops": P.ops}, open(os.path.join(dd, f"{name}.ops.json"), "w"), indent=None, separators=(",", ":"))
        render(P.ops, 1.0).save(os.path.join(dd, f"{name}@1x.png"))
        im2 = render(P.ops, 2.0); im2.save(os.path.join(dd, f"{name}@2x.png"))
        im4 = render(P.ops, 4.0); box4 = (360, 300, 860, 700); im4.crop(box4).save(os.path.join(dd, f"{name}@4x_closeup.png"))
        print(name, len(P.ops), "ops", flush=True)
