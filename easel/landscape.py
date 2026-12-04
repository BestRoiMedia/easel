"""landscape: natural environments built in world metres through the shared camera3d (spec section 24). Pure geometry and colour,
no document state; handlers/landscape.py turns these into items. Every mark is a polygon with a colour: no image generation.

  Env               time of day, season, place -> sun, sky, haze, material colours, the tone ladder
  Terrain           a height function: hills, ridges, slope, noise, channels, cliffs, pads, water level. Shared by everything standing on it
  grid/render_terrain   depth bands from the camera's own fan, far to near, so a hill occludes what stands behind it
  tree_skeleton/draw_tree, plant_marks, rock_blocks/draw_rock, cliff_mesh/draw_cliff, render_water, draw_cloud, draw_sky, frame_marks, STORY

RESEARCH BASIS. No book in _research/How-to-draw-books covers landscapes (spec_status risks), so construction values here are labelled
`estimated`; they come from general drawing and botany knowledge and were tuned by looking at renders. What the books do give:
  - DATA/layout/layout_rules.json (Fowler): GROUND_PLANE, FG_PARTIAL, BG_LOW_DETAIL, MIDGROUND_STAGE, horizon fractions, VP_ON_HL.
  - DATA/master_color/world_palettes.json: printed catalog colours for seasons, times and places (p119-120) quoted below.
  - DATA/color_theory/SUMMARY.md: ladder of 15-point HSV value stops, about 10 degrees of hue per step, lights and shadows opposite, saturation peaks at the halftone.
  - DATA/speed/rules.json: SPD-R08 one focus, detail falls off away from it; SPD-R14 darkest shadow at the terminator.
"""
import colorsys, math, zlib
import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union
from scipy.spatial import ConvexHull
from skimage import measure as skm
import perspective as PS

TAU = 2 * math.pi
SKY_KEY = 1e12; CLOUD_KEY = 1e11; WATER_KEY = 1e10           # draw-order keys: bigger is drawn earlier


# ===================================================================== colour
def seed_of(*key): return zlib.crc32("|".join(str(k) for k in key).encode()) & 0xffffffff
def _rgb(h): h = str(h).lstrip("#"); return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0
def _hex(c): return "#" + "".join(f"{int(np.clip(round(float(v) * 255), 0, 255)):02x}" for v in c)
def mix(a, b, t): return _hex(_rgb(a) * (1 - t) + _rgb(b) * t)


# TIMES: book palette anchors (master_color/world_palettes.json catalog, p119) assembled into a sky ramp. The ramp order, sun angles, haze
# distance and cloud colours are estimated; the hex anchors named in each comment are the book's printed colours or mixes of them.
TIMES = {
    "day": dict(zenith="#3f86c8", mid="#8fc2e4", horizon="#e1ecec", haze="#c9dbe2", sun=(-.50, .70, -.42), sun_col="#fff0c4", shadow_col="#44608c", vis=1400.0,  # catalog day #00a4de, #4b7093, #fed73f
                cloud_lit="#ffffff", cloud_shade="#aebdd2", cloud_under="#8fa0ba", ambient=1.0, grade=None),
    "morning": dict(zenith="#7f9fd2", mid="#c5c8e4", horizon="#f6cfae", haze="#ecd7cf", sun=(.78, .24, .40), sun_col="#ffd9a8", shadow_col="#6a78b0", vis=800.0,  # early_morning #89a8d8, #cbcae5, #f39a59, #edae9d
                cloud_lit="#ffe9d6", cloud_shade="#b8b4d6", cloud_under="#cfa1c9", ambient=.92, grade=None),
    "evening": dict(zenith="#3f5590", mid="#c98a84", horizon="#f0a24e", haze="#e0a27e", sun=(-.80, .13, .55), sun_col="#ffb45e", shadow_col="#4d3f78", vis=900.0,  # evening #d57400, #ec6620, #d8896d, #398f96, #9d4c8a
                cloud_lit="#ffc07a", cloud_shade="#7a6090", cloud_under="#c8604a", ambient=.78, grade=None),
    "night": dict(zenith="#0d1730", mid="#1f3060", horizon="#3b4a80", haze="#2b3866", sun=(.42, .62, .55), sun_col="#c8d6f2", shadow_col="#141a3c", vis=700.0,  # night #4b314b, #2c65b0, #4b4d8a, #9db4cf
                cloud_lit="#8fa2c8", cloud_shade="#28345c", cloud_under="#1c2648", ambient=.55, grade=("#16203f", .42)),
    "overcast": dict(zenith="#8c98a6", mid="#a8b2bc", horizon="#c4cbd0", haze="#bcc4c9", sun=(-.2, .95, -.1), sun_col="#e8e8e4", shadow_col="#5a6470", vis=700.0,
                     cloud_lit="#c8ced4", cloud_shade="#808a98", cloud_under="#6c7686", ambient=.88, grade=None),
}
# SEASONS: colours mixed from catalog spring #8fc31f #c3d94e, summer #5db5a1 #b2dab3, autumn #f7c600 #cb5219 #d9913a #633f26 #5e6927, winter #889298 #d2d5ec #9cb1db,
# small_town #6d734b #849b63 #b7c098 #845c4b #cfa57a (p119-120), pulled toward natural greens because the printed swatches are illustration accents (estimated).
SEASONS = {
    "spring": dict(grass="#7fa14a", grass2="#9ab85e", foliage="#6e9a3c", foliage2="#9dbb52", pine="#3f6b4a", field="#b9b65e", flower="#ed7983", leafless=False),
    "summer": dict(grass="#5f8f45", grass2="#7a9e4f", foliage="#3f7a45", foliage2="#6a9a4a", pine="#2c5a48", field="#c9b860", flower="#e8c33c", leafless=False),
    "autumn": dict(grass="#8c8c4c", grass2="#a89a52", foliage="#c07a26", foliage2="#d9a032", pine="#33594a", field="#c59f55", flower="#cb5219", leafless=False),
    "winter": dict(grass="#a6adb0", grass2="#c0c6d2", foliage="#6f7a6e", foliage2="#8a927e", pine="#34564e", field="#bcc0c8", flower="#e60012", leafless=True),
}
MATERIALS = dict(dirt="#a9875e", dirt2="#8c6e4c", rock="#8d8578", rock2="#a39a8a", rock3="#6f675f", sand="#d9c49a", wet_sand="#a8926e", snow="#eef2f8", bark="#5e4a3a", birch="#e8e3d6", moss="#6f8040",
                 water="#2f6f80", deep="#1d4c60", foam="#f2f6f4", shingle="#6a5a55", clay="#b0653f", thatch="#b49a5c", plaster="#d5c8ac", timber="#5a3d28", stone="#9a9184", wood="#7a5a3c")


class Env:
    """the one lighting and colour context; every op reads it, so changing the time of day repaints the scene"""
    def __init__(self, spec=None):
        s = dict(spec or {}); self.spec = s; self.time = s.get("time", "day"); self.season = s.get("season", "summer")
        if self.time not in TIMES: raise ValueError(f"unknown time '{self.time}' ({', '.join(TIMES)})")
        if self.season not in SEASONS: raise ValueError(f"unknown season '{self.season}' ({', '.join(SEASONS)})")
        self.T = dict(TIMES[self.time]); self.S = SEASONS[self.season]; self.place = s.get("place")
        self.T.update({k: v for k, v in (s.get("sky") or {}).items()})
        self.mats = dict(MATERIALS); self.mats.update(self.S)
        if self.place == "small_town":                                     # catalog small_town: "a little muddy and soft" (p120), a mix toward its own swatches; amounts estimated
            for k, c in (("grass", "#849b63"), ("grass2", "#b7c098"), ("dirt", "#cfa57a"), ("foliage", "#6d734b")): self.mats[k] = mix(self.mats[k], c, .35)
        self.mats.update(s.get("materials") or {})
        self.sun = PS.unit(s.get("sun", self.T["sun"]))
        self.vis = float(s.get("haze_m", self.T["vis"]))
        self.lines = float(s.get("lines", 0.0))                            # 0: painted masses only; >0: ink accents at this weight
        self.ink = s.get("ink", "#221c26")
        self.warm_h = colorsys.rgb_to_hsv(*_rgb(self.T["sun_col"]))[0]; self.cool_h = colorsys.rgb_to_hsv(*_rgb(self.T["shadow_col"]))[0]

    def mat(self, m): return self.mats.get(m, m) if not str(m).startswith("#") else m

    def tone(self, c, t):
        """the colour-theory ladder (color_theory/SUMMARY.md: 15-point value stops, ~10 deg hue per step, lights and shadows opposite, saturation peaks at the halftone). The sun/shadow colour mix amounts are estimated."""
        if abs(t) < 1e-6: return c
        r, g, b = _rgb(c); h, s, v = colorsys.rgb_to_hsv(r, g, b)
        target = self.warm_h if t > 0 else self.cool_h
        dh = (target - h + .5) % 1 - .5; lim = abs(t) * 10 / 360
        h = (h + float(np.clip(dh, -lim, lim))) % 1; v = float(np.clip(v + .15 * t * (.6 + .4 * v), 0, 1)); s = float(np.clip(s * (1 - .1 * abs(t)), 0, 1))
        c2 = _hex(colorsys.hsv_to_rgb(h, s, v))
        return mix(c2, self.T["sun_col"] if t > 0 else self.T["shadow_col"], min(.55, abs(t) * (.14 if t > 0 else .17)))

    def aerial(self, c, d):
        """distant things sink toward the haze colour: exponential in metres (estimated; layout gives no number, depth_value_note)"""
        if d <= 0: return c
        return mix(c, self.T["haze"], float(1 - math.exp(-d / self.vis)))

    def grade(self, c):
        g = self.T["grade"]
        return c if not g else mix(c, g[0], g[1])

    def col(self, m, t=0.0, d=0.0):
        return self.grade(self.aerial(self.tone(self.mat(m), t), d))


# ===================================================================== noise
_TAB = {}
def _table(seed):
    k = int(seed) & 0xffff
    if k not in _TAB:
        _TAB[k] = np.random.default_rng(k + 991).uniform(-1, 1, (256, 256))
        if len(_TAB) > 64: _TAB.pop(next(iter(_TAB)))
    return _TAB[k]


def vnoise(x, z, wl, seed):
    x = np.asarray(x, float) / wl; z = np.asarray(z, float) / wl; t = _table(seed)
    ix = np.floor(x).astype(int); iz = np.floor(z).astype(int); fx = x - ix; fz = z - iz
    u = fx * fx * (3 - 2 * fx); v = fz * fz * (3 - 2 * fz)
    a = t[iz & 255, ix & 255]; b = t[iz & 255, (ix + 1) & 255]; c = t[(iz + 1) & 255, ix & 255]; d = t[(iz + 1) & 255, (ix + 1) & 255]
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def fbm(x, z, wl, seed, octaves=3, gain=.5):
    out = 0; a = 1.0; tot = 0.0
    for i in range(octaves):
        out = out + a * vnoise(x, z, wl / 2 ** i, seed + 7 * i); tot += a; a *= gain
    return out / tot


def _smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def line_sd(x, z, line):
    """(distance to a world polyline, signed: positive on the right-hand side walking along it, seen from above with +Z up the page)"""
    x, z = np.asarray(x, float), np.asarray(z, float); P = np.asarray(line, float); best = np.full(x.shape, 1e18); sign = np.ones(x.shape)
    for a, b in zip(P[:-1], P[1:]):
        d = b - a; L2 = max(float(d @ d), 1e-9)
        t = np.clip(((x - a[0]) * d[0] + (z - a[1]) * d[1]) / L2, 0, 1)
        qx = a[0] + d[0] * t - x; qz = a[1] + d[1] * t - z; q = qx * qx + qz * qz
        s = np.sign((x - a[0]) * d[1] - (z - a[1]) * d[0])
        m = q < best; best = np.where(m, q, best); sign = np.where(m, np.where(s == 0, 1, s), sign)
    return np.sqrt(best) * sign


# ===================================================================== terrain
class Terrain:
    """{"base": 0, "slope": {"dir": [dx, dz], "rate": 0.04}, "hills": [{"at": [x, z], "h": 12, "r": [rx, rz], "rot": 0}], "ridges": [{"line": [[x, z], ...], "h": 90, "r": 120, "rough": .3}],
    "noise": [{"amp": .5, "wl": 14}], "channels": [{"line": [...], "w": 6, "depth": 3}], "cliffs": [{"line": [...], "to": -2, "drop": 30, "w": 3, "side": 1}],
    "pads": [{"at": [x, z], "w": 8, "d": 6, "rot": 0, "y": 3.2}], "water": {"level": 0}, "seed": 3}. Everything is a pure function of (x, z)."""
    def __init__(self, spec):
        s = spec; self.s = s; self.seed = int(s.get("seed", 11)); self.base = float(s.get("base", 0.0))
        w = s.get("water"); self.level = float(w["level"]) if isinstance(w, dict) and "level" in w else (float(w) if isinstance(w, (int, float)) and not isinstance(w, bool) else None)
        self.far = s.get("far")

    def height(self, x, z, r=None):
        """r (metres from the eye) fades octaves too small to read: terrain form simplifies with distance, not only its marks (BG_LOW_DETAIL)"""
        x = np.asarray(x, float); z = np.asarray(z, float); s = self.s; y = np.full(x.shape, self.base)
        sl = s.get("slope")
        if sl:
            d = PS.unit([sl["dir"][0], sl["dir"][1]]); y = y + float(sl.get("rate", .05)) * (x * d[0] + z * d[1])
        for h in [q for q in s.get("hills", ()) if not q.get("after")]:
            rot = math.radians(float(h.get("rot", 0))); c, sn = math.cos(rot), math.sin(rot); rx, rz = h.get("r", (20, 20))
            dx = x - h["at"][0]; dz = z - h["at"][1]; u = (dx * c + dz * sn) / rx; v = (-dx * sn + dz * c) / rz
            y = y + float(h["h"]) * np.exp(-(u * u + v * v) * float(h.get("sharp", 1.0)))
        for k, g in enumerate(s.get("ridges", ())):
            d = np.abs(line_sd(x, z, g["line"])); rr = float(g.get("r", 100)); rough = float(g.get("rough", .3)); wl = float(g.get("wl", rr * 1.1))
            env = np.exp(-(d / rr) ** 2)
            ridged = 1 - np.abs(fbm(x, z, wl, self.seed + 40 + k, 4, .55))
            y = y + float(g["h"]) * env * ((1 - rough) + rough * 2.0 * ridged * ridged)
        for k, n in enumerate(s.get("noise", ())):
            wl = float(n["wl"]); amp = float(n.get("amp", .5))
            f = fbm(x, z, wl, self.seed + 3 + k, int(n.get("octaves", 2)))
            if r is not None: f = f * _smooth(.018, .05, wl / np.maximum(r, 1.0))     # estimated: a wavelength under about 2% of the distance no longer reads
            y = y + amp * f
        for g in s.get("channels", ()):
            d = np.abs(line_sd(x, z, g["line"])); w = float(g.get("w", 5))
            y = y - float(g.get("depth", 3)) * (1 - _smooth(w * .4, w, d))
        for g in s.get("cliffs", ()):
            sd = line_sd(x, z, g["line"]) * float(g.get("side", 1)); w = float(g.get("w", 3)); t = _smooth(0, w, sd)
            target = float(g["to"]) + .4 * fbm(x, z, 9, self.seed + 90) if "to" in g else y - float(g.get("drop", 20))
            y = y * (1 - t) + target * t
        for h in [q for q in s.get("hills", ()) if q.get("after")]:            # a headland standing on the low side of a cliff, added after the drop
            rx, rz = h.get("r", (20, 20)); y = y + float(h["h"]) * np.exp(-(((x - h["at"][0]) / rx) ** 2 + ((z - h["at"][1]) / rz) ** 2) * float(h.get("sharp", 1.0)))
        for g in s.get("pads", ()):
            rot = math.radians(float(g.get("rot", 0))); c, sn = math.cos(rot), math.sin(rot)
            dx = x - g["at"][0]; dz = z - g["at"][1]; u = np.abs(dx * c + dz * sn); v = np.abs(-dx * sn + dz * c)
            blend = float(g.get("blend", 2.5)); t = 1 - _smooth(0, blend, np.maximum(np.maximum(u - g["w"] / 2, v - g["d"] / 2), 0))
            y = y * (1 - t) + float(g["y"]) * t
        return y

    def normal(self, x, z, eps=.25, r=None):
        x = np.asarray(x, float); z = np.asarray(z, float); e = eps if r is None else np.maximum(eps, r * .006)
        hx = (self.height(x + e, z, r) - self.height(x - e, z, r)) / (2 * e); hz = (self.height(x, z + e, r) - self.height(x, z - e, r)) / (2 * e)
        n = np.stack([-hx, np.ones_like(hx), -hz], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def y(self, x, z): return float(self.height(np.array([x], float), np.array([z], float))[0])


def rays(cam, sx, sy):
    """vectorised Camera.ray: world (origin, unit directions) of canvas points"""
    sx, sy = np.asarray(sx, float), np.asarray(sy, float); dx = (sx - cam.cx) / cam.f; dy = -(sy - cam.cy) / cam.f
    if cam.projection == "orthographic":
        O = cam.eye + (np.stack([dx, dy, np.zeros_like(dx)], -1)) @ cam.R; D = np.broadcast_to(cam.R[2], O.shape).copy(); return O, D
    if cam.projection == "rectilinear": c = np.stack([dx, dy, np.ones_like(dx)], -1)
    else:
        r = np.hypot(dx, dy); phi = np.arctan2(dy, dx); th = 2 * np.arctan(r / 2) if cam.projection == "curvilinear" else r
        c = np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th)], -1)
    D = c @ cam.R; D = D / np.linalg.norm(D, axis=-1, keepdims=True)
    return np.broadcast_to(cam.eye, D.shape).copy(), D


def depth_key(cam, x, z):
    """the drawing-order coordinate of ground point (x, z): horizontal metres from the eye, or along the ground forward axis in orthographic"""
    if cam.projection == "orthographic":
        f = cam.R[2].copy(); f[1] = 0; f = PS.unit(f); return (np.asarray(x, float) - cam.eye[0]) * f[0] + (np.asarray(z, float) - cam.eye[2]) * f[2] + 1e5
    return np.hypot(np.asarray(x, float) - cam.eye[0], np.asarray(z, float) - cam.eye[2])


def point_at(cam, sx, sy, key):
    """world points on the viewing rays of canvas points, at the given depth key. The inverse of depth_key along each ray (used for framing and reflections)."""
    O, D = rays(cam, sx, sy)
    if cam.projection == "orthographic":
        f = cam.R[2].copy(); f[1] = 0; f = PS.unit(f); k = (O - cam.eye) @ f + 1e5; t = (key - k) / np.minimum(D @ f, -1e-6 if (D @ f).mean() < 0 else 1e9)
        return O + D * np.asarray(t)[..., None]
    g = np.maximum(np.hypot(D[..., 0], D[..., 2]), 1e-6)
    return O + D * (np.asarray(key) / g)[..., None]


class Grid:
    """the fan of ground visible from this camera: rows of depth, columns of azimuth; cells have nearly constant screen size, bands are the painter's depth slices"""
    def __init__(self, cam, T, far=None, cell=9.0, band_rows=5):
        self.cam = cam; self.T = T; W, H = cam.W, cam.H; nc = int(max(40, W / cell)); nr = 52 * band_rows // 5 * 5
        eye = cam.eye; g0 = T.y(eye[0], eye[2]); hh = max(eye[1] - g0, .4)
        far = float(far or T.far or max(1600.0, 500.0 * hh, 500.0 * (eye[1] - T.level if T.level is not None else 0.0)))
        self.far = far
        if cam.projection == "orthographic":
            f = cam.R[2].copy(); f[1] = 0; f = PS.unit(f); s = np.array([f[2], -f[0]]); half = W / cam.f * .75; span = max(H, W) / cam.f * 2.0
            bottom = point_at(cam, W / 2, H, 1e5)
            b0 = float((bottom - eye)[[0, 2]] @ f[[0, 2]]) - span * .15
            R0 = np.linspace(b0, b0 + span, nr + 1); A = np.linspace(-half, half, nc + 1); Rr, Aa = np.meshgrid(R0, A, indexing="ij")
            self.X = eye[0] + f[0] * Rr + s[0] * Aa; self.Z = eye[2] + f[2] * Rr + s[1] * Aa; self.key_rows = R0 + 1e5; self.Rr = np.abs(Rr) + 1.0
        else:
            yaw0 = math.radians(cam.yaw); ex = np.concatenate([np.linspace(0, W, 33), np.linspace(0, W, 33), np.zeros(21), np.full(21, W)]); ey = np.concatenate([np.zeros(33), np.full(33, H), np.linspace(0, H, 21), np.linspace(0, H, 21)])
            _, D = rays(cam, ex, ey); az = (np.arctan2(D[:, 0], D[:, 2]) - yaw0 + math.pi) % TAU - math.pi
            nadir = cam.project(np.array([[eye[0], eye[1] - 5, eye[2]]]))[0]; zn = cam.to_cam(np.array([[eye[0], eye[1] - 5, eye[2]]]))[0, 2]
            full = (0 <= nadir[0] <= W and 0 <= nadir[1] <= H and zn > 0) or (cam.projection != "rectilinear" and cam.fov > 170)
            if full: a0, a1 = -math.pi, math.pi
            else:
                m = math.radians(10); a0, a1 = float(az.min()) - m, float(az.max()) + m
            down = D[D[:, 1] < -1e-3]
            r0 = .3 if down.size == 0 or full else max(.3, float(np.min((hh / -down[:, 1]) * np.hypot(down[:, 0], down[:, 2]))) * .45)
            if down.size == 0: r0 = max(r0, 2.0)
            ng = int(nr * .6) + 1
            Ri = 1 / np.linspace(1 / r0, 1 / far, nr + 1 - ng + 2 + nr // 5); Rg = np.geomspace(r0, far, ng)
            R0 = np.unique(np.round(np.concatenate([Ri, Rg]), 5)); R0 = R0[np.concatenate([[True], np.diff(R0) > R0[:-1] * .004])]; nr = len(R0) - 1
            A = np.linspace(a0, a1, nc + 1) + yaw0; Rr, Aa = np.meshgrid(R0, A, indexing="ij")
            self.X = eye[0] + np.sin(Aa) * Rr; self.Z = eye[2] + np.cos(Aa) * Rr; self.key_rows = R0; self.Rr = Rr
        self.nr, self.nc = nr, nc
        self.band_edges = list(range(0, nr + 1, band_rows)); self.band_edges[-1] = nr
        self.bands = list(zip(self.band_edges[:-1], self.band_edges[1:]))
        self.Y = T.height(self.X, self.Z, self.Rr)

    def world(self, level=None):
        y = self.Y if level is None else np.full(self.Y.shape, float(level))
        return np.stack([self.X, y, self.Z], -1)


def _cell_polys(xy, mask, keep_order=False):
    """polygons of the masked cells (a boolean array rows x cols of the grid cells)"""
    idx = np.argwhere(mask);
    if len(idx) == 0: return np.empty(0, dtype=object)
    i, j = idx[:, 0], idx[:, 1]
    ring = np.stack([xy[i, j], xy[i, j + 1], xy[i + 1, j + 1], xy[i + 1, j], xy[i, j]], 1)
    p = shapely.polygons(ring)
    return p[shapely.is_valid(p)]


def _union(gs):
    """union of cell polygons; a rare GEOS topology failure on projected near-degenerate cells falls back to a 0.02-unit precision grid"""
    arr = np.array(list(gs), dtype=object)
    try: return shapely.union_all(arr)
    except shapely.errors.GEOSException: return shapely.union_all(shapely.make_valid(shapely.set_precision(arr, .02)))


def _smooth_g(g, s):
    if g.is_empty or s <= 0: return g
    return g.buffer(s, quad_segs=2).buffer(-2 * s, quad_segs=2).buffer(s, quad_segs=2)


def world_lattice(x0, x1, z0, z1, s, seed):
    """jittered lattice points anchored in the world, so marks stay put when the camera moves"""
    i0, i1 = int(math.floor(x0 / s)), int(math.ceil(x1 / s)); j0, j1 = int(math.floor(z0 / s)), int(math.ceil(z1 / s))
    if (i1 - i0) * (j1 - j0) > 400000: return np.empty((0, 3))
    I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij"); I = I.ravel(); J = J.ravel()
    t = _table(seed); jx = t[J & 255, I & 255]; jz = t[I & 255, J & 255]; pick = t[(J * 3 + 7) & 255, (I * 5 + 11) & 255]
    return np.column_stack([(I + .5 + jx * .45) * s, (J + .5 + jz * .45) * s, pick])


def _quant_s(target):
    """a lattice spacing from a small fixed set, so the world lattice survives small camera moves (estimated)"""
    return float(2.0 ** round(math.log2(max(target, .05))))


def _blade(x, y, h, lean, w, rng):
    """one tapered, curved grass blade polygon rising from (x, y) on the canvas"""
    tip = np.array([x + lean, y - h]); mid = np.array([x + lean * .3, y - h * .62]); b = np.array([x, y])
    return Polygon([b + (-w, 0), mid + (-w * .6, 0), tip, mid + (w * .6, 0), b + (w, 0)])


def tufts(T, cam, env, Gp, rng_seed, x0, x1, z0, z1, rmin, rmax, density=26.0, height_m=.24, mats=("grass2", "grass"), pal=None):
    """grass tufts in world positions inside a band, screen-spaced at about `density` units: detail is limited by what reads, so it drops with distance"""
    Sc = cam.f / max((rmin + rmax) / 2, .5); s = _quant_s(density / max(Sc, 1e-6))
    pts = world_lattice(x0, x1, z0, z1, s, rng_seed)
    if not len(pts): return []
    k = depth_key(cam, pts[:, 0], pts[:, 1]); keep = (k >= rmin) & (k < rmax)
    pts = pts[keep]; k = k[keep]
    if not len(pts): return []
    y = T.height(pts[:, 0], pts[:, 1]); P = np.column_stack([pts[:, 0], y, pts[:, 1]]); xy = cam.project(P); out = []
    W, H = cam.W, cam.H; zc = cam.to_cam(P)[:, 2]
    for i in range(len(pts)):
        if not (-5 <= xy[i, 0] <= W + 5 and -5 <= xy[i, 1] <= H + 60) or zc[i] < cam.near: continue
        if T.level is not None and y[i] < T.level + .04: continue
        n = T.normal(pts[i, 0], pts[i, 1])
        if n[1] < .78: continue                                              # no grass on steep rock
        sc = cam.f / max(k[i], .5); ht = height_m * sc * (0.75 + .5 * abs(pts[i, 2])); rs = np.random.default_rng(seed_of(rng_seed, round(pts[i, 0] * 7), round(pts[i, 1] * 7)))
        mat = mats[int(abs(pts[i, 2]) * 99) % len(mats)]; c = env.col(mat, .55 if rs.uniform() > .45 else .1, k[i]) if pal is None else pal
        w = max(.5, sc * .012)
        for _ in range(int(max(2, min(5, ht / 5)))):
            dx = rs.uniform(-1, 1) * ht * .32; h2 = ht * rs.uniform(.65, 1.2)
            out.append((_blade(xy[i, 0] + dx, xy[i, 1] + rs.uniform(-.3, .3), h2, dx * rs.uniform(.6, 1.4), w * rs.uniform(.8, 1.3), rs), c, 1.0))
    return out


def render_terrain(cam, T, env, spec, name):
    """-> (grid, [{id, key, pieces, geom, zone}]) one item per depth band, far to near, with the band's far edge as its sort key"""
    G = Grid(cam, T, spec.get("far"), float(spec.get("cell", 9.0)), int(spec.get("band_rows", 5)))
    Pw = G.world(); N = Pw.reshape(-1, 3); C = cam.to_cam(N).reshape(Pw.shape); xy = cam.image(C.reshape(-1, 3)).reshape(Pw.shape[:-1] + (2,))
    W, H = cam.W, cam.H; nr, nc = G.nr, G.nc; seed = T.seed + 5
    cx = (G.X[:-1, :-1] + G.X[1:, 1:]) / 2; cz = (G.Z[:-1, :-1] + G.Z[1:, 1:]) / 2; cr = (G.Rr[:-1, :-1] + G.Rr[1:, 1:]) / 2; cy = (Pw[:-1, :-1, 1] + Pw[1:, 1:, 1]) / 2
    nrm = T.normal(cx, cz, r=cr); lam = nrm @ env.sun
    # cast shadow from hills: march toward the sun on the height function (estimated: 8 geometric steps reach far enough at the band scale)
    shadow = np.zeros(lam.shape, bool); sh = env.sun; shxz = PS.unit([sh[0], sh[2]]); slope_s = sh[1] / max(math.hypot(sh[0], sh[2]), 1e-3)
    for d in np.geomspace(1.0, min(G.far * .4, 900), 8):
        bx = cx + shxz[0] * d; bz = cz + shxz[1] * d
        shadow |= T.height(bx, bz, cr) > cy + slope_s * d + .6
    near_w = np.exp(-cr / 260.0)                                          # estimated: broken colour falls away into broad masses toward the distance (BG_LOW_DETAIL)
    tone0 = (lam - float(np.median(lam))) * float(spec.get("contrast", 3.0)) * (.45 + .55 * near_w) + (.42 * fbm(cx, cz, 34.0, seed + 11, 2) + .14 * vnoise(cx, cz, 9.0, seed + 12)) * near_w
    tone0 = np.where(shadow, np.minimum(tone0 - 1.0, -.75), tone0)
    tone0 = np.clip(tone0 * (.85 + .15 * env.T["ambient"]), -2.0, 1.5)
    tone = np.where(cr < 90, np.round(tone0 * 2) / 2, np.round(tone0))
    # materials: slope, height, and declared patches
    mat = np.full(tone.shape, 0, dtype=np.int8); names = ["grass", "grass2", "dirt", "rock", "sand", "snow", "field"] + [m for m in spec.get("patch_materials", [])]
    mat[fbm(cx, cz, 34.0, seed + 21, 2) > .08] = 1
    steep = nrm[..., 1]; mat[(steep < .8 + .05 * vnoise(cx, cz, 13.0, seed + 22))] = 2
    mat[steep < .6 + .03 * vnoise(cx, cz, 9.0, seed + 25)] = 3
    snowline = spec.get("snowline")
    if snowline is None and env.season == "winter": snowline = -1e9
    if snowline is not None:
        snow = (cy + 6 * vnoise(cx, cz, 26.0, seed + 23)) > float(snowline); mat[snow & (steep > .62)] = 5
    if T.level is not None:
        sand_h = float(spec.get("beach_m", .9)); mat[(cy < T.level + sand_h + .3 * vnoise(cx, cz, 5.0, seed + 24))] = 4
    for p in spec.get("patches", ()):
        poly = shapely.Polygon(p["poly"]); m = p.get("material", "field")
        if m not in names: names.append(m)
        mat[shapely.contains_xy(poly, cx, cz)] = names.index(m)
    mi = {m: env.mat(m) for m in names}
    # front-facing and on-canvas cells
    view = (cam.eye - np.stack([cx, cy, cz], -1)) if cam.projection != "orthographic" else np.broadcast_to(-cam.R[2], nrm.shape)
    front = np.sum(nrm * view, -1) > 0
    z_ok = C[..., 2] > cam.near if cam.projection != "orthographic" else np.ones(C.shape[:2], bool)
    all_z = z_ok[:-1, :-1] & z_ok[1:, :-1] & z_ok[:-1, 1:] & z_ok[1:, 1:]
    xmn = np.minimum.reduce([xy[:-1, :-1, 0], xy[:-1, 1:, 0], xy[1:, :-1, 0], xy[1:, 1:, 0]]); xmx = np.maximum.reduce([xy[:-1, :-1, 0], xy[:-1, 1:, 0], xy[1:, :-1, 0], xy[1:, 1:, 0]])
    ymn = np.minimum.reduce([xy[:-1, :-1, 1], xy[:-1, 1:, 1], xy[1:, :-1, 1], xy[1:, 1:, 1]]); ymx = np.maximum.reduce([xy[:-1, :-1, 1], xy[:-1, 1:, 1], xy[1:, :-1, 1], xy[1:, 1:, 1]])
    on = all_z & (xmx >= -12) & (xmn <= W + 12) & (ymx >= -12) & (ymn <= H + 12) & (xmx - xmn < W * 1.2)
    for cl in T.s.get("cliffs", ()):                                       # the steep band under a cliff is drawn by cliff3d as a real wall; terrain cells there would paint over it
        if cl.get("mesh", True):
            sd_ = line_sd(G.X, G.Z, cl["line"]) * float(cl.get("side", 1)); low = np.minimum.reduce([sd_[:-1, :-1], sd_[:-1, 1:], sd_[1:, :-1], sd_[1:, 1:]]); hi = np.maximum.reduce([sd_[:-1, :-1], sd_[:-1, 1:], sd_[1:, :-1], sd_[1:, 1:]])
            on &= ~((hi > -.3) & (low < float(cl.get("w", 3)) * 1.12))           # a cell straddling the wall would paint a false plane across it
    if T.level is not None:
        Y = Pw[..., 1]; wet = (Y[:-1, :-1] < T.level).astype(int) + (Y[1:, :-1] < T.level) + (Y[:-1, 1:] < T.level) + (Y[1:, 1:] < T.level)
    else: wet = np.zeros(on.shape, int)
    items = []; tufts_items = []; s_cell = max(1.2, float(spec.get("cell", 9.0)) * .5)
    for b, (r0, r1) in enumerate(G.bands):
        keep = np.zeros(on.shape, bool); keep[max(r0 - 1, 0):r1, :] = True                   # one extra row toward the viewer, painted over by the next nearer band: no seam
        mask = keep & on & front & (wet == 0)
        if T.level is not None: partial = keep & on & (wet > 0) & (wet < 4)
        else: partial = np.zeros(on.shape, bool)
        if not mask.any() and not partial.any(): continue
        d = float(np.mean(cr[r0:r1])); pieces = []
        cls = (mat.astype(int) * 16 + ((tone * 2).astype(int) + 8))
        vals = np.unique(cls[mask | partial]); polys = {}
        for v in vals:
            pp = _cell_polys(xy, mask & (cls == v))
            if len(pp): polys[int(v)] = list(pp)
        if partial.any():
            for (i, j) in np.argwhere(partial):
                ring = _clip_cell([Pw[i, j], Pw[i, j + 1], Pw[i + 1, j + 1], Pw[i + 1, j]], T.level, keep_above=True)
                if ring is None: continue
                pr = cam.project(ring); pg = Polygon(pr)
                if pg.is_valid and not pg.is_empty and pg.area > .01: polys.setdefault(int(cls[i, j]), []).append(pg)
        if not polys: continue
        band_all = _union([g for lst in polys.values() for g in lst]).buffer(.45, quad_segs=2); rmin_band = float(G.key_rows[r0]); row_h = float(np.median(np.abs(np.diff(xy[r0:r1, ::16, 1], axis=0)))) if r1 - r0 >= 1 else 0.0
        area = {v: sum(p.area for p in lst) for v, lst in polys.items()}
        order = sorted(polys, key=lambda v: -area[v])
        for rank, v in enumerate(order):
            g = _union(polys[v]).buffer(.3, quad_segs=2)
            g = _smooth_g(g, min(16.0, max(s_cell, row_h * .85, rmin_band / 50.0))) if rank else band_all
            if rank and not g.is_empty:                                     # no scraps: a tone patch has to be big enough to be a plane
                a_min = (max(s_cell, row_h * .85) * 3.2) ** 2; parts_ = [q for q in getattr(g, "geoms", [g]) if q.area >= a_min]; g = unary_union(parts_) if parts_ else Polygon()
            if g.is_empty: continue
            pieces.append((g, env.col(mi[names[v // 16]], (v % 16 - 8) / 2.0, d), 1.0))
        rmin, rmax = float(G.key_rows[r0]), float(G.key_rows[r1])
        if float(spec.get("tufts", 1.0)) > 0:
            mid_key = (rmin + rmax) / 2; scale = cam.f / max(mid_key, .5)
            if scale > 6:                                                   # estimated: below about 6 units per metre a tuft is under 3 units tall and reads as noise (BG_LOW_DETAIL)
                x_all = G.X[r0:r1 + 1]; z_all = G.Z[r0:r1 + 1]
                tf = tufts(T, cam, env, None, seed_of(name, b), float(x_all.min()), float(x_all.max()), float(z_all.min()), float(z_all.max()), rmin, rmax, float(spec.get("tuft_spacing", 40.0)), float(spec.get("tuft_h", .24)))
                if tf: tufts_items.append({"id": f"t{b:02d}", "key": rmax - 2e-3, "near": rmin, "pieces": tf, "geom": None, "zone": "near" if rmax < 22 else "mid" if rmax < 240 else "far", "cells": 0, "reflect": False, "kind": "tufts"})
        zone = "near" if rmax < 22 else "mid" if rmax < 240 else "far"
        items.append({"id": f"b{b:02d}", "key": float(G.key_rows[r1]), "near": rmin, "pieces": pieces, "geom": band_all, "zone": zone, "cells": int(mask.sum() + partial.sum()), "reflect": rmin < 1e9})
    for pi, p in enumerate(spec.get("patches", ())):                       # crop rows and furrows: a field is drawn as worked ground, not a colour patch
        poly = shapely.Polygon(p["poly"]).buffer(0); x0p, z0p, x1p, z1p = poly.bounds; dmid = float(depth_key(cam, (x0p + x1p) / 2, (z0p + z1p) / 2)); Sp = cam.f / max(dmid, 1.0)
        if Sp < 4 or dmid > 600: continue
        ang = math.radians(float(p.get("rows_deg", 20))); ux, uz = math.cos(ang), math.sin(ang); nx_, nz_ = -uz, ux; spacing = float(p.get("rows_m", 2.2)); half = max(x1p - x0p, z1p - z0p); cc = np.array([(x0p + x1p) / 2, (z0p + z1p) / 2]); rows_p = []
        for k in np.arange(-half, half, spacing):
            a = cc + np.array([ux, uz]) * -half + np.array([nx_, nz_]) * k; b = cc + np.array([ux, uz]) * half + np.array([nx_, nz_]) * k
            seg = LineString([a, b]).intersection(poly)
            if seg.is_empty or seg.geom_type != "LineString": continue
            xs_, zs_ = np.asarray(seg.coords).T; xs_ = np.linspace(xs_[0], xs_[-1], 16); zs_ = np.linspace(zs_[0], zs_[-1], 16); ys_ = T.height(xs_, zs_) + .03
            xy_r = cam.project(np.column_stack([xs_, ys_, zs_])); kk = np.asarray(depth_key(cam, xs_, zs_)); wr = max(.3, Sp * .018)
            if float(kk.min()) < cam.near: continue
            sp = taper_strip(xy_r, wr, wr * .6)
            if sp is not None and not sp.is_empty: rows_p.append((sp, env.col(p.get("material", "field"), -.8, dmid), .8))
        if rows_p: items.append({"id": f"p{pi}", "key": float(dmid) - 1e-2, "near": dmid, "pieces": rows_p, "geom": None, "zone": "mid", "cells": 0, "reflect": False, "kind": "path"})
    return G, items + tufts_items


def _clip_cell(q, level, keep_above=True):
    """clip a world quad by the plane y=level; ring of the part above (or below, projected at level) or None"""
    out = []; n = 4
    for i in range(n):
        a, b = np.asarray(q[i], float), np.asarray(q[(i + 1) % n], float); ina = (a[1] >= level) == keep_above; inb = (b[1] >= level) == keep_above
        if ina: out.append(a.copy() if keep_above else np.array([a[0], level, a[2]]))
        if ina != inb:
            t = (level - a[1]) / (b[1] - a[1]); c = a + (b - a) * t; c[1] = level; out.append(c)
    return np.array(out) if len(out) >= 3 else None


# ---------- draped surfaces: paths, shadows, aprons
def drape_ring(cam, T, xz, lift=.02):
    xz = np.asarray(xz, float)
    y = T.height(xz[:, 0], xz[:, 1]) + lift
    return cam.project_ring(np.column_stack([xz[:, 0], y, xz[:, 1]]))


def drape_poly(cam, T, poly, lift=.02):
    """a shapely polygon on the ground -> its canvas polygon, draped over the height function"""
    out = []
    geoms = [poly] if poly.geom_type == "Polygon" else [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"]
    for g in geoms:
        r = drape_ring(cam, T, _dense(np.asarray(g.exterior.coords)[:-1]), lift)
        if r is None or len(r) < 3: continue
        p = PS._poly(r)
        if p is None: continue
        for h in g.interiors:
            rh = drape_ring(cam, T, _dense(np.asarray(h.coords)[:-1]), lift)
            if rh is not None and len(rh) >= 3:
                q = PS._poly(rh)
                if q is not None: p = p.difference(q)
        out.append(p)
    return unary_union(out) if out else None


def _dense(P, step=None):
    P = np.asarray(P, float); e = np.roll(P, -1, 0) - P; L = float(np.hypot(e[:, 0], e[:, 1]).sum()); step = step or max(L / 200, .25); out = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        n = max(1, int(np.hypot(*(b - a)) / step))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n, endpoint=False)]
    return np.array(out)


def annulus(cam, G, rmin, rmax):
    """world polygon of the part of the viewing fan between two depth keys, so draped marks are cut at the same bands the terrain uses"""
    eye = cam.eye
    if cam.projection == "orthographic":
        f = cam.R[2].copy(); f[1] = 0; f = PS.unit(f); s = np.array([f[2], -f[0]])
        far = float(G.Rr.max()) + 1e4; a, b = rmin - 1e5, rmax - 1e5
        o = eye[[0, 2]]
        p = [o + f[[0, 2]] * a - s * far, o + f[[0, 2]] * a + s * far, o + f[[0, 2]] * b + s * far, o + f[[0, 2]] * b - s * far]
        return Polygon(p)
    A = np.linspace(-math.pi, math.pi, 121)
    x = eye[0] + np.sin(A) * rmax; z = eye[2] + np.cos(A) * rmax; x2 = eye[0] + np.sin(A) * rmin; z2 = eye[2] + np.cos(A) * rmin
    return Polygon(np.column_stack([x, z]), holes=[np.column_stack([x2, z2])])


def spline(points, step=1.0):
    """Catmull-Rom through world (x, z) control points, resampled every `step` metres"""
    P = np.asarray(points, float); P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]; n = max(2, int(np.hypot(*(p2 - p1)) / step))
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2]); return np.array(out)


def path_strip(points, width, seed, wander=.25, step=.8):
    """(centre line Nx2, left edge, right edge, strip polygon) in world xz: a path with a slightly uneven width, wandering a little"""
    C = spline(points, step); n = len(C); s = np.arange(n) * step
    d = np.gradient(C, axis=0); d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]; nx = np.column_stack([d[:, 1], -d[:, 0]])
    off = wander * vnoise(s, np.zeros(n), 9.0, seed) * width; C = C + nx * off[:, None]
    w = width * (1 + .28 * vnoise(s, np.zeros(n) + 3, 5.0, seed + 1) + .12 * vnoise(s, np.zeros(n) + 8, 1.7, seed + 2)) / 2
    L = C + nx * w[:, None]; R = C - nx * w[:, None]
    poly = Polygon(np.vstack([L, R[::-1]])).buffer(0)
    return C, L, R, poly


def render_path(cam, T, env, G, name, spec):
    """{id, key, pieces} per terrain band: base, worn centre, grassy margins, stones near the camera. Cut at terrain bands so a hill hides what is behind it."""
    W, H = cam.W, cam.H; width = float(spec.get("w", 2.0)); seed = seed_of(name, spec.get("seed", 1)); C, Le, Ri, poly = path_strip(spec["points"], width, seed, float(spec.get("wander", .22)))
    inner = Polygon(np.vstack([C + (Le - C) * .42, C + (Ri - C)[::-1] * .42])).buffer(0)
    items = []; mat = spec.get("material", "dirt")
    for b, (r0, r1) in enumerate(G.bands):
        rmin, rmax = float(G.key_rows[r0]), float(G.key_rows[r1]); ring = annulus(cam, G, rmin, rmax)
        g = poly.intersection(ring)
        if g.is_empty: continue
        sc = cam.f / max((rmin + rmax) / 2, .5); d = (rmin + rmax) / 2
        s = drape_poly(cam, T, g.buffer(0))
        if s is None or s.is_empty: continue
        s = s.buffer(.2, quad_segs=2)
        cc = C[(depth_key(cam, C[:, 0], C[:, 1]) >= rmin) & (depth_key(cam, C[:, 0], C[:, 1]) < rmax)]
        lam = float(np.mean(T.normal(cc[:, 0], cc[:, 1]) @ env.sun)) if len(cc) else .6
        t0 = float(np.clip((lam - .6) * .35, -.14, .1))
        pieces = [(s, env.col(mat, t0, d), 1.0)]
        i2 = inner.intersection(ring)
        if not i2.is_empty:
            q = drape_poly(cam, T, i2.buffer(0), lift=.03)
            if q is not None and not q.is_empty: pieces.append((q.intersection(s), env.col(mat, t0 + .8, d), 1.0))
        if sc > 22:                                                      # estimated: margins and stones only where they read as more than a speck
            rs = np.random.default_rng(seed_of(name, b)); bnd = np.asarray(s.exterior.coords) if s.geom_type == "Polygon" else None
            if bnd is not None:
                edge = s.exterior
                count = int(min(180, edge.length / max(sc * .25, 2)))
                for k in range(count):
                    pt = edge.interpolate(rs.uniform(0, edge.length)); h = sc * rs.uniform(.08, .2)
                    if pt.y < 0 or pt.y > H: continue
                    pieces.append((_blade(pt.x, pt.y, h, rs.uniform(-.5, .5) * h, max(.5, h * .16), rs), env.col(rs.choice(["grass", "grass2"]), rs.uniform(-.4, .8), d), 1.0))
            n_st = int(min(60, s.area / max((sc * .9) ** 2, 12)))
            for k in range(n_st):
                u = rs.uniform(0, 1); pts = s.representative_point(); minx, miny, maxx, maxy = s.bounds
                px, py = rs.uniform(minx, maxx), rs.uniform(miny, maxy)
                rr = sc * rs.uniform(.03, .09); pg = blob(px, py, rr, rr * .55, rs, lobes=3, rough=.25, n=10)
                if not s.contains(Point(px, py)): continue
                pieces.append((pg, env.col("rock2" if rs.uniform() > .5 else "rock", t0 + rs.uniform(-.6, .8), d), 1.0))
                pieces.append((pg.buffer(-rr * .3), env.col("rock2", t0 + 1.0, d), .7)) if rr > 1.5 else None
        items.append({"id": f"b{b:02d}", "key": rmax - 1e-3, "near": rmin, "pieces": [p for p in pieces if p and not p[0].is_empty], "geom": s, "reflect": False})
    return items, {"center": np.round(C, 3).tolist()}


def cast_ellipse(cam, T, env, at, rx, ry_h, width=None):
    """the shadow a mass of height ry_h and radius rx at (x, z) lays on the ground, away from the sun (ground polygon)"""
    sun = env.sun; L = min(ry_h / max(sun[1], .15) * .85, ry_h * 1.5); dirxz = -PS.unit([sun[0], sun[2]]); wide = width or rx
    t = np.linspace(0, TAU, 28, endpoint=False); ct = np.cos(t); st = np.sin(t)
    cx, cz = at[0] + dirxz[0] * L * .5, at[1] + dirxz[1] * L * .5; px = np.array([dirxz[1], -dirxz[0]])
    bump = 1 + .16 * np.sin(t * 5 + float(at[0]) * .7) + .1 * np.sin(t * 11 + float(at[1]) * 1.1)            # a scalloped edge: the shadow of a mass of leaves, not an ellipse
    x = cx + (dirxz[0] * ct * (L * .55 + rx * .35) + px[0] * st * wide) * bump
    z = cz + (dirxz[1] * ct * (L * .55 + rx * .35) + px[1] * st * wide) * bump
    return Polygon(np.column_stack([x, z])).buffer(0)


# ===================================================================== blobs and small shapes
def blob(x, y, rx, ry, rng, lobes=7, rough=.12, n=44, phase=None):
    """an organic rounded mass with cusped lobes (foliage, clouds, rocks at a distance)"""
    a = np.linspace(0, TAU, n, endpoint=False); ph = rng.uniform(0, TAU, 3) if phase is None else phase
    r = 1 + rough * (np.sin(a * 2 + ph[0]) * .6 + np.sin(a * 5 + ph[1]) * .25) + rough * 1.2 * np.abs(np.sin(a * lobes / 2 + ph[2]))
    return Polygon(np.column_stack([x + np.cos(a) * rx * r, y + np.sin(a) * ry * r])).buffer(0)


def taper_strip(pts, w0, w1, rng=None, wob=0.0):
    """a polygon around a polyline tapering from half-width w0 to w1"""
    P = np.asarray(pts, float)
    if len(P) < 2: return None
    d = np.gradient(P, axis=0); d = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]; n = np.column_stack([-d[:, 1], d[:, 0]])
    w = np.linspace(w0, w1, len(P))
    if rng is not None and wob: w = w * (1 + rng.uniform(-wob, wob, len(P)))
    ring = np.vstack([P + n * w[:, None], (P - n * w[:, None])[::-1]])
    p = Polygon(ring)
    return p if p.is_valid else p.buffer(0)


# ===================================================================== trees
# species table: every number is estimated from general botanical habit (no landscape book in the research). Excurrent = a leader to the top (pine); decurrent = a broad fork (oak);
# fastigiate = branches hugging the stem (poplar); weeping = long hanging strands (willow); palm = a crown of arching fronds.
SPECIES = {
    "oak": dict(habit="decurrent", trunk=.30, limbs=(4, 6), spread=(36, 70), limb_len=.40, orders=3, child=(2, 3), shrink=.66, crown_r=.60, squash=.95, cluster=.17, foliage="foliage", bark="bark", leaf="broad", deciduous=True, r_ratio=.030),
    "birch": dict(habit="decurrent", trunk=.52, limbs=(3, 5), spread=(18, 38), limb_len=.32, orders=3, child=(2, 3), shrink=.7, crown_r=.32, squash=1.25, cluster=.085, foliage="foliage2", bark="birch", leaf="airy", deciduous=True, r_ratio=.017),
    "pine": dict(habit="excurrent", tiers=(9, 13), whorl=(3, 5), crown_r=.27, cluster=.11, foliage="pine", bark="bark", leaf="needle", deciduous=False, r_ratio=.024),
    "poplar": dict(habit="fastigiate", tiers=(18, 24), whorl=(3, 5), crown_r=.15, cluster=.075, foliage="foliage", bark="bark", leaf="broad", deciduous=True, r_ratio=.018),
    "willow": dict(habit="weeping", trunk=.28, limbs=(3, 5), spread=(28, 55), limb_len=.34, crown_r=.55, cluster=.13, foliage="foliage2", bark="bark", leaf="strand", deciduous=True, r_ratio=.035),
    "palm": dict(habit="palm", fronds=(13, 17), crown_r=.34, foliage="foliage", bark="dirt2", leaf="frond", deciduous=False, r_ratio=.022),
    "dead": dict(habit="decurrent", trunk=.40, limbs=(3, 5), spread=(30, 62), limb_len=.34, orders=4, child=(2, 3), shrink=.64, crown_r=.5, squash=1.0, cluster=0, foliage="foliage", bark="rock3", leaf="none", deciduous=True, r_ratio=.03),
}
LOD_TREE_PX = (260.0, 90.0, 28.0)                                       # estimated: canvas units tall where a tree gains or loses a level of detail


class Skeleton:
    __slots__ = ("segs", "clusters", "strands", "H", "species", "main_count", "roots", "crown_c", "crown_r", "structure")


def _rotate_dir(d, az, ang):
    """d tilted by ang (deg) away from itself, spinning around it by az"""
    d = PS.unit(d); ref = np.array([0, 0, 1.0]) if abs(d[1]) > .9 else np.array([0, 1.0, 0])
    u = PS.unit(np.cross(d, ref)); v = np.cross(d, u); a = math.radians(ang)
    return PS.unit(d * math.cos(a) + (u * math.cos(az) + v * math.sin(az)) * math.sin(a))


def tree_skeleton(species, H, seed, variant=0, leafless=False):
    """Branches, foliage masses and roots in local metres, base at the origin. Two random streams: `seed` fixes the structure (fork count, heights, limb directions, whorls);
    `variant` only jitters within it, so a variation keeps its underlying shape (spec: variation preserving structure)."""
    S = SPECIES[species]; A = np.random.default_rng(seed_of(species, seed)); B = np.random.default_rng(seed_of(species, seed, variant, "v"))
    K = Skeleton(); K.segs = []; K.clusters = []; K.strands = []; K.H = H; K.species = species; K.roots = []; K.structure = {}
    r_base = S["r_ratio"] * H; habit = S["habit"]; leafy = not (leafless and S.get("deciduous")) and S.get("leaf") != "none"
    rng_sign = lambda: 1.0 if B.uniform() > .5 else -1.0

    def chain(a, b, ra, rb, order, n=4, bend=.05):
        """a gently bent limb as n linked segments"""
        pts = [np.asarray(a, float)]; ax = np.asarray(b, float) - a; L = float(np.linalg.norm(ax)); perp = PS.unit(np.cross(ax, [.3, .2, 1.0]))
        for i in range(1, n + 1):
            t = i / n; p = np.asarray(a, float) + ax * t + perp * math.sin(t * math.pi) * L * bend * B.uniform(.6, 1.4)
            pts.append(p)
        for i in range(n):
            K.segs.append((pts[i], pts[i + 1], ra + (rb - ra) * i / n, ra + (rb - ra) * (i + 1) / n, order))
        return pts[-1]

    if habit in ("decurrent", "weeping"):
        lean = np.array([A.uniform(-.05, .05), 0, A.uniform(-.05, .05)]); t_top = np.array([0, S["trunk"] * H, 0]) + lean * H * .3
        r_top = r_base * .68; chain(np.zeros(3), t_top, r_base, r_top, 0, 5, .025)
        n_limbs = int(A.integers(*S["limbs"], endpoint=True)); K.main_count = n_limbs; K.structure["limb_az"] = []
        share = math.sqrt(1.0 / max(n_limbs, 1)) * 1.2                     # estimated: da Vinci's rule of thumb, parent area about the sum of its children
        for i in range(n_limbs):
            az = TAU * (i + A.uniform(-.25, .25)) / n_limbs; ang = float(A.uniform(*S["spread"])); L = S["limb_len"] * H * float(A.uniform(.88, 1.1))
            K.structure["limb_az"].append(round(az, 4))
            d0 = PS.unit([math.cos(az) * math.sin(math.radians(ang)), math.cos(math.radians(ang)), math.sin(az) * math.sin(math.radians(ang))])
            d = PS.unit(d0 + B.normal(0, .035, 3)); Lv = L * float(B.uniform(.95, 1.05))
            tip = chain(t_top, t_top + d * Lv, r_top * share, r_top * share * .55, 1, 4, .08)
            if habit == "weeping":
                _weeping_strands(S, K, A, B, tip, d, H, i)
                continue
            def fork(p, dir_, L_, r_, order, gr):
                kids = int(A.integers(*S["child"], endpoint=True)) if order < S["orders"] else 0
                if not kids:
                    if leafy and S["cluster"] > 0:
                        for _ in range(int(A.integers(1, 3))):
                            c = p + PS.unit(dir_) * L_ * float(B.uniform(.1, .4)) + B.normal(0, .025 * H, 3)
                            K.clusters.append((c, S["cluster"] * H * float(A.uniform(.8, 1.2)) * float(B.uniform(.92, 1.08)), gr))
                    return
                for k in range(kids):
                    d2 = _rotate_dir(np.asarray(dir_) + np.array([0, .32, 0]), float(A.uniform(0, TAU)) + float(B.normal(0, .15)), float(A.uniform(22, 52)) + float(B.normal(0, 3)))
                    L2 = L_ * S["shrink"] * float(A.uniform(.85, 1.1)); rc = r_ * (1 / math.sqrt(kids) * 1.1)
                    tip2 = chain(p, p + d2 * L2 * float(B.uniform(.95, 1.05)), rc, rc * .6, order + 1, 2, .06)
                    fork(tip2, d2, L2, rc * .6, order + 1, gr)
            fork(tip, d, L * S["shrink"], r_top * share * .55, 1, i)
    elif habit in ("excurrent", "fastigiate"):
        tiers = int(A.integers(*S["tiers"], endpoint=True)); K.main_count = tiers; K.structure["tiers"] = tiers; whorl_lo, whorl_hi = S["whorl"]
        lean = np.array([A.uniform(-.015, .015), 0, A.uniform(-.015, .015)]) * H; chain(np.zeros(3), np.array([0, H * .98, 0]) + lean, r_base, r_base * .05, 0, 8, .004)
        start = .36 if habit == "excurrent" else .08
        for t in range(tiers):
            f = start + (1 - start) * (t + .5 * float(A.uniform(.3, .7))) / tiers
            axis_p = lean * f + np.array([0, f * H, 0]); whorl = int(A.integers(whorl_lo, whorl_hi, endpoint=True)); az0 = float(A.uniform(0, TAU))
            for w in range(whorl):
                az = az0 + TAU * (w + float(B.normal(0, .08))) / whorl; env = max(.08, 1 - f) if habit == "excurrent" else math.sin(max(.05, f) * math.pi) ** .6
                L = S["crown_r"] * H * env * float(A.uniform(.85, 1.1)) * (1.45 if habit == "excurrent" else 1.0); droop = (-18 + 40 * f) if habit == "excurrent" else 72
                if habit == "excurrent": droop = -22 + 58 * f ** 2
                ad = math.radians(droop); d = PS.unit([math.cos(az) * math.cos(ad), math.sin(ad), math.sin(az) * math.cos(ad)]); tip = chain(axis_p, axis_p + d * L, r_base * .16 * env, r_base * .02, 1, 3, .04)
                if leafy:
                    n_c = 3 if habit == "excurrent" else 2
                    for j in range(n_c):
                        u = (j + 1) / (n_c + .2); c = axis_p + (tip - axis_p) * u + B.normal(0, .012 * H, 3); rr = S["cluster"] * H * (.55 + .7 * env) * float(B.uniform(.9, 1.1))
                        K.clusters.append((c, rr, t))
    elif habit == "palm":
        bend = np.array([A.uniform(-.14, .14), 0, A.uniform(-.14, .14)]) * H; pts = [bend * (i / 8) ** 2 + np.array([0, H * .95 * i / 8, 0]) for i in range(9)]
        for i in range(8): K.segs.append((pts[i], pts[i + 1], r_base * (1 - .5 * i / 8), r_base * (1 - .5 * (i + 1) / 8), 0))
        n = int(A.integers(*S["fronds"], endpoint=True)); K.main_count = n; top = pts[-1]; az0 = float(A.uniform(0, 1))
        for i in range(n):
            az = (i + az0 + float(B.normal(0, .05))) * 2.39996; rise = float(A.uniform(.05, .75)); L = S["crown_r"] * H * float(A.uniform(.9, 1.15))
            pts2 = [top]; d = PS.unit([math.cos(az) * .9, rise, math.sin(az) * .9]); p = top.copy()
            for t in range(12):
                d = PS.unit(d + np.array([0, -.11, 0])); p = p + d * L / 12; pts2.append(p.copy())
            K.strands.append({"pts": np.array(pts2), "kind": "frond", "group": i})
    K.crown_c = None; K.crown_r = None
    if K.clusters:
        P = np.array([c[0] for c in K.clusters]); K.crown_c = P.mean(0); K.crown_r = float(np.max(np.linalg.norm(P - K.crown_c, axis=1)))
    elif K.strands:
        P = np.vstack([s["pts"] for s in K.strands]); K.crown_c = P.mean(0); K.crown_r = float(np.max(np.linalg.norm(P - K.crown_c, axis=1)))
    if habit != "palm":                                                    # roots: flares in the trunk's own directions, reaching out and down into the ground
        n_root = int(A.integers(5, 8, endpoint=True)); roots = []
        for i in range(n_root):
            az = TAU * (i + float(A.uniform(-.25, .25))) / n_root; L = r_base * float(A.uniform(3.2, 5.8)); dx = np.array([math.cos(az), 0, math.sin(az)])
            roots.append({"az": az, "L": L, "r": r_base * float(A.uniform(.35, .55))})
        K.roots = roots
    return K


def _weeping_strands(S, K, A, B, tip, d, H, group):
    n = 18
    for k in range(n):
        az = float(A.uniform(0, TAU)); off = np.array([math.cos(az), 0, math.sin(az)]) * float(A.uniform(0, S["crown_r"] * H * .7)) + np.array([0, float(A.uniform(-.05, .1)) * H, 0])
        p = tip + off; fall = float(A.uniform(.45, .78)) * H; p = p.copy(); pts = [p.copy()]
        out = PS.unit(np.array([off[0], 0, off[2]]) + B.normal(0, .08, 3))
        for j in range(8):
            t = (j + 1) / 8; pts.append(p + out * .06 * H * t ** .6 + np.array([0, -fall * t ** 1.4, 0]) + B.normal(0, .004 * H, 3))
        K.strands.append({"pts": np.array(pts), "kind": "strand", "group": group})
    # the crown's own soft top masses, in the limb directions
    for j in range(3):
        c = tip + np.array([0, .03 * H, 0]) + B.normal(0, .05 * H, 3); K.clusters.append((c, S["cluster"] * H * float(A.uniform(.9, 1.3)), group))


def tree_lod(px):
    a, b, c = LOD_TREE_PX
    return 0 if px >= a else 1 if px >= b else 2 if px >= c else 3


def draw_tree(cam, T, env, K, at, rot=0.0, lod="auto", d_override=None, tone_shift=0.0, aerial=True):
    """-> ({part: pieces}, info). Painted with masses: foliage shadow, midtone and lit tops sit on form; the bark and leaf dabs appear only where they can read."""
    S = SPECIES[K.species]; R = PS.rot_y(float(rot)); base = np.asarray(at, float)
    W = lambda p: base + R @ np.asarray(p, float)
    if cam.projection != "orthographic" and float(cam.to_cam(base[None])[0, 2]) < cam.near + .05:   # behind the lens: nothing to draw, and projection would blow up
        return {"roots": [], "back": [], "trunk": [], "front": []}, {"lod": 3, "px": 0.0, "pieces": 0, "sil": None, "d": float(depth_key(cam, base[0], base[2])), "base_xy": [0.0, 0.0]}
    d = float(depth_key(cam, base[0], base[2])) if d_override is None else d_override; ad = d if aerial else 0.0
    top_y = base + np.array([0, K.H, 0]); a_s, b_s = cam.project(np.array([base, top_y])); px = float(np.hypot(*(b_s - a_s)))
    l = tree_lod(px) if lod == "auto" else int(lod)
    leaf = S["foliage"]; bark = S["bark"]
    sd = cam.project(np.array([base + np.array([0, K.H * .5, 0])]))[0]; sd2 = cam.project(np.array([base + np.array([0, K.H * .5, 0]) + env.sun]))[0]
    sdir = sd2 - sd; sdir = sdir / max(float(np.hypot(*sdir)), 1e-6)
    scale_at = px / K.H
    rng = np.random.default_rng(seed_of(K.species, round(base[0], 2), round(base[2], 2), "draw"))
    parts = {"roots": [], "back": [], "trunk": [], "front": []}; trunk_depth = float(np.linalg.norm(cam.eye - base)); bot_y_px = a_s[1]
    # ----- wood
    wood, shadow_side, lit_side, bark_lines = [], [], [], []
    for (a, b, ra, rb, order) in K.segs:
        if (l == 3 and order > 0) or (l == 2 and order > 1) or (l == 1 and order > 2): continue
        pa, pb = W(a), W(b)
        if cam.projection != "orthographic" and float(np.min(cam.to_cam(np.array([pa, pb]))[:, 2])) < cam.near: continue
        xy = cam.project(np.array([pa, pb]))
        sa, sb = cam.scale_at(pa), cam.scale_at(pb); wa, wb = max(.45, ra * sa), max(.3, rb * sb)
        v = xy[1] - xy[0]; L = float(np.hypot(*v))
        if L < .5: continue
        d0 = v / L; n = np.array([-d0[1], d0[0]]); quad = Polygon([xy[0] + n * wa, xy[1] + n * wb, xy[1] - n * wb, xy[0] - n * wa]).buffer(0)
        wood.extend([quad, Point(*xy[1]).buffer(wb, quad_segs=3), Point(*xy[0]).buffer(wa, quad_segs=3)])
        if order <= 1 and l <= 1 and wa > 1.2:
            side = 1 if (n @ sdir) < 0 else -1
            shadow_side.append(Polygon([xy[0] + n * wa * side, xy[1] + n * wb * side, xy[1] + n * wb * side * .1, xy[0] + n * wa * side * .1]).buffer(0))
            lit_side.append(Polygon([xy[0] - n * wa * side, xy[1] - n * wb * side, xy[1] - n * wb * side * .55, xy[0] - n * wa * side * .55]).buffer(0))
            if l == 0 and order == 0: _bark(bark_lines, xy, wa, wb, n, d0, L, rng, K.species)
    parts_trunk = parts["trunk"]
    if wood:
        g = shapely.union_all(np.array(wood, dtype=object)); parts_trunk.append((g, env.col(bark, tone_shift, ad), 1.0))
        if shadow_side:
            sh = unary_union(shadow_side).intersection(g)
            if not sh.is_empty: parts_trunk.append((sh, env.col(bark, -1.3 + tone_shift, ad), 1.0))
        if lit_side:
            lt = unary_union(lit_side).intersection(g)
            if not lt.is_empty: parts_trunk.append((lt, env.col(bark, 1.0 + tone_shift, ad), 1.0))
        parts_trunk += [(g2, env.col(c2, t2 + tone_shift, ad), 1.0) for g2, c2, t2 in bark_lines]
    # ----- roots: flares that spread on the actual ground and dip under it
    if l <= 1 and K.roots:
        for r in K.roots:
            dx = R @ np.array([math.cos(r["az"]), 0, math.sin(r["az"])]); pts = []
            for t in np.linspace(0, 1, 7):
                q = base + dx * r["L"] * t; gy = T.y(q[0], q[2]) if T is not None else base[1]
                y = gy + S["r_ratio"] * K.H * (1.15 * (1 - t) ** 2 - .5 * t)             # rises from under the soil to meet the trunk flare
                pts.append([q[0], y, q[2]])
            xy = cam.project(np.array(pts)); sa = cam.scale_at(base); w0 = max(.5, r["r"] * sa)
            poly = taper_strip(xy, w0, .3)
            if poly is None or poly.is_empty: continue
            parts["roots"] += [(poly, env.col(bark, tone_shift + (.5 if dx[0] * env.sun[0] + dx[2] * env.sun[2] > 0 else -.6), ad), 1.0)]
            if l == 0: parts["roots"].append((taper_strip(xy - np.array([0, -w0 * .55]), w0 * .32, .15), env.col(bark, -1.4 + tone_shift, ad), 1.0))
    # ----- foliage masses
    if K.clusters:
        C = np.array([W(c[0]) for c in K.clusters]); radii = np.array([c[1] for c in K.clusters]); xy = cam.project(C); z = cam.to_cam(C)[:, 2]; order = np.argsort(-z)
        center = W(K.crown_c); span = max(K.crown_r, .01)
        budget = [int(4200)]; needle = S["leaf"] == "needle"
        for i in order:
            c = C[i]; r_px = radii[i] * cam.scale_at(c); nrm = PS.unit((c - center) / span + np.array([0, .35, 0]))
            t = float(np.clip(nrm @ env.sun * 1.4, -1.6, 1.1)) + tone_shift; tp = "back" if z[i] > float(cam.to_cam(base[None])[0, 2]) else "front"
            squash = .55 if needle else .9
            rs = np.random.default_rng(seed_of(K.species, i, round(base[0], 1), round(base[2], 1)))
            if l >= 3:
                parts[tp].append((blob(xy[i, 0], xy[i, 1], r_px, r_px * squash, rs, 5, .1, 16), env.col(leaf, t - .1, ad), 1.0)); continue
            # masses of leaves: a big close cluster is a heap of smaller ones (form shading across the heap, the shadow side painted first)
            subs = [(xy[i, 0], xy[i, 1], r_px, 0.0)]
            if l == 0 and r_px > 46:
                n_s = int(min(30, r_px / 9)); a = rs.uniform(0, TAU, n_s); rr = np.sqrt(rs.uniform(.02, 1, n_s)) * .78; r_s = r_px * rs.uniform(.2, .36, n_s)
                sx = xy[i, 0] + np.cos(a) * rr * r_px; sy = xy[i, 1] + np.sin(a) * rr * r_px * squash
                sh = (np.cos(a) * rr * sdir[0] + np.sin(a) * rr * sdir[1]) * .9 + .35 * sy * 0
                subs = [(sx[k], sy[k], r_s[k], float(sh[k])) for k in np.argsort(sh)]
            for sx0, sy0, r_s, ds in subs:
                t2 = t + ds + float(rs.uniform(-.18, .18))
                lobes = 11 if needle else 8; rough = .26 if needle else .17; nrep = 44 if l == 0 else 26 if l == 1 else 14
                g = blob(sx0, sy0, r_s, r_s * squash, rs, lobes, rough, nrep)
                parts[tp].append((g, env.col(leaf, t2 - .7, ad), 1.0))
                if l <= 2:
                    o = sdir * r_s * .34; g2 = blob(sx0 + o[0], sy0 + o[1], r_s * .84, r_s * squash * .8, rs, lobes, rough, max(12, nrep // 2)).intersection(g)
                    if not g2.is_empty: parts[tp].append((g2, env.col(leaf, t2 + .1, ad), 1.0))
                if l <= 1:
                    for _ in range(int(rs.integers(2, 6))):                    # broken highlights on the sun side, not one bullseye
                        a_ = rs.uniform(-1.1, 1.1) + math.atan2(sdir[1], sdir[0]); dd = rs.uniform(.25, .7); r3 = r_s * rs.uniform(.11, .24)
                        g3 = blob(sx0 + math.cos(a_) * r_s * dd, sy0 + math.sin(a_) * r_s * dd * squash, r3, r3 * squash, rs, 5, .22, 10).intersection(g)
                        if not g3.is_empty: parts[tp].append((g3, env.col(leaf, t2 + .85 + rs.uniform(-.15, .2), ad), 1.0))
                if l == 0 and budget[0] > 0:
                    n_dab = int(min(30, r_s / 2.0)); leaf_len = max(2.0, r_s * .12) if not needle else max(1.6, r_s * .1); budget[0] -= n_dab
                    for _ in range(n_dab):
                        a = rs.uniform(0, TAU); rr = rs.uniform(.15, 1.05); px0 = sx0 + math.cos(a) * r_s * rr; py0 = sy0 + math.sin(a) * r_s * rr * squash; edge = rr > .9
                        val = t2 + .3 + rs.uniform(-.7, .7) + (math.cos(a) * sdir[0] + math.sin(a) * sdir[1]) * .55
                        ang = rs.uniform(0, math.pi) if not needle else rs.uniform(.3, 1.2) * (1 if rs.uniform() > .5 else -1); ca, sa = math.cos(ang), math.sin(ang); w_ = .42 if not needle else .16
                        pts = np.array([[-1, 0], [-.3, -w_], [1, 0], [-.3, w_]]) * leaf_len; pts = pts @ np.array([[ca, sa], [-sa, ca]]) + (px0, py0)
                        parts[tp].append((Polygon(pts), env.col(leaf, val if not edge else val - .5, ad), 1.0))
    if K.strands:
        for st in K.strands:
            if st["kind"] == "strand": parts_key = "front"
            else: parts_key = "front"
            pts = (np.asarray(st["pts"]) @ R.T) + base
            if l >= 3 and st["group"] % 2: continue
            xy = cam.project(pts); rs = np.random.default_rng(seed_of(K.species, st["group"], round(xy[0, 0]), round(xy[0, 1]), "s"))
            lam = float(PS.unit((pts[len(pts) // 2] - W(K.crown_c)) + np.array([0, .3 * K.crown_r, 0])) @ env.sun)
            t = float(np.clip(lam * 1.2, -1.2, 1.0)) + tone_shift + rs.uniform(-.25, .25)
            if st["kind"] == "strand":
                w = max(.5, K.H * .013 * cam.scale_at(pts[len(pts) // 2]))
                p = taper_strip(xy, w * .4, w * 1.1, rs, .25)
                if p is not None and not p.is_empty: parts[parts_key].append((p, env.col(leaf, t, ad), 1.0))
                if l <= 1:
                    for k in range(1, len(xy) - 1):
                        leaf_p = xy[k] + rs.normal(0, 1, 2) * w * .6; ll = w * 1.4
                        parts[parts_key].append((Polygon([leaf_p + (-ll * .25, -ll), leaf_p + (ll * .28, 0), leaf_p + (-ll * .25, ll)]), env.col(leaf, t + rs.uniform(-.3, .6), ad), 1.0))
            else:                                                            # a palm frond: a spine and two combs of leaflets
                L = np.hypot(*(xy[-1] - xy[0])); w_f = max(.8, L * .18)
                spine = taper_strip(xy, max(.7, w_f * .1), .3)
                if spine is not None: parts[parts_key].append((spine, env.col(leaf, t + .4, ad), 1.0))
                if l <= 1:
                    d_ = np.gradient(xy, axis=0); dn = np.column_stack([-d_[:, 1], d_[:, 0]]); dn = dn / np.maximum(np.hypot(dn[:, 0], dn[:, 1]), 1e-6)[:, None]
                    for side in (-1, 1):
                        for k in range(2, len(xy) - 1):
                            for sub in (0, .5):
                                q = xy[k] + (xy[min(k + 1, len(xy) - 1)] - xy[k]) * sub; n_ = dn[k]; tip = q + side * n_ * w_f * (1 - abs(k / len(xy) - .45)) + np.array([0, w_f * .55]); wf = max(.5, w_f * .07)
                                ln = Polygon([q + side * n_ * 0 - (wf, 0), tip, q + (wf, 0)]).buffer(0)
                                parts[parts_key].append((ln, env.col(leaf, t + rs.uniform(-.2, .5), ad), 1.0))
                else:
                    pl = taper_strip(xy, w_f * .25, .3)
                    if pl is not None: parts[parts_key].append((pl, env.col(leaf, t, ad), 1.0))
    sil = []
    for k in ("back", "front", "trunk", "roots"):
        for g, _, _ in parts[k][:60]: sil.append(g)
    return parts, {"lod": l, "px": px, "pieces": sum(len(v) for v in parts.values()), "sil": unary_union(sil) if sil else None, "d": d, "base_xy": a_s.tolist()}


def _bark(out, xy, wa, wb, n, d0, L, rng, species):
    """bark that follows the trunk: fissures for oak and pine, horizontal lenticels and scars for birch"""
    if species == "birch":
        for _ in range(int(min(60, L / 9))):
            t = rng.uniform(.05, .95); c = xy[0] * (1 - t) + xy[1] * t; w = wa + (wb - wa) * t; ln = w * rng.uniform(.4, 1.1); off = rng.uniform(-.7, .7) * w
            p = c + n * off; q = c + n * (off + ln); r = rng.uniform(.5, 1.0)
            out.append((Polygon([p - d0 * r, q - d0 * r * .3, q + d0 * r * .3, p + d0 * r]).buffer(0), "#3a3530", 0.0))
        return
    for _ in range(int(min(90, L / 4.5))):
        t = rng.uniform(0, .96); t2 = t + rng.uniform(.04, .14); off = rng.uniform(-.92, .92); w = wa + (wb - wa) * t
        a = xy[0] * (1 - t) + xy[1] * t + n * off * w; b = xy[0] * (1 - t2) + xy[1] * t2 + n * off * w * rng.uniform(.8, 1.1)
        g = taper_strip(np.array([a, (a + b) / 2 + n * rng.normal(0, .35), b]), max(.25, w * .05), .12)
        if g is not None and not g.is_empty: out.append((g, "bark", -1.8 if rng.uniform() > .2 else .9))


# ===================================================================== plants
PLANT_SPECIES = ("fern", "grass", "reed", "bush", "wildflower")     # estimated growth habits; differences are structural (fronds, blades, canes, twig framework, umbels), not just colour


def plant_marks(cam, T, env, species, at, h_m, seed, tone_shift=0.0):
    """-> pieces. Species-specific growth: a fern unrolls fronds from a crown; a reed stands in canes with seed heads; a bush has a twig framework under leaf masses; a flower stands on a thin stem with a head"""
    base = np.array([at[0], T.y(at[0], at[1]) if T is not None and len(at) == 2 else (at[1] if len(at) == 3 else 0), at[1] if len(at) == 2 else at[2]], float)
    if T is not None and len(at) == 2: base[1] = T.y(at[0], at[1])
    if cam.projection != "orthographic" and float(cam.to_cam(base[None])[0, 2]) < cam.near + .05: return [], {"px": 0.0, "base": [0.0, 0.0]}
    rs = np.random.default_rng(seed_of(species, seed, round(base[0], 2), round(base[2], 2))); d = float(depth_key(cam, base[0], base[2])); xy0 = cam.project(base[None])[0]; sc = cam.scale_at(base); H = h_m * sc; out = []
    if species == "grass":
        for _ in range(max(5, min(34, int(H / 2.2)))):
            dx = rs.uniform(-.55, .55) * H * .55; h2 = H * rs.uniform(.65, 1.25)
            out.append((_blade(xy0[0] + dx, xy0[1] + rs.uniform(-1.5, 1.5), h2, dx * rs.uniform(.5, 1.4), max(.6, H * .03), rs), env.col("grass2", rs.uniform(-.7, 1.0) + tone_shift, d), 1.0))
    elif species == "fern":
        n = int(rs.integers(7, 13));
        for i in range(n):
            ang = TAU * i / n + rs.uniform(-.2, .2); L = H * rs.uniform(.75, 1.15); dirx = math.cos(ang); rise = rs.uniform(.65, 1.1); pts = []
            for t in np.linspace(0, 1, 11):
                pts.append([xy0[0] + dirx * L * .95 * t, xy0[1] - L * rise * math.sin(t * 2.0) * .86 + L * .34 * t * t, 0])
            sp = np.array(pts)[:, :2]; spine = taper_strip(sp, max(.5, L * .018), .2)
            if spine is not None: out.append((spine, env.col("grass", -.7 + tone_shift, d), 1.0))
            dn = np.gradient(sp, axis=0); nn = np.column_stack([-dn[:, 1], dn[:, 0]]); nn = nn / np.maximum(np.hypot(nn[:, 0], nn[:, 1]), 1e-6)[:, None]
            for k in range(1, len(sp) - 1):
                pw = L * .16 * (1.15 - k / len(sp));
                for side in (-1, 1):
                    q = sp[k]; tip = q + side * nn[k] * pw + np.array([0, pw * .25])
                    if H > 18:
                        u_ = dn[k] / max(float(np.hypot(*dn[k])), 1e-6) * max(.8, pw * .22); out.append((Polygon([q - u_, tip, q + u_]).buffer(0), env.col("grass2", rs.uniform(-.8, .9) + tone_shift, d), 1.0))
                    else: out.append((taper_strip(np.array([q, tip]), max(.3, pw * .12), .15), env.col("grass2", rs.uniform(-.6, .9) + tone_shift, d), 1.0))
    elif species == "reed":
        for i in range(max(6, min(32, int(H / 3)))):
            dx = rs.uniform(-1, 1) * H * .22; h = H * rs.uniform(.7, 1.2); lean = rs.uniform(-.1, .2) * h; bx = xy0[0] + dx
            cane = taper_strip(np.array([[bx, xy0[1]], [bx + lean * .3, xy0[1] - h * .6], [bx + lean, xy0[1] - h]]), max(.45, H * .012), .25)
            out.append((cane, env.col("grass", rs.uniform(-.6, .3) + tone_shift, d), 1.0))
            if rs.uniform() > .45:                                         # seed head: only reeds carry one
                c = np.array([bx + lean, xy0[1] - h - H * .07]); out.append((blob(c[0], c[1], max(.8, H * .02), max(2, H * .075), rs, 3, .1, 12), env.col("#7a5a34", rs.uniform(-.5, .4) + tone_shift, d), 1.0))
            if rs.uniform() > .3:                                          # strap leaves angling off the cane
                ax = np.array([bx + lean * .28, xy0[1] - h * .5]); tp = ax + (rs.uniform(-1, 1) * H * .2, -rs.uniform(.1, .32) * H)
                out.append((taper_strip(np.array([ax, (ax + tp) / 2 + (0, -H * .04), tp]), max(.4, H * .018), .2), env.col("grass2", rs.uniform(-.4, .7) + tone_shift, d), 1.0))
    elif species == "bush":
        n = int(rs.integers(5, 9)); tips = []
        for i in range(n):                                                  # twig framework first, leaf masses over it
            a = rs.uniform(-.75, .75); r = H * rs.uniform(.55, 1.0); tip = xy0 + (math.sin(a) * r, -math.cos(a) * r * rs.uniform(.65, 1.0)); tips.append(tip)
            out.append((taper_strip(np.array([xy0, xy0 * .55 + tip * .45 + (rs.uniform(-1, 1) * H * .05, 0), tip]), max(.5, H * .025), .3), env.col("bark", tone_shift, d), 1.0))
        for tip in tips:
            r = H * rs.uniform(.24, .4); out.append((blob(tip[0], tip[1], r, r * .85, rs, 7, .18, 26), env.col("foliage", -.5 + tone_shift, d), 1.0))
            o = (-.32 * r, -.28 * r); out.append((blob(tip[0] + o[0], tip[1] + o[1], r * .68, r * .55, rs, 6, .14, 18), env.col("foliage", .35 + tone_shift, d), 1.0))
    elif species == "wildflower":
        col = env.S["flower"]
        for i in range(max(3, min(14, int(H / 4)))):
            dx = rs.uniform(-1, 1) * H * .35; h = H * rs.uniform(.65, 1.1); top = np.array([xy0[0] + dx, xy0[1] - h]); out.append((taper_strip(np.array([[xy0[0] + dx * .3, xy0[1]], (xy0 + top) / 2 + (rs.uniform(-.6, .6), 0), top]), max(.3, H * .012), .2), env.col("grass", rs.uniform(-.5, .3) + tone_shift, d), 1.0))
            r = max(1.0, H * .07); out.append((blob(top[0], top[1], r, r * .75, rs, 5, .2, 16), env.col(col, rs.uniform(-.3, .9) + tone_shift, d), 1.0))
            out.append((Point(top).buffer(r * .3, quad_segs=2), env.col("#fff3b0", .3 + tone_shift, d), 1.0))
    else:
        raise ValueError(f"unknown plant species '{species}'")
    return out, {"px": H, "base": xy0.tolist()}


# ===================================================================== rocks
def rock_blocks(size, seed, variant=0, bedding=8.0, joint=30.0, fracture=1):
    """-> ([Block], planes): a boulder cut by parallel joint and bedding planes (structure from `seed`), small chips from `variant`. Blocks share the planes, so fracture lines continue across faces."""
    A = np.random.default_rng(seed_of("rock", seed)); B = np.random.default_rng(seed_of("rock", seed, variant, "v"))
    w, h, d = size; npts = 180
    u = A.normal(0, 1, (npts, 3)); u = u / np.linalg.norm(u, axis=1, keepdims=True); u = np.sign(u) * np.abs(u) ** .82; pts = u * np.array([w / 2, h, d / 2])
    pts[:, 1] = np.maximum(pts[:, 1], -.12 * h)                              # sits flat on its bedding base
    pb = rot_about_z(bedding); nb = pb @ np.array([0, 1.0, 0]); ja = math.radians(joint); nj = PS.unit([math.cos(ja) * nb[1], -math.cos(ja) * nb[0] * 0 - 0.05 * nb[0], math.sin(ja)]); nj2 = PS.unit(np.cross(nj, nb))
    planes = {"bedding": nb, "joint": nj, "joint2": nj2}
    cuts = [(nb, h * float(A.uniform(.62, .95))), (-nb, h * .22)]
    for name, n in (("joint", nj), ("joint2", nj2)):
        cuts += [(n, float(A.uniform(.22, .48)) * (w if abs(n[0]) > .4 else d)), (-n, float(A.uniform(.22, .48)) * (w if abs(n[0]) > .4 else d))]
    for _ in range(int(A.integers(3, 6))):
        n = PS.unit(A.normal(0, 1, 3) + nb * .7); cuts.append((n, float(np.max(pts @ n)) * float(A.uniform(.74, .93)) + float(B.normal(0, .02 * max(w, d)))))
    for n, off in cuts:
        over = pts @ n - off; pts = pts - (np.maximum(over, 0))[:, None] * n
    blocks = _split_blocks(pts, fracture, nj, nj2, A, B, max(w, d))
    return [ _block(b) for b in blocks ], planes


def rot_about_z(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _split_blocks(pts, fracture, nj, nj2, A, B, size):
    gap = size * .012; blocks = [pts]
    for f in range(int(max(0, fracture))):
        n = nj if f % 2 == 0 else nj2; out = []
        for b in blocks:
            c = b.mean(0); off = float(c @ n) + float(A.uniform(-.12, .12)) * size; s = b @ n - off; hi = b[s > 0]; lo = b[s <= 0]
            if len(hi) >= 8 and len(lo) >= 8:
                pl = b - s[:, None] * n
                hi2 = np.vstack([hi, pl[np.abs(s) < size * .25]]); lo2 = np.vstack([lo, pl[np.abs(s) < size * .25]])
                out += [hi2 + n * gap * float(B.uniform(.8, 1.3)), lo2 - n * gap * float(B.uniform(.8, 1.3))]
            else: out.append(b)
        blocks = out
    return blocks


def _block(P):
    hull = ConvexHull(P); keys = np.round(hull.equations[:, :3] * 10) / 10; faces = {}; simp = hull.simplices
    for i, tri in enumerate(simp):
        k = tuple(np.round(hull.equations[i], 1))
        faces.setdefault(k, []).append(i)
    out = []
    for k, ids in faces.items():
        v = np.unique(simp[ids].ravel()); ps = P[v]; c = ps.mean(0); n = hull.equations[ids[0], :3]; ax = PS.unit(np.cross(n, [.2, .9, .3])); by = np.cross(n, ax)
        a = np.arctan2((ps - c) @ by, (ps - c) @ ax); ring = ps[np.argsort(a)]
        # drop near-collinear verts from the merged face
        if len(ring) > 8: ring = ring[np.linspace(0, len(ring), 8, endpoint=False).astype(int)]
        out.append({"ring": ring, "n": n})
    return {"faces": out, "points": P}


def draw_rock(cam, T, env, blocks, planes, at, rot=0.0, seed=0, tone_shift=0.0, moss=.5, lines=True):
    """-> pieces, info. Planes carry the value (top lit, side turned away dark), fractures run across faces because they come from shared planes"""
    base = np.asarray(at, float); R = PS.rot_y(float(rot)); d = float(depth_key(cam, base[0], base[2])); sc = cam.scale_at(base); out = []
    sun = env.sun; order = sorted(range(len(blocks)), key=lambda i: -float(cam.to_cam((blocks[i]["points"].mean(0) @ R.T + base)[None])[0, 2]))
    eye = cam.eye; rs = np.random.default_rng(seed_of("rockdraw", seed)); allg = []
    for bi in order:
        for f in blocks[bi]["faces"]:
            ring = f["ring"] @ R.T + base; n = R @ f["n"]; c = ring.mean(0); v = (eye - c) if cam.projection != "orthographic" else -cam.R[2]
            if float(n @ v) <= 0: continue
            xy = cam.project_ring(ring)
            if xy is None or len(xy) < 3: continue
            g = PS._poly(xy)
            if g is None: continue
            lam = float(n @ sun); t = float(np.clip((lam - .15) * 2.2, -1.8, 1.4)) + tone_shift
            mat = "rock" if bi % 2 == 0 else "rock2"
            out.append((g, env.col(mat, t, d), 1.0)); allg.append(g)
            if not lines or sc < 7: continue
            # fractures: the shared bedding and joint planes crossing this face
            bb = ring; size = float(np.ptp(bb, axis=0).max());
            for pname, pn in planes.items():
                pn2 = R @ pn; s0 = float(ring.mean(0) @ pn2); step = size * (.42 if pname == "bedding" else .55)
                for k in range(-3, 4):
                    off = s0 + (k + float(rs.uniform(-.25, .25))) * step
                    seg = _plane_face_line(ring, pn2, off)
                    if seg is None: continue
                    ax, bx = cam.project(seg); L = float(np.hypot(*(bx - ax)))
                    if L < 4 or L * sc < 0: continue
                    if rs.uniform() > .72: continue
                    mid = (ax + bx) / 2 + rs.normal(0, L * .03, 2); w = max(.28, min(1.1, sc * .012)); p = taper_strip(np.array([ax, mid, bx]), w, w * .4, rs, .3)
                    if p is None: continue
                    p = p.intersection(g.buffer(.2))
                    if not p.is_empty:
                        out.append((p, env.col(mat, t - 1.6, d), 1.0))
                        lit = translate(p, sun[0] * max(.4, w * .9), -sun[1] * max(.4, w * .9))
                        out.append((lit.intersection(g), env.col(mat, t + .9, d), .8))
            if moss and n[1] > .55 and rs.uniform() < moss and sc > 18:
                bx0, by0, bx1, by1 = g.bounds; mx, my = rs.uniform(bx0, bx1), rs.uniform(by0, by1); ms = blob(mx, my, (bx1 - bx0) * rs.uniform(.15, .3), (by1 - by0) * rs.uniform(.12, .25), rs, 6, .3, 18).intersection(g)
                if not ms.is_empty: out.append((ms, env.col("moss", t, d), 1.0))
    return out, {"sil": unary_union(allg) if allg else None, "d": d}


def _plane_face_line(ring, n, off):
    """the segment where a plane cuts a convex world polygon, or None"""
    s = ring @ n - off; pts = []
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]; sa, sb = s[i], s[(i + 1) % len(ring)]
        if (sa > 0) != (sb > 0): pts.append(a + (b - a) * (sa / (sa - sb)))
    return np.array(pts[:2]) if len(pts) >= 2 else None


# ===================================================================== cliffs
def cliff_mesh(T, line, cliff_spec, seed, step=1.1, rows=26):
    """-> dict: world points grid (columns along the cliff line, rows down the face), strata, per-column ids. The wall steps in and out with its strata so ledges are real planes."""
    side = float(cliff_spec.get("side", 1)); low = cliff_spec.get("to"); C = spline(line, step); n = len(C); ds = np.gradient(C, axis=0); ds = ds / np.maximum(np.hypot(ds[:, 0], ds[:, 1]), 1e-6)[:, None]
    # outward normal toward the low side (line_sd's positive side is right-hand: normal (dz, -dx))
    nout = np.column_stack([ds[:, 1], -ds[:, 0]]) * side
    w = float(cliff_spec.get("w", 3)); top_pts = C - nout * .3; bot_pts = C + nout * w * 1.05
    ytop = T.height(top_pts[:, 0], top_pts[:, 1]); ybot = T.height(bot_pts[:, 0], bot_pts[:, 1])
    if low is not None: ybot = np.minimum(ybot, float(low) + .6)
    if T.level is not None: ybot = np.maximum(ybot, T.level)
    strata = int(cliff_spec.get("strata", 6)); s = np.arange(n) * step; rng = np.random.default_rng(seed_of("cliff", seed))
    bands = np.sort(rng.uniform(.06, .94, strata)); offsets = rng.normal(0, 1, strata + 1); recess = np.array([offsets[np.searchsorted(bands, t)] for t in np.linspace(0, 1, rows + 1)]) * .55
    pts = np.zeros((n, rows + 1, 3))
    for j in range(rows + 1):
        t = j / rows; column = 1.4 * np.abs(vnoise(s, np.zeros(n), 16.0, seed)) * 2 + .5 * np.abs(vnoise(s, np.zeros(n) + 7, 6.0, seed + 1)) * 2; jag = vnoise(s * 2.5, np.full(n, t * 9.0), 7.0, seed + 2) * .6
        out = (recess[j] + column * 3.6 + jag) * (math.sin(math.pi * min(t, .98)) ** .5) + (t * w * .6)   # buttresses from creased noise: real plane changes, so tone comes from form   # a slight overall batter and buttresses
        xz = C + nout * out[:, None]
        pts[:, j] = np.column_stack([xz[:, 0], ytop + (ybot - ytop) * t, xz[:, 1]])
    return {"pts": pts, "C": C, "nout": nout, "bands": bands.tolist(), "s": s, "rows": rows, "side": side}


def draw_cliff(cam, env, mesh, name, seed, spec, T=None):
    """-> items {id, key, pieces, geom}: chunks along the cliff, each with face tones grouped by plane, strata lines, joints, and a grassy brow"""
    pts = mesh["pts"]; n = pts.shape[0]; rows = mesh["rows"]; chunk = int(max(4, spec.get("chunk", 10))); items = []; eye = cam.eye; mats = ["rock", "rock2", "rock3"]; rng = np.random.default_rng(seed_of("cliffdraw", seed))
    keys = np.asarray(depth_key(cam, pts[:, 0, 0], pts[:, 0, 2])); order = sorted(range(0, n - 1, chunk), key=lambda i: -float(np.mean(keys[i:i + chunk + 1])))
    bands = np.asarray(mesh["bands"])
    sc_all = float(cam.f / max(float(np.median(keys)), 1)); W, H = cam.W, cam.H
    for ci, i0 in enumerate(order):
        i1 = min(n - 1, i0 + chunk); pieces = []; geoms = []; dmean = float(np.mean(keys[i0:i1 + 1]))
        cols = sorted(range(i0, i1), key=lambda i: -float(keys[i])); groups = {}; side = mesh.get("side", 1.0); vis_col = 0; strata_off = np.random.default_rng(seed_of("strata", seed)).uniform(-.4, .4, len(bands) + 2)
        for i in cols:
            vis_here = False
            for j in range(rows):
                q = np.array([pts[i, j], pts[i + 1, j], pts[i + 1, j + 1], pts[i, j + 1]]); c = q.mean(0); n1 = PS.unit(np.cross(q[1] - q[0], q[3] - q[0])) * side
                v = (eye - c) if cam.projection != "orthographic" else -cam.R[2]
                if float(n1 @ v) <= 0: continue                           # a face turned away, seen from behind the headland: nothing to paint
                r = cam.project_ring(q)
                if r is None or len(r) < 3: continue
                g = PS._poly(r)
                if g is None: continue
                vis_here = True; lam = float(n1 @ env.sun); stratum = int(np.searchsorted(bands, (j + .5) / rows)); m = "rock2" if stratum % 2 else "rock"; off_s = float(strata_off[stratum])
                tn = float(fbm(np.array([float(mesh["s"][i]) * .35]), np.array([j * 1.3 + stratum * 11.0]), 11.0, seed + 3 + stratum, 2)[0])     # patches long along the strata, not per cell
                t = float(np.clip((lam - .1) * 2.0 + tn * .22 + off_s, -.8, 1.2)); tq = round(t * 2) / 2
                groups.setdefault((m, tq), []).append(g)
            vis_col += vis_here
        if not groups: continue
        for (m, tq), gl in groups.items():
            gg = _smooth_g(shapely.union_all(np.array(gl, dtype=object)).buffer(.25, quad_segs=2), 3.5)
            if gg.is_empty: continue
            pieces.append((gg, env.col(m, tq, dmean), 1.0)); geoms.append(gg)
        sc = cam.f / max(dmean, 1)
        if sc > 2.5:                                                       # strata and joint lines where they can read, none in the far distance (BG_LOW_DETAIL)
            for bnd in bands:
                j = min(rows, int(bnd * rows)); xy = cam.project(pts[i0:i1 + 1, j]); strip = taper_strip(xy, max(.3, sc * .03), max(.3, sc * .02))
                if strip is not None and not strip.is_empty and rng.uniform() > .15: pieces.append((strip, env.col("rock3", -2.2, dmean), 1.0))
            if sc > 8:
                for i in range(i0, i1, max(1, int(10 / max(sc * .12, .25)))):
                    j0 = int(rng.integers(0, rows - 2)); j1 = min(rows, j0 + int(rng.integers(2, 7))); xy = cam.project(pts[i, j0:j1 + 1]); strip = taper_strip(xy, max(.3, sc * .025), max(.2, sc * .012), rng, .3)
                    if strip is not None and not strip.is_empty: pieces.append((strip, env.col("rock3", -1.8, dmean), 1.0))
            if sc > 8:
                brow = cam.project(pts[i0:i1 + 1, 0] + np.array([0, .08, 0]))
                for q in np.linspace(0, len(brow) - 1.01, max(4, len(brow) * 6)):
                    k = int(q); p = brow[k] + (brow[k + 1] - brow[k]) * (q - k); h = sc * rng.uniform(.2, .45)
                    pieces.append((_blade(p[0], p[1], h, rng.uniform(-.5, .5) * h, max(.4, h * .16), rng), env.col("grass2", rng.uniform(-.4, .9), dmean), 1.0))
        if not pieces: continue
        geom = unary_union(geoms) if geoms else None
        items.append({"id": f"c{i0:03d}", "key": float(np.min(keys[i0:i1 + 1])) - 1e-3, "near": float(np.min(keys[i0:i1 + 1])), "pieces": pieces, "geom": geom, "reflect": True})
    return items


# ===================================================================== water
def water_cells(cam, G, T, level):
    """(bands, each [polygon, key_far, r_mean]) of water at y=level, plus the union. Uses the same grid and shoreline interpolation as the terrain, so they meet exactly"""
    Pw = G.world(); xy_l = cam.project(np.column_stack([G.X.ravel(), np.full(G.X.size, level), G.Z.ravel()])).reshape(G.X.shape + (2,))
    C = cam.to_cam(np.column_stack([G.X.ravel(), np.full(G.X.size, level), G.Z.ravel()])).reshape(G.X.shape + (3,)); W, H = cam.W, cam.H
    z_ok = C[..., 2] > cam.near if cam.projection != "orthographic" else np.ones(C.shape[:2], bool)
    ok = z_ok[:-1, :-1] & z_ok[1:, :-1] & z_ok[:-1, 1:] & z_ok[1:, 1:]
    Y = Pw[..., 1]; wet = (Y[:-1, :-1] < level).astype(int) + (Y[1:, :-1] < level) + (Y[:-1, 1:] < level) + (Y[1:, 1:] < level)
    xmn = np.minimum.reduce([xy_l[:-1, :-1, 0], xy_l[:-1, 1:, 0], xy_l[1:, :-1, 0], xy_l[1:, 1:, 0]]); xmx = np.maximum.reduce([xy_l[:-1, :-1, 0], xy_l[:-1, 1:, 0], xy_l[1:, :-1, 0], xy_l[1:, 1:, 0]])
    ok &= (xmx >= -30) & (xmn <= W + 30) & (xmx - xmn < W * 1.5)
    bands = []; all_g = []
    for b, (r0, r1) in enumerate(G.bands):
        keep = np.zeros(ok.shape, bool); keep[max(r0 - 1, 0):r1, :] = True
        cells = keep & ok & (wet == 4); gs = list(_cell_polys(xy_l, cells))
        for (i, j) in np.argwhere(keep & ok & (wet > 0) & (wet < 4)):
            ring = _clip_cell([Pw[i, j], Pw[i, j + 1], Pw[i + 1, j + 1], Pw[i + 1, j]], level, keep_above=False)
            if ring is None: continue
            g = Polygon(cam.project(ring))
            if g.is_valid and g.area > .01: gs.append(g)
        if not gs: continue
        u = _union(gs).buffer(.3, quad_segs=2); bands.append((u, float(G.key_rows[r1]), float(np.mean(G.Rr[r0:r1 + 1])))); all_g.append(u)
    return bands, (unary_union(all_g) if all_g else None)


def shoreline(cam, G, level, min_len=8):
    """shore contours as lists of world (x, y, z) at the water level, sampled from the same height grid, smoothed once"""
    Yd = np.where(G.Rr < 1e9, G.Y, 1e9) - level; out = []
    for cnt in skm.find_contours(Yd, 0.0):
        if len(cnt) < min_len: continue
        ii = cnt[:, 0]; jj = cnt[:, 1]; I = np.floor(ii).astype(int).clip(0, G.nr - 1); J = np.floor(jj).astype(int).clip(0, G.nc - 1); fi = ii - I; fj = jj - J
        x = (G.X[I, J] * (1 - fi) * (1 - fj) + G.X[I + 1, J] * fi * (1 - fj) + G.X[I, J + 1] * (1 - fi) * fj + G.X[I + 1, J + 1] * fi * fj)
        z = (G.Z[I, J] * (1 - fi) * (1 - fj) + G.Z[I + 1, J] * fi * (1 - fj) + G.Z[I, J + 1] * (1 - fi) * fj + G.Z[I + 1, J + 1] * fi * fj)
        out.append(np.column_stack([x, np.full(len(x), level), z]))
    return out


def water_colour(env, cam, r, level):
    """fresnel-style: looking down you see the deep colour, at a grazing angle the sky. r is horizontal metres (estimated curve)"""
    h = max(.2, float(cam.eye[1]) - level); cos_v = h / math.hypot(h, r); f = (1 - cos_v) ** 4.0
    sky = mix(env.T["mid"], env.T["horizon"], float(min(1.0, r / 500.0)))
    c = mix(env.mat("deep"), env.mat("water"), min(1.0, r / 90.0)); return env.grade(mix(c, sky, float(min(.9, f))))


def reflect_geom(cam, g, r, level, wob=0.0, wl=9.0, seed=0):
    """the mirror image of a depth-planar item (everything at horizontal distance r) in the plane y=level, for any camera"""
    def fn(a):
        P = point_at(cam, a[:, 0], a[:, 1], r); P[:, 1] = 2 * level - P[:, 1]; xy = cam.project(P)
        if wob:
            dy = xy[:, 1] - np.min(xy[:, 1]); xy[:, 0] = xy[:, 0] + wob * (0.3 + dy * .05).clip(0, 2) * np.sin(xy[:, 1] / wl + seed) + wob * .5 * np.sin(xy[:, 1] / (wl * .37) + seed * 3.1)
        return xy
    return shapely.transform(g, fn)


def clip_many(items, region):
    """(geom, col, op) pieces clipped to a large region: wholly inside ones skip the expensive overlay (prepared predicate)"""
    if not items: return []
    shapely.prepare(region); arr = np.array([g for g, _, _ in items], dtype=object); inside = shapely.contains(region, arr); hit = shapely.intersects(region, arr); out = []
    for (g, c, o), a, b in zip(items, inside, hit):
        if a: out.append((g, c, o))
        elif b:
            q = g.intersection(region)
            if not q.is_empty: out.append((q, c, o))
    return out


def render_water(cam, T, env, G, name, spec):
    """-> items list: base, reflections are added by the handler; waves, ripples, foam, glitter"""
    level = float(spec.get("level", T.level if T.level is not None else 0.0)); bands, region = water_cells(cam, G, T, level)
    if region is None or region.is_empty: return [], {"area": 0, "region": None}
    pieces = []
    for u, kfar, r in bands:
        pieces.append((u, water_colour(env, cam, r, level), 1.0))
    return [{"id": "surface", "key": WATER_KEY, "pieces": pieces, "geom": region, "reflect": False}], {"region": region, "level": level, "area": float(region.area), "bands": bands}


def wave_marks(cam, T, env, G, region, level, spec, seed):
    """waves as world-placed crests: dark trough, lit crest, lens-shaped. Spacing and count fall with distance by themselves; beyond a limit there are only dashes, then none"""
    amount = float(spec.get("chop", .45)); swell = PS.unit(spec.get("swell", (.15, 1.0))); out = []; W, H = cam.W, cam.H
    for b, (r0, r1) in enumerate(G.bands):
        rmin, rmax = float(G.key_rows[r0]), float(G.key_rows[r1]); Sc = cam.f / max((rmin + rmax) / 2, .5)
        if Sc < 1.0: continue
        s = _quant_s((40 + 60 * (1 - amount)) / max(Sc, 1e-6)); x_all = G.X[r0:r1 + 1]; z_all = G.Z[r0:r1 + 1]
        pts = world_lattice(float(x_all.min()), float(x_all.max()), float(z_all.min()), float(z_all.max()), s, seed + b)
        if not len(pts): continue
        k = depth_key(cam, pts[:, 0], pts[:, 1]); pts = pts[(k >= rmin) & (k < rmax)]
        if not len(pts): continue
        Yg = T.height(pts[:, 0], pts[:, 1]); pts = pts[Yg < level - .05]
        rs = np.random.default_rng(seed_of("wave", seed, b))
        for x, z, pick in pts:
            if abs(pick) > .5 + amount * .5: continue
            L = min(s, 34.0 * (.4 + amount) / max(Sc, 1e-6)) * rs.uniform(.25, 1.25); h = L * .10 * (.5 + amount) ; ax = np.array([swell[1], -swell[0]]); a = np.array([x, z]) - ax * L; b_ = np.array([x, z]) + ax * L; mid = np.array([x, z])
            P = np.array([[a[0], level, a[1]], [mid[0], level + h, mid[1]], [b_[0], level, b_[1]]]); xy = cam.project(P); front = np.array([0.0, 0.0])
            dy = abs(xy[1, 1] - (xy[0, 1] + xy[2, 1]) / 2)
            th = max(.5, dy * 1.6 + Sc * .035)
            d = (rmin + rmax) / 2; base_col = water_colour(env, cam, d, level)
            lens = lambda off, thick: Polygon([xy[0] + (0, off), xy[1] + (0, off - thick), xy[2] + (0, off), xy[1] + (0, off + thick * .55)]).buffer(0)
            if th > .9 and rs.uniform() > .3: out.append((lens(th * .9, th * .7), mix(base_col, "#101826", .16 + .1 * amount), .7))
            if rs.uniform() > .12: out.append((lens(0.0, th * .55), mix(base_col, "#ffffff", rs.uniform(.1, .38)), .85))
    return clip_many([p for p in out if p[0] is not None and not p[0].is_empty], region)


def ripple_marks(cam, env, G, region, level, spec, seed):
    """horizontal lens strokes of the surface colour that break a reflection"""
    out = []; x0, y0, x1, y1 = region.bounds; rs = np.random.default_rng(seed_of("ripple", seed)); count = int(float(spec.get("ripples", 1.0)) * (x1 - x0) * (y1 - y0) / 700)
    for _ in range(min(count, 420)):
        x, y = rs.uniform(x0, x1), rs.uniform(y0, y1)
        if not region.contains(Point(x, y)): continue
        k = (y - y0) / max(y1 - y0, 1); ln = 6 + 34 * k * rs.uniform(.4, 1.1); th = .45 + 1.1 * k * rs.uniform(.5, 1)
        p = point_at(cam, np.array([x]), np.array([y]), 100.0)[0]; col = env.T["horizon"] if rs.uniform() > .5 else env.mat("water")
        lens = Polygon([(x - ln, y), (x - ln * .3, y - th), (x + ln, y), (x + ln * .3, y + th)])
        out.append((lens, env.grade(mix(col, "#ffffff", rs.uniform(0, .12))), rs.uniform(.4, .8)))
    return clip_many(out, region)


def foam_marks(cam, T, env, shore, region, level, spec, seed):
    """foam and wet-sand lines following the actual shoreline contour, broken and lacy"""
    out = []; rs = np.random.default_rng(seed_of("foam", seed)); amount = float(spec.get("foam", .7))
    if amount <= 0: return out
    for cnt in shore:
        xy = cam.project(cnt); keys = np.asarray(depth_key(cam, cnt[:, 0], cnt[:, 1]))
        for i in range(0, len(xy) - 1):
            sc = cam.f / max(keys[i], .5)
            if sc < 2.0: continue
            if rs.uniform() > amount: continue
            th = max(.5, min(4.0, sc * .06)); a, b = xy[i], xy[min(i + 2, len(xy) - 1)]
            if np.hypot(*(b - a)) < .5: continue
            n = (a - b)[::-1] * (1, -1); n = n / max(np.hypot(*n), 1e-6)
            c = (a + b) / 2 - n * sc * rs.uniform(-.05, .28)
            pg = Polygon([a + n * th * .2, c + n * th, b + n * th * .2, c - n * th * .9]).buffer(0)
            out.append((pg, env.col("foam", .6, keys[i]), .88))
    return clip_many(out, region.buffer(4.0, quad_segs=2))


def glitter_marks(cam, env, region, level, seed):
    """the sun's broken path on the water, at low sun only (a thin column of bright dashes under the sun's azimuth)"""
    sun = env.sun; out = []
    if sun[1] > .55 or env.time == "overcast": return out
    d = sun; dist = 1.0
    vp = cam.project(np.array([cam.eye + np.array([sun[0], 0, sun[2]]) * 1e6]))[0]; vy = cam.project(np.array([[cam.eye[0] + sun[0] * 200, cam.eye[1] + sun[1] * 200, cam.eye[2] + sun[2] * 200]]))[0]
    if not (-cam.W * .3 < vy[0] < cam.W * 1.3): return out
    x0, y0, x1, y1 = region.bounds; rs = np.random.default_rng(seed_of("glit", seed)); col = env.T["sun_col"]
    for _ in range(420):
        y = rs.uniform(y0, y1); k = max(0.0, (y - y0) / max(y1 - y0, 1)); half = (cam.W * .012) + k * cam.W * .1; x = vy[0] + rs.normal(0, half * .6)
        if not region.contains(Point(x, y)): continue
        ln = (2.5 + k * 22) * rs.uniform(.5, 1.2); th = .5 + k * .9
        out.append((Polygon([(x - ln, y), (x, y - th), (x + ln, y), (x, y + th)]), env.grade(mix(col, "#ffffff", rs.uniform(0, .35))), rs.uniform(.5, .95)))
    return clip_many(out, region)


# ===================================================================== sky and clouds
def draw_sky(cam, env, spec, W, H):
    """-> pieces. A vertical ramp in many flat strips (a stepless gradient, drawn with polygons), sun or moon and stars by time of day"""
    hy = cam.horizon_y(); hy = H * .55 if hy is None else float(hy); hy = float(np.clip(hy, H * .05, H * 1.2)); T_ = env.T; out = []; n = int(spec.get("steps", 64)); ramp = [T_["horizon"], T_["mid"], T_["zenith"]]
    for i in range(n):
        y0 = hy * (i / n) ** 1.1 - 1; y1 = hy * ((i + 1) / n) ** 1.1 + 1; f = 1 - ((i + .5) / n) ** 1.1
        c = mix(ramp[0], ramp[1], f / .42) if f < .42 else mix(ramp[1], ramp[2], (f - .42) / .58)
        out.append((sbox(-2, y0, W + 2, y1), env.grade(c), 1.0))
    below = sbox(-2, hy - 1, W + 2, H + 2); out.append((below, env.grade(T_["haze"]), 1.0))
    sun_xy = None; sun = env.sun
    if sun[1] > -.2:
        v = cam.eye + PS.unit(sun) * 2e4; xy = cam.project(v[None])[0]; z = cam.to_cam(v[None])[0, 2]
        if (cam.projection != "rectilinear" or z > 0) and -W * .5 < xy[0] < W * 1.5 and -H < xy[1] < H * 1.5:
            sun_xy = xy; r0 = float(spec.get("sun_r", min(W, H) * .022)); col = T_["sun_col"]
            for k, (rr, op) in enumerate([(14, .10), (9, .13), (5.5, .18), (3, .28)]):
                out.append((Point(xy).buffer(r0 * rr, quad_segs=24), col, op))
            if env.time == "night":
                out.append((Point(xy).buffer(r0 * 1.1, quad_segs=24), "#e6edf8", 1.0))
                b = np.random.default_rng(seed_of("moon", spec.get("seed", 1)))
                for _ in range(6): out.append((blob(xy[0] + b.uniform(-.7, .7) * r0, xy[1] + b.uniform(-.7, .7) * r0, r0 * b.uniform(.12, .3), r0 * b.uniform(.1, .28), b, 3, .2, 14), "#b8c6de", .55))
            else: out.append((Point(xy).buffer(r0, quad_segs=24), mix(col, "#ffffff", .55), 1.0))
    if env.time == "night" or spec.get("stars"):
        rs = np.random.default_rng(seed_of("stars", spec.get("seed", 1)))
        for _ in range(int(spec.get("star_count", 220))):
            x = rs.uniform(0, W); y = rs.uniform(0, hy * .9) ** 1.25 / (max(hy * .9, 1) ** .25); r = rs.uniform(.25, .95) * (W / 1200); op = rs.uniform(.45, 1)
            out.append((Point(x, y).buffer(r, quad_segs=3), "#f4f6ff", op))
    return out, {"horizon_y": hy, "sun_xy": None if sun_xy is None else sun_xy.tolist()}


def draw_cloud(cam, env, spec, seed):
    """-> pieces, info. A cloud is a flat base with puffs heaped on it, in the world on a plane at its altitude, so rows of them converge and shrink toward the horizon"""
    kind = spec.get("kind", "cumulus"); alt = float(spec.get("alt", 1400)); at = spec["at"]; W_, H_ = spec.get("size", (700, 240)); seed_ = seed_of("cloud", seed); rs = np.random.default_rng(seed_)
    base = np.array([at[0], alt, at[1]], float); out = []; sun = env.sun; T_ = env.T; sdir = cam.project((base + sun * 400)[None])[0] - cam.project(base[None])[0]; sdir = sdir / max(float(np.hypot(*sdir)), 1e-6)
    d = float(depth_key(cam, base[0], base[2]))
    if cam.to_cam(base[None])[0, 2] < cam.near: return out, {"sil": None, "lit_dir": sdir.tolist(), "d": d}
    lit = T_["cloud_lit"]; shade = T_["cloud_shade"]; under = T_["cloud_under"]; hz = T_["haze"]; fade = float(1 - math.exp(-d / 26000.0))        # estimated: distance fade over kilometres
    C = lambda c: env.grade(mix(c, hz, fade)) if env.T["grade"] is None else mix(env.grade(c), env.grade(hz), fade)
    if kind == "cumulus":
        n = int(spec.get("puffs", 9 + (W_ > 500) * 8)); puffs = []
        for i in range(n):
            u = (i + rs.uniform(-.3, .3)) / max(n - 1, 1) - .5; lift = max(0.0, 1 - (2 * u) ** 2) ** .7                    # heap: tallest toward the middle
            x = u * W_ * .86; h = rs.uniform(.2, 1.0) * H_ * lift; r = rs.uniform(.16, .3) * H_ * (1 + .6 * lift); z = rs.uniform(-.28, .28) * W_ * .5
            puffs.append((np.array([x, r * .7 + h * .55, z]), r))
        puffs.sort(key=lambda p: -p[0][2] + p[0][1] * 0)
        P = np.array([p[0] for p in puffs]) + base; r = np.array([p[1] for p in puffs]); xy = cam.project(P); sc = np.array([cam.scale_at(p) for p in P]); rr = r * sc
        base_y_px = float(cam.project(base[None])[0, 1]); lower = base_y_px + rr.mean() * .1; xs_ = np.linspace(float(xy[:, 0].min() - rr.max() * 2), float(xy[:, 0].max() + rr.max() * 2), 40); clip_rect = Polygon([(xs_[0], -1e5), (xs_[-1], -1e5)] + [(x_, lower + rr.mean() * .14 * math.sin(x_ * .03 + float(seed_ % 13))) for x_ in xs_[::-1]])
        order = np.argsort(-cam.to_cam(P)[:, 2]); sil = []; lows = []
        for i in order:
            b = blob(xy[i, 0], xy[i, 1], rr[i], rr[i] * .88, rs, 11, .13, 64).intersection(clip_rect)
            if b.is_empty: continue
            sil.append(b)
            lift2 = float(np.clip((P[i, 1] - base[1]) / max(H_, 1), 0, 1)); sh = mix(under, shade, min(1.0, lift2 * 2.6))
            out.append((b, C(sh), 1.0))
            o = sdir * rr[i] * .42 + rs.normal(0, rr[i] * .05, 2); b2 = blob(xy[i, 0] + o[0], xy[i, 1] + o[1], rr[i] * .78, rr[i] * .68, rs, 9, .15, 44).intersection(b)
            if not b2.is_empty: out.append((b2, C(mix(lit, shade, .25)), 1.0))
            for _ in range(int(rs.integers(1, 4))):                         # a broken rim of full sun, not a bullseye
                a_ = math.atan2(sdir[1], sdir[0]) + rs.uniform(-.8, .8); q = rr[i] * rs.uniform(.15, .32); c_ = (xy[i, 0] + math.cos(a_) * rr[i] * .62, xy[i, 1] + math.sin(a_) * rr[i] * .56)
                b3 = blob(c_[0], c_[1], q, q * .7, rs, 7, .18, 18).intersection(b2 if not b2.is_empty else b)
                if not b3.is_empty: out.append((b3, C(lit), 1.0))
        sil_g = unary_union(sil) if sil else None
        info = {"sil": sil_g, "lit_dir": sdir.tolist(), "d": d, "base_y": base_y_px}
        return out, info
    if kind == "stratus":
        for i in range(int(spec.get("puffs", 5))):
            x0 = rs.uniform(-.5, .3) * W_; ln = rs.uniform(.35, .7) * W_; z = rs.uniform(-.2, .2) * W_; h = alt + rs.uniform(-.05, .05) * alt * .1
            P = np.array([[at[0] + x0, h, at[1] + z], [at[0] + x0 + ln * .5, h + H_ * .14, at[1] + z], [at[0] + x0 + ln, h, at[1] + z]]); xy = cam.project(P); th = max(1.2, H_ * cam.scale_at(P[1]) * .1)
            lens = taper_strip(xy, th * .5, th * .25, rs, .2)
            if lens is None or lens.is_empty: continue
            out.append((lens, C(mix(shade, lit, rs.uniform(.15, .55))), rs.uniform(.65, .95)))
        return out, {"sil": None, "lit_dir": sdir.tolist(), "d": d}
    if kind == "cirrus":
        for i in range(int(spec.get("puffs", 7))):
            x0 = rs.uniform(-.5, .5) * W_; z = rs.uniform(-.3, .3) * W_; ln = rs.uniform(.3, .6) * W_; rise = rs.uniform(-.05, .15) * H_
            P = np.array([[at[0] + x0, alt, at[1] + z], [at[0] + x0 + ln * .5, alt + rise * .5, at[1] + z - ln * .08], [at[0] + x0 + ln, alt + rise, at[1] + z - ln * .1]]); xy = cam.project(P)
            th = max(.8, H_ * cam.scale_at(P[0]) * .05); s = taper_strip(xy, th, th * .15, rs, .4)
            if s is None or s.is_empty: continue
            out.append((s, C(lit), rs.uniform(.35, .7)))
        return out, {"sil": None, "lit_dir": sdir.tolist(), "d": d}
    raise ValueError(f"unknown cloud kind '{kind}'")


# ===================================================================== foreground framing
def frame_marks(cam, env, spec, seed):
    """-> pieces. Foreground elements are close and partly shown (Fowler FG_PARTIAL): a bough entering from an edge, a trunk at a side, grass or rock along the bottom, in the frame's own coordinates so they keep framing when the camera moves. Always dark against the distance (contre-jour)."""
    W, H = cam.W, cam.H; kind = spec.get("kind", "bough"); side = spec.get("side", "top_right"); rs = np.random.default_rng(seed_of("frame", seed)); t0 = float(spec.get("tone", -1.1)); out = []; scale = min(W, H) / 800.0
    if kind == "bough":
        sgn = 1 if "left" in side else -1; x0 = 0 if sgn == 1 else W; y0 = H * rs.uniform(.02, .12); ln = W * float(spec.get("reach", .42)); drop = H * float(spec.get("droop", .18))
        pts = [np.array([x0 - sgn * 30, y0 - 30 * scale])]
        for t in np.linspace(.2, 1, 7): pts.append(np.array([x0 + sgn * ln * t, y0 + drop * t ** 1.6 * (1 + rs.uniform(-.1, .1))]))
        pts = np.array(pts); w = (9 + 8 * rs.uniform()) * scale
        trunk = taper_strip(pts, w, w * .2, rs, .08); leafcol = spec.get("foliage", "foliage")
        out.append((trunk, env.col("bark", t0 - .2, 0), 1.0))
        for j in range(int(spec.get("twigs", 16))):
            q = pts[int(rs.integers(2, len(pts)))] + rs.normal(0, 3 * scale, 2); a = rs.uniform(.2, 1.2) * sgn; L = rs.uniform(36, 120) * scale; tip = q + (math.sin(a) * L, rs.uniform(.15, .8) * L)
            out.append((taper_strip(np.array([q, (q + tip) / 2 + rs.normal(0, 4 * scale, 2), tip]), max(.7, 1.8 * scale), .35), env.col("bark", t0 - .2, 0), 1.0))
            for _ in range(int(rs.integers(5, 12))):
                c = tip + rs.normal(0, 30 * scale, 2); r = rs.uniform(9, 22) * scale
                out.append((blob(c[0], c[1], r, r * .82, rs, 9, .24, 26), env.col(leafcol, t0 + rs.uniform(-.5, .2), 0), 1.0))
                for _ in range(int(rs.integers(1, 4))):
                    a2 = rs.uniform(-2.0, -.8); rr2 = r * rs.uniform(.1, .28); out.append((blob(c[0] + math.cos(a2) * r * .55 - sgn * r * .1, c[1] + math.sin(a2) * r * .55, rr2, rr2 * .7, rs, 5, .2, 12), env.col(leafcol, t0 + rs.uniform(.6, 1.1), 0), 1.0))
    elif kind == "trunk":
        x = W * (.03 if "left" in side else .97); w0 = W * float(spec.get("width", .07)); lean = rs.uniform(-.015, .015) * W
        poly = Polygon([(x - w0 * .7, H + 20), (x - w0 * .5 + lean, -20), (x + w0 * .5 + lean, -20), (x + w0 * .7, H + 20)]); out.append((poly, env.col("bark", t0, 0), 1.0))
        sgn = 1 if "left" in side else -1
        shadow = Polygon([(x - sgn * w0 * .7, H + 20), (x - sgn * w0 * .5 + lean, -20), (x + lean + sgn * w0 * .1, -20), (x + sgn * w0 * .2, H + 20)]).intersection(poly)
        out.append((shadow, env.col("bark", t0 - .8, 0), 1.0))
        for _ in range(int(H / 11)):
            y = rs.uniform(0, H); xb = x + rs.uniform(-.4, .4) * w0; lb = rs.uniform(10, 60) * scale; s = taper_strip(np.array([[xb, y], [xb + rs.uniform(-3, 3), y - lb]]), max(.7, 2 * scale), .3)
            if s is not None: out.append((s, env.col("bark", t0 - 1.0 if rs.uniform() > .3 else t0 + .7, 0), 1.0))
    elif kind == "grass":
        y0 = H + 4; n = int(spec.get("count", 180)); sp = spec.get("span", [0, W]); ht = H * float(spec.get("height", .22))
        for i in range(n):
            x = rs.uniform(sp[0], sp[1]); e = abs(x - W / 2) / (W / 2); h = ht * rs.uniform(.4, 1.0) * (.6 + .7 * e * float(spec.get("edge_bias", 1.0))); lean = rs.uniform(-.25, .25) * h
            out.append((taper_strip(np.array([[x, y0], [x + lean * .3, y0 - h * .55], [x + lean, y0 - h]]), max(.9, 3.2 * scale), .3, rs, .15), env.col("grass", t0 + rs.uniform(-.6, .7), 0), 1.0))
    elif kind == "rock":
        sgn = 1 if "left" in side else -1; x = W * (.02 if sgn == 1 else .98); y = H * 1.02; r = min(W, H) * float(spec.get("size", .3))
        pts = np.array([[x - sgn * r * 1.2, y + 12], [x - sgn * r * 1.15, y - r * .25], [x - sgn * r * .55, y - r * .8], [x + sgn * r * .55, y - r * 1.02], [x + sgn * r * 1.12, y - r * .42], [x + sgn * r * 1.28, y + 12]]) + rs.normal(0, 5 * scale, (6, 2))
        g = Polygon(pts).buffer(0); out.append((g, env.col("rock3", t0, 0), 1.0))
        top = Polygon([pts[1], pts[2], pts[3], pts[4], (pts[4] + pts[3]) / 2 + (0, r * .35), (pts[1] + pts[2]) / 2 + (0, r * .22)]).buffer(0).intersection(g); out.append((top, env.col("rock2", t0 + .9, 0), 1.0))
        for _ in range(9):
            a, b = rs.uniform(x - sgn * r * .9, x + sgn * r * .9), rs.uniform(y - r * .7, y - 5); ln = taper_strip(np.array([[a, b], [a + rs.uniform(-30, 30) * scale, b + rs.uniform(10, 50) * scale]]), max(.8, 2 * scale), .3)
            out.append((ln.intersection(g), env.col("rock3", t0 - 1.1, 0), 1.0))
    else: raise ValueError(f"unknown frame kind '{kind}' (bough, trunk, grass, rock)")
    return [(g, c, o) for g, c, o in out if g is not None and not g.is_empty]


# ===================================================================== story-led details
# The research has only general story guidance (writing_animation/rules.json: a detail should carry meaning); the mapping below is estimated and is a small starter table, not a catalogue. Each entry names what the brief word implies and why.
STORY = [
    (("harvest", "farm", "village", "autumn"), [{"kind": "haystack", "where": "near_site", "reason": "harvest season: the labour of the place, in the middle distance"}, {"kind": "fence", "where": "path_edge", "reason": "worked land: boundaries show people tend this ground"}, {"kind": "smoke", "where": "site", "reason": "someone is home"}]),
    (("fishing", "sea", "shore", "harbour", "coast", "harbor"), [{"kind": "boat", "where": "shore", "reason": "the people here make their living from the water"}, {"kind": "net_poles", "where": "shore", "reason": "nets drying: a working shore, not just scenery"}]),
    (("pilgrim", "journey", "lost", "traveller", "traveler", "wander", "forest path", "pilgrimage"), [{"kind": "signpost", "where": "path_fork", "reason": "a choice of road for whoever walks here"}, {"kind": "cairn", "where": "path_edge", "reason": "others passed and left a mark"}]),
    (("abandoned", "ruin", "empty", "forgotten", "derelict"), [{"kind": "broken_fence", "where": "path_edge", "reason": "no one keeps this boundary now"}, {"kind": "weeds", "where": "on_path", "reason": "the path is going back to the ground"}, {"kind": "crow", "where": "sky_low", "reason": "scavengers are the only company"}]),
    (("home", "warm", "welcome", "shelter", "safe"), [{"kind": "lantern", "where": "site_door", "reason": "light left on for someone coming home"}, {"kind": "smoke", "where": "site", "reason": "a fire inside, seen from a long way off"}, {"kind": "laundry", "where": "near_site", "reason": "ordinary daily life close by"}]),
    (("danger", "haunted", "dread", "storm", "war"), [{"kind": "dead_tree", "where": "skyline", "reason": "a hard broken shape on the skyline"}, {"kind": "crow", "where": "sky_low", "reason": "unease without anything happening"}, {"kind": "broken_fence", "where": "path_edge", "reason": "something has come through here"}]),
]


def choose_details(brief, limit=4):
    """read a free-text brief and pick details by the words it uses; the reason travels with the detail"""
    text = str(brief or "").lower(); picks = []; seen = set()
    for words, details in STORY:
        if any(w in text for w in words):
            for d in details:
                if d["kind"] not in seen:
                    seen.add(d["kind"]); picks.append(dict(d))
    return picks[:limit]


DETAIL_PARTS = {     # small solids in metres, built by the existing primitives so they project and sit like any other object
    "fence": [{"id": f"rail{a}", "prim": "box", "w": 3.0, "h": .07, "d": .05, "at": [0, y, 0], "material": "wood"} for a, y in ((0, .62), (1, .98))] + [{"id": f"post{i}", "prim": "box", "w": .1, "h": 1.1, "d": .1, "at": [x, 0, 0], "material": "wood"} for i, x in enumerate((-1.4, 0, 1.4))],
    "broken_fence": [{"id": "rail0", "prim": "box", "w": 1.3, "h": .07, "d": .05, "at": [-.7, .62, 0], "material": "wood"}, {"id": "post0", "prim": "box", "w": .1, "h": .9, "d": .1, "at": [-1.4, 0, 0], "material": "wood"}, {"id": "post1", "prim": "box", "w": .1, "h": .62, "d": .1, "at": [0, 0, 0], "material": "wood"}, {"id": "post2", "prim": "box", "w": .1, "h": 1.0, "d": .1, "at": [1.4, 0, 0], "material": "wood"}],
    "haystack": [{"id": "stack", "prim": "lathe", "profile": [[1.1, 0], [1.25, .5], [1.0, 1.2], [.55, 1.75], [.08, 2.1]], "material": "#c8a858"}],
    "signpost": [{"id": "post", "prim": "box", "w": .13, "h": 2.4, "d": .13, "at": [0, 0, 0], "material": "wood"}, {"id": "arm_a", "prim": "box", "w": .95, "h": .18, "d": .05, "at": [.42, 1.95, 0], "material": "wood"}, {"id": "arm_b", "prim": "box", "w": .8, "h": .16, "d": .05, "at": [-.36, 1.58, 0], "material": "wood"}],
    "boat": [{"id": "hull", "prim": "prism", "profile": [[-2.3, .55], [-1.7, 0], [1.7, 0], [2.3, .55], [1.9, .58], [-1.9, .58]], "depth": 1.2, "at": [0, 0, 0], "material": "wood"}, {"id": "thwart", "prim": "box", "w": .22, "h": .06, "d": 1.1, "at": [.1, .46, 0], "material": "wood"}],
    "net_poles": [{"id": "pole_a", "prim": "box", "w": .07, "h": 2.2, "d": .07, "at": [-1.6, 0, 0], "material": "wood"}, {"id": "pole_b", "prim": "box", "w": .07, "h": 2.2, "d": .07, "at": [1.6, 0, 0], "material": "wood"}, {"id": "net", "prim": "box", "w": 3.0, "h": 1.2, "d": .01, "at": [0, .9, 0], "material": "#6a5a44"}],
    "laundry": [{"id": "pole_a", "prim": "box", "w": .07, "h": 2.1, "d": .07, "at": [-2, 0, 0], "material": "wood"}, {"id": "pole_b", "prim": "box", "w": .07, "h": 2.1, "d": .07, "at": [2, 0, 0], "material": "wood"}, {"id": "line", "prim": "box", "w": 4.0, "h": .02, "d": .02, "at": [0, 2.0, 0], "material": "#555048"}, {"id": "sheet_a", "prim": "box", "w": .9, "h": .9, "d": .012, "at": [-1.1, 1.08, 0], "material": "#efe8da"}, {"id": "sheet_b", "prim": "box", "w": .6, "h": .75, "d": .012, "at": [.5, 1.22, 0], "material": "#d4a890"}],
}
