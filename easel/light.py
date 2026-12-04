"""light: lighting attached to forms (SPEC section 26).

A light is a guide item the document keeps (`light_guide` op, layer `light_guides`, never exported). A `light_pass` op reads the
guides and the surfaces (items of an entity tree, or the regions of a fill layer) and regenerates ordinary vector items owned by
each surface: its form shadow, one cast shadow per caster, contact shadow, bounce, translucency, rim and highlight. Nothing here
stores pixels: every shadow is polygons clipped to its owner, so it stays editable, exports as SVG and propagates with `update`.

Coordinates: x right, y down (drawing units), z toward the viewer. A `dir` points TOWARD the light, the same convention as `st.light`.

Model, in the order the code runs:
  surface   a mask lifted to a height field by solving a Poisson equation on it, so the normals have no crease along the medial axis
            (the distance-transform pillow in colour.soft_shade has one). A disc gives an exact hemisphere.
  light     Lambert with wrap, per pixel for point and area lights; an environment light adds a sky/ground hemisphere term.
  casting   each receiver pixel fires rays at the caster cards at their depth, so a cast shadow bends with the receiver: a pillow, a plane,
            a stair. A sized source gives a penumbra from the same rays.
  treatment a scalar field becomes polygons: cel (one hard contour per tone), soft (many nested contours, each below the visible L* step),
            painterly (few contours with broken edges), mixed (by material).
Numbers marked `estimated` are artistic defaults; nothing here is a measured value unless a source is cited."""
import hashlib, json, re, zlib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import spsolve
from shapely import affinity
from shapely.geometry import Polygon, Point, GeometryCollection, LineString, box
from shapely.ops import unary_union
from skimage.measure import find_contours
from core import pen, BadOp, raw_items
import scene as SC

TYPES = ("directional", "point", "area", "environment")
ROLES = ("key", "fill", "rim", "bounce", "practical", "ambient")      # DATA/composition/rules.json lighting_types, DATA/master_color/rules.json
KEYLIKE = ("key", "practical")
TREATMENTS = ("cel", "soft", "painterly", "mixed")
OUTPUT_ROLES = ("shade", "cast", "ao", "bounce", "translucency", "rim", "highlight")   # item roles a pass can emit
GUIDE_LAYER = "light_guides"
DEFAULT_Z = 0.55                 # toward-viewer component of a 2-D dir: the z colour.soft_shade already used
TERMINATOR = 0.22                # N.L below this is shadow side. estimated; moves the terminator about 13 deg past 90
CORE = 0.07                      # N.L below this is the deep tone. estimated
SOFT_W = {"skin": 0.30, None: 0.15}      # half-width of the terminator ramp in N.L. estimated; skin is the softest (master_color/skin.json: "Shadow is not black")
WRAP = {"skin": 0.22, None: 0.0}         # wrap lighting, the usual stand-in for scattering. estimated
FILL_REACH = 0.55                # how much a full-strength fill can lift a form shadow. estimated
ENV_REACH = 0.28                 # the same for an environment light. estimated
BAND_STEP_L = 0.5                # L* step between neighbouring soft contours. estimated: a 1 L* step is about the visible limit on a flat ground
MIN_BANDS, MAX_BANDS = 5, 36
ACCENT_MIN = 0.008               # a cel accent smaller than this share of its surface is a blot, not a shape. estimated
CONTACT_MAX = 0.24               # restrained: colour.ao_pieces totals 0.52 of ink at the seam, which reads as a dirty outline. estimated
BOUNCE_MAX = 0.6                 # speed/rules.json SPD-R14: reflected light stays inside the shadow family
SCATTER_MAX = 0.26               # skin terminator warmth. estimated
THIN_FRACTION = 0.035            # a surface with half-thickness under this share of the canvas counts as thin (ears, fingers). estimated
DEPTH_STEP_FRACTION = 0.006      # default depth between layers as a share of the canvas size. estimated
CAST_GAP = 0.25                  # a caster floats this share of its own half-thickness above the receiver: big forms cast further than thin locks. estimated
SOFT_PENUMBRA = 0.08             # penumbra per unit of throw when a soft shadow has no sized source. estimated


def _u3(v):
    v = np.asarray(list(v) + ([DEFAULT_Z] if len(v) == 2 else []), float)
    n = float(np.linalg.norm(v))
    if n < 1e-9: raise BadOp("a light direction cannot be zero", '"dir": [-0.6, -0.8, 0.55]')
    return v / n


# ===================================================================== guides
def make_guide(st, op):
    """validated, canonical light parameters from a light_guide op"""
    typ = op.get("type") or ("point" if "pos" in op else "environment" if ("sky" in op or "ground" in op) else "directional")
    if typ not in TYPES: raise BadOp(f"light_guide: unknown type '{typ}'", f"one of {', '.join(TYPES)}")
    role = op.get("as", "key")     # `role` is an annotation key the op layer strips, so a guide says what it is with "as"
    if role not in ROLES: raise BadOp(f"light_guide: unknown role '{role}'", f"\"as\": one of {', '.join(ROLES)}")
    g = {"id": op["id"], "type": typ, "role": role, "intensity": float(op.get("intensity", 1.0)), "color": op.get("color"), "affects": op.get("affects"), "excludes": op.get("excludes"),
         "casts": bool(op.get("casts", role in KEYLIKE)), "size": float(op.get("size", 0.0)), "radius": op.get("radius"), "source": op.get("source")}
    if typ in ("point", "area"):
        if "pos" not in op: raise BadOp(f"light_guide '{op['id']}' ({typ}) needs pos", '"pos": [120, 40, 200]')
        g["pos"] = [float(op["pos"][0]), float(op["pos"][1]), float(op["pos"][2]) if len(op["pos"]) > 2 else 0.35 * max(st.w, st.h)]
        if typ == "area":
            g["w"], g["h"] = float(op.get("w", 40.0)), float(op.get("h", 40.0))
            g["size"] = max(g["size"], 0.5 * max(g["w"], g["h"]))
    elif typ == "directional":
        if "dir" not in op: raise BadOp(f"light_guide '{op['id']}' needs dir", '"dir": [-0.6, -0.8, 0.55] (toward the light)')
        g["dir"] = [round(float(x), 6) for x in _u3(op["dir"])]
    else:
        g["sky"] = op.get("sky"); g["ground"] = op.get("ground")
        if not g["sky"] and not g["ground"]: raise BadOp(f"light_guide '{op['id']}' (environment) needs sky or ground", '"sky": "dusk", "ground": "moss"')
    if typ == "environment" and "casts" not in op: g["casts"] = False
    g["sig"] = hashlib.sha1(json.dumps(g, sort_keys=True).encode()).hexdigest()[:12]
    return g


def guide_marker(st, g):
    """what the guide draws on its layer so a person can see it (never exported)"""
    S = max(st.w, st.h); r = 0.018 * S
    if g["type"] == "directional":
        d = np.array(g["dir"][:2]); n = float(np.hypot(*d))
        d = d / n if n > 1e-6 else np.array([0.0, -1.0])
        c = np.array([st.w / 2, st.h / 2]) + d * 0.42 * min(st.w, st.h)
        shaft = LineString([tuple(c), tuple(c - d * 0.16 * S)]).buffer(r * 0.22)
        head = Point(tuple(c)).buffer(r * 0.8)
        return unary_union([shaft, head])
    if g["type"] == "environment":
        return box(0, 0, st.w, 0.01 * S)
    p = Point(g["pos"][0], g["pos"][1])
    if g["type"] == "area":
        return affinity.translate(box(-g["w"] / 2, -g["h"] / 2, g["w"] / 2, g["h"] / 2), g["pos"][0], g["pos"][1]).boundary.buffer(r * 0.2)
    return p.buffer(r)


def rig_of(st, names=None):
    """the guides this document has, each read so `update` can see it; with no guide at all the document's global light is the key"""
    out = []
    if names:
        for n in names:
            _, it = st.find_item(n)
            if "light_guide" not in it: raise BadOp(f"item '{n}' is not a light guide", "lights must name light_guide ids")
            out.append(it["light_guide"])
    else:
        for L in st.layers:
            if L.kind == "guide":
                for it in L.items:
                    if "light_guide" in it: out.append(it["light_guide"])
    if out: return out
    d = pen.unit(st.light); v = _u3([float(d[0]), float(d[1])])
    return [{"id": "(global)", "type": "directional", "role": "key", "intensity": 1.0, "color": None, "affects": None, "excludes": None, "casts": True, "size": 0.0, "radius": None,
             "source": None, "dir": [float(x) for x in v], "sig": "global:" + ",".join(f"{x:.4f}" for x in v)}]


def _pattern(p, value): return value is not None and (p == value or (p.endswith(".*") and value.startswith(p[:-1])) or p == "*")


def affects(g, surf):
    names = [surf["id"]] + ([surf["eid"]] if surf.get("eid") else []) + list(surf.get("ancestors") or [])
    if g.get("excludes") and any(_pattern(p, n) for p in g["excludes"] for n in names): return False
    return not g.get("affects") or any(_pattern(p, n) for p in g["affects"] for n in names)


# ===================================================================== raster fields
class Grid:
    """a raster window in drawing units: one surface gets one"""
    def __init__(self, bounds, cell):
        x0, y0, x1, y1 = bounds
        self.cell = float(cell); self.x0 = x0; self.y0 = y0
        self.W = max(4, int((x1 - x0) / self.cell) + 1); self.H = max(4, int((y1 - y0) / self.cell) + 1)
        self._xy = None

    def xy(self):
        if self._xy is None:
            xs = self.x0 + (np.arange(self.W) + 0.5) * self.cell; ys = self.y0 + (np.arange(self.H) + 0.5) * self.cell
            self._xy = np.meshgrid(xs, ys)
        return self._xy

    def raster(self, g, ss=2):
        k = ss / self.cell
        im = Image.new("L", (self.W * ss, self.H * ss), 0); dr = ImageDraw.Draw(im)
        for p in pen._polys(g):
            dr.polygon([((x - self.x0) * k, (y - self.y0) * k) for x, y in p.exterior.coords], fill=255)
            for r in p.interiors: dr.polygon([((x - self.x0) * k, (y - self.y0) * k) for x, y in r.coords], fill=0)
        if ss > 1: im = im.resize((self.W, self.H), Image.BOX)
        return np.asarray(im, np.float32) / 255.0


def _extend(field, mask):
    """values outside the mask copied from the nearest inside pixel, so a contour clipped to the exact outline has no raster stairs"""
    idx = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return field[tuple(idx)]


def inflate(mask, cell, target=96):
    """height field (drawing units) from a mask: solves laplacian(u) = -1 with u = 0 at the outline and returns 2 sqrt(u), which is exactly the
    hemisphere on a disc. Solved coarse (a smooth solution needs no detail) and interpolated up."""
    H, W = mask.shape; f = max(1.0, max(H, W) / float(target))
    ch, cw = max(3, int(round(H / f))), max(3, int(round(W / f)))
    mc = ndi.zoom(mask.astype(np.float32), (ch / H, cw / W), order=1) > 0.5
    idx = -np.ones(mc.shape, int); idx[mc] = np.arange(int(mc.sum())); n = int(mc.sum())
    if n == 0: return np.zeros(mask.shape, np.float32)
    ys, xs = np.nonzero(mc); rows = []; cols = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < mc.shape[0]) & (xx >= 0) & (xx < mc.shape[1])
        o = np.nonzero(ok)[0]; j = idx[yy[o], xx[o]]; good = j >= 0
        rows.append(idx[ys[o][good], xs[o][good]]); cols.append(j[good])
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    A = sparse.coo_matrix((-np.ones_like(rows, float), (rows, cols)), shape=(n, n)).tocsr() + sparse.diags(np.full(n, 4.0))
    cc = cell * H / float(ch)
    u = np.zeros(mc.shape, np.float32); u[mc] = spsolve(A.tocsc(), np.full(n, cc * cc))
    up = ndi.zoom(u, (H / u.shape[0], W / u.shape[1]), order=1)
    up = np.resize(up, mask.shape) if up.shape != mask.shape else up
    up = ndi.gaussian_filter(up, max(0.6, f * 0.5))
    return (2 * np.sqrt(np.clip(up, 0, None))).astype(np.float32) * mask


def noise(shape, sigma, seed):
    r = np.random.RandomState(zlib.crc32(str(seed).encode()) & 0x7fffffff)
    n = ndi.gaussian_filter(r.random_sample(shape), sigma)
    return (n - n.mean()) / (n.std() or 1) * 0.5


def smooth(a, b, x): return pen.smoothstep(a, b, x)


# ===================================================================== surfaces
def plane_of(sp, st):
    """a surface's plane {"type": "wall|floor|custom"} -> (point, normal) with normal z > 0"""
    t = sp.get("type", "custom")
    if t == "wall": return np.array([0.0, 0.0, float(sp.get("z", 0.0))]), np.array([0.0, 0.0, 1.0])
    if t == "floor":
        k = float(sp.get("slope", 0.35))   # how much the floor rises in the picture per unit of depth. estimated
        n = np.array([0.0, -1.0, k]); return np.array([0.0, float(sp["y"]), float(sp.get("z", 0.0))]), n / np.linalg.norm(n)
    n = np.asarray(sp["normal"], float); n = n / np.linalg.norm(n)
    if abs(n[2]) < 0.05: raise BadOp("a light receiver plane cannot be edge-on to the viewer", "give normal z > 0.05")
    return np.asarray(sp["point"], float), n * (1 if n[2] > 0 else -1)


def plane_z(pt, n, X, Y):
    return pt[2] - (n[0] * (X - pt[0]) + n[1] * (Y - pt[1])) / n[2]


def build_fields(st, surf, cfg):
    """the 3-D view of one surface: positions, normals, thickness; lazily built once per pass"""
    if "grid" in surf: return
    G = surf["full"]; b = G.bounds; size = max(b[2] - b[0], b[3] - b[1], 1.0)
    cell = max(1.0 / st.ppu, size / 620.0, float(cfg["cell"] or (1.0 if cfg["treatment"] != "cel" else 0.0)))
    g = Grid((b[0] - 3 * cell, b[1] - 3 * cell, b[2] + 3 * cell, b[3] + 3 * cell), cell)
    M = g.raster(G) > 0.5; X, Y = g.xy()
    if surf.get("plane"):
        pt, n = plane_of(surf["plane"], st)
        Z = plane_z(pt, n, X, Y); N = np.broadcast_to(n, X.shape + (3,)).copy(); H = np.zeros_like(X)
    else:
        H = inflate(M, cell) * float(surf["inflate"] if surf.get("inflate") is not None else cfg["inflate"])
        # smooth a height extended past the outline, or the mask's own stairs show up as a ragged terminator and rim
        gy, gx = np.gradient(ndi.gaussian_filter(_extend(H, M), 1.1), cell)
        N = np.stack([-gx, -gy, np.ones_like(H)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True)
        if surf.get("form") == "cylinder":   # no shading along the axis: Poisson rounds the ends, a cylinder does not
            pts = np.c_[X[M], Y[M]] - np.c_[X[M], Y[M]].mean(0)
            ax = np.linalg.svd(pts, full_matrices=False)[2][0]; a = np.array([ax[0], ax[1], 0.0])
            N = N - (N @ a)[..., None] * a[None, None, :]; N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
        Z = surf["z"] + H * cfg["depth_scale"]
        N = np.stack([_extend(N[..., i], M) for i in range(3)], -1)
        Z = _extend(Z, M); H = _extend(H, M)
    surf.update(grid=g, mask=M, X=X, Y=Y, Z=Z, N=N, H=H, hmax=float(H[M].max()) if M.any() else 0.0)


def light_vector(g, surf):
    """unit vectors toward the light (per pixel, or one), distance (or None)"""
    if g["type"] == "directional":
        v = np.asarray(g["dir"]); return v[None, None, :], None
    if g["type"] == "environment":
        return np.array([[[0.0, -1.0, 0.0]]]), None
    P = np.stack([surf["X"], surf["Y"], surf["Z"]], -1); d = np.asarray(g["pos"]) - P
    dist = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / np.maximum(dist, 1e-6), dist[..., 0]


def irradiance(g, surf, wrap):
    """N.L with wrap, attenuated, for one light on one surface"""
    if g["type"] == "environment": return np.ones_like(surf["X"]) * g["intensity"]
    v, dist = light_vector(g, surf)
    nl = np.sum(surf["N"] * v, -1)
    if wrap: nl = (nl + wrap) / (1 + wrap)
    e = np.clip(nl, 0, 1)
    if dist is not None and g.get("radius"): e = e / (1 + (dist / float(g["radius"])) ** 2)
    return e * g["intensity"]


def pyramid(surf):
    """the caster's mask blurred at a few widths, built once: a penumbra is a lookup between two of them"""
    if "pyr" not in surf:
        surf["pyr_s"] = (0.0, 1.5, 4.0, 9.0, 18.0)   # cells
        m = surf["mask"].astype(np.float32); surf["pyr"] = [m] + [ndi.gaussian_filter(m, s) for s in surf["pyr_s"][1:]]
    return surf["pyr"], surf["pyr_s"]


def throw(rec, caster, g, cfg):
    """-> (qx, qy, t) for receiver pixels: where the ray toward the light meets the caster. On a plane receiver the caster is a card at its depth, so a floor stretches the shadow.
    On a curved receiver the caster rides at `gap` above the local surface and the throw grows as the surface turns away from the light, so the shadow bends over the form."""
    X, Y, Z, N = rec["X"], rec["Y"], rec["Z"], rec["N"]
    if g["type"] == "directional":
        d = np.asarray(g["dir"], float)
        if abs(d[2]) < 0.02: return None
        if rec.get("plane"):
            t = (caster["z"] - Z) / d[2]
        else:
            gap = max(caster["z"] - rec["z"], 0.0) + CAST_GAP * caster["hmax"] * cfg["depth_scale"]
            nl = np.clip(np.sum(N * d, -1), 0.14, 1)
            t = gap / nl; t = np.minimum(t, 3 * gap / max(d[2], 0.2) if d[2] > 0 else t)
        return X + t * d[0], Y + t * d[1], np.maximum(t, 0)
    p = np.asarray(g["pos"], float); D = p[0] - X, p[1] - Y, p[2] - Z
    if rec.get("plane"):
        dz = np.where(np.abs(D[2]) < 1e-3, 1e-3, D[2]); t = (caster["z"] - Z) / dz
        t = np.where((t > 1e-3) & (t < 1.0), t, -1.0)
        return X + t * D[0], Y + t * D[1], t
    gap = max(caster["z"] - rec["z"], 0.0) + CAST_GAP * caster["hmax"] * cfg["depth_scale"]
    dist = np.sqrt(D[0] ** 2 + D[1] ** 2 + D[2] ** 2)
    u = np.stack([D[0] / dist, D[1] / dist, D[2] / dist], -1)
    nl = np.clip(np.sum(N * u, -1), 0.14, 1); t = np.minimum(gap / nl, dist * 0.8)
    return X + t * u[..., 0], Y + t * u[..., 1], t


def cast_field(rec, caster, g, soft, cfg):
    """fraction of the light blocked by `caster` at each receiver pixel: the caster's mask at the thrown position, blurred by the throw for a penumbra"""
    q = throw(rec, caster, g, cfg)
    out = np.zeros_like(rec["X"], np.float32)
    if q is None: return out
    qx, qy, t = q
    ok = (t > 1e-3) & rec["mask"]
    if not ok.any(): return out
    lv, sg = pyramid(caster); grid = caster["grid"]
    fx = (qx[ok] - grid.x0) / grid.cell - 0.5; fy = (qy[ok] - grid.y0) / grid.cell - 0.5
    size = float(g.get("size") or 0)
    tt = t[ok]
    if g["type"] == "directional": sig = tt * max(size, SOFT_PENUMBRA if soft else 0.0)
    else:
        d = np.asarray(g["pos"], float) - np.mean([[rec["X"][ok].mean(), rec["Y"][ok].mean(), rec["Z"][ok].mean()]], 0)
        sig = tt * max(size / max(float(np.linalg.norm(d)), 1.0), SOFT_PENUMBRA if soft else 0.0)
    sc = sig / grid.cell
    vals = []
    for arr in lv:
        vals.append(ndi.map_coordinates(arr, [fy, fx], order=1, mode="constant", cval=0.0))
    vals = np.stack(vals, 0); s_arr = np.asarray(sg)
    idx = np.clip(np.searchsorted(s_arr, sc), 1, len(s_arr) - 1)
    w = np.clip((sc - s_arr[idx - 1]) / (s_arr[idx] - s_arr[idx - 1]), 0, 1); r = np.arange(len(sc))
    v = vals[idx - 1, r] * (1 - w) + vals[idx, r] * w
    out[ok] = v
    return out


def casts_on(rec, caster, g, cfg):
    """cheap rejection before firing rays"""
    if caster["id"] == rec["id"] or not caster["casts"] or not rec["receive"]: return False
    if rec.get("eid") and rec["eid"] == caster.get("eid") and not cfg["cast_within"]: return False    # marks of one mass do not shade each other
    if rec.get("eid") and caster.get("eid") and (caster["eid"] in rec["ancestors"] or rec["eid"] in caster["ancestors"]): return False
    if caster["z"] <= rec["z"] and not rec.get("plane"): return False
    rb = rec["full"].bounds; cb = caster["full"].bounds
    if rec.get("plane"): gap = max(caster["z"] - rec["z"], 0.0) + 120.0   # a plane can receive from far away
    else: gap = max(caster["z"] - rec["z"], 0.0) + CAST_GAP * caster["hmax"] * cfg["depth_scale"]
    if g["type"] == "directional":
        v = np.asarray(g["dir"]); reach = 3 * gap / max(abs(v[2]), 0.2) * float(np.hypot(v[0], v[1])) if not rec.get("plane") else 2.2 * max(rb[2] - rb[0], rb[3] - rb[1])
    else: reach = max(rb[2] - rb[0], rb[3] - rb[1]) * 1.6
    return not (rb[2] + reach < cb[0] or rb[0] - reach > cb[2] or rb[3] + reach < cb[1] or rb[1] - reach > cb[3])


# ===================================================================== fields -> polygons
def iso_geom(field, level, grid, simplify=0.12, min_area=0.15):
    """{field > level} as polygons (even-odd), sub-pixel accurate; nothing is lost at the window edge because the field is padded low"""
    f = np.pad(field.astype(np.float32), 1, constant_values=level - 1.0)
    rings = []
    for c in find_contours(f, level):
        if len(c) < 4: continue
        xy = np.c_[grid.x0 + (c[:, 1] - 0.5) * grid.cell, grid.y0 + (c[:, 0] - 0.5) * grid.cell]
        p = Polygon(xy).buffer(0)
        if p.area > min_area: rings.append(p)
    g = GeometryCollection()
    for p in sorted(rings, key=lambda q: -q.area): g = g.symmetric_difference(p)
    return g.simplify(simplify, preserve_topology=True) if simplify and not g.is_empty else g


def safe_diff(a, b):
    try: return a.difference(b)
    except Exception:
        import shapely
        return shapely.set_precision(shapely.make_valid(a), 0.005).difference(shapely.set_precision(shapely.make_valid(b), 0.005))


def clip_to(g, clip):
    """geometry intersection that survives the occasional GEOS robustness failure on simplified contours"""
    if g.is_empty: return g
    try: return g.intersection(clip)
    except Exception:
        import shapely
        return shapely.set_precision(shapely.make_valid(g), 0.005).intersection(shapely.set_precision(shapely.make_valid(clip), 0.005))


def _lab_of(col): return pen.lab(np.array(pen._hex(col)))[0]


def n_bands(base_hex, tone_hex, amax):
    dl = abs(_lab_of(base_hex) - _lab_of(tone_hex)) * amax
    return int(np.clip(np.ceil(dl / BAND_STEP_L), MIN_BANDS, MAX_BANDS))


def bounce_limit(base_hex, tone_hex, col_hex):
    """the opacity at which bounce over the shadow tone would reach the lit base: reflected light must stay in the shadow family (SPD-R14)"""
    lb, ls, lc = _lab_of(base_hex), _lab_of(tone_hex), _lab_of(col_hex)
    return 1.0 if lc <= ls else float(np.clip((lb - 1.5 - ls) / max(lc - ls, 1e-3), 0.0, 1.0))


def field_pieces(field, grid, clip, color, amax, n, simplify=0.12):
    """nested contours of a 0..1 field, each with the opacity that makes the stack reach the field value exactly (see the ladder below)"""
    pieces = []; prev = 0.0
    for k in range(n):
        lev = (k + 0.5) / n
        A = (k + 1) / n * amax
        a = 1 - (1 - A) / max(1 - prev, 1e-6); prev = A
        g = iso_geom(field, lev, grid, simplify)
        if g.is_empty: continue
        g = clip_to(g, clip)
        if not g.is_empty and g.area > 0.05: pieces.append((g, color, round(float(a), 5)))
    return pieces


def hard_pieces(field, grid, clip, color, opacity=1.0, level=0.5, simplify=0.2, min_share=0.0):
    """one crisp contour; min_share drops accents too small to read as anything but a stray blob"""
    g = iso_geom(field, level, grid, simplify)
    if g.is_empty: return []
    g = clip_to(g, clip)
    try: g = pen._clean(g, 0.15)
    except Exception: g = g.buffer(0)   # GEOS can refuse this overlay on a sliver; the unsmoothed shape is correct
    if min_share and not g.is_empty:
        floor = min_share * clip.area
        g = unary_union([p for p in pen._polys(g) if p.area >= floor]) if pen._polys(g) else g
    return [] if g.is_empty or g.area < 0.1 else [(g, color, opacity)]


def treated(field, treat, surf, base_hex, color, amax, cfg, seedkey):
    """one scalar field in one treatment"""
    if treat == "cel":
        return hard_pieces(field, surf["grid"], surf["clip"], color, min(1.0, amax + 0.08))
    if treat == "painterly":
        f = np.clip(field + noise(field.shape, 2.4, seedkey) * 0.16 * (field > 0.02) * (field < 0.98), 0, 1)
        return field_pieces(ndi.gaussian_filter(f, 0.8), surf["grid"], surf["clip"], color, amax, 4, 0.2)
    return field_pieces(ndi.gaussian_filter(field, 1.8), surf["grid"], surf["clip"], color, amax, n_bands(base_hex, color, amax), simplify=0.06)   # tight simplify: a wobble in one contour reads as a streak


# ===================================================================== tones
def tones(st, surf):
    """shadow tones come from the owner's own ramp, or hand-picked <fill>_shade / <fill>_deep. No colour is invented: a palette lock stays intact,
    and DATA/master_color/rules.json light_shadow_hue / color_theory opposite_directions are carried by the ramp, which already cools its shadows."""
    fill = surf.get("fill"); pal = st.pal
    if fill and not fill.startswith("#") and "." not in fill and fill in pal.c:
        c = pal.c[fill]; shade = pal.c.get(f"{fill}_shade", {}).get("base") or c.get("shadow")
        deep = pal.c.get(f"{fill}_deep", {}).get("base") or c.get("deep") or shade
        return {"base": c["base"], "shadow": shade, "deep": deep, "light": c.get("light"), "rim": c.get("rim"), "highlight": c.get("highlight")}
    base = surf.get("hex") or "#808080"; r = pen.ramp(base)
    r["base"] = base
    return r


def warm_of(st, surf):
    """the colour of light that has passed through flesh: a named blush if the palette has one, else the base's warm neighbour on the ramp"""
    pal = st.pal
    for n in ("blush", "sss", "lip", "skin_warm"):
        if n in pal.c: return pal.c[n]["base"]
    return tones(st, surf).get("light") or tones(st, surf)["base"]


def guide_color(st, g, fallback):
    return st.color(g["color"]) if g.get("color") else fallback


# ===================================================================== collecting surfaces
def _surf(st, oid, it, L, order, cfg, over, eid, kind, fill, hexc, material, geom=None, full=None):
    if geom is not None: g = geom
    else:
        g = it.get("geom")     # a shape's own outline; its pieces may include a stroke past it, and verify_relationships measures against this one
        if g is None or g.is_empty: g = SC.item_geom(it)
    g = g.buffer(0) if not g.is_valid else g
    return {"id": oid, "it": it, "L": L, "layer": L.name, "order": order, "eid": eid, "kind": kind, "fill": fill, "hex": hexc, "material": material, "clip": g, "full": full if full is not None else g,
            "form": over.get("form"), "plane": over.get("plane"), "inflate": over.get("inflate"), "thickness": float(over.get("thickness", 0.0)),
            "casts": bool(over.get("cast", not over.get("plane"))), "receive": bool(over.get("receive", True)), "treatment": over.get("treatment"), "z_set": over.get("z"), "stand_on": over.get("stand_on"),
            "ancestors": SC.ancestors(st, eid) if eid and eid in st.entities else []}


def collect(st, op, cfg):
    """the surfaces a pass lights. By fill layer (`source`), entity tree (`root`), named items (`items`) or vector layers (`layers`)."""
    over = op.get("surfaces") or {}
    skip = [re.compile(p) for p in (op.get("skip") or [])]
    out = []; min_area = float(op.get("min_area", 12.0))
    def wanted(sid, eid, area):
        if skip and any(p.search(sid) for p in skip): return False
        for k in (sid, eid):
            if k is not None and k in over and over[k].get("skip"): return False
        return area >= min_area or sid in over or (eid in over if eid else False)
    src = op.get("source")
    if src:
        L = st.layer(src)
        if L.kind != "fill": raise BadOp(f"light_pass source '{src}' is not a fill layer", "use a flats layer, or `root` / `items` / `layers`")
        for idx, it in enumerate(L.items):
            if it.get("kind") != "region" or not it.get("pieces") or it.get("hole"): continue
            G = it.get("full") or it["geom"]
            links = st.links.get(it["id"], [])
            eid = links[0]["entity"] if links else None
            o = dict(over.get(it.get("name") or "", {}), **over.get(it["id"], {}))
            if not wanted(it["id"], eid, G.area): continue
            fill = it.get("color"); hexc = it["pieces"][0][1]
            mat = o.get("material") or (SC.material_of(st, eid) if eid else None)
            out.append(_surf(st, it["id"], it, L, (0, idx), cfg, o, eid, "region", fill, hexc, mat, geom=it["geom"], full=G))
    else:
        items = []     # (layer, item, order, entity)
        if op.get("root"):      # `entity` is an annotation key the op layer strips before the handler runs
            root = op["root"]
            if root not in st.entities: raise BadOp(f"light_pass: no entity '{root}'", f"entities: {', '.join(sorted(st.entities)[:30])}")
            for eid in [root] + SC.descendants(st, root):
                e = st.entities[eid]
                if e["kind"] == "feature" and eid not in over: continue
                for row in SC.items_of(st, eid, SC.BASE_ROLES, deep=False):
                    L = st.layer(row["layer"]); it = next(x for x in L.items if x["id"] == row["item"])
                    items.append((L, it, tuple(row["z"]), eid))
        elif op.get("items"):
            for n in op["items"]:
                L, it = st.find_item(n); items.append((L, it, (st.index(L.name), 0), (st.links.get(n) or [{}])[0].get("entity")))
        elif op.get("layers"):
            for n in op["layers"]:
                L = st.layer(n)
                for idx, it in enumerate(L.items):
                    if it.get("pieces"): items.append((L, it, (st.index(n), idx), (st.links.get(it["id"]) or [{}])[0].get("entity")))
        else: raise BadOp("light_pass needs source, entity, items or layers", '{"op": "light_pass", "entity": "v"} or {"op": "light_pass", "source": "flats"}')
        for L, it, z, eid in items:
            G = SC.item_geom(it)
            if G is None or G.is_empty: continue
            o = dict(over.get(eid or "", {}), **over.get(it["id"], {}))
            if not wanted(it["id"], eid, G.area): continue
            spec = it.get("spec") or {}; fill = spec.get("fill") if isinstance(spec.get("fill"), str) else None
            mat = o.get("material") or (SC.material_of(st, eid) if eid else None)
            out.append(_surf(st, it["id"], it, L, z, cfg, o, eid, st.entities[eid]["kind"] if eid in st.entities else None, fill, it["pieces"][0][1], mat, full=G))
    assign_depth(st, out, cfg, src)
    return out


def assign_depth(st, surfs, cfg, source):
    """z from the paint order unless given: a flats region inherits the paint order of the form it came from (same id), so overlap still means in front"""
    orders = []
    for s in surfs:
        if source:
            ord2 = None
            for li, L in enumerate(st.layers):
                if L.kind == "vector":
                    for j, it in enumerate(raw_items(L)):
                        if it["id"] == s["id"] and it.get("geom") is not None: ord2 = (li, j); break
                if ord2: break
            orders.append(ord2 or (-1, s["order"][1]))
        else: orders.append(s["order"])
    layers = sorted({o[0] for o in orders})
    by_layer = {}
    for o in orders: by_layer.setdefault(o[0], []).append(o[1])
    for s, o in zip(surfs, orders):
        z = layers.index(o[0]) * cfg["depth_step"]
        idxs = sorted(by_layer[o[0]])
        if len(idxs) > 1: z += idxs.index(o[1]) / float(len(idxs)) * cfg["depth_step"] * 0.6
        s["z_auto"] = float(z)
    for s in surfs:
        s["z"] = float(s["z_set"]) if s["z_set"] is not None else s["z_auto"]
    for s in surfs:   # a caster standing on a plane receiver sits at the plane's depth along its base, so the shadow starts at the contact
        if s.get("stand_on"):
            ref = next((x for x in surfs if x["id"] == s["stand_on"]), None)
            if ref is None or not ref.get("plane"): raise BadOp(f"surface '{s['id']}': stand_on '{s['stand_on']}' is not a plane surface in this pass", "name a surface with a plane")
            pt, n = plane_of(ref["plane"], st); b = s["full"].bounds
            s["z"] = float(plane_z(pt, n, (b[0] + b[2]) / 2, b[3]))
    for s in surfs: s["zmin"] = s["z"]


def resolve_treatment(cfg, surf):
    t = surf["treatment"] or cfg["treatment"]
    if t == "mixed": return cfg["mixed"].get(surf.get("material"), cfg["mixed"].get("*", "cel"))
    return t


# ===================================================================== the pass
def config(st, op):
    def_step = DEPTH_STEP_FRACTION * max(st.w, st.h)
    mixed = dict({"skin": "soft", "*": "cel"}, **(op.get("mixed") or {}))
    t = op.get("treatment", "cel")
    if t not in TREATMENTS: raise BadOp(f"light_pass: unknown treatment '{t}'", f"one of {', '.join(TREATMENTS)}")
    return {"treatment": t, "mixed": mixed, "depth_step": float(op.get("depth_step", def_step)), "depth_scale": float(op.get("depth_scale", 0.45)), "inflate": float(op.get("inflate", 1.0)),
            "cell": op.get("cell"), "terminator": float(op.get("terminator", TERMINATOR)), "core": float(op.get("core", CORE)), "contact": op.get("contact", True),
            "contact_radius": op.get("contact_radius"), "contact_strength": float(op.get("contact_strength", 1.0)), "rim": op.get("rim", True), "rim_width": op.get("rim_width"), "rim_color": op.get("rim_color", "tone"), "bounce": op.get("bounce", True),
            "translucency": op.get("translucency", True), "highlight": op.get("highlight", False), "cast": op.get("cast", True), "cast_within": bool(op.get("cast_within", False)), "shadow_opacity": float(op.get("shadow_opacity", 0.9))}


def run_pass(st, op):
    """-> [(surface, [item specs])]. Does the sums only; the handler places items."""
    cfg = config(st, op)
    surfaces = collect(st, op, cfg)
    if not surfaces: raise BadOp("light_pass found no surface", "check source/entity/items, or lower min_area")
    rig = rig_of(st, op.get("lights"))
    pid = op["id"]
    for s in surfaces: build_fields(st, s, cfg)
    sil = group_outside(st, surfaces, cfg)
    results = []
    for s in surfaces:
        items = []
        lit = [g for g in rig if affects(g, s)]
        if lit: items = light_surface(st, s, surfaces, lit, cfg, sil, pid)
        results.append((s, items))
    return cfg, rig, surfaces, results


def casting(rig): return [g for g in rig if g["casts"]]


def group_outside(st, surfaces, cfg):
    """distance to the outside of the whole lit group: the rim light only ever touches an exposed silhouette"""
    G = unary_union([s["full"] for s in surfaces]); b = G.bounds
    cell = max(1.0 / st.ppu, float(cfg["cell"] or 1.0))
    g = Grid((b[0] - 4 * cell, b[1] - 4 * cell, b[2] + 4 * cell, b[3] + 4 * cell), cell)
    return {"grid": g, "dist": ndi.distance_transform_edt(g.raster(G) > 0.5) * cell}


def light_surface(st, s, surfaces, rig, cfg, sil, pid):
    """form shadow, casts, contact, bounce, translucency, rim, highlight: every field is computed on this surface's grid, clipped to its owner"""
    mat = s.get("material"); treat = resolve_treatment(cfg, s)
    key = "skin" if mat == "skin" else None
    wrap = WRAP[key] if treat != "cel" else 0.0; w = SOFT_W[key]
    T = cfg["terminator"]; base = s["hex"] or "#808080"; tn = tones(st, s)
    keys = [g for g in rig if g["role"] in KEYLIKE]; fills = [g for g in rig if g["role"] == "fill"]; rims = [g for g in rig if g["role"] == "rim"]
    envs = [g for g in rig if g["type"] == "environment"]
    grid = s["grid"]; sig = {g["id"]: g["sig"] for g in rig}
    N0 = np.zeros_like(s["X"], np.float32)
    lit = sum((irradiance(g, s, wrap) for g in keys), N0) / max(1.0, sum(g["intensity"] for g in keys) or 1.0)
    fill = sum((irradiance(g, s, wrap) for g in fills), N0)
    Sfrac = 1.0 - np.clip(fill, 0, 1) * FILL_REACH
    if envs:
        up = np.clip(0.5 - 0.5 * s["N"][..., 1], 0, 1)
        e = sum((g["intensity"] * (up if g.get("sky") and not g.get("ground") else 1 - up if g.get("ground") and not g.get("sky") else np.ones_like(up)) for g in envs), N0)
        Sfrac = Sfrac * (1.0 - np.clip(e, 0, 1) * ENV_REACH)
    out = []

    def item(role, suffix, pieces, extra=None):
        if not pieces: return
        out.append({"role": role, "suffix": suffix, "pieces": pieces, "meta": dict({"treatment": treat}, **(extra or {}))})

    # ----- form shadow (DATA/composition/rules.json shading_vocabulary; speed/rules.json SPD-R14: darkest at the terminator)
    if keys and treat == "cel":
        # a continuous ramp around the threshold: its 0.5 contour lands sub-pixel on the terminator, so a hard cel edge has no stairs
        S1 = np.clip(0.5 + (T - lit) * 6, 0, 1).astype(np.float32); S2 = np.clip(0.5 + (cfg["core"] - lit) * 6, 0, 1).astype(np.float32)
    else:
        S1 = 1 - smooth(T - w, T + w, lit); S2 = 1 - smooth(cfg["core"] - w * 0.6, cfg["core"] + w * 0.6, lit)
    if not keys:   # no key touches this surface: it is all shadow side, left to the fill and rim
        S1 = np.ones_like(lit); S2 = np.zeros_like(lit)
    if treat == "cel":
        form_p = hard_pieces(S1, grid, s["clip"], tn["shadow"], 1.0) + hard_pieces(S2, grid, s["clip"], tn["deep"], 1.0)
    else:
        amax = cfg["shadow_opacity"]
        form_p = treated(S1 * Sfrac, treat, s, base, tn["shadow"], amax, cfg, f"{pid}{s['id']}f1") + treated(S2 * Sfrac * 0.55, treat, s, base, tn["deep"], 0.55, cfg, f"{pid}{s['id']}f2")
    item("shade", "form", form_p, {"light": sig, "guides": [g["id"] for g in keys]})
    form_geom = unary_union([p[0] for p in form_p]) if form_p and treat == "cel" else None
    Sform = S1 * Sfrac

    # ----- cast shadows: one item per caster group (entity) and casting light, never doubled over the form shadow
    if cfg["cast"] and s["receive"]:
        for g in rig:
            if not g["casts"]: continue
            groups = {}
            for c in surfaces:
                if casts_on(s, c, g, cfg): groups.setdefault(c.get("eid") or c["id"], []).append(c)
            for gk, cs in groups.items():
                C = np.zeros_like(lit, np.float32)
                for c in cs: C = np.maximum(C, cast_field(s, c, g, treat != "cel", cfg))
                if C.max() <= 0.02: continue
                if treat == "cel":   # opaque, so only subtract the form polygon: a raster mask here would put stairs along the terminator
                    p = hard_pieces(C, grid, safe_diff(s["clip"], form_geom) if form_geom is not None else s["clip"], tn["shadow"], 1.0)
                else:
                    C = ndi.gaussian_filter(C, 0.8)
                    Sm = np.maximum(Sform, C); Cc = (Sm - Sform) / np.maximum(1 - Sform, 1e-3) * Sfrac
                    p = treated(Cc, treat, s, base, tn["shadow"], cfg["shadow_opacity"], cfg, f"{pid}{s['id']}{gk}{g['id']}")
                item("cast", f"cast_{gk}" + ("" if len(casting(rig)) == 1 else f"_{g['id']}"), p, {"light": sig, "guide": g["id"], "caster": gk, "casters": [c["id"] for c in cs]})

    # ----- contact shadow / restrained occlusion: one item per surface
    if cfg["contact"]:
        r0 = float(cfg["contact_radius"] or max(1.5, 0.06 * np.sqrt(s["full"].area))) * (0.5 if treat == "cel" else 1.0)   # a hard band reads as a halo unless it hugs the seam
        A = np.zeros_like(lit, np.float32); with_ = []
        for c in contact_casters(st, s, surfaces, cfg):
            cm = grid.raster(c["full"]) <= 0.5
            if cm.all(): continue
            A = np.maximum(A, np.exp(-(ndi.distance_transform_edt(cm) * grid.cell / r0) ** 2) * cm * s["mask"]); with_.append(c["id"])
        if A.max() > 0.02:
            amax = CONTACT_MAX * cfg["contact_strength"]
            if treat == "cel": p = hard_pieces(A, grid, s["clip"], tn["deep"], amax, level=0.55, simplify=0.15, min_share=ACCENT_MIN)
            else: p = field_pieces(ndi.gaussian_filter(A, 0.6), grid, s["clip"], tn["deep"], amax, 10)
            item("ao", "contact", p, {"casters": with_})

    # ----- bounce: reflected light inside the shadow, from a bounce guide or the environment's ground (SPD-R14; composition/rules.json reflected_light_separates)
    if cfg["bounce"]:
        sources = [g for g in rig if g["role"] == "bounce"] + [g for g in envs if g.get("ground")]
        for g in sources:
            if g["type"] == "environment":
                bv = np.array([0.0, 1.0, 0.0]); col = st.color(g["ground"])
            elif g["type"] == "directional":
                bv = np.asarray(g["dir"]); col = guide_color(st, g, tn["light"])
            else:
                bv = (np.asarray(g["pos"]) - np.array([s["full"].centroid.x, s["full"].centroid.y, s["z"]])); bv = bv / (np.linalg.norm(bv) or 1); col = guide_color(st, g, tn["light"])
            B = np.clip(s["N"] @ bv, 0, 1) ** 1.3 * S1 * g["intensity"]
            limit = bounce_limit(base, tn["shadow"], col)
            if B.max() < 0.08 or limit < 0.08: continue
            bounce_a = min(BOUNCE_MAX, limit)
            if treat == "cel": p = hard_pieces(B, grid, s["clip"], col, bounce_a, level=0.45, simplify=0.15, min_share=ACCENT_MIN)
            else: p = treated(np.clip(B / 0.7, 0, 1), treat, s, base, col, bounce_a, cfg, f"{pid}{s['id']}b{g['id']}")
            item("bounce", f"bounce_{g['id']}", p, {"guide": g["id"], "light": sig})

    # ----- skin: warm terminator and light through thin parts (master_color/skin.json backlit face note; depth of effect estimated)
    if mat == "skin" and cfg["translucency"]:
        warm = warm_of(st, s)
        if treat != "cel" and keys:
            band = np.exp(-((lit - T * 0.85) / (w * 0.75)) ** 2) * S1 * s["mask"]
            item("translucency", "scatter", field_pieces(ndi.gaussian_filter(band, 0.7), grid, s["clip"], warm, SCATTER_MAX, 10), {"light": sig})
        thin = max(1e-6, THIN_FRACTION * max(st.w, st.h))
        if s["hmax"] < thin * 2.2:
            back = sum((g["intensity"] * np.clip(-np.asarray(g["dir"] if g["type"] == "directional" else [0.0, 0.0, -1.0])[2], 0, 1) for g in rig if g["type"] != "environment" and g["role"] in ("key", "rim", "practical", "fill")), 0.0)
            if back > 0.02:
                tr = np.exp(-(s["H"] * 2) / thin) * np.clip(back, 0, 1) * s["mask"]
                if treat == "cel": p = hard_pieces(tr, grid, s["clip"], warm, 0.75, level=0.45, simplify=0.15)
                else: p = field_pieces(ndi.gaussian_filter(tr, 0.7), grid, s["clip"], warm, 0.7, 10)
                item("translucency", "transmit", p, {"light": sig})

    # ----- rim: only on the exposed silhouette, and only where nothing stands between the rim light and the form
    if cfg["rim"]:
        for g in rims:
            rw = float(cfg["rim_width"] or np.clip(0.035 * np.sqrt(s["full"].area), 1.2, 0.008 * max(st.w, st.h)))
            band = sil_lookup(sil, s, rw)
            v, _ = light_vector(g, s)
            facing = np.clip(np.sum(s["N"][..., :2] * v[..., :2], -1), 0, 1)
            R = smooth(0.25, 0.6, facing) * band * s["mask"]
            if R.max() < 0.02: continue
            block = np.ones_like(R)
            for c in surfaces:
                if c["id"] != s["id"] and c["casts"] and casts_on_rim(s, c, g, cfg):
                    block = block * (1 - np.clip(cast_field(s, c, g, True, cfg), 0, 1))
            R = R * block
            if R.max() < 0.02: continue
            col = guide_color(st, g, tn["rim"] or tn["light"] or base) if cfg["rim_color"] == "guide" else (tn["rim"] or tn["light"] or base)   # a pale rim tinted to each form: not a cream outline on dark hair
            if treat == "cel": p = hard_pieces(R, grid, s["clip"], col, 0.95, level=0.45, simplify=0.15)
            else: p = treated(np.clip(R / 0.85, 0, 1), treat, s, base, col, 0.85, cfg, f"{pid}{s['id']}rim")
            item("rim", f"rim_{g['id']}", p, {"guide": g["id"], "light": sig})

    # ----- highlight on the lit side only
    if cfg["highlight"] and keys and not s.get("plane"):
        g0 = keys[0]; v, _ = light_vector(g0, s); h = v + np.array([0.0, 0.0, 1.0]); h = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6)
        sp = np.clip(np.sum(s["N"] * h, -1), 0, 1) ** float(s.get("shininess") or 28) * s["mask"]
        if sp.max() > 0.3:
            col = tn["highlight"] or tn["light"]
            item("highlight", "highlight", hard_pieces((sp > 0.5).astype(np.float32), grid, s["clip"], col, 0.9) if treat == "cel" else field_pieces(ndi.gaussian_filter(sp, 0.8), grid, s["clip"], col, 0.85, 8), {"guide": g0["id"], "light": sig})
    return out


def casts_on_rim(s, c, g, cfg):
    """an occluder for a rim light: on the light's side of the surface in depth, and near it in the picture"""
    if s.get("eid") and s["eid"] == c.get("eid"): return False
    lz = g["dir"][2] if g["type"] == "directional" else g["pos"][2] - s["z"]
    if not (c["z"] > s["z"] if lz > 0 else c["z"] < s["z"]): return False
    b0 = s["full"].bounds; b1 = c["full"].bounds; m = 0.6 * max(b0[2] - b0[0], b0[3] - b0[1])
    return not (b0[2] + m < b1[0] or b0[0] - m > b1[2] or b0[3] + m < b1[1] or b0[1] - m > b1[3])


def sil_lookup(sil, s, rw):
    """1 inside the rim band of the group silhouette, falling to 0 at its inner edge"""
    g = sil["grid"]; X, Y = s["X"], s["Y"]
    d = ndi.map_coordinates(sil["dist"], [(Y - g.y0) / g.cell - 0.5, (X - g.x0) / g.cell - 0.5], order=1, mode="nearest")
    return 1 - smooth(rw * 0.7, rw, d)


def contact_casters(st, s, surfaces, cfg):
    """what touches this surface: a declared relation, an overlap with something just in front, or a body standing on a plane receiver"""
    out = []; explicit = cfg["contact"] if isinstance(cfg["contact"], (list, dict)) else None
    pairs = explicit.get("pairs") if isinstance(explicit, dict) else explicit
    rels = {(r["a"], r["b"]) for r in st.relations if r["rel"] in SC.ATTACHMENT_RELS} | {(r["b"], r["a"]) for r in st.relations if r["rel"] in SC.ATTACHMENT_RELS}
    for c in surfaces:
        if c["id"] == s["id"] or c["z"] <= s["z"]: continue
        if c["full"].distance(s["full"]) > 1.0: continue
        touching = False
        if pairs: touching = any(a in (s["id"], s.get("eid")) and b in (c["id"], c.get("eid")) for a, b in pairs)
        else:
            if s.get("plane"): touching = not c.get("plane")     # a body on a plane, not a plane against a plane
            elif s.get("eid") and c.get("eid") and (s["eid"], c["eid"]) in rels: touching = True
            elif s["L"] is c["L"] or abs(s["z"] - c["z"]) <= 1.2 * cfg["depth_step"]: touching = c["full"].intersection(s["full"]).area > 0.5
        if touching: out.append(c)
    return out


STACK_RE = re.compile(r"^(.*?)(?:_soft)?\d+$")


def stacked_rings(st, surf):
    """groups of nested, same-colour marks owned by this surface: the \"core plus faint growing offsets\" soft edge (portrait's blush and satin)"""
    groups = {}
    for iid, links in st.links.items():
        for l in links:
            if l["owner"] == surf["id"] and l["role"] not in SC.BASE_ROLES + ("line", ):
                m = STACK_RE.match(iid)
                if m: groups.setdefault((m.group(1), l["role"], l["entity"]), []).append(iid)
    out = []; index = {}
    for L in st.layers:
        for z, it in enumerate(raw_items(L)): index[it["id"]] = (L, it, z)
    for (name, role, eid), ids in groups.items():
        ids = sorted(i for i in ids if i in index and "light" not in index[i][1] and index[i][1].get("pieces"))
        if len(ids) < 3 or len({index[i][1]["pieces"][0][1] for i in ids}) != 1: continue
        out.append({"name": name, "role": role, "entity": eid, "ids": ids, "color": index[ids[0]][1]["pieces"][0][1], "members": [(index[i][1], index[i][0]) for i in ids]})
    return out


def smooth_stack(st, surf, group, cfg):
    """one continuous field from a stack of rings: the same amount of colour at the same place, without the steps"""
    grid = surf["grid"]; A = np.zeros_like(surf["X"], np.float32)
    for it, _ in group["members"]:
        a = np.zeros_like(A)
        for g, _, o in it["pieces"]: a = 1 - (1 - a) * (1 - grid.raster(g) * o)
        A = 1 - (1 - A) * (1 - a)
    amax = float(A.max())
    if amax < 0.01: return []
    return field_pieces(ndi.gaussian_filter(A / amax, 2.0), grid, surf["clip"], group["color"], amax, n_bands(surf["hex"] or "#808080", group["color"], amax))


def report(st):
    """the rig and what it produced: for tools and tests"""
    rig = rig_of(st) if any("light_guide" in it for L in st.layers if L.kind == "guide" for it in raw_items(L)) else []
    items = []
    for L in st.layers:
        for it in raw_items(L):
            if "light" in it:
                m = it["light"]; items.append({"item": it["id"], "layer": L.name, "role": m["role"], "owner": m["owner"], "pieces": len(it.get("pieces") or []), "overridden": bool(it.get("light_overrides"))})
    return {"lights": [{k: g.get(k) for k in ("id", "type", "role", "intensity", "dir", "pos", "casts", "sig")} for g in rig], "items": items}
