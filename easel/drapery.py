"""drapery: folds from physical causes on the garment surface (Phase 9, SPEC section 18).

garment.Model builds tubes in surface coordinates (theta, u). This module plans FOLDS there: each fold is an editable structure with a family, a rank (large / medium / small), a named cause
(gravity, tension, compression, contact, support), a support it hangs from or is held by, a spine in (theta, u), a width in hu and a depth in hu. Large and medium folds become a real height field on the
tube grid, so the garment's normals, its shade patches, its silhouette and its hem all change with them; the drawn items of the `drapery` op (handlers/drapery.py) are functions of the same structures.

 plan      Model -> [fold]: Plan.skirt / torso / sleeve / legs; numbers below
 edits     g["drape"] = {"edits": [{"id"|"family", "off", "theta", "u", "depth", "width"}], "add": [fold], "families": {name: {"off", "depth", "width"}}}
 apply     heights on the grid, hem bow, refresh of the tube, M.folds (the {tube, kind, uv} lines handlers/garment.py draws)
 local     every fold's id and random draws come from (seed, tube, family, index) and its sig hashes only its own spine and the tube rings under it: an elbow edit cannot change a skirt fold

Fold counts and angles: DATA/costumes/folds.json (fold_lines_by_theta_band: 1 at 130-160, about 1.8 at 100-130, about 2.3 below 100, max 4; pull_angle_vs_limb_axis_deg 12.8 +- 6.3, n=14; twist spiral 53.5, n=2, measured-weak; pull pairs).
Pull lines stop at the form's peak (NOTES_costumes_weapons A1; TEMPLATES fold engine step 3). Cloth table: templates/folds.json "cloth", which cites its rows. Values without a citation are `estimated`.
Family names follow the classic set; the book families map onto them: fold V = half_lock, pull = pull, twist = spiral, gather = gather, hang/drape = pipe, pile = zigzag/inert, covering/flatten = contact on a pipe."""
import json, math, os, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES = ("pipe", "zigzag", "spiral", "half_lock", "diaper", "inert", "pull", "gather", "pleat")
CAUSE_OF = {"pipe": "gravity", "zigzag": "compression", "spiral": "tension", "half_lock": "compression", "diaper": "support", "inert": "contact", "pull": "tension", "gather": "compression", "pleat": "support"}
CAUSES = ("gravity", "tension", "compression", "contact", "support")
RANKS = ("large", "medium", "small")
RANK_DEPTH = {"large": 1.0, "medium": .5, "small": 0.0}      # small folds are drawn, not modelled in the surface (estimated: below the grid's 5 degree columns)
RANK_LINE = {"large": 1.0, "medium": .62, "small": .4}       # line weight share; fold Vs heavier than pull lines (NOTES_costumes_weapons A1, [C] p34)
TH0 = -90.0


_T = None
def tmpl():
    global _T
    if _T is None: _T = json.load(open(os.path.join(HERE, "templates", "folds.json")))["data"]
    return _T


def extra_material(name):
    """materials the garment table lacks (linen, stiff): stiffness numbers from the cloth table, so garment.resolve_spec can fit them"""
    c = tmpl()["cloth"].get(name)
    if c is None or name.startswith("_"): return None
    return {"stiff": c["stiff"], "thick": c["thick"], "stretch": 0, "folds": [max(1, int(c["pipe_n"][0] / 2)), max(2, int(c["pipe_n"][1] / 2))]}


def cloth(g):
    m = g.get("material", "cotton"); t = tmpl()["cloth"]
    if m in t and not m.startswith("_"): return dict(t[m], name=m)
    s = float(g.get("stiffness", .3))                         # unknown material: pick the nearest stiffness (estimated)
    best = min((k for k in t if not k.startswith("_")), key=lambda k: abs(t[k]["stiff"] - s))
    return dict(t[best], name=best)


def spec_of(g):
    d = g.get("drape")
    if d is True or d is None: d = {}
    return dict({"style": "anime", "density": None, "bow": 1.0, "seed": str(g.get("id", g.get("type", "g"))), "edits": [], "add": [], "families": {}}, **d)


def style_of(sp):
    st = tmpl()["drapery_styles"]; s = dict(st.get(sp["style"], st["anime"]))
    if sp.get("density") is not None: s["density"] = float(sp["density"])
    return s


def wrap_th(a):
    return ((a + 90.0) % 360.0) - 90.0


def smooth(t):
    t = np.clip(t, 0.0, 1.0); return t * t * (3 - 2 * t)


# ===================================================================== seated drape: cloth resting on the thighs, off the knees, down with gravity
def is_seated(body):
    j = body.j3; kn = (j["kn_l"] + j["kn_r"]) / 2; hp = (j["hip_l"] + j["hip_r"]) / 2
    d = kn - hp; n = float(np.linalg.norm(d)) or 1.0
    return abs(float(d[1])) / n < .62


def seated_skirt(body, g, top_u, hem_len, clouds):
    """The skirt of a seated figure as an explicit surface, built around the structure a drawing uses: a lap resting on the thigh tops (contact), a shallow sag bridged between the thighs (support),
    a front edge over the knees, then a curtain falling straight down with gravity. Meridians are parallel to the thigh direction: each theta sets a lateral position across the lap; the back half is tucked under the seat (hidden).
    Returns (grid P with the torso rings from waist to hip on top, ring centres, rows above the hip, walked length). The cloth length is conserved per meridian, so the hem drop follows how much cloth the lap used."""
    import garment as G
    c = body.c; n = body.n; i_top = int(round(top_u * (n - 1))); i_hip = max(1, body.i_station(1))
    R0 = G._cloth_field(body, dict(g, _ties=g.get("_ties") or []))
    idx = list(range(i_top, i_hip - 1, -1))
    top = G._grid(np.asarray([c[i] for i in idx]), np.asarray([body.xax[i] for i in idx]), np.asarray([body.zax[i] for i in idx]), np.asarray([R0[i] for i in idx]))    # waist to hip: the bodice cloth, so the seam ring matches
    j3 = body.j3; hl, hr = j3["hip_l"], j3["hip_r"]; hp = (hl + hr) / 2; kl, kr = j3["kn_l"], j3["kn_r"]; kn = (kl + kr) / 2; down = np.array([0.0, -1.0, 0.0])
    thigh = float(np.linalg.norm(kn - hp)); fwd = (kn - hp) / max(1e-6, thigh)
    t_total = float(hem_len) + .85 * max(0.0, 1.0 - abs(float(fwd @ down)))   # hang past the knee: the walk starts on the hip surface, so it covers more than garment.skirt_tube's .55 (estimated)
    stiff = float(g["stiffness"]); ease = max(.03, g["ease"]) + g["thickness"] + (.05 if clouds else 0.0)
    lat = body.frames["pelvis"][:, 0]; up = np.array([0.0, 1.0, 0.0]); fh = fwd - up * float(fwd @ up); fh = fh / (np.linalg.norm(fh) or 1.0)
    # thigh sections: at forward distance f, centre (x, y) and radius from the loft rings
    def thigh_sec(s):
        M = np.asarray(body.parts[f"leg_{s}"]["lofts"]["thigh"]); cen = M.mean(axis=1); r = np.linalg.norm(M - cen[:, None], axis=2).max(axis=1)
        f = (cen - hp) @ fh; x = (cen - hp) @ lat; y = (cen - hp) @ up
        o = np.argsort(f); return f[o], x[o], y[o], r[o]
    T = {s: thigh_sec(s) for s in ("l", "r")}
    y_seat = float(min((hl[1] - hp[1]), (kl[1] - hp[1]), (kr[1] - hp[1])) - float(np.mean(T["l"][3])) - .02)      # seat plane under the thighs, in hp-relative y
    fk = {s: float((j3[f"kn_{s}"] - hp) @ fh) for s in ("l", "r")}; xk = {s: float((j3[f"kn_{s}"] - hp) @ lat) for s in ("l", "r")}
    rk = {s: float(T[s][3][-1]) for s in ("l", "r")}
    w_knee = max(abs(xk["l"]) + rk["l"], abs(xk["r"]) + rk["r"]) + ease + .08 * (1 - stiff)
    flare = math.tan(math.radians(float((g.get("skirt") or {}).get("flare", g["_fit"].get("flare", 0))))) * .6
    valley = .12 - .1 * stiff                                         # how far soft cloth sags between the thighs (estimated: soft .12 hu, stiff almost level; a deep sag reads as a dark lump at a flat camera)
    def top_of(s, f, x):
        fs, xs, ys, rs = T[s]; xc = np.interp(f, fs, xs); yc = np.interp(f, fs, ys); r = np.interp(f, fs, rs) + ease
        dx = np.abs(x - xc)
        val = np.where(dx < r, yc + np.sqrt(np.maximum(r * r - dx * dx, 0)), -1e3)
        return val, yc + r
    def surf(f, x):
        """height of the cloth above a point (x across, f forward): over a thigh it follows the thigh; between thighs it bridges with a sag; beyond the thighs it falls to the seat"""
        tl, peak_l = top_of("l", f, x); tr, peak_r = top_of("r", f, x); y = np.maximum(tl, tr)
        xl, xr = np.interp(f, T["l"][0], T["l"][1]), np.interp(f, T["r"][0], T["r"][1]); lo, hi = np.minimum(xl, xr), np.maximum(xl, xr)
        between = (x > lo) & (x < hi); bridge = (peak_l + peak_r) / 2 - valley * np.clip(1 - np.abs((x - (lo + hi) / 2) / np.maximum(hi - lo, .05)) * 2, 0, 1) ** .5
        y = np.where(between, np.maximum(y, bridge), y)
        fall = np.where((~between) & (y < -100), y_seat + ease, y)   # beyond the outer thigh edge the cloth lies on the seat
        return fall
    N = 34; m1 = G.N_TH + 1; ths = np.radians(np.arange(m1) * 5.0 + G.TH0); s_all = np.linspace(0, 1, N)
    sinth, costh = np.sin(ths), np.cos(ths)
    x_end = costh * (w_knee + flare * t_total)                       # lateral position at the hem: spread by the knees and the flare
    P = np.zeros((N, m1, 3))
    hip_ring = top[-1]
    f_edge = np.interp(x_end, sorted((xk["l"], xk["r"])), [fk["l"] if xk["l"] < xk["r"] else fk["r"], fk["l"] if xk["l"] >= xk["r"] else fk["r"]])     # the front edge of the lap: the knee line
    f_edge = f_edge + (.04 + rk["l"] * .3) * np.clip(1 - np.abs(costh), 0, 1)                                    # the cloth goes a little past the knee at the front
    rho = .14 + .22 * stiff                                                                                       # how round the cloth turns over the knee (estimated: soft cloth tight, stiff cloth wider)
    # per-meridian arc budget along the lap, then whatever is left hangs
    paths = np.zeros((m1, N, 3)); rel0s = np.zeros((m1, 3))
    for j in range(m1):
        p0 = hip_ring[j]; rel0 = np.array([float((p0 - hp) @ lat), float((p0 - hp) @ up), float((p0 - hp) @ fh)]); rel0s[j] = rel0
        # the lap path of this meridian, as (arc length, x, y, f), sampled densely, then cut at the cloth length
        fs = np.linspace(rel0[2], float(f_edge[j]), 120); xs = np.linspace(rel0[0], float(x_end[j]), 120)
        ys = surf(fs, xs); ys = np.maximum(ys, y_seat + ease)
        ys = np.convolve(np.pad(ys, 4, mode="edge"), np.ones(9) / 9.0, mode="valid")       # the cloth does not trace every bump of the loft
        path = np.c_[xs, ys, fs]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        budget = t_total; Lj = float(arc[-1])
        if budget <= Lj:
            s_cut = np.linspace(0, budget, N); pts = np.c_[np.interp(s_cut, arc, xs), np.interp(s_cut, arc, ys), np.interp(s_cut, arc, fs)]
        else:
            drop = budget - Lj
            xe, ye, fe = xs[-1], ys[-1], fs[-1]
            n_rest = int(np.clip(round(N * max(.32, drop / budget)), 10, N - 8)); n_lap = N - n_rest + 1   # the curtain gets rings of its own, so folds there resolve
            s_lap = np.linspace(0, Lj, n_lap); lap = np.c_[np.interp(s_lap, arc, xs), np.interp(s_lap, arc, ys), np.interp(s_lap, arc, fs)]
            dn = np.linspace(0, drop, n_rest)[1:]                 # the curtain: turn over the knee with radius rho, then straight down
            turn = np.minimum(dn / max(.05, rho), 1.0)
            fp = fe + rho * np.sin(turn * math.pi / 2) * .9
            yp = ye - rho * (1 - np.cos(turn * math.pi / 2)) - np.maximum(0, dn - rho * math.pi / 2)
            xp = xe + np.linspace(0, 1, n_rest)[1:] * float(costh[j]) * flare * drop
            pts = np.r_[lap, np.c_[xp, yp, fp]]
        paths[j] = pts
    # the back half of the skirt tucks under the seat: it runs right behind the lap surface of the mirrored front meridian (theta -> -theta), so it stays hidden and every ring still closes
    a = smooth(s_all / .22)[:, None]; dback = np.array([0.0, -.12, -.09])
    for j in range(m1):
        rel0 = rel0s[j]; front = float(smooth((sinth[j] + .12) * 3.2))
        q_f = paths[j] * a + np.repeat([rel0], N, axis=0) * (1 - a)
        # the rear and side cloth hang down the seat from the hip ring to the seat plane, slightly bellied over the glute (the glute mass reaches below the hip ring in a seated figure)
        s_arc = s_all * t_total; yb = np.maximum(y_seat + ease, rel0[1] - s_arc); belly = .06 * np.sin(np.clip(s_arc / .7, 0, 1) * math.pi)
        rad = np.array([rel0[0], 0.0, rel0[2]]); rad = rad / (np.linalg.norm(rad) or 1.0)
        q_b = np.c_[rel0[0] + rad[0] * belly, yb, rel0[2] + rad[2] * belly]
        q = q_f * front + q_b * (1 - front)
        P[:, j] = hp + lat * q[:, 0][:, None] + up * q[:, 1][:, None] + fh * q[:, 2][:, None]
    # neighbouring meridians share cloth: smooth across theta (wrapped), a touch along the walk
    sig = 1.8 + 3.0 * stiff; r = int(max(1, round(3 * sig))); w = np.exp(-.5 * (np.arange(-r, r + 1) / sig) ** 2); w /= w.sum()
    for ax in range(3):
        v = P[:, :-1, ax]
        v = np.apply_along_axis(lambda x_: np.convolve(np.r_[x_[-r:], x_, x_[:r]], w, mode="valid"), 1, v)
        for _ in range(2):
            v = np.apply_along_axis(lambda x_: np.convolve(np.pad(x_, 1, mode="edge"), [.25, .5, .25], mode="valid"), 0, v)
        P[:, :-1, ax] = v; P[:, -1, ax] = v[:, 0]
    G_all = np.concatenate([top, P], axis=0)
    centres = G_all[:, :-1].mean(axis=1)
    return G_all, centres, len(top), t_total


# ===================================================================== the plan
class Plan:
    def __init__(self, M):
        self.M = M; self.g = M.g; self.body = M.body; self.sp = spec_of(M.g); self.style = style_of(self.sp); self.cl = cloth(M.g); self.folds = []; self.count = {}
        self.tubes = {t.name: t for t in M.tubes}
        self.seated = bool(M.t_exists("skirt") and is_seated(self.body))
        self.seed = str(self.sp["seed"])

    def rng(self, *key):
        return np.random.RandomState(zlib.crc32(("|".join(map(str, (self.seed, self.g.get("id", ""), *key)))).encode()) & 0xffffffff)

    def add(self, family, rank, tube, spine, width, depth, cause=None, support=None, sign=1, valley=None, env="hang", extra=None):
        t = self.tubes.get(tube)
        if t is None or len(spine) < 2 or family not in FAMILIES or rank not in RANKS: return None
        k = self.count.get((tube, family), 0); self.count[(tube, family)] = k + 1
        fid = f"{tube}.{family}.{k}"
        spine = [[wrap_th(float(p[0])), float(p[1])] for p in spine]
        cause = dict({"type": CAUSE_OF[family]}, **(cause or {}))
        f = dict({"id": fid, "family": family, "rank": rank, "tube": tube, "spine": spine, "width": float(width), "depth": float(depth), "cause": cause, "support": support or [], "sign": int(sign), "env": env}, **(extra or {}))
        if valley is not None: f["valley"] = [[wrap_th(float(p[0])), float(p[1])] for p in valley]
        self.folds.append(f); return f

    # --- helpers on the surface
    def ring_near(self, t, p):
        """the ring index on tube t whose centre is closest to the 3D point p"""
        return int(np.argmin(np.linalg.norm(t.centres - np.asarray(p, float), axis=1)))

    def theta_toward(self, t, i, d):
        """theta of the ring direction closest to the 3D direction d, read from the ring's own grid so it stays right in any pose"""
        v = t.P[i, :-1] - t.centres[i]; v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        return float(t.ths[int(np.argmax(v @ (np.asarray(d, float) / (np.linalg.norm(d) or 1.0))))])

    def r_at(self, t, u):
        i = int(np.clip(round(u * (t.n - 1)), 0, t.n - 1))
        return float(np.linalg.norm(t.P[i, :-1] - t.centres[i], axis=1).mean())

    def length(self, t):
        return float(np.linalg.norm(np.diff(t.centres, axis=0), axis=1).sum()) or 1.0

    def uv_of(self, t, p):
        """surface coordinates of the grid point closest to the 3D point p"""
        d = np.linalg.norm(t.P[:, :-1] - np.asarray(p, float), axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        return float(t.ths[j]), float(t.us[i])

    # --- planners
    def build(self):
        if self.cl["pipe_n"][1] == 0: return self
        if "skirt" in self.tubes: self.skirt()
        if "torso" in self.tubes: self.torso()
        for s in ("l", "r"):
            if f"sleeve_{s}" in self.tubes: self.sleeve(s)
            if f"leg_{s}" in self.tubes: self.leg(s)
        return self

    def n_large(self, flare=None):
        lo, hi = self.cl["pipe_n"]; n = int(self.rng("n_large").randint(lo, hi + 1))
        if flare is not None: n = max(3, int(round(n * (.45 + .55 * min(1.0, float(flare) / 14.0)))))    # a pencil skirt (no flare) holds fewer, shallower folds (estimated; book: 'flatten' over the hips, DATA/costumes folds taxonomy)
        return n

    def skirt(self):
        g = self.g; cl = self.cl; t = self.tubes["skirt"]; sk = g.get("skirt") or {}; fit = g["_fit"]
        flare = float(sk.get("flare", fit.get("flare", 0))); u_hip = float(getattr(t, "u_hip", .2)); rank_len = cl["valley_len"]
        pleats = sk.get("pleats")
        if pleats:
            n = int(pleats.get("n", 24)); u0 = float(pleats.get("from", .05))
            for k in range(n):
                th = TH0 + 360.0 * (k + .5) / n
                us = np.linspace(u0, 1.0, 12)
                self.add("pleat", "medium", "skirt", np.c_[np.full_like(us, th), us], .6 * self.r_at(t, .9) * 2 * math.pi / n, cl["pipe_depth"] * .55, cause={"by": "waist", "note": "pressed pleat"}, support=[{"kind": "seam", "uv": [th, u0], "name": "waist"}], env="hang")
            if self.seated: self.skirt_lap(t, u_hip)
            return
        if self.seated:
            self.skirt_lap(t, u_hip)
            return
        # hanging pipes: gravity from the waist or hip support (book: drape falls straight down from the last contact, DATA/costumes taxonomy drape_gravity)
        N = self.n_large(flare); rng = self.rng("skirt", "positions")
        step = 360.0 / N; th0 = float(rng.uniform(0, step))
        ths = sorted(wrap_th(th0 + k * step + float(rng.uniform(-.25, .25)) * step) for k in range(N))
        u0 = .03 if flare >= 7 else max(.06, u_hip * .55)         # flared cloth breaks from the waist seam, a slim skirt hangs from the hip form (estimated; [C] p86 tip box)
        hem_r = self.r_at(t, 1.0)
        for k, th in enumerate(ths):
            r = self.rng("skirt", "pipe", k); next_th = ths[(k + 1) % N] + (360.0 if k == N - 1 else 0.0)
            gap = next_th - th; us = np.linspace(u0, 1.0, 18)
            wob = cl["curve"] * float(r.uniform(-1, 1)) * 4.0
            drift = np.sin(us * math.pi * float(r.uniform(.8, 1.4))) * wob + float(r.uniform(-1, 1)) * 2.0 * (us - u0)
            spine = np.c_[th + drift, us]
            w = float(cl["pipe_width"]) * gap * math.pi / 180.0 * hem_r * .55 * float(r.uniform(.85, 1.15))
            d = cl["pipe_depth"] * float(r.uniform(.8, 1.25)) * (.6 + .4 * min(1, flare / 12))
            ulim = 1.0 - rank_len * (1 - u0) * float(r.uniform(.8, 1.1))
            vus = np.linspace(1.0, max(u0 + .02, ulim), 12)
            vdrift = np.sin(vus * math.pi * float(r.uniform(.8, 1.4))) * wob
            valley = np.c_[th + gap / 2 + vdrift + float(r.uniform(-.1, .1)) * gap, vus]
            self.add("pipe", "large", "skirt", spine, w, d, cause={"type": "gravity", "by": "waist" if u0 < .05 else "hip"}, support=[{"kind": "seam", "uv": [float(spine[0, 0]), u0], "name": "waist" if u0 < .05 else "hip"}], valley=valley, env="hang")
        # medium: a branch in some gaps, hanging from the large fold beside it (it starts below the support and needs that parent)
        large = [f for f in self.folds if f["tube"] == "skirt" and f["family"] == "pipe"]
        nm = int(round(len(large) * cl["medium_n"]))
        for k in range(nm):
            r = self.rng("skirt", "medium", k); par = large[int(r.randint(0, len(large)))]
            th = par["spine"][-1][0] + float(r.uniform(-.55, .55)) * (360.0 / max(1, N)) * .45
            u1 = 1.0; u_a = float(r.uniform(.42, .72)); us = np.linspace(u_a, u1, 12)
            wob = cl["curve"] * float(r.uniform(-1, 1)) * 2.5
            spine = np.c_[th + np.sin(us * 5.2) * wob, us]
            self.add("pipe", "medium", "skirt", spine, par["width"] * .5, cl["pipe_depth"] * .55, cause={"type": "gravity", "by": par["id"]}, support=[{"kind": "fold", "fold": par["id"]}], env="grow")
        # contact: a knee or hip pushing forward stretches the cloth over it, flattens the pipes there and sends pull lines from its peak (DATA/costumes taxonomy flatten; pull pairs crotch -> knee)
        body = self.body
        for s in ("l", "r"):
            kn = body.j3[f"kn_{s}"]; hip = body.j3[f"hip_{s}"]; Rp = body.frames["pelvis"]; fwd_amt = float((kn - hip) @ Rp[:, 2]) / max(1e-6, float(np.linalg.norm(kn - hip)))
            if fwd_amt < .22: continue
            i = self.ring_near(t, kn); th_k = self.theta_toward(t, i, Rp[:, 2] + (kn - hip) * .4); u_k = float(t.us[i])
            for f in large:
                dth = abs(((f["spine"][-1][0] - th_k + 180) % 360) - 180)
                if dth < 25: f["depth"] *= .45; f.setdefault("flatten_by", f"kn_{s}")
            for a, sg in enumerate((-1, 1)):
                r = self.rng("skirt", "contact", s, a); ang = math.radians(float(np.clip(r.normal(12.8, 6.3), 5, 30))) * sg    # pull lines run 12.8 +- 6.3 deg off the limb axis (DATA/costumes pull_angle_vs_limb_axis_deg, n=14)
                u_top = max(.05, u_k - float(r.uniform(.42, .6)))
                us = np.linspace(u_k, u_top, 10); len_hu = (u_k - u_top) * self.length(t)
                drth = math.degrees(len_hu * math.tan(ang) / max(.2, self.r_at(t, u_k)))
                self.add("pull", "medium", "skirt", np.c_[th_k + sg * 4 + np.linspace(0, 1, 10) * drth, us], .05, cl["pipe_depth"] * .3, cause={"type": "contact", "by": f"kn_{s}", "peak": [th_k, u_k], "angle_off_axis": math.degrees(ang)}, support=[{"kind": "peak", "uv": [th_k, u_k], "name": f"kn_{s}"}], sign=-1, env="mid")
        self.gathers("skirt", t, u0=.015, u1=None)

    def gathers(self, tube, t, u0, u1, n=None, downward=True, by="waist"):
        cl = self.cl; n = int(round((n if n is not None else cl["gather_n"]) * cl["small_n"]))
        L = self.length(t)
        for k in range(n):
            r = self.rng(tube, "gather", k, u0); th = TH0 + 360.0 * (k + float(r.uniform(.2, .8))) / max(1, n)
            du = float(r.uniform(.05, .13)) * (2.0 / max(.6, L))
            us = np.linspace(u0, u0 + du if downward else u0 - du, 6)
            spine = np.c_[th + np.linspace(0, 1, 6) * float(r.uniform(-4, 4)), us]
            self.add("gather", "small" if k % 3 else "medium", tube, spine, .03, cl["pipe_depth"] * .35, cause={"type": "compression", "by": by}, support=[{"kind": "seam", "uv": [th, u0], "name": by}], sign=-1, env="start")

    def skirt_lap(self, t, u_hip):
        """the skirt of a seated figure: pull lines along the thigh tops, a sag across the gap between the thighs (diaper), and pipes falling from each knee to the hem (gravity from a contact support)"""
        cl = self.cl; body = self.body; j = body.j3
        kl, kr = j["kn_l"], j["kn_r"]
        for side, kn in (("l", kl), ("r", kr)):
            th_k, u_k = self.uv_of(t, kn + np.array([0, .25, 0]))     # the point of the cloth above this knee (each knee keeps its own folds)
            setattr(t, f"u_knee_{side}", u_k)
            # tension along the thigh top, stopping short of the knee peak (DATA/costumes pull pairs: crotch -> knee, n=4; pull stops at the form's peak)
            for a, sg in enumerate((-1, 1)[:1 + int(cl["medium_n"] > .85)]):
                r = self.rng("skirt", "thigh_pull", side, a); ang = math.radians(float(np.clip(r.normal(12.8, 6.3), 5, 30))) * sg
                us = np.linspace(u_k * float(r.uniform(.45, .62)), u_k * float(r.uniform(.9, .97)), 10); hu = (us[-1] - us[0]) * self.length(t)
                dth = math.degrees(hu * math.tan(ang) / max(.3, self.r_at(t, u_k)))
                self.add("pull", "medium", "skirt", np.c_[th_k + sg * 14 + np.linspace(0, 1, 10) * dth, us], .05, cl["pipe_depth"] * .3, cause={"type": "tension", "by": f"hip->kn_{side}", "peak": [th_k, u_k], "angle_off_axis": abs(math.degrees(ang))}, support=[{"kind": "seam", "uv": [th_k, float(us[0])], "name": "hip"}, {"kind": "peak", "uv": [th_k, u_k], "name": f"kn_{side}"}], sign=-1, env="mid")
            # the cloth lying over each thigh reads as a long cylinder: one broad fold along the thigh top, its shadow side turned from the light (contact: covering fold, DATA/costumes flatten/covering)
            r = self.rng("skirt", "thigh_top", side); us = np.linspace(u_hip * .9, u_k * float(r.uniform(.92, .98)), 12)
            spine = np.c_[th_k + float(r.uniform(-6, 6)) + np.sin(np.linspace(0, math.pi, 12)) * float(r.uniform(-3, 3)), us]
            self.add("pipe", "medium", "skirt", spine, max(.14, self.r_at(t, u_k) * .22), cl["pipe_depth"] * .35, cause={"type": "contact", "by": f"thigh_{side}"}, support=[{"kind": "seam", "uv": [float(spine[0, 0]), float(us[0])], "name": "hip"}, {"kind": "peak", "uv": [th_k, u_k], "name": f"kn_{side}"}], env="mid")
            # pipes from the knee: the knee is the last support, cloth falls straight down from it (DATA/costumes taxonomy drape_gravity, hang)
            ky = float(kn[1]); drop = max(.05, ky - float(t.P[-1, :-1][np.sin(np.radians(t.ths[:-1])) > .1][:, 1].mean()))   # how far the cloth actually falls past this knee
            N = int(np.clip(round(self.n_large() * .4 * min(1.0, drop / .9)), 1, 5)); rng = self.rng("skirt", "knee_pipes", side)
            spread = float(rng.uniform(46, 62))
            for k in range(N):
                r = self.rng("skirt", "knee_pipe", side, k); th = th_k + (k - (N - 1) / 2.0) * spread / max(1, N - 1) * 1.15 + float(r.uniform(-4, 4))
                us = np.linspace(max(.02, u_k - .02), 1.0, 10)
                spine = np.c_[th + np.linspace(0, 1, 10) ** 1.5 * float(r.uniform(-4, 4)) * cl["curve"], us]
                d = cl["pipe_depth"] * float(r.uniform(.85, 1.2)) * min(1.0, .4 + drop); w = max(.1, cl["pipe_width"] * self.r_at(t, 1.0) * .32 * float(r.uniform(.85, 1.15)))
                gap = spread / max(1, N - 1) if N > 1 else spread
                vus = np.linspace(1.0, u_k + (1 - u_k) * (1 - cl["valley_len"]), 10)
                self.add("pipe", "large", "skirt", spine, w, d, cause={"type": "gravity", "by": f"kn_{side}", "support_kind": "contact"}, support=[{"kind": "peak", "uv": [float(spine[0, 0]), float(us[0])], "name": f"kn_{side}"}], valley=np.c_[np.full_like(vus, th + gap * .5 + float(r.uniform(-3, 3))), vus], env="hang")
        # the cloth between the thighs: a catenary sag between the two thigh tops (support: both thighs)
        th_l = self.uv_of(t, kl + np.array([0, .25, 0]))[0]; th_r = self.uv_of(t, kr + np.array([0, .25, 0]))[0]
        u_l, u_r = getattr(t, "u_knee_l"), getattr(t, "u_knee_r"); um = (u_l + u_r) / 2
        lo, hi = sorted((th_l, th_r)); centre = (lo + hi) / 2; span = max(20.0, min(46.0, hi - lo))
        ns = int(round(1 + 1.2 * cl["medium_n"]))
        for k in range(ns):
            r = self.rng("skirt", "diaper", k); ua = u_hip + (um - u_hip) * (.35 + .55 * (k + float(r.uniform(.2, .8))) / max(1, ns))
            sag = float(r.uniform(.04, .08)); hs = span * float(r.uniform(.42, .5))
            tt = np.linspace(-1, 1, 11); spine = np.c_[centre + hs * tt, ua + sag * (1 - tt ** 2)]
            self.add("diaper", "medium" if k < 2 else "small", "skirt", spine, .07, cl["pipe_depth"] * .4, cause={"type": "support", "by": "both thighs"}, support=[{"kind": "peak", "uv": [lo, float(ua)], "name": "thigh_l"}, {"kind": "peak", "uv": [hi, float(ua)], "name": "thigh_r"}], sign=-1, env="mid")
        # the hip crease: cloth compressed where the thigh meets the torso
        rng = self.rng("skirt", "crease")
        for k in range(2 + int(cl["medium_n"] > .7)):
            th = float(centre + rng.uniform(-span, span) * .8); u = max(.04, u_hip * float(rng.uniform(.55, .95)))
            us = np.linspace(u, u + .06, 5)
            self.add("zigzag", "small", "skirt", np.c_[th + (np.arange(5) % 2) * 5 * (1 if k % 2 else -1), us], .03, cl["pipe_depth"] * .3, cause={"type": "compression", "by": "hip crease"}, support=[{"kind": "seam", "uv": [th, float(us[0])], "name": "hip"}], sign=-1, env="start")
        self.gathers("skirt", t, u0=.012, u1=None, n=int(cl["gather_n"] * .6))

    def torso(self):
        g = self.g; cl = self.cl; t = self.tubes["torso"]; M = self.M; body = self.body
        uh = float(M.u_hem); cinched = bool(g.get("_ties"))
        L = self.length(t)
        if cinched and M.u_waist is not None:
            uw = float(M.u_waist)
            n = int(round(cl["gather_n"] * .8))
            for k in range(n):
                r = self.rng("torso", "cinch", k)
                th = 90.0 + float(r.uniform(-1, 1)) * 100.0 if k % 2 else TH0 + float(r.uniform(0, 360))
                du = float(r.uniform(.05, .11)) * (2.0 / max(.6, L)); us = np.linspace(uw + .004, uw + du, 6)
                self.add("gather", "small" if k % 3 else "medium", "torso", np.c_[th + np.linspace(0, 1, 6) * float(r.uniform(-5, 5)), us], .03, cl["pipe_depth"] * .3, cause={"type": "compression", "by": "waist cinch"}, support=[{"kind": "seam", "uv": [th, uw], "name": "waist"}], sign=-1, env="start")
        # waist -> chest peak (DATA/costumes pull pairs, n=6): pull lines from the seam up toward the apex, stopping at it
        if body.has_bust and M.apex_u is not None and uh < M.apex_u - .05:
            for s_, th_a in (("l", 90.0 - 28.0), ("r", 90.0 + 28.0)):
                for a in range(2):
                    r = self.rng("torso", "pull_chest", s_, a); ang = math.radians(float(np.clip(r.normal(12.8, 6.3), 5, 30))) * (-1 if a else 1)
                    us = np.linspace(uh + .012, float(M.apex_u) - float(r.uniform(.03, .06)), 10)
                    hu = (us[-1] - us[0]) * L; dth = math.degrees(hu * math.tan(ang) / max(.3, self.r_at(t, float(us[-1]))))
                    start = th_a + (a - .5) * float(r.uniform(16, 26))
                    self.add("pull", "medium" if a == 0 else "small", "torso", np.c_[start + np.linspace(0, 1, 10) * dth, us], .1, cl["pipe_depth"] * .4, cause={"type": "tension", "by": "waist->chest_peak", "peak": [th_a, float(M.apex_u)], "angle_off_axis": abs(math.degrees(ang))}, support=[{"kind": "seam", "uv": [start, uh], "name": "waist" if cinched else "hem"}, {"kind": "peak", "uv": [th_a, float(M.apex_u)], "name": f"chest_{s_}"}], sign=-1, env="mid")
        # raised arm: tension from the hem side up into the armpit (DATA/costumes pull pairs armpit -> ...; book [C] p42-43 raised arm rides the hem)
        for s_, th_s in (("l", 12.0), ("r", 168.0)):
            e = float(body.rig.get("girdle", {}).get(s_, 0.0))
            if e > .25:
                us = np.linspace(uh + .02, body.u_station(6.7), 12)
                self.add("pull", "large" if e > .5 else "medium", "torso", np.c_[th_s + (90.0 - th_s) * .45 * np.linspace(0, 1, 12), us], .06, cl["pipe_depth"] * .45, cause={"type": "tension", "by": f"armpit_{s_}", "raise": e}, support=[{"kind": "peak", "uv": [th_s, body.u_station(6.9)], "name": f"sh_{s_}"}, {"kind": "seam", "uv": [th_s, uh], "name": "hem"}], sign=-1, env="mid")
        # a loose torso hanging from the shoulders or chest (coat, robe, tunic: no cinch): pipes from the chest down
        if not cinched and float(g["_fit"].get("slope", 1.0)) < .8 and uh < .4:
            N = max(3, int(round(self.n_large() * .6)))
            rng = self.rng("torso", "hang")
            u_top = body.u_station(5.8); step = 180.0 / N; ths = sorted(float(rng.uniform(0, 360)) + TH0 for _ in range(N))
            ths = [TH0 + (k + float(rng.uniform(.25, .75))) * 360.0 / N for k in range(N)]
            for k, th in enumerate(ths):
                r = self.rng("torso", "hang", k)
                us = np.linspace(u_top, uh + .005, 12); wob = cl["curve"] * float(r.uniform(-1, 1)) * 3.0
                self.add("pipe", "large", "torso", np.c_[th + np.sin(us * 7) * wob, us], max(.08, cl["pipe_width"] * self.r_at(t, uh + .1) * .6), cl["pipe_depth"] * .8, cause={"type": "gravity", "by": "chest"}, support=[{"kind": "seam", "uv": [th, float(us[0])], "name": "chest"}], valley=np.c_[np.full_like(us, th + 360.0 / N * .45), us], env="hang")
        # torso twist: spiral tension lines around the waist (DATA/costumes twist.spiral_angle_vs_axis_deg 53.5, n=2, measured-weak; centre-line first: garment sternum follows the twist)
        Rp, Rc = body.frames["pelvis"], body.frames["chest"]
        tw = math.degrees(math.atan2(float(Rc[:, 0] @ Rp[:, 2]), float(Rc[:, 0] @ Rp[:, 0])))
        if abs(tw) > 15.0:
            sign = 1.0 if tw > 0 else -1.0
            n_sp = int(self.rng("torso", "spiral_n").randint(2, 5))
            for k in range(n_sp):
                r = self.rng("torso", "spiral", k); th0 = 90.0 + float(r.uniform(-1, 1)) * 60.0 - sign * 28.0; u0 = uh + (body.u_station(6.2) - uh) * (k + float(r.uniform(.2, .8))) / max(1, n_sp)
                du = float(r.uniform(.16, .26)); dth = sign * math.degrees(du * L * math.tan(math.radians(53.5)) / max(.3, self.r_at(t, u0 + du / 2)))
                us = np.linspace(u0, min(body.u_station(6.8), u0 + du), 10)
                self.add("spiral", "medium", "torso", np.c_[th0 + np.linspace(0, 1, 10) * dth, us], .05, cl["pipe_depth"] * .3, cause={"type": "tension", "by": "torso twist", "twist": tw}, support=[{"kind": "seam", "uv": [th0, float(us[0])], "name": "waist"}], sign=-1, env="mid")
        if g.get("tucked"):
            self.gathers("torso", t, u0=uh + .008, u1=None, by="hem tuck")

    def _bend(self, s, a_key, j_key, b_key):
        j3 = self.body.j3; a = j3[a_key] - j3[j_key]; b = j3[b_key] - j3[j_key]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        ang = math.degrees(math.acos(float(np.clip(a @ b / max(1e-9, na * nb), -1, 1))))
        inside = a / max(1e-9, na) + b / max(1e-9, nb); n_in = float(np.linalg.norm(inside))
        return ang, (inside / n_in if n_in > 1e-6 else None)

    def fold_count(self, ang, tag):
        """count of the compression folds at a joint by its angle (DATA/costumes fold_lines_by_theta_band), limited by what the cloth can show"""
        if ang >= 160: return 0
        if ang >= 130: n = 1
        elif ang >= 100: n = 2 if self.rng("count", tag).rand() < .8 else 1            # mean 1.8 (n=5)
        else:
            r = self.rng("count", tag).rand(); n = 3 if r < .28 else (4 if r < .32 else 2)   # mean 2.28, max 4 (n=18)
        if self.cl["stiff"] >= .6: n = max(1, n - 1)          # coat: few, only at the joint ([C] p57, p89)
        return min(n, 4)

    def joint_folds(self, tube, j_name, ang, inside):
        """half-lock Vs on the concave side of a bent joint: heaviest of the wrinkles, the V opens away from the bend (NOTES_costumes_weapons A1; TEMPLATES fold_v bands)"""
        t = self.tubes[tube]; cl = self.cl
        if inside is None: return
        i = self.ring_near(t, self.body.j3[j_name]); u_e = float(t.us[i]); th_in = self.theta_toward(t, i, inside)
        import figure as FG
        view = FG._Rx(self.body.rig["camera"]["pitch"]).T @ np.array([0.0, 0.0, 1.0])
        if float(np.asarray(inside, float) @ view) < -.12: return        # the concave side faces away (the back of a knee seen from the front): the folds there are behind the limb, and drawing them through the pinched rings reads as circles
        n = self.fold_count(ang, f"{tube}.{j_name}")
        band = next((b for b in tmpl()["fold_v"]["bands"] if b["theta"][0] <= ang <= b["theta"][1]), tmpl()["fold_v"]["bands"][-1])
        open_deg = float(np.mean(band["open_deg"])); arm = float(np.mean(band["arm"]))
        L = self.length(t)
        fold_ids = []
        for k in range(n):
            r = self.rng(tube, j_name, "v", k); arm_u = arm * float(r.uniform(.85, 1.15)) / L
            half_th = open_deg * (1.1 - .1 * k) * float(r.uniform(.85, 1.15))                  # how far the arm travels around the tube (estimated from open_deg)
            if ang < 120: half_th = min(half_th, 24.0); arm_u *= 1.2       # at a sharp bend the rings bunch on the concave side: arms that travelled around the tube there curled into circles; keep the V along the limb (estimated)
            du = (k - (n - 1) / 2.0) * .028 * (2.0 / max(.8, L)) + float(r.uniform(-.004, .004))
            uu = u_e + du; apex = [th_in + float(r.uniform(-4, 4)), uu]
            a = np.linspace(1, 0, 6)
            arm_a = np.c_[apex[0] + half_th * a, uu - arm_u * a]
            arm_b = np.c_[apex[0] - half_th * a[::-1], uu + arm_u * a[::-1]]
            spine = np.r_[arm_a, arm_b]
            f = self.add("half_lock", "large", tube, spine, .05, cl["pipe_depth"] * .7, cause={"type": "compression", "by": j_name, "angle": ang, "inner_theta": th_in}, support=[{"kind": "peak", "uv": [th_in, u_e], "name": j_name}], sign=-1, env="mid")
            if f: f["concave"] = [th_in, u_e]; fold_ids.append(f["id"])
        if ang < 100 and cl["small_n"] >= .5:                                       # below 100 deg the sleeve stacks small rings on the concave side (DATA/costumes compress_rings p64; leather: stacked creases NOTES A3)
            for k in range(2):
                uu = u_e + (.05 + .035 * k) * (1 if k % 2 else -1) * (2.0 / max(.8, L))
                r = self.rng(tube, j_name, "zig", k); ths = np.linspace(th_in - 35, th_in + 35, 8)
                self.add("zigzag", "small", tube, np.c_[ths, uu + np.sin(np.linspace(0, 3 * math.pi, 8)) * .006], .03, cl["pipe_depth"] * .3, cause={"type": "compression", "by": j_name, "angle": ang}, support=[{"kind": "peak", "uv": [th_in, u_e], "name": j_name}], sign=-1, env="mid")

    def sleeve(self, s):
        tube = f"sleeve_{s}"; t = self.tubes[tube]; body = self.body; j3 = body.j3; cl = self.cl
        ang, inside = self._bend(s, f"sh_{s}", f"el_{s}", f"wr_{s}")
        self.joint_folds(tube, f"el_{s}", ang, inside)
        i_e = self.ring_near(t, j3[f"el_{s}"]); u_e = float(t.us[i_e]); u_a = float(t.us[self.ring_near(t, j3[f"sh_{s}"])]) + .06
        u_end = float(max(p["region"].bounds[3] for p in self.M.panels[tube]))
        # pull lines: armpit -> elbow and wrist -> elbow, 12.8 +- 6.3 deg off the limb axis, stopping before the joint (DATA/costumes pull pairs, n=4, n=2)
        if ang < 165 and u_end > u_e:
            th = self.theta_toward(t, i_e, inside) if inside is not None else 0.0
            for a, (u0, u1, by) in enumerate(((u_a, u_e - .02, f"armpit->el_{s}"), (min(u_end - .02, u_e + .28), u_e + .02, f"wr_{s}->el_{s}"))):
                if u1 <= u0 + .01 and a == 0: continue
                r = self.rng(tube, "pull", a); offset = math.radians(float(np.clip(r.normal(12.8, 6.3), 5, 30))) * (1 if a else -1)
                us = np.linspace(u0, u1, 8); hu = abs(u1 - u0) * self.length(t); dth = math.degrees(hu * math.tan(offset) / max(.2, self.r_at(t, u0)))
                self.add("pull", "medium", tube, np.c_[th + 18 * (1 if a else -1) + np.linspace(0, 1, 8) * dth, us], .03, cl["pipe_depth"] * .22, cause={"type": "tension", "by": by, "angle_off_axis": abs(math.degrees(offset))}, support=[{"kind": "peak", "uv": [th, u1], "name": f"el_{s}"}, {"kind": "seam", "uv": [th, u0], "name": by.split("->")[0]}], sign=-1, env="mid")
        # a raised loose sleeve sags from its two supports (diaper)
        e = float(body.rig.get("girdle", {}).get(s, 0.0))
        if e > .4 and self.g["_fit"].get("limb_flare", 0) >= .03:
            th_b = self.theta_toward(t, i_e, np.array([0.0, -1.0, 0.0])); tt = np.linspace(-1, 1, 9)
            self.add("diaper", "medium", tube, np.c_[th_b + tt * 30, (u_a + u_e) / 2 + (1 - tt ** 2) * .03], .05, cl["pipe_depth"] * .4, cause={"type": "support", "by": f"armpit_{s}+el_{s}"}, support=[{"kind": "peak", "uv": [th_b, u_a], "name": f"sh_{s}"}, {"kind": "peak", "uv": [th_b, u_e], "name": f"el_{s}"}], sign=-1, env="mid")

    def leg(self, s):
        tube = f"leg_{s}"; t = self.tubes[tube]; cl = self.cl; j3 = self.body.j3
        ang, inside = self._bend(s, f"hip_{s}", f"kn_{s}", f"an_{s}")
        self.joint_folds(tube, f"kn_{s}", ang, inside)
        i_k = self.ring_near(t, j3[f"kn_{s}"]); u_k = float(t.us[i_k]); th_f = self.theta_toward(t, i_k, self.body.frames["pelvis"][:, 2])
        # crotch -> knee pull (DATA/costumes pull pairs, n=4), stopping at the knee peak
        for a in range(2):
            r = self.rng(tube, "crotch", a); off = math.radians(float(np.clip(r.normal(12.8, 6.3), 5, 30))) * (1 if a else -1)
            us = np.linspace(.08, u_k - .02, 10); hu = (us[-1] - us[0]) * self.length(t); dth = math.degrees(hu * math.tan(off) / max(.2, self.r_at(t, u_k)))
            self.add("pull", "medium", tube, np.c_[th_f + (a - .5) * 22 + np.linspace(0, 1, 10) * dth, us], .04, cl["pipe_depth"] * .22, cause={"type": "tension", "by": f"crotch->kn_{s}", "peak": [th_f, u_k], "angle_off_axis": abs(math.degrees(off))}, support=[{"kind": "peak", "uv": [th_f, u_k], "name": f"kn_{s}"}, {"kind": "seam", "uv": [th_f, .08], "name": "crotch"}], sign=-1, env="mid")
        # hip crease when the thigh lifts (DATA/costumes hip, groin zones)
        ang_h, ins_h = self._bend(s, "pelvis", f"hip_{s}", f"kn_{s}") if "pelvis" in j3 else (180, None)
        if ang_h < 150 and ins_h is not None:
            th = self.theta_toward(t, self.ring_near(t, j3[f"hip_{s}"]), ins_h)
            for k in range(min(3, 1 + int((150 - ang_h) / 30))):
                r = self.rng(tube, "groin", k); ths = np.linspace(th - 40, th + 40, 8); u = .06 + .05 * k
                self.add("zigzag", "medium", tube, np.c_[ths, u + np.sin(np.linspace(0, 2 * math.pi, 8)) * .012 * float(r.uniform(.7, 1.3))], .04, cl["pipe_depth"] * .35, cause={"type": "compression", "by": f"hip_{s}", "angle": ang_h}, support=[{"kind": "peak", "uv": [th, u], "name": f"hip_{s}"}], sign=-1, env="mid")
        # a long trouser hem resting on the instep piles up (DATA/costumes ankle zone, front; pile)
        tr = self.g.get("trousers") or {}
        if tr.get("hem", "ankle") == "ankle":
            for k in range(2):
                r = self.rng(tube, "pile", k); u = .9 - .05 * k; ths = np.linspace(th_f - 60, th_f + 60, 10)
                self.add("inert", "small", tube, np.c_[ths, u + np.sin(np.linspace(0, 4 * math.pi, 10)) * .008], .03, cl["pipe_depth"] * .25, cause={"type": "contact", "by": f"instep_{s}"}, support=[{"kind": "contact", "uv": [th_f, .985], "name": f"foot_{s}"}], sign=-1, env="mid")


# ===================================================================== edits and selection
def apply_edits(plan):
    """edits name a fold by id, or a family (optionally on one tube). Edits are applied after planning and before heights, so the surface and everything drawn from it follow them."""
    sp = plan.sp; F = plan.folds; by_id = {f["id"]: f for f in F}
    for name, adj in (sp.get("families") or {}).items():
        for f in F:
            if f["family"] == name:
                if adj.get("off"): f["off"] = True
                f["depth"] *= float(adj.get("depth", 1.0)); f["width"] *= float(adj.get("width", 1.0))
    for ed in sp.get("edits") or []:
        targets = [by_id[ed["id"]]] if ed.get("id") in by_id else [f for f in F if f["family"] == ed.get("family") and (not ed.get("tube") or f["tube"] == ed["tube"])]
        for f in targets:
            f["edited"] = True
            if ed.get("off"): f["off"] = True
            if "theta" in ed: f["spine"] = [[wrap_th(p[0] + float(ed["theta"])), p[1]] for p in f["spine"]]
            if "u" in ed: f["spine"] = [[p[0], p[1] + float(ed["u"])] for p in f["spine"]]
            f["depth"] *= float(ed.get("depth", 1.0)); f["width"] *= float(ed.get("width", 1.0))
    for a in sp.get("add") or []:
        fam = a.get("family", "pipe")
        fl = plan.add(fam, a.get("rank", "medium"), a["tube"], a["spine"], a.get("width", .08), a.get("depth", .05), cause=a.get("cause"), support=a.get("support"), sign=a.get("sign", 1), valley=a.get("valley"), env=a.get("env", "mid"))
        if fl: fl["added"] = True


def keep(plan, f):
    """style simplification: which folds survive. A fold's survival depends only on its own id, so density changes nest: lowering density removes folds, it never re-rolls the others"""
    st = plan.style
    if f.get("off") or f["rank"] not in st["ranks"]: return False
    prio = (zlib.crc32((plan.seed + f["id"]).encode()) & 0xffff) / 65535.0
    d = float(st["density"])
    return f["rank"] == "large" and d > .15 or prio < d


# ===================================================================== heights on the grid, the hem bow, the tube refresh
def _xy_metric(t):
    """hu coordinates on the tube: X = theta in hu at each ring's mean radius, Y = arclength along the centres"""
    r = np.linalg.norm(t.P[:, :-1] - t.centres[:, None], axis=2).mean(axis=1); r = np.maximum(r, .05)
    y = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(t.centres, axis=0), axis=1))]
    return r * math.pi / 180.0, y


def _env(env, t):
    if env == "grow": return smooth(t * 2.5)
    if env == "start": return np.clip(1.0 - t, 0, 1)
    if env == "mid": return np.sin(np.clip(t, 0, 1) * math.pi) ** .75
    return smooth(t / .3) * (1 - .25 * np.clip((t - .8) * 5, 0, 1))   # hang: rises from the support, stays open to the hem


def height(t, folds):
    """the height field of folds on tube t (hu along the ring radius); folds keep to the grid, so a fold edit moves the surface and everything built on it"""
    H = np.zeros((t.n, t.m1)); deg, Y = _xy_metric(t)
    th = t.ths; us = t.us
    for f in folds:
        d0 = RANK_DEPTH[f["rank"]] * f["depth"] * f["sign"]
        if d0 == 0: continue
        sp = np.asarray(f["spine"], float)
        u = np.clip(sp[:, 1], 0, 1); ths = sp[:, 0]
        yy = np.interp(u, us, Y); dg = np.interp(u, us, deg)
        pts = np.c_[ths * dg, yy]                   # hu coordinates
        seg = np.diff(pts, axis=0); slen = np.hypot(*seg.T); slen[slen < 1e-9] = 1e-9; cum = np.r_[0.0, np.cumsum(slen)]; total = cum[-1]
        w = max(float(f["width"]), .03)
        ymin, ymax = yy.min() - w * 1.5, yy.max() + w * 1.5
        i_lo = int(np.searchsorted(Y, ymin)); i_hi = int(np.searchsorted(Y, ymax)) + 1
        for i in range(max(0, i_lo), min(t.n, i_hi)):
            xg = th * deg[i]; yg = np.full_like(xg, Y[i])
            for wrap in (-360.0, 0.0, 360.0):
                dx = (xg + wrap * deg[i])[None] - pts[:-1, 0][:, None]; dy = yg[None] - pts[:-1, 1][:, None]
                s = np.clip((dx * seg[:, 0][:, None] + dy * seg[:, 1][:, None]) / (slen[:, None] ** 2), 0, 1)
                ex = dx - s * seg[:, 0][:, None]; ey = dy - s * seg[:, 1][:, None]
                dist2 = ex * ex + ey * ey; km = np.argmin(dist2, axis=0); idx = np.arange(xg.size)
                d = np.sqrt(dist2[km, idx]); tt = (cum[km] + s[km, idx] * slen[km]) / max(1e-9, total)
                cross = np.where(d < w, np.cos(.5 * math.pi * d / w) ** 2, 0.0)
                H[i] += d0 * _env(f["env"], tt) * cross
    return H


def eye_pitch(body, y, sp):
    """the pitch at which a drawing sees a form at height y (estimated viewer, templates/folds.json drapery_hem_bow); hems follow ellipses (TEMPLATES fold engine step 5)"""
    t = tmpl()["drapery_hem_bow"]; eye = float(body.j3["neck"][1]) - float(t["eye_below_neck_hu"])
    cam = abs(float(body.rig.get("camera", {}).get("pitch", 0.0)))
    k = float(sp.get("bow", 1.0)) * max(0.0, 1.0 - cam / 20.0)   # a tilted camera already sees the ellipses; bow only what the rig's flat view hides
    return np.clip(np.degrees(np.arctan((eye - y) / float(t["distance_hu"]))) * k, -float(t["max_pitch_deg"]), float(t["max_pitch_deg"]))


def bow_grid(t, body, sp):
    """shear the grid so rings below the eye show their near side lower and rings above it higher: a hem seen from a flat camera still reads as an ellipse.
    It shifts each point by its depth in front of the tube's own axis, so the centre plane and the silhouette do not move."""
    import figure as FG
    R = FG._Rx(body.rig["camera"]["pitch"]); P = np.einsum("ij,nmj->nmi", R, t.P); C = np.einsum("ij,nj->ni", R, t.centres)
    dz = P[..., 2] - C[:, None, 2]
    p = eye_pitch(body, t.P[..., 1], sp)
    out = t.P.copy(); out[..., 1] -= np.tan(np.radians(p)) * dz
    return out


def refresh(t):
    """the projected grid and facing from the displaced surface; normals from a lightly smoothed copy, so garment shade follows the mass of the folds rather than single grid cells (small islands read as dots on the cloth)"""
    t.xy, t.z = t.body.project(t.P); t._facing()
    import garment as G
    P = t.P; Ps = P.copy()
    for ax in range(3):
        a = P[:, :-1, ax]; a = G._gauss1(G._gauss1(a, 1.4, 1, wrap=True), .9, 0); Ps[:, :-1, ax] = a; Ps[:, -1, ax] = a[:, 0]
    t.P = Ps; t._normals(); t.P = P


def apply(M):
    """the fold hook: planned folds become a height field on the tubes, hems get their bow, and M.folds gets the {tube, kind, uv} lines the garment handler draws."""
    M.gathers = []
    plan = Plan(M).build(); apply_edits(plan)
    active = [f for f in plan.folds if keep(plan, f)]
    plan.active = active
    for t in M.tubes:
        fs = [f for f in active if f["tube"] == t.name]
        H = height(t, fs); t.H = H
        v = t.P - t.centres[:, None]; ln = np.linalg.norm(v, axis=2, keepdims=True); ln[ln < 1e-6] = 1.0
        t.P = t.P + v / ln * H[..., None]
        # a ridge at the hem hangs lower (omega loops: [C] p86, NOTES A2), a groove rides up
        t.P[..., 1] -= np.clip(H, -.06, .08) * smooth((t.us[:, None] - .85) / .15) * .9
        t.P = bow_grid(t, M.body, plan.sp)
        refresh(t)
    if plan.seated and "skirt" in {t.name for t in M.tubes}:
        _hide_seated_rear(M)
    M.folds = []
    for f in active:
        if f["rank"] == "small": continue          # small folds are drawn by the drapery op only
        uv = f.get("valley") or f["spine"]
        M.folds.append({"tube": f["tube"], "kind": f["family"], "uv": uv, "id": f["id"], "rank": f["rank"]})
    for f in plan.folds:
        f["sig"] = sig_of(M, f)
    M.drape = plan
    fams = {}
    for f in active: fams.setdefault(f["family"], {"large": 0, "medium": 0, "small": 0})[f["rank"]] += 1
    M.report["drape"] = {"folds": len(active), "planned": len(plan.folds), "families": fams, "style": plan.sp["style"], "density": plan.style["density"], "seated": plan.seated, "cloth": plan.cl["name"]}
    return plan


def _hide_seated_rear(M):
    """a seated skirt's rear wall (behind the lap) and its collapsed hem must not paint over the lap: only the front half of the hem ring is an edge, and rear cells inside the front half's own screen region are not visible cloth."""
    import garment as G
    t = next(q for q in M.tubes if q.name == "skirt")
    e = M.edges.get("hem")
    if e is not None:
        uv = np.asarray(e["uv"], float); keep_ = (uv[:, 0] >= 5) & (uv[:, 0] <= 175)
        if keep_.sum() >= 2: e["uv"] = uv[keep_].tolist()
    front_half = t.front & (np.broadcast_to(t.ths[:-1][None], t.front.shape) >= 0) & (np.broadcast_to(t.ths[:-1][None], t.front.shape) <= 180)
    reg = G.rect(0.0, 180.0, 0.0, 1.0)
    pg = t.poly(reg, front_half)
    if pg is None: return
    pg = pg.buffer(-1.5)
    rear = ~front_half; centers = (t.xy[:-1, :-1] + t.xy[1:, 1:]) / 2
    import shapely
    pts = shapely.points(centers[..., 0].ravel(), centers[..., 1].ravel())
    inside = shapely.contains(pg, pts).reshape(centers.shape[:2])
    t.front = t.front & ~(rear & inside)


def sig_of(M, f):
    """what this fold's geometry depends on: its own numbers and the rings of the tube under it (not anything else in the pose, so a far joint cannot change it)"""
    t = next(q for q in M.tubes if q.name == f["tube"])
    sp = np.asarray(f["spine"], float); i0 = int(np.searchsorted(t.us, sp[:, 1].min())); i1 = min(t.n, int(np.searchsorted(t.us, sp[:, 1].max())) + 2)
    P = np.round(t.P[max(0, i0 - 1):i1] * 1000).astype(np.int32)
    key = json.dumps({k: f[k] for k in ("family", "rank", "tube", "spine", "width", "depth", "sign", "env", "off") if k in f}, sort_keys=True).encode() + P.tobytes()
    return zlib.crc32(key) & 0xffffffff


def diff_plans(a, b):
    """fold ids whose sig or presence differ between two plan fold lists: what a pose or fit edit recomputed"""
    sa = {f["id"]: f.get("sig") for f in a}; sb = {f["id"]: f.get("sig") for f in b}
    return sorted(i for i in set(sa) | set(sb) if sa.get(i) != sb.get(i))


def ribbon_uv(t, spine, half, offset=0.0, env=None, ng=None):
    """a polygon in (theta, u): spine offset sideways by `offset` hu, half-width `half` hu, tapered by env(t in 0..1). The offset direction is the left normal of the spine in the tube's hu metric."""
    sp = np.asarray(spine, float); m = len(sp)
    deg, Y = _xy_metric(t); dg = np.interp(sp[:, 1], t.us, deg); ly = float(Y[-1]) or 1.0
    P = np.c_[sp[:, 0] * dg, sp[:, 1] * ly]
    tg = np.gradient(P, axis=0); n = np.c_[-tg[:, 1], tg[:, 0]]; ln = np.hypot(*n.T); ln[ln < 1e-9] = 1.0; n = n / ln[:, None]
    tt = np.linspace(0, 1, m); e = env(tt) if env is not None else np.sin(tt * math.pi) ** .6
    c = P + n * offset
    a = c + n * (half * e)[:, None]; b = c - n * (half * e)[:, None]
    A = np.c_[a[:, 0] / dg, a[:, 1] / ly]; B = np.c_[b[:, 0] / dg, b[:, 1] / ly]
    return np.r_[A, B[::-1]]
