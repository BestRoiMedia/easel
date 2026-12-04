"""colourmgmt: colour design and management (spec section 28). Our own code; every number cites a source or says `estimated`.

  palette_set / palette_edit   named, linked palettes with material and role tables; edits keep material distinctions
  gradient_fill                a vector gradient paint on one item: no palette registration, palette refs at the stops stay live under `update`
  illumination                 surface colour and light kept on separate layers: relight without repainting the surfaces
  colour_space / light_layer   working and output profiles and linear-light layers (only at engine_level >= 2; older documents never change)
  studies()                    alternate colour studies of one drawing from the book palettes, values held so grouping survives the hue swap
  export_check()               gamut and profile checks before export

Research: DATA/master_color/{harmony,rules,emotion_palettes,world_palettes,skin}.json (Anime & Manga Digital Coloring Guide), DATA/color_theory/*.json
(Art Rocket article), DATA/manga_big/color.json, DATA/speed/rules.json. Replay never reads a design layer: art-direction seeds are inlined into the op."""
import colorsys, io, json, math, os, struct, tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageCms
from core import BadOp, Doc, pen, raw_items
import render as R
import harmony as HM
import colorbook as CB

# ===================================================================== numbers
MATERIAL_DE = 12.0          # estimated: two materials closer than this (CIE76, base tones) read as one surface at drawing distance
LIEBMANN_DL = 4.0           # estimated: L* gap below which two touching hues flicker (master_color/rules.json `liebmann` p122 gives the rule, no number)
TEMP_MIN_DOMINANCE = 0.15   # estimated floor. master_color/rules.json `character_background_separate` (p92): main about 70, contrast about 30, i.e. dominance 0.40
ACCENT_MAX_SHARE = 0.20     # master_color/harmony.json role_proportions p100: "characters can carry up to about 20% accent"
BASE_MIN_SHARE = 0.40       # estimated slack under the book's smallest base share (50%, role_proportions p100)
SAT_MARGIN = 0.02           # estimated: OKLCh chroma margin before one role counts as louder than another
GAMUT_DE = 8.0              # estimated: sRGB -> CMYK -> sRGB round trip further than this (CIE76) is outside the press gamut
VALUE_BANDS = (35.0, 70.0)  # estimated L* cuts for three value groups. DATA/speed/rules.json: "reduce everything first to three tones"
KEY_FOLLOW, KEY_MAX = 0.6, 0.14   # estimated: how far a study's overall key follows its book palette (OKLCh L)
VALUE_CORR_MIN = 0.90       # estimated: below this L* correlation a study has stopped being the same value design
ROLE_NAMES = ("main", "subordinate", "accent", "background")
# master_color/harmony.json distribution_order: base first, accent next, subordinate last. Ranks for assigning book colours by area.
ROLE_ORDER = {"main": 0, "background": 1, "subordinate": 2, "accent": 3}
SHADOW_TONES = {"shadow", "deep", "deep2", "deep3"}
LIGHT_TONES = {"light", "highlight", "rim"}
LOCAL_TONES = {"base", "half_light"}


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


# ===================================================================== colour math
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])   # Ottosson's OKLab
_M1I, _M2I = np.linalg.inv(_M1), np.linalg.inv(_M2)
_SRGB_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_P3_XYZ = np.array([[0.4865709, 0.2656677, 0.1982173], [0.2289746, 0.6917385, 0.0792869], [0.0, 0.0451134, 1.0439444]])       # Display P3 / D65
_P3_TO_SRGB = np.linalg.inv(_SRGB_XYZ) @ _P3_XYZ
_SRGB_TO_P3 = np.linalg.inv(_P3_TO_SRGB)


def srgb2lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def lin2srgb(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)


def lin_to_oklab(lin):
    lms = np.cbrt(np.asarray(lin, float) @ _M1.T)
    return lms @ _M2.T


def oklab_to_lin(lab): return (np.asarray(lab, float) @ _M2I.T) ** 3 @ _M1I.T


def _rgb_of(hexc): return np.array(pen._hex(hexc), float)


def oklch(hexc):
    """hex -> (L 0..1, C, h degrees)"""
    L, a, b = lin_to_oklab(srgb2lin(_rgb_of(hexc)))
    return float(L), float(math.hypot(a, b)), float(math.degrees(math.atan2(b, a)) % 360.0)


def _in_gamut(rgb, eps=1e-4): return bool(np.all(rgb >= -eps) and np.all(rgb <= 1 + eps))


def from_oklch(L, C, h):
    """-> (hex, in_gamut). Out of sRGB: chroma is reduced at constant L and hue."""
    L = max(0.0, min(1.0, L)); C = max(0.0, C); h = math.radians(h)
    def lin(c): return oklab_to_lin(np.array([L, c * math.cos(h), c * math.sin(h)]))
    if _in_gamut(lin(C)): return pen.to_hex(np.clip(lin2srgb(lin(C)), 0, 1)), True
    lo, hi = 0.0, C
    for _ in range(24):
        mid = (lo + hi) / 2
        if _in_gamut(lin(mid)): lo = mid
        else: hi = mid
    return pen.to_hex(np.clip(lin2srgb(lin(lo)), 0, 1)), False


def parse_colour(spec):
    """'#hex' | {"p3": [r,g,b]} (Display P3, encoded) | {"oklch": [L, C, h]} -> (hex, in_gamut, note)"""
    if isinstance(spec, str): return pen.to_hex(pen._hex(spec)), True, None
    if isinstance(spec, dict) and "p3" in spec:
        lin = _P3_TO_SRGB @ srgb2lin(np.array(spec["p3"], float))
        L, a, b = lin_to_oklab(lin)
        h, ok = from_oklch(float(L), float(math.hypot(a, b)), math.degrees(math.atan2(b, a)))
        return h, ok, None if ok else f"Display P3 {spec['p3']} is outside sRGB; chroma reduced at constant lightness to {h}"
    if isinstance(spec, dict) and "oklch" in spec:
        h, ok = from_oklch(*spec["oklch"])
        return h, ok, None if ok else f"OKLCh {spec['oklch']} is outside sRGB; chroma reduced at constant lightness to {h}"
    raise BadOp(f"bad colour {spec!r}", "use '#rrggbb', {\"p3\": [r,g,b]} or {\"oklch\": [L,C,h]}")


def lab_de(a, b):
    a, b = pen.lab(_rgb_of(a)[None]), pen.lab(_rgb_of(b)[None])
    return float(np.linalg.norm(a - b))


def L_star(hexc): return float(pen.lab(_rgb_of(hexc)[None])[0, 0])


# ===================================================================== linked palettes
def model(st):
    m = getattr(st, "colour_model", None)
    if m is None:
        m = {"sets": {}, "entries": {}, "space": {"working": "srgb", "output": "srgb"}, "notes": []}
        st.colour_model = m
    return m


def book_pool(book):
    """colorbook lookup -> (base colours, accent colours). `case` is 1-based as in colorbook.lookup. Numbers: DATA/master_color/{emotion,world}_palettes.json"""
    kind = book.get("kind", "emotion"); name = book.get("name")
    if kind == "world":
        r, code = CB.lookup("world", name)
        if code: raise BadOp(f"no world palette '{name}'", "see colorbook.lookup('world')")
        cols = list(r["colors"]); return cols, []
    if kind == "emotion":
        r, code = CB.lookup("emotion", name, case=book.get("case", 1))
        if code: raise BadOp(f"no emotion '{name}' case {book.get('case', 1)}", "see colorbook.lookup('emotion')")
        return list(r["case"]["base"]), list(r["case"]["accent"])
    if kind == "manga_big":     # DATA/manga_big/color.json palette table p49 (measured)
        cols = {"spring": ["#7fcbb1", "#9dd0a7", "#fdd1a4", "#fabbbc", "#e5738c"], "fall": ["#5a1953", "#8d1d2d", "#f04c30", "#f68634", "#e9ae38"], "pastel": ["#f5a3a9", "#c29ece", "#b5e3fa", "#faf18a", "#d6e8b9"],
                "summer": ["#e9d650", "#f89458", "#57a7dc", "#8bd3df", "#f89899"], "winter": ["#365598", "#77558a", "#250e52", "#25aece", "#bbd0d5"]}.get(name)
        if cols is None: raise BadOp(f"no manga_big palette '{name}'", "spring, fall, pastel, summer, winter")
        return list(cols), []
    raise BadOp(f"unknown book kind '{kind}'", "world, emotion or manga_big")


def seed_pool(seed):
    """an artdirection palette seed (see artdirection.palette_seed) -> (base, accent), inlined into the op so replay never reads art direction"""
    if "colors" in seed: return list(seed["colors"]), []
    base = [c["hex"] if isinstance(c, dict) else c for c in seed.get("base", [])]
    acc = [c["hex"] if isinstance(c, dict) else c for c in seed.get("accent", [])]
    if not base: raise BadOp("palette seed has no colours", "use a seed from artdirection.palette_seed")
    return base, acc


def _entry_ramp(hexc, light, kind):
    return HM.ramp_tones(hexc, light) if kind == "scheme" else dict(pen.ramp(hexc))


def _derive(parent_hex, e):
    """a linked entry: colour from its parent with OKLCh offsets ("hue" degrees, "sat" and "value" as factors)"""
    L, C, h = oklch(parent_hex)
    return from_oklch(L * float(e.get("value", 1.0)), C * float(e.get("sat", 1.0)), h + float(e.get("hue", 0.0)))[0]


def compile_palette_set(st, op):
    """-> ({name: palette spec}, {name: model entry}, problems). Pure: reads only the op and the palette entries it links to."""
    colors = {k: (dict(v) if isinstance(v, dict) else {"local": v}) for k, v in (op.get("colors") or {}).items()}
    for k, v in colors.items():         # {"p3": [...], "material": ...} is shorthand for {"local": {"p3": [...]}, ...}
        for sp in ("p3", "oklch"):
            if sp in v and "local" not in v: v["local"] = {sp: v.pop(sp)}
    setname = op.get("name", "main"); light = op.get("light", "warm"); ramp_kind = op.get("ramp", "scheme")
    if light not in ("warm", "cool"): raise BadOp("palette_set light must be warm or cool", "warm = warm lights, cool shadows")
    if ramp_kind not in ("scheme", "pen"): raise BadOp("palette_set ramp must be scheme or pen", "scheme = the article's 7 tones with hue shift")
    probs = []
    if op.get("scheme"):                # harmony.build_scheme: main + partners
        s = op["scheme"]; nm = s.get("name") or setname
        cols, info = HM.build_scheme(nm, s["base"], s.get("type", "analogous"), s.get("light", light), s.get("stops"), s.get("hue_step"), s.get("partner_sat"), s.get("loud", "main"), s.get("value"))
        for k, ramp in cols.items():
            d = {"tones": ramp, "role": "main" if k == nm else "subordinate", "material": s.get("material")}
            colors[k] = {**d, **colors.get(k, {})}
    pool = None
    if op.get("book"): pool = book_pool(op["book"])
    elif op.get("seed"): pool = seed_pool(op["seed"])
    if pool is not None:
        names = op.get("names") or [k for k in colors]
        base, acc = pool
        if not names: raise BadOp("palette_set book/seed needs names", "\"names\": [\"coat\", \"trim\", \"gem\"], one palette name per colour, large areas first")
        roles = op.get("roles") or {}
        if len(names) > len(base) + len(acc): raise BadOp(f"book palette has {len(base) + len(acc)} colours for {len(names)} names", "give fewer names or combine two sources")
        for i, n in enumerate(names):
            e = colors.setdefault(n, {})
            if "local" not in e and "of" not in e and "tones" not in e:
                e["local"] = base[i] if i < len(base) else acc[i - len(base)]
            e.setdefault("role", roles.get(n, "main" if i == 0 else ("accent" if i >= len(base) else "subordinate")))
    out = {}; entries = {}; resolved = {}
    def resolve(name, stack=()):
        if name in resolved: return resolved[name]
        if name in stack: raise BadOp(f"palette_set: link cycle at '{name}'", "an entry may not derive from itself")
        e = colors.get(name)
        if e is None:
            if name in st.palette:          # linked to an existing palette colour
                v = st.palette[name]; resolved[name] = pen.to_hex(pen._hex(v["base"] if isinstance(v, dict) else v)); return resolved[name]
            raise BadOp(f"palette_set: no colour '{name}' to link to", f"known: {', '.join(colors)}")
        if "tones" in e: h = e["tones"]["base"]
        elif "of" in e: h = _derive(resolve(e["of"], stack + (name,)), e)
        elif "local" in e:
            h, ok, note = parse_colour(e["local"])
            if not ok: probs.append(P("COLOUR_OUT_OF_GAMUT", name, note, "use an in-gamut colour, or keep the mapped value if the softer colour is acceptable"))
        else: raise BadOp(f"palette_set: entry '{name}' needs local, of, or tones", '{"local": "#35679c"} or {"of": "coat", "hue": 30}')
        resolved[name] = h; return h
    for name, e in colors.items():
        h = resolve(name)
        role = e.get("role", "main")
        if role not in ROLE_NAMES: raise BadOp(f"palette_set: entry '{name}' role '{role}'", f"one of {', '.join(ROLE_NAMES)}")
        tones = dict(e["tones"]) if "tones" in e else _entry_ramp(h, e.get("light", light), e.get("ramp", ramp_kind))
        for t in ("shadow", "light", "highlight", "deep", "half_light"):    # hand-picked tones keep their relationship to the local colour
            if t in e: tones[t] = parse_colour(e[t])[0]
        tones["base"] = h
        acc = e.get("accent")
        if acc:
            if acc == "complement":
                L, C, h2 = oklch(h); tones["accent"] = from_oklch(L, max(C, 0.12), h2 + 180)[0]    # master_color/harmony.json complementary: 11-13 PCCS steps of 24
            elif isinstance(acc, str) and acc.startswith("#"): tones["accent"] = acc
            else: tones["accent"] = resolve(acc)
        out[name] = tones
        entries[name] = {"set": setname, "role": role, "material": e.get("material"), "of": e.get("of"), "accent": e.get("accent"), "group": e.get("group")}
    return out, entries, probs


def _name_lookup(st):
    """hex -> names of palette entries that own it"""
    out = {}
    for name, ramp in st.pal.c.items():
        for t, hx in ramp.items(): out.setdefault(hx, set()).add(name)
    return out


def _item_palette_name(it):
    c = it.get("color")
    if isinstance(c, str) and not c.startswith(("#", "light:")): return c.partition(".")[0]
    return None


def _item_tone(it):
    c = it.get("color")
    if isinstance(c, str) and not c.startswith(("#", "light:")): return c.partition(".")[2] or "base"
    return None


def apply_palette(st, new, entries):
    """install palette entries and recolour existing vector pieces by IDENTITY (the item's named colour), never by bare hex, so a colour two entries
    happen to share does not cross-link them. An item with no name is recoloured only when its hex has one owner."""
    owners = _name_lookup(st); old = {n: dict(r) for n, r in st.pal.c.items()}
    st.palette = dict(st.palette, **new); st.palette.setdefault("ink", pen.DEFAULT_INK)
    M = model(st); M["entries"].update(entries)
    n = shared = 0; changed = set(new)
    for L in st.layers:
        touched = False
        for it in raw_items(L):
            pieces = []; dirty = False
            named = _item_palette_name(it)
            for g, c, o in it["pieces"]:
                nm = named if named in changed else None
                nc = c
                if nm and nm in old:
                    tone = next((t for t, hx in old[nm].items() if hx == c), None)
                    if tone is not None: nc = new[nm].get(tone, c)
                elif c in owners and owners[c] & changed:
                    if len(owners[c]) == 1:
                        nm = next(iter(owners[c])); tone = next((t for t, hx in old[nm].items() if hx == c), None)
                        if tone is not None: nc = new[nm].get(tone, c)
                    else: shared += 1
                if nc != c: dirty = True
                pieces.append((g, nc, o))
            if dirty: it["pieces"] = pieces; touched = True; n += 1
        if touched: L.touch()
    st.op_info["recoloured_items"] = n
    if shared: st.problem("COLOUR_HEX_SHARED", "palette", f"{shared} pieces use a colour owned by more than one palette name and have no named colour; left as they were", "draw with named palette refs so the edit knows which entry they belong to", "WARN")


def rasters_with_paint(st):
    return [L.name for L in st.layers if L.kind == "raster" and L.px is not None and bool((L.px[..., 3] > 0.01).any())]


def edit_entries(st, op):
    """palette_edit: new ramps and the guard that keeps materials apart. -> ({name: tones}, info)"""
    want = op.get("names")
    mat = op.get("material")
    protect = set(op.get("protect", ["skin"]))
    M = model(st)
    def mat_of(n): return M["entries"].get(n, {}).get("material") or infer_material(n)
    if want is None:
        want = [n for n in st.palette if n != "ink" and (mat is None or mat_of(n) == mat)]
        if mat is None or mat not in protect: want = [n for n in want if mat_of(n) not in protect]
    miss = [n for n in want if n not in st.pal.c]
    if miss: raise BadOp(f"palette_edit: no colour {miss[0]!r}", f"palette: {', '.join(st.pal.c)}")
    dh, ks, kv = float(op.get("hue", 0)), float(op.get("sat", 1)), float(op.get("value", 1))
    guard = bool(op.get("keep_materials", True))
    def recolour(hx, s):
        L, C, h = oklch(hx); return from_oklch(L * (1 + (kv - 1) * s), C * (1 + (ks - 1) * s), h + dh * s)[0]
    orig = {n: dict(st.pal.c[n]) for n in st.pal.c}
    newr = {}; nudged = []; failed = []
    others = [n for n in orig if n != "ink"]
    for n in want:
        for s in ((1.0, 0.75, 0.5, 0.25, 0.0) if guard else (1.0,)):
            trial = {t: recolour(hx, s) for t, hx in orig[n].items()}
            collide = None
            if guard:
                for o in others:
                    if o == n or mat_of(o) is None or mat_of(n) is None or mat_of(o) == mat_of(n): continue
                    b0 = newr.get(o, orig[o])["base"]; d0 = lab_de(orig[n]["base"], orig[o]["base"]); d1 = lab_de(trial["base"], b0)
                    if d1 < min(d0, MATERIAL_DE): collide = (o, round(d1, 1)); break
            if collide is None: break
        if collide is not None:
            failed.append({"name": n, "too_close_to": collide[0], "de": collide[1]})
        if s < 1.0: nudged.append({"name": n, "strength": s})
        newr[n] = trial
    return newr, {"changed": list(newr), "nudged": nudged, "conflicts": failed}


def infer_material(name):
    """a palette name that says what it is, for drawings with no material table"""
    n = name.lower()
    for key, words in (("skin", ("skin", "flesh")), ("hair", ("hair",)), ("metal", ("metal", "brass", "iron", "steel", "gold", "silver")), ("eye", ("iris", "eye")),
                       ("cloth", ("cloth", "dress", "shirt", "coat", "fabric", "trousers", "pants", "cloak", "skirt")), ("sky", ("sky",))):
        if any(w in n for w in words): return key
    return None


def edit_update_set(st, op):
    """the `set` value for depend.update on a palette_set or palette op: the same guarded edit as palette_edit, carried through the propagating path so
    raster paint and every dependent re-render. Use: depend.update(doc, {"target": palette_op_id, "set": edit_update_set(st, edit)})"""
    newr, info = edit_entries(st, op)
    return {"colors": {n: {"tones": r, **{k: v for k, v in model(st)["entries"].get(n, {}).items() if v is not None and k in ("role", "material", "group")}} for n, r in newr.items()}}, info


# ===================================================================== gradients
def _interp_keys(keys, t, interp):
    ts = [k[0] for k in keys]
    if t <= ts[0]: return keys[0][1], keys[0][2]
    if t >= ts[-1]: return keys[-1][1], keys[-1][2]
    i = np.searchsorted(ts, t) - 1; u = (t - ts[i]) / max(1e-9, ts[i + 1] - ts[i])
    a, b = keys[i][1], keys[i + 1][1]; alpha = keys[i][2] + (keys[i + 1][2] - keys[i][2]) * u
    if interp == "srgb": return a + (b - a) * u, alpha
    if interp == "linear": return lin2srgb(srgb2lin(a) + (srgb2lin(b) - srgb2lin(a)) * u), alpha
    oa, ob = lin_to_oklab(srgb2lin(a)), lin_to_oklab(srgb2lin(b))        # OKLab midpoints keep hue and do not grey out between complements, as sRGB mixes do
    return np.clip(lin2srgb(oklab_to_lin(oa + (ob - oa) * u)), 0, 1), alpha


def gradient_stops(keys, interp="oklab", steps=None, smooth=False):
    """keys: [(t, rgb 0..1, alpha)] -> dense [[t, hex, alpha]] inside ONE gradient element. These stops are never palette entries."""
    keys = sorted(keys, key=lambda k: k[0])
    if steps is None: steps = 16 if interp != "srgb" else 1
    ts = []
    for (t0, _, _), (t1, _, _) in zip(keys, keys[1:]):
        ts += [t0 + (t1 - t0) * i / steps for i in range(steps)]
    ts.append(keys[-1][0])
    out = []
    for t in ts:
        u = t
        if smooth:         # ease the ramp through the key stops
            i = max(0, np.searchsorted([k[0] for k in keys], t, side="right") - 1); i = min(i, len(keys) - 2)
            v = (t - keys[i][0]) / max(1e-9, keys[i + 1][0] - keys[i][0]); v = v * v * (3 - 2 * v); u = keys[i][0] + v * (keys[i + 1][0] - keys[i][0])
        c, a = _interp_keys(keys, u, interp)
        out.append([round(float(t), 4), pen.to_hex(np.clip(c, 0, 1)), round(float(a), 3)])
    return out


def sky_stops(time="evening", world=None):
    """zenith-to-horizon keys from a book palette: the darkest coolest colour high, the lightest warmest low. Ordering is estimated (landscape.py TIMES uses the same assumption);
    the colours are DATA/master_color/world_palettes.json catalog entries."""
    cols = list(world or CB.lookup("world", {"morning": "early_morning", "dawn": "early_morning", "dusk": "evening", "golden_hour": "evening"}.get(time, time))[0]["colors"])
    # zenith = the darkest cool colour, horizon = the lightest warm one; greys carry no sky hue. The split and the fallback are estimated.
    chroma = [c for c in cols if oklch(c)[1] > 0.03] or cols
    cool = sorted([c for c in chroma if HM.temp(oklch(c)[2]) < 0], key=L_star); warm = sorted([c for c in chroma if HM.temp(oklch(c)[2]) >= 0], key=L_star)
    if time in ("night",):      # a night sky stays cool all the way down (world_palettes night: dark blues and violets; a warm horizon would read as dusk)
        warm = []
    keys = []
    if cool: keys += [cool[0], cool[len(cool) // 2]] if len(cool) > 1 else [cool[0]]
    if warm: keys += [warm[len(warm) // 2], warm[-1]] if len(warm) > 1 else [warm[-1]]
    if len(keys) < 2: keys = sorted(chroma, key=L_star)[:2] if len(chroma) > 1 else keys * 2
    keys = list(dict.fromkeys(keys)); keys = keys if len(keys) > 1 else keys * 2
    return [[round(i / max(1, len(keys) - 1), 3), c] for i, c in enumerate(keys)]


def resolve_gradient(st, g):
    """{"type", ..., "stops": [[t, ref|hex[, alpha]]]} or "sky": time -> paint dict with its dense stops"""
    if not isinstance(g, dict): raise BadOp("gradient_fill needs a gradient object", '{"type": "linear", "angle": 90, "stops": [[0, "dusk.deep"], [1, "dusk.light"]]}')
    g = dict(g)
    if g.get("sky"):
        g["stops"] = sky_stops(g["sky"]); g.setdefault("smooth", True); g.setdefault("angle", 90)
    stops = g.get("stops")
    if not isinstance(stops, list) or len(stops) < 2: raise BadOp("gradient needs at least 2 stops", '"stops": [[0, "sky.deep"], [1, "sky.light"]]')
    keys = []
    for s in stops:
        if not isinstance(s, (list, tuple)) or len(s) < 2 or not 0 <= float(s[0]) <= 1: raise BadOp(f"bad gradient stop {s!r}", "[t 0..1, colour[, alpha]]")
        ref = s[1]
        hx = ref if isinstance(ref, str) and ref.startswith("#") else st.color(ref)      # a named stop is a palette read, so `update` on that palette re-renders it
        keys.append((float(s[0]), np.array(pen._hex(hx), float), float(s[2]) if len(s) > 2 else 1.0))
    interp = g.get("interp", "oklab")
    if interp not in ("oklab", "linear", "srgb"): raise BadOp(f"unknown gradient interp '{interp}'", "oklab (default), linear, srgb")
    dense = gradient_stops(keys, interp, g.get("steps"), bool(g.get("smooth")))
    mid = _interp_keys(sorted(keys, key=lambda k: k[0]), 0.5, interp)[0]
    kind = g.get("type", "linear")
    if kind == "linear":
        if "from" in g or "to" in g:
            if not ("from" in g and "to" in g): raise BadOp("linear gradient: give both from and to, or an angle", '"from": [0, 0], "to": [0, 200]')
            p = {"type": "linear", "units": "user", "from": [float(x) for x in g["from"]], "to": [float(x) for x in g["to"]]}
        else:
            a = math.radians(float(g.get("angle", 90))); ca, sa = math.cos(a), math.sin(a)      # 90 = top to bottom, in the shape's bounding box
            p = {"type": "linear", "units": "bbox", "from": [0.5 - ca / 2, 0.5 - sa / 2], "to": [0.5 + ca / 2, 0.5 + sa / 2]}
    elif kind == "radial":
        if "center" in g: p = {"type": "radial", "units": "user", "center": [float(x) for x in g["center"]], "r": float(g.get("r", 100)), "focal": g.get("focal")}
        else: p = {"type": "radial", "units": "bbox", "center": [0.5, 0.5], "r": float(g.get("r", 0.5)), "focal": g.get("focal")}
    else: raise BadOp(f"unknown gradient type '{kind}'", "linear or radial")
    p.update(stops=dense, keys=len(keys), interp=interp)
    return p, pen.to_hex(np.clip(mid, 0, 1))


def paint_colours(st):
    """the hexes the baked gradient bands use: what a palette-lock lint should allow alongside st.pal.colors() (bands are derived paint, never palette entries)"""
    out = set()
    for L in st.layers:
        if L.kind == "guide": continue
        for it in raw_items(L):
            if it.get("paint"):
                for g, _, o in it["pieces"]:
                    if g is not None and not g.is_empty: out |= {c for _, c, _ in R.paint_bands(it["paint"], g, o)}
    return sorted(out)


# ===================================================================== value and warmth, measured on pixels
def value_map(pm, bg="#ffffff"):
    """premultiplied -> (L* HxW, mask of painted pixels)"""
    rgb = R.flat_rgb(pm, np.array(pen._hex(bg), np.float32))
    return pen.lab(np.asarray(rgb, float))[..., 0], pm[..., 3] > 0.5


def value_groups(pm, bg="#ffffff"):
    """three value groups independent of hue (DATA/speed/rules.json: three tones first). -> shares and a label image 0/1/2"""
    L, m = value_map(pm, bg)
    lab = np.digitize(L, VALUE_BANDS)
    n = max(1, int(m.sum()))
    return {"dark": round(float(((lab == 0) & m).sum() / n), 3), "mid": round(float(((lab == 1) & m).sum() / n), 3), "light": round(float(((lab == 2) & m).sum() / n), 3)}, lab, m


def value_compare(pm_a, pm_b, bg="#ffffff"):
    """how much two pictures agree in value alone: L* correlation, mean L* difference, share of pixels in the same three-tone group"""
    a, ma = value_map(pm_a, bg); b, mb = value_map(pm_b, bg); m = ma & mb
    if m.sum() < 40: return {"corr": 0.0, "mean_dl": 99.0, "same_group": 0.0}
    x, y = a[m], b[m]
    c = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-6 and y.std() > 1e-6 else 1.0
    return {"corr": round(c, 3), "mean_dl": round(float(np.abs(x - y).mean()), 2), "same_group": round(float((np.digitize(x, VALUE_BANDS) == np.digitize(y, VALUE_BANDS)).mean()), 3)}


def value_study(pm, bands=False, bg="#ffffff"):
    """the value design as an image: grey L*, or the three flat bands"""
    L, m = value_map(pm, bg)
    if bands:
        _, lab, _ = value_groups(pm, bg)
        g = np.where(lab == 0, 60, np.where(lab == 1, 150, 235)).astype(np.uint8)
    else: g = np.clip(L / 100 * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(g, "L").convert("RGB")


def warm_cool(pm, bg="#ffffff"):
    """share of the chromatic painted area that is warm, cool or neutral. Warm/cool: harmony.temp (DATA/color_theory wheel poles); master_color/rules.json warm_cold_neutral"""
    rgb = R.flat_rgb(pm, np.array(pen._hex(bg), np.float32)); m = pm[..., 3] > 0.5
    H, S, V = HM.hsv_arr(np.asarray(rgb, float)); chrom = m & (S > 0.15) & (V > 0.12)
    t = np.cos(np.radians(H - 55.0))
    warm = float((chrom & (t > 0.2)).sum()); cool = float((chrom & (t < -0.2)).sum()); n = max(1, int(chrom.sum()))
    dominance = abs(warm - cool) / max(1.0, warm + cool)
    return {"warm": round(warm / n, 3), "cool": round(cool / n, 3), "neutral": round(1 - (warm + cool) / n, 3), "chromatic_share": round(n / max(1, int(m.sum())), 3), "dominance": round(dominance, 3), "main": "warm" if warm >= cool else "cool"}


def entry_table(st, pm=None):
    """palette entries with their roles, materials and painted share"""
    M = getattr(st, "colour_model", None) or {"entries": {}}
    use = HM.tone_usage(st, pm)[0] if pm is not None else {}
    out = []
    for name, ramp in st.pal.c.items():
        if name == "ink": continue
        e = M["entries"].get(name, {})
        share = float(sum(use.get(name, {}).values())) if use else None
        L, C, h = oklch(ramp["base"])
        out.append({"name": name, "hex": ramp["base"], "role": e.get("role"), "material": e.get("material") or infer_material(name), "L": round(L, 3), "C": round(C, 3), "h": round(h, 1), "share": None if share is None else round(share, 3)})
    return out


def role_shares(table):
    t = {}
    for e in table:
        if e["share"] is None or e["role"] is None: continue
        t[e["role"]] = t.get(e["role"], 0) + e["share"]
    return t


def roles_report(st):
    """per entity (or per layer without entities): which palette entries are its local, shadow, light and accent colours. Item names first, hex owner otherwise."""
    owners = _name_lookup(st); out = {}
    M = getattr(st, "colour_model", None) or {"entries": {}}
    def classify(it):
        name = _item_palette_name(it); tone = _item_tone(it)
        for g, c, o in it["pieces"]:
            if name is None and c in owners and len(owners[c]) == 1: name = next(iter(owners[c]))
            if tone is None and name:
                tone = next((t for t, hx in st.pal.c[name].items() if hx == c), None) if name in st.pal.c else None
        return name, tone
    ents = [(iid, ls[0]["entity"]) for iid, ls in st.links.items() if ls]
    idx = {}
    for L in st.layers:
        for it in raw_items(L): idx[it["id"]] = (L, it)
    groups = {}
    if ents:
        for iid, ent in ents:
            if iid in idx: groups.setdefault(ent, []).append(idx[iid])
    else:
        for L in st.layers:
            if L.kind not in ("guide", "reference"): groups.setdefault(L.name, []).extend((L, it) for it in raw_items(L))
    for g, its in groups.items():
        rep = {"local": set(), "shadow": set(), "light": set(), "accent": set()}
        for L, it in its:
            name, tone = classify(it)
            if not name or name == "ink": continue
            ent = M["entries"].get(name, {})
            if ent.get("role") == "accent" or tone == "accent": rep["accent"].add(name)
            elif tone in SHADOW_TONES: rep["shadow"].add(name)
            elif tone in LIGHT_TONES: rep["light"].add(name)
            else: rep["local"].add(name)
        out[g] = {k: sorted(v) for k, v in rep.items() if v}
    return out


# ===================================================================== alternate colour studies
SKIN_SHIFT = {        # estimated magnitudes; direction from DATA/master_color/skin.json rules_book (evening reddish p28, night deepens p28, terror pallid p142, muddy sadness p139)
    "evening": (0.10, 1.05), "night": (0.08, 0.80), "fear": (0.0, 0.55), "sadness": (0.05, 0.65), "worry": (0.05, 0.75), "fatigue": (0.05, 0.75), "love": (0.0, 1.1), "joy": (0.0, 1.05)}


def _skin_study(hx, source):
    w = (source.get("name") or "").lower(); blend, kc = SKIN_SHIFT.get(w, (0.0, 1.0))
    L, C, h = oklch(hx)
    if blend and source.get("_hue") is not None: h = h + ((source["_hue"] - h + 540) % 360 - 180) * blend
    return from_oklch(L, C * kc, h)[0]


def study_colours(entries, source, keep_values=True):
    """book palette -> {entry: hex}. Large areas take base colours nearest their value (book: base first, accent next, subordinate last; harmony.json distribution_order).
    keep_values holds each entry's lightness so the value design survives the hue swap (spec demo; DATA/speed/rules.json)."""
    from scipy.optimize import linear_sum_assignment as hungarian
    base, accent = book_pool(source) if "colors" not in source else seed_pool(source)
    pool_all = list(base) + list(accent)
    source = dict(source, _hue=float(np.mean([oklch(c)[2] for c in pool_all])))
    es = [e for e in entries if e["material"] != "skin" and e["name"] != "ink"]
    es.sort(key=lambda e: (ROLE_ORDER.get(e["role"], 0), -(e["share"] or 0)))
    acc = [e for e in es if e["role"] == "accent"]; mains = [e for e in es if e["role"] != "accent"]
    out = {}
    def assign(group, pool):
        if not group or not pool: return group
        C = np.array([[abs(oklch(c)[0] - e["L"]) for c in pool] for e in group]); ri, ci = hungarian(C)
        rest = [e for j, e in enumerate(group) if j not in set(ri)]
        for i, j in zip(ri, ci): out[group[i]["name"]] = pool[j]
        return rest
    rest = assign(acc, sorted(accent or base, key=lambda c: -oklch(c)[1]))
    rest = assign(mains + rest, base if accent else pool_all)
    i = 0
    while rest:                       # more surfaces than colours: reuse the pool shifted a little in hue, so materials do not merge
        e = rest.pop(0); c = pool_all[i % len(pool_all)]; i += 1
        L, C, h = oklch(c); out[e["name"]] = from_oklch(L, C, h + 12 * i)[0]
    # the value DESIGN is held, its KEY may move: a constant lift keeps every relationship and the L* correlation, and lets a high-key palette read high-key
    # (a yellow held at mid value is olive). Direction: emotion_palettes.json key_rules (bright clear for joy, darker = deeper sadness). KEY_FOLLOW and KEY_MAX are estimated.
    painted = [e for e in entries if e["name"] != "ink" and e["material"] != "skin"]
    key = 0.0
    if keep_values and painted:
        wt = np.array([max(e["share"] or 0.0, 1e-3) for e in painted], float)
        key = float(np.clip((np.mean([oklch(c)[0] for c in pool_all]) - np.average([e["L"] for e in painted], weights=wt)) * KEY_FOLLOW, -KEY_MAX, KEY_MAX))
    final = {}
    for e in entries:
        if e["name"] == "ink": continue
        if e["material"] == "skin":
            L, C, h = oklch(_skin_study(e["hex"], source)); final[e["name"]] = from_oklch(max(L, min(0.86, L + key * 0.5)) if key > 0 else L + key * 0.5, C, h)[0]; continue    # half the key, and never lifted past L 0.86 (estimated): pale skin blows out to white
        L, C, h = oklch(out[e["name"]])
        final[e["name"]] = from_oklch(e["L"] + key if keep_values else L, C, h)[0]
    # separate pairs that the mapping has merged, so two surfaces stay two surfaces after the hue swap
    names = list(final)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if lab_de(final[names[a]], final[names[b]]) < MATERIAL_DE:
                L, C, h = oklch(final[names[b]]); final[names[b]] = from_oklch(L, max(C, 0.05), h + 18)[0]
    return final


def rewrite_palette_ops(ops, colours, illum=None):
    """the same drawing, new colours: palette entries are swapped in place, everything else replays untouched"""
    out = []
    for op in ops:
        op = json.loads(json.dumps(op))
        k = op.get("op")
        if k == "palette":
            for n, c in list((op.get("colors") or {}).items()):
                if n in colours: op["colors"][n] = colours[n] if isinstance(c, str) else {"base": colours[n]}
        elif k == "palette_set":
            for n, c in list((op.get("colors") or {}).items()):
                if n not in colours: continue
                if isinstance(c, dict):
                    op["colors"][n] = {"local": colours[n], **{x: c[x] for x in ("role", "material", "group") if x in c}}
                else: op["colors"][n] = colours[n]
        elif k == "scheme" and op.get("name") in colours: op["base"] = colours[op["name"]]
        elif k == "illumination" and illum:
            op.update({x: illum[x] for x in ("key", "ambient") if x in illum})
        out.append(op)
    return out


def _label(img, text, size=12):
    from PIL import ImageFont
    try: f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception: f = ImageFont.load_default()
    d = ImageDraw.Draw(img); d.rectangle((0, 0, img.width, size + 8), fill="white"); d.text((4, 3), text, fill="black", font=f)
    return img


def studies(doc, specs, out_dir, name="studies", keep_values=True, scale=1.0, base_label="base"):
    """-> dict with one entry per study (palette, warm-cool, value comparison, the `update` that adopts it) and a contact sheet. The original document is not touched."""
    os.makedirs(out_dir, exist_ok=True)
    st = doc.state(); pm0 = R.composite(st, None); eff, _ = doc.effective()
    ops = [dict(r["op"]) for r in eff]
    entries = entry_table(st, pm0)
    results = []; rows = []
    def img(pm, s):
        im = R.to_image(pm, bg="#ffffff")
        return im if abs(s - 1) < 1e-6 else im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    rows.append((base_label, img(pm0, scale), value_study(pm0).resize(img(pm0, scale).size)))
    tdroot = tempfile.mkdtemp(prefix="easel_studies_", dir=os.environ.get("TMPDIR", "/tmp"))
    for i, sp in enumerate(specs):
        src = sp.get("source") or {k: v for k, v in sp.items() if k in ("kind", "name", "case")}
        cols = dict(sp.get("colors") or study_colours(entries, src, sp.get("keep_values", keep_values)))
        d2 = Doc.create(os.path.join(tdroot, f"s{i}"), doc.meta["w"], doc.meta["h"], doc.meta.get("ppu", 2), doc.meta.get("seed", 1), engine_level=doc.engine_level)
        for op in rewrite_palette_ops(ops, cols, sp.get("illumination")): d2.append(op)
        s2 = d2.state(keep=False); pm = R.composite(s2, None)
        vc = value_compare(pm0, pm); wc = warm_cool(pm)
        probs = [q for r in getattr(s2, "replayed", []) for q in r.get("problems", []) if q.get("severity") == "FAIL"]     # WARNs the base drawing already has are not the study's
        if vc["corr"] < VALUE_CORR_MIN: probs.append(P("COLOUR_VALUE_DRIFT", sp.get("name", f"study{i}"), f"value correlation with the base is {vc['corr']} (below {VALUE_CORR_MIN}): the study changed the value design, not just the colour", "study with keep_values, or accept this as a new value design"))
        png = os.path.join(out_dir, f"{name}_{sp.get('name', i)}.png"); img(pm, 1.0).save(png)
        pal_op = next((r["id"] for r in reversed(eff) if r["op"].get("op") in ("palette_set", "palette")), None)
        results.append({"name": sp.get("name", f"study{i}"), "source": src, "colours": cols, "warm_cool": wc, "value_vs_base": vc, "png": png, "problems": probs,
                        "adopt": {"op": "update", "target": pal_op, "set": {"colors": cols}} if pal_op else None})
        rows.append((str(sp.get("name", f"study{i}")), img(pm, scale), value_study(pm).resize(img(pm, scale).size)))
    w = sum(x[1].width + 8 for x in rows); h = rows[0][1].height * 2 + 44
    sheet = Image.new("RGB", (max(200, w), h), "white"); x = 4
    for label, a, b in rows:
        sheet.paste(_label(a.copy(), label), (x, 18)); sheet.paste(b, (x, 18 + a.height + 6)); x += a.width + 8
    p = os.path.join(out_dir, f"{name}_sheet.png"); sheet.save(p)
    return {"tool": "easel.studies", "result": "WARN" if any(r["problems"] for r in results) else "PASS", "studies": results, "sheet": p, "base_warm_cool": warm_cool(pm0), "base_values": value_groups(pm0)[0],
            "problems": [q for r in results for q in r["problems"]], "next_actions": ["read the sheet; adopt one with its update spec"]}


# ===================================================================== illumination, kept apart from surface colour
def compile_illumination(st, op):
    """-> (key hex, ambient hex, source layers) from a colour reference, level 0..1 and a list of shading sources"""
    def light(spec, default_col, default_level):
        spec = spec if isinstance(spec, dict) else {"color": spec}
        c = spec.get("color", default_col); lv = float(spec.get("level", default_level))
        hx = c if isinstance(c, str) and c.startswith("#") else st.color(c)
        return pen.to_hex(np.clip(np.array(pen._hex(hx)) * lv, 0, 1))
    # lit areas lean yellow, unlit lean blue, shadow is never black: DATA/master_color/rules.json light_shadow_hue p95, shadow_not_black p28. Default colours estimated.
    return light(op.get("key", "#fff1dc"), "#fff1dc", 1.0), light(op.get("ambient", "#a3acc9"), "#a3acc9", 0.7)


# ===================================================================== profiles
def _s15(x): return struct.pack(">i", int(round(x * 65536)))


def _xyz_tag(xyz): return b"XYZ \0\0\0\0" + b"".join(_s15(v) for v in xyz)


def _bradford(xyz, src, dst):
    M = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    gain = np.diag((M @ np.array(dst)) / (M @ np.array(src)))
    return (np.linalg.inv(M) @ gain @ M) @ np.asarray(xyz)


def _srgb_curve():
    t = np.linspace(0, 1, 1024); v = np.round(srgb2lin(t) * 65535).astype(np.uint16)
    return b"curv\0\0\0\0" + struct.pack(">I", len(v)) + v.astype(">u2").tobytes()


def _desc_tag(text):
    b = text.encode("ascii") + b"\0"
    return b"desc\0\0\0\0" + struct.pack(">I", len(b)) + b + b"\0" * 4 + b"\0" * 4 + b"\0" * 2 + b"\0" * 67     # textDescriptionType: ASCII + empty Unicode and ScriptCode


def display_p3_icc():
    """a v2 matrix/TRC Display P3 profile written from the published primaries (D65, sRGB transfer curve), adapted to the ICC D50 PCS by Bradford"""
    D65, D50 = (0.95047, 1.0, 1.08883), (0.96422, 1.0, 0.82521)
    cols = _P3_XYZ.T
    r, g, b = [_bradford(c, D65, D50) for c in cols]
    curve = _srgb_curve()
    tags = [(b"desc", _desc_tag("Display P3 (easel)")), (b"cprt", b"text\0\0\0\0Public domain\0"), (b"wtpt", _xyz_tag(D50)), (b"rXYZ", _xyz_tag(r)), (b"gXYZ", _xyz_tag(g)), (b"bXYZ", _xyz_tag(b)), (b"rTRC", curve), (b"gTRC", curve), (b"bTRC", curve)]
    table_size = 4 + 12 * len(tags); offset = 128 + table_size; blobs = b""; table = struct.pack(">I", len(tags)); seen = {}
    for sig, data in tags:
        if data not in seen:
            data2 = data + b"\0" * ((4 - len(data) % 4) % 4)
            seen[data] = offset + len(blobs); blobs += data2
        table += sig + struct.pack(">II", seen[data], len(data))
    head = bytearray(128)
    head[0:4] = struct.pack(">I", 128 + len(table) + len(blobs)); head[4:8] = b"\0\0\0\0"
    head[8:12] = bytes([2, 0x40, 0, 0]); head[12:16] = b"mntr"; head[16:20] = b"RGB "; head[20:24] = b"XYZ "
    head[24:36] = struct.pack(">HHHHHH", 2026, 1, 1, 0, 0, 0); head[36:40] = b"acsp"; head[40:44] = b"APPL"; head[64:68] = struct.pack(">I", 0)
    head[68:80] = _s15(D50[0]) + _s15(D50[1]) + _s15(D50[2])
    return bytes(head) + table + blobs


def icc_bytes(profile):
    if profile == "srgb":
        import export as EX
        return EX.srgb_icc()
    if profile == "display-p3": return display_p3_icc()
    raise BadOp(f"no profile '{profile}'", "srgb or display-p3")


def convert_pm(pm, target):
    """premultiplied sRGB -> premultiplied output encoding (same shape)"""
    if target == "srgb": return pm
    if target != "display-p3": raise BadOp(f"no profile '{target}'", "srgb or display-p3")
    return R.pm_recode(pm, lambda s: np.clip(lin2srgb(np.clip(srgb2lin(s), 0, None) @ _SRGB_TO_P3.T), 0, 1).astype(np.float32))


def save_profiled(pm, path, profile="srgb", bg=None):
    """write a tagged PNG/TIFF/JPEG in the output profile and read the tag back. -> verdict dict; a wrong read-back is a FAIL, never silent."""
    p = convert_pm(pm, profile); icc = icc_bytes(profile)
    im = R.to_image(p, bg=bg)
    fmt = {".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF", ".jpg": "JPEG", ".jpeg": "JPEG"}.get(os.path.splitext(path)[1].lower())
    if fmt is None: raise BadOp(f"save_profiled: unsupported extension {path}", "png, tif, jpg")
    if fmt == "JPEG" and im.mode == "RGBA": im = im.convert("RGB")
    im.save(path, fmt, icc_profile=icc)
    probs = []
    with Image.open(path) as rd: got = rd.info.get("icc_profile")
    if got != icc: probs.append(P("EXPORT_PROFILE_MISSING", path, "the output profile was not read back from the file", "report: writer did not embed the profile", "FAIL"))
    return {"path": path, "profile": profile, "profile_bytes": len(icc), "tag_ok": got == icc, "problems": probs}


CMYK_PROFILE = "/System/Library/ColorSync/Profiles/Generic CMYK Profile.icc"


def gamut_report(pm, target):
    """share of painted pixels that cannot be reproduced in the target gamut. srgb/display-p3 hold every sRGB colour (the working encoding), so only CMYK needs a proof."""
    m = pm[..., 3] > 0.5
    if target in ("srgb", "display-p3"): return {"target": target, "out_of_gamut": 0.0, "note": "the working encoding is sRGB, a subset of this target"}
    if target != "cmyk": raise BadOp(f"no gamut '{target}'", "srgb, display-p3 or cmyk")
    if not os.path.exists(CMYK_PROFILE): return {"target": target, "out_of_gamut": None, "note": "no CMYK profile on this machine; not checked"}
    im = R.to_image(pm, bg="#ffffff").convert("RGB")
    s = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")); c = ImageCms.getOpenProfile(CMYK_PROFILE)
    to = ImageCms.buildTransformFromOpenProfiles(s, c, "RGB", "CMYK"); back = ImageCms.buildTransformFromOpenProfiles(c, s, "CMYK", "RGB")
    rt = ImageCms.applyTransform(ImageCms.applyTransform(im, to), back)
    a = pen.lab(np.asarray(im, float) / 255); b = pen.lab(np.asarray(rt, float) / 255); de = np.sqrt(((a - b) ** 2).sum(-1))
    k = max(1, int(m.sum())); out = float(((de > GAMUT_DE) & m).sum() / k)
    return {"target": target, "out_of_gamut": round(out, 4), "max_de": round(float(de[m].max()) if m.any() else 0.0, 1), "threshold": GAMUT_DE, "profile": "Generic CMYK Profile"}


def export_check(st, target="srgb", frame=None):
    """gamut and output checks to run before an export. -> {result, problems, stats}"""
    pm = R.composite(st, frame); M = getattr(st, "colour_model", None) or {}; probs = []
    gr = gamut_report(pm, target)
    for note in M.get("notes", []): probs.append(dict(note))
    if gr.get("out_of_gamut") and gr["out_of_gamut"] > 0.01:
        probs.append(P("COLOUR_GAMUT_EXPORT", target, f"{gr['out_of_gamut'] * 100:.1f}% of the painted area is outside the {target} gamut (round-trip dE > {GAMUT_DE})", "soften the most saturated colours, or export to a wider profile"))
    if gr.get("out_of_gamut") is None: probs.append(P("COLOUR_GAMUT_UNCHECKED", target, gr["note"], "install a CMYK ICC profile or check the proof by eye", "INFO"))
    return {"result": "FAIL" if any(q["severity"] == "FAIL" for q in probs) else "WARN" if probs else "PASS", "problems": probs, "gamut": gr, "profile": target}


# ===================================================================== command line
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="easel colour management helpers")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("studies"); a.add_argument("doc"); a.add_argument("specs", help="JSON list, e.g. '[{\"name\":\"night\",\"kind\":\"world\"}]'"); a.add_argument("--out", default=None); a.add_argument("--free-values", action="store_true")
    a = sp.add_parser("roles"); a.add_argument("doc")
    a = sp.add_parser("export-check"); a.add_argument("doc"); a.add_argument("--target", default="srgb")
    args = ap.parse_args(argv)
    d = Doc(args.doc); st = d.state()
    if args.cmd == "studies":
        r = studies(d, json.loads(args.specs), args.out or d.p("studies"), keep_values=not args.free_values)
    elif args.cmd == "roles": r = {"tool": "easel.colour_roles", "result": "PASS", "problems": [], "roles": roles_report(st), "entries": entry_table(st, R.composite(st, None))}
    else: r = dict(tool="easel.export_check", **export_check(st, args.target))
    print(json.dumps(r, indent=1, default=str))
    return 1 if r.get("result") == "FAIL" else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
