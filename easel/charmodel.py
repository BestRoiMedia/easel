"""charmodel: a character's persistent visual model (Phase 15, spec section 20).

A model is a versioned JSON file (examples/characters/<name>.model.json). Each version carries a definition (proportion system, palette, hairstyles, costumes, body build, distinguishing
features, expression range, exaggeration bounds, per-view construction overrides, corrections) and an "approved" block measured from the engine's own drawing of that definition at approval
time: landmark tables over a yaw/pitch grid, face and hair silhouettes per yaw, key colours and body ratios. Versions are immutable and hashed; a change makes a new version.

Drawing compiles to ordinary head / figure / body / garment / shape ops, so replay never needs the model file. The identity check reads the CURRENT items of a drawn head and compares them with
the approved table INTERPOLATED AT THE HEAD'S OWN VIEW: a real head turn is predicted by the table (so it does not read as drift, which is the limit of critique.py's same-view model), while a
moved eye, a changed colour or a lost hairstyle does not agree with any view of the model. Tables are frozen at approval; if the construction changes later, old drawings and new ones disagree with
the frozen table, which is the point. Checks measure agreement with the model. They cannot say a likeness is good.

Sources for numbers: DATA/costumes/turnarounds.json (abs_spread_frac_H_across_views: costume landmarks move .4-3% of height between front, side and back), DATA/characters/heads.json via construct.py,
critique.py eval_model tolerances (position .035 heads, colour dE 10, both estimated there). Each tolerance states whether it was measured from a sweep of correct drawings or estimated; the measured residuals are recorded with the constants below."""
import copy, hashlib, json, math, os, shutil, tempfile, time
import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

import construct as CN, expression as EX, portrait as PT, scene as SC
from core import BadOp, pen

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "easel.charmodel/1"
YAW_GRID = list(range(-90, -49, 5)) + list(range(-40, 41, 10)) + list(range(50, 91, 5))     # finer past 50 degrees: the head construction changes fastest there (the 62 degree key, the profile eye and mouth), and 10-degree steps measured .95 face overlap on correct heads at 68
SILH_YAWS = sorted(set(YAW_GRID) | {-3, 3})     # the hair construction picks its near side from the sign of the yaw, so an entry just off 0 on each side is needed
PITCH_GRID = [-20, 0, 20]
BACK_YAW = 115.0        # past this the head op's face construction does not apply (HeadForm clamps at 90): only the back of the head is drawn. estimated from renders at 100-180 (e.g. portrait 130 shows a profile pasted on the hair)

# ------------------------------------------------------------------------------------------- tolerances (head units)
# 'measured' below = the worst residual of correct drawings of vesna, kai and orrin against their own approved tables, at yaws +-(5..45 by 10, 52, 58, 62, 68, 72, 78, 82, 88), which are halfway between grid entries, and at pitch +-10 for six yaws, 2026-11-08, h=160. Tolerance = measured * 1.4 (estimated margin), floor .008 (estimated: about a pixel at 120 heads tall).
# Worst measured: eye .0038 (floored), eye_w .0088, brow .0059, nose .0216 (pitched, near front), mouth .0291 (near-profile, pitched), mouth_w .0157, crown .0075, chin .0086, cheek .0126, jaw .0133. tests/test_charmodel.py checks held-out views, not these.
TOL = {"eye": .008, "eye_w": .0123, "brow": .0083, "nose": .0302, "mouth": .0407, "mouth_w": .022, "crown": .0105, "chin": .012, "cheek": .0176, "jaw": .0186}
GROUPS = {"eyes": ("eye_l", "eye_r", "eye_l_w", "eye_r_w"), "brows": ("brow_l", "brow_r"), "nose": ("nose",), "mouth": ("mouth", "mouth_w"), "face_shape": ("crown", "chin", "cheek_l", "cheek_r", "jaw_l", "jaw_r")}
GROUP_TOL = {"eye_l": "eye", "eye_r": "eye", "eye_l_w": "eye_w", "eye_r_w": "eye_w", "brow_l": "brow", "brow_r": "brow", "nose": "nose", "mouth": "mouth", "mouth_w": "mouth_w", "crown": "crown", "chin": "chin", "cheek_l": "cheek", "cheek_r": "cheek", "jaw_l": "jaw", "jaw_r": "jaw"}
WARN_RATIO, FAIL_RATIO = 1.0, 2.2      # residual / tolerance. estimated: over 1 is beyond any correct drawing measured. Measured effects of real changes on Vesna at 3 views: eye_w +12% ratio 1.3-1.7, +6% under 1 (not detected); jaw 1.12 ratio 1.4-2.0; nose_y +.02 now under 1 (the nose tolerance is wide because pitched near-front noses move)
COLOUR_WARN, COLOUR_FAIL = 8.0, 18.0   # deltaE, estimated. critique.py's estimated limit is 10
IOU_WARN, IOU_FAIL = .77, .6           # hair outline against the approved outline at the nearest yaw within 5 deg on the same side of front. measured: correct drawings bottom out at .836 at pitch 0 and .802 at pitch +-10 (long locks swing between entries); an undeclared short cut on Vesna measures .36-.42. A similar outline does not fail this: curtain for long_swept measures .83-.87, so the drawn style name is compared as well
FACE_IOU_WARN, FACE_IOU_FAIL = .96, .93    # the face outline alone, pitch within 2 deg. measured: correct drawings bottom out at .9757. Weak on its own: a 12% wider jaw still measures .972-.983, so the landmarks carry that case
BODY_TOL = .06                         # hu, in 3D. estimated
# tolerance gain per unit of the driving control. measured: the gain the strongest allowed expressions needed against the tolerances above (brow 5.2, eye 5.18, mouth .28, mouth_w 1.1, chin 7.89, jaw 3.12; three characters, 3 views) * 1.2. Strong expressions therefore hide small proportion drift in these groups; neutral faces do not
EXPR_WIDEN = {"brow": 6.2, "mouth": .35, "mouth_w": 1.3, "eye": 6.2, "chin": 9.5, "jaw": 3.7}


# ------------------------------------------------------------------------------------------- store: versions, immutable, hashed
def _sha(defn):
    return hashlib.sha1(json.dumps(defn, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def new_store(defn, note="", approved=None, created=None):
    return add_version({"schema": SCHEMA, "name": defn["name"], "versions": []}, defn, note, approved=approved, created=created)


def add_version(store, defn, note="", parent=None, approved=None, created=None):
    """append a new immutable version; the definition is copied and hashed. A version's approved tables come from approve() or are filled by build"""
    v = (store["versions"][-1]["version"] + 1) if store["versions"] else 1
    defn = copy.deepcopy(defn); defn["name"] = store["name"]
    if store["versions"] and parent is None: parent = store["versions"][-1]["version"]
    if store["versions"] and _sha(defn) == store["versions"][-1]["sha"]: return store     # no change, no new version
    store["versions"].append({"version": v, "parent": parent, "sha": _sha(defn), "created": created or time.strftime("%Y-%m-%d"), "note": note, "def": defn, "approved": approved})
    return store


def load(path):
    if not os.path.isabs(path): path = os.path.join(HERE, path)
    with open(path) as f: s = json.load(f)
    if s.get("schema") != SCHEMA: raise BadOp(f"{path} is not a character model", f"expected schema {SCHEMA}")
    for v in s["versions"]:
        if _sha(v["def"]) != v["sha"]: raise BadOp(f"{path} version {v['version']}: the definition no longer matches its hash", "versions are immutable: add a new version instead of editing one")
    return s


def save(store, path):
    """models are compact JSON files, written atomically so a crash cannot leave a truncated one"""
    if not os.path.isabs(path): path = os.path.join(HERE, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(store, f, separators=(",", ":"), sort_keys=False)
    os.replace(tmp, path)
    return path


def get_version(store, version=None):
    vs = store["versions"]
    if version in (None, "latest"): return vs[-1]
    for v in vs:
        if v["version"] == int(version): return v
    raise BadOp(f"character model '{store['name']}' has no version {version}", f"versions: {[v['version'] for v in vs]}")


def add_correction(store, cid, note, set_=None, verify=None, by="review", date=None, keep_approved=False):
    """a correction is a change that must survive every redraw: `set` is merged into the definition at draw time, `verify` (optional) is re-checked on every drawing. Saved as a new version so older drawings still compare against what they were drawn from.
    set: {system|palette|hairstyles|costumes|features|construction: {...}}. verify: {"landmark": key, "axis": 0|1, "value": x, "tol": t, "yaws": [lo, hi]} | {"palette": key, "hex": "#..."} | {"feature": id}"""
    v = get_version(store); defn = copy.deepcopy(v["def"]); cs = defn.setdefault("corrections", [])
    if any(c["id"] == cid for c in cs): return store
    cs.append({"id": cid, "note": note, "set": set_ or {}, "verify": verify, "by": by, "date": date or time.strftime("%Y-%m-%d")})
    return add_version(store, defn, f"correction: {cid}", approved=copy.deepcopy(v["approved"]) if keep_approved else None)     # keep_approved: only for a change the tables do not measure, such as a feature's ink


def reapprove(store, **grid):
    """measure the newest version and store its approved block. A new version compares as UNMEASURED until this has run"""
    v = store["versions"][-1]; v["approved"] = approve(v["def"], **grid); return store


def effective(defn, ignore=()):
    """the definition with its corrections applied; ignore = correction ids deliberately left out (only a planted-break test or a reviewed exception does this; a drawing that ignores one is flagged)"""
    d = copy.deepcopy(defn)
    for c in d.get("corrections", []):
        if c["id"] in ignore: continue
        _merge(d, c.get("set") or {})
    return d


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): _merge(a[k], v)
        else: a[k] = copy.deepcopy(v)
    return a


# ------------------------------------------------------------------------------------------- op compilation helpers
def use_op(store, version=None, path=None):
    """the op that declares a model version to a document. It carries the definition, so replay is hermetic: approved tables stay in the file and are read only by checks"""
    v = get_version(store, version); return {"op": "char_model", "name": store["name"], "version": v["version"], "sha": v["sha"], "def": v["def"], **({"path": path} if path else {"approved": v["approved"]})}


def declare(st, op):
    if not hasattr(st, "charmodels"): st.charmodels = {}
    mv = {"version": int(op["version"]), "sha": op.get("sha"), "def": copy.deepcopy(op["def"]), "path": op.get("path"), "approved": op.get("approved")}
    if _sha(mv["def"]) != op.get("sha", _sha(mv["def"])): raise BadOp(f"char_model '{op['name']}': the definition does not match sha {op.get('sha')}", "versions are immutable")
    st.charmodels.setdefault(op["name"], {})[mv["version"]] = mv
    st.op_info = {"char_model": op["name"], "version": mv["version"], "sha": mv["sha"], "has_approved": bool(mv["approved"] or mv["path"])}


def model_version(st, name, version=None):
    ms = getattr(st, "charmodels", {}).get(name)
    if not ms: raise BadOp(f"no character model '{name}' declared", "declare it first: charmodel.use_op(store) -> {\"op\": \"char_model\", ...}")
    if version in (None, "latest"): return ms[max(ms)]
    if int(version) not in ms: raise BadOp(f"character model '{name}' has no declared version {version}", f"declared: {sorted(ms)}")
    return ms[int(version)]


def approved_of(mv):
    """the approved tables of a declared version: inline, or read from the model file (a check may run on a document whose model file moved: then there is simply nothing to compare with)"""
    if mv.get("approved"): return mv["approved"]
    if not mv.get("path"): return None
    p = mv["path"] if os.path.isabs(mv["path"]) else os.path.join(HERE, mv["path"])
    if not os.path.exists(p): return None
    return get_version(load(p), mv["version"]).get("approved")


FACE_PARTS = ("face", "nose", "lip", "lips", "mouth", "eye", "iris", "pupil", "spark", "spark2", "lash", "crease", "brow", "teeth", "tongue", "bang", "cheek", "tear", "wrinkle")


def _is_face_op(pid):
    return pid.split("_")[0] in FACE_PARTS or pid.startswith("blush")


def resolve_system(eff, exaggerate=None):
    """the inline character dict for the head op: the model's system, its palette, and any deliberate exaggeration multiplied onto the merged proportions"""
    sysd = copy.deepcopy(eff.get("system") or {}); sysd["palette"] = dict(sysd.get("palette") or {}, **(eff.get("palette") or {}))
    sysd["name"] = eff["name"]
    if exaggerate:
        q = CN.character_system(sysd)
        for k, f in exaggerate.items():
            if k == "head_scale": continue
            if k not in q or not isinstance(q[k], (int, float)): raise BadOp(f"exaggerate: '{k}' is not a proportion", "see construct.FORM_BASE")
            sysd[k] = float(q[k]) * float(f)
    return sysd


def enforce_exaggeration(eff, exaggerate, exceed):
    """deliberate exaggeration must stay inside the model's bounds: a value outside is refused unless `exceed` gives a reason, and then it is logged and reported"""
    if not exaggerate: return []
    bounds = (eff.get("exaggeration") or {}).get("bounds") or {}; over = []
    for k, f in exaggerate.items():
        lo, hi = bounds.get(k, (1.0, 1.0))
        if not lo - 1e-9 <= float(f) <= hi + 1e-9: over.append(dict(key=k, value=float(f), bounds=[lo, hi]))
    if over and not exceed:
        raise BadOp(f"exaggeration outside {eff['name']}'s bounds: {over}", "stay inside the model's exaggeration bounds, or pass \"exceed\": \"reason\" to log a deliberate exception")
    return over


def resolve_expression(eff, expr, exceed):
    """the model's expression range is enforced here: a name outside the set, an intensity outside its range or a control outside its limits is refused unless `exceed` gives a reason. Returns (expression spec to draw, resolved, violations)"""
    rng = eff.get("expressions") or {}; spec = {"emotion": "neutral"} if expr is None else ({"emotion": expr} if isinstance(expr, str) else copy.deepcopy(expr))
    r = EX.resolve(spec); viol = []
    if rng:
        names = [spec["emotion"]] if spec.get("emotion") else list((spec.get("blend") or {}).keys())
        allowed = rng.get("allowed")
        for n in names:
            if allowed and n != "neutral" and n not in allowed: viol.append(dict(kind="not_in_range", emotion=n, allowed=allowed))
        I = float(spec.get("intensity", 1.0)); lo, hi = (rng.get("intensity") or {}).get(names[0] if names else "", (rng.get("intensity") or {}).get("default", (0.0, 1.5)))
        if not lo - 1e-9 <= I <= hi + 1e-9: viol.append(dict(kind="intensity", value=I, bounds=[lo, hi]))
        for k, (clo, chi) in (rng.get("controls") or {}).items():
            v = float(r["controls"].get(k, 0.0))
            if not clo - 1e-9 <= v <= chi + 1e-9: viol.append(dict(kind="control", control=k, value=round(v, 3), bounds=[clo, chi]))
    if viol and not exceed:
        raise BadOp(f"expression outside {eff['name']}'s range: {viol}", "pick an expression in the model's range, or pass \"exceed\": \"reason\" to log a deliberate exception")
    return spec, r, viol


# ------------------------------------------------------------------------------------------- drawing
def head_spec(eff, name, at, h, yaw, pitch, roll, expr_spec, hair_key, hair_over=None, gaze=None, gaze_at=None, exaggerate=None, layer_prefix="", light=None, notch_given=False):
    hsd = copy.deepcopy((eff.get("hairstyles") or {}).get(hair_key))
    if hsd is None: raise BadOp(f"{eff['name']} has no hairstyle '{hair_key}'", f"hairstyles: {sorted(eff.get('hairstyles') or {})}")
    hair = dict({"engine": "volume"}, **hsd); hair.update(hair_over or {})
    spec = {"name": name, "at": list(at), "h": float(h), "yaw": float(yaw), "pitch": float(pitch), "roll": float(roll), "character": resolve_system(eff, exaggerate), "hair": hair, "expression": expr_spec, "collar": False, "layer_prefix": layer_prefix}
    vo = ((eff.get("construction") or {}).get("view_overrides"))
    if vo: spec["view_overrides"] = vo
    if gaze is not None: spec["expression"] = dict(expr_spec, gaze=list(gaze))
    if gaze_at is not None: spec["gaze_at"] = gaze_at
    if light is not None: spec["light"] = list(light)
    return spec


def _skull_base(n, F, q, prefix):
    """the back of the skull under the hair: without it the hair cap's face opening shows through. The silhouette is the construction's cranium ring (construct.form_guides cranium_v, estimated)"""
    th = np.linspace(0, 2 * math.pi, 41)[:-1]; rx, ry = float(q["hw"]) + .055, .435
    pts = F.scr(np.stack([rx * np.cos(th), -.085 + ry * np.sin(th)], axis=1))
    return {"op": "shape", "layer": prefix + "hair_front", "id": f"{n}_back_skull", "shape": {"type": "poly", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts]}, "fill": f"{n}__hair_dk", "line": None}


def _feature_ops(eff, F, n, prefix, back, q):
    """distinguishing features as ordinary items {n}_cf_{id}, placed on the head's surface so they turn with it. Returns (ops, records with expected canvas position and whether the feature faces the viewer)"""
    ops, recs = [], []
    if back: return ops, [dict(id=f["id"], kind=f["kind"], visible=False, expected=None) for f in eff.get("features", [])]
    for f in eff.get("features", []):
        kind = f["kind"]; fid = f["id"]; col = f.get("colour", f"{n}__skin_line"); sz = float(f.get("size", .012)); side = f.get("side")
        visible = True; expected = None; pts = None
        def facing(X, Y):
            a = CN._rot((X, Y, CN._zf(X, Y)), F.yaw, F.pitch); b = CN._rot((X, Y, CN._zf(X, Y) + .1), F.yaw, F.pitch); return float(b[2] - a[2]) > .02
        if kind == "earring":
            s = -1 if side == "l" else 1; e = F.ears.get(s)
            if e is None: visible = False
            else:
                p = F.scr(np.asarray(e["bot"], float) + np.array([0, .018, 0])); expected = [float(p[0]), float(p[1])]
                th = np.linspace(0, 2 * math.pi, 25)[:-1]; ring = np.stack([p[0] + sz * F.H * np.cos(th), p[1] + sz * F.H * 1.25 * np.sin(th)], axis=1)
                ops.append({"op": "shape", "layer": prefix + "features", "id": f"{n}_cf_{fid}", "shape": {"type": "poly", "points": ring.round(2).tolist()}, "fill": col, "line": None})
        else:
            surf = [f["at"]] if "at" in f else f["path"]
            vis = [facing(float(X), float(Y)) for X, Y in surf]
            if kind in ("mole", "freckle") or not all(vis):
                visible = all(vis) if kind != "freckles" else any(vis)
            if visible:
                P = np.array([F.point(float(X), float(Y), .005) for X, Y in surf])
                if kind == "mole":
                    expected = [float(P[0][0]), float(P[0][1])]; th = np.linspace(0, 2 * math.pi, 17)[:-1]
                    dot = np.stack([P[0][0] + sz * F.H * np.cos(th), P[0][1] + sz * F.H * np.sin(th)], axis=1)
                    ops.append({"op": "shape", "layer": prefix + "features", "id": f"{n}_cf_{fid}", "shape": {"type": "poly", "points": dot.round(2).tolist()}, "fill": col, "line": None})
                elif kind == "scar":
                    expected = [float(P[:, 0].mean()), float(P[:, 1].mean())]
                    ops.append({"op": "stroke", "layer": prefix + "features", "id": f"{n}_cf_{fid}", "gesture": {"g": "points", "points": P.round(2).tolist(), "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"}, "color": col, "weight": float(f.get("weight", 1.4)) * F.H / 262.0, "taper": [.25, .25], "opacity": .95})
                elif kind == "moustache":
                    expected = [float(P[:, 0].mean()), float(P[:, 1].mean())]
                    ops.append({"op": "shape", "layer": prefix + "features", "id": f"{n}_cf_{fid}", "shape": {"type": "poly", "points": P.round(2).tolist()}, "fill": col, "line": None})
                else: raise BadOp(f"unknown feature kind '{kind}'", "mole|scar|moustache|earring")
        recs.append(dict(id=fid, kind=kind, visible=bool(visible), expected=expected, item=f"{n}_cf_{fid}"))
    return ops, recs


def draw_head(st, op, oid, *, name, at, h, yaw, pitch=0.0, roll=0.0, expression=None, gaze=None, gaze_at=None, hair=None, hair_over=None, exaggerate=None, exceed=None, ignore_corrections=(), layer_prefix="", light=None, notch=None, costume=None, figure=None):
    """one head of a model, as ordinary ops. The instance record is what the identity check compares against"""
    import ops as OPS
    mname = op["model"]; mv = model_version(st, mname, op.get("version")); eff = effective(mv["def"], ignore_corrections)
    over = enforce_exaggeration(eff, exaggerate, exceed)
    if isinstance(gaze_at, str): gaze_at = list(st.anchors[gaze_at])
    spec_e, resolved, viol = resolve_expression(eff, expression, exceed)
    hk = hair or "default"
    spec = head_spec(eff, name, at, h, yaw, pitch, roll, spec_e, hk, hair_over, gaze, gaze_at, exaggerate, layer_prefix, light)
    back = abs(yaw) >= BACK_YAW
    ops, meta = PT.build_head2(spec, notch=notch)
    q, F = meta["q"], meta["F"]
    if back:
        keep, base_done = [], False
        for o in ops:
            if o.get("op") in ("shape", "stroke") and isinstance(o.get("id"), str) and o["id"].startswith(name + "_") and _is_face_op(o["id"][len(name) + 1:]): continue
            if not base_done and o.get("layer") == layer_prefix + "hair_front" and o.get("op") in ("shape", "stroke"):
                keep.append(_skull_base(name, F, q, layer_prefix)); base_done = True
            keep.append(o)
        ops = keep; meta["items"] = [i for i in meta["items"] if not _is_face_op(i[len(name) + 1:])]
    fops, frecs = _feature_ops(eff, F, name, layer_prefix, back, q)
    ops = ops + fops
    meta["items"] = list(meta["items"]) + [o["id"] for o in fops]
    decl = []
    if "entity" in OPS.HANDLERS:
        try: decl, ops, unknown = PT.announce(spec, ops, PT._announce_forms(meta["forms"], spec))
        except (KeyError, TypeError, ValueError, IndexError) as e: decl = []; st.problem("PORTRAIT_ANNOTATE_ERROR", name, f"{type(e).__name__}: {e}", "the head drew unannotated")
    for sub in decl + ops: OPS.apply(st, sub, oid)
    if not hasattr(st, "portraits"): st.portraits = {}
    st.portraits[name] = {"forms": meta["forms"], "items": meta["items"], "spec": spec, "entity": name, "kind": "head2"}
    if not hasattr(st, "char_instances"): st.char_instances = {}
    rec = dict(id=name, model=mname, version=mv["version"], sha=mv["sha"], hair=hk, relaxed_hair=bool(hair_over), costume=costume, figure=figure, at=[float(at[0]), float(at[1])], h=float(h), yaw=float(yaw), pitch=float(pitch), roll=float(roll), expression=resolved["intent"], controls={k: round(float(v), 3) for k, v in resolved["controls"].items()}, side=resolved.get("side"), exaggerate=dict(exaggerate or {}), exaggeration_over=over, expression_viol=viol, exceed=exceed, features=frecs, ignored_corrections=list(ignore_corrections), corrections_applied=[c["id"] for c in mv["def"].get("corrections", []) if c["id"] not in ignore_corrections], back=back)
    st.char_instances[name] = rec
    return rec


def compile_figure(st, op, oid):
    """a full figure of a model in a pose: figure + body + garments from the costume + the model's head on the rig. Everything is an ordinary op or item, so `update` and checks see a normal figure"""
    import ops as OPS
    import figure as FG
    name = op["id"]; mv = model_version(st, op["model"], op.get("version")); eff = effective(mv["def"], op.get("ignore_corrections", ())); prefix = op.get("layer_prefix", name + ".")
    body = eff.get("body") or {"build": "heroine_avg", "style": "anime"}; hu = float(op.get("hu", 60.0)); root = op.get("root", [200, 300])
    rig = copy.deepcopy(op.get("pose") or {})
    if "yaw" not in rig: rig["yaw"] = float(op.get("yaw", 0.0))
    fig = name + "_fig"
    costume_key = op.get("costume", "default"); costume = (eff.get("costumes") or {}).get(costume_key)
    if costume is None: raise BadOp(f"{eff['name']} has no costume '{costume_key}'", f"costumes: {sorted(eff.get('costumes') or {})}")
    OPS.apply(st, {"op": "palette", "colors": {f"{name}__{k}": v for k, v in (costume.get("palette") or {}).items()}}, oid)
    OPS.apply(st, {"op": "figure", "name": fig, "root": list(root), "hu": hu, "build": body["build"], "style": body.get("style", "anime"), "layer": prefix + "pose", "rig": rig}, oid)
    OPS.apply(st, {"op": "body", "figure": fig, "id": name + "_body", "layer": prefix + "body"}, oid)
    gids = {}
    for g in costume.get("garments", []):
        gid = f"{name}_{g['id']}"; sub = {k: v for k, v in g.items() if k not in ("id", "over", "fill", "shade", "lining", "line")}
        sub.update(op="garment", figure=fig, id=gid, layer=prefix + "costume", fill=f"{name}__{g.get('fill', 'cloth')}")
        for tone, key in (("shade", "shadow"), ("lining", "lining"), ("line", "line")):
            pal = (costume.get("palette") or {}).get(g.get("fill", "cloth"), {})
            if tone in g: sub[tone] = f"{name}__{g[tone]}"
            elif isinstance(pal, dict) and key in pal: sub[tone] = f"{name}__{g.get('fill', 'cloth')}.{key}"
        if g.get("over"): sub["over"] = [f"{name}_{x}" for x in g["over"]]
        OPS.apply(st, sub, oid); gids[g["id"]] = gid
    sash_items = []
    F = st.figures[fig]; J = F["joints"]; meta = F["meta"]
    for s in costume.get("sashes", []):
        sash_items += _sash_ops(st, oid, name, prefix, J, hu, s, costume, near=meta["rig"]["near"], yaw=float(meta["yaw"]["pelvis"]))
    head_yaw = float(meta["yaw"]["head"]) + float(op.get("head_turn", 0.0))
    roll = float(meta["angles"]["head"]) + 90.0 + float(op.get("head_roll", 0.0))
    head_name = name + "_head"
    rec = draw_head(st, op, oid, name=head_name, at=[float(J["head_c"][0]), float(J["head_c"][1])], h=hu, yaw=head_yaw, pitch=float(op.get("head_pitch", 0.0)), roll=roll, expression=op.get("expression"), gaze=op.get("gaze"), gaze_at=op.get("gaze_at"), hair=op.get("hair"), hair_over=op.get("hair_over"), exaggerate=op.get("exaggerate"), exceed=op.get("exceed"), ignore_corrections=op.get("ignore_corrections", ()), layer_prefix=prefix + "head.", light=op.get("light"), notch=[float(J["neck"][0]), float(J["neck"][1])], costume=costume_key, figure=fig)
    rec["garments"] = {k: v for k, v in gids.items()}; rec["sashes"] = sash_items; rec["body_build"] = body["build"]
    st.op_info = {"char_figure": name, "model": op["model"], "version": rec["version"], "head": head_name, "garments": gids}
    return rec


def _sash_ops(st, oid, name, prefix, J, hu, s, costume, near="r", yaw=0.0):
    """a sash tied at one hip, from the figure's joints: a band around the waist-hip line and a tail hanging from the knot on the character's "side" hip. The knot follows that hip, so the sash is on the correct side from the front and the back, and when that hip is on the far side at a side view the knot and tail are hidden behind the body. Its colour is the costume's"""
    import ops as OPS
    pal = costume.get("palette") or {}; col = pal.get(s.get("fill", "sash"), "#c8283f"); c = col if isinstance(col, str) else col["base"]; dk = col["shadow"] if isinstance(col, dict) else c
    wa, pel = np.asarray(J["waist"]), np.asarray(J["pelvis"])
    knot_side = s.get("side", "r"); hip_k = np.asarray(J["hip_n"] if knot_side == near else J["hip_f"]); hip_o = np.asarray(J["hip_f"] if knot_side == near else J["hip_n"])
    c0 = wa + (pel - wa) * float(s.get("at", .62)); ax = hip_k - hip_o; L = float(np.linalg.norm(ax)); ax = ax / L if L > 1e-3 else np.array([1.0, 0.0]); hw = max(L * .5 * 1.28, hu * .42)
    down = pel - wa; down = down / (np.linalg.norm(down) + 1e-6); bh = hu * float(s.get("band", .26))
    a = c0 - ax * hw - down * bh * .5; b = c0 + ax * hw - down * bh * .5; c_ = c0 + ax * hw + down * bh * .5; d = c0 - ax * hw + down * bh * .5
    pts = lambda P_: [[round(float(v), 2) for v in p] for p in P_]
    ids = [f"{name}_sash_{s['id']}"]
    OPS.apply(st, {"op": "shape", "layer": prefix + "costume", "id": ids[0], "shape": {"type": "poly", "points": pts((a, b, c_, d))}, "fill": c}, oid)
    hidden = knot_side != near and 60 <= abs(yaw) <= 120     # the knot hip has rounded the body
    if hidden: return ids
    knot = c0 + ax * hw * .78 + down * bh * .15; tl = float(s.get("tail", 1.7)) * hu
    tip_l = knot + down * tl + ax * hu * .1; tip_r = tip_l + ax * hu * .22
    ids.append(f"{name}_sash_{s['id']}_tail")
    OPS.apply(st, {"op": "shape", "layer": prefix + "costume", "id": ids[1], "shape": {"type": "poly", "points": pts((knot - ax * hu * .12, knot + ax * hu * .12, tip_r, tip_l))}, "fill": dk}, oid)
    th = np.linspace(0, 2 * math.pi, 13)[:-1]
    OPS.apply(st, {"op": "shape", "layer": prefix + "costume", "id": f"{name}_sash_{s['id']}_knot", "shape": {"type": "poly", "points": pts([knot + hu * .14 * np.array([math.cos(t), math.sin(t) * .8]) for t in th])}, "fill": c}, oid)
    return ids


# ------------------------------------------------------------------------------------------- measurement of a drawn head
def _head_xy(p, at, h, roll):
    a = math.radians(-roll); c, s = math.cos(a), math.sin(a); v = np.asarray(p, float) - np.asarray(at, float)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c], axis=-1) / float(h)


def _find(st, iid):
    try: return st.find_item(iid)[1]
    except Exception: return None


def _gxy(st, iid, at, h, roll):
    """an item's geometry in head units: (bounds, polygon) or None"""
    it = _find(st, iid)
    if it is None: return None
    g = SC.item_geom(it)
    if g is None or g.is_empty: return None
    g2 = affinity.affine_transform(g, _affine(at, h, roll))
    return g2.bounds, g2


def _affine(at, h, roll):
    a = math.radians(-roll); c, s = math.cos(a), math.sin(a); k = 1.0 / float(h)
    ax, ay = float(at[0]), float(at[1])
    return [c * k, -s * k, s * k, c * k, -(c * ax - s * ay) * k, -(s * ax + c * ay) * k]


def _nodes(it):
    cv = it.get("curve") or it.get("spec", {}).get("shape")
    out = {}
    for sp in (cv or {}).get("subpaths", []) if isinstance(cv, dict) else []:
        for n in sp.get("nodes", []):
            if isinstance(n, dict) and "id" in n: out[n["id"]] = n["p"]
    return out


def _colour(it):
    ps = it.get("pieces") if it else None
    if not ps: return None
    a = max(ps, key=lambda p_: p_[0].area); return a[1]


HAIR_PREFIXES = ("hm_", "lk_")


def hair_geom(st, name, at, h, roll):
    """the drawn hair as a shape: every mass and lock the head has now (an edit or a deletion changes it)"""
    gs = []; ids = []
    for L in st.layers:
        for it in L.items:
            i = it.get("id", "")
            if not isinstance(i, str) or not i.startswith(name + "_"): continue
            p = i[len(name) + 1:]
            if any(p.startswith(x) for x in HAIR_PREFIXES):
                g = SC.item_geom(it)
                if g is not None and not g.is_empty: gs.append(affinity.affine_transform(g, _affine(at, h, roll))); ids.append(p)
    if not gs: return None, []
    return unary_union(gs).buffer(.002).buffer(-.002), ids


def measure(st, name):
    """landmarks of a drawn head in head units (x + image right, y + down; head centre origin; roll removed), read from the items as they stand now. Keys absent from a view are absent here"""
    forms = st.portraits[name]["forms"]; at, h, roll = forms["at"], float(forms["H"]), float(forms.get("roll", 0.0))
    out = {}
    face = _find(st, f"{name}_face")
    if face is not None:
        n = _nodes(face); yaw = float(forms.get("yaw", 0.0))
        far, near = ("l", "r") if yaw < 0 else ("r", "l")     # construct.HeadForm names outline points near/far of the viewer; the landmark names are image left/right so a table entry means the same side at every yaw
        for key, nid in (("crown", "crown"), ("chin", "chin"), (f"cheek_{far}", "chk_f"), (f"cheek_{near}", "chk_n"), (f"jaw_{far}", "lw_f"), (f"jaw_{near}", "lw_n")):
            if nid in n: out[key] = _head_xy(n[nid], at, h, roll).tolist()
        fg = _gxy(st, f"{name}_face", at, h, roll)
        if fg: out["_face_poly"] = fg[1]
    for side in ("l", "r"):
        e = _gxy(st, f"{name}_eye_{side}", at, h, roll)
        if e:
            b = e[0]; out[f"eye_{side}"] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; out[f"eye_{side}_w"] = b[2] - b[0]
        br = _gxy(st, f"{name}_brow_{side}", at, h, roll)
        if br: b = br[0]; out[f"brow_{side}"] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
    for p in ("nose_tip", "nose_nostril", "nose_shade"):      # the first item this view draws; the shade alone flips side at yaw 0, which measured as a jump
        g_ = _gxy(st, f"{name}_{p}", at, h, roll)
        if g_:
            b = g_[0]; out["nose"] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; out["_nose_src"] = [p]; break
    for p in ("mouth_line", "mouth_int", "lip_lower"):
        m = _gxy(st, f"{name}_{p}", at, h, roll)
        if m:
            b = m[0]; out["mouth"] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; out["mouth_w"] = b[2] - b[0]; out["_mouth_src"] = p; break
    return out


def colours(st, name):
    out = {}
    for key, part in (("iris", "iris_l"), ("iris_r", "iris_r"), ("hair", "hm_cap"), ("hair_back", "hm_back_m"), ("skin", "face"), ("lip", "lip_lower"), ("brow", "brow_l")):
        c = _colour(_find(st, f"{name}_{part}"))
        if c: out[key] = c
    return out


COLOUR_KEYS = {"iris": ("iris",), "iris_r": ("iris",), "hair": ("hair",), "hair_back": ("hair", "hair_dk"), "skin": ("skin",), "lip": ("lip",), "brow": ("brow",)}


def _de(a, b):
    return float(np.linalg.norm(pen.lab(np.array(pen._hex(a))) - pen.lab(np.array(pen._hex(b)))))


def predict(tables, yaw, pitch):
    """the approved table interpolated at (yaw, pitch): each landmark bilinear over the grid cell, using only corners where it exists (the far eye is simply absent past the turn)"""
    yaws = tables["yaw_grid"]; pitches = tables["pitch_grid"]; T = tables["landmarks"]
    y = max(yaws[0], min(yaws[-1], yaw)); p = max(pitches[0], min(pitches[-1], pitch))
    i = max(0, min(int(np.searchsorted(yaws, y, side="right")) - 1, len(yaws) - 2)); j = max(0, min(int(np.searchsorted(pitches, p, side="right")) - 1, len(pitches) - 2))
    ty = (y - yaws[i]) / (yaws[i + 1] - yaws[i]) if len(yaws) > 1 else 0.0; tp = (p - pitches[j]) / (pitches[j + 1] - pitches[j]) if len(pitches) > 1 else 0.0
    cells = {}
    for ii, wy in ((i, 1 - ty), (i + 1, ty)):
        for jj, wp in ((j, 1 - tp), (j + 1, tp)):
            if ii < len(yaws) and jj < len(pitches): cells[f"{yaws[ii]}:{pitches[jj]}"] = wy * wp
    keys = set()
    for c, w in cells.items():
        if w > 1e-6: keys |= {k for k in T[c] if not k.startswith("_")}
    out = {}; partial = []
    for k in keys:
        vals = [(T[c][k], w) for c, w in cells.items() if w > 1e-6 and k in T[c]]
        wsum = sum(w for _, w in vals)
        if wsum < .6: continue      # most of the cell does not have this landmark: do not invent it
        if wsum < 1 - 1e-6: partial.append(k)       # it exists at only some corners (the far eye leaves between 65 and 70): compare it if drawn, do not require it
        out[k] = (sum(w * np.asarray(v, float) for v, w in vals) / wsum).tolist()
    nsrc = {tuple(T[c].get("_nose_src") or ()) for c, w in cells.items() if w > 1e-6}
    if len(nsrc) > 1 and "nose" in out: del out["nose"]      # the nose changes construction here (tip -> nostril -> contour): no fair prediction for this cell
    out["_partial"] = partial
    return out


def nearest_yaw_entry(tables_list, yaw):
    """the silhouette entry nearest the view, on the same side of front: the hair construction chooses its near side from the sign of the yaw, so a head at -3 is not comparable with one at +3"""
    same = [e for e in tables_list if e["yaw"] * yaw >= 0]
    return min(same or tables_list, key=lambda e: abs(e["yaw"] - yaw))


def _poly_from(points):
    pg = Polygon(points).buffer(0)
    return pg if not pg.is_empty else None


def _iou(a, b):
    i = a.intersection(b).area; u = a.union(b).area
    return float(i / u) if u > 0 else 0.0


def _r(v):
    return round(float(v), 4)


def _drive(group_key, c):
    """how strongly the expression's controls legitimately move this landmark group, 0..1"""
    c = c or {}
    return float({"brow": max(abs(c.get("brow_in", 0)), abs(c.get("brow_out", 0)), c.get("brow_furrow", 0)), "mouth": max(abs(c.get("smile", 0)), c.get("mouth_open", 0), c.get("mouth_round", 0), c.get("jaw_drop", 0)), "mouth_w": max(abs(c.get("smile", 0)), abs(c.get("mouth_w", 0)), c.get("mouth_round", 0), c.get("mouth_open", 0)),
                  "eye": max(abs(c.get("lid_up", 0)), c.get("squint", 0), c.get("lid_low", 0)), "chin": c.get("jaw_drop", 0), "jaw": c.get("jaw_drop", 0), "cheek": max(c.get("cheek", 0), c.get("jaw_drop", 0) * .4)}.get(group_key, 0.0))


def _widen(group_key, tol, controls):
    """an expression legitimately moves these landmarks: widen the tolerance by the driving controls (gains in EXPR_WIDEN)"""
    return tol * (1 + EXPR_WIDEN.get(group_key, 0.0) * _drive(group_key, controls))


def _ex_keys(key, inst):
    """the exaggerated keys that deliberately move this landmark: tolerance opens by the size of the exaggeration"""
    ex = inst.get("exaggerate") or {}
    return [k for k in ex if (k.startswith("eye") and key.startswith("eye")) or (k.startswith("jaw") and key.startswith(("jaw", "chin"))) or (k.startswith("mouth") and key.startswith("mouth")) or (k.startswith("brow") and key.startswith("brow"))]


def compare(st, name, mv=None, approved=None, inst=None):
    """identity of one drawn head against a model version's approved tables. Returns the report (problems + numbers); the comparison version is the one the instance was drawn from unless `mv` is given"""
    inst = inst or st.char_instances[name]
    mv = mv or model_version(st, inst["model"], inst["version"])
    approved = approved or approved_of(mv)
    probs = []; report = dict(instance=name, model=inst["model"], compared_version=mv["version"], drawn_version=inst["version"], yaw=inst["yaw"], pitch=inst["pitch"], back=inst.get("back", False))
    P = lambda code, detail, fix, sev="FAIL", **kw: probs.append(dict(code=code, where=name, detail=detail, fix=fix, severity=sev, **kw))
    if mv["sha"] != inst["sha"] and mv["version"] == inst["version"]: P("CHAR_MODEL_SHA", f"the drawing recorded model sha {inst['sha']}, the declared version is {mv['sha']}", "versions are immutable: declare the version it was drawn from")
    latest = max(st.charmodels[inst["model"]])
    if inst["version"] != latest: report["newer_version_exists"] = latest
    if not approved:
        P("CHAR_NO_APPROVED", "this model version has no approved tables to compare with", "approve the model (charmodel.approve) before relying on identity checks", "WARN")
        report["result"] = "UNMEASURED"; report["problems"] = probs; return report, probs
    h = inst["h"]; at = inst["at"]
    eff = effective(mv["def"])
    # ---- corrections still honoured
    for cid in inst.get("ignored_corrections", []): P("CHAR_CORRECTION_LOST", f"correction '{cid}' was left out of this drawing", "draw without ignore_corrections: corrections must persist", "FAIL", correction=cid)
    if inst.get("back"):
        _check_hair(st, name, inst, approved, P, report, eff); _check_colours(st, name, inst, eff, approved, P, report, hair_only=True); _finish(st, inst, eff, approved, P, report); return _end(report, probs)
    M = measure(st, name)
    tab = approved["tables"]; pred = predict(tab, inst["yaw"], inst["pitch"])
    controls = inst.get("controls") or {}
    worst = {}; residuals = {}
    for key, want in pred.items():
        gk = GROUP_TOL.get(key)
        if gk is None: continue
        if key not in M:
            closed = float(controls.get("closed_happy", 0)) > .4 or float(controls.get("lid_up", 0)) < -.55
            if key in pred["_partial"]: continue
            if key in ("eye_l", "eye_r") and closed: continue       # a closed lid has no eye-white shape to measure; the opening is not identity
            if key in ("eye_l", "eye_r", "brow_l", "brow_r", "mouth"): P("CHAR_LANDMARK_MISSING", f"{key} exists in the model at this view but is not in the drawing", f"redraw {name}: the head has lost a feature", "FAIL", landmark=key)
            continue
        have = M[key]
        r = abs(float(have) - float(want)) if not isinstance(want, list) else float(np.linalg.norm(np.asarray(have) - np.asarray(want)))
        t = _widen(gk, TOL[gk], controls)
        if _ex_keys(key, inst): t = t * (1 + 3.0 * max(abs(float(inst["exaggerate"][k]) - 1.0) for k in _ex_keys(key, inst)) * 4)
        ratio = r / t
        residuals[key] = {"residual": _r(r), "tol": _r(t), "ratio": _r(ratio), "want": [_r(v) for v in want] if isinstance(want, list) else _r(want), "have": [_r(v) for v in have] if isinstance(have, list) else _r(have)}
        for g, ks in GROUPS.items():
            if key in ks: worst[g] = max(worst.get(g, 0.0), ratio)
    report["residuals"] = residuals; report["group_ratio"] = {k: _r(v) for k, v in worst.items()}
    for g, ratio in worst.items():
        if ratio >= WARN_RATIO:
            ks = [k for k in GROUPS[g] if k in residuals and residuals[k]["ratio"] >= WARN_RATIO]
            detail = "; ".join(f"{k}: off by {residuals[k]['residual']:.3f} H (tolerance {residuals[k]['tol']:.3f})" for k in ks)
            P("CHAR_PROPORTION_DRIFT", f"{g} disagrees with the approved model at this view (yaw {inst['yaw']:.0f}): {detail}", "this is not a head turn: the construction at this view differs from the model. Re-draw from the model, or approve a new version if the change is intended", "FAIL" if ratio >= FAIL_RATIO else "WARN", group=g, keys=ks, ratio=_r(ratio))
    # free-fit check: does the drawn head look like the claimed view at all?
    fit = _fit_yaw(M, tab, inst["pitch"])
    if fit is not None:
        report["fit_yaw"] = fit
        if abs(fit - inst["yaw"]) > 16 and abs(inst["yaw"]) < 80: P("CHAR_VIEW_MISMATCH", f"the head is recorded at yaw {inst['yaw']:.0f} but its eyes and nose fit yaw {fit:.0f} best", "the head turn in the drawing and in its spec disagree", "WARN")
    # invariants read from the drawing alone: the vertical landmark spacing does not change with yaw
    tinv = approved.get("invariants") or {}
    # face silhouette
    fp = M.get("_face_poly"); ref = nearest_yaw_entry(tab["face_silhouettes"], inst["yaw"]) if tab.get("face_silhouettes") else None
    if fp is not None and ref is not None and abs(ref["yaw"] - inst["yaw"]) <= 5 and abs(inst["pitch"]) <= 2 and float(controls.get("jaw_drop", 0)) < .05:
        iou = _iou(fp, _poly_from(ref["poly"])); report["face_iou"] = _r(iou)
        if iou < FACE_IOU_WARN: P("CHAR_FACE_SILHOUETTE", f"the face outline matches the model at this view at IoU {iou:.2f}", "the head shape has changed", "FAIL" if iou < FACE_IOU_FAIL else "WARN", iou=_r(iou))
    _check_hair(st, name, inst, approved, P, report, eff)
    _check_colours(st, name, inst, eff, approved, P, report)
    _check_features(st, name, inst, P, report)
    _finish(st, inst, eff, approved, P, report)
    return _end(report, probs)


def _fit_yaw(M, tab, pitch):
    """which view best explains the eyes and nose alone (a free fit, independent of what the spec claims)"""
    keys = [k for k in ("eye_l", "eye_r", "nose", "mouth") if k in M]
    if len(keys) < 2: return None
    best = (1e9, None)
    for y in np.arange(-90, 91, 5.0):
        p = predict(tab, float(y), pitch); r = [np.linalg.norm(np.asarray(M[k]) - np.asarray(p[k])) for k in keys if k in p]
        if len(r) >= 2 and float(np.mean(r)) < best[0]: best = (float(np.mean(r)), float(y))
    return best[1]


def _check_hair(st, name, inst, approved, P, report, eff=None):
    want_style = ((eff or {}).get("hairstyles") or {}).get(inst["hair"], {}).get("style"); drawn_style = (st.portraits[name]["spec"].get("hair") or {}).get("style")
    if want_style and drawn_style and want_style != drawn_style: P("CHAR_HAIRSTYLE_LOST", f"drawn with hair style '{drawn_style}'; the model's '{inst['hair']}' is '{want_style}'", "draw the model's hairstyle or declare a variant", "FAIL", drawn=drawn_style, want=want_style)
    silh = (approved.get("hair_silhouettes") or {}).get(inst["hair"]); masses = (approved.get("hair_masses") or {}).get(inst["hair"])
    hg, ids = hair_geom(st, name, inst["at"], inst["h"], inst["roll"])
    report["hair"] = dict(variant=inst["hair"], n_parts=len(ids))
    if hg is None:
        P("CHAR_HAIRSTYLE_LOST", f"no hair items remain on '{name}'; the model's hairstyle is '{inst['hair']}'", "the hair has been removed: re-draw it", "FAIL"); return
    if masses:
        have = {p[3:] for p in ids if p.startswith("hm_")}
        lost = sorted(m for m in masses if m not in have)
        report["hair"]["lost_masses"] = lost
        if len(lost) > max(1, len(masses) // 3): P("CHAR_HAIRSTYLE_LOST", f"hair masses of '{inst['hair']}' are missing: {lost}", "the hairstyle changed or was deleted: re-draw from the model", "FAIL", lost=lost)
    if silh and abs(inst.get("pitch", 0)) <= 12 and abs(inst.get("roll", 0)) <= 5 and not inst.get("relaxed_hair") and abs(inst["yaw"]) <= 90:     # roll: long hair hangs world-down, so a rolled head has a different head-frame outline; the masses and the style name above still apply
        ref = nearest_yaw_entry(silh, inst["yaw"])
        if abs(ref["yaw"] - inst["yaw"]) <= 5:
            pg = _poly_from(ref["poly"]); iou = _iou(hg, pg); report["hair"]["iou"] = _r(iou); report["hair"]["ref_yaw"] = ref["yaw"]
            if iou < IOU_WARN: P("CHAR_HAIR_SILHOUETTE", f"hair silhouette matches the model at yaw {ref['yaw']} only at IoU {iou:.2f}", "the hairstyle does not match the model at this view: restore the style, or declare a hairstyle variant", "FAIL" if iou < IOU_FAIL else "WARN", iou=_r(iou))


def _check_colours(st, name, inst, eff, approved, P, report, hair_only=False):
    pal = dict((eff.get("system") or {}).get("palette") or {}, **(eff.get("palette") or {}))
    have = colours(st, name); report["colours"] = {}
    want = dict(approved.get("colours") or {}, **((approved.get("colours_by_hair") or {}).get(inst.get("hair")) or {}))
    for key, c in have.items():
        if hair_only and not key.startswith("hair"): continue
        w = want.get(key)
        if w is None:
            ks = [k for k in COLOUR_KEYS.get(key, ()) if k in pal]
            if not ks: continue
            w = pal[ks[0]]
        d = _de(c, w); report["colours"][key] = dict(have=c, want=w, de=_r(d))
        if d >= COLOUR_WARN: P("CHAR_COLOUR_DRIFT", f"{key} is {c} but the model has {w} (deltaE {d:.1f})", f"this character's {key} colour is part of the model: restore it, or approve a new version", "FAIL" if d >= COLOUR_FAIL else "WARN", key=key, deltaE=_r(d))
    if "iris" in have and "iris_r" in have and _de(have["iris"], have["iris_r"]) > COLOUR_WARN and "iris" in want:
        P("CHAR_COLOUR_DRIFT", f"the two irises differ: {have['iris']} and {have['iris_r']}", "both eyes are the model's iris colour", "FAIL", key="iris_mismatch")


def _check_features(st, name, inst, P, report):
    out = []
    for f in inst.get("features", []):
        if not f.get("visible"): out.append(dict(id=f["id"], state="not_visible")); continue
        it = _find(st, f["item"]); ok = it is not None
        if not ok: P("CHAR_FEATURE_MISSING", f"distinguishing feature '{f['id']}' ({f['kind']}) should be visible at this view and is not drawn", "add it back: distinguishing features are part of the model", "FAIL", feature=f["id"]); out.append(dict(id=f["id"], state="missing")); continue
        g = SC.item_geom(it); cx = g.centroid; e = f.get("expected"); d = float(np.hypot(cx.x - e[0], cx.y - e[1])) / inst["h"]
        out.append(dict(id=f["id"], state="ok", moved=_r(d)))
        if d > .025: P("CHAR_FEATURE_MOVED", f"feature '{f['id']}' is {d:.3f} H from its place on the head at this view", "features sit at fixed places on the character (never mirror them): redraw it", "FAIL" if d > .06 else "WARN", feature=f["id"], moved=_r(d))
    report["features"] = out


def _finish(st, inst, eff, approved, P, report):
    name = inst["id"]
    for o in inst.get("exaggeration_over", []): P("CHAR_EXAGGERATION_OVER", f"exaggeration {o['key']} = {o['value']} is outside the model's bounds {o['bounds']}: logged exception ({inst.get('exceed')})", "keep it inside the bounds unless the exception is intended", "WARN", key=o["key"])
    for v in inst.get("expression_viol", []): P("CHAR_EXPRESSION_RANGE", f"expression outside {inst['model']}'s range: {v}, logged exception ({inst.get('exceed')})", "keep to the model's range unless the exception is intended", "WARN", **{k: v[k] for k in v if k in ("kind", "emotion", "control")})
    for c in eff.get("corrections", []):
        cc = c.get("verify")
        if not cc or c["id"] in inst.get("ignored_corrections", []): continue
        if "landmark" in cc and not inst.get("back"):
            have = measure(st, name).get(cc["landmark"])
            if have is None: continue
            ylo, yhi = cc.get("yaws", (-90, 90))
            if not ylo <= inst["yaw"] <= yhi: continue
            v = float(have[cc["axis"]]) if isinstance(have, list) else float(have)
            if abs(v - float(cc["value"])) > float(cc.get("tol", .02)): P("CHAR_CORRECTION_LOST", f"correction '{c['id']}' ({c['note']}): {cc['landmark']} measures {v:.3f}, the correction fixed it at {cc['value']}", "the correction must persist: re-draw from the current model version", "FAIL", correction=c["id"])
        elif "palette" in cc:
            k = cc["palette"]; c1 = colours(st, name).get(k)
            if c1 and _de(c1, cc["hex"]) > COLOUR_WARN: P("CHAR_CORRECTION_LOST", f"correction '{c['id']}' ({c['note']}): {k} is {c1}, the correction set {cc['hex']}", "the correction must persist", "FAIL", correction=c["id"])
        elif "feature" in cc and not inst.get("back"):
            f = next((x for x in inst.get("features", []) if x["id"] == cc["feature"]), None)
            if f is None or (f.get("visible") and _find(st, f["item"]) is None): P("CHAR_CORRECTION_LOST", f"correction '{c['id']}' ({c['note']}): feature '{cc['feature']}' is gone", "the correction must persist", "FAIL", correction=c["id"])
    if inst.get("figure"): _check_body(st, inst, approved, P, report)


def _end(report, probs):
    sev = [p["severity"] for p in probs]
    report["result"] = "FAIL" if "FAIL" in sev else ("WARN" if "WARN" in sev else "PASS")
    report["problems"] = probs
    return report, probs


def body_ratios(F):
    J = F["meta"]["rig"]["joints3d"]; hu = float(F["meta"]["hu"]); d = lambda a, b: float(np.linalg.norm(np.asarray(J[a]) - np.asarray(J[b]))) / hu
    out = {"shoulder_w": d("sh_l", "sh_r"), "hip_w": d("hip_l", "hip_r"), "thigh": d("hip_l", "kn_l"), "calf": d("kn_l", "an_l"), "upper_arm": d("sh_l", "el_l"), "forearm": d("el_l", "wr_l"), "torso": d("pelvis", "neck")}
    for k, v in (F["meta"]["rig"].get("surface") or {}).items():     # the widths: builds can share a skeleton and differ only here
        if isinstance(v, (int, float)): out[f"surface_{k}"] = float(v)
    return out


def _check_body(st, inst, approved, P, report):
    F = st.figures.get(inst["figure"]); want = (approved.get("body") or {}).get("ratios")
    if F is None: P("CHAR_BODY_MISSING", f"figure {inst['figure']} is gone", "redraw the figure", "FAIL"); return
    if want:
        got = body_ratios(F); diff = {k: _r(abs(got[k] - want[k])) for k in want if k in got}; bad = {k: v for k, v in diff.items() if v > BODY_TOL}
        report["body"] = dict(diff=diff)
        if bad: P("CHAR_BODY_DRIFT", f"body proportions differ from the model: {bad} (heads)", "the figure was drawn with a different build or scale: use the model's body", "FAIL" if max(bad.values()) > 2 * BODY_TOL else "WARN", keys=sorted(bad))
    # costume: every garment of the costume is present and its colour is the model's
    mv = model_version(st, inst["model"], inst["version"]); eff = effective(mv["def"]); cos = (eff.get("costumes") or {}).get(inst.get("costume") or "default", {})
    report["costume"] = dict(variant=inst.get("costume"), garments={})
    for g in cos.get("garments", []):
        gid = (inst.get("garments") or {}).get(g["id"]); it = _find(st, gid) if gid else None
        if it is None: P("CHAR_COSTUME_MISSING", f"garment '{g['id']}' of costume '{inst.get('costume')}' is missing", "draw the costume", "FAIL", garment=g["id"]); continue
        c = _colour(it); pal = (cos.get("palette") or {}).get(g.get("fill", "cloth")); w = pal if isinstance(pal, str) else (pal or {}).get("base")
        if c and w:
            d = _de(c, w); report["costume"]["garments"][g["id"]] = dict(have=c, want=w, de=_r(d))
            if d >= COLOUR_FAIL: P("CHAR_COSTUME_COLOUR", f"garment '{g['id']}' is {c}, the model's costume has {w} (deltaE {d:.1f})", "restore the costume colour or declare a costume variant", "FAIL", garment=g["id"], deltaE=_r(d))
    for s in cos.get("sashes", []):
        sid = f"{inst['id'].rsplit('_head', 1)[0]}_sash_{s['id']}"; it = _find(st, sid)
        if it is None: P("CHAR_COSTUME_MISSING", f"sash '{s['id']}' is missing", "draw the costume", "FAIL", garment=s["id"]); continue
        pal = (cos.get("palette") or {}).get(s.get("fill", "sash")); w = pal if isinstance(pal, str) else (pal or {}).get("base"); c = _colour(it)
        if c and w and _de(c, w) >= COLOUR_FAIL: P("CHAR_COSTUME_COLOUR", f"sash is {c}, the model has {w}", "restore the sash", "FAIL", garment=s["id"])


def check_all(st):
    """every instance in the document against the version it was drawn from"""
    probs = []; reports = {}
    for name, inst in getattr(st, "char_instances", {}).items():
        if name not in getattr(st, "portraits", {}): continue
        r, p = compare(st, name, inst=inst); reports[name] = r; probs += p
    return reports, probs


# ------------------------------------------------------------------------------------------- approval: build the tables by drawing the definition
def approve(defn, yaw_grid=None, pitch_grid=None, silh_yaws=None, verbose=False):
    """measure the definition from the engine's own drawing: landmark tables over the grid, face and hair silhouettes per yaw for every hairstyle, key colours and body ratios. Returns the approved block"""
    import ops as OPS
    from core import Doc
    yaws = list(yaw_grid or YAW_GRID); pitches = list(pitch_grid or PITCH_GRID); silh = list(silh_yaws if silh_yaws is not None else (SILH_YAWS if yaw_grid is None else yaws))
    tmp = tempfile.mkdtemp(prefix="easel_charmodel_"); hairs = sorted(defn.get("hairstyles") or {"default": {}})
    try:
        store = new_store(defn); mv = store["versions"][0]
        d = Doc.create(os.path.join(tmp, "tab"), 360, 360, 1, 3)
        d.append({"op": "char_model", "name": store["name"], "version": 1, "sha": mv["sha"], "def": mv["def"]})
        names = {}
        i = 0
        for y in yaws:
            for p in pitches:
                n = f"t{i}"; i += 1; names[(y, p)] = n
                d.append({"op": "char_draw", "model": store["name"], "id": n, "at": [180, 180], "h": 100, "yaw": y, "pitch": p, "layer_prefix": f"{n}."})
        silh_names = {}
        for hk in hairs:
            for y in silh:
                n = f"s{i}"; i += 1; silh_names[(hk, y)] = n
                d.append({"op": "char_draw", "model": store["name"], "id": n, "at": [180, 180], "h": 100, "yaw": y, "pitch": 0, "hair": hk, "layer_prefix": f"{n}."})
        st = d.state()
        T = {}; face_sil = []
        for (y, p), n in names.items():
            M = measure(st, n)
            fp = M.pop("_face_poly", None)
            T[f"{y}:{p}"] = {k: v for k, v in M.items()}
            if p == 0 and fp is not None: face_sil.append({"yaw": y, "poly": _simplify(fp)})
        hair_sil = {h: [] for h in hairs}; masses = {}; cols_h = {}
        for (hk, y), n in silh_names.items():
            if y == min(silh, key=abs): cols_h[hk] = colours(st, n)
            hg, ids = hair_geom(st, n, [180, 180], 100, 0)
            if hg is not None: hair_sil[hk].append({"yaw": y, "poly": _simplify(hg)})
            masses.setdefault(hk, set()).update(p[3:] for p in ids if p.startswith("hm_"))
        # back of the head (hair only) and masses
        cols = colours(st, names[(0, 0)])
        out = {"tables": {"yaw_grid": yaws, "pitch_grid": pitches, "landmarks": T, "face_silhouettes": face_sil}, "hair_silhouettes": hair_sil, "hair_masses": {k: sorted(v) for k, v in masses.items()}, "colours": cols, "colours_by_hair": cols_h, "measured_from": {"engine_build": "build_head2", "h": 100}}
        # body ratios from a rest-pose figure
        if defn.get("body"):
            d2 = Doc.create(os.path.join(tmp, "body"), 300, 700, 1, 3)
            d2.append({"op": "palette", "colors": {"skin": {"base": "#e9c8ae", "shadow": "#c08b78"}, "ink": "#221b2a"}})
            d2.append({"op": "figure", "name": "a", "root": [150, 350], "hu": 50, "build": defn["body"]["build"], "style": defn["body"].get("style", "anime"), "layer": "pose", "rig": {}})
            out["body"] = {"ratios": body_ratios(d2.state().figures["a"])}
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _simplify(g, tol=.004):
    g = max(g.geoms, key=lambda x: x.area) if g.geom_type == "MultiPolygon" else g
    s = g.simplify(tol).exterior
    return [[round(float(x), 4), round(float(y), 4)] for x, y in s.coords]


# ------------------------------------------------------------------------------------------- model sheet
def sheet_ops(store, version=None, path=None, include_variants=True):
    """every drawing of a model sheet as op dicts. Rows: full figure turnaround (front, 3/4, side, back); head turnaround (front, 3/4 left and right, side, back); expression range; costume and hairstyle variants. Returns (ops, labels, (w, h), heights of the rows)"""
    v = get_version(store, version); eff = effective(v["def"]); name = store["name"]
    ops = [{"op": "palette", "colors": {"ink": "#221b2a", "skin": {"base": "#fbe2d0", "shadow": "#eab7a6", "line": "#a05a58"}}}, use_op(store, version, path=path)]
    cells = []
    def cell(lbl, x, y): cells.append(dict(label=lbl, x=x, y=y))
    W = 1240; hu = 54; H = 150; H2 = 112
    # ---- 1: full figures
    y0 = 58; row1 = y0 + hu * 8.3; turn = [("front", 0), ("3/4", 35), ("side", 90), ("back", 180)]
    for i, (lab, yaw) in enumerate(turn):
        x = 130 + 215 * i
        ops.append({"op": "char_figure", "model": name, "version": v["version"], "id": f"fig{i}", "root": [x, y0 + hu * 3.95], "hu": hu, "yaw": yaw})
        cell(f"figure {lab}", x, y0)
    cos2 = [c for c in sorted(eff.get("costumes") or {}) if c != "default"]
    for ci, c in enumerate(cos2[:1]):
        x = 130 + 215 * 4.1 + 220 * ci
        ops.append({"op": "char_figure", "model": name, "version": v["version"], "id": f"var_c{ci}", "root": [x, y0 + hu * 3.95], "hu": hu, "costume": c, "yaw": 20})
        cell(f"costume: {c}", x, y0)
    # ---- 2: heads
    y1 = row1 + 175; turns = [("front", 0), ("3/4 r", 35), ("3/4 l", -35), ("side", 90), ("back", 180)]
    for i, (lab, yaw) in enumerate(turns):
        x = 120 + 210 * i
        ops.append({"op": "char_draw", "model": name, "version": v["version"], "id": f"head{i}", "at": [x, y1], "h": H, "yaw": yaw})
        cell(f"head {lab}", x, y1 - H * .95)
    hairs = [h for h in sorted(eff.get("hairstyles") or {}) if h != "default"]
    for hi, hk in enumerate(hairs[:1]):
        x = 120 + 210 * 5
        ops.append({"op": "char_draw", "model": name, "version": v["version"], "id": f"var_h{hi}", "at": [x, y1], "h": H, "yaw": 20, "hair": hk})
        cell(f"hair: {hk}", x, y1 - H * .95)
    # ---- 3: expressions (a few of them 3/4 so the range is seen off the front)
    y2 = y1 + 365; ex = list((eff.get("expressions") or {}).get("sheet") or ["neutral", "joy", "anger", "sad", "surprise", "smug"]); pitch = 150
    for i, e in enumerate(ex):
        ix, iy = i % 8, i // 8; x = 90 + pitch * ix; y = y2 + iy * 230
        ops.append({"op": "char_draw", "model": name, "version": v["version"], "id": f"ex{i}", "at": [x, y], "h": H2, "expression": e, "yaw": 0 if i % 2 == 0 else 22})
        cell(str(e if isinstance(e, str) else e.get("emotion", "expr")), x, y - H2 * .95)
    y_end = y2 + (1 + (len(ex) - 1) // 8) * 230 + 70
    return ops, cells, (W, int(y_end) + 90)


def draw_sheet(store, out_png, version=None, path=None, ppu=2):
    """render the model sheet to a PNG with labels and a palette strip, and return the document, its state and each cell's identity report"""
    import look as LK
    from core import Doc
    from PIL import Image, ImageDraw
    ops, cells, size = sheet_ops(store, version, path)
    tmp = tempfile.mkdtemp(prefix="easel_sheet_")
    d = Doc.create(os.path.join(tmp, "sheet"), size[0], size[1], ppu, 3)
    for o in ops: d.append(o)
    st = d.state()
    LK.render_view(d, st, "full", out_png, side=max(size) * ppu)
    img = Image.open(out_png).convert("RGB"); dr = ImageDraw.Draw(img); f = LK._font(14 * ppu)
    v = get_version(store, version); eff = effective(v["def"])
    for c in cells: dr.text((c["x"] * ppu - 40, c["y"] * ppu - 18), c["label"], fill=(30, 26, 34), font=f)
    dr.text((14 * ppu, 8 * ppu), f"{store['name']}  v{v['version']}  sha {v['sha']}  model sheet (auto)", fill=(30, 26, 34), font=LK._font(18 * ppu))
    pal = dict((eff.get("system") or {}).get("palette") or {}, **(eff.get("palette") or {}))
    ys = (size[1] - 78) * ppu; fs = LK._font(12 * ppu)
    for i, k in enumerate(k for k in ("hair", "hair_lit", "iris", "iris_lit", "skin", "lip", "brow") if k in pal):
        x = (30 + 66 * i) * ppu; dr.rectangle([x, ys, x + 58 * ppu, ys + 26 * ppu], fill=pal[k], outline=(20, 20, 20)); dr.text((x, ys + 28 * ppu), k, fill=(30, 26, 34), font=fs)
    fx = ", ".join(f"{f['kind']} '{f['id']}'" for f in eff.get("features", [])) or "none"
    exr = eff.get("expressions") or {}
    dr.text((520 * ppu, ys), f"distinguishing: {fx}", fill=(30, 26, 34), font=fs)
    dr.text((520 * ppu, ys + 20 * ppu), f"expression range: {len(exr.get('allowed') or [])} names; intensity {(exr.get('intensity') or {}).get('default')}  costumes: {sorted(eff.get('costumes') or {})}  hair: {sorted(eff.get('hairstyles') or {})}", fill=(30, 26, 34), font=fs)
    for i, rule in enumerate(((eff.get("construction") or {}).get("rules") or [])[:2]): dr.text((520 * ppu, ys + (40 + 16 * i) * ppu), "rule: " + rule, fill=(30, 26, 34), font=fs)
    img.save(out_png)
    reports, probs = check_all(st)
    return d, st, reports, probs


def main(argv=None):
    """python charmodel.py build DEFS.json OUT_DIR [--small]   approve each definition and write OUT_DIR/<name>.model.json (the approved tables are measured, so this takes a minute per model)
    python charmodel.py sheet MODEL.json OUT.png"""
    import sys
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) >= 3 and a[0] == "build":
        with open(a[1]) as f: defs = json.load(f)
        out = []
        for name, defn in defs.items():
            defn = dict(defn, name=name); grid = dict(yaw_grid=[-90, -45, 0, 45, 90], pitch_grid=[0], silh_yaws=[0, 45]) if "--small" in a else {}
            store = new_store(defn, "first approval", approved=approve(defn, **grid))
            out.append(save(store, os.path.join(os.path.abspath(a[2]), f"{name}.model.json")))
        print(json.dumps({"tool": "charmodel.build", "models": out}))
    elif len(a) >= 3 and a[0] == "sheet":
        _d, _st, reports, _p = draw_sheet(load(a[1]), a[2])
        print(json.dumps({"tool": "charmodel.sheet", "png": a[2], "results": {k: r["result"] for k, r in reports.items()}}))
    else:
        print(json.dumps({"tool": "charmodel.help", "doc": main.__doc__.strip(), "problems": []})); return 0 if a[:1] in (["-h"], ["--help"], []) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
