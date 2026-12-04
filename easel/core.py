"""easel core: the document is a deterministic, append-only OP LOG; the canvas is a replay of it.

A document is a folder `NAME.easel/`:
  meta.json      {"easel": 1, "engine_level": 1, "w", "h", "ppu", "seed"}       canvas in drawing units; ppu = raster pixels per unit
  log.jsonl      one record per line {"id", "parent", "op": {...}}  (every branch; records form a tree)
  refs.json      {"head": "main", "branches": {"main": "<op id>" | null}}
  cache/         state snapshots keyed by the hash of the applied-op prefix (cheap resume across sessions)
  previews/ looks/ exports/   generated PNG/SVG/PSD (safe to delete; everything is reproducible from the log)

Undo never rewrites history: `undo` appends {"op": "undo", "target": ID}; replay skips undone ops ("redo" restores).
Branches are named pointers into the op tree (try variant A/B from any op, switch with checkout).

Replay stability: `meta.easel` is the file-format version (read and refused if newer than this engine). `meta.engine_level`
is written at `new` and read as 1 when absent; a fix that changes pixels is gated with `if st.engine_level >= N`, so
existing documents keep replaying identically. easel/golden/ pins the canvas hash of every example.
A torn last log line (crash during append) is tolerated and reported as Doc.torn; the next write moves it to log.torn.

Durability (phase 34): the log is fsynced before refs.json is replaced, and refs.json, meta.json and the snapshots are written
through a temp file and an atomic rename, so a process killed at any instant leaves a readable document. If it died after the log
write and before the refs write, the new op is an orphan record: `Doc.recover()` reports it and can pin it to a branch. Nothing is
ever deleted to recover. Doc.create builds in a side folder and renames it in whole, so a half-made document never exists.

Memory (phase 34): Layer.px stays a full numpy array to every caller, but an idle raster layer can be parked as a Tiles object
(core.Tiles: sparse 64-pixel tiles, exact bytes) and is unparked on first read. Only documents over RASTER_BUDGET_MB ever park.
"""
import copy, gzip, hashlib, itertools, json, os, pickle, re, sys, time, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
GAMES = os.path.dirname(TOOLS)
sys.path.append(os.path.join(TOOLS, "pen"))   # after easel: easel modules win name clashes (selftest)
import pen  # noqa: E402

LAYER_KINDS = ("raster", "vector", "fill", "shading", "guide", "reference", "group")
VECTOR_KINDS = ("vector", "fill", "shading", "guide")
NO_EXPORT = ("guide", "reference")
BLENDS = ("normal", "multiply", "screen", "overlay", "add", "soft_light", "darken", "lighten", "color", "erase", "behind")
CACHE_KEEP = 40
FORMAT_VERSION = 1      # meta.easel: the on-disk document format this engine reads and writes
ENGINE_LEVEL = 2        # meta.engine_level of new documents (golden and every older log replay at the level they were made with); bump when a gated pixel-changing fix lands
TILE = 64               # estimated: small enough that a stroke touches few tiles, large enough that 2k canvases stay under a thousand tiles
RASTER_BUDGET_MB = float(os.environ.get("EASEL_RASTER_BUDGET_MB", 1024))   # estimated: above this, least-recently-used buffers are parked as tiles
CHECKPOINT_SECONDS = 20.0   # estimated: how much replay work an interruption can cost at most (a snapshot is written at this interval during a long replay)


class BadOp(Exception):
    """bad input in an op: the op is NOT written to the log (exit 2). A diagnosed file problem also carries .code, .where and .path."""
    def __init__(self, msg, fix="", code=None, where=None, path=None):
        super().__init__(msg); self.fix = fix; self.code = code; self.where = where; self.path = path


# ===================================================================== crash-safe files
def fsync_dir(d):
    """make a rename in folder d durable (best effort: some filesystems refuse a directory fsync)"""
    try:
        fd = os.open(d, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    except OSError: pass


def atomic_write(path, data):
    """path holds the old bytes or the new bytes, never a mixture, whenever this process dies"""
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try: os.remove(tmp)
        except OSError: pass
        raise
    fsync_dir(os.path.dirname(os.path.abspath(path)))


def atomic_json(path, obj, **kw):
    atomic_write(path, json.dumps(obj, **kw).encode())


def _pid_alive(pid):
    try: os.kill(pid, 0)
    except ProcessLookupError: return False
    except OSError: return True
    return True


# ===================================================================== tiled raster storage
class Tiles:
    """an exact, sparse, tiled copy of an HxWx4 (or HxW) array: fixed 64-pixel tiles, all-zero tiles not stored, uniform tiles
    stored as one pixel. to_array() returns the same bytes (compared byte for byte, so -0.0 and any NaN payload survive)."""
    __slots__ = ("shape", "dtype", "tile", "blocks")

    def __init__(self, shape, dtype, tile=TILE):
        self.shape = tuple(shape); self.dtype = dtype; self.tile = int(tile); self.blocks = {}

    @staticmethod
    def from_array(a, tile=TILE):
        import numpy as np
        out = Tiles(a.shape, a.dtype.str, tile); T = out.tile; H, W = a.shape[:2]
        for y in range(0, H, T):
            for x in range(0, W, T):
                raw = a[y:y + T, x:x + T].tobytes()
                if raw.count(0) == len(raw): continue                          # a transparent tile costs nothing
                px = raw[:a.dtype.itemsize * (a.shape[2] if a.ndim > 2 else 1)]
                out.blocks[(y // T, x // T)] = (px,) if raw == px * (len(raw) // len(px)) else raw
        return out

    @property
    def nbytes(self): return sum(len(b) if isinstance(b, bytes) else len(b[0]) for b in self.blocks.values()) + 32 * len(self.blocks)

    def crop(self, x0=0, y0=0, x1=None, y1=None):
        """the window [x0, x1) x [y0, y1) as a new array, touching only the tiles it overlaps"""
        import numpy as np
        H, W = self.shape[:2]; x1 = W if x1 is None else x1; y1 = H if y1 is None else y1; T = self.tile
        out = np.zeros((y1 - y0, x1 - x0) + self.shape[2:], np.dtype(self.dtype))
        channels = self.shape[2:]
        for r in range(y0 // T, min((y1 - 1) // T + 1, (H + T - 1) // T)):
            for c in range(x0 // T, min((x1 - 1) // T + 1, (W + T - 1) // T)):
                b = self.blocks.get((r, c))
                if b is None: continue
                ty0, tx0 = r * T, c * T; th, tw = min(T, H - ty0), min(T, W - tx0)
                if isinstance(b, tuple):
                    t = np.broadcast_to(np.frombuffer(b[0], np.dtype(self.dtype)), (th, tw) + channels) if channels else np.frombuffer(b[0] * (th * tw), np.dtype(self.dtype)).reshape(th, tw)
                else: t = np.frombuffer(b, np.dtype(self.dtype)).reshape((th, tw) + channels)
                ax0, ay0 = max(tx0, x0), max(ty0, y0); ax1, ay1 = min(tx0 + tw, x1), min(ty0 + th, y1)
                out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = t[ay0 - ty0:ay1 - ty0, ax0 - tx0:ax1 - tx0]
        return out

    def to_array(self): return self.crop()

    def diff_bbox(self, a):
        """the bounding box (x0, y0, x1, y1) of what differs from array a, or None when nothing does (whole tiles are compared)"""
        if tuple(a.shape) != self.shape or a.dtype.str != self.dtype: return (0, 0, self.shape[1], self.shape[0])
        T = self.tile; H, W = self.shape[:2]; px = a.dtype.itemsize * (a.shape[2] if a.ndim > 2 else 1); bb = None
        for y in range(0, H, T):
            for x in range(0, W, T):
                raw = a[y:y + T, x:x + T].tobytes(); b = self.blocks.get((y // T, x // T))
                same = (raw.count(0) == len(raw)) if b is None else (raw == b if isinstance(b, bytes) else raw == b[0] * (len(raw) // px))
                if not same:
                    box = (x, y, min(x + T, W), min(y + T, H))
                    bb = box if bb is None else (min(bb[0], box[0]), min(bb[1], box[1]), max(bb[2], box[2]), max(bb[3], box[3]))
        return bb


# ===================================================================== read observation (see depend.py)
TRACE = None    # the set of resources the current root op has read, or None outside ops.apply


def trace_read(res):
    if TRACE is not None: TRACE.add(res)


class untraced:
    """with untraced(): reads inside are bookkeeping, not dependencies (a scan for a slot, the scene's own walk)"""
    def __enter__(self):
        global TRACE
        self.prev = TRACE; TRACE = None
    def __exit__(self, *a):
        global TRACE
        TRACE = self.prev


class TracedItems(list):
    """Layer.items: iterating or indexing it is a read of the layer's whole content. Code that only looks for a slot or an id
    goes through raw_items."""
    __slots__ = ("layer", "_ids", "_ids_n", "_volatile")
    def __init__(self, layer, it=()): super().__init__(it); self.layer = layer; self._ids = None; self._ids_n = -1; self._volatile = False
    def __reduce__(self): return (TracedItems, (self.layer, list(list.__iter__(self))))
    def __deepcopy__(self, memo):
        # a deep-copied layer is a cel in the making: h_cel renames its items in place, which no list method can see, so its id set is never cached
        out = TracedItems(self.layer, copy.deepcopy(list(list.__iter__(self)), memo)); out._volatile = True; return out
    def append(self, x):
        if self._ids is not None and self._ids_n != len(self): self._ids = None   # a mutation that went around this class (list.remove)
        list.append(self, x)
        if self._ids is not None: self._ids.add(x["id"]); self._ids_n = len(self)
    def ids(self):
        """the set of item ids in this list, cached (appends keep it; any change of length around it rebuilds it). Untraced: only bookkeeping looks here"""
        if self._volatile: return {it["id"] for it in list.__iter__(self)}
        if self._ids is None or self._ids_n != len(self):
            self._ids = {it["id"] for it in list.__iter__(self)}; self._ids_n = len(self)
        return self._ids
    def _invalidate(self): self._ids = None
    def remove(self, x): list.remove(self, x); self._invalidate()
    def insert(self, i, x): list.insert(self, i, x); self._invalidate()
    def extend(self, it): list.extend(self, it); self._invalidate()
    def pop(self, *a):
        v = list.pop(self, *a); self._invalidate(); return v
    def clear(self): list.clear(self); self._invalidate()
    def __setitem__(self, i, x): list.__setitem__(self, i, x); self._invalidate()
    def __delitem__(self, i): list.__delitem__(self, i); self._invalidate()
    def __iadd__(self, it): list.extend(self, it); self._invalidate(); return self
    def __iter__(self):
        if TRACE is not None: TRACE.add("content:" + self.layer)
        return list.__iter__(self)
    def __getitem__(self, i):
        if TRACE is not None: TRACE.add("content:" + self.layer)
        return list.__getitem__(self, i)
    def __reversed__(self):
        if TRACE is not None: TRACE.add("content:" + self.layer)
        return list.__reversed__(self)
    def __contains__(self, x):
        if TRACE is not None: TRACE.add("content:" + self.layer)
        return list.__contains__(self, x)


def raw_items(L): return list.__iter__(L.items)


class TracedDict(dict):
    """anchors, rulers, dolls: a key read is a named dependency"""
    __slots__ = ("kind",)
    def __init__(self, kind, *a, **k): super().__init__(*a, **k); self.kind = kind
    def __reduce__(self): return (TracedDict, (self.kind, dict(dict.items(self))))
    def __getitem__(self, k):
        if TRACE is not None: TRACE.add(f"{self.kind}:{k}")
        return dict.__getitem__(self, k)
    def get(self, k, d=None):
        if TRACE is not None: TRACE.add(f"{self.kind}:{k}")
        return dict.get(self, k, d)
    def __contains__(self, k):
        if TRACE is not None: TRACE.add(f"{self.kind}:{k}")
        return dict.__contains__(self, k)


class TracedPalette(pen.Palette):
    """a palette whose named colour reads are dependencies ('brass.shadow' reads pal:brass)"""
    def get(self, ref, tone="base"):
        if TRACE is not None and ref is not None and not ref.startswith("#"): TRACE.add("pal:" + ref.partition(".")[0])
        return super().get(ref, tone)


# ===================================================================== layers and state
_TICK = itertools.count(1)
_PICKLING = False           # True only while Doc.snapshot pickles a State


class Layer:
    def __init__(self, name, kind="vector", **kw):
        if kind not in LAYER_KINDS: raise BadOp(f"unknown layer kind '{kind}'", f"one of {', '.join(LAYER_KINDS)}")
        self.name = name; self.kind = kind
        self.blend = kw.get("blend", "normal"); self.opacity = float(kw.get("opacity", 1.0))
        self.visible = kw.get("visible", True); self.clip = kw.get("clip", False); self.lock_alpha = kw.get("lock_alpha", False)
        self.parent = kw.get("parent"); self.frame = kw.get("frame")
        self.export = kw.get("export", kind not in NO_EXPORT)
        self.palette_locked = kw.get("palette_locked", kind in ("fill", "vector", "shading"))
        self.draft = kw.get("draft", False)    # construction layer: visible, never exported, never a fill/check reference
        if self.draft: self.export = False
        self.mask = None            # float HxW 0..1 (raster res) or None
        self.items = []             # vector kinds: list of item dicts (TracedItems: reading it is observed)
        self._arr = None; self._tiles = None; self._tick = 0   # raster store: a live array, or Tiles while parked
        self.px = None              # raster kinds: premultiplied float32 HxWx4 (reading it is observed)
        self.meta = {}
        self.version = uuid.uuid4().hex  # new token on every change (render cache key)
        if self.blend not in BLENDS: raise BadOp(f"unknown blend '{self.blend}'", f"one of {', '.join(BLENDS)}")

    def touch(self): self.version = uuid.uuid4().hex

    @property
    def items(self): return self._items
    @items.setter
    def items(self, v): self._items = TracedItems(self.name, v)

    @property
    def _px(self):
        """the raster array, unobserved; a parked layer is rebuilt on the first read"""
        if self._arr is None and self._tiles is not None:
            self._arr = self._tiles.to_array(); self._tiles = None
        self._tick = next(_TICK)
        return self._arr
    @_px.setter
    def _px(self, v): self._arr = v; self._tiles = None

    @property
    def px(self):
        if TRACE is not None: TRACE.add("content:" + self.name)
        return self._px
    @px.setter
    def px(self, v): self._px = v

    def has_px(self): return self._arr is not None or self._tiles is not None

    def park(self):
        """swap a live raster for its exact tiled copy (no change to any read). -> bytes freed"""
        if self._arr is None: return 0
        n = self._arr.nbytes; self._tiles = Tiles.from_array(self._arr); self._arr = None
        return n - self._tiles.nbytes

    def __getstate__(self):
        d = dict(self.__dict__)
        if _PICKLING and d.get("_arr") is not None:   # a snapshot stores tiles, whatever is live; copy.copy never comes here
            d["_tiles"] = Tiles.from_array(d["_arr"]); d["_arr"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.__dict__.setdefault("_arr", None); self.__dict__.setdefault("_tiles", None); self.__dict__.setdefault("_tick", 0)

    def info(self):
        d = {"name": self.name, "kind": self.kind, "draft": getattr(self, "draft", False), "blend": self.blend, "opacity": self.opacity, "visible": self.visible,
             "clip": self.clip, "lock_alpha": self.lock_alpha, "parent": self.parent, "frame": self.frame, "export": self.export,
             "mask": self.mask is not None}
        if self.kind in VECTOR_KINDS: d["items"] = [it["id"] for it in self.items][:60]; d["n_items"] = len(self.items)
        if self.kind == "fill" and self.meta.get("regions"): d["regions"] = len(self.meta["regions"])
        return d


class State:
    def __init__(self, meta):
        self.w, self.h = float(meta["w"]), float(meta["h"]); self.ppu = float(meta.get("ppu", 2))
        self.seed = int(meta.get("seed", 1))
        self.engine_level = int(meta.get("engine_level", 1))   # gate for pixel-changing fixes; absent = level 1
        self.palette = {"ink": pen.DEFAULT_INK}; self.lock = True
        self.light = (-0.6, -0.8); self.weights = dict(pen.DEFAULT_WEIGHTS)
        self.layers = []; self.active = None; self.anchors = TracedDict("anchor"); self.rulers = TracedDict("ruler"); self.dolls = TracedDict("doll")
        self.timeline = None; self.frame = None
        self.notes = []; self.op_problems = []; self.op_info = {}; self.applied = 0
        self.entities = {}; self.links = {}; self.relations = []   # the semantic model (scene.py)
        self.scene_state = {"seq": 0, "seen": {}, "layer_ops": {}, "ops": {}}; self.scene_stack = []
        self.replaying = False   # True inside Doc.state: refusals of the semantic layer become WARNs, so a log always replays
        self._pal = None; self._palkey = None
        self.render_cache = {}

    def __getstate__(self):   # snapshots keep the document, not the render cache or the observation scratch space
        d = dict(self.__dict__); d["render_cache"] = {}; d.pop("_obs_fp", None); d.pop("raster_store", None); d.pop("_boxes", None); return d

    # reads of these scalars are observed; writes are found by depend.obs_end comparing before and after the op
    @property
    def light(self):
        if TRACE is not None: TRACE.add("light")
        return self._light
    @light.setter
    def light(self, v): self._light = v

    @property
    def weights(self):
        if TRACE is not None: TRACE.add("weights")
        return self._weights
    @weights.setter
    def weights(self, v): self._weights = v

    @property
    def active(self):
        if TRACE is not None: TRACE.add("active")
        return self._active
    @active.setter
    def active(self, v): self._active = v

    @property
    def frame(self):
        if TRACE is not None: TRACE.add("frame")
        return self._frame
    @frame.setter
    def frame(self, v): self._frame = v

    # ---- canvas
    @property
    def W(self): return int(round(self.w * self.ppu))
    @property
    def H(self): return int(round(self.h * self.ppu))

    # ---- palette (pen.Palette: named colours expanded to cel ramps)
    @property
    def pal(self):
        key = json.dumps([self.palette, self.lock], sort_keys=True)
        if self._palkey != key:
            self._pal = TracedPalette(self.palette, self.lock); self._palkey = key
        return self._pal

    def color(self, ref):
        """palette ref ('brass', 'brass.shadow', '#hex' already in the palette) -> hex; problems recorded"""
        if ref is None: return None
        p = self.pal; n0 = len(p.problems); h = p.get(ref)
        for q in p.problems[n0:]:
            self.problem(q["code"], q["where"], q["detail"], q["fix"], "FAIL")
        del p.problems[n0:]
        return h

    def problem(self, code, where, detail, fix, sev="WARN", **kw):
        self.op_problems.append(dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw))

    # ---- layers
    def layer(self, name, required=True):
        for L in self.layers:
            if L.name == name: return L
        if required:
            raise BadOp(f"no layer '{name}'", f"existing layers: {', '.join(L.name for L in self.layers) or '(none)'}; "
                        "create it with {\"op\": \"layer\", \"name\": ...}")
        return None

    def index(self, name):
        return next(i for i, L in enumerate(self.layers) if L.name == name)

    def find_item(self, ref):
        """item id -> (layer, item). A lookup is a read of that item (depend.py)."""
        trace_read(f"item:{ref}")
        for L in self.layers:
            if ref not in L._items.ids(): continue
            for it in raw_items(L):
                if it["id"] == ref: return L, it
        for L in self.layers:       # the index said no: be sure (never let bookkeeping invent a missing item)
            for it in raw_items(L):
                if it["id"] == ref: return L, it
        raise BadOp(f"no item '{ref}'", "use an id returned by an earlier op (`easel.py layers DOC` lists them)")

    def new_item_id(self, base):
        taken = lambda x: any(x in L._items.ids() for L in self.layers)
        if not taken(base): return base
        k = 2
        while taken(f"{base}_{k}"): k += 1
        return f"{base}_{k}"

    def pen_drawing(self):
        """a pen.Drawing bound to this document's palette/light/weights (for pen shape parts, textures, hatching)"""
        d = pen.Drawing(self.w, self.h, self.palette, self.light, self.seed, self.weights, self.lock, silhouette=False)
        d.pal.__class__ = TracedPalette   # its colour reads are this op's dependencies (same object, same problems list)
        return d

    def summary(self):
        return {"canvas": [self.w, self.h], "ppu": self.ppu, "raster": [self.W, self.H], "light": list(self.light),
                "palette": self.palette, "weights": self.weights, "active": self.active,
                "layers": [L.info() for L in self.layers], "anchors": {k: [round(v[0], 2), round(v[1], 2)] for k, v in self.anchors.items()},
                "rulers": self.rulers, "timeline": self.timeline, "dolls": list(self.dolls)}


# ===================================================================== the document (op log)
def _h(s): return hashlib.sha1(s.encode()).hexdigest()


MIGRATIONS = {}   # {n: fn(doc_path, meta) -> meta}, the step from format n to n+1. FORMAT_VERSION 1 has none yet: bump the constant and add the step together.


ENGINE_SKIP_FILES = ("easel.py", "mcp_server.py", "mcp_smoke.py", "selftest.py")
ENGINE_SKIP_DIRS = ("tests", "golden", "benchmark", "examples", "__pycache__")


def engine_files():
    """the files whose content can change what a replay produces: every engine .py (subpackages included, so plugin
    folders are covered without editing this) and templates/*.json. Tests, golden hashes and examples do not count."""
    out = []
    for root, dirs, files in os.walk(HERE):
        rel = os.path.relpath(root, HERE)
        dirs[:] = sorted(d for d in dirs if d not in ENGINE_SKIP_DIRS and not d.startswith(".") and not d.endswith(".easel"))
        for f in files:
            if (f.endswith(".py") and not (rel == "." and f in ENGINE_SKIP_FILES)) or (rel == "templates" and f.endswith(".json")):
                out.append(os.path.normpath(os.path.join(rel, f)))
    return sorted(out)


def engine_version():
    """hash of the engine (names and content of engine_files + the pen modules): snapshots from another engine are never reused"""
    h = hashlib.sha1()
    for rel in engine_files():
        h.update(rel.encode()); h.update(open(os.path.join(HERE, rel), "rb").read())
    for x in ("pen.py", "brushes.py"):
        h.update(x.encode()); h.update(open(os.path.join(TOOLS, "pen", x), "rb").read())
    return h.hexdigest()[:12]


def versions():
    """library versions a canvas hash depends on (resvg rasterises vector layers; shapely/GEOS build their geometry; numpy
    composites and rounds). Reported by `doctor` and pinned in golden/manifest.json. None = not available."""
    out = {}
    for mod, name in (("numpy", "numpy"), ("scipy", "scipy"), ("shapely", "shapely"), ("skimage", "scikit-image"), ("PIL", "pillow")):
        try: out[name] = __import__(mod).__version__
        except Exception: out[name] = None
    try:
        import shapely
        out["geos"] = shapely.geos_version_string
    except Exception: out["geos"] = None
    try:
        import subprocess
        r = subprocess.run(["resvg", "--version"], capture_output=True, text=True)
        out["resvg"] = r.stdout.strip() or None
    except OSError: out["resvg"] = None
    return out


def _file_error(e, rec, resources_map):
    """an op could not read a file: name the op, the path and what to do, instead of a bare OS error"""
    p = getattr(e, "filename", None) or str(e); op = rec["op"]; kind = op.get("op")
    gone = isinstance(e, FileNotFoundError)
    fix = ("put the file back, or package the document so it travels with it (`easel.py package`), or undo op " + rec["id"]
           + (f"; {resources_map} maps bundled originals" if os.path.exists(resources_map) else ""))
    return BadOp(f"op {rec['id']} ({kind}): {'missing file' if gone else 'cannot read'} {p!r}: {e.strerror or e}", fix,
                 code="RESOURCE_MISSING" if gone else "RESOURCE_UNREADABLE", where=f"op {rec['id']} ({kind})", path=p)


def park_rasters(st, budget_mb=None):
    """over the budget, the raster layers read longest ago become tiles (exact, rebuilt on the next read). Only between ops: nothing holds a layer's array then."""
    limit = (RASTER_BUDGET_MB if budget_mb is None else budget_mb) * (1 << 20)
    live = [L for L in st.layers if L._arr is not None]
    total = sum(L._arr.nbytes for L in live)
    if total <= limit: return 0
    freed = 0
    for L in sorted(live, key=lambda x: x._tick):
        n = L._arr.nbytes; L.park(); total -= n; freed += n
        if total <= limit: break
    return freed


class Doc:
    def __init__(self, path):
        self.path = os.path.abspath(path.rstrip("/"))
        if not self.path.endswith(".easel"): self.path += ".easel"
        if not os.path.isdir(self.path):
            raise BadOp(f"no easel document at {self.path}", "create one: easel.py new DOC --w 256 --h 256")
        self.meta = json.load(open(self.p("meta.json")))
        self.format = self._read_version("easel", FORMAT_VERSION)
        self.migrated = self._migrate()
        self.engine_level = self._read_version("engine_level", ENGINE_LEVEL)
        self.records = {}; self.order = []; self.txn = None
        self.torn = None; self._unterminated = False  # a crash mid-append: see _read_log
        self.recovered = {}
        self._read_log()
        self.refs = self._read_refs()
        self._remove_dead_temp_files()

    def p(self, *a): return os.path.join(self.path, *a)

    def _read_refs(self):
        """refs.json, or the branch pointers rebuilt from the log when an old crash tore it (only a non-atomic writer could)"""
        f = self.p("refs.json")
        try:
            refs = json.load(open(f))
            if isinstance(refs, dict) and isinstance(refs.get("branches"), dict) and refs.get("head") in refs["branches"]: return refs
            raise ValueError("no head or branches")
        except (OSError, ValueError) as e:
            tip = self.order[-1] if self.order else None
            refs = {"head": "main", "branches": {"main": tip}}
            self.recovered = {"refs_rebuilt": True, "reason": f"{type(e).__name__}: {e}", "head": tip}
            try: os.replace(f, f + ".corrupt")
            except OSError: pass
            atomic_json(f, refs, indent=1)
            return refs

    def _remove_dead_temp_files(self):
        """temp files of a writer that was killed (never one still alive: a sibling process may be mid-write)"""
        removed = []
        for d in (self.path, self.p("cache")):
            if not os.path.isdir(d): continue
            for x in os.listdir(d):
                m = re.search(r"\.tmp(\d+)$", x)
                if m and not _pid_alive(int(m.group(1))):
                    try: os.remove(os.path.join(d, x)); removed.append(x)
                    except OSError: pass
        if removed: self.recovered["temp_removed"] = removed

    # ---- migrations
    def _migrate(self):
        """run every registered step from this document's meta.easel up to FORMAT_VERSION, in order, each keeping a meta backup.
        A step is MIGRATIONS[n](doc_path, meta) -> meta (n to n+1). A newer document was already refused; a gap is refused here."""
        have = self.format; done = []
        while have < FORMAT_VERSION:
            step = MIGRATIONS.get(have)
            if step is None:
                raise BadOp(f"{self.path}: no migration from format {have} to {have + 1}", "use an engine that can read this document", code="MIGRATION_MISSING", path=self.path)
            backup = self.p(f"meta.v{have}.json")
            if not os.path.exists(backup): atomic_json(backup, self.meta, indent=1)
            self.meta = step(self.path, dict(self.meta)); have += 1; self.meta["easel"] = have
            atomic_json(self.p("meta.json"), self.meta, indent=1); done.append(have)
        self.format = have
        return done

    def _read_version(self, key, newest):
        v = self.meta.get(key, 1)   # absent = 1: the only level that existed before the field did
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise BadOp(f"{self.path}: meta.json {key} is {v!r}, not a version number", "restore meta.json")
        if v > newest:
            raise BadOp(f"{self.path}: meta.json {key} is {v}; this engine only understands up to {newest}",
                        "use the engine that wrote this document (or a newer one)")
        return v

    def _read_log(self):
        """A torn LAST line is what a crash during append leaves: it was never a record, so it is left out and reported in
        self.torn. A bad line anywhere else cannot come from a crash and is refused."""
        if not os.path.exists(self.p("log.jsonl")): return
        data = open(self.p("log.jsonl"), "rb").read()
        lines = data.split(b"\n")
        last = max((i for i, raw in enumerate(lines) if raw.strip()), default=-1)
        offset = 0
        for i, raw in enumerate(lines):
            start = offset; offset += len(raw) + 1
            if not raw.strip(): continue
            r = self._parse_record(raw)
            if r is None:
                if i != last:
                    raise BadOp(f"corrupt log: {self.p('log.jsonl')} line {i + 1} is not a record and is not the last line",
                                "only a torn last line is recoverable; restore this log from a copy")
                self.torn = {"line": i + 1, "offset": start, "bytes": len(raw), "text": raw[:80].decode("utf-8", "replace")}
                continue
            self.records[r["id"]] = r; self.order.append(r["id"])
        self._unterminated = bool(data) and not data.endswith(b"\n") and self.torn is None

    @staticmethod
    def _parse_record(raw):
        try: r = json.loads(raw.decode("utf-8"))
        except ValueError: return None     # JSONDecodeError and UnicodeDecodeError are both ValueError
        return r if isinstance(r, dict) and {"id", "parent", "op"} <= set(r) else None

    def _repair_tail(self):
        """before writing after a crash: move the torn fragment to log.torn, so the new record starts on its own line"""
        if self.torn:
            with open(self.p("log.jsonl"), "r+b") as f:
                f.seek(self.torn["offset"]); tail = f.read()
                with open(self.p("log.torn"), "ab") as s: s.write(tail.rstrip(b"\n") + b"\n")
                f.truncate(self.torn["offset"])
            self.torn = None
        elif self._unterminated:
            with open(self.p("log.jsonl"), "ab") as f: f.write(b"\n")
        self._unterminated = False

    @staticmethod
    def create(path, w, h, ppu=2.0, seed=1, note="", engine_level=None):
        path = path.rstrip("/")
        if not path.endswith(".easel"): path += ".easel"
        if os.path.exists(path): raise BadOp(f"{path} already exists", "pick another name or delete the folder")
        tmp = f"{path}.creating{os.getpid()}"     # built aside and renamed whole: a killed `new` leaves no half document
        os.makedirs(tmp)
        atomic_json(os.path.join(tmp, "meta.json"), {"easel": FORMAT_VERSION, "engine_level": ENGINE_LEVEL if engine_level is None else engine_level,
                   "w": w, "h": h, "ppu": ppu, "seed": seed, "note": note, "created": time.strftime("%Y-%m-%d %H:%M")}, indent=1)
        atomic_json(os.path.join(tmp, "refs.json"), {"head": "main", "branches": {"main": None}}, indent=1)
        open(os.path.join(tmp, "log.jsonl"), "w").close()
        os.rename(tmp, path); fsync_dir(os.path.dirname(os.path.abspath(path)))
        return Doc(path)

    # ---- refs
    @property
    def branch(self): return self.refs["head"]
    @property
    def head(self): return self.refs["branches"][self.branch]

    def save_refs(self):
        if self.txn is None: atomic_json(self.p("refs.json"), self.refs, indent=1)

    # ---- transactions: inside one, nothing reaches the disk; commit writes every record at once, rollback leaves the files as they were
    def begin(self):
        if self.txn is not None: raise RuntimeError("transactions do not nest")
        self.txn = {"buf": [], "refs": copy.deepcopy(self.refs), "n": len(self.order)}

    def commit(self):
        txn = self.txn; self.txn = None
        if txn is None: return
        if txn["buf"]:
            if self.torn or self._unterminated: self._repair_tail()
            with open(self.p("log.jsonl"), "a") as f:
                f.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in txn["buf"]))
                f.flush(); os.fsync(f.fileno())
        self.save_refs()

    def rollback(self):
        txn = self.txn; self.txn = None
        if txn is None: return
        for rid in self.order[txn["n"]:]: self.records.pop(rid, None)
        del self.order[txn["n"]:]
        self.refs = txn["refs"]

    def chain(self, head=None):
        head = self.head if head is None else head; out = []
        while head:
            r = self.records.get(head)
            if r is None:
                if self.torn: raise BadOp(f"broken log: refs point at op {head}, lost in the torn last line (line {self.torn['line']})",
                                          "the crash lost that op; point the branch in refs.json at its parent")
                raise BadOp(f"broken log: unknown op {head}", "the log was edited by hand; restore it")
            out.append(r); head = r["parent"]
        return out[::-1]

    def resolve(self, ref):
        """op id (or unique prefix), op label, 'HEAD', 'HEAD~n', or a branch name -> op id"""
        if ref in (None, "", "HEAD"): return self.head
        if ref in self.refs["branches"]: return self.refs["branches"][ref]
        if ref.startswith("HEAD~"):
            ch = self.chain(); n = int(ref[5:])
            if n >= len(ch): raise BadOp(f"{ref}: branch has only {len(ch)} ops")
            return ch[-1 - n]["id"]
        hits = [i for i in self.order if i.startswith(ref)] or [r["id"] for r in self.chain() if r["op"].get("label") == ref]
        if len(hits) == 1: return hits[0]
        if not hits: raise BadOp(f"no op '{ref}'", "use an id from `easel.py log DOC`")
        raise BadOp(f"ambiguous op ref '{ref}' ({len(hits)} matches)", "give more characters of the id")

    def next_id(self, op):
        rid = _h((self.head or "") + json.dumps(op, sort_keys=True))[:10]
        if rid in self.records:   # the same op twice on the same parent: still a new record
            k = 2
            while _h(rid + str(k))[:10] in self.records: k += 1
            rid = _h(rid + str(k))[:10]
        return rid

    def append(self, op, rid=None):
        parent = self.head
        rid = rid or self.next_id(op)
        rec = {"id": rid, "parent": parent, "op": op}
        if self.txn is not None: self.txn["buf"].append(rec)
        else:
            if self.torn or self._unterminated: self._repair_tail()
            with open(self.p("log.jsonl"), "a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                f.flush(); os.fsync(f.fileno())             # the record is on disk before refs.json can name it
        self.records[rid] = rec; self.order.append(rid)
        self.refs["branches"][self.branch] = rid; self.save_refs()
        return rec

    def effective(self, head=None):
        """records that actually apply on this branch (undo/redo resolved)"""
        ch = self.chain(head); undone = set()
        for r in ch:
            k = r["op"].get("op")
            if k == "undo": undone.add(r["op"]["target"])
            elif k == "redo": undone.discard(r["op"]["target"])
        return [r for r in ch if r["op"].get("op") not in ("undo", "redo") and r["id"] not in undone], undone

    # ---- replay with a snapshot cache
    def state(self, head=None, upto_new=None, keep=True):
        """replay the branch -> State. Ops from snapshots are not re-run; only the tail is applied."""
        import ops as OPS
        eff, _ = self.effective(head)
        keys = []; k = "root" + engine_version()
        for r in eff: k = _h(k + r["id"])[:16]; keys.append(k)
        os.makedirs(self.p("cache"), exist_ok=True)
        start = 0; st = None
        for i in range(len(keys) - 1, -1, -1):
            f = self.p("cache", keys[i] + ".pkl.gz")
            if os.path.exists(f):
                try:
                    st = pickle.load(gzip.open(f)); start = i + 1; break
                except Exception:
                    pass
        if st is None: st = State(self.meta)
        st.op_problems = []; st.replayed = []
        st.raster_store = self.p("cache", "raster") if keep else None     # finished layer rasters survive between runs, keyed by their SVG (render.py)
        st.replaying = True
        last_cp = time.time()
        try:
            for i in range(start, len(eff)):
                r = eff[i]; st.op_problems = []
                try: OPS.apply(st, r["op"], r["id"])
                except OSError as e: raise _file_error(e, r, self.p("resources.json")) from e
                st.replayed.append({"id": r["id"], "op": r["op"].get("op"), "problems": st.op_problems})
                st.applied += 1
                if i % 16 == 0: park_rasters(st)
                if keep and i + 1 < len(eff) and time.time() - last_cp > CHECKPOINT_SECONDS:   # autosave of the replay's work: an interrupted long replay resumes here
                    self.snapshot(st, keys[i]); last_cp = time.time()
        finally:
            st.replaying = False
        st.key = keys[-1] if keys else "root" + engine_version()
        if keep and keys and start < len(eff): self.snapshot(st, keys[-1])
        return st

    def snapshot(self, st, key):
        global _PICKLING
        f = self.p("cache", key + ".pkl.gz"); tmp = f"{f}.tmp{os.getpid()}"
        _PICKLING = True
        try:
            with gzip.open(tmp, "wb", compresslevel=1) as fh: pickle.dump(st, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, f)    # a snapshot is only ever complete; killed earlier, the next run finds the previous one
        except BaseException:
            try: os.remove(tmp)
            except OSError: pass
            raise
        finally:
            _PICKLING = False
        fs = sorted((p for p in (os.path.join(self.p("cache"), x) for x in os.listdir(self.p("cache"))) if p.endswith(".pkl.gz")), key=os.path.getmtime)
        for old in fs[:-CACHE_KEEP]: os.remove(old)

    def rewrite(self, target, new_op=None, before=None, drop=False):
        """history surgery for an AI that changes its mind: replace op `target` with `new_op`, insert ops `before` it,
        or drop it; every later op is re-applied on top (they refer to layers/items/regions by NAME, so they follow).
        The old tip is kept as branch '<branch>@<target>' (nothing is lost). Returns (backup branch, new records)."""
        if self.txn is None:      # the whole surgery is one write: a crash halfway leaves the document exactly as it was
            self.begin()
            try: out = self.rewrite(target, new_op, before, drop)
            except BaseException:
                self.rollback(); raise
            self.commit()
            return out
        ch = self.chain(); ids = [r["id"] for r in ch]
        if target not in ids: raise BadOp(f"{target} is not on branch {self.branch}")
        i = ids.index(target); backup = f"{self.branch}@{target[:6]}"
        self.refs["branches"][backup] = self.head
        self.refs["branches"][self.branch] = ch[i]["parent"]; self.save_refs()
        seq = list(before or []) + ([] if drop else [new_op if new_op is not None else ch[i]["op"]])
        mapping = {}; out = []
        for k, op in enumerate(seq):
            out.append(self.append(op))
        if not drop: mapping[target] = out[-1]["id"]
        for r in ch[i + 1:]:
            op = dict(r["op"])
            if op.get("op") in ("undo", "redo"):
                if op["target"] == target and drop: continue
                op["target"] = mapping.get(op["target"], op["target"])
            rec = self.append(op); mapping[r["id"]] = rec["id"]; out.append(rec)
        return backup, out

    def orphans(self):
        """log records no branch leads to, as the tip of each lost chain (a crash between the log write and the refs write, or an old refs.json)"""
        reach = set()
        for head in self.refs["branches"].values():
            while head and head not in reach: reach.add(head); head = self.records.get(head, {}).get("parent")
        lost = [r for r in self.order if r not in reach]
        parents = {self.records[r]["parent"] for r in lost}
        return [r for r in lost if r not in parents]

    def recover(self, pin=False):
        """what a crash left behind, and with pin=True each lost chain's tip as a branch recovered@<id>. Never deletes anything; the current branch does not move."""
        tips = self.orphans(); out = {"orphan_tips": tips, "torn": self.torn, "recovered": self.recovered, "branches_added": []}
        if pin and tips:
            for tip in tips:
                name = f"recovered@{tip[:6]}"
                if name not in self.refs["branches"]: self.refs["branches"][name] = tip; out["branches_added"].append(name)
            self.save_refs()
        return out

    def log(self):
        eff, undone = self.effective()
        out = []
        for r in self.chain():
            o = r["op"]; e = {"id": r["id"], "op": o.get("op")}
            for k in ("label", "name", "layer", "target", "g"):
                if k in o: e[k] = o[k]
            if "id" in o: e["item"] = o["id"]
            if isinstance(o.get("gesture"), dict): e["gesture"] = o["gesture"].get("g")
            if r["id"] in undone: e["undone"] = True
            out.append(e)
        return out
