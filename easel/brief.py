#!/usr/bin/env python3
"""easel brief: the persistent definition of success for a drawing (SPEC section 2).

A brief is a versioned JSON file beside the document log (architecture_decisions: "Brief, art direction, issues and selections
live as versioned JSON files beside the log"). Replay never reads it, so it can never change a pixel.

  NAME.easel/brief.json             the current brief, {"easel_brief": 1, "revision": N, ...}
  NAME.easel/brief.history.jsonl    every saved revision, append-only, with author, note, changed paths and the op head at save time

Every value is a field record, which is what separates a requirement from a choice the AI may explore:

  {"value": ..., "origin": "given|inferred|default|ai|correction", "binding": "required|choice",
   "why": "...", "evidence": "the words it came from", "explore": [other values worth trying]}

`given` means the person said it; `inferred` is a rule's reading of what they said; `default` fills a gap so work can start; `ai` is
a decision the calling model made. Given values are requirements unless stated otherwise, everything else is a choice.
There is no model call in this tool: `draft()` is rule based and returns the unfilled fields for the calling AI to complete.

Python API (nothing else in easel imports this yet; see the phase 16 report for the wiring):
  draft(text) -> brief                      normalize(raw) -> brief          validate(brief, entities=None) -> [problem]
  load(doc) / save(doc, brief, ...)         history(doc) / revision(doc, n)   diff(a, b)
  get/value/set_field/require/free          add_requirement/add_prohibition/add_correction   bind/rebind
  query(brief, name, ...)                   check_change(...) refuses prohibited edits and names the source
  corrections_for(...)                      re-apply list after an entity is regenerated
  missing_requirements(...)                 output_spec(...)                  resolve_goals(brief, a, b)

CLI: python3 brief.py draft "TEXT" [--out FILE] | validate FILE-or-DOC | show DOC | history DOC
Each prints one JSON verdict with result, problems and next_actions.
"""
import copy, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import BadOp  # noqa: E402

SCHEMA = 1
ORIGINS = ("given", "inferred", "default", "ai", "correction")
BINDINGS = ("required", "choice")
FIELD_KEYS = {"value", "origin", "binding", "why", "evidence", "explore", "extracted", "was"}

# ---- vocabularies. Research-backed where a book names the set; the rest are working enums.
TIMES = ("dawn", "morning", "day", "afternoon", "golden_hour", "dusk", "evening", "night")      # DATA/master_color/world_palettes.json catalog: early_morning, day, evening, night
SEASONS = ("spring", "summer", "autumn", "winter")                                              # same catalog
WEATHERS = ("clear", "overcast", "rain", "storm", "snow", "fog", "wind")
SHOTS = ("ES", "LS", "WS", "MS", "MCU", "CU", "ECU", "OTS", "POV", "TWO_SHOT", "INSERT", "CUTAWAY")   # DATA/camera/shot_types.json shot_types ids
ANGLES = ("eye_level", "low", "high", "birds_eye", "canted")                                    # DATA/camera/shot_types.json angles
VIEWPOINTS = ("three_quarter", "profile", "frontal", "back", "three_quarter_back")              # shot_types angles plus the two back views
CAMERA_HEIGHTS = ("ground", "waist", "eye", "above", "overhead")
KINDS = ("character", "creature", "spirit", "object", "environment")
AGES = ("infant", "child", "teen", "young_adult", "adult", "middle_aged", "elder")              # DATA/manga_big/heads.json age_series plus DATA/comics age ladder
BUILDS = ("slim", "petite", "average", "athletic", "muscular", "heavy", "stocky", "gaunt")      # DATA/characters/bodies.json build:* groups, plus working terms
SEXES = ("f", "m", "u")
IDIOMS = ("anime", "manga", "comic", "realistic", "painterly", "cartoon", "chibi", "horror_ink", "storybook")
EMOTIONS = ("love", "affection", "fun", "joy", "surprise", "anger", "sadness", "fear", "worry", "fatigue", "calm")   # DATA/master_color/emotion_palettes.json, plus calm for the absence of one
GOALS = ("readability", "likeness", "detail", "mood", "anatomy", "motion", "finish", "speed")

# path -> (kind, enum or None). Kinds: text, enum, number, unit (0..1), list, bool, int.
SCENE_FIELDS = {
    "story.moment": ("text", None), "story.goal_physical": ("text", None), "story.stakes_on_fail": ("text", None),     # DATA/writing_animation/story_template.json fields
    "story.emotional_start": ("text", None), "story.emotional_end": ("text", None), "story.central_character": ("text", None),
    "mood": ("enum", EMOTIONS),
    "environment.place": ("text", None), "environment.setting_tags": ("list", None), "environment.time_of_day": ("enum", TIMES), "environment.season": ("enum", SEASONS),
    "environment.atmosphere": ("text", None), "environment.weather": ("enum", WEATHERS),
    "camera.height": ("enum", CAMERA_HEIGHTS), "camera.angle": ("enum", ANGLES), "camera.viewpoint": ("enum", VIEWPOINTS), "camera.shot": ("enum", SHOTS), "camera.framing": ("text", None),
    "output.w": ("int", None), "output.h": ("int", None), "output.ppu": ("number", None), "output.target_px": ("int", None), "output.use": ("text", None), "output.formats": ("list", None),
    "lighting.key": ("text", None), "lighting.direction": ("text", None), "lighting.quality": ("text", None), "lighting.temperature": ("text", None), "lighting.intent": ("text", None),
    "colour.intent": ("text", None), "colour.saturation": ("text", None), "colour.key_colours": ("list", None), "colour.avoid": ("list", None),
    "treatment.idiom": ("enum", IDIOMS), "treatment.realism": ("unit", None), "treatment.exaggeration": ("unit", None), "treatment.simplification": ("unit", None),
}
SUBJECT_FIELDS = {
    "kind": ("enum", KINDS), "name": ("text", None), "description": ("text", None), "identifying_features": ("list", None),
    "age": ("enum", AGES), "age_years": ("number", None), "sex": ("enum", SEXES), "heads_tall": ("number", None), "proportions": ("text", None), "build": ("enum", BUILDS),
    "costume": ("list", None), "personality": ("list", None), "action": ("text", None), "expression": ("text", None), "gaze": ("text", None), "focal": ("list", None),
}
# The fields a finished brief should answer. Anything still empty is handed to the calling AI as an open question.
WANTED_SCENE = ("story.moment", "mood", "environment.place", "environment.time_of_day", "environment.atmosphere", "environment.weather", "camera.height", "camera.angle", "camera.viewpoint",
                "camera.shot", "camera.framing", "output.w", "output.h", "lighting.key", "lighting.direction", "lighting.intent", "colour.intent", "treatment.idiom",
                "treatment.realism", "treatment.exaggeration", "treatment.simplification")
WANTED_SUBJECT = ("description", "identifying_features", "age", "build", "costume", "personality", "action", "expression", "gaze")
NON_HUMAN_SKIP = {"costume", "age", "build"}    # a ghost or a lantern is not asked for its build


def field(value, origin="given", binding=None, why=None, evidence=None, explore=None):
    """one field record; only a person's words are binding by default"""
    if origin not in ORIGINS: raise BadOp(f"unknown origin '{origin}'", f"one of {', '.join(ORIGINS)}")
    f = {"value": value, "origin": origin, "binding": binding or ("required" if origin in ("given", "correction") else "choice")}
    if why: f["why"] = why
    if evidence: f["evidence"] = evidence
    if explore: f["explore"] = list(explore)
    return f


def _is_field(x): return isinstance(x, dict) and "value" in x and set(x) <= FIELD_KEYS


def _wrap(x): return copy.deepcopy(x) if _is_field(x) else field(x)


def _nest(paths):
    out = {}
    for p in paths:
        node = out; parts = p.split(".")
        for k in parts[:-1]: node = node.setdefault(k, {})
        node[parts[-1]] = None
    return out


def new_subject(sid="subject", entity=None):
    s = {"id": sid, "entity": entity}
    s.update({k: None for k in SUBJECT_FIELDS})
    return s


def blank(title="", request=""):
    b = {"easel_brief": SCHEMA, "revision": 0, "title": title, "request": request, "subjects": []}
    b.update(_nest(SCENE_FIELDS))
    b.update({"requirements": [], "prohibitions": [], "goals": {}, "goals_origin": None, "corrections": [], "open_questions": []})
    return b


# ---- normalising: authors may write plain values, the stored form is always field records


def normalize(raw):
    """plain values become given+required field records; field records are kept. Unknown keys stay so validate can name them."""
    b = blank(raw.get("title", ""), raw.get("request", ""))
    for k in ("easel_brief", "revision"):
        if k in raw: b[k] = raw[k]
    for path in SCENE_FIELDS:
        v = _dig(raw, path)
        if v is not None: _plant(b, path, _wrap(v))
    for k, v in raw.items():
        if k not in b: b[k] = v
    b["subjects"] = []
    for s in raw.get("subjects", []) or []:
        n = new_subject(s.get("id", "subject"), s.get("entity"))
        for k, v in s.items():
            if k in SUBJECT_FIELDS and v is not None: n[k] = _wrap(v)
            elif k not in n: n[k] = v
        b["subjects"].append(n)
    for key in ("requirements", "prohibitions", "corrections", "open_questions"):
        b[key] = copy.deepcopy(raw.get(key, []) or [])
    for i, r in enumerate(b["requirements"]): r.setdefault("id", f"r{i + 1}"); r.setdefault("source", "unspecified")
    for i, r in enumerate(b["prohibitions"]): r.setdefault("id", f"p{i + 1}"); r.setdefault("source", "unspecified")
    for i, r in enumerate(b["corrections"]): r.setdefault("id", f"c{i + 1}"); r.setdefault("status", "active"); r.setdefault("source", "unspecified")
    b["goals"] = copy.deepcopy(raw.get("goals", {}) or {})
    b["goals_origin"] = raw.get("goals_origin") or ("given" if b["goals"] else None)
    return b


def _dig(node, path):
    for k in path.split("."):
        if not isinstance(node, dict) or k not in node: return None
        node = node[k]
    return node


def _plant(node, path, value):
    parts = path.split(".")
    for k in parts[:-1]: node = node.setdefault(k, {})
    node[parts[-1]] = value


def _subject(b, sid):
    return next((s for s in b["subjects"] if s["id"] == sid), None)


def _locate(b, path):
    """(container, key, spec) for 'environment.weather' or 'subjects.kai.expression'"""
    if path.startswith("subjects."):
        _, sid, key = path.split(".", 2)
        s = _subject(b, sid)
        if s is None: raise BadOp(f"no subject '{sid}' in the brief", f"one of {[x['id'] for x in b['subjects']]}")
        if key not in SUBJECT_FIELDS: raise BadOp(f"no subject field '{key}'", f"one of {', '.join(SUBJECT_FIELDS)}")
        return s, key, SUBJECT_FIELDS[key]
    if path not in SCENE_FIELDS: raise BadOp(f"no brief field '{path}'", f"one of {', '.join(SCENE_FIELDS)} or subjects.ID.FIELD")
    parts = path.split("."); node = b
    for k in parts[:-1]: node = node.setdefault(k, {})
    return node, parts[-1], SCENE_FIELDS[path]


# ---- reading and editing


def get(b, path):
    """the whole field record, or None"""
    node, key, _ = _locate(b, path)
    return node.get(key)


def value(b, path, default=None):
    f = get(b, path)
    return default if f is None or f.get("value") is None else f["value"]


def set_field(b, path, val, origin="ai", binding=None, why=None, evidence=None, explore=None):
    """write a field. A choice may be replaced freely; replacing a requirement takes origin given or correction (a person's word)."""
    node, key, spec = _locate(b, path)
    cur = node.get(key)
    if cur is not None and cur.get("binding") == "required" and origin not in ("given", "correction") and cur.get("value") != val:
        raise BadOp(f"'{path}' is a requirement ({cur.get('origin')}: {cur.get('value')!r}); {origin} may not replace it", ("this value was read out of the request by rule, so it can be wrong: brief.correct_extracted(b, path, value, why) re-files it" if cur.get("extracted") else "ask the person, or set origin given/correction with their words"))
    err = _check_value(spec, val)
    if err: raise BadOp(f"'{path}': {err}", "fix the value")
    node[key] = field(val, origin, binding, why, evidence, explore)
    if cur is not None and binding is None: node[key]["binding"] = cur["binding"] if origin == "ai" else node[key]["binding"]
    return node[key]


def correct_extracted(b, path, val, why, evidence=None):
    """the AI correcting draft()'s reading of the request. An extracted value is the rule-based parser's reading of the person's words, not the words themselves, so unlike a
    requirement the person stated (set_field refuses that) it may be re-filed, with a reason, and the old reading stays on the record in `was`. val None withdraws the reading."""
    if not (isinstance(why, str) and why.strip()): raise BadOp(f"correct_extracted '{path}' needs a why", "say what the parser misread")
    node, key, spec = _locate(b, path)
    cur = node.get(key)
    if cur is not None and not cur.get("extracted") and cur.get("binding") == "required": raise BadOp(f"'{path}' is a requirement the person stated ({cur.get('origin')}), not an extraction", "ask the person")
    if val is None:
        if key not in node: raise BadOp(f"'{path}' has nothing to withdraw", "name a field with a value")
        was = node[key]
        node[key] = field(None, "ai", "choice", why=why); node[key]["was"] = {"value": was.get("value"), "origin": was.get("origin"), "evidence": was.get("evidence")}
        return node[key]
    err = _check_value(spec, val)
    if err: raise BadOp(f"'{path}': {err}", "fix the value")
    f = field(val, "ai", (cur or {}).get("binding") or "required", why=why, evidence=evidence or (cur or {}).get("evidence")); f["extracted"] = True
    if cur is not None: f["was"] = {"value": cur.get("value"), "origin": cur.get("origin"), "evidence": cur.get("evidence")}
    node[key] = f
    return f


def require(b, path, why=None):
    """promote a choice to a requirement"""
    f = get(b, path)
    if f is None: raise BadOp(f"'{path}' has no value to require", "set it first")
    f["binding"] = "required"
    if why: f["why"] = why
    return f


def free(b, path, explore=None, why=None):
    """release a requirement to a choice, optionally listing alternatives worth trying"""
    f = get(b, path)
    if f is None: raise BadOp(f"'{path}' has no value", "set it first")
    f["binding"] = "choice"
    if explore: f["explore"] = list(explore)
    if why: f["why"] = why
    return f


def _next_id(rows, prefix):
    used = {r.get("id") for r in rows}; i = len(rows) + 1
    while f"{prefix}{i}" in used: i += 1
    return f"{prefix}{i}"


def add_requirement(b, text, entity=None, attr=None, source="user"):
    r = {"id": _next_id(b["requirements"], "r"), "text": text, "entity": entity, "attr": attr, "source": source}
    b["requirements"].append(r)
    return r


def add_prohibition(b, text, entity=None, attrs=(), match=(), source="user", reason=None):
    """`attrs` names what may not change (hair.colour); `match` adds keywords tested against a change's description"""
    r = {"id": _next_id(b["prohibitions"], "p"), "text": text, "entity": entity, "attrs": list(attrs), "match": list(match), "source": source}
    if reason: r["reason"] = reason
    b["prohibitions"].append(r)
    return r


def add_correction(b, entity, text, instruction=None, source="user", supersedes=None, doc_head=None):
    """a correction lives on the entity it is about. `instruction` is what the next builder must honour (ops, params or a rule)."""
    r = {"id": _next_id(b["corrections"], "c"), "entity": entity, "text": text, "instruction": instruction, "source": source, "status": "active", "at": _now(), "doc_head": doc_head}
    if supersedes:
        old = next((c for c in b["corrections"] if c["id"] == supersedes), None)
        if old is None: raise BadOp(f"correction {supersedes} does not exist", "use an id from query(brief, 'corrections')")
        old["status"] = "superseded"; old["superseded_by"] = r["id"]; r["supersedes"] = supersedes
    b["corrections"].append(r)
    return r


def bind(b, sid, entity):
    """tie a subject to a scene-model entity id"""
    s = _subject(b, sid)
    if s is None: raise BadOp(f"no subject '{sid}'", f"one of {[x['id'] for x in b['subjects']]}")
    s["entity"] = entity
    return s


def rebind(b, old, new):
    """an entity got a new id on regeneration: everything attached to the old id follows it. Returns how many records moved."""
    n = 0
    for rows in (b["requirements"], b["prohibitions"], b["corrections"], b["subjects"]):
        for r in rows:
            if r.get("entity") == old: r["entity"] = new; n += 1
            elif isinstance(r.get("entity"), str) and r["entity"].startswith(old + "."): r["entity"] = new + r["entity"][len(old):]; n += 1
    return n


# ---- entity relations: accepts a State, a Doc-free dict of entity records, or a plain list of ids


def _entity_map(entities):
    if entities is None: return None
    if hasattr(entities, "entities"): entities = entities.entities
    if isinstance(entities, dict): return {k: (v.get("parent") if isinstance(v, dict) else v) for k, v in entities.items()}
    return {e: None for e in entities}


def _covers(owner, entity, emap=None):
    """does a rule written on `owner` apply to `entity`? True for the same id or any descendant (by parent chain, or dotted id)"""
    if owner is None: return True
    if entity is None: return False
    if owner == entity or entity.startswith(owner + "."): return True
    if emap:
        seen = set(); e = entity
        while e in emap and e not in seen:
            seen.add(e); e = emap[e]
            if e == owner: return True
    return False


# ---- validation


def _check_value(spec, v):
    kind, enum = spec
    if v is None: return None
    if kind == "enum" and v not in enum: return f"{v!r} is not one of {', '.join(enum)}"
    if kind == "text" and not isinstance(v, str): return f"{v!r} should be text"
    if kind == "list" and not isinstance(v, list): return f"{v!r} should be a list"
    if kind in ("number", "unit", "int") and (isinstance(v, bool) or not isinstance(v, (int, float))): return f"{v!r} should be a number"
    if kind == "unit" and not 0 <= v <= 1: return f"{v} should be between 0 and 1"
    if kind == "int" and v != int(v): return f"{v} should be a whole number"
    return None


def P(code, where, detail, fix, severity="FAIL"):
    return {"code": code, "where": where, "detail": detail, "fix": fix, "severity": severity}


def _check_field(probs, where, spec, f):
    if f is None: return
    if not _is_field(f):
        probs.append(P("BRIEF_FIELD", where, f"expected a field record, found {str(f)[:80]}", "run normalize() or write {value, origin, binding}")); return
    if f.get("origin") not in ORIGINS: probs.append(P("BRIEF_ORIGIN", where, f"origin {f.get('origin')!r}", f"one of {', '.join(ORIGINS)}"))
    if f.get("binding") not in BINDINGS: probs.append(P("BRIEF_BINDING", where, f"binding {f.get('binding')!r}", "required or choice"))
    err = _check_value(spec, f.get("value"))
    if err: probs.append(P("BRIEF_VALUE", where, err, "fix the value"))
    if f.get("binding") == "required" and f.get("value") in (None, "", []):
        probs.append(P("BRIEF_REQUIRED_EMPTY", where, "marked required with no value", "give it a value or make it a choice"))
    if f.get("explore") is not None and not isinstance(f["explore"], list):
        probs.append(P("BRIEF_FIELD", where, "explore should be a list", "list the alternatives"))
    if f.get("explore") and f.get("binding") == "required":
        probs.append(P("BRIEF_EXPLORE_REQUIRED", where, "a requirement cannot also list alternatives", "free() the field or drop `explore`"))


_SAME = {"color": "colour", "recolor": "colour", "recolour": "colour", "colored": "colour", "coloured": "colour", "hairstyle": "hair", "grey": "gray"}


def _words(s): return {_SAME.get(w, w) for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in _STOP}


_STOP = {"a", "an", "the", "of", "to", "and", "or", "in", "on", "at", "with", "her", "his", "their", "its", "is", "be", "do", "not", "no", "never", "must", "keep", "have", "has", "any", "it", "for"}


def validate(b, entities=None):
    """-> list of problems. entities (a State, a dict or a list of ids) adds the check that bindings point at something real."""
    probs = []
    if b.get("easel_brief") != SCHEMA: probs.append(P("BRIEF_SCHEMA", "easel_brief", f"found {b.get('easel_brief')!r}, this engine reads {SCHEMA}", "run normalize() or upgrade easel"))
    known = set(blank()) | {k.split(".")[0] for k in SCENE_FIELDS}
    for k in b:
        if k not in known: probs.append(P("BRIEF_UNKNOWN_KEY", k, "not a brief field (a typo would be silently lost)", f"one of {', '.join(sorted(known))}"))
    for path, spec in SCENE_FIELDS.items():
        _check_field(probs, path, spec, _dig(b, path))
    ids = [s.get("id") for s in b.get("subjects", [])]
    for dup in {i for i in ids if ids.count(i) > 1}: probs.append(P("BRIEF_DUP_ID", f"subjects.{dup}", "two subjects share an id", "rename one"))
    if not ids: probs.append(P("BRIEF_NO_SUBJECT", "subjects", "nothing to draw", "add a subject (an environment-only picture is kind: environment)", "WARN"))
    for s in b.get("subjects", []):
        where = f"subjects.{s.get('id')}"
        for k in s:
            if k not in SUBJECT_FIELDS and k not in ("id", "entity"): probs.append(P("BRIEF_UNKNOWN_KEY", f"{where}.{k}", "not a subject field", f"one of {', '.join(SUBJECT_FIELDS)}"))
        for k, spec in SUBJECT_FIELDS.items(): _check_field(probs, f"{where}.{k}", spec, s.get(k))
    # story_template.json check central_declared: exactly one central character when there are several subjects
    cc = value(b, "story.central_character") if isinstance(b.get("story"), dict) else None
    if cc is not None and cc not in ids: probs.append(P("BRIEF_CENTRAL", "story.central_character", f"{cc!r} is not a subject", f"one of {ids}"))
    if len(ids) > 1 and cc is None: probs.append(P("BRIEF_CENTRAL", "story.central_character", "several subjects and no central character", "name the one the picture is about (DATA/writing_animation/story_template.json, central_declared)", "WARN"))
    # output
    w, h = _dig(b, "output.w"), _dig(b, "output.h")
    for name, f in (("output.w", w), ("output.h", h)):
        if _is_field(f) and isinstance(f.get("value"), (int, float)) and f["value"] <= 0: probs.append(P("BRIEF_OUTPUT", name, "must be positive", "set a real size"))
    # goals
    goals = b.get("goals") or {}
    for k, v in goals.items():
        if k not in GOALS: probs.append(P("BRIEF_GOAL", f"goals.{k}", "unknown goal", f"one of {', '.join(GOALS)}"))
        elif not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0: probs.append(P("BRIEF_GOAL", f"goals.{k}", f"weight {v!r}", "a positive number; weights are relative"))
    # lists
    seen = set(ids)
    for key, need in (("requirements", ("text",)), ("prohibitions", ("text",)), ("corrections", ("text", "entity"))):
        rows = b.get(key, [])
        rid = [r.get("id") for r in rows]
        for dup in {i for i in rid if rid.count(i) > 1}: probs.append(P("BRIEF_DUP_ID", f"{key}.{dup}", "duplicate id", "ids must be unique"))
        for r in rows:
            where = f"{key}.{r.get('id')}"
            for n in need:
                if not r.get(n): probs.append(P("BRIEF_RECORD", where, f"missing {n}", f"add {n}"))
            if not r.get("source"): probs.append(P("BRIEF_RECORD", where, "no source: a refusal must be able to name who said it", "add source"))
    # a requirement and a prohibition about the same thing contradict each other
    for r in b.get("requirements", []):
        for p in b.get("prohibitions", []):
            if _covers(p.get("entity"), r.get("entity")) and len(_words(r.get("text")) & _words(p.get("text"))) >= 2 and _words(p.get("text")) <= _words(r.get("text")) | {"change", "alter", "remove"}:
                probs.append(P("BRIEF_CONTRADICTION", f"requirements.{r['id']}", f"{r['text']!r} conflicts with {p['id']}: {p['text']!r}", "ask the person which one stands", "WARN"))
    # bindings
    emap = _entity_map(entities)
    if emap is not None:
        seen |= set(emap)
        for s in b.get("subjects", []):
            if s.get("entity") and s["entity"] not in emap: probs.append(P("BRIEF_ENTITY_DANGLING", f"subjects.{s['id']}", f"bound to missing entity '{s['entity']}'", "bind() to a live entity or rebind() after regeneration"))
        for key in ("requirements", "prohibitions", "corrections"):
            for r in b.get(key, []):
                if r.get("entity") and r["entity"] not in emap and r["entity"] not in ids:
                    probs.append(P("BRIEF_ENTITY_DANGLING", f"{key}.{r.get('id')}", f"attached to missing entity '{r['entity']}'", "rebind() after regeneration, or retire the record"))
    return probs


# ---- queries for later phases


def fields(b):
    """every set field as (path, record)"""
    out = [(p, _dig(b, p)) for p in SCENE_FIELDS if _dig(b, p) is not None]
    for s in b["subjects"]:
        out += [(f"subjects.{s['id']}.{k}", s[k]) for k in SUBJECT_FIELDS if s.get(k) is not None]
    return out


def open_fields(b):
    """what a finished brief should answer and this one does not yet"""
    out = [p for p in WANTED_SCENE if value(b, p) is None]
    for s in b["subjects"]:
        kind = value(b, f"subjects.{s['id']}.kind", "character")
        skip = NON_HUMAN_SKIP | ({"personality", "expression", "gaze"} if kind in ("object", "environment") else set()) if kind != "character" else set()
        out += [f"subjects.{s['id']}.{k}" for k in WANTED_SUBJECT if value(b, f"subjects.{s['id']}.{k}") in (None, []) and k not in skip]
    return out


def central(b):
    """the subject the picture is about"""
    cc = value(b, "story.central_character")
    return _subject(b, cc) if cc else (b["subjects"][0] if b["subjects"] else None)


def requirements_for(b, entity=None, entities=None):
    emap = _entity_map(entities)
    return [r for r in b["requirements"] if entity is None or r.get("entity") is None or _covers(r.get("entity"), entity, emap) or _covers(entity, r.get("entity"), emap)]


def prohibitions_for(b, entity=None, entities=None):
    emap = _entity_map(entities)
    return [p for p in b["prohibitions"] if entity is None or _covers(p.get("entity"), entity, emap)]


def corrections_for(b, entity=None, entities=None, active=True):
    """oldest first: the list to re-apply after `entity` (or any of its parts) is regenerated"""
    emap = _entity_map(entities)
    return [c for c in b["corrections"] if (not active or c.get("status") == "active") and (entity is None or _covers(entity, c.get("entity"), emap) or _covers(c.get("entity"), entity, emap))]


def goal_weights(b):
    """relative weights normalised to sum 1"""
    g = {k: float(v) for k, v in (b.get("goals") or {}).items()}
    t = sum(g.values())
    return {k: round(v / t, 4) for k, v in g.items()} if t else {}


# Tie break used only when the person gave equal weights; the order is ours, not a book's (estimated).
GOAL_TIEBREAK = ("readability", "likeness", "anatomy", "mood", "motion", "detail", "finish", "speed")


def resolve_goals(b, a, c):
    """a conflict between two goals, decided by declared weights. -> a record the caller stores in its plan."""
    for g in (a, c):
        if g not in GOALS: raise BadOp(f"unknown goal '{g}'", f"one of {', '.join(GOALS)}")
    w = goal_weights(b); wa, wc = w.get(a, 0.0), w.get(c, 0.0)
    if wa == wc:
        winner = min((a, c), key=GOAL_TIEBREAK.index); how = "tie: fixed order" if wa else "no weights declared: fixed order"
    else:
        winner = a if wa > wc else c; how = "declared weights"
    return {"conflict": [a, c], "winner": winner, "loser": c if winner == a else a, "weights": {a: wa, c: wc}, "how": how}


def _attr_words(attrs):
    out = set()
    for a in attrs: out |= _words(a.replace(".", " "))
    return out


def check_change(b, entity=None, attrs=(), text="", entities=None, kind="edit"):
    """would this change break a prohibition? -> {"allowed", "refused_by": [{id, text, source}], "fix"}. Removing a required detail is refused too."""
    emap = _entity_map(entities); refused = []; attrs = set(attrs); tw = _words(text)
    for p in b["prohibitions"]:
        if not _covers(p.get("entity"), entity, emap): continue
        pa, pm = set(p.get("attrs") or []), {m.lower() for m in p.get("match") or []}
        hit = bool(pa & attrs) or any(a.startswith(tuple(x + "." for x in pa)) for a in attrs) or any(m in text.lower() or (_words(m) and _words(m) <= (tw | _attr_words(attrs))) for m in pm)
        if not hit and not pa and not pm: hit = bool(tw & _words(p["text"])) or not text
        if hit: refused.append({"id": p["id"], "text": p["text"], "source": p.get("source"), "reason": p.get("reason")})
    if kind in ("remove", "regenerate"):
        for r in b["requirements"]:
            if _covers(r.get("entity"), entity, emap) or _covers(entity, r.get("entity"), emap):
                if r.get("attr") and r["attr"] in attrs or (kind == "remove" and tw and len(tw & _words(r["text"])) >= max(1, min(2, len(_words(r["text"]))))):
                    refused.append({"id": r["id"], "text": r["text"], "source": r.get("source"), "reason": "required detail"})
    if refused:
        names = "; ".join(f"{r['id']} ({r['source']}): {r['text']}" for r in refused)
        return {"allowed": False, "refused_by": refused, "detail": f"refused by {names}", "fix": "leave it as it is, or ask the person to lift the rule"}
    return {"allowed": True, "refused_by": [], "detail": "", "fix": ""}


_NOT_A_CHANGE = {"plan", "palette", "weights", "layer", "light_guide", "entity", "link", "relate"}


def guard_op(doc, op, entities=None, cache=None):
    """refuses at the point of application an op the brief prohibits. No brief or no prohibitions: nothing to do and nothing read. -> None, or the check_change refusal"""
    if not isinstance(op, dict) or op.get("op") in _NOT_A_CHANGE: return None
    cache = {} if cache is None else cache
    if "b" not in cache:
        s = store(doc); cache["b"] = s.load() if s.exists() else None
    b = cache["b"]
    if not b or not (b.get("prohibitions") or (op.get("op") in ("delete", "layer_delete") and b.get("requirements"))): return None
    kind = "remove" if op.get("op") in ("delete", "layer_delete") else "edit"
    ent = op.get("entity") or op.get("target") or op.get("figure") or op.get("id") or None
    attrs = tuple(sorted(set((op.get("set") or {}).keys()) | {k for k in op if k not in ("op", "id", "target", "set", "layer", "label", "entity", "figure", "cause", "depends", "role")}))
    text = " ".join(str(op.get(k, "")) for k in ("label", "cause")).strip()
    r = check_change(b, entity=ent, attrs=attrs, text=text, entities=entities, kind=kind)
    return None if r["allowed"] else r


def missing_requirements(b, features, entity=None, entities=None):
    """after a redesign: which requirements are no longer visible? `features` is a list of words or phrases that are present."""
    have = set()
    for f in features: have |= _words(f)
    out = []
    for r in requirements_for(b, entity, entities):
        need = _words(r["text"])
        if need and len(need & have) < max(1, len(need) // 2): out.append(r)
    return out


def output_spec(b, default=(1600, 1200)):
    """one place for canvas, target size, framing and shot, so thumbnails, target_px and export need not be retyped"""
    w, h = value(b, "output.w", default[0]), value(b, "output.h", default[1])
    tp = value(b, "output.target_px")
    return {"w": w, "h": h, "aspect": round(w / h, 4), "ppu": value(b, "output.ppu", 2.0), "target_px": tp if tp else max(w, h), "use": value(b, "output.use"),
            "formats": value(b, "output.formats", ["png"]), "shot": value(b, "camera.shot"), "framing": value(b, "camera.framing"), "thumbnail": _thumb(w, h)}


def _thumb(w, h, long_side=240):
    k = long_side / max(w, h)
    return [int(round(w * k)), int(round(h * k))]


def query(b, name, **kw):
    """the single query door for later phases; names match `QUERIES`"""
    if name not in QUERIES: raise BadOp(f"no brief query '{name}'", f"one of {', '.join(QUERIES)}")
    return QUERIES[name](b, **kw)


def _by_binding(b, binding): return {p: f for p, f in fields(b) if f["binding"] == binding}
def _by_origin(b, origin): return {p: f for p, f in fields(b) if f["origin"] == origin}


QUERIES = {
    "requirements": lambda b, entity=None, entities=None: requirements_for(b, entity, entities),
    "prohibitions": lambda b, entity=None, entities=None: prohibitions_for(b, entity, entities),
    "corrections": lambda b, entity=None, entities=None, active=True: corrections_for(b, entity, entities, active),
    "required_fields": lambda b: _by_binding(b, "required"),
    "choices": lambda b: _by_binding(b, "choice"),
    "given": lambda b: _by_origin(b, "given"),
    "inferred": lambda b: _by_origin(b, "inferred"),
    "open": lambda b: open_fields(b),
    "subject": lambda b, sid=None: central(b) if sid is None else _subject(b, sid),
    "goals": lambda b: goal_weights(b),
    "output": lambda b: output_spec(b),
}


# ---- versioned storage beside the log (shared with artdirection.py)


def _now(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def doc_path(doc):
    p = getattr(doc, "path", doc)
    return p if p.endswith(".easel") or os.path.exists(os.path.join(p, "meta.json")) else p + ".easel"


def _doc_head(path):
    try:
        refs = json.load(open(os.path.join(path, "refs.json")))
        return refs["branches"].get(refs["head"])
    except (OSError, ValueError, KeyError):
        return None


def _atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: f.write(text)
    os.replace(tmp, path)


def diff(a, c, path=""):
    """dotted paths that differ between two revisions"""
    if isinstance(a, dict) and isinstance(c, dict):
        out = []
        for k in sorted(set(a) | set(c)):
            if k == "revision": continue
            out += diff(a.get(k), c.get(k), f"{path}.{k}" if path else k)
        return out
    return [] if a == c else [path or "(root)"]


class Store:
    """a versioned JSON document in the .easel folder. Revisions only go up; a stale writer is refused rather than lost."""

    def __init__(self, doc, stem, schema_key, schema, check):
        self.dir = doc_path(doc); self.stem = stem; self.schema_key = schema_key; self.schema = schema; self.check = check
        if not os.path.isdir(self.dir): raise BadOp(f"{self.dir} is not an easel document", "create the document first")
        self.file = os.path.join(self.dir, f"{stem}.json"); self.log = os.path.join(self.dir, f"{stem}.history.jsonl")

    def exists(self): return os.path.exists(self.file)

    def load(self):
        if not self.exists(): raise BadOp(f"no {self.stem} in {self.dir}", f"save one first ({self.stem}.save)")
        d = json.load(open(self.file))
        got = d.get(self.schema_key)
        if not isinstance(got, int) or got > self.schema:
            raise BadOp(f"{self.file}: {self.schema_key} is {got!r}; this engine reads up to {self.schema}", "upgrade easel or restore the file")
        return d

    def rows(self):
        if not os.path.exists(self.log): return []
        return [json.loads(x) for x in open(self.log) if x.strip()]

    def save(self, data, author="ai", note="", expect=None, force=False):
        """validates, bumps the revision, writes atomically, appends the snapshot. `expect` guards against a writer working from an old copy."""
        fails = [p for p in self.check(data) if p["severity"] == "FAIL"]
        if fails and not force:
            raise BadOp(f"{self.stem} is invalid: " + "; ".join(f"{p['code']} {p['where']}: {p['detail']}" for p in fails[:6]), fails[0]["fix"])
        current = self.load() if self.exists() else None
        rev = current["revision"] if current else 0
        if expect is not None and expect != rev:
            raise BadOp(f"{self.stem} on disk is revision {rev}, this copy is based on {expect}", "load the current revision and merge your change")
        out = copy.deepcopy(data); out["revision"] = rev + 1
        changed = diff(current, out) if current else ["(new)"]
        row = {"revision": out["revision"], "at": _now(), "author": author, "note": note, "doc_head": _doc_head(self.dir), "changed": changed, "doc": out}
        with open(self.log, "a") as f: f.write(json.dumps(row, sort_keys=True) + "\n")   # history first: a crash can only leave a spare row
        _atomic(self.file, json.dumps(out, indent=1, sort_keys=False) + "\n")
        return out

    def history(self):
        return [{k: r.get(k) for k in ("revision", "at", "author", "note", "doc_head", "changed")} for r in self.rows()]

    def revision(self, n):
        for r in self.rows():
            if r["revision"] == n: return r["doc"]
        raise BadOp(f"{self.stem} has no revision {n}", f"history has {[r['revision'] for r in self.rows()]}")


def store(doc): return Store(doc, "brief", "easel_brief", SCHEMA, validate)
def load(doc): return store(doc).load()
def save(doc, b, author="ai", note="", expect=None, force=False): return store(doc).save(b, author, note, expect, force)
def history(doc): return store(doc).history()
def revision(doc, n): return store(doc).revision(n)


# ---- draft: a plain request -> a brief, every value marked given or inferred. Rule based on purpose: the calling AI finishes it.

_AGE_WORDS = {"baby": "infant", "infant": "infant", "toddler": "infant", "child": "child", "kid": "child", "little girl": "child", "little boy": "child", "small girl": "child", "small boy": "child", "young girl": "child", "young boy": "child", "schoolchild": "child",
              "teen": "teen", "teenage": "teen", "teenager": "teen", "schoolgirl": "teen", "schoolboy": "teen", "adolescent": "teen", "young woman": "young_adult", "young man": "young_adult",
              "adult": "adult", "middle-aged": "middle_aged", "middle aged": "middle_aged", "old": "elder", "elderly": "elder", "elder": "elder", "aged": "elder", "ancient": "elder",
              "grandmother": "elder", "grandfather": "elder", "crone": "elder", "old woman": "elder", "old man": "elder"}
_SEX_WORDS = {"girl": "f", "woman": "f", "lady": "f", "heroine": "f", "witch": "f", "queen": "f", "princess": "f", "mother": "f", "grandmother": "f", "crone": "f", "schoolgirl": "f",
              "boy": "m", "man": "m", "gentleman": "m", "hero": "m", "king": "m", "prince": "m", "father": "m", "grandfather": "m", "schoolboy": "m", "monk": "m"}
_HUMAN_NOUNS = ("girl", "boy", "woman", "man", "lady", "child", "kid", "teen", "teenager", "warrior", "knight", "witch", "wizard", "samurai", "ninja", "monk", "pilgrim", "soldier", "hunter", "thief",
                "princess", "prince", "queen", "king", "hero", "heroine", "sailor", "farmer", "detective", "grandmother", "grandfather", "crone", "lamplighter", "singer", "dancer", "mage", "priest", "nun", "schoolgirl", "schoolboy", "person")
_CREATURE_NOUNS = ("dragon", "fox", "wolf", "cat", "dog", "horse", "bird", "raven", "owl", "bear", "deer", "beast", "monster", "demon", "serpent", "snake", "rabbit", "goblin", "troll", "creature", "robot", "golem")
_SPIRIT_NOUNS = ("ghost", "haint", "spirit", "phantom", "wraith", "specter", "spectre", "apparition", "shade")
_OBJECT_NOUNS = ("lantern", "sword", "lamp", "chair", "ship", "boat", "car", "tower", "house", "clock", "bell", "candle", "staff", "book", "door", "window", "tree")
_ENV_NOUNS = ("landscape", "cityscape", "seascape", "skyline", "vista")
_BUILD_WORDS = {"slim": "slim", "slender": "slim", "lanky": "slim", "thin": "slim", "skinny": "slim", "gaunt": "gaunt", "petite": "petite", "tiny": "petite", "athletic": "athletic", "fit": "athletic", "muscular": "muscular", "burly": "muscular",
                "brawny": "muscular", "heavy": "heavy", "fat": "heavy", "plump": "heavy", "stocky": "stocky", "broad": "stocky"}
_EXPRESSIONS = {"angry": "anger", "furious": "anger", "enraged": "anger", "scowling": "anger", "fierce": "anger", "snarling": "anger", "sad": "sadness", "crying": "sadness", "weeping": "sadness", "tearful": "sadness", "melancholy": "sadness", "wistful": "sadness", "lonely": "sadness", "grieving": "sadness",
                "smiling": "joy", "happy": "joy", "joyful": "joy", "laughing": "fun", "grinning": "fun", "playful": "fun", "surprised": "surprise", "shocked": "surprise", "astonished": "surprise", "startled": "surprise",
                "afraid": "fear", "scared": "fear", "terrified": "fear", "frightened": "fear", "worried": "worry", "anxious": "worry", "uneasy": "worry", "tired": "fatigue", "exhausted": "fatigue", "weary": "fatigue",
                "shy": "affection", "blushing": "affection", "tender": "love", "loving": "love", "adoring": "love", "calm": "calm", "serene": "calm", "peaceful": "calm", "determined": "anger", "resolute": "anger", "smug": "fun", "stoic": "calm"}
_MOOD_WORDS = {"eerie": "fear", "creepy": "fear", "haunted": "fear", "scary": "fear", "spooky": "fear", "ominous": "fear", "dreadful": "fear", "romantic": "love", "bittersweet": "sadness", "gloomy": "sadness", "somber": "sadness", "cheerful": "joy", "festive": "fun", "tense": "worry", "peaceful": "calm", "tranquil": "calm", "cosy": "calm", "cozy": "calm"}
_TIMES = {"dawn": "dawn", "sunrise": "dawn", "daybreak": "dawn", "morning": "morning", "noon": "day", "midday": "day", "daytime": "day", "afternoon": "afternoon", "golden hour": "golden_hour", "sunset": "dusk", "dusk": "dusk", "twilight": "dusk", "evening": "evening", "night": "night", "midnight": "night", "moonlit": "night", "nighttime": "night"}
_SEASONS = {"spring": "spring", "springtime": "spring", "summer": "summer", "autumn": "autumn", "fall": "autumn", "winter": "winter"}
_WEATHER = {"rain": "rain", "raining": "rain", "rainy": "rain", "drizzle": "rain", "storm": "storm", "stormy": "storm", "thunderstorm": "storm", "snow": "snow", "snowy": "snow", "snowing": "snow", "blizzard": "snow", "fog": "fog", "foggy": "fog", "mist": "fog", "misty": "fog", "wind": "wind", "windy": "wind", "windswept": "wind", "overcast": "overcast", "cloudy": "overcast", "clear sky": "clear", "sunny": "clear"}
_SHOTS = {"establishing shot": "ES", "extreme wide": "ES", "long shot": "LS", "wide shot": "WS", "full body": "WS", "full-body": "WS", "full figure": "WS", "medium shot": "MS", "mid shot": "MS", "waist up": "MS", "waist-up": "MS", "bust": "MCU", "medium close-up": "MCU", "medium close up": "MCU", "portrait of": "MCU", "headshot": "CU", "close-up": "CU", "close up": "CU", "closeup": "CU", "extreme close-up": "ECU", "extreme close up": "ECU", "over the shoulder": "OTS"}
_ANGLES = {"low angle": "low", "from below": "low", "worm's eye": "low", "high angle": "high", "from above": "high", "bird's eye": "birds_eye", "birds eye": "birds_eye", "overhead": "birds_eye", "dutch angle": "canted", "canted": "canted", "tilted camera": "canted", "eye level": "eye_level"}
_VIEWS = {"three-quarter": "three_quarter", "three quarter": "three_quarter", "3/4 view": "three_quarter", "profile": "profile", "side view": "profile", "from the side": "profile", "frontal": "frontal", "front view": "frontal", "facing the viewer": "frontal", "from behind": "back", "back view": "back"}
_IDIOMS = {"anime": "anime", "manga": "manga", "comic book": "comic", "comic": "comic", "superhero": "comic", "photorealistic": "realistic", "realistic": "realistic", "painterly": "painterly", "oil painting": "painterly", "watercolour": "painterly", "watercolor": "painterly", "cartoon": "cartoon", "chibi": "chibi", "super deformed": "chibi", "horror": "horror_ink", "storybook": "storybook", "picture book": "storybook"}
_LIGHT = {"candlelit": ("candle", "warm"), "candlelight": ("candle", "warm"), "firelight": ("fire", "warm"), "torchlight": ("fire", "warm"), "lantern light": ("lantern", "warm"), "moonlight": ("moon", "cool"), "moonlit": ("moon", "cool"), "neon": ("neon signs", "mixed"), "sunlight": ("sun", "warm"), "backlit": ("rim behind subject", None), "rim light": ("rim behind subject", None), "spotlight": ("spot", None), "golden light": ("sun", "warm")}
_LIGHT_QUALITY = {"harsh": "hard", "hard light": "hard", "soft light": "soft", "diffused": "soft", "dramatic lighting": "hard", "gentle light": "soft"}
_COLOURS = "red|crimson|scarlet|orange|amber|gold|golden|yellow|green|emerald|teal|cyan|blue|indigo|navy|violet|purple|magenta|pink|white|black|grey|gray|silver|brown|auburn|blond|blonde"
_GARMENT_NOUNS = "dress|gown|robe|kimono|hanfu|qipao|cheongsam|sari|tunic|coat|overcoat|trench coat|jacket|blazer|cloak|cape|shawl|poncho|hoodie|sweater|cardigan|vest|waistcoat|shirt|blouse|tee|t-shirt|top|bodice|corset|skirt|kilt|trousers|pants|jeans|shorts|leggings|uniform|suit|tuxedo|armor|armour|breastplate|cuirass|chainmail|leathers|rags|pajamas|pyjamas|swimsuit|bikini|apron|habit"
_DESC_NOUNS = "hair|eyes|ponytail|braid|braids|scarf|sash|cloak|cape|coat|dress|robe|armor|armour|hood|hat|mask|staff|sword|spear|bow|tail|wings|horns|beard|moustache|necklace|pendant|boots|gloves"
_CLAUSE = r"[^,.;:!?]+?"
_STOP_AT = r"(?=\s+(?:in|at|on|under|beneath|against|during|while|as|near|by|holding|wearing|looking|with)\b|[,.;:!?]|$)"
# Studios and named artists are recorded so the caller can translate them; art direction itself may only hold relationships (see artdirection.NAME_ONLY).
_NAMES_TO_TRANSLATE = ("ghibli", "miyazaki", "disney", "pixar", "dreamworks", "shinkai", "kyoani", "kyoto animation", "ufotable", "trigger", "toei", "mappa", "cartoon saloon", "moebius", "mignola", "frazetta", "sargent")


def _find(low, table):
    """the longest lexicon phrase present and not negated -> (canonical, matched text, position)"""
    for phrase in sorted(table, key=len, reverse=True):
        for m in re.finditer(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", low):
            if not _negated(low, m.start()): return table[phrase], phrase, m.start()
    return None


def _negated(low, at):
    return bool(re.search(r"\b(no|not|without|never|don't|do not|avoid)\s+(\w+\s+){0,1}$", low[max(0, at - 24):at]))


def _noun(low, nouns):
    best = None
    for n in nouns:
        m = re.search(r"\b" + n + r"s?\b", low)
        if m and not _negated(low, m.start()) and (best is None or m.start() < best[1]): best = (n, m.start())
    return best[0] if best else None


def _name(text):
    m = re.search(r"\b(?:named|called)\s+([A-Z][\w'-]+)", text)
    if m: return m.group(1)
    m = re.match(r"([A-Z][a-z]{2,})(?:\s*[,:]|\s+(?:is|stands|holds|sits|runs|fights|waits|leaps|looks|the)\b)", text)
    return m.group(1) if m else None


def draft(request, sid=None, **hints):
    """-> brief. `given` values carry the words they came from; `inferred` ones say why. open_questions is the calling AI's to-do list."""
    text = " ".join(str(request).split()); low = text.lower()
    b = blank(title=text[:70], request=text)
    name = _name(text)
    s = new_subject(sid or (name.lower() if name else "subject"))
    b["subjects"].append(s)
    def given(path, v, ev):     # the words are the person's but the reading is this parser's: correct_extracted may re-file it
        f = field(v, "given", evidence=ev); f["extracted"] = True; _plant_field(b, s, path, f)
    infer = lambda path, v, why, explore=None: _plant_field(b, s, path, field(v, "inferred", why=why, explore=explore))
    dflt = lambda path, v, why, explore=None: _plant_field(b, s, path, field(v, "default", why=why, explore=explore))

    # subject
    human, creature, spirit, obj, envn = _noun(low, _HUMAN_NOUNS), _noun(low, _CREATURE_NOUNS), _noun(low, _SPIRIT_NOUNS), _noun(low, _OBJECT_NOUNS), _noun(low, _ENV_NOUNS)
    pick = next(((k, n) for k, n in (("spirit", spirit), ("creature", creature), ("character", human), ("object", obj), ("environment", envn)) if n), None)
    if name: given("name", name, name)
    if pick: given("kind", pick[0], pick[1]); given("description", _phrase(text, pick[1]), pick[1])
    elif name: infer("kind", "character", "a proper name and no other subject noun")
    kind = value(b, f"subjects.{s['id']}.kind")

    if kind == "character":
        a = _find(low, _AGE_WORDS); m = re.search(r"\b(\d{1,3})[- ]year[- ]old\b", low)
        if m:
            yrs = int(m.group(1)); given("age_years", yrs, m.group(0))
            band = "infant" if yrs < 3 else "child" if yrs < 13 else "teen" if yrs < 18 else "young_adult" if yrs < 26 else "adult" if yrs < 45 else "middle_aged" if yrs < 65 else "elder"
            infer("age", band, f"{yrs} years old")
        elif a: given("age", a[0], a[1])
        sx = _find(low, _SEX_WORDS)
        if sx: given("sex", sx[0], sx[1])
        bd = _find(low, _BUILD_WORDS)
        if bd: given("build", bd[0], bd[1])

    feats = [f"{mm.group(1)} {mm.group(2)}" for mm in re.finditer(rf"\b({_COLOURS})\s+({_DESC_NOUNS})\b", low) if not _negated(low, mm.start())]
    worn = re.findall(rf"\bwearing\s+({_CLAUSE}){_STOP_AT}", text)
    withs = [w.strip() for x in re.findall(rf"\bwith\s+({_CLAUSE}){_STOP_AT}", text) if not re.match(r"(?i)(a\s+)?(soft|hard|gentle|harsh|warm|cool)\s+light", x) for w in re.split(r"\s+and\s+", x)]
    withs = [w for w in withs if w.lower() not in feats]
    if feats + withs: given("identifying_features", _dedupe(feats + withs), "; ".join(_dedupe(feats + withs)))
    # "in a teal dress" / "dressed in leathers" is costume wording, not a place (found by a real drawing session, tool_findings 1)
    _garb_at = rf"(?:\s+(?!(?:in|at|on|under|beneath|against|during|while|as|near|by|holding|wearing|looking|with)\b)\w[\w-]*)*?\s+(?:{_GARMENT_NOUNS})s?"
    garb = [m for m in re.finditer(rf"\b(?:dressed\s+)?in\s+((?:(?:an?|the|her|his|their|its)\s+)?[\w-]+{_garb_at}|(?:{_GARMENT_NOUNS})s?){_STOP_AT}", text, re.I) if not _negated(low, m.start()) and not re.search(r"(?i)\b(room|shop|store|hall|house|closet|wardrobe|attic)\b", m.group(1))]
    worn += [m.group(1).strip() for m in garb if m.group(1).strip() not in worn]
    if worn: given("costume", worn, "; ".join(["wearing " + w if w not in [m.group(1).strip() for m in garb] else w for w in worn]))

    # action, gaze, expression
    act = re.search(rf"\b(holding|wielding|gripping|carrying|running|leaping|jumping|fighting|swinging|striking|climbing|dancing|sitting|kneeling|standing|walking|waiting|reading|singing|floating|hovering|crouching|bracing|reaching|praying|sleeping|peering)\b({_CLAUSE}){_STOP_AT}", text, re.I)
    if act: given("action", act.group(0).strip(), act.group(0).strip())
    gz = re.search(rf"\b(looking|staring|gazing|glancing|peering|glaring|eyes)\s+(at|up|down|away|back|toward|towards|over|out|into|off)\b({_CLAUSE})?{_STOP_AT}", text, re.I)
    if gz: given("gaze", gz.group(0).strip(), gz.group(0).strip())
    ex = _find(low, _EXPRESSIONS)
    if ex: given("expression", ex[1], ex[1])
    mw = _find(low, _MOOD_WORDS)
    if ex: infer("mood", ex[0], f"expression '{ex[1]}'")
    if mw: _plant_field(b, s, "mood", field(mw[0], "given", evidence=mw[1]))

    # environment
    taken = [m.span() for m in (act, gz) if m]
    taken += [m.span() for m in garb]
    places = [m for m in re.finditer(rf"\b(in|inside|within|at|on|beneath|under|atop)\s+((?:an?|the)\s+{_CLAUSE}){_STOP_AT}", text)
              if not any(a <= m.start() < e for a, e in taken) and not re.search(r"(?i)\b(style|light|shadow|rain|snow|fog|mist|storm|shot|view|viewer|angle|background|lens)\b", m.group(2))]
    places.sort(key=lambda m: m.group(1).lower() not in ("in", "inside", "within"))   # "in a courtyard" names a place more surely than "on a hoard"
    if places: given("environment.place", places[0].group(2).strip(), places[0].group(0).strip())
    t = _find(low, _TIMES)
    if t: given("environment.time_of_day", t[0], t[1])
    sn = _find(low, _SEASONS)
    if sn: given("environment.season", sn[0], sn[1])
    w = _find(low, _WEATHER)
    if w: given("environment.weather", w[0], w[1])
    if t and not w: infer("environment.weather", "clear", "a time of day with no weather named", ["overcast", "fog"])

    # camera
    sh = _find(low, _SHOTS); an = _find(low, _ANGLES); vw = _find(low, _VIEWS)
    portrait_word = re.search(r"\bportrait\b", low) and not re.search(r"portrait (?:orientation|format|mode)", low)
    if sh: given("camera.shot", sh[0], sh[1])
    elif portrait_word: given("camera.shot", "MCU", "portrait")
    elif act and kind == "character": infer("camera.shot", "WS", "an action reads through the whole body (DATA/camera/shot_types.json: WS 'broad action, fights')", ["MS"])
    else: dflt("camera.shot", "MS" if kind == "character" else "LS", "nothing said; a first framing to start from", ["WS", "MCU"])
    if an: given("camera.angle", an[0], an[1])
    else: dflt("camera.angle", "eye_level", "nothing said; neutral and stable (DATA/camera/shot_types.json angles)", ["low", "high"])
    if vw: given("camera.viewpoint", vw[0], vw[1])
    else: dflt("camera.viewpoint", "three_quarter", "best readability, most used (DATA/camera/shot_types.json angles)", ["profile"])
    infer("camera.height", {"low": "ground", "high": "above", "birds_eye": "overhead"}.get(value(b, "camera.angle"), "eye"), "follows the camera angle (DATA/layout/layout_rules.json HL_EYE_TIED)")

    # output
    size = re.search(r"\b(\d{3,5})\s*[x×]\s*(\d{3,5})\b", low)
    if size: given("output.w", int(size.group(1)), size.group(0)); given("output.h", int(size.group(2)), size.group(0))
    else:
        ratio = re.search(r"\b(16:9|4:3|1:1|3:4|9:16|2:3|3:2)\b", low)
        named = "square" if re.search(r"\bsquare\b", low) else "portrait" if re.search(r"\b(portrait (?:orientation|format)|phone wallpaper|poster)\b", low) else "landscape" if re.search(r"\b(landscape (?:orientation|format)|widescreen)\b", low) else None
        table = {"16:9": (1920, 1080), "4:3": (1600, 1200), "1:1": (1500, 1500), "3:4": (1200, 1600), "9:16": (1080, 1920), "2:3": (1200, 1800), "3:2": (1800, 1200), "square": (1500, 1500), "portrait": (1200, 1600), "landscape": (1600, 1200)}
        if ratio or named:
            key = ratio.group(1) if ratio else named
            infer("output.w", table[key][0], f"'{key}'"); infer("output.h", table[key][1], f"'{key}'")
        else:
            wide = value(b, "camera.shot") in ("ES", "LS")
            dflt("output.w", 1600 if wide else 1200, "nothing said", [1920]); dflt("output.h", 1200 if wide else 1600, "nothing said", [1080])
    if re.search(r"\b4k\b", low): given("output.target_px", 3840, "4k")

    # lighting and colour
    li = _find(low, _LIGHT)
    if li:
        given("lighting.key", li[0][0], li[1])
        if li[0][1]: infer("lighting.temperature", li[0][1], f"'{li[1]}'")
    q = _find(low, _LIGHT_QUALITY)
    if q: given("lighting.quality", q[0], q[1])
    words = [c for c in ("muted", "desaturated", "pastel", "vivid", "saturated", "monochrome", "warm", "cool", "earthy", "neon") if re.search(r"\b" + c + r"\b", low)]
    if words: given("colour.intent", " ".join(words), ", ".join(words))
    if "monochrome" in words or "muted" in words or "desaturated" in words: infer("colour.saturation", "restrained", "colour words in the request")
    elif "vivid" in words or "saturated" in words or "neon" in words: infer("colour.saturation", "strong", "colour words in the request")

    # treatment
    idm = _find(low, _IDIOMS)
    if idm: given("treatment.idiom", idm[0], idm[1])
    elif kind == "spirit": infer("treatment.idiom", "horror_ink", "a spirit with no style named", ["storybook", "anime"])
    else: dflt("treatment.idiom", "anime", "nothing said; easel's most developed idiom", ["comic", "realistic"])
    idiom = value(b, "treatment.idiom")
    r0, x0, s0 = {"anime": (.25, .35, .55), "manga": (.25, .4, .6), "comic": (.5, .55, .4), "realistic": (.92, .05, .1), "painterly": (.7, .2, .3), "cartoon": (.1, .75, .75), "chibi": (.05, .95, .85), "horror_ink": (.45, .5, .45), "storybook": (.3, .4, .65)}[idiom]   # estimated starting points
    why = f"starting point for the {idiom} idiom (estimated)"
    infer("treatment.realism", r0, why); infer("treatment.exaggeration", x0, why); infer("treatment.simplification", s0, why)
    for mm in re.finditer(r"\b(?:very|highly|extremely)\s+(exaggerated|stylized|stylised|simplified|detailed|realistic)\b", low):
        key = {"exaggerated": ("treatment.exaggeration", min(1, x0 + .3)), "stylized": ("treatment.realism", max(0, r0 - .2)), "stylised": ("treatment.realism", max(0, r0 - .2)), "simplified": ("treatment.simplification", min(1, s0 + .3)), "detailed": ("treatment.simplification", max(0, s0 - .3)), "realistic": ("treatment.realism", min(1, r0 + .3))}[mm.group(1)]
        _plant_field(b, s, key[0], field(key[1], "given", evidence=mm.group(0)))

    # requirements and prohibitions in so many words
    for m in re.finditer(rf"\b(?:must|has to|have to|needs? to)\s+(?:show|have|include|wear|keep|be)\s+({_CLAUSE})(?=[,.;:!?]|$)", text, re.I):
        add_requirement(b, m.group(1).strip(), s["id"], source="request")
    for f in _dedupe(feats + withs): add_requirement(b, f, s["id"], source="request")
    for m in re.finditer(rf"(?:\b(?:do not|don't|must not|mustn't|never)\s+(?:change|alter|show|draw|use|add|remove|include)\s+|\b(?:avoid|without)\s+|(?:^|[,.;:]\s*)no\s+)({_CLAUSE})(?=[,.;:!?]|$)", text, re.I):
        add_prohibition(b, m.group(1).strip(), s["id"], match=[" ".join(sorted(_words(m.group(1)))) or m.group(1).strip().lower()], source="request")

    # goals from plain words; the rest are defaults
    goals = {}
    if re.search(r"\b(readable|legible|read at (?:a )?small|icon|thumbnail)\b", low): goals["readability"] = 3.0
    if re.search(r"\b(highly detailed|intricate|lots of detail)\b", low): goals["detail"] = 3.0
    b["goals_origin"] = "given" if goals else "default"
    if goals: b["goals"] = goals
    else: b["goals"] = {"readability": 2.0, "mood": 2.0, "detail": 1.0} if kind == "spirit" else {"readability": 2.0, "likeness": 2.0, "detail": 1.0} if value(b, "camera.shot") in ("MCU", "CU", "ECU") else {"readability": 3.0, "motion": 2.0, "detail": 1.0} if act else {"readability": 2.0, "detail": 1.0}

    # names the art direction may not hold
    named = [n for n in _NAMES_TO_TRANSLATE if n in low]
    b["open_questions"] = [{"path": p, "ask": _ask(p)} for p in open_fields(b)]
    for n in named:
        b["open_questions"].append({"path": "treatment.idiom", "ask": f"'{n}' is a name, not a direction: state the relationships you mean (shapes, line, value, colour, background treatment)", "name": n})
    for k, v in hints.items():
        p = k.replace("__", ".")
        if p in SCENE_FIELDS: _plant_field(b, s, p, field(v, "given", evidence="caller hint"))
        elif p in SUBJECT_FIELDS: _plant_field(b, s, p, field(v, "given", evidence="caller hint"))
        else: raise BadOp(f"hint '{k}' names no field", "use environment__weather style keys, or a subject field")
    return b


def _plant_field(b, s, path, f):
    if path in SUBJECT_FIELDS: s[path] = f
    else: _plant(b, path, f)


def _phrase(text, noun):
    m = re.search(rf"\b((?:(?:an?|the)\s+)?(?:[\w'-]+\s+){{0,3}}{noun}s?)\b", text, re.I)
    return re.sub(r"(?i)^(of|in|at|on)\s+", "", m.group(1).strip()) if m else noun


def _dedupe(xs):
    out = []
    for x in xs:
        if x.strip() and x.strip().lower() not in [y.lower() for y in out]: out.append(x.strip())
    return out


def _ask(path):
    leaf = path.split(".")[-1].replace("_", " ")
    return {"moment": "which instant of the story is this, and what just happened or is about to?", "atmosphere": "what should the air feel like?", "intent": "what should it make the viewer feel, and how does light or colour say it?", "personality": "two or three traits that should show in the design"}.get(path.split(".")[-1], f"decide {leaf}")


# ---- CLI (no easel.py change needed to use it)


def verdict(tool, probs, **extra):
    fail = any(p["severity"] == "FAIL" for p in probs)
    return {"tool": tool, "result": "FAIL" if fail else "WARN" if probs else "PASS", "problems": probs, **extra}, 1 if fail else 0


def _load_any(p):
    if os.path.isdir(p) or p.endswith(".easel"): return load(p)
    return json.load(open(p))


def main(argv):
    if len(argv) < 2 or argv[0] not in ("draft", "validate", "show", "history"):
        print(json.dumps({"tool": "easel.brief", "result": "FAIL", "problems": [P("BAD_INPUT", "argv", "usage", "brief.py draft TEXT [--out FILE] | validate FILE-or-DOC | show DOC | history DOC")]}, indent=1)); return 2
    cmd, arg = argv[0], argv[1]
    try:
        if cmd == "draft":
            b = draft(arg); probs = validate(b)
            if "--out" in argv: json.dump(b, open(argv[argv.index("--out") + 1], "w"), indent=1)
            out, rc = verdict("easel.brief.draft", probs, brief=b, next_actions=[f"fill {q['path']}: {q['ask']}" for q in b["open_questions"]][:20])
        elif cmd == "validate":
            b = normalize(_load_any(arg)); out, rc = verdict("easel.brief.validate", validate(b), open=open_fields(b))
        elif cmd == "show":
            b = _load_any(arg); out, rc = verdict("easel.brief.show", validate(b), brief=b)
        else:
            out, rc = verdict("easel.brief.history", [], history=history(arg))
    except (BadOp, OSError, ValueError) as e:
        out, rc = verdict("easel.brief", [P("BAD_INPUT", cmd, str(e), getattr(e, "fix", "check the arguments"))])
    print(json.dumps(out, indent=1)); return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
