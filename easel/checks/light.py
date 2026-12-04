"""light checks: cues that contradict each other, and light items that lost their footing.

All WARN (a contradiction can be intentional: a horror shot may want it), each with a planted case in tests/test_light.py. They check direction and
bookkeeping only, not whether the lighting is beautiful. Hand-drawn shadows (role shade/cast without a pass) are read too, so a repaint that argues with
the rig is caught. Nothing runs on a drawing without a light guide, except the cross-form direction check on three or more owned shadows."""
import numpy as np
from shapely import affinity
from shapely.ops import unary_union
from core import raw_items, pen
import scene as SC
import light as LT

MIN_OFFSET = 0.05            # shadow centroid must be this far off the owner's centroid (share of sqrt(area)) to count as having a side. estimated
AGAINST = 0.3                # cos threshold: shadow side leaning toward the light
TWO_KEYS_DEG = 75            # two keys further apart than this read as two suns. estimated
ESCAPE_SHARE = 0.02          # same threshold as checks/scene_integrity.py
AO_MAX = 0.4                 # stacked occlusion darker than this reads as a dirty outline. estimated


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _geom(it):
    g = it.get("geom") if it.get("kind") == "region" or it.get("geom") is not None else None
    return g if g is not None and not g.is_empty else SC.item_geom(it)


def _centroid_v(a, b):
    ca, cb = a.centroid, b.centroid
    return np.array([ca.x - cb.x, ca.y - cb.y])


def _key_xy(g, owner):
    if g["type"] == "directional": return np.array(g["dir"][:2], float)
    if g.get("pos"):
        c = owner.centroid; return np.array([g["pos"][0] - c.x, g["pos"][1] - c.y], float)
    return None


def _stack_alpha(pieces):
    a = 0.0
    for _, _, o in pieces: a = a + o * (1 - a)
    return a


def check(st, ctx):
    probs = []
    rig = []
    idx = {}
    for L in st.layers:
        for it in raw_items(L):
            idx.setdefault(it["id"], []).append((L, it))
            if L.kind == "guide" and "light_guide" in it: rig.append(it["light_guide"])
    keys = [g for g in rig if g["role"] in ("key",)]
    li = [(L, it) for L in st.layers for it in raw_items(L) if "light" in it]
    stats = {"guides": len(rig), "items": len(li), "stale": 0, "orphans": 0, "escapes": 0}
    if not rig and not li:
        return _cross_form_only(st, probs, stats, idx)
    # ---- two keys that argue
    dirs = [g for g in keys if g["type"] == "directional" and g["intensity"] >= 0.6]
    for i, a in enumerate(dirs):
        for b in dirs[i + 1:]:
            deg = float(np.degrees(np.arccos(np.clip(np.dot(a["dir"], b["dir"]), -1, 1))))
            if deg > TWO_KEYS_DEG:
                probs.append(P("LIGHT_TWO_KEYS", f"{a['id']}, {b['id']}", f"two key lights {deg:.0f} deg apart", "make one a fill, or a practical with a visible source"))
    # ---- each generated item
    sigs = {g["id"]: g["sig"] for g in rig}
    forms = {}
    for L, it in li:
        m = it["light"]; own = idx.get(m["owner"])
        if not own:
            stats["orphans"] += 1
            probs.append(P("LIGHT_ORPHAN", it["id"], f"owner '{m['owner']}' no longer exists", "re-run the pass, or delete the item")); continue
        og = _geom(own[0][1]); g = SC.item_geom(it)
        if m["role"] == "shade" and m.get("guides") is not None and not g is None: forms[m["owner"]] = it
        for gid, sg in (m.get("light") or {}).items():
            if gid != "(global)" and gid not in sigs:
                stats["orphans"] += 1
                probs.append(P("LIGHT_ORPHAN", it["id"], f"made from guide '{gid}', which no longer exists", f"restore the guide or re-run pass {m['pass']}"))
            elif gid in sigs and sigs[gid] != sg:
                stats["stale"] += 1
                probs.append(P("LIGHT_STALE", it["id"], f"made under an older '{gid}' light", f"move lights with update, not a fresh guide op; or re-run pass {m['pass']}"))
        if g is None or g.is_empty or og is None or og.is_empty: continue
        out = g.difference(og.buffer(.3)).area / max(g.area, 1e-6)
        if out > ESCAPE_SHARE:
            stats["escapes"] += 1
            probs.append(P("LIGHT_ESCAPE", it["id"], f"{out * 100:.0f}% of {it['id']} lies outside its owner {m['owner']}", "re-run the pass, or clip the override"))
        v = _centroid_v(g, og) / max(np.sqrt(og.area), 1e-6)
        # a generated shadow follows the light by construction; only an override can make it argue (and a centroid test on a bent limb would be noise)
        if m["role"] == "shade" and m.get("guides") is not None and it.get("light_overrides"):
            direction = _shadow_dir(rig, m, og); n = float(np.hypot(*v))
            if direction is not None and n > MIN_OFFSET and float(np.dot(v / n, direction)) > AGAINST:
                probs.append(P("LIGHT_SHADOW_AGAINST_KEY", it["id"], f"{it['id']} sits on the side of {m['owner']} toward the light", "if deliberate, keep the override; otherwise remove it"))
        if m["role"] == "cast" and m.get("casters") and it.get("light_overrides"):
            direction = _shadow_dir(rig, m, og)
            casters = unary_union([SC.item_geom(idx[c][0][1]) for c in m["casters"] if c in idx]) if any(c in idx for c in m["casters"]) else None
            if direction is not None and casters is not None:
                try: exposed = g.difference(casters.buffer(0.4))
                except Exception: exposed = g
                if not exposed.is_empty and exposed.area > 0.3 * g.area:
                    # slide the shadow along the light both ways: if sliding it AWAY from the light overlaps the caster more, the shadow fell toward the light
                    d = 0.4 * np.sqrt(max(g.area, 1e-6)); dx, dy = direction[0] * d, direction[1] * d
                    toward = affinity.translate(g, dx, dy).intersection(casters).area
                    away = affinity.translate(g, -dx, -dy).intersection(casters).area
                    if g.area > 30 and away > 1.35 * toward + 0.5:
                        probs.append(P("LIGHT_SHADOW_AGAINST_KEY", it["id"], f"cast shadow {it['id']} falls from {m.get('caster')} toward the light", "if deliberate, keep the override; otherwise remove it"))
        if m["role"] == "rim":
            g0 = next((x for x in rig if x["id"] == m.get("guide")), None)
            if g0 is not None:
                k = _key_xy(g0, og); n = float(np.hypot(*v))
                if k is not None and n > 0.15 and float(np.dot(v / n, k / (np.hypot(*k) or 1))) < -0.6:
                    probs.append(P("LIGHT_RIM_OFF_SIDE", it["id"], f"rim {it['id']} is on the side away from its light", "check the rim guide's direction"))
        if m["role"] == "ao" and _stack_alpha(it["pieces"]) > AO_MAX:
            probs.append(P("LIGHT_AO_HEAVY", it["id"], f"contact shadow stacks to {_stack_alpha(it['pieces']):.2f}", "lower contact_strength: occlusion should be a whisper"))
        if m["role"] == "bounce":
            hot = _bounce_hot(st, own[0][1], it)
            if hot is not None: probs.append(P("LIGHT_BOUNCE_HOT", it["id"], f"bounce reaches L* {hot[0]:.0f}, above the lit base {hot[1]:.0f}", "reflected light stays inside the shadow family (Speed SPD-R14): lower intensity"))
        if m["role"] == "highlight" and m["owner"] in forms:
            f = SC.item_geom(forms[m["owner"]])
            if f is not None and not f.is_empty and g.intersection(f).area > 0.6 * g.area:
                probs.append(P("LIGHT_HIGHLIGHT_IN_SHADOW", it["id"], "the highlight sits inside the form shadow", "a highlight belongs on the lit side"))
    # ---- hand-drawn shadows that argue with the key
    if keys:
        direction_key = keys[0]
        for iid, links in st.links.items():
            for l in links:
                if l["role"] not in SC.SHADE_ROLES or iid not in idx: continue
                it = idx[iid][0][1]
                if "light" in it or (l["entity"] in st.entities and st.entities[l["entity"]]["kind"] == "feature"): continue   # a drawn lid shadow is a convention, not a light cue
                own = _owner_geom(st, idx, l)
                g = SC.item_geom(it)
                if own is None or g is None or g.is_empty: continue
                v = _centroid_v(g, own) / max(np.sqrt(own.area), 1e-6); n = float(np.hypot(*v))
                k = _key_xy(direction_key, own)
                if k is not None and n > MIN_OFFSET and float(np.dot(v / n, k / (np.hypot(*k) or 1))) > AGAINST:
                    probs.append(P("LIGHT_SHADOW_AGAINST_KEY", iid, f"hand-drawn shadow {iid} is on the side of {l['owner'] or l['entity']} toward the key light", "redraw it on the far side, or let a light_pass own this surface"))
    for g in rig:
        if g["role"] == "practical" and g.get("source") and g["source"] not in idx:
            probs.append(P("LIGHT_PRACTICAL_NO_SOURCE", g["id"], f"practical light names source '{g['source']}', which does not exist", "draw the lamp, or remove source"))
    _cross_forms(st, probs, stats, idx)
    return probs, {"light": stats}


def _shadow_dir(rig, m, og):
    wanted = [m["guide"]] if m.get("guide") else (m.get("guides") or [])
    for g in rig:
        if g["id"] in wanted:
            k = _key_xy(g, og)
            if k is None or float(np.hypot(*k)) < 1e-6: return None
            return k / np.hypot(*k)
    return None


def _owner_geom(st, idx, link):
    own = link["owner"]
    if own in st.entities or own is None: return SC.geometry_of(st, own or link["entity"], role=SC.BASE_ROLES, deep=False)
    gs = [_geom(it) for _, it in idx.get(own, [])]
    gs = [g for g in gs if g is not None and not g.is_empty]
    return unary_union(gs) if gs else None


def _bounce_hot(st, owner, it):
    """composite L* of the bounce over the shadow tone against the owner's lit base"""
    base = owner["pieces"][0][1] if owner.get("pieces") else None
    if base is None: return None
    Lb = float(pen.lab(np.array(pen._hex(base)))[0])
    col = np.array(pen._hex(it["pieces"][0][1]), float)
    a = _stack_alpha(it["pieces"]); dark = np.array(pen._hex(pen.ramp(base)["shadow"]), float)
    mix = dark * (1 - a) + col * a; L = float(pen.lab(mix)[0])
    return (L, Lb) if L > Lb + 1.0 else None


def _cross_forms(st, probs, stats, idx):
    """forms lit by one light shade on one side: an outlier form contradicts the others even with no rig to compare against"""
    vs = []
    for iid, links in st.links.items():
        for l in links:
            if l["role"] != "shade" or iid not in idx: continue
            it = idx[iid][0][1]
            g = SC.item_geom(it); own = _owner_geom(st, idx, l)
            if own is None or g is None or g.is_empty or own.area < 40: continue
            v = _centroid_v(g, own) / max(np.sqrt(own.area), 1e-6)
            if float(np.hypot(*v)) > MIN_OFFSET: vs.append((iid, v / float(np.hypot(*v)), own.area))
    if len(vs) < 3 or any("light_guide" in it for L in st.layers if L.kind == "guide" for it in raw_items(L)): return
    mean = sum(v * np.sqrt(a) for _, v, a in vs); n = float(np.hypot(*mean))
    if n < 1e-6: return
    mean = mean / n
    for iid, v, a in vs:
        if float(np.dot(v, mean)) < -0.2:
            probs.append(P("LIGHT_CROSS_FORM", iid, f"shadow on {iid} faces the opposite way from the other forms' shadows", "one light, one side: move or redraw this shadow"))


def _cross_form_only(st, probs, stats, idx):
    _cross_forms(st, probs, stats, idx)
    return probs, ({"light": stats} if probs else {})


CHECKS = {"light": check}
