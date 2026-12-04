"""hair checks (Phase 14), run on heads built with volume hair. Mechanical faults only: checks cannot judge appeal.

 HAIR_DETACHED_LOCK   a lock item no longer overlaps its mass's other hair (FAIL) or its root has left the scalp (WARN: an item was moved/edited out from its root)
 HAIR_REPEATED_SPIKES lock tips in one mass evenly spaced and equally long: a saw (DATA/costumes banana_lock: 'vary width/length, never uniform', estimated CV limits)
 HAIR_HELMET          the upper silhouette follows the skull at near-constant clearance with almost nothing breaking it
 HAIR_NO_CLEARANCE    the hair sits on the skull line at the crown: flat or wet looking (manga_big hair volume p70; NOTES check HAIR_FLAT threshold .05)
 HAIR_NO_TIERS        no secondary or accent marks: one flat mass
Every lock id is compared with what the model recorded at build time, and the current items are what is measured."""
import math
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

CLEAR_MIN = .05          # H, the book check (NOTES_characters) HAIR_FLAT
SPACE_CV = .26           # coefficient of variation of neighbouring tip spacing; below it, and length CV below LEN_CV, a row of >=5 tips reads as a saw (estimated from the test styles: evenly stamped rows measure .1-.2, jagged-by-design rows .3-.6)
LEN_CV = .16
HELMET_FLAT = .018       # H, std of the silhouette's clearance from the skull over the crown (estimated: measured .05-.09 on styles with real silhouettes, under .02 on a bare cap)
HELMET_NOTCH = 6         # concave corners: a bare cap has its parting and temples; lobes and slots have many more (estimated)
HELMET_BREAKS = 4        # convex corners on the whole silhouette outline: a cap with no spikes, tips or tails has almost none


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _items(st):
    return {it["id"]: (L, it) for L in st.layers for it in getattr(L, "items", []) if isinstance(it, dict)}


def _geom(it):
    import scene as SC
    return SC.item_geom(it) if it is not None else None


def spike_stats(tips, lengths):
    """(spacing CV, length CV) of a row of tips ordered across the head; (1, 1) when there are too few to judge"""
    tips = np.asarray(tips, float); lengths = np.asarray(lengths, float)
    if len(tips) < 4: return 1.0, 1.0
    order = np.argsort(tips[:, 0]); d = np.linalg.norm(np.diff(tips[order], axis=0), axis=1)
    cvs = float(np.std(d) / (np.mean(d) + 1e-6)); cvl = float(np.std(lengths) / (np.mean(lengths) + 1e-6))
    return cvs, cvl


def silhouette_breaks(ring, min_turn=35.0):
    """how many convex corners sharper than min_turn the outline has: tips and tails, the things that keep a mass from being a helmet"""
    r = np.asarray(ring, float)[:-1] if len(ring) > 3 and ring[0] == ring[-1] else np.asarray(ring, float)
    if len(r) < 8: return 0
    a = np.roll(r, 1, axis=0) - r; b = np.roll(r, -1, axis=0) - r
    ang = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1)))
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    area_sign = np.sign(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
    convex = np.sign(cross) == -area_sign
    return int(np.sum((ang < 180 - min_turn) & convex))


def silhouette_notches(ring, min_turn=30.0):
    """concave corners of an outline: scallops and the slots between locks read as breaks too"""
    r = np.asarray(ring, float)[:-1] if len(ring) > 3 and ring[0] == ring[-1] else np.asarray(ring, float)
    if len(r) < 8: return 0
    a = np.roll(r, 1, axis=0) - r; b = np.roll(r, -1, axis=0) - r
    ang = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1)))
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; area_sign = np.sign(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
    return int(np.sum((ang < 180 - min_turn) & (np.sign(cross) == area_sign)))


def check(st, ctx):
    ps = getattr(st, "portraits", {}) or {}
    heads = {n: p for n, p in ps.items() if p.get("forms") and "hair" in p["forms"]}
    if not heads: return [], {}
    probs = []; stats = {"heads": sorted(heads), "tiers": {}}
    items = _items(st)
    for name, p in heads.items():
        h = p["forms"]["hair"]; H = float(h["head_h"]); stats["tiers"][name] = h["tiers"]
        hair_geom = {}
        for iid, (L, it) in items.items():
            if iid.startswith(name + "_") and L.name.endswith(("hair_back", "hair_front")) and "_hm_" in iid:
                g = _geom(it)
                if g is not None and not g.is_empty: hair_geom[iid] = g
        mass_u = unary_union(list(hair_geom.values())) if hair_geom else None
        # ---- detached ribbons: every lock item must overlap the other hair, and start at its root
        for m in h["masses"]:
            tips, lens = [], []
            for k in m["locks"]:
                it = items.get(f"{name}_lk_{k['id']}")
                if it is None: continue
                g = _geom(it[1]); 
                if g is None or g.is_empty: continue
                tips.append(k["tip"]); lens.append(k["length"])
                others = unary_union([v for key, v in hair_geom.items() if key != f"{name}_hm_{m['id']}" or len(m["locks"]) > 1] or [Point(0, 0)])
                share = g.intersection(others).area / max(g.area, 1e-6)
                r0 = np.array(k["root"], float)
                if share < .04:
                    probs.append(P("HAIR_DETACHED_LOCK", f"{name}_lk_{k['id']}", f"only {share * 100:.0f}% of this lock overlaps the rest of the hair: a ribbon floating free", "reattach it (root on the scalp, inside its mass) or remove it", "FAIL"))
                elif Point(*r0).distance(g) > .12 * H:
                    probs.append(P("HAIR_DETACHED_LOCK", f"{name}_lk_{k['id']}", "the lock no longer starts at its recorded root", "move it back or rebuild the hair", "WARN"))
            if len(tips) >= 5 and m["region"] in ("fringe", "top"):
                cvs, cvl = spike_stats(tips, lens); stats.setdefault("spikes", {})[f"{name}.{m['id']}"] = {"spacing_cv": round(cvs, 3), "length_cv": round(cvl, 3)}
                if cvs < SPACE_CV and cvl < LEN_CV and not all(k.get("blunt") for k in m["locks"]):
                    probs.append(P("HAIR_REPEATED_SPIKES", f"{name}.{m['id']}", f"{len(tips)} tips, spacing CV {cvs:.2f}, length CV {cvl:.2f}: evenly repeated spikes read as a saw", "vary widths, lengths and spacing; let a few large locks dominate", "WARN"))
        # ---- helmet and clearance: read the silhouette against the skull ring
        sil = [Polygon(r).buffer(0) for r in h.get("silhouette", []) if len(r) > 3]
        if sil:
            u = unary_union(sil); skull = Polygon(h["skull_outline"]).buffer(0); cx, cy = h["at"]; clr = []; crown = []
            # clearance: along rays from the head centre, hair outline minus bald skull outline (the upper arc)
            for ang in np.linspace(-150, -30, 49):
                ray = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]); r_hi = r_sk = None
                for t in np.arange(3.0 * H, .15 * H, -.01 * H):
                    p_ = np.array([cx, cy]) + ray * t
                    if r_hi is None and u.contains(Point(*p_)): r_hi = t
                    if r_sk is None and skull.contains(Point(*p_)): r_sk = t
                    if r_hi is not None and r_sk is not None: break
                if r_hi is None or r_sk is None: continue
                d = (r_hi - r_sk) / H; clr.append(d)
                if abs(ang + 90) <= 18: crown.append(d)
            if crown:
                crown_c = float(np.median(crown)); stats.setdefault("clearance", {})[name] = round(crown_c, 3)
                if crown_c < CLEAR_MIN - .02:
                    probs.append(P("HAIR_NO_CLEARANCE", name, f"crown clearance {crown_c:.3f} H: hair on the skull line reads flat", "raise hair.volume, or give the style a clearance", "WARN"))
            if clr:
                clr = np.array(clr); std = float(np.std(clr)); notches = sum(silhouette_notches(r) for r in h.get("silhouette", []))
                breaks = sum(silhouette_breaks(r) for r in h.get("silhouette", [])); stats.setdefault("silhouette_breaks", {})[name] = breaks; stats.setdefault("clearance_sd", {})[name] = round(std, 3)
                if std < HELMET_FLAT and breaks < HELMET_BREAKS and notches < HELMET_NOTCH:
                    probs.append(P("HAIR_HELMET", name, f"the silhouette keeps a near-constant clearance over the crown (sd {std:.3f} H) with only {breaks} corners", "break the outline: tips past the shell, an asymmetric sweep, a loose lock", "WARN"))
        tiers = h["tiers"]
        if tiers.get("secondary", 0) + tiers.get("accent", 0) == 0 and h["n_flyaways"] == 0 and all(m["n_locks"] <= 1 for m in h["masses"]) and len(h["masses"]) < 2:
            probs.append(P("HAIR_NO_TIERS", name, "the hair is one flat mass with no secondary clumps", "divide the mass or add locks", "WARN"))
    return probs, stats


CHECKS = {"hair": check}
