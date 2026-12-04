"""edge and material audits (SPEC sections 27, 29). All WARN, each with a planted case in tests/test_materials.py. They read the `edge_map` an edge_pass stored on each surface and the
owned material items; they say nothing about whether the result is beautiful. Nothing runs on a drawing without an edge_pass or material_pass."""
import numpy as np
from core import raw_items
import scene as SC

UNIFORM = 0.92           # DATA/speed/rules.json SPD-R05: masters' largest edge class never exceeds 0.58 of a picture; per surface we warn only on near-total uniformity. estimated
LOST_DL = 25.0           # a lost contour beside a jump this large in L* is an edge the eye still reads (speed.py edges(): hard edges dL >= 25)
LOST_SHARE = 0.08        # share of a surface's boundary. estimated
ESCAPE = 0.02            # same as checks/light.py
FAR_DEPTH = 0.55         # edge_pass depth above which a surface is the far zone (materials and handlers/edges.py)
MIN_SAMPLES = 60         # a chain or a tiny lock has one kind of edge by construction. estimated
FLAT_AREA = 0.04         # a declared surface larger than this share of the canvas with no material marks is a flat patch. estimated


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _owned(st, sid):
    return [it for L in st.layers for it in raw_items(L) if isinstance(it.get("material"), dict) and it["material"].get("owner") == sid]


def check(st, ctx):
    probs = []; design = (getattr(st, "scene_state", {}) or {}).get("edge_design", {})
    surfs = [(L, it) for L in st.layers for it in raw_items(L) if it.get("edge_map")]
    mats = [(L, it) for L in st.layers for it in raw_items(L) if isinstance(it.get("material"), dict)]
    stats = {"edge_surfaces": len(surfs), "material_items": len(mats), "uniform": 0, "crisp_softened": 0, "lost_undefended": 0}
    declared_any = any(e.get("material") for e in st.entities.values())
    if not surfs and not mats and not declared_any: return probs, stats
    for L, it in surfs:
        em = it["edge_map"]; style = em.get("style"); clean = style in ("clean", "cel"); n = len(em.get("fill") or [])
        if n < 20: continue
        ink = np.array(em["ink"], dtype=object); fill = np.array(em["fill"], dtype=object); dL = np.asarray(em["dL"], float)
        vals, cnt = np.unique(ink, return_counts=True); ink_top = float(cnt.max() / n)
        fvals, fcnt = np.unique(fill, return_counts=True); fill_top = float(fcnt.max() / n)
        if clean:
            bad_fill = float(np.isin(fill, ("soft", "lost", "broken")).mean()); bad_ink = float(np.isin(ink, ("lost", "broken")).mean())
            if bad_fill > 0.01 or bad_ink > 0.01:
                stats["crisp_softened"] += 1
                probs.append(P("EDGE_CRISP_SOFTENED", it["id"], f"style '{style}' but {bad_fill * 100:.0f}% of its fill edges are soft and {bad_ink * 100:.0f}% of its ink is lost or broken", "remove the softening, or give the pass a style that allows it"))
            continue
        if ink_top > UNIFORM and fill_top > UNIFORM and n >= MIN_SAMPLES and (SC.item_geom(it).area if SC.item_geom(it) is not None else 0) > 600.0:
            stats["uniform"] += 1
            probs.append(P("EDGE_UNIFORM_CONTOUR", it["id"], f"{ink_top * 100:.0f}% of this surface's ink edges are '{vals[cnt.argmax()]}' and {fill_top * 100:.0f}% of its fill edges are '{fvals[fcnt.argmax()]}': a cut-out contour", "let the shadow side soften or lose an edge (`edge_pass`), keep contacts firm", code2="EDGE_MONO"))
        lost = ink == "lost"
        if lost.mean() > 0 and float((dL[lost] >= LOST_DL).mean()) > 0 and float((lost & (dL >= LOST_DL)).mean()) > LOST_SHARE:
            stats["lost_undefended"] += 1
            probs.append(P("EDGE_LOST_UNDEFENDED", it["id"], f"{float((lost & (dL >= LOST_DL)).mean()) * 100:.0f}% of this contour is lost across a jump of {LOST_DL:.0f}+ L*: the shape is not carried by value there", "keep the line where the value does not close the shape, or lower the contrast"))
    # ---- detail: density by surface, with depth and focal zones
    det = []
    for L, it in surfs:
        em = it["edge_map"]; g = SC.item_geom(it); area = g.area if g is not None else 0
        if area < 50: continue
        marks = sum(len(x.get("pieces") or []) for x in _owned(st, it["id"]) if x["material"].get("role") == "texture")
        det.append((it["id"], marks / area * 1000, float(em.get("depth", 0)), g))
    near = [d for d in det if d[2] < FAR_DEPTH and d[1] > 0]; far = [d for d in det if d[2] >= FAR_DEPTH and d[1] > 0]
    if far:
        nmax = max([d[1] for d in near], default=0.0); fm = max(far, key=lambda d: d[1])
        if fm[1] > nmax * 1.2:
            probs.append(P("DETAIL_COMPETE", fm[0], f"{fm[0]} is far (depth {fm[2]:.2f}) but its texture is denser ({fm[1]:.2f} marks per 1000 sq units) than anything near ({nmax:.2f}): the distance competes with the subject", "drop far texture (`edge_pass` budget) or simplify the far material (DATA/layout/layout_rules.json BG_LOW_DETAIL)"))
    if design and det:
        focal = next((v.get("focal") for v in design.values() if v.get("focal")), None)
        if focal is not None:
            r = next(v.get("focal_r") for v in design.values() if v.get("focal") is not None)
            from shapely.geometry import Point
            top = max(det, key=lambda d: d[1])
            if top[1] > 0 and top[3].distance(Point(*focal)) > (r or 0) * 1.1 and top[1] > 1.3 * max([d[1] for d in det if d is not top] + [0.0001]):
                probs.append(P("DETAIL_COMPETE", top[0], f"the most detailed surface ({top[0]}, {top[1]:.2f} marks per 1000 sq units) is away from the focal point", "put the detail budget at the subject (DATA/speed/rules.json SPD-R08)"))
    # ---- material bookkeeping
    declared = {}
    for L in st.layers:
        for it in raw_items(L):
            if it.get("edge_map"): continue
            eid = (st.links.get(it["id"]) or [{}])[0].get("entity")
            if eid and eid in st.entities and st.entities[eid].get("material") and it.get("kind") in ("shape", "region"):
                declared[it["id"]] = (it, st.entities[eid]["material"])
    for iid, (it, m) in declared.items():
        g = SC.item_geom(it)
        if g is not None and g.area > FLAT_AREA * st.w * st.h and not _owned(st, iid):
            probs.append(P("MATERIAL_FLAT", iid, f"material '{m}' declared but no material marks on a surface of {g.area / (st.w * st.h) * 100:.0f}% of the canvas: a large flat patch reads as a plate", "run material_pass on it"))
    for L, it in mats:
        m = it["material"]; own = next((x for L2 in st.layers for x in raw_items(L2) if x["id"] == m.get("owner")), None)
        if own is None or m.get("role") != "reflection": continue
        from shapely.ops import unary_union
        G = own.get("geom") if own.get("geom") is not None and not own["geom"].is_empty else SC.item_geom(own)
        pc = unary_union([g for g, _, _ in it["pieces"]])
        if not pc.is_empty and G is not None and pc.difference(G).area > ESCAPE * max(pc.area, 1.0):
            probs.append(P("REFLECTION_ESCAPE", it["id"], f"{pc.difference(G).area / pc.area * 100:.0f}% of a reflection lies outside its receiver {m.get('owner')}", "reflections are clipped by the receiving geometry; the receiver moved without an update"))
    return probs, stats


CHECKS = {"edges": check}
