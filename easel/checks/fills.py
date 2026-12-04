"""fills audit: skin and garment slivers, shadow that left its form, pixels neither filled nor inked, seams between regions, doubled outlines, clip fringes,
and z order against the declared overlap relations. All WARN except where a drawing states the intent; these measure containment, not beauty."""
import numpy as np
import colour as C
import scene as SC

CAP = 8


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _order(st, surfs):
    """an `occludes` or `covers` relation says a is painted over b; report when the layer order disagrees and the two really overlap"""
    out = []
    if not st.relations: return out
    base = {}
    for s in surfs:
        for l in st.links.get(s["id"], []):
            base.setdefault(l["entity"], []).append(s)
    for r in st.relations:
        if r["rel"] not in ("occludes", "covers"): continue
        for sa in base.get(r["a"], []):
            for sb in base.get(r["b"], []):
                if sa["z"] < sb["z"] and sa["geom"].intersection(sb["geom"]).area > 4.0:
                    out.append(P("FILLS_ORDER_CONTRADICTS", f"{sa['id']}/{sb['id']}", f"{r['a']} is declared to {r['rel'][:-1]} {r['b']}, but {sa['id']} is painted under {sb['id']}",
                                 f"{{\"op\": \"overlap\", \"a\": \"{sa['id']}\", \"over\": \"{sb['id']}\"}} or fix the relation"))
    return out[:CAP]


def check(st, ctx):
    A = C.fill_audit(st, ctx.get("frame"))
    if not A["surfaces"]: return [], {}
    probs = []
    for s in sorted(A["slivers"], key=lambda q: -q["area"])[:CAP]:
        code = "FILLS_SKIN_SLIVER" if s["skin"] else "FILLS_SLIVER"
        probs.append(P(code, f"{s['layer']}:{s['id']} at {s['at']}", f"a visible strip of {s['id']} {s['width']} units wide ({s['area']} sq units) sits beside {s['neighbour_id'] or 'nothing'}",
                       f"{{\"op\": \"fill_repair\", \"fix\": [\"slivers\"], \"targets\": [\"{s['id']}\"]}}", at=s["at"]))
    for d in sorted(A["detached"], key=lambda q: -q["area"])[:CAP]:
        what = f"{int(d['off'] * 100)}% of it is off its owner" if d["kind"] == "off_surface" else f"an island floating on {d['on']}, away from its main shadow"
        probs.append(P("FILLS_SHADE_DETACHED", f"{d['layer']}:{d['item']} at {d['at']}", f"{d['area']} sq units of shadow: {what}", f"{{\"op\": \"fill_repair\", \"fix\": [\"detached\"], \"targets\": [\"{d['item']}\"]}}", at=d["at"]))
    for u in A["uncovered"][:CAP]:
        probs.append(P("FILLS_UNCOVERED", f"at {u['at']}", f"{u['area']} sq units inside the figure covered by neither fill nor line (narrowest {u['width']} units)", "{\"op\": \"fill_repair\", \"fix\": [\"uncovered\"]}", at=u["at"]))
    for u in A["seams"][:CAP]:
        probs.append(P("FILLS_SEAM", f"at {u['at']}", f"{u['px']} boundary pixels between fills reach only {u['alpha']} alpha, so the backdrop shows through", "{\"op\": \"fill_repair\", \"fix\": [\"seams\"]}, or give the fills a trap", at=u["at"]))
    for d in A["doubles"][:CAP]:
        probs.append(P("FILLS_DOUBLE_OUTLINE", f"{d['a']}/{d['b']} at {d['at']}", f"{d['samples']} of {d['of']} samples along this edge cross two separate lines", "keep one of the two strokes, or ink shared edges once with boundary_ink", at=d["at"]))
    n, ex = A["fringe"]
    if n > 40:
        probs.append(P("FILLS_CLIP_FRINGE", "clipped layers", f"{n} edge pixels gain up to {ex} extra coverage from clipped layers", "{\"op\": \"clip_group\", \"base\": \"flats\"}"))
    probs += _order(st, A["surfaces"])
    return probs, {"fills": {"surfaces": len(A["surfaces"]), "slivers": len(A["slivers"]), "detached": len(A["detached"]), "uncovered": len(A["uncovered"]), "seams": len(A["seams"]), "doubles": len(A["doubles"]), "clip_fringe_px": n}}


CHECKS = {"fills": check}
