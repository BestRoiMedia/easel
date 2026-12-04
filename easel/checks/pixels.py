"""pixelcheck inside `check`: raster-painted character layers, measured from their pixels. Runs only when a layer declares meta.part, so a document without painted character layers is untouched.
Heatmaps and the full re-render are `easel.py pixelcheck DOC`; this returns the same problems and a summary."""


def check(st, ctx):
    if not any(L.kind == "raster" and (L.meta or {}).get("part") for L in st.layers): return [], {}
    import pixelcheck as PX
    rep = PX.analyse(st, ctx.get("frame"), want_heat=False)
    if rep.get("no_op"): return [], {}
    return rep["problems"], {"pixelcheck": {"mode": rep["mode"], "parts": len(rep["parts"]), "problem_counts": rep.get("problem_counts", {}), "skipped": len(rep["skipped"])}}


CHECKS = {"pixels": check}
