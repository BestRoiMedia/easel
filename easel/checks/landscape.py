"""landscape checks: things are on the ground they stand on, share one camera and horizon, detail thins with distance, foreground elements are cropped, instances are individuals.
All WARN; runs only on documents with landscape records. Geometry and bookkeeping only: these checks say nothing about whether a landscape is good to look at.

Rules from Fowler (DATA/layout/layout_rules.json): GROUND_PLANE, BG_LOW_DETAIL, FG_PARTIAL. Thresholds are estimated."""
import hashlib, math
import numpy as np
from shapely.geometry import box
import landscape as LS
import perspective as PS

FLOAT_M = .35              # estimated: metres off the ground before an object visibly floats
STAMP_MIN = 3              # estimated: three instances of the same drawing read as a repeated stamp
FRAME_MAX_SHARE = .55      # estimated: framing that covers more than this share of the frame has stopped framing


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _terrain(st, cam):
    for k, r in dict.items(st.rulers):
        if isinstance(r, dict) and r.get("kind") == "land" and r.get("type") == "terrain" and r.get("camera") == cam:
            return LS.Terrain(r["spec"]), r
    return None, None


def _item(st, iid):
    for L in st.layers:
        for it in L.items:
            if it["id"] == iid: return L, it
    return None, None


def _unused_geom_hash(it):
    gs = [p[0] for p in it["pieces"] if p[0] is not None and not p[0].is_empty]
    if not gs: return None
    x0, y0 = gs[0].bounds[:2]
    return hashlib.sha1(";".join(f"{g.bounds[0] - x0:.1f},{g.bounds[1] - y0:.1f},{g.area:.1f}" for g in gs).encode()).hexdigest()


def check(st, ctx):
    recs = [r for r in dict.values(st.rulers) if isinstance(r, dict) and r.get("kind") == "land"]
    if not recs: return [], {}
    probs = []; cams = sorted({r["camera"] for r in recs}); stats = {"records": len(recs), "cameras": cams}
    if len(cams) > 1:
        probs.append(P("LAND_CAMERA_MIXED", ",".join(cams), f"landscape records use {len(cams)} cameras", "one scene, one camera3d: every plane must meet at the same horizon"))
    for cam_name in cams:
        cr = st.rulers.get(cam_name)
        if not cr or "camera" not in cr:
            probs.append(P("LAND_NO_CAMERA", cam_name, "a landscape op names a camera that is gone", "restore its camera3d op")); continue
        cam = PS.Camera(cr["camera"], st.w, st.h); T, trec = _terrain(st, cam_name); mine = [r for r in recs if r["camera"] == cam_name]; env_r = st.rulers.get(f"landenv:{cam_name}"); env = LS.Env(env_r["spec"]) if env_r else LS.Env({})
        hy = cam.horizon_y()
        for r in mine:
            if r["type"] == "sky" and hy is not None and abs(float(r["horizon_y"]) - float(np.clip(hy, st.h * .05, st.h * 1.2))) > 2.0:
                probs.append(P("LAND_HORIZON_STALE", r["name"], f"sky was drawn with the horizon at y {r['horizon_y']:.1f}, camera horizon is y {hy:.1f}", "re-run sky3d through `update` so the sky follows the camera (GROUND_PLANE / HL_EYE_TIED)"))
        if T is not None and not (cam.projection == "orthographic") and cam.eye[1] < T.y(cam.eye[0], cam.eye[2]) + .25:
            probs.append(P("LAND_EYE_UNDERGROUND", trec["name"], "the camera eye is under the ground it looks at", 'raise the camera (camera3d "height") or give terrain3d "eye_clear"'))
        nfloat = 0; ncheck = 0
        for r in mine:
            if T is None: break
            if r["type"] in ("tree", "rock") and "at" in r:
                a = r["at"]; ncheck += 1; off = float(a[1]) - T.y(a[0], a[2])
                if abs(off) > FLOAT_M + (.5 if r["type"] == "rock" else 0):
                    nfloat += 1; probs.append(P("LAND_FLOATING", r["name"], f"{r['type']} base is {off:+.2f} m from the ground under it", "seat it with a 2-value at, or re-run it after a terrain change"))
                if T.level is not None and float(a[1]) < T.level - .2:
                    probs.append(P("LAND_UNDERWATER", r["name"], f"{r['type']} base at y {a[1]:.2f} is below the water level {T.level:.2f}", "move it to the bank"))
            if r["type"] == "site":
                ground = np.asarray(r["ground"], float); ncheck += 1
                if float(r["plinth"]) + 1e-6 < float(r["at"][1] - ground.min()):
                    probs.append(P("LAND_SITE_FLOATING", r["name"], f"plinth {r['plinth']:.2f} m does not reach the lowest ground under the footprint ({r['at'][1] - ground.min():.2f} m below the floor)", "re-run site3d after a terrain change"))
                g2 = T.height(*_foot_xz(r)); 
                if float(np.max(np.abs(g2 - ground))) > FLOAT_M:
                    probs.append(P("LAND_SITE_STALE", r["name"], "the ground under this building changed after it was placed", "re-run site3d (`update` the terrain op)"))
        if T is not None:
            cliffs = [i for i, g in enumerate(T.s.get("cliffs", ())) if g.get("mesh", True)]; drawn = {r.get("index") for r in mine if r["type"] == "cliff"}
            for i in cliffs:
                if i not in drawn: probs.append(P("LAND_CLIFF_UNDRAWN", f"{trec['name']}.cliff{i}", "terrain leaves room for a cliff wall that no cliff3d has drawn", f'add {{"op": "cliff3d", "index": {i}}} or set "mesh": false on the cliff'))
        items = [(L, it) for L in st.layers for it in L.items if isinstance(it.get("spec"), dict) and it["spec"].get("land", {}).get("camera") == cam_name]
        # distance-dependent simplification: piece density by terrain zone, and tree piece counts by detail level
        dens = {}
        for L, it in items:
            ld = it["spec"]["land"]
            if ld["kind"] in ("terrain", "tufts") and it.get("geom") is not None:
                dens.setdefault(ld.get("zone", "mid"), [0, 0.0]); dens[ld.get("zone", "mid")][0] += len(it["pieces"]); dens[ld.get("zone", "mid")][1] += float(it["geom"].area)
            elif ld["kind"] == "tufts" and it["pieces"]:
                dens.setdefault(ld.get("zone", "mid"), [0, 0.0]); dens[ld.get("zone", "mid")][0] += len(it["pieces"])
        pd = {z: round(v[0] / max(v[1] / 1000.0, 1e-6), 3) for z, v in dens.items() if v[1] > 200}
        stats.setdefault("zone_density", {})[cam_name] = pd
        tuft_count = {z: 0 for z in dens}
        for L, it in items:
            ld = it["spec"]["land"]
            if ld["kind"] == "tufts": tuft_count[ld.get("zone", "mid")] = tuft_count.get(ld.get("zone", "mid"), 0) + len(it["pieces"])
        if tuft_count.get("near", 0) and "near" in pd and "far" in pd and pd["far"] > pd["near"] + 1e-6:
            probs.append(P("LAND_DETAIL_FALLOFF", cam_name, f"far terrain carries {pd['far']} pieces/1000 sq units, near only {pd['near']}", "distance must simplify (Fowler BG_LOW_DETAIL): lower far detail, not near"))
        trees = {}
        for L, it in items:
            ld = it["spec"]["land"]
            if ld["kind"] == "tree":
                trees.setdefault(ld["owner"], {"lod": ld.get("lod", 0), "px": ld.get("px", 0), "n": 0}); trees[ld["owner"]]["n"] += len(it["pieces"])
        if len(trees) >= 2:
            by = sorted(trees.values(), key=lambda t: -t["px"]); stats.setdefault("tree_pieces_by_lod", {})[cam_name] = {str(l): int(np.mean([t["n"] for t in by if t["lod"] == l])) for l in sorted({t["lod"] for t in by})}
            if by[0]["n"] < by[-1]["n"] * 1.0:
                probs.append(P("LAND_DETAIL_FALLOFF", cam_name, f"the nearest tree has fewer marks ({by[0]['n']}) than the farthest ({by[-1]['n']})", "detail should fall with distance; check lod"))
        # stamps: visibly identical drawings
        seen = {}
        for L, it in items:                                                  # the same structure and detail seed with the same turn: a stamp, wherever it stands
            ld = it["spec"]["land"]
            if ld["kind"] == "tree" and it["id"].rsplit(".", 1)[-1] == "trunk" and ld.get("stamp"): seen.setdefault(ld["stamp"], []).append(it["id"])
        for key, ids in seen.items():
            if len(ids) >= STAMP_MIN:
                probs.append(P("LAND_STAMP", ids[0], f"{len(ids)} trees share one structure, variant and turn ({', '.join(ids[:4])})", "give each its own seed/variant or a different rot; a wood is many individuals"))
        canvas = box(0, 0, st.w, st.h); edge = canvas.boundary
        for L, it in items:
            ld = it["spec"]["land"]
            if ld["kind"] == "frame" and it.get("geom") is not None and not it["geom"].is_empty:
                g = it["geom"]
                if not g.intersects(edge) and g.within(canvas):
                    probs.append(P("LAND_FRAME_NOT_CROPPED", it["id"], "foreground element sits wholly inside the frame", "Fowler FG_PARTIAL: let the frame crop it, or it reads as a midground prop"))
                share = g.intersection(canvas).area / (st.w * st.h)
                if share > FRAME_MAX_SHARE:
                    probs.append(P("LAND_FRAME_TOO_MUCH", it["id"], f"foreground covers {share:.0%} of the frame", "framing should leave the subject visible"))
        unlinked = [it["id"] for L, it in items if it["id"] not in st.links and it["spec"]["land"]["kind"] not in ("tufts", "shadow", "glow", "water_marks", "apron", "reflection")]
        if unlinked:
            probs.append(P("LAND_UNLINKED", unlinked[0], f"{len(unlinked)} landscape items have no entity", "editing by entity needs a link: re-run the op or add a link op"))
        stats.setdefault("items", {})[cam_name] = len(items)
        stats.setdefault("checked_grounded", {})[cam_name] = ncheck
    return probs, stats


def _foot_xz(r):
    a = np.asarray(r["at"], float); R = PS.rot_y(float(r.get("rot", 0))); w, d = r["w"], r["d"]
    co = np.array([[-w / 2, 0, 0], [w / 2, 0, 0], [w / 2, 0, d], [-w / 2, 0, d]]) @ R.T + np.array([a[0], 0, a[2]])
    return co[:, 0], co[:, 2]


CHECKS = {"landscape": check}
