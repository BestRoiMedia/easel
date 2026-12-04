"""spatial checks: contradictory convergence, scale and contact, plus stale or moved solids. Runs only on documents with a camera3d, so existing drawings are
unaffected. All WARN except where a contradiction is unambiguous. These check geometry; they do not prove a scene looks right.

Rules from Fowler (DATA/layout/layout_rules.json): VP_ON_HL, HL_NOT_CENTRE, TWO_POINT_SPREAD, GROUND_PLANE. Tolerances in templates/scene.json camera3d (estimated)."""
import numpy as np
from shapely.geometry import Polygon
import construct2 as C2
import perspective as PS


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _cam(st, r): return PS.Camera(r["camera"], st.w, st.h)


def _rulers(st, kind):
    return [(k, r) for k, r in dict.items(st.rulers) if isinstance(r, dict) and r.get("kind") == kind]


def _find(st, iid):
    for L in st.layers:
        for it in L.items:
            if it["id"] == iid: return L, it
    return None, None


def check(st, ctx):
    cams = [(k, r) for k, r in dict.items(st.rulers) if isinstance(r, dict) and r.get("kind") == "perspective" and "camera" in r]
    if not cams: return [], {}
    S = C2.T("scene")["camera3d"]; probs = []; solids = _rulers(st, "solid"); places = _rulers(st, "place"); checked = 0
    cam_by = {k: _cam(st, r) for k, r in cams}
    for name, r in cams:
        c = cam_by[name]; sp = r["camera"]
        if c.projection == "orthographic": continue
        hf = float(c.horizon_y()) / st.h                  # the real horizon in the frame, not the optical centre a tilted camera has
        if c.straight and c.pitch == 0 and abs(hf - 0.5) < S["horizon_centre_band"]:
            probs.append(P("PERSP_HORIZON_CENTRE", name, f"horizon at {hf:.2f} of the frame splits it in half", f"move it off centre by more than {S['horizon_centre_band']} (Fowler HL_NOT_CENTRE: lower it on purpose)"))
        if sp.get("preset") == "normal" and c.pitch == 0 and "look_at" not in sp and hf < 0.5:
            probs.append(P("PERSP_HORIZON_HIGH", name, f"eye-level camera with the horizon at {hf:.2f}, above centre", "Fowler: drifting high is a beginner habit; lower it, or use preset high/low deliberately"))
        v = r["vps"]; V = c.axis_vps()
        if V["x"] is not None and V["z"] is not None and V["y"] is None:
            gap = abs(V["x"][0] - V["z"][0]) / st.w
            if gap < S["two_point_vp_gap_min_W"]:
                probs.append(P("PERSP_VP_GAP", name, f"two-point VPs are {gap:.2f} W apart (forced, distorted)", f"widen past {S['two_point_vp_gap_min_W']} W with a smaller fov or yaw (Fowler TWO_POINT_SPREAD)"))
    by_layer = {}
    for key, rec in solids:
        checked += 1; cname = rec["camera"]; c = cam_by.get(cname)
        if c is None: probs.append(P("PERSP_NO_CAMERA", rec["name"], f"solid drawn with camera '{cname}', which is gone", "restore the camera3d op")); continue
        by_layer.setdefault(rec.get("layer"), set()).add(cname)
        for iid in rec.get("items") or []:
            L, it = _find(st, iid)
            if it is None: continue
            p3 = it["spec"].get("p3d") or {}; hc = p3.get("hull_corners")
            if hc:
                xy = c.project(np.asarray(hc, float)); b = p3.get("hull_xy"); now = [xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()]
                if b is not None and max(abs(n - o) for n, o in zip(now, b)) > 2.0:
                    probs.append(P("PERSP_STALE_CAMERA", iid, f"'{iid}' was drawn with a different camera than the current '{cname}'", f"re-run {rec['name']} (`easel.py update DOC CAMERA_OP`, which reprojects every dependent) instead of replacing the camera op alone")); break
            g = it.get("geom"); b0 = p3.get("bbox")
            if g is not None and b0 is not None and max(abs(a - b) for a, b in zip(g.bounds, b0)) > 2.0:
                probs.append(P("PERSP_DRIFT", iid, f"'{iid}' has been moved away from where its camera put it", "transform the object in world space (at/rot), not its marks")); break
        tol = S["contact_tol_m"]
        if rec.get("family") in ("room", "building"): pass
        elif rec.get("on"):
            if abs(rec["base_y"] - float(rec.get("support_plane") or 0)) > tol:
                probs.append(P("PERSP_CONTACT", rec["name"], f"{rec['name']} is {rec['base_y'] - rec['support_plane']:+.3f} m off its support {rec['on']}", "place it on the support surface"))
            if rec.get("support_poly"):
                inside = _inside_share(rec["foot"], rec["support_poly"])
                if inside < 0.9: probs.append(P("PERSP_CONTACT", rec["name"], f"only {inside*100:.0f}% of {rec['name']}'s footprint is on {rec['on']}", "move it onto the support"))
        elif not rec.get("float"):
            if abs(rec["base_y"]) > tol:
                probs.append(P("PERSP_CONTACT", rec["name"], f"{rec['name']} stands {rec['base_y']:+.3f} m relative to the ground with no support declared", "put it on the ground or give it an `on` support, or \"float\": true if it hangs"))
        kind_t = (C2.T("props")["prop3d"]["types"]).get(rec.get("type") or "")
        if kind_t and "size_range_h" in kind_t:
            h_ = float(rec.get("size_m") or (rec["top_y"] - rec["base_y"])); lo, hi = kind_t["size_range_h"]
            if not lo * (1 - S["scale_ratio_tol"]) <= h_ <= hi * (1 + S["scale_ratio_tol"]):
                probs.append(P("PERSP_SCALE", rec["name"], f"{rec['name']} is {h_:.2f} m tall; a {rec['type']} is {lo}-{hi} m", "scale it to the world or use a different type"))
        for j in rec.get("joins") or []:
            if j["gap_m"] > 0.04:
                probs.append(P("PROP_JOIN_GAP", rec["name"], f"{j['a']} and {j['b']} ({j['kind']}) are {j['gap_m']:.3f} m apart; the join does not touch", "bring the parts together"))
        hold = rec.get("hold")
        if hold and hold.get("grip_diam_L") is not None:
            d = hold["grip_diam_L"]; H = C2.T("props")["hand"]; flo, fhi = H["grip_diam_fail_L"]
            if not flo <= d <= fhi:
                probs.append(P("PROP_GRIP_FIT", rec["name"], f"grip is {d:.2f} hand lengths thick (fail outside {flo}-{fhi})", "choose a thinner or thicker handle part or adjust L_m"))
    for layer, names in by_layer.items():
        if len(names) > 1:
            probs.append(P("PERSP_CAMERA_MIX", layer, f"layer '{layer}' mixes solids from cameras {sorted(names)}", "use one camera per layer, or split the layers"))
    # hand-drawn lines declared with persp_lines
    for key, r in _rulers(st, "lines"):
        c = cam_by.get(r["camera"])
        if c is None: continue
        groups = r.get("groups") or {}; vps = []
        for gname, g in groups.items():
            segs = g.get("segments") or []
            if len(segs) < 2: continue
            X, rms, res = PS._fit_convergence(segs)
            if rms > S["convergence_rms_tol_W"] * st.w:
                probs.append(P("PERSP_CONVERGE", f"{r['name']}/{gname}", f"lines of group '{gname}' do not meet at one point (rms {rms:.1f} units from their best common point)", "adjust the wandering line so all depth edges meet at one vanishing point"))
            hy = c.horizon_y()
            if hy is not None and not g.get("incline") and abs(X[1] - hy) > S["vp_on_horizon_tol_H"] * st.h and c.projection == "rectilinear" and c.pitch == 0 and g.get("axis") in ("x", "z", "free"):
                probs.append(P("PERSP_VP_OFF_HORIZON", f"{r['name']}/{gname}", f"VP at y={X[1]:.0f} is off the horizon (y={hy:.0f})", "VPs sit on the horizon unless the plane inclines (Fowler VP_ON_HL); mark the group \"incline\": true if it truly does"))
            vps.append((gname, g.get("axis"), X))
        for i in range(len(vps)):
            for j in range(i + 1, len(vps)):
                if vps[i][1] == vps[j][1] and vps[i][1] != "free":
                    d = float(np.hypot(*(vps[i][2] - vps[j][2])))
                    if d > S["vp_agree_tol_W"] * st.w:
                        probs.append(P("PERSP_VP_CONTRADICT", r["name"], f"groups '{vps[i][0]}' and '{vps[j][0]}' are both declared axis {vps[i][1]} but their VPs are {d:.0f} units apart", "parallel world edges must share one VP"))
    # figures against the world
    figs = dict(getattr(st, "figures", {}) or {})
    if figs and cams:
        c = cam_by[cams[0][0]]; hy = c.horizon_y()
        ratios = []
        for fname, F in figs.items():
            ys = [j[1] for j in F["joints"].values()]; top, bot = min(ys), max(ys); stature = bot - top
            meta = F["meta"]; bot = float(meta.get("ground_y") or bot)
            rec = next((r for k, r in places if r["name"] == fname), None)
            if rec:
                if abs(bot - rec["foot_xy"][1]) > 0.03 * st.h:
                    probs.append(P("PERSP_CONTACT", fname, f"figure {fname}'s feet are at y={bot:.0f}, but its place in the world is at y={rec['foot_xy'][1]:.0f}", "use the anchor place.NAME.foot"))
                if abs(stature / max(rec["stature"], 1e-6) - 1) > S["scale_ratio_tol"]:
                    probs.append(P("PERSP_SCALE", fname, f"figure {fname} is {stature:.0f} units tall, its world placement predicts {rec['stature']:.0f}", "set hu from the persp_place stature"))
            elif c.projection == "rectilinear" and c.pitch == 0 and hy is not None and bot > hy:
                ratios.append((fname, (bot - hy) / max(stature, 1e-6)))
            if c.projection == "rectilinear" and c.pitch == 0 and hy is not None and bot < hy - 0.01 * st.h and not meta.get("airborne"):
                probs.append(P("PERSP_CONTACT", fname, f"figure {fname}'s feet (y={bot:.0f}) are above the horizon (y={hy:.0f}) with a level camera; they float", "lower the figure onto the ground plane (GROUND_PLANE)"))
        if len(ratios) >= 2:
            med = float(np.median([x for _, x in ratios]))
            for f_, x in ratios:
                if abs(x / med - 1) > S["scale_ratio_tol"]:
                    probs.append(P("PERSP_SCALE", f_, f"{f_}'s size does not match its ground position (feet-to-horizon / stature {x:.2f}, scene median {med:.2f})", "move or rescale so feet-to-horizon is the same fraction of stature"))
    return probs, {"perspective": {"cameras": len(cams), "solids": checked, "places": len(places), "problems": len(probs)}}


def _inside_share(foot, support):
    try:
        a = Polygon(foot).buffer(0); b = Polygon(support).buffer(0)
        return float(a.intersection(b).area / max(a.area, 1e-9))
    except Exception:
        return 1.0


CHECKS = {"perspective": check}
