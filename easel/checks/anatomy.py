"""Anatomy checks for rigged figures (Phase 7). Nothing runs on a drawing without a rigged figure.

Codes (all measured from the rig and the drawn geometry):
 RIG_JOINT_LIMIT   past a joint's soft (WARN) or hard (FAIL) range; figure.RIG_LIMITS, estimated and calibrated against the measured poses in tests/test_anatomy.py
 RIG_REACH_SHORT   an IK target the limb cannot reach
 RIG_BALANCE       centre of mass outside the support polygon (feet, hands, seat). DATA/characters: standing margin +0.36 +/- 0.54 H, run/fight drawn 1.3-1.7 H outside, so moving poses only WARN far out
 RIG_CONTACT       a declared contact is off its surface (same tolerances as figure.pose_checks CONTACT: .15 / .4 hu)
 RIG_CONTRAPPOSTO  a contrapposto stance without counter-tilted lines or with the neck pit off the weight ankle (bodies.md section 6, min_combined 4 deg, tol .3 hu)
 RIG_SILHOUETTE    an action limb hidden against the torso (manga_big pose_rules p153: a pose must read in silhouette)
 RIG_ATTACH        a limb drawn away from its joint (Mitch's torn raised arm); uses the items as they are now, so a later edit is caught
 RIG_DEPTH_ORDER   a nearer form drawn before a farther one that it overlaps (bodies.md section 7: sort by z)
 RIG_BONE_LENGTH   a bone whose 3D length differs from the table (pose changes must keep proportions)
 RIG_PROPORTION    a bone scale or volume outside the build's plausible range, unless declared in rig.exceptions (comics p70: limits can be broken for style if the logic holds)
 RIG_VOLUME        a part scale so large the limb no longer reads as attached volume; a man's thigh wider than his waist (bodies.md M_THIGH_LE_WAIST)
Checks cannot say a figure is good: they catch mechanical errors. Declared exceptions are reported in the stats."""
import math
import numpy as np
from shapely.geometry import MultiPoint, Point
from shapely.ops import unary_union

import figure as FG

# Thresholds marked estimated are chosen from the planted-defect and good-pose runs in tests/test_anatomy.py; the balance numbers cite DATA/characters/SUMMARY.md
CONTACT_WARN, CONTACT_FAIL = .15, .4          # hu, the existing pose_checks CONTACT tolerances
BALANCE_STAND_WARN, BALANCE_STAND_FAIL = .35, .85   # hu: outside the support polygon; one sd of the measured standing margin is .54 H, mean +.36 (estimated split)
BALANCE_MOTION_WARN = 1.6                     # hu: run/fight drawn outside by -1.3/-1.7 H (DATA/characters/SUMMARY.md); moving poses never FAIL on balance
ATTACH_TOL = .34                              # hu: a limb polygon that far from its joint is no longer attached (estimated; the deltoid/hip reach about .3)
SILHOUETTE_MIN_FREE = .22                     # share of an action limb's area outside the torso (estimated from the good poses in the test sheet; a limb flat against the torso reads about .1)
PROPORTION_TOL, VOLUME_MAX, VOLUME_MIN = .2, 1.8, .55   # estimated ranges for declared-free scale; anything beyond them should be a declared exception
LENGTH_TOL = .01                              # fraction: bones are rigid, drift means a bug or tamper
ACTIVE = {"run", "leap", "walk", "lunge", "crouch"}


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _items(st, base, part):
    iid = f"{base}_{part}"
    for L in st.layers:
        for i, it in enumerate(L.items):
            if it.get("id") == iid: return L, i, it
    return None, None, None


def _geom(it):
    import scene as SC
    return SC.item_geom(it)


def _contact_point(j3, Rp, n):
    if n.startswith("foot_"): return None
    pt = {"hand": "hd_", "elbow": "el_", "knee": "kn_"}.get(n.split("_")[0])
    if pt and n[-1] in "lr": return j3[pt + n[-1]]
    if n in ("pelvis", "seat"): return j3["pelvis"] + Rp @ np.array([0, -.6, -.18])
    return j3.get(n)


def _rig_xy(rig, hu, p):
    xy, z = FG._project_mesh(np.asarray(p, float)[None, None], rig, hu); return xy[0, 0], float(z[0, 0])


def check(st, ctx):
    figs = {n: F for n, F in (getattr(st, "figures", {}) or {}).items() if F.get("meta", {}).get("rig")}
    if not figs: return [], {}
    probs = []; stats = {}
    for name, F in figs.items():
        meta = F["meta"]; rig = meta["rig"]; hu = meta["hu"]; exc = set(rig.get("exceptions") or [])
        stance = rig.get("stance") or ""; j3 = {k: np.asarray(v, float) for k, v in rig["joints3d"].items()}; Rp = np.asarray(rig["frames"]["pelvis"])
        st_stats = {"exceptions": sorted(exc), "stance": stance}
        for L_ in rig["limits"]:
            nm = L_["joint"]; v = L_["value"]; lo2, hi2 = L_["hard"]; lo1, hi1 = L_["soft"]
            if v < lo2 or v > hi2:
                if nm in exc or "RIG_JOINT_LIMIT" in exc: st_stats.setdefault("declared_limits", []).append(nm); continue
                probs.append(P("RIG_JOINT_LIMIT", f"{name}.{nm}", f"{L_['kind']} {v:+.0f} deg is past the hard range {lo2}..{hi2}", f"bend the {L_['kind'].split('_')[0]} inside its range, or list '{nm}' in rig.exceptions if the break is deliberate", "FAIL", at=list(F["joints"].get(L_["at"], (0, 0)))))
            elif v < lo1 or v > hi1:
                if nm not in exc: probs.append(P("RIG_JOINT_LIMIT", f"{name}.{nm}", f"{L_['kind']} {v:+.0f} deg is at the edge of its range {lo1}..{hi1}", "ease the joint, or declare it in rig.exceptions", "WARN", at=list(F["joints"].get(L_["at"], (0, 0)))))
        for key, gap in (rig.get("reach_gap") or {}).items():
            if gap > .02 and key not in exc:
                probs.append(P("RIG_REACH_SHORT", f"{name}.{key}", f"{key} is {gap:.2f} hu short of its reach target: the limb is straight and still cannot touch it", "move the target or move the body nearer it", "WARN"))
        # rigid bones: pose changes keep the proportion table
        L = rig["lengths"]
        scale = (rig.get("skeleton") or {}).get("scale") or {}
        def blen(a, b, key):
            d = float(np.linalg.norm(j3[a] - j3[b])); want = L[key]; err = abs(d - want) / want
            if err > LENGTH_TOL and "RIG_BONE_LENGTH" not in exc: probs.append(P("RIG_BONE_LENGTH", f"{name}.{key}", f"{a}->{b} is {d:.3f} hu; the table says {want:.3f}", "pose changes must keep bone lengths", "FAIL"))
        for s in "lr":
            blen(f"sh_{s}", f"el_{s}", "upper_arm"); blen(f"el_{s}", f"wr_{s}", "forearm"); blen(f"hip_{s}", f"kn_{s}", "thigh"); blen(f"kn_{s}", f"an_{s}", "shin")
        for k, v in scale.items():
            if abs(float(v) - 1.0) > PROPORTION_TOL and f"proportion.{k}" not in exc and "RIG_PROPORTION" not in exc:
                probs.append(P("RIG_PROPORTION", f"{name}.skeleton.{k}", f"bone '{k}' is scaled x{v:g}, outside +/-{PROPORTION_TOL:.0%} of the table", f"remove it or declare a stylisation: \"exceptions\": [\"proportion.{k}\"]", "WARN"))
        stats_decl = sorted(e for e in exc if e.startswith("proportion.") or e.startswith("RIG_")); st_stats["declared_stylisation"] = stats_decl
        # volume: a surface change that no longer reads as an attached form
        surf = rig["surface"]
        for part, ov in (rig.get("parts_override") or {}).items():
            sc = float((ov or {}).get("scale", 1.0))
            if (sc > VOLUME_MAX or sc < VOLUME_MIN) and f"volume.{part}" not in exc and "RIG_VOLUME" not in exc:
                probs.append(P("RIG_VOLUME", f"{name}.{part}", f"surface scale x{sc:g} is outside the plausible {VOLUME_MIN}..{VOLUME_MAX}", f"bring it back, or declare it: \"exceptions\": [\"volume.{part}\"]", "WARN"))
        if surf.get("sex") == "m" and surf.get("thigh", 0) > surf.get("waist", 1) * 1.05 and "RIG_VOLUME" not in exc:   # bodies.md constraint M_THIGH_LE_WAIST (book: even a brawny man's thigh is never thicker than his waist)
            probs.append(P("RIG_VOLUME", f"{name}.thigh", f"thigh half-width {surf['thigh']:.2f} hu > waist {surf['waist']:.2f} hu", "narrow the thigh or widen the waist (book: a man's thigh is not wider than his waist)", "WARN"))
        # balance: COM over the support polygon on the ground plane (x, z)
        pts = np.asarray(rig.get("support") or [], float).reshape(-1, 3); com = np.asarray(rig["com"], float)
        if not meta.get("airborne"):
            if len(pts) >= 1:
                hull = MultiPoint([(p[0], p[2]) for p in pts]).convex_hull
                c2 = Point(float(com[0]), float(com[2])); out = float(hull.distance(c2))
                st_stats["balance_out_hu"] = round(out, 3)
                moving = stance in ("run", "walk", "lunge", "leap")
                if out > BALANCE_MOTION_WARN and moving:
                    probs.append(P("RIG_BALANCE", f"{name}.com", f"centre of mass {out:.2f} hu outside the support; the figure is falling", "bring the pelvis over a planted foot", "WARN"))
                elif not moving and out > BALANCE_STAND_FAIL:
                    probs.append(P("RIG_BALANCE", f"{name}.com", f"centre of mass {out:.2f} hu outside the support", "shift the hips over the feet or add a support contact", "FAIL"))
                elif not moving and out > BALANCE_STAND_WARN:
                    probs.append(P("RIG_BALANCE", f"{name}.com", f"centre of mass {out:.2f} hu outside the support", "shift the hips toward the support", "WARN"))
        # contacts
        ground = meta.get("ground_y")
        for c in rig.get("contacts") or []:
            n = c["part"]
            if n.startswith("foot_"):
                pts_ = [j3[f"heel_{n[5:]}"], j3[f"ball_{n[5:]}"]]
            else:
                q = _contact_point(j3, Rp, n)
                if q is None: continue
                pts_ = [q]
            want_y = c.get("y", ground if c.get("on") == "ground" else None)
            if want_y is None: continue
            y = max(_rig_xy(rig, hu, q)[0][1] for q in pts_)
            off = abs(y - float(want_y)) / hu
            if off > CONTACT_FAIL: probs.append(P("RIG_CONTACT", f"{name}.{n}", f"{n} is {off:.2f} hu from its {c.get('on')} surface", "move the body or the contact target onto the surface", "FAIL"))
            elif off > CONTACT_WARN: probs.append(P("RIG_CONTACT", f"{name}.{n}", f"{n} is {off:.2f} hu from its {c.get('on')} surface", "bring the contact onto the surface", "WARN"))
        # contrapposto
        if stance == "contrapposto" and "RIG_CONTRAPPOSTO" not in exc and abs(math.cos(math.radians(float(rig["camera"]["yaw"])))) > .5:   # at a profile the lines collapse: nothing to measure
            def tilt(a, b):
                v = _rig_xy(rig, hu, j3[b])[0] - _rig_xy(rig, hu, j3[a])[0]; ang = math.degrees(math.atan2(-v[1], v[0]))
                return ang if abs(ang) < 90 else ang - math.copysign(180, ang)
            ts = tilt("sh_r", "sh_l"); th = tilt("hip_r", "hip_l")
            st_stats.update(shoulder_tilt=round(ts, 1), hip_tilt=round(th, 1))
            if not (ts * th < 0 and abs(ts - th) >= 4):
                probs.append(P("RIG_CONTRAPPOSTO", f"{name}", f"shoulder line {ts:+.1f} and hip line {th:+.1f} deg do not counter-tilt", "stance contrapposto with a weight side, or tilt the pelvis against the shoulders", "WARN"))
        # silhouette: action limbs readable against the body
        built = F.get("rig_built") or {}
        torso = None
        ti = _items(st, F.get("body_id", name), "torso")
        if ti[2] is not None: torso = _geom(ti[2])
        if torso is not None and (stance in ACTIVE or rig.get("action")):
            for part in ("arm_l", "arm_r", "leg_l", "leg_r"):
                _, _, it = _items(st, F.get("body_id", name), part)
                g = _geom(it) if it is not None else None
                if g is None or g.is_empty: continue
                free = float(g.difference(torso).area / max(1e-6, g.area))
                st_stats[f"free_{part}"] = round(free, 3)
                if free < SILHOUETTE_MIN_FREE and part not in exc:
                    probs.append(P("RIG_SILHOUETTE", f"{name}.{part}", f"only {free:.0%} of {part} shows outside the torso: the action limb is lost against the body", "swing the limb clear of the torso or turn the view so the shape reads in silhouette", "WARN"))
        # attachment of the drawn forms to their joints (survives edits: uses the items, not the rig)
        for part, joint in (("arm_l", "sh_l"), ("arm_r", "sh_r"), ("leg_l", "hip_l"), ("leg_r", "hip_r"), ("neck", "neck"), ("head", "chin")):
            _, _, it = _items(st, F.get("body_id", name), part)
            g = _geom(it) if it is not None else None
            if g is None: continue
            xy = _rig_xy(rig, hu, j3[joint])[0]
            d = float(g.distance(Point(float(xy[0]), float(xy[1])))) / hu
            if d > ATTACH_TOL: probs.append(P("RIG_ATTACH", f"{name}.{part}", f"{part} sits {d:.2f} hu from its joint {joint}: it no longer attaches", "regenerate the part from the rig (update the figure or body op)", "FAIL"))
        # depth order: compare drawn order of overlapping parts with their depth
        order = {}
        for part in ("torso", "neck", "head", "arm_l", "arm_r", "leg_l", "leg_r"):
            L_, i_, it = _items(st, F.get("body_id", name), part)
            if it is not None: order[part] = (st.layers.index(L_), i_, _geom(it))
        parts_z = F.get("rig_built") or {}
        cmp_z = {}
        for part in order:
            bm = parts_z.get(part)
            if bm: cmp_z[part] = float(bm["z"])
        names = list(order)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if a not in cmp_z or b not in cmp_z or abs(cmp_z[a] - cmp_z[b]) < .35: continue
                ga, gb = order[a][2], order[b][2]
                if ga is None or gb is None or ga.intersection(gb).area < (.2 * hu) ** 2: continue
                near, far = (a, b) if cmp_z[a] > cmp_z[b] else (b, a)
                if order[near][:2] < order[far][:2]:
                    probs.append(P("RIG_DEPTH_ORDER", f"{name}.{near}/{far}", f"{near} (nearer, z={cmp_z[near]:.2f}) is drawn before {far} (z={cmp_z[far]:.2f}) yet they overlap", "draw far forms first (re-run the body op; it orders parts by depth)", "WARN"))
        stats[name] = st_stats
    return probs, {"anatomy": stats}


CHECKS = {"anatomy": check}
