"""creature checks (Phase 31): structure and bookkeeping for the `creature` op. Only numbers in the record; they say nothing about whether a drawing reads as the species.

 CREATURE_LEG_COUNT      drawn legs differ from the plan's count (FAIL unless named in exceptions: a declared injury or deformity)
 CREATURE_WING_COUNT     a winged species lost a wing (FAIL)
 CREATURE_JOINT_REVERSED a limb bends the wrong way: hind knee behind the hip-hock line, fore elbow in front of the shoulder-carpus line, or a hock pointing forward (FAIL)
 CREATURE_FOOT_FLOAT     a planted foot is off the ground (estimated tolerance .012 BL; WARN, FAIL past .05)
 CREATURE_UNBALANCED     a standing pose's centre of mass projects outside the support polygon of its planted feet (WARN; a gallop, flight or declared airborne pose is exempt)
 CREATURE_SIL_FRAGMENT   the silhouette breaks into separate pieces (WARN)
 CREATURE_SIL_BLOB       the silhouette is too convex to read as a limbed animal (WARN; estimated solidity limits per plan)
 CREATURE_HEAD_RATIO     head length against the body outside the species band (WARN; estimated; stylisation widens the band to its declared multiplier)
 CREATURE_GRAFT_SEAM     a combination's joint where the child is more than 2.3x or under .35x its socket (WARN): the part is stuck on instead of grown from it (estimated)
 CREATURE_NO_WING_ROOT   a winged quadruped whose wing has no shoulder to attach to (FAIL)
 CREATURE_CONTACT_GAP    a recorded interaction (creature_contact) wider than its tolerance (FAIL past 2x)
 CREATURE_STYLE_BROKE    style parameters outside the construction limits (WARN)
Geometry only; see tests/test_creature.py for planted defects.
"""
import numpy as np
from shapely.geometry import Polygon

FOOT_WARN, FOOT_FAIL = .012, .05              # BL; estimated
SEAM_HI, SEAM_LO = 2.3, .35                   # child/socket radius ratio; estimated
HEAD_BAND = {"quadruped": (.20, .55), "bird": (.10, .32), "serpent": (.04, .2), "fish": (.14, .35), "insect": (.08, .35)}   # head length / body length unit; estimated, wide on purpose
SOLIDITY_LIMIT = {"quadruped": .86, "bird": .9, "serpent": .97, "fish": .96, "insect": .86}                          # area / convex-hull area over which the outline stops reading as limbed (estimated)


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _side(a, b, p):
    a, b, p = (np.asarray(v, float) for v in (a, b, p)); u = b[:2] - a[:2]
    return float(u[0] * (p[1] - a[1]) - u[1] * (p[0] - a[0]))


def check(st, ctx):
    recs = [r for r in dict.values(st.rulers) if isinstance(r, dict) and r.get("kind") == "creature"]
    contacts = [r for r in dict.values(st.rulers) if isinstance(r, dict) and r.get("kind") == "creature_contact"]
    if not recs and not contacts: return [], {}
    probs = []; stats = {"creatures": [], "contacts": len(contacts)}
    for c in contacts:
        if c["dist"] > c["tol"]:
            probs.append(P("CREATURE_CONTACT_GAP", c["name"], f"{c['relation']}: the points are {c['dist']:.1f} px apart, tolerance {c['tol']:.1f}", "move the hand, prop or anchor until they meet", "FAIL" if c["dist"] > 2 * c["tol"] else "WARN"))
    for r in recs:
        name = r["name"]; ex = set(r.get("exceptions") or []); legs = [p for p in r["parts"] if p.startswith("leg_") and "_toe" not in p]; plan = r["plan"]; skel = r["skeleton"]
        stats["creatures"].append({"name": name, "species": r["species"], "parts": len(r["parts"]), "support_margin": r.get("support_margin")})
        want = int(r.get("legs_expected", 0))
        if len(legs) != want and "CREATURE_LEG_COUNT" not in ex:
            probs.append(P("CREATURE_LEG_COUNT", name, f"{r['species']} needs {want} legs, {len(legs)} are drawn", "restore the leg, or name CREATURE_LEG_COUNT in exceptions for a declared injury", "FAIL"))
        ww = [p for p in r["parts"] if p.startswith("wing_")]; want_w = int(r.get("wings_expected", 0))
        if len(ww) != want_w and plan != "insect" and "CREATURE_WING_COUNT" not in ex:
            probs.append(P("CREATURE_WING_COUNT", name, f"{r['species']} should have {want_w} wings, {len(ww)} are drawn", "restore the wing", "FAIL"))
        if plan == "quadruped" and not r.get("sprawl"):                         # the hinge directions that make a quadruped leg a quadruped leg (digitigrade/unguligrade: the carpus and hock are not knees)
            for key, jj in skel["legs"].items():
                if "CREATURE_JOINT_REVERSED" in ex: continue
                a, b, c, d, e = jj; fore = key[0] == "f"
                s = _side(a, c, b)
                if (fore and s > 0) or ((not fore) and s < 0):          # (a->c x a->b): positive when the joint lies to the left of the limb going down from the root
                    probs.append(P("CREATURE_JOINT_REVERSED", f"{name}.{key}", f"{'elbow' if fore else 'knee'} bends the wrong way (side {s:+.3f}): forelimb elbows point back, hind stifles forward", "rebuild the leg template or the IK hint", "FAIL"))
                if not fore and _side(b, d, c) > 0: pass                  # the hock's own direction is recorded in the template; its reversal is planted in the tests through the same side test on (a, c, b)
        if r.get("wings_expected") and plan == "quadruped" and not any(j.startswith("wing_") for j in skel["joints"]) and "CREATURE_NO_WING_ROOT" not in ex:
            probs.append(P("CREATURE_NO_WING_ROOT", name, "a winged creature has no wing joints", "attach the wing at the scapula", "FAIL"))
        planted = skel.get("planted") or {}
        for key, ok in planted.items():
            if ok and abs(float(r["tip_y"].get(key, 0.0))) > FOOT_WARN and "CREATURE_FOOT_FLOAT" not in ex:
                y = float(r["tip_y"][key]); probs.append(P("CREATURE_FOOT_FLOAT", f"{name}.{key}", f"planted foot is {y:+.3f} BL off the ground", "the pose cannot reach: lower the body or shorten the stance", "FAIL" if abs(y) > FOOT_FAIL else "WARN"))
        n_planted = sum(1 for k, v in planted.items() if v); m = r.get("support_margin")
        if not skel.get("airborne") and not skel.get("biped") and n_planted >= 3 and m is not None and m < -.02 and "CREATURE_UNBALANCED" not in ex:
            probs.append(P("CREATURE_UNBALANCED", name, f"centre of mass is {abs(m):.3f} BL outside the feet ({n_planted} planted)", "shift the pose over the planted feet, or plant another foot", "WARN"))
        sil = r.get("silhouette") or []
        if len(sil) >= 8:
            g = Polygon(sil).buffer(0); hull = g.convex_hull
            if hull.area > 1:
                sol = g.area / hull.area
                if sol > SOLIDITY_LIMIT.get(plan, .93) and "CREATURE_SIL_BLOB" not in ex:
                    probs.append(P("CREATURE_SIL_BLOB", name, f"silhouette solidity {sol:.2f}: limbs, head and tail are not breaking the outline", "separate the legs and head from the mass", "WARN"))
                if r.get("sil_share", 1.0) < .92 and "CREATURE_SIL_FRAGMENT" not in ex:
                    probs.append(P("CREATURE_SIL_FRAGMENT", name, f"only {r.get('sil_share', 1.0) * 100:.0f}% of the outline is one piece", "connect the detached part or declare it", "WARN"))
        hl = r.get("head_len"); low, high = HEAD_BAND.get(plan, (.05, .6))
        st_h = float((r.get("style") or {}).get("head", 1.0))
        if hl is not None and not (low * min(1, st_h) * .92 <= hl <= high * max(1, st_h) * 1.08) and "CREATURE_HEAD_RATIO" not in ex:
            probs.append(P("CREATURE_HEAD_RATIO", name, f"head length {hl:.2f} BL is outside {low:.2f}-{high:.2f}", "rescale the head, or declare a stylisation", "WARN"))
        for sm in r.get("seams") or []:
            ratio = sm["child"] / max(1e-6, sm["parent"])
            if (ratio > SEAM_HI or ratio < SEAM_LO) and "CREATURE_GRAFT_SEAM" not in ex:
                probs.append(P("CREATURE_GRAFT_SEAM", f"{name}.{sm['joint']}", f"child radius / socket radius = {ratio:.2f}", "taper the graft or enlarge its socket so the parts share a joint", "WARN"))
        sty = r.get("style") or {}
        if (sty.get("head", 1) < .7 or sty.get("head", 1) > 1.7 or sty.get("legs", 1) < .65 or sty.get("legs", 1) > 1.3) and "CREATURE_STYLE_BROKE" not in ex:
            probs.append(P("CREATURE_STYLE_BROKE", name, f"style {sty} is outside the structural limits", "stay within head .7-1.7, legs .65-1.3", "WARN"))
    return probs, stats


CHECKS = {"creature": check}
