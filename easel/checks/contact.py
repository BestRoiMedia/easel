"""contact checks (Phase 10): hands on props and feet on the ground. Geometry from the hand and foot reports; what no check can prove is listed as a close-up to inspect.

 CONTACT_FINGER_GAP      a fingertip does not reach the shaft (FAIL past .1 L; the solver's own tolerance is the book's r*.35, estimated)
 CONTACT_FINGER_INSIDE   a finger joint is inside the shaft
 CONTACT_FINGER_ORDER    the fingers do not run index to pinky along the shaft (the stacked band order, DATA/hands)
 CONTACT_PIP_ROW         the PIP row leaves the bar: book 5-12 deg (hands_holding), mc 0.7-3.6 (hands_mc); WARN past 14, FAIL past 28 (estimated margins)
 CONTACT_DIP_BENT        a distal joint past the 25 deg cap (DATA/hands_holding, hands_mc)
 CONTACT_THUMB           the thumb is not on top of the fingers, lands outside .1-1.4 of the way from PIP to fingertip (book .26-.72; the hand-frame and shaft-thickness often put it at the fingertip row, past 1 means just short of it: estimated reach limit), or crosses the fingers under 40 deg
 CONTACT_FRONT_BACK      the layer stack is wrong: the hand's back layer must be below the prop layer, the prop below the hand's front layer
 CONTACT_PROP_OFF_HAND   a held prop's axis misses a grip centre (the prop no longer goes through the fist)
 CONTACT_WRIST_ATTACH    a rig hand's wrist has left the forearm end (a stale or edited hand)
 FOOT_GROUND             a foot floats above or sinks below its declared ground line
Stats list `closeups` (crop boxes) for each hand, grip and foot: the interactions a picture must still be looked at for. Checks say nothing about beauty."""
import math
import numpy as np

GAP_WARN, GAP_FAIL = .05, .1          # L, tip radial gap (estimated from the good-grip and planted runs in tests/test_hands.py)
PIP_WARN, PIP_FAIL = 14.0, 28.0       # deg, see docstring
DIP_CAP = 25.0                        # deg, cited above
FOOT_WARN, FOOT_FAIL = .03, .09       # F, ground distance (estimated; contact shadows are drawn only on a declared ground)
PROP_TOL = .6                         # shaft radii the prop axis may pass from a grip centre (estimated)


def P(code, where, detail, fix, sev="WARN", **kw): return dict(code=code, where=where, detail=detail, fix=fix, severity=sev, **kw)


def _closeup(box_center, half, name, why):
    return {"name": name, "why": why, "box": [round(box_center[0] - half, 1), round(box_center[1] - half, 1), round(2 * half, 1), round(2 * half, 1)]}


def _dist_to_line(p, a, b):
    a, b, p = map(lambda v: np.asarray(v, float), (a, b, p)); u = (b - a) / (np.linalg.norm(b - a) or 1)
    return float(np.linalg.norm((p - a) - u * np.dot(p - a, u)))


def check(st, ctx):
    hr = getattr(st, "hand_reports", {}) or {}; fr = getattr(st, "foot_reports", {}) or {}
    held = hr.get("_held", {}); reps = {k: v for k, v in hr.items() if k != "_held"}
    if not reps and not fr: return [], {}
    probs = []; stats = {"hands": sorted(reps), "feet": sorted(fr), "closeups": []}; idx = {L.name: i for i, L in enumerate(st.layers)}
    for name, m in reps.items():
        if m.get("grip"):
            met = m["metrics"]; L = m["L"]
            stations = met.get("order_along_shaft") or []
            fingers = ("index", "middle", "ring", "pinky")
            for f in fingers:
                c = met[f]
                if c["tip_gap"] > GAP_FAIL: probs.append(P("CONTACT_FINGER_GAP", f"{name}.{f}", f"fingertip {c['tip_gap']:.3f} L off the shaft", "lower the shaft radius or check the grip", "FAIL"))
                elif c["tip_gap"] > GAP_WARN: probs.append(P("CONTACT_FINGER_GAP", f"{name}.{f}", f"fingertip {c['tip_gap']:.3f} L off the shaft", "adjust the grip", "WARN"))
                if c["penetration"] > .02: probs.append(P("CONTACT_FINGER_INSIDE", f"{name}.{f}", f"a joint is {c['penetration']:.3f} L inside the shaft", "reduce curl or shaft radius", "FAIL"))
                cu = m["grip"]["fingers"][f]["curl"]
                if cu[2] > DIP_CAP + 1: probs.append(P("CONTACT_DIP_BENT", f"{name}.{f}", f"DIP {cu[2]:.0f} deg", "keep DIP near .35 of PIP, capped at 25", "WARN"))
            if len(stations) == 4:
                d = np.sign(np.diff(stations))
                if not (np.all(d > 0) or np.all(d < 0)): probs.append(P("CONTACT_FINGER_ORDER", name, f"stations along the shaft {stations}", "rebuild the stack index to pinky", "FAIL"))
            pr = met.get("pip_row_deg")
            if pr is not None:
                if pr > PIP_FAIL: probs.append(P("CONTACT_PIP_ROW", name, f"PIP row is {pr:.1f} deg off the bar", "curl the fingers parallel to the shaft", "FAIL"))
                elif pr > PIP_WARN: probs.append(P("CONTACT_PIP_ROW", name, f"PIP row is {pr:.1f} deg off the bar", "curl the fingers parallel to the shaft", "WARN"))
            th = met.get("thumb") or {}
            if th.get("style") == "wrap":
                if not th.get("on_top"): probs.append(P("CONTACT_THUMB", name, "thumb tip is not on top of the fingers", "land the thumb over the index and middle", "WARN"))
                lf = th.get("landing_frac"); cr = th.get("cross_deg")
                if lf is not None and not (.1 <= lf <= 1.4): probs.append(P("CONTACT_THUMB", name, f"thumb lands {lf:.2f} of the way along the fingers (book .26-.72)", "adjust grip.lands", "WARN"))
                if cr is not None and cr < 40: probs.append(P("CONTACT_THUMB", name, f"thumb crosses the fingers at {cr:.0f} deg (book 43-87, near 80)", "steer the thumb across the shaft", "WARN"))
            c2 = st.anchors.get(f"hand.{name}.c")
            if c2 is not None: stats["closeups"].append(_closeup(c2, L * .9 * (m.get("px_per_L", 1.0)), f"hand.{name}", "finger order, thumb on top, shaft through the fist"))
        if m.get("forearm_end") and m.get("figure"):
            w = m["wrist"]; fe = m["forearm_end"]
            if math.hypot(w[0] - fe[0], w[1] - fe[1]) > m["L"] * .35: probs.append(P("CONTACT_WRIST_ATTACH", name, "hand wrist is off the forearm end", "re-run the hand op after moving the arm", "FAIL"))
    for pid, info in held.items():
        for h in info["hands"]:
            c = st.anchors.get(f"hand.{h}.c"); r = info["r0"]
            if c is None: continue
            d = _dist_to_line(c, info["axis"][0], info["axis"][1])
            if d > max(r * PROP_TOL, .5): probs.append(P("CONTACT_PROP_OFF_HAND", f"{pid}/{h}", f"prop axis passes {d:.1f} units from the grip centre", "bind the prop to the hands (`held_prop`) instead of moving it alone", "FAIL"))
        hb = (info.get("back_layer"), info.get("front_layer"), info.get("layer"))
        if all(x in idx for x in hb):
            if not (idx[hb[0]] < idx[hb[2]] < idx[hb[1]]): probs.append(P("CONTACT_FRONT_BACK", pid, f"layer order {hb[0]}={idx[hb[0]]}, {hb[2]}={idx[hb[2]]}, {hb[1]}={idx[hb[1]]}: the prop must lie between the hand's back and front layers", "move the layers so the fingers cover the prop and the prop covers the palm", "FAIL"))
    for name, f in fr.items():
        if f.get("ground") is None: continue
        err = float(f["ground_y"]) - float(f["ground"]); F = f["F"]
        ok_h = abs(err) <= FOOT_WARN * F
        if not ok_h:
            sev = "FAIL" if abs(err) > FOOT_FAIL * F else "WARN"
            probs.append(P("FOOT_GROUND", name, f"sole is {err:+.1f} units from the ground line {f['ground']}", "place the ankle so the sole sits on the ground", sev))
        stats["closeups"].append(_closeup((f.get("ground_x", 0.0), f["ground_y"]), F * .75, f"foot.{name}", "heel and ball on the ground line, arch and ankle reading"))
    return probs, stats


CHECKS = {"contact": check}
