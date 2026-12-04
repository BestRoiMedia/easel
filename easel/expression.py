"""expression: a character's intention as coordinated face controls (phase 13).

One intent (an emotion name, a blend, or explicit controls) resolves to a single table of controls: brows, lids, gaze, cheeks, mouth, jaw. The controls are coupled by
`solve` the way a face is (a smile lifts the cheeks and pushes up the lower lids; an open mouth comes from a dropped jaw; a lowered brow bears down on the upper lid), so an
expression cannot be assembled from parts that disagree unless that is asked for. The geometry (lids wrapped around a rotating eyeball, the iris foreshortened in its socket,
open mouths with teeth, tongue and a dark cavity) is in this module too; the painter in portrait.py only places what it is given.

Sources: DATA/manga_big/eyes_expressions.json rules (p84-98) and its three measured paint-overs (anger inner brow 12-17 deg below outer, smug 10-20, surprise arched 6-8;
mouth width over inter-ocular .29/.57/.43; surprise opening h/w .89), NOTES_characters 2.5, DATA/characters/heads.json expr:* mouth widths. Those are n=1 to n=20, so the tables
are stated as estimated where nothing measured applies. Checks say nothing about whether an expression is beautiful: only that it does not contradict itself."""
import math
import numpy as np

CONTROLS = {
    "brow_in": 0.0,      # inner end up (+) / down (-), -1..1
    "brow_out": 0.0,     # outer end up (+) / down (-)
    "brow_furrow": 0.0,  # 0..1 inner ends pull together and down
    "lid_up": 0.0,       # -1 closed .. 0 relaxed .. +1 wide
    "lid_low": 0.0,      # 0..1 the lower lid rises
    "squint": 0.0,       # 0..1 both lids narrow
    "cheek": 0.0,        # 0..1 cheeks raised
    "smile": 0.0,        # -1 frown .. +1 smile: mouth corners
    "mouth_open": 0.0,   # 0..1 the lips part
    "mouth_w": 0.0,      # -1 narrow .. +1 wide
    "mouth_round": 0.0,  # 0..1 'oo'
    "teeth": 0.0,        # 0..1 how much of the upper teeth shows when the lips part
    "tongue": 0.0,       # 0..1
    "jaw_drop": 0.0,     # 0..1 the mandible rotates down (moves the chin outline)
    "closed_happy": 0.0, # 0..1 closed lids bow up (^) instead of down
    "blush": 0.0,        # 0..1
    "nose_wrinkle": 0.0, # 0..1
}
CONTROL_RANGE = {"brow_in": (-1, 1), "brow_out": (-1, 1), "lid_up": (-1, 1.2), "smile": (-1, 1), "mouth_w": (-1, 1)}   # others 0..1
PER_SIDE = ("brow_in", "brow_out", "brow_furrow", "lid_up", "lid_low", "squint", "cheek", "smile")     # may differ left and right

# table entries are estimated from the books' rules unless noted. side deltas, where present, are deliberate asymmetry: "l" = image-left, "r" = image-right
EMOTIONS = {
    "neutral": {},
    "content": dict(smile=.38, cheek=.15, brow_in=.04, brow_out=.05),
    "joy": dict(smile=.75, cheek=.6, lid_up=-.12, lid_low=.3, brow_in=.22, brow_out=.28, mouth_open=.32, jaw_drop=.28, teeth=.75, mouth_w=.28),
    "laugh": dict(smile=.95, cheek=.9, lid_up=-1.0, closed_happy=1.0, brow_in=.42, brow_out=.3, mouth_open=.78, jaw_drop=.72, teeth=.8, tongue=.5, mouth_w=.45),
    "sad": dict(smile=-.42, brow_in=.5, brow_out=-.32, lid_up=-.32, lid_low=.08, cheek=.0, mouth_w=-.12),                 # book: low furrowed inner brows (p84-98)
    "cry": dict(smile=-.62, brow_in=.75, brow_out=-.45, lid_up=-.5, lid_low=.3, squint=.25, mouth_open=.55, jaw_drop=.4, teeth=.15, mouth_w=.12, blush=.55),   # book: crying reddens nose and cheeks
    "anger": dict(smile=-.42, brow_in=-.72, brow_out=.3, brow_furrow=.85, lid_up=-.1, lid_low=.25, squint=.15, mouth_w=.05, teeth=.2),   # measured manga_big ex096: inner end 12-17 deg below the outer. book: mouth and brows, squared
    "rage": dict(smile=-.5, brow_in=-.95, brow_out=.5, brow_furrow=1.0, lid_up=.25, lid_low=.3, mouth_open=.6, jaw_drop=.42, teeth=1.0, mouth_w=.45, blush=.4, nose_wrinkle=.6),
    "surprise": dict(brow_in=.72, brow_out=.82, lid_up=.8, mouth_open=.62, jaw_drop=.55, mouth_w=-.2, mouth_round=.45, teeth=.1),    # book: high brows, wide open mouth; measured ex098 opening h/w .89
    "shock": dict(brow_in=.95, brow_out=1.0, lid_up=1.15, mouth_open=.95, jaw_drop=.9, mouth_w=.0, mouth_round=.3, teeth=.15),       # book: big, wide eyes, open mouth
    "fear": dict(smile=-.3, brow_in=.75, brow_out=.05, brow_furrow=.35, lid_up=.7, lid_low=.2, mouth_open=.4, jaw_drop=.3, mouth_w=.25, teeth=.4),
    "disgust": dict(smile=-.38, brow_in=-.5, brow_out=-.05, brow_furrow=.5, squint=.45, lid_low=.45, nose_wrinkle=.85, mouth_open=.12, teeth=.3),
    "smug": dict(smile=.42, brow_in=-.28, brow_out=.32, lid_up=-.28, cheek=.25, side={"r": dict(smile=.28, cheek=.2, brow_out=.3, brow_in=-.12), "l": dict(smile=-.25, cheek=-.15)}),   # book: downward slanting brows, crooked smile; measured ex097 10-20 deg
    "shy": dict(smile=.28, brow_in=.42, brow_out=-.05, brow_furrow=.2, lid_up=-.18, blush=.9, mouth_w=-.18),           # book: blush, furrowed brows
    "determined": dict(smile=-.08, brow_in=-.5, brow_out=.2, brow_furrow=.55, lid_up=-.08, lid_low=.18, mouth_w=-.08),
    "tired": dict(brow_in=.1, brow_out=-.18, lid_up=-.62, lid_low=.1, smile=-.1, mouth_w=-.05),
    "wink": dict(smile=.6, cheek=.5, brow_in=.1, brow_out=.2, side={"r": dict(lid_up=-1.8, closed_happy=1.0, lid_low=.3)}),      # deliberate asymmetry
}
# what exaggeration adds per unit of intensity above 1 (estimated): manga's big versions go further on the same controls and add a few shapes the subtle version never has
EXAGGERATE = {
    "joy": dict(mouth_open=.3, jaw_drop=.3, lid_up=-.25, cheek=.2), "laugh": dict(jaw_drop=.25, lid_up=-.05), "sad": dict(brow_in=.2, lid_up=-.2, mouth_open=.15, jaw_drop=.1),
    "anger": dict(brow_in=-.25, mouth_open=.3, jaw_drop=.2, teeth=.3, blush=.3), "surprise": dict(lid_up=.3, mouth_open=.3, jaw_drop=.3), "fear": dict(brow_in=.2, lid_up=.3, mouth_open=.3, jaw_drop=.25), "shy": dict(blush=.2, mouth_w=-.15), "smug": dict(smile=.15),
}


def _clamp(k, v):
    lo, hi = CONTROL_RANGE.get(k, (0.0, 1.0)); return float(max(lo, min(hi, v)))


def _scaled(values, I, emo):
    """intensity: below 1 scales the rest pose toward neutral; above 1 pushes past it and adds that emotion's exaggeration extras"""
    out = {}
    for k, v in values.items():
        if k == "side": continue
        out[k] = v * I if I <= 1 else v * (1 + (I - 1) * .6)
    if I > 1:
        for k, v in EXAGGERATE.get(emo, {}).items(): out[k] = out.get(k, 0.0) + v * (I - 1)
    return out


def _side_scaled(side, I): return {s: {k: v * (I if I <= 1 else 1 + (I - 1) * .6) for k, v in d.items()} for s, d in (side or {}).items()}


def _blend(emo_weights, I):
    """a normalised blend of named emotions, each at its own weight, all at intensity I"""
    total = sum(w for w in emo_weights.values() if w > 0) or 1.0
    out, side = {}, {}
    for emo, w in emo_weights.items():
        if emo not in EMOTIONS: raise ValueError(f"unknown emotion '{emo}'")
        v = EMOTIONS[emo]; f = w / total
        for k, x in _scaled(v, I, emo).items(): out[k] = out.get(k, 0.0) + x * f
        for s, d in _side_scaled(v.get("side"), I).items():
            ss = side.setdefault(s, {})
            for k, x in d.items(): ss[k] = ss.get(k, 0.0) + x * f
    return out, side


def resolve(spec=None):
    """expression spec -> {controls, side, gaze, intent, solved_from}. spec may be: None; a name; {"emotion": name, "intensity": x}; {"blend": {name: w}, "intensity": x}; explicit
    control keys (override the emotion, applied after the coupling, so a deliberate contradiction is really drawn and check_expression can say so); "asym": {"l"|"r": {control: delta}};
    "gaze": [x, y] (-1..1, + right/down, in the head's frame) or "gaze_at" resolved by the caller; "deliberate": [codes] to acknowledge contradictions"""
    if spec is None: spec = {}
    if isinstance(spec, str): spec = {"emotion": spec}
    spec = dict(spec); I = float(spec.get("intensity", 1.0)); side = {}
    if "blend" in spec: base, side = _blend(dict(spec["blend"]), I); intent = dict(blend=spec["blend"], intensity=I)
    elif spec.get("emotion") and spec["emotion"] != "neutral":
        name = spec["emotion"]
        if name not in EMOTIONS: raise ValueError(f"unknown emotion '{name}'")
        base = _scaled(EMOTIONS[name], I, name); side = _side_scaled(EMOTIONS[name].get("side"), I); intent = dict(emotion=name, intensity=I)
    else: base, intent = {}, dict(emotion="neutral", intensity=I)
    c = {k: float(base.get(k, v)) for k, v in CONTROLS.items()}
    explicit = {k: float(spec[k]) for k in CONTROLS if k in spec}
    for s_, d_ in (spec.get("asym") or {}).items():
        for k, v in d_.items(): side.setdefault(s_, {})[k] = side.get(s_, {}).get(k, 0.0) + float(v)
    return solve(c, side, explicit, spec, intent)


def solve(c, side, explicit, spec, intent):
    """the coupling: one face moves as one (estimated gains; book rule: 'the changes are mostly brows, lid, mouth', NOTES_characters 2.5). Explicit controls are written after it"""
    c = dict(c)
    # a smile lifts the cheeks, and the raised cheek pushes the lower lid up and softens the lower edge of the eye
    if c["smile"] > 0:
        c["cheek"] = max(c["cheek"], .85 * c["smile"]); c["lid_low"] = max(c["lid_low"], .5 * c["smile"])
    # a jaw drop is what opens a mouth; the mouth widens slightly and lengthens the upper lip
    c["jaw_drop"] = max(c["jaw_drop"], c["mouth_open"] * .78)
    # a furrowed brow bears down on the upper lid; high brows lift it
    if c["brow_furrow"] > 0: c["lid_up"] = min(c["lid_up"], .2 * (1 - c["brow_furrow"]) + c["lid_up"] - .25 * c["brow_furrow"])
    br = max(c["brow_in"], c["brow_out"])
    if br > .3: c["lid_up"] = max(c["lid_up"], c["lid_up"] + .22 * (br - .3))
    if c["cheek"] > .6: c["squint"] = max(c["squint"], .25 * (c["cheek"] - .6))
    for k in c: c[k] = _clamp(k, c[k])
    c.update({k: _clamp(k, v) for k, v in explicit.items()})
    sides = {s: {k: _clamp(k, c[k] + side.get(s, {}).get(k, 0.0)) for k in c} for s in ("l", "r")}
    # a one-sided smile lifts its own cheek and lower lid (same coupling)
    for s, d in sides.items():
        sm = d["smile"]
        if sm > c["smile"] + .05:
            d["cheek"] = max(d["cheek"], .85 * sm); d["lid_low"] = max(d["lid_low"], .5 * sm)
    gaze = list(spec.get("gaze", [0.0, 0.0]))
    return dict(controls=c, side=sides, gaze=[float(gaze[0]), float(gaze[1])], intent=intent, deliberate=list(spec.get("deliberate", [])), explicit=sorted(explicit), asym=bool(spec.get("asym") or any(EMOTIONS.get(n, {}).get("side") for n in ([intent.get("emotion")] if "emotion" in intent else list((intent.get("blend") or {}).keys())))))


def C_(r, k, s):
    """a control's value on side s (-1 = image left, +1 = image right)"""
    return float(r["side"]["l" if s < 0 else "r"][k]) if k in PER_SIDE else float(r["controls"][k])


# =========================================================================================== contradiction checks
CONTRADICTIONS = [   # (code, test(controls, sides), detail, fix). WARN only: an uneasy smile is a real acting choice, so "deliberate": [CODE] silences it (and it stays in the report as acknowledged)
    ("EXPR_SMILE_ANGRY_BROWS", lambda c, s: c["smile"] > .4 and (c["brow_furrow"] > .55 or c["brow_in"] < -.5), "a clear smile with brows bearing down", "soften the brows, or declare it deliberate (a menacing smile)"),
    ("EXPR_FROWN_HAPPY_EYES", lambda c, s: c["smile"] < -.3 and (c["cheek"] > .5 or c["closed_happy"] > .4), "corners down with raised cheeks or laughing lids", "drop the cheek and lid response"),
    ("EXPR_WIDE_AND_RAISED_LOWER", lambda c, s: c["lid_up"] > .55 and c["lid_low"] > .55, "the upper lid is wide while the lower lid is raised hard", "a wide eye needs a low lower lid"),
    ("EXPR_MOUTH_OPEN_JAW_SHUT", lambda c, s: c["mouth_open"] > .35 and c["jaw_drop"] < .1, "open lips with no jaw movement", "drop the jaw (jaw_drop) so the chin outline moves"),
    ("EXPR_SMILE_NO_CHEEK", lambda c, s: c["smile"] > .5 and c["cheek"] < .15 and c["lid_low"] < .15, "a smile with dead cheeks and lower lids", "raise cheek and lid_low: a smile is the whole face"),
    ("EXPR_ROUND_AND_WIDE", lambda c, s: c["mouth_round"] > .5 and c["mouth_w"] > .35, "a round 'oo' mouth pulled wide at the same time", "pick one mouth shape"),
    ("EXPR_SHOCK_FLAT_BROWS", lambda c, s: c["lid_up"] > .7 and c["mouth_open"] > .6 and max(c["brow_in"], c["brow_out"]) < .1, "wide eyes and open mouth with brows at rest", "lift the brows: shock lifts the whole upper face"),
    ("EXPR_SIDES_OPPOSITE", lambda c, s: s["l"]["smile"] * s["r"]["smile"] < -.12 or abs(s["l"]["brow_in"] - s["r"]["brow_in"]) > .9, "the two sides of the face are playing opposite emotions", "declare the asymmetry (asym) or bring the sides together"),
]


def check_expression(r, name=""):
    """contradictions in a resolved expression -> list of problem dicts (code, where, detail, fix, severity WARN; acknowledged ones are severity INFO)"""
    c, s, out = r["controls"], r["side"], []
    for code, test, detail, fix in CONTRADICTIONS:
        if test(c, s):
            if code == "EXPR_SIDES_OPPOSITE" and r.get("asym"): continue
            out.append(dict(code=code, where=name, detail=detail, fix=fix, severity="INFO" if code in r.get("deliberate", []) else "WARN"))
    return out


# =========================================================================================== gaze: eyeballs rotating in the sockets
GAZE_MAX = (38.0, 26.0)     # deg, rotation limits of the eye in the socket. estimated (the anime eye shows no white past this)


def gaze_angles(eye_scr, target, H, yaw, pitch, roll, depth=1.1):
    """target (canvas) -> eyeball rotation (deg x, y) in the head's own frame. Each eye aims from its own position, so both converge on one target; the rotations clamp to the socket. depth: how far in front of the face the target sits (heads)"""
    dx, dy = (np.asarray(target, float) - np.asarray(eye_scr, float)) / H; dz = float(depth)
    c, s = math.cos(math.radians(-roll)), math.sin(math.radians(-roll)); dx, dy = dx * c - dy * s, dx * s + dy * c
    # undo the head rotation (the inverse of construct._rot)
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    y1 = dy * cp - dz * sp; z1 = dy * sp + dz * cp
    x0 = dx * cy - z1 * sy; z0 = dx * sy + z1 * cy
    ax = math.degrees(math.atan2(x0, max(z0, .05))); ay = math.degrees(math.atan2(y1, max(z0, .05)))
    return float(np.clip(ax, -GAZE_MAX[0], GAZE_MAX[0])), float(np.clip(ay, -GAZE_MAX[1], GAZE_MAX[1]))


def iris_in_socket(gx_deg, gy_deg, a, side, rx0, ry0, u0=.04, v0=.08):
    """the iris on a rotating eyeball, in eye-local units of a (half width): u + toward the outer corner of THIS eye; returns (cu, cv, rx, ry). The eyeball radius is a little under the eye half-width (estimated), so the shift is R*sin(theta) and the disc foreshortens by cos(theta)"""
    tx, ty = math.radians(gx_deg), math.radians(gy_deg)
    R = .78
    cu = u0 + side * R * math.sin(tx); cv = v0 + R * .92 * math.sin(ty)
    return cu, cv, rx0 * (.35 + .65 * math.cos(tx)), ry0 * (.4 + .6 * math.cos(ty))


# =========================================================================================== eye opening: lids wrapped on the eyeball
UP_F = np.array([[-1.0, .28], [-.76, -.1], [-.34, -.52], [.14, -.68], [.6, -.58], [.92, -.22], [1.08, .06]])     # front construction, outer = +u, units of half width; authored proportion (estimated from Vesna, opening height/width ~.74)
LO_F = np.array([[1.08, .06], [.76, .38], [.25, .58], [-.3, .58], [-.74, .44], [-1.0, .28]])
UP_S = np.array([[-1.0, -.04], [-.86, -.62], [-.45, -.86], [.05, -.72], [.5, -.42], [.82, -.12], [1.04, .08]])   # profile construction: triangular, tall at the cornea (front), running out to the outer corner
LO_S = np.array([[1.04, .08], [.72, .2], [.3, .42], [-.2, .62], [-.75, .62], [-1.0, -.04]])


def eye_opening(r, side, profile, q, gaze_deg):
    """lid curves in eye-local units (u outer, v down), multiples of the half width: (upper, lower, closure amount) already including lid_up, lid_low, squint, closed_happy, droop, eye height and the gaze's lid-follow"""
    k = float(q["eye_h"]); lu = C_(r, "lid_up", side) * 1.0; ll = C_(r, "lid_low", side); sq = C_(r, "squint", side); ch = float(r["controls"]["closed_happy"]); dr = float(q.get("droop", 0.0))
    up = UP_F + (UP_S - UP_F) * profile; lo = LO_F + (LO_S - LO_F) * profile
    closed = up[0] + (up[-1] - up[0]) * ((up[:, 0] - up[0, 0]) / (up[-1, 0] - up[0, 0]))[:, None]  # the corner chord
    arch = (1 - ((up[:, 0] - (up[0, 0] + up[-1, 0]) / 2) / ((up[-1, 0] - up[0, 0]) / 2)) ** 2)
    closed_v = closed[:, 1] + (-.3 * ch + .2 * (1 - ch)) * arch      # bows up (^) for a laughing closed lid, down for a sleeping one
    gv = float(gaze_deg[1]) / GAZE_MAX[1]    # gaze down brings the upper lid with it; gaze up lifts it
    op = float(np.clip(1.0 + lu * (.34 if lu > 0 else 1.0) - sq * .32 - .2 * dr - .22 * max(gv, 0) + .1 * max(-gv, 0), 0, 1.5))
    uu = up.copy(); uu[:, 1] = closed_v + (up[:, 1] - closed_v) * k * op
    gu = float(gaze_deg[0]) / GAZE_MAX[0] * side       # the lid peak leans toward where the eye points: lid wrapping the ball
    uu[:, 0] = uu[:, 0] + gu * .12 * arch
    uu[:, 1] = uu[:, 1] - np.abs(gu) * .03 * arch
    close_lo = closed[::-1, 1] * 1.0     # the lower lid's flat line is the same corner chord
    lo_i = np.interp(lo[:, 0], closed[:, 0], closed[:, 1])
    lv = lo.copy(); lv[:, 1] = lo_i + (lo[:, 1] - lo_i) * k * (1 - .7 * ll - .35 * sq) * (1 + .15 * dr) * (1 - max(0.0, -lu - .55) * .8)
    return uu, lv, float(np.clip(1 - op, 0, 1))


def lash_profile(n, q, wing_extra=0.0):
    """thickness of the upper lash line along the lid (inner -> outer), units of head height: thin inner end, heavy at the outer two thirds, like the authored eyes"""
    t = np.linspace(0, 1, n); return (.005 + .026 * float(q["lash"]) * np.interp(t, [0, .3, .72, .95, 1], [0, .55, 1, .86, .45]))


# =========================================================================================== mouth
def mouth_curves(r, q, near_scale=1.0, far_scale=1.0, near_side=-1):
    """the mouth in head units around its centre: {corners, line, upper, lower, interior, teeth, tongue, ...}. x has the near side scaled by near_scale and the far side by far_scale (perspective compression), y down. Smile lifts each corner on its own side; an open mouth is a cavity bounded by the lips, with teeth along the top and a tongue at the bottom"""
    c = r["controls"]; sm_l, sm_r = C_(r, "smile", -1), C_(r, "smile", 1)
    w0 = float(q["mouth_w"]) * (1 + .3 * c["mouth_w"]) * (1 - .3 * c["mouth_round"]); open_ = float(np.clip(c["mouth_open"], 0, 1)); w0 *= 1 + .1 * open_
    def sx(x):
        return x * (near_scale if (x > 0) == (near_side > 0) else far_scale) if x != 0 else 0.0
    rc_l, rc_r = .02 * sm_l, .02 * sm_r
    corner_l = (-w0 * (1 + .1 * max(sm_l, 0)), -rc_l); corner_r = (w0 * (1 + .1 * max(sm_r, 0)), -rc_r)
    wt = float(q.get("lip_full", 1.0)) * (1 - .2 * max(sm_l + sm_r, 0) * .5)
    if open_ < .06:   # closed: a long soft line over a short full lower lip, the lips reading as two shapes (authored Vesna/Mira)
        dip = .005 * (1 - .4 * (sm_l + sm_r) / 2 * (sm_l + sm_r > 0)) + .006 * max(-(sm_l + sm_r) / 2, 0) * -1
        line = [corner_l, (-.48 * w0, corner_l[1] * .35 + .004 + dip), (0, .0022 + dip), (.48 * w0, corner_r[1] * .35 + .004 + dip), corner_r]
        h_up = .0185 * wt; h_lo = .033 * wt
        upper = [corner_l, (-.54 * w0, -.6 * h_up + corner_l[1] * .4), (-.16 * w0, -h_up + corner_l[1] * .2 * .2), (0, -.68 * h_up), (.16 * w0, -h_up + corner_r[1] * .2 * .2), (.54 * w0, -.6 * h_up + corner_r[1] * .4), corner_r]
        lower = [corner_l, (-.52 * w0, .012 + corner_l[1] * .35 + dip), (0, .009 + h_lo * .78 + dip * .5), (.52 * w0, .012 + corner_r[1] * .35 + dip), corner_r]
        return dict(open=False, corners=[list(corner_l), list(corner_r)], line=_t(line, sx), upper=_t(upper, sx), lower=_t(lower, sx), w=w0, smile=(sm_l + sm_r) / 2, h=h_up + h_lo)
    # open: a rounded cavity whose height comes from the jaw; a smile flattens the top and bows the bottom (D shape), a round 'oo' narrows it toward an oval; the lips rim it
    H_ = .1 * open_ * (1 + .3 * c["mouth_round"]) + .02
    sm = (sm_l + sm_r) / 2
    arch = .008 * (1 - max(sm, 0)) + .012 * c["mouth_round"]; sag = .012 * max(-sm, 0)
    xs = np.array([-1, -.72, -.38, 0, .38, .72, 1.0]) * w0; xw = np.abs(xs) / w0
    cy_top = lambda x_: (corner_l[1] * (x_ < 0) + corner_r[1] * (x_ > 0)) * (abs(x_) / w0) ** 1.6 if abs(x_) > 1e-9 else 0.0
    top = [(float(x_), cy_top(x_) + (-arch * (1 - (abs(x_) / w0) ** 2)) + sag) for x_ in xs]
    roundness = .9 - .25 * max(sm, 0) + .35 * c["mouth_round"]
    bottom_d = lambda x_: H_ * (1 - (abs(x_) / w0) ** 2.0) ** (.55 if roundness > .8 else .75)
    bottom = [(float(x_), cy_top(x_) + bottom_d(x_) * (.92 + .1 * max(sm, 0)) + sag * .5) for x_ in xs][::-1]
    lip_up = wt * .0165; lip_lo = wt * .024
    up_lip_o = [(float(x_), cy_top(x_) - arch * (1 - xw[i] ** 2) - lip_up * (1 - xw[i] ** 2.4) * (.72 if i == 3 else 1)) for i, x_ in enumerate(xs)]
    lo_lip_o = [(p[0], p[1] + lip_lo * (1 - (p[0] / max(w0, 1e-6)) ** 2) ** .7) for p in bottom]
    th = float(c["teeth"]) * (.03 + .55 * H_ * (.55 + .45 * max(sm, 0)))    # a band under the upper lip
    teeth_top = [(p[0] * .88, p[1] + .001) for p in top]
    teeth_bot = [(x * .94, y + th * (1 - (x / max(w0, 1e-6)) ** 2 * .35)) for x, y in teeth_top][::-1]
    tg = float(c["tongue"]); tongue = None
    if tg > .05 or open_ > .35:
        tw = w0 * (.56 + .12 * tg); ty = H_ * (.68 - .26 * tg)
        tongue = [(-tw, H_ * 1.02), (-tw * .55, ty + .01 * H_), (0, ty), (tw * .55, ty + .01 * H_), (tw, H_ * 1.02)]
    return dict(open=True, corners=[list(corner_l), list(corner_r)], top=_t(top, sx), bottom=_t(bottom, sx), up_lip=_t(up_lip_o, sx), lo_lip=_t(lo_lip_o, sx), teeth=_t(teeth_top + teeth_bot, sx) if c["teeth"] > .05 else None, tongue=_t(tongue, sx) if tongue else None, w=w0, smile=sm, h=H_ + lip_lo + lip_up)


def _t(pts, sx): return [(sx(p[0]), p[1]) for p in pts]


SHEET_DEFAULT = ["neutral", "content", "joy", "laugh", "sad", "cry", "anger", "rage", "surprise", "fear", "disgust", "smug", "shy", "determined", "tired", "wink"]
RANGE_LABELS = [("subtle", .4), ("clear", 1.0), ("exaggerated", 1.5)]
