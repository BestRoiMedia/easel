#!/usr/bin/env python3
"""Phase 31 gallery: every species drawn with the `creature` op, side and three-quarter views, expressions, stylisation, skeleton overlays, a hybrid, and one interaction scene.
`make_gallery.py OUT_DIR [group ...]` writes GROUP.ops.json (canvas + ops, replayable through `easel.py batch`) and GROUP.png into OUT_DIR. The checked-in .ops.json logs are the samples; the PNGs are made on demand."""
import json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); EASEL = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, EASEL)


def C(name, species, x, y, sc, **kw): return dict({"op": "creature", "name": name, "species": species, "at": [x, y], "scale": sc}, **kw)


def quad_views():
    return 1500, 1000, [C("horse", "horse", 420, 450, 300, gait="walk", expression="alert"), C("horse34", "horse", 1120, 440, 290, gait="trot", yaw=32, pitch=6), C("wolf", "wolf", 410, 930, 280, gait="trot", expression="alert"), C("wolf34", "wolf", 1120, 930, 280, gait="stand", yaw=34, pitch=6, expression="neutral")]


def cats_and_dogs():
    return 1500, 1000, [C("cat", "cat", 400, 440, 300, gait="stalk", expression="alert"), C("cat34", "cat", 1130, 440, 300, gait="sit", yaw=32, pitch=4, expression="calm"), C("dog", "dog", 400, 920, 280, gait="walk", expression="happy"), C("dog34", "dog", 1130, 920, 280, gait="gallop", yaw=-22, expression="aggression")]


def birds():
    return 1500, 1000, [C("eagle_perch", "eagle", 300, 500, 300, pose="perch", expression="alert"), C("eagle_flight", "eagle", 960, 340, 260, pose="flight", yaw=30, pitch=14), C("pigeon_perch", "pigeon", 320, 950, 270, pose="perch"), C("pigeon_down", "pigeon", 1000, 790, 260, pose="downstroke", yaw=-20, pitch=8)]


def cold_blooded():
    return 1500, 1000, [C("lizard", "lizard", 410, 300, 300, gait="walk", pitch=26, yaw=-14), C("snake", "snake", 1060, 300, 240, pitch=34), C("trout", "trout", 430, 760, 380), C("ant", "ant", 1050, 690, 420, pitch=10), C("beetle", "beetle", 1090, 950, 380, pitch=36, yaw=-30)]


def invented():
    return 1500, 960, [C("griffin", "griffin", 330, 780, 360, gait="walk", yaw=12, expression="alert"), C("drake", "drake", 1120, 780, 300, gait="stand", yaw=14, pitch=6)]


def skeleton_overlay():
    return 1500, 620, [C("cat", "cat", 280, 520, 300, gait="stand", guide=True), C("horse", "horse", 760, 540, 330, gait="stand", guide=True), C("eagle", "eagle", 1230, 500, 270, pose="flight", yaw=20, pitch=10, guide=True)]


def expressions():
    return 1500, 960, [C("dog_happy", "dog", 260, 420, 230, expression="happy"), C("dog_aggr", "dog", 760, 420, 230, expression="aggression"), C("dog_fear", "dog", 1260, 420, 230, expression="fear", gait="crouch"), C("horse_calm", "horse", 280, 930, 240, expression="calm"), C("cat_aggr", "cat", 800, 900, 260, gait="crouch", expression="aggression"), C("horse_aggr", "horse", 1280, 930, 240, expression="aggression")]


def stylised():
    return 1500, 640, [C("wolf_real", "wolf", 330, 600, 300), C("wolf_chibi", "wolf", 1000, 600, 300, style={"head": 1.55, "legs": .72, "bulk": 1.1, "simplify": .7}, expression="happy", gait="stand")]


def scene():
    """a girl offering an apple to a horse: the hand is placed from the horse's muzzle anchor (creature op first, then the figure's reach IK), and the contact is recorded for the check"""
    import tempfile, shutil as _sh
    import figure as FG
    from core import Doc
    W, H = 1400, 900; GY = 790
    PAL = {"op": "palette", "colors": {"ink": "#231d1c", "skin": {"base": "#e4b48e", "shadow": "#b57e63"}, "cloth": {"base": "#567ea8", "shadow": "#3a5574"}, "apple": "#c0392b", "hair": "#6a4023", "grass": "#a7ab74"}}
    horse = {"op": "creature", "name": "horse", "species": "horse", "at": [500, GY], "scale": 430, "gait": "stand", "expression": "calm", "head_pitch": -24, "neck": -26}
    td = tempfile.mkdtemp(); d = Doc.create(td, W, H, 1, 3); d.append(horse); nose = d.state(keep=False).anchors["cr.horse.nose"]; _sh.rmtree(td, ignore_errors=True)
    hu = 76.0; hand = [nose[0] + 30, nose[1] + 24]
    rig = {"yaw": -68, "stance": {"type": "contrapposto", "weight": "l"}, "neck": {"turn": -6}, "reach": {"hand_l": {"to": [0, 0, 2.4]}}}
    fig = {"name": "mira", "root": [985, GY - 4.0 * hu], "hu": hu, "build": "heroine_avg", "style": "hero", "layer": "pose", "rig": rig}
    for it in range(14):                          # proportional correction of the IK target and the planted height (the rig's own plant is relative to its root)
        F = FG.pose(fig); J = F["joints"]; feet = max(J["ball_n"][1], J["ball_f"][1], J["heel_n"][1], J["heel_f"][1]); fig["root"][1] += GY - feet
        wr = J["wr_n"]; dx = hand[0] - wr[0]; dy = hand[1] - wr[1]; to = rig["reach"]["hand_l"]["to"]; to[2] += -dx / hu * .45; to[1] += -dy / hu * .5
    hx, hy = J["head_c"]; hr = hu * .46
    ops = [PAL, {"op": "layer", "name": "bg", "kind": "vector"}, {"op": "layer", "name": "body", "kind": "vector"}, {"op": "shape", "id": "ground", "layer": "bg", "shape": {"type": "rect", "xywh": [0, GY - 60, W, H - GY + 60]}, "fill": "grass", "line": None},
           horse,
           dict({"op": "figure"}, **fig), {"op": "body", "figure": "mira", "id": "mira", "layer": "body"},
           {"op": "garment", "figure": "mira", "id": "mira_dress", "type": "dress", "layer": "costume", "fill": "cloth"},
           {"op": "shape", "id": "hair_mass", "layer": "body", "shape": {"type": "poly", "points": [[hx - hr * .9, hy - hr * .35], [hx - hr * .55, hy - hr * .95], [hx + hr * .15, hy - hr * 1.15], [hx + hr * .8, hy - hr * .75], [hx + hr * 1.05, hy + hr * .05], [hx + hr * 1.3, hy + hr * .9], [hx + hr * 1.35, hy + hr * 1.7], [hx + hr * .95, hy + hr * 1.75], [hx + hr * .55, hy + hr * 1.3], [hx + hr * .25, hy + hr * .75], [hx - hr * .05, hy + hr * .25], [hx - hr * .3, hy - hr * .15], [hx - hr * .55, hy - hr * .28]]}, "fill": "hair"},
           {"op": "shape", "id": "eye", "layer": "body", "shape": {"type": "ellipse", "c": [hx - hr * .55, hy + hr * .05], "r": [2.6, 3.6]}, "fill": "ink"},
           {"op": "shape", "id": "apple", "layer": "body", "shape": {"type": "ellipse", "c": [hand[0] - 10, hand[1] - 12], "r": [20, 19]}, "fill": "apple"},
           {"op": "creature_contact", "name": "feeding", "a": "cr.horse.nose", "b": "fig.mira.wr_n", "tol": 62, "relation": "feeds"}]
    return W, H, ops


GROUPS = dict(scene=scene, quad_views=quad_views, cats_and_dogs=cats_and_dogs, birds=birds, cold_blooded=cold_blooded, invented=invented, skeleton_overlay=skeleton_overlay, expressions=expressions, stylised=stylised)


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    from core import Doc
    import export as EX
    names = sys.argv[2:] or list(GROUPS)
    for g in names:
        W, H, ops = GROUPS[g]()
        td = tempfile.mkdtemp(dir=out); d = Doc.create(td, W, H, 1, 3)
        for o in ops: d.append(o)
        st = d.state(keep=False); EX.png(st, os.path.join(out, g + ".png"), 1, None, "#e9e1d0"); shutil.rmtree(td, ignore_errors=True)
        with open(os.path.join(out, g + ".ops.json"), "w") as f: json.dump({"canvas": [W, H], "ops": ops}, f, indent=1)
        probs = [(p["code"], p["where"]) for p in st.op_problems]
        print(g, "problems", probs[:6])


if __name__ == "__main__": main()
