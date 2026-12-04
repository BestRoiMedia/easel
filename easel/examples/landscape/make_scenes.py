#!/usr/bin/env python3
"""Landscape demonstration scenes, built only from the landscape ops. `make_scenes.py OUT_DIR [name ...]` writes NAME.ops.json and full-size and zoomed PNGs.
The .ops.json logs here are the sample documents; they replay anywhere (`easel.py batch DOC NAME.ops.json`). Viewing is the point, not any score."""
import json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); EASEL = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, EASEL)


def forest_path():
    W, H = 1400, 900
    ops = [{"op": "camera3d", "name": "cam", "eye": [0, 1.7, -3], "yaw": 3, "fov": 52, "horizon_frac": .62},
           {"op": "land_env", "camera": "cam", "time": "morning", "season": "summer"},
           {"op": "sky3d", "camera": "cam"},
           {"op": "cloud3d", "camera": "cam", "name": "high", "kind": "cirrus", "alt": 5200, "at": [0, 7000], "size": [3200, 900], "count": 3, "spread": [7000, 6000], "seed": 2},
           {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 7, "base": 0, "eye_clear": 1.65,
            "hills": [{"at": [-26, 60], "h": 9, "r": [24, 60], "rot": 10}, {"at": [32, 70], "h": 7, "r": [20, 70], "rot": -6}, {"at": [10, 140], "h": 14, "r": [90, 40]}, {"at": [-5, 12], "h": .4, "r": [4, 8]}],
            "ridges": [{"line": [[-700, 1000], [-200, 900], [300, 1040], [900, 900]], "h": 110, "r": 220, "rough": .45}],
            "noise": [{"amp": .55, "wl": 13}, {"amp": .16, "wl": 3.6}], "tuft_spacing": 34},
           {"op": "path3d", "camera": "cam", "name": "trail", "points": [[.4, -1], [1.6, 6], [-.8, 15], [2.4, 26], [-1.8, 44], [3.2, 64], [.6, 96], [4, 140]], "w": 2.2},
           {"op": "scatter3d", "camera": "cam", "name": "wood", "kind": "tree", "species": {"pine": 5, "birch": 2, "oak": 2}, "region": [[-60, 16], [60, 16], [80, 220], [-80, 220]], "count": 76, "spacing": 7.5, "h": [11, 20], "avoid": ["trail"], "cluster": .3, "seed": 3},
           {"op": "tree3d", "camera": "cam", "name": "oak1", "species": "oak", "at": [-13, 21], "h": 21, "seed": 5},
           {"op": "tree3d", "camera": "cam", "name": "birch1", "species": "birch", "at": [7.5, 13], "h": 15, "seed": 2},
           {"op": "rock3d", "camera": "cam", "name": "boulder1", "at": [-3.6, 6.5], "size": [2.6, 1.3, 2.0], "seed": 4, "fracture": 2, "moss": .7},
           {"op": "plant3d", "camera": "cam", "name": "ferns1", "species": "fern", "at": [-3.0, 4.2], "h": .8, "count": 6, "spread": 1.6, "seed": 2},
           {"op": "plant3d", "camera": "cam", "name": "ferns2", "species": "fern", "at": [3.6, 3.2], "h": .85, "count": 8, "spread": 1.8, "seed": 5},
           {"op": "plant3d", "camera": "cam", "name": "flowers1", "species": "wildflower", "at": [2.2, 7.5], "h": .5, "count": 7, "spread": 1.2, "seed": 3},
           {"op": "story3d", "camera": "cam", "name": "details", "brief": "a lost traveller on a forest path, pilgrim journey", "path": "trail"},
           {"op": "frame3d", "camera": "cam", "name": "bough", "kind": "bough", "side": "top_right", "reach": .45, "droop": .16, "seed": 4},
           {"op": "frame3d", "camera": "cam", "name": "grass_fg", "kind": "grass", "height": .14, "count": 150, "seed": 2}]
    return W, H, ops


def cliff_shore():
    W, H = 1400, 880
    coast = [[-400, 118], [-190, 94], [-90, 84], [-20, 102], [70, 82], [150, 110], [260, 122], [420, 104]]
    ops = [{"op": "camera3d", "name": "cam", "eye": [-22, 15, -38], "height": 15, "yaw": 6, "pitch": 2, "fov": 56, "horizon_frac": .58, "horizon_locked": True},
           {"op": "land_env", "camera": "cam", "time": "evening", "season": "summer", "haze_m": 1100, "sun": [-.72, .16, -.4]},
           {"op": "sky3d", "camera": "cam"},
           {"op": "cloud3d", "camera": "cam", "name": "bank", "kind": "cumulus", "alt": 1000, "at": [600, 2800], "size": [1300, 420], "count": 8, "spread": [9000, 5000], "seed": 3},
           {"op": "cloud3d", "camera": "cam", "name": "streaks", "kind": "cirrus", "alt": 4200, "at": [0, 7000], "size": [3200, 700], "count": 4, "spread": [8000, 4000], "seed": 5},
           {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 11, "base": 42, "cliffs": [{"line": coast, "to": -5, "w": 4.5, "side": 1}],
            "hills": [{"at": [-120, 210], "h": 26, "r": [120, 80]}, {"at": [70, 220], "h": 34, "r": [130, 70]}, {"at": [-24, -8], "h": 13, "r": [32, 30], "after": True, "sharp": .8}, {"at": [-70, -6], "h": 8, "r": [28, 30], "after": True}],
            "noise": [{"amp": .6, "wl": 15}, {"amp": .22, "wl": 4}], "water": {"level": 0}, "beach_m": 1.2, "tuft_spacing": 30},
           {"op": "path3d", "camera": "cam", "name": "clifftrail", "points": [[-30, -28], [-38, -12], [-26, 2], [-34, 14], [-20, 24]], "w": 1.4},
           {"op": "cliff3d", "camera": "cam", "name": "cliffs", "index": 0, "strata": 7, "talus": 24, "seed": 4},
           {"op": "rock3d", "camera": "cam", "name": "stack1", "at": [10, 52], "size": [12, 26, 10], "seed": 6, "fracture": 3, "moss": .2, "sink": .1},
           {"op": "rock3d", "camera": "cam", "name": "stack2", "at": [24, 58], "size": [6, 10, 5], "seed": 11, "fracture": 1, "moss": .2},
           {"op": "scatter3d", "camera": "cam", "name": "windbreak", "kind": "tree", "species": {"pine": 4, "oak": 1}, "region": [[-300, 130], [260, 130], [320, 300], [-360, 300]], "count": 34, "spacing": 18, "h": [9, 16], "seed": 4},
           {"op": "tree3d", "camera": "cam", "name": "lonepine", "species": "pine", "at": [-44, 2], "h": 9, "seed": 6},
           {"op": "plant3d", "camera": "cam", "name": "shoreflowers", "species": "wildflower", "at": [-14, -12], "h": .5, "count": 10, "spread": 3, "seed": 8},
           {"op": "water3d", "camera": "cam", "name": "water", "terrain": "land", "level": 0, "chop": .5, "swell": [.12, 1.0], "foam": .8, "seed": 7},
           {"op": "story3d", "camera": "cam", "name": "details", "brief": "the working shore of a fishing cove", "path": "clifftrail", "water": "water"},
           {"op": "frame3d", "camera": "cam", "name": "fg_grass", "kind": "grass", "height": .1, "count": 90, "span": [0, 520], "seed": 3, "edge_bias": .2}]
    return W, H, ops


def village_hills():
    W, H = 1400, 880
    ops = [{"op": "camera3d", "name": "cam", "eye": [-6, 17, -38], "height": 17, "yaw": 8, "pitch": -6, "fov": 50, "horizon_frac": .34, "horizon_locked": True},
           {"op": "land_env", "camera": "cam", "time": "day", "season": "autumn", "place": "small_town"},
           {"op": "sky3d", "camera": "cam"},
           {"op": "cloud3d", "camera": "cam", "name": "cumuli", "kind": "cumulus", "alt": 1500, "at": [0, 4500], "size": [1500, 480], "count": 7, "spread": [12000, 7000], "seed": 2},
           {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 21, "base": 2,
            "hills": [{"at": [-40, 70], "h": 18, "r": [60, 40]}, {"at": [48, 54], "h": 14, "r": [40, 32]}, {"at": [10, 170], "h": 34, "r": [130, 60]}, {"at": [-120, 220], "h": 46, "r": [90, 70]}, {"at": [160, 240], "h": 55, "r": [110, 90]}],
            "ridges": [{"line": [[-900, 1250], [-300, 1050], [300, 1180], [950, 1000]], "h": 150, "r": 260, "rough": .5}],
            "channels": [{"line": [[-4, -40], [6, 18], [-14, 52], [12, 90], [-22, 150], [40, 230]], "w": 18, "depth": 3.6}],
            "patches": [{"poly": [[18, 32], [60, 30], [66, 64], [22, 62]], "material": "field"}, {"poly": [[-92, 40], [-44, 38], [-40, 74], [-90, 78]], "material": "field"}, {"poly": [[-20, 130], [46, 124], [50, 160], [-16, 168]], "material": "field"}],
            "noise": [{"amp": .7, "wl": 17}, {"amp": .22, "wl": 5}], "water": {"level": -.2}, "tuft_spacing": 34, "beach_m": .3},
           {"op": "path3d", "camera": "cam", "name": "lane", "points": [[-30, -32], [-22, 0], [-30, 26], [-16, 48], [-4, 76], [8, 100], [-2, 140], [8, 180]], "w": 3.0},
           {"op": "site3d", "camera": "cam", "name": "house_a", "at": [-34, 42], "rot": 24, "w": 9, "d": 6.5, "h": 3.2, "bays": {"n": 3, "door": 1, "upper": 3.5, "shutters": 1}, "roof": {"pitch": 42, "overhang": .35}, "chimney": {"x": 2.2, "z": 2.6}, "steps": {"n": 2}, "wall_material": "plaster"},
           {"op": "site3d", "camera": "cam", "name": "house_b", "at": [-6, 56], "rot": -18, "w": 7, "d": 5.5, "h": 2.8, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 45, "overhang": .3, "material": "shingle"}, "wall_material": "plaster", "chimney": {"x": -1.8, "z": 2}},
           {"op": "site3d", "camera": "cam", "name": "house_c", "at": [28, 78], "rot": 8, "w": 10, "d": 7, "h": 3.5, "bays": {"n": 4, "door": 1}, "roof": {"pitch": 40, "overhang": .4}, "wall_material": "plaster"},
           {"op": "site3d", "camera": "cam", "name": "house_d", "at": [-60, 92], "rot": 38, "w": 8, "d": 6, "h": 3, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 44}, "wall_material": "plaster"},
           {"op": "site3d", "camera": "cam", "name": "house_e", "at": [-3, 128], "rot": -10, "w": 8, "d": 6.5, "h": 3.1, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 44}, "wall_material": "plaster"},
           {"op": "scatter3d", "camera": "cam", "name": "orchard", "kind": "tree", "species": {"oak": 3, "poplar": 1, "birch": 1}, "region": [[-130, -8], [90, -10], [170, 240], [-200, 250]], "count": 42, "spacing": 14, "h": [9, 16], "avoid": ["lane", "house_a", "house_b", "house_c", "house_d", "house_e"], "seed": 6},
           {"op": "tree3d", "camera": "cam", "name": "nearoak", "species": "oak", "at": [18, 6], "h": 15, "seed": 9},
           {"op": "story3d", "camera": "cam", "name": "details", "brief": "the village at harvest in autumn, home and warm", "path": "lane", "site": "house_b"},
           {"op": "water3d", "camera": "cam", "name": "river", "terrain": "land", "level": -.2, "chop": .2, "foam": .15, "swell": [.3, 1.0], "seed": 4}]
    return W, H, ops


def lake_night():
    """the additional check scene: a different camera (rotated 2-point yaw with a wider lens from high above), night, winter"""
    W, H = 1300, 900
    ops = [{"op": "camera3d", "name": "cam", "eye": [30, 22, -70], "height": 22, "yaw": -24, "pitch": -3, "fov": 72, "horizon_frac": .46, "horizon_locked": True},
           {"op": "land_env", "camera": "cam", "time": "night", "season": "winter", "haze_m": 900},
           {"op": "sky3d", "camera": "cam", "seed": 3},
           {"op": "cloud3d", "camera": "cam", "name": "drift", "kind": "stratus", "alt": 2200, "at": [-2000, 6000], "size": [2600, 400], "count": 3, "spread": [7000, 2500], "seed": 5},
           {"op": "terrain3d", "camera": "cam", "name": "land", "seed": 31, "base": 6,
            "hills": [{"at": [-40, 60], "h": -24, "r": [95, 62], "rot": -20}, {"at": [120, 30], "h": 22, "r": [70, 110]}, {"at": [-180, 80], "h": 26, "r": [60, 110]}],
            "ridges": [{"line": [[-1400, 540], [-500, 760], [200, 620], [1100, 720]], "h": 230, "r": 320, "rough": .6, "wl": 320}, {"line": [[-900, 560], [-200, 640], [600, 580]], "h": 70, "r": 130, "rough": .5}],
            "noise": [{"amp": .8, "wl": 20}, {"amp": .3, "wl": 6}], "water": {"level": 0}, "beach_m": .5, "snowline": 3, "tuft_spacing": 44},
           {"op": "scatter3d", "camera": "cam", "name": "pines", "kind": "tree", "species": {"pine": 1}, "region": [[-280, -40], [220, -60], [280, 340], [-360, 380]], "count": 90, "spacing": 12, "h": [10, 22], "seed": 8},
           {"op": "rock3d", "camera": "cam", "name": "shorerock", "at": [-30, 3], "size": [9, 4, 6], "seed": 2, "fracture": 2, "moss": 0},
           {"op": "tree3d", "camera": "cam", "name": "bare1", "species": "oak", "at": [34, 2], "h": 12, "seed": 8},
           {"op": "site3d", "camera": "cam", "name": "cabin", "at": [-6, -36], "rot": -24, "w": 7, "d": 5.5, "h": 2.6, "bays": {"n": 3, "door": 1}, "roof": {"pitch": 45}, "chimney": {"x": 1.8, "z": 2.1}, "wall_material": "wood", "materials": {"wood": "#8a6a48", "shingle": "#6f6a78"}},
           {"op": "story3d", "camera": "cam", "name": "details", "brief": "a warm home to come back to, safe shelter", "site": "cabin"},
           {"op": "water3d", "camera": "cam", "name": "lake", "terrain": "land", "level": 0, "chop": .12, "foam": .1, "swell": [.3, 1.0], "seed": 2}]
    return W, H, ops


SCENES = {"forest_path": forest_path, "cliff_shore": cliff_shore, "village_hills": village_hills, "lake_night": lake_night}


def build(name, outdir, ppu=2.0, zooms=None):
    import core, render as R
    from PIL import Image
    W, H, ops = SCENES[name]()
    json.dump({"canvas": [W, H], "ops": ops}, open(os.path.join(outdir, f"{name}.ops.json"), "w"), indent=1)
    t0 = time.time(); shutil.rmtree(os.path.join(outdir, name + "_doc.easel"), ignore_errors=True); doc = core.Doc.create(os.path.join(outdir, name + "_doc"), W, H, ppu, 7)
    for op in ops: doc.append(op)
    st = doc.state(keep=False); a = R.composite(st, None); im = Image.fromarray((a[..., :3] * 255 + .5).astype("uint8"))
    im.save(os.path.join(outdir, f"{name}.png"))
    print(name, f"{time.time() - t0:.1f}s", "items", sum(len(L.items) for L in st.layers), "problems", len(getattr(st, "problems", [])))
    return st


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for n in (sys.argv[2:] or SCENES): build(n, out)
