# pen/: Claude draws real vector art with code (AI-facing, zero paid calls)

No image generation. A drawing is code or JSON data; the output is a plain SVG of filled paths (no strokes, clip
paths, masks, gradients, filters or text), so it imports cleanly into Illustrator (looks like expanded art) and parses
in `anim/onion.py` / `anim/vector.py` with no warnings. Clipping (hatch inside a shadow, grain inside a plank) is done
in geometry with shapely. Generalised from Grimwood Manors `tools/draw_hero.py` (bending tube limbs, elbow folds) and
Go Commando `tools/lottie_kit.py` (flat cel bands instead of gradients).

```
PY=../_tools/.venv/bin/python
$PY ../_tools/pen/cli.py draw SCENE.json --out OUT.svg --png OUT.png --scales 2 [--bg paper|none|#hex]   # + lint
$PY ../_tools/pen/cli.py render OUT.svg --out DIR --scales 1,2,4 [--bg paper]      # resvg PNGs at several scales
$PY ../_tools/pen/cli.py check OUT.svg|SCENE.json [--palette SCENE.json] [--ignore NEAR_MISS]
$PY ../_tools/pen/cli.py critique OUT.svg --ref REF.png [--out OVERLAY.png] [--no-align]
$PY ../_tools/pen/cli.py schema | brush-schema | brushes | example | doctor | selftest
$PY ../_tools/pen/cli.py cleanup STROKES.json --ops '[{"op":"dust"},{"op":"simplify"},{"op":"connect","dist":2}]' --out O.json
```
One JSON object on stdout (`result` PASS/WARN/FAIL, `problems[]` with code/where/detail/fix/severity, `next_actions`);
exit 0 PASS/WARN, 1 FAIL, 2 bad input. **Always Read the PNG yourself before anyone else sees a drawing.**

## What it draws
- **Ink strokes**: centreline -> one clean outline polygon (union of hulls of discs along the line: no artefacts at
  sharp turns). Pressure per point, length-tapered ends. Legacy brushes `ink` (pressure + swell), `marker`, `dry`
  (split bristles running dry), `pencil` (seeded jitter, grain); plus parametric **presets** (below).
- **Shapes**: `blob` (organic silhouette through a few control points, seeded wobble), `ellipse`, `rect`, `poly`,
  `tube` (bendable limb through joints with per-joint widths, rounded joints, crease folds inside bends), boolean
  `union/difference/intersection`, `offset`, `ref`; transforms translate/rotate/scale/mirror.
- **Form shading from a light direction**: cel shadow + deep core (crescent = shape minus itself shifted toward the
  light), rim/reflected light, specular spot or lit band, ambient occlusion bands where parts overlap/touch.
  Ramps are derived per colour (shadows cooler/more saturated, lights warmer) or hand-picked.
- **Fills clipped to shapes**: hatching, cross-hatching, stipple (in shadow / deep / all), textures `wood` (grain that
  deflects round knots), `stone` (cracks + pits), `cloth` (folds from tension pins), `speckle`.
- **Palette lock** (only palette colours + their ramps; anything else -> PALETTE_OFF) and **line-weight hierarchy**
  (`weights`: outer > inner > detail > hair; each group's union silhouette is inked last at `outer`, heavier on the
  shadow side, optional lift on the lit side; `line_color` for colour-held interior lines).
- Python API: `import pen; d = pen.Drawing(...); d.part(...); d.stroke(...); d.occlusion(...); d.svg()` (docstring).

## Lint / critique
- `check` (also run by `draw`): COMPAT (Illustrator/onion-hostile markup), PALETTE_OFF, LINE_NO_HIERARCHY (FAIL if
  outer/inner < 1.25, measured on the visible ink layer), LINE_UNIFORM (monoline), NEAR_MISS (a contour/detail line
  ending 0.35-1.6 units short of another line), TANGENT (two separate visible shapes just kissing).
- `critique --ref`: aligns the drawing to the reference silhouette (scale + shift, `--no-align` = same frame),
  silhouette IoU (FAIL < 0.80, WARN < 0.90), PROPORTION per row/column band with the edge moves in drawing units,
  REGION_MASS (3x3), PALETTE_DEVIATION per colour region (Lab dE, FAIL >= 30), line weights vs the reference, plus
  everything `check` reports. Overlay PNG: faded reference + drawing; red = missing, blue = extra, yellow = near-miss.
- `selftest` (49 cases): good drawings pass; planted defects (no hierarchy, off-palette, near-miss, tangent, clip
  path, squash, recolour, bad brush effector, clamp plateau, shrinking Laplacian smoothing, per-stroke grain) must
  FAIL or be fixed by the matching tool (magnet, merge, trim, pinch, width add/scale, per-point opacity, taper
  minimums/fade/speed, follow-through, post-correction corners, canvas/edge/per-stamp grain).

## Examples (`examples/`, drawn by Claude with pen; JSON is the drawing, SVG/PNG are the output)
`lantern` (prop), `stone_platform` (tile), `creature` (character with tube limbs, folds, scarf), `ui_button` (wood
grain, brackets, hand-lettered PLAY), `reference_sheet` (brushes, fills, textures, cel/AO), `brush_presets`.
All pass `check`; all parse in `anim/vector.py` with no warnings; the lantern was round-tripped through
Illustrator 2026 with `adobe/` (import, Offset Path, a real Charcoal brush, export).

## Brush presets (Clip Studio Paint concepts, our own engine)
Concepts from `_research/clip_studio/FINDINGS.md` + `MANUAL_SPEC.md` (CSP's shipped brush settings and manual):
per-parameter **effectors** (base x curve over pressure/tilt/velocity/random, rescaled onto a min floor), speed-scaled **stabilisation**, length-based
**in/out taper** with chosen targets, **flat nib** thickness + rotation, multiple **tip** shapes (sequence/random),
per-stamp **paper texture** with pressure **stress** (vector holes), per-stamp **HSV jitter** (snapped to the locked
palette), **dual tip**, **watercolour pooled edge**, soft edge (hardness), and **vector cleanup** ops (simplify
keeping corners, connect near ends, remove dust strokes, thicken/thin keeping a core line, pinch).
Output stays vector. Built-ins in `brushes/`: charcoal dry_ink flat_marker g_pen jitter_dab pencil watercolor .
Use one in a scene: `{"stroke": {"points": [...], "brush": "g_pen", "weight": null, "pressure": [...], "tilt": [...]}}`
(`weight: null` = the preset's own size; a number overrides it), or `"brush": "path/to/preset.json"` or an inline dict.
Python: `brushes.paint(preset, points, pressure, tilt, seed, color)` -> [(geometry, hex, opacity)].

**Preset schema (stable import target for a csp/ importer of .sut/.bfps brushes):**
```
pen brush preset JSON (version 1). Every numeric parameter may have an EFFECTOR (CSP Dynamics): value = base x
(min + (1 - min) x product of the enabled input curves). `min` is a FLOOR the curve is rescaled onto (the curve keeps
its shape over the whole range); "min_mode": "clamp" restores the old clip-at-min plateau. Curves are [[x, y], ...]
on 0..1 (x = input, y = multiplier), linearly interpolated; an input given as a number instead of a curve means
"linear from that value at x=0 to 1 at x=1" (random: a number r means multiplier uniform in [1-r, 1]).
{
  "pen_brush": 1, "name": "G-pen",
  "mode": "ribbon" | "stamp",              # ribbon = one continuous variable-width outline (a vector analogue of a
                                           # round tip; NOT CSP's "Ribbon", which bends a tip image along the path);
                                           # stamp = tip shapes along the path
  "size": 6.0,                             # nominal width (drawing units)
  "size_effector":    {"min": 0.15, "pressure": [[0,0],[0.5,0.62],[1,1]], "velocity": null, "tilt": null, "random": null},
  "opacity": 1.0, "opacity_effector": {"min": 0.3, "pressure": [[0,0.3],[1,1]]},
  "taper": {"in": 6, "out": 10,            # CSP Starting and ending (start/end taper)
            "unit": "units" | "percent" | "fade",   # fade: targets fall toward their minimum over `out` and HOLD there
            "targets": ["size", "opacity"],
            "min": {"size": 0.05, "opacity": 0.3},  # per-target minimum at the tips (legacy in_min/out_min still work)
            "by_speed": 0.0,               # > 0: faster strokes taper LONGER (slow strokes taper less)
            "shape": "nib" | "linear" | "brush"},
  "follow_through": {"length": 6, "window": 0.25},   # CSP Correction > Taper: when pressure FALLS at release the line
                                           # keeps travelling (curvature continued) and thinning. Not start/end taper.
  "post_correct": {"amount": 0.5, "sharp": 35},      # CSP Post correction: spline refit after the stroke; corners
                                           # turning >= sharp degrees stay exact; arcs keep their size
  "sharp_corners": 35,                     # corners kept fixed by the stabiliser
  "stabilize": {"amount": 0.3, "by_speed": 0.5},     # volume-preserving (Taubin) smoothing; by_speed = more when fast
  "nib": {"thickness": 1.0, "angle": 0, "follow": false},     # flat nib: minor/major axis ratio + angle (deg);
                                                              # follow=true rotates with the stroke direction
  "tips": [{"type": "ellipse"} | {"type": "rect", "round": 0.2} | {"type": "polygon", "points": [[x,y],..]}],
                                                              # polygon tips in a unit box [-0.5..0.5]
  "tip_order": "sequence" | "random",
  "interval": 0.25,                         # stamp spacing as a fraction of size
  "rotation": {"follow": true, "jitter": 0},                  # degrees of random rotation per stamp
  "scatter": 0.0,                           # stamp offset across the stroke, fraction of size
  "texture": {"density": 0.0, "scale": 1.2,
              "stress": 0.6,                # = CSP "Emphasize density" (alias "emphasize"): pressure pushes into grain
              "space": "paper" | "stroke" | "stamp",  # paper (default) = grain fixed on the canvas, shared by every
                                            # stroke; stroke = random per stroke (old); stamp = grain moves with each
                                            # stamp (overlapping stamps fill each other: per-plot build-up)
              "mode": "all" | "edge", "edge_band": units,     # edge (CSP Height/Outline): grain only near the edge
              "angle": 0, "density_effector": {...}, "paper_seed": 7},
  "jitter": {"hue": 0.0, "sat": 0.0, "val": 0.0},             # per-stamp HSV jitter (+/- fraction); palette-locked
                                                              # drawings snap the result to the nearest locked colour
  "dual": {"preset": {...another preset...} | "name", "mode": "intersect" | "subtract" | "union"},
  "watercolor": {"edge": 0.0, "edge_opacity": 0.85, "fill_opacity": 0.45, "edge_tone": 0.82},  # pooled edge
  "hardness": 1.0                           # < 1: adds a translucent halo ring (soft edge) around the stroke
}
Inputs per stroke point: pressure (0..1, default 1), tilt (0..1, default 0.5), velocity (derived from point spacing,
normalised to the stroke), random (seeded per stamp). paint(..., speed=) takes an absolute stroke speed (easel passes
its gesture speed profile) for speed-dependent taper length.
```
Mapping hints for an importer (corrected per `_research/clip_studio/MANUAL_SPEC.md` section 0): CSP `*Effector` blobs
-> `<param>_effector` (curve points as [x, y] with y flipped back to up = more; min% -> `min`, which is a FLOOR the
curve is rescaled onto, not a clamp); `BrushInLength/OutLength` -> `taper.in/out` (Starting and ending);
`BrushInOutTarget` -> `taper.targets` (+ per-target `taper.min`); `BrushInOutBySpeed` -> `taper.by_speed`; the
Correction-category "Taper" is a FOLLOW-THROUGH after release -> `follow_through`, not `taper`; `BrushRevision*` (Post
correction) -> `post_correct`; `BrushSharpenCorner` -> `sharp_corners`; `BrushThickness` + `BrushRotation` -> `nib`;
`BrushPatternImageArray` -> `tips` (vectorise each tip image to a `polygon` in the unit box); `BrushInterval` ->
`interval`; `BrushContinuousPlot` is most likely Continuous spraying (emit while dwelling), NOT ribbon-vs-stamps, so it
has no field yet; `TextureDensity` -> `texture.density`; `TextureStressDensity` = Emphasize density -> `texture.stress`;
`TextureForPlot` (Apply by each plot) -> `texture.space: "stamp"` (off = `"paper"`); `BrushHue/Saturation/ValueChange`
-> `jitter`; `Dual*` -> `dual`; `BrushWaterEdge*` -> `watercolor`; `FlickerReduction(BySpeed)` -> `stabilize`;
`BrushUseVectorMagnet` -> cleanup `connect` / easel `magnet`; `VectorConnect*` (Connect merges lines into ONE line, the
longer line's properties win) -> `{"op": "connect", "merge": true}`; `VectorPinch*` (grab and drag, Fix end) ->
`{"op": "pinch", "grab", "to", "level", "fix"}`; `LineWidth*` -> `{"op": "width", "mode": "scale"|"add"|"constant"}`
(scale keeps tips pointed, add rounds them). Unknown fields are ignored, so keep extra CSP data under `"csp": {...}`.

## Vector line cleanup (`cleanup` ops on centreline strokes `{"points", "widths", "opacity"?}`)
`dust`, `simplify` (keeps corners), `post_correct` (spline refit, sharp corners kept), `connect` (`dist`, `merge`),
`trim` (`overshoot: k` cuts dangling ends back to their last crossing; `at: [x, y]` erases the touched segment up to
the nearest crossings: CSP Erase up to intersection), `width` (`mode`, `amount`, `span: [u0, u1]` with falloff),
`pinch` (`grab`, `to`, `level`, `fix: both|far|none`; legacy `target/strength/radius` still works), `opacity`
(`profile: [[u, o], ...]`: per-control-point opacity, rendered as quantised vector bands by `render_centreline`).
Python: `brushes.magnet(points, other_lines, strength)` snaps a new stroke's ends at draw time (an existing END wins).

## Honest limits
- Scenes are hand-authored coordinates: Claude still has to design the shapes; pen makes them look inked, shaded and
  consistent. Rendered PNG review by eye is mandatory.
- NEAR_MISS/TANGENT are raster/geometry heuristics; deliberately broken lines (pencil, dry brush) need
  `lint_ignore: ["NEAR_MISS"]` in the scene or `--ignore`.
- Grain/texture holes and stamp brushes make bigger SVGs (a preset stroke can be ~20 KB).
