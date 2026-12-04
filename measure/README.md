# measure/: a ruler for reference drawings (AI-facing)

Claude reads proportions off how-to-draw book pages and our own easel drawings. Eyeballing them is how drawings drift
off-model, so this tool gives exact numbers instead: pixel grids to read coordinates, straight-line detection,
named landmarks with snapping, tilt-corrected ratios, statistics across many examples, proposals from a pose model,
and landmark error against a template.

**Copyright rule:** only measurements are stored, as JSON numbers plus the source path and sha256. Overlay PNGs show the
source, so they go to scratch (default `$TMPDIR/measure`, or `MEASURE_SCRATCH`). An overlay of a source from outside
`_tools` that is written inside `_tools` is refused (`REPO_COPY`, exit 2). Never copy, trace or commit book illustrations.

House contract: one JSON verdict (`result`, `problems[{code, where, detail, fix, severity}]`, `next_actions`), exit 0
PASS/WARN, 1 FAIL, 2 bad input. Run it on the shared venv.

```
PY=<TOOLS_DIR>/.venv/bin/python; M="$PY <TOOLS_DIR>/measure/measure.py"
$M grid IMG [--page N --dpi 150] [--crop x,y,w,h] [--step 10] [--zoom x,y,w,h[:4]]... --out PNG
$M lines IMG [--crop ...] [--ref-box x,y,w,h|ink] [--min-len 60] [--orient h|v|d|all] [--intersections] [--hough] --out PNG
$M mark IMG --schema head|body|hand|custom --points '{"crown":[x,y],"chin":[x,y,"corner"],...}'|@pts.json \
        [--snap 6 --snap-mode ink|edge|corner|end|line|top|bottom|left|right|none] [--style anime] --out M.json [--overlay PNG]
$M ratios M.json [--ref head_height|body_height|hand_length|custom a,b] [--axis a,b|none] [--measure extra.json]
$M ratios --list head                     # point names + every standard measurement of a schema
$M aggregate M1.json M2.json DIR/ ... --by style [--out DIR] [--template-out T.json]
$M auto IMG [--schema head|body] [--model heuristic|vitpose] [--download] [--crop ...]
$M compare M.json --template T.json [--tol 0.04] [--align robust|similarity|axis]
$M doctor | selftest                      # selftest: 12 synthetic cases, ~4 s, no network
```

## Conventions
- **Coordinates** are always source pixels of the full image (a PDF page is rendered at `--dpi` and those pixels are
  used), with x to the right and y down, even with `--crop`. `grid` prints the exact overlay<->source mapping.
- **`_l` / `_r` mean IMAGE left / right**, not the character's left and right. `compare` notices swapped names.
- **Angles** are in degrees: 0 is horizontal and + rises to the right. Eye tilts are + when the outer corner is up, on both sides.
- **Tilt correction:** every ratio is measured in the schema's axis frame (head: crown->chin; body: crown->ground;
  hand: wrist->middle_tip). `v` values are positions along the axis from its start, `h` values are widths across it.
  All of them are divided by the reference length (default head_height = crown-chin distance). Rotating or scaling a
  drawing does not change any ratio (selftest `tilt_invariance`).
- Point expressions inside measurements: `name`, `mid:a,b`, `avg:a,b,c`, and alternatives `x|y`.

## Commands
- **grid** draws the crop scaled up (nearest-neighbour from 2x, so single pixels stay visible), with minor and major
  grid lines and rulers on all four sides labelled in source pixels. Each `--zoom x,y,w,h:4` writes an extra panel
  (`_zoom1.png`...). Read the PNG and take coordinates straight off the rulers.
- **lines** runs the LSD detector (or `--hough`), then merges collinear pieces. Both edges of an inked stroke become one
  centre line, and dashes or lines broken by crossings are bridged up to `--gap` px. For each line it reports the
  endpoints, length, angle, orientation, `edge_spread_px` (about the stroke width) and positions normalised to
  `--ref-box` (`y_norm` for horizontal lines, `x_norm` for vertical ones). `--intersections` adds the crossing
  points of guide lines.
- **mark** stores named landmarks plus the source path, sha256, size, page and crop, and the style and label in
  `meta`. Snapping refines each point within `--snap` px. The modes are: `ink` (the nearest stroke centre line, from
  the skeleton), `corner` (the sharpest turn or stroke end on the skeleton, sub-pixel), `end` (a skeleton end or
  junction), `edge` (Canny), `line` (the nearest crossing of two detected straight lines), and `top`/`bottom`/
  `left`/`right` (the extreme ink pixel). Pick the mode per point with `[x, y, "corner"]`. If nothing is found, the
  raw mark is kept with `SNAP_NONE`. Raw marks are stored too, and the overlay shows how far each point moved.
- **ratios** computes every schema measurement it has points for and lists the missing ones with the points they
  need. It also prints `normalised_points` in axis/ref units. Add your own measurements with
  `--measure '[{"name":"x","kind":"vd","args":["a","b"]}]'` (kinds: `v x vd h d dm ang ratio`, see `schemas.py`).
- **aggregate** groups files by `meta.<by>` and schema and reports, per measurement, n, mean, median, std, min and max
  (with the file each came from), ci95, cv, a confidence of high/medium/low, and outliers (robust z on MAD > 3.5,
  `OUTLIER` WARN naming the file). It writes a dot-plot PNG per measurement (red = outlier, bar = median). With
  `--template-out` it also writes the mean normalised landmarks as a template for `compare`.
- **auto** gives proposals only, which Claude confirms with `mark`. `heuristic` needs no model: it uses the silhouette
  top for the crown, the bottom of the symmetry axis for the chin, the widest points, and filled pupil masses paired
  across the axis for `eye_l_c`/`eye_r_c`. Its confidence drops when the shape touches the frame or a hair tuft sits
  above the skull. `vitpose` is ViTPose-base (COCO-17, transformers, MPS, about 350 MB in the HF cache, already
  downloaded). It names points in body-schema terms (`sh_l`, `el_r`, `hip_j_l`, `knee_r`...), assigning `_l` by image
  x. Mediapipe and anime-face detectors are not installed: they need heavy dependencies (mmcv).
- **compare** puts both sets in axis/ref units, then fits a robust similarity transform. That fit drops the worst
  point until the rest fit within tolerance, so one bad mark is isolated instead of smeared across all the others.
  Errors are in template ref units (head heights). `LANDMARK_OFF` is a FAIL above `--tol` and a WARN above 0.6x tol.
  Its fix says how many source pixels to move the point and where to. It also hints at swapped `_l`/`_r` names and
  WARNs `MISSING` for template points that have no mark.
- **Python API:** `load_marks`, `compute_ratios`, `compare_marks`, `normalised_points`, and
  `compare(measured, template, scale)`, the hook `easel/construct.py` calls for `check --construction`.

## Schemas (`ratios --list NAME` for every point and measurement)
- `head`: crown, chin, hairline, brows, the 4 eye corners, lid tops and bottoms, pupil centres, nose, mouth corners and
  centre, skull/cheek/jaw widths, ears, neck. Measurements: eye, brow, nose, mouth and ear lines from the crown;
  eye width, gap and spacing; gap in eye widths; eye width / head width; eye and eye-line tilt; nose position between
  brow and chin; mouth position between nose and chin; nose and mouth offset from the axis (turned heads).
- `body`: crown, chin, neck pit, shoulders, chest, waist, navel, hips, hip joints, crotch, elbows, wrists, fingertips,
  knees, ankles, ground. Measurements: heads tall, every landmark line in heads, widths, upper arm, forearm, hand,
  thigh and shin lengths, leg fraction, shoulder/hip ratio.
- `hand`: wrist, the thumb joints, and mcp/pip/tip of each finger. Measurements: palm length and width, every finger
  length, finger/palm ratio, each finger relative to the middle finger, and how far the tips reach.

## Worked example: Kai's anime face (our own easel drawing)
`_tools/easel/examples/kai/kai_anime_face@2x.png` (600x600, a 3/4 view with the head tilted). The overlays are in
scratch. Only these numbers were kept.
```
$M grid easel/examples/kai/kai_anime_face@2x.png --crop 100,80,400,500 --step 10 --out $S/kai_grid.png
#  -> scale 3, minor 10 px, major 50 px; read the corners off the rulers
$M mark easel/examples/kai/kai_anime_face@2x.png --schema head --style anime --snap 6 --snap-mode none \
   --points '{"crown":[255,117,"ink"],"chin":[344,541,"ink"],"eye_l_out":[189,408],"eye_l_in":[238,405],
   "eye_r_in":[311,365],"eye_r_out":[392,375],"brow_l":[211,350],"brow_r":[327,335],"nose":[284,440],
   "mouth_l":[278,479],"mouth_r":[307,471],"mouth_c":[292,476]}' --out $S/kai_marks.json --overlay $S/kai_marks.png
#  Read kai_marks.png: every label sits on its feature (crown snapped 1 px onto the skull line)
$M ratios $S/kai_marks.json
```
| measurement | Kai | easel `FACE_STYLE` / notes |
|---|---|---|
| head_height | 438.9 px, axis tilt -11.6 deg | |
| eye_line | 0.618 hh | anime spec `eye_y` 0.63 |
| brow_line | 0.509 hh | |
| nose_line / mouth_line | 0.734 / 0.818 hh | |
| eye_width (mean) | 0.149 hh (near eye 0.186, far eye 0.112: 3/4 foreshortening 0.60) | |
| eye_gap_in_eye_widths | 1.22 | about one eye apart |
| eye_line_tilt_deg | +3.2 | far eye slightly higher than the axis normal |
| eye tilts (l / r) | +8.1 / -18.6 deg | the axis is not normal to the eye line in 3/4 views: compare each with eye_line_tilt |
| nose_between_brow_chin | 0.457 | 0.5 = halfway |
| nose_offset | -0.085 hh | the nose turns toward image-left |

`auto` (heuristic) on the same file proposes the crown at the top of the hair tuft (confidence 0.66: a silhouette
cannot tell hair from skull) and the chin at the collar where the figure meets the frame (confidence 0.1,
`LOW_CONFIDENCE`). This is the expected failure of a silhouette heuristic: confirm or replace every proposal with `mark`.

## Selftest (planted defects)
Lines at known angles (error 0.003 deg, ends 1.1 px, both stroke edges merged). Analytic head ratios are exact. Rotation
by 17/-8/90 deg plus scaling leaves every ratio unchanged. A procedurally drawn head rotated 17 deg, marked ±3 px off
and snapped, gives ratios within 0.0065 hh and tilts within 0.6 deg. Ink snap lands back on the stroke centre. A good
noisy set PASSes compare. A planted eye_r_out moved by 0.1 hh FAILs, and it is the only point that does. Swapped l/r
names FAIL with a hint. In aggregate, the planted low-eye file is flagged as the OUTLIER and the per-style means come
out right. Grid pixel mapping is exact. REPO_COPY is refused. Heuristic auto finds the crown, chin and eyes within
0.01 hh. Bad input exits 2. A tilted body is 7.000 heads tall.
