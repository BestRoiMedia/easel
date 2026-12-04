# easel/: a painting studio made for an AI (Claude), not for a hand

> **Read `../ART_PROCESS.md` first.** Since 2026-11-09 easel is for objects, weapons, props and retouching, not character art. The character sections below describe code that remains but is no longer the process.

A human painting app (Clip Studio Paint, see `_research/clip_studio/FINDINGS.md`) is built around a hand, a mouse and
eyes on a screen. Claude has none of those, so easel replaces each one:

| a human app has... | easel has... |
|---|---|
| a canvas you scribble on | a **document = deterministic op log** (JSON lines): reproducible, diffable, undo by id, branches for A/B, amend history, cheap resume (snapshot cache) |
| a hand with a stylus | **gestures**: intent (`arc`, `s_curve`, `flick`, `hatch`, `contour_hatch`, `scribble`, `follow`...) -> synthetic pressure / speed / tilt that drive pen's brush effectors |
| rulers | **constraints**: perspective (1-3 VPs, `snap`), symmetry, follow/offset an existing line, `snap_ends` (joins close near-misses; joined ends are inked blunt) |
| bucket fill + "fill leftover" | **flats**: every closed region in one op (gap closing, fill under the lines, speck merge), seeds name the regions, `none` = deliberate hole |
| a shading brush | **shade / rim / highlight / ao** from a light direction (cel, two-tone, soft), per region or per FORM (several regions shaded as one volume) |
| eyes on a screen | **look**: PNG views to Read (full, crop, value, silhouette, flip, squint at game size, line-weight heatmap, palette, focal map, diff, onion, layers, sheet) |
| an art director | **check**: pen lint + fill leftovers + value/focal/silhouette rules + contrast against the room colour (whole and per part) + critique vs a reference / bible |

Everything is Claude drawing: no image generation, no paid calls. easel builds on `pen/` (strokes, brush presets,
shading, textures, lint, critique) and keeps pen's API and selftest intact.

```
PY=<TOOLS_DIR>/.venv/bin/python; E="$PY <TOOLS_DIR>/easel/easel.py"
$E new art/props/lantern --w 240 --h 280 --ppu 2          # -> lantern.easel/ (meta, log.jsonl, refs, cache, previews)
$E op lantern '{"op": "stroke", "layer": "ink", "gesture": {"g": "arc", "c": [120,104], "r": [21,33], "a0": 180, "a1": 360}}'
$E batch lantern ops.jsonl                                 # many ops, one replay ('#' comments allowed)
$E look lantern sheet --bg "#2b2433"                       # Read the PNG it returns
$E check lantern --focal 120,150 --room "#2b2433" --target-px 96
$E export lantern png|svg|psd|strokes|frames|ops --out PATH [--scale 2] [--vector-only] [--onion]
$E undo lantern [OP] | redo lantern OP | branch lantern try_b [--from OP] | checkout lantern main
$E amend lantern OP '{...}' --merge | insert lantern OP more.jsonl | drop lantern OP   # history surgery
$E log lantern | layers lantern | replay lantern [--fresh]                            # replay prints a canvas hash
$E ops | gestures | brushes | doctor | selftest
```
One JSON object per command: `result` PASS/WARN/FAIL, `problems[{code, where, detail, fix, severity, at?}]`,
`next_actions` (a `look ... crop` around each located problem), `preview_png` on every op. Exit 0 PASS/WARN, 1 FAIL,
2 bad input. A bad op is never written to the log.

## The document
`NAME.easel/log.jsonl` holds every op of every branch as a tree (`id`, `parent`, `op`). Undo appends `{"op": "undo"}`
(history is never rewritten); `amend`/`insert`/`drop` re-apply all later ops on top and keep the old tip as branch
`main@<op>`. Ops refer to layers, items and regions **by name**, which is what makes amending an early op (e.g. line
art before `flats`) re-run the whole pipeline. Randomness is keyed by op content, item ids and the doc seed (never
Python's hash), so a fresh replay in another process gives the same canvas hash. Snapshots are keyed by the engine
source hash too, so a code change never serves a stale canvas. `export ops` squashes the effective history to a
replayable file (the demo rebuilds byte-identically from `examples/lantern/lantern.ops.jsonl`).

## Layers
`raster` (premultiplied float buffer), `vector` (pen items: strokes/shapes, editable by id), `fill` (flats regions =
vector polygons), `shading` (clipped to the fill layer), `guide` and `reference` (never exported), `group`. Blend modes
normal, multiply, screen, overlay, add, soft_light, darken, lighten, color, erase; opacity; masks; clipping to the layer
below (CSP semantics); lock alpha (raster). Timeline cels are layers with a `frame`.

## Drawing ops (full list: `easel.py ops`)
- `stroke` with a GESTURE (`easel.py gestures`): pressure profiles `ease|flick|press|even|swell|fade`, speed profiles
  `natural|flick|even` (points are spaced by time, so fast = sparse = thinner via pen's velocity effector), tremor,
  stabilize. Brushes: pen legacy (`ink marker dry pencil`) or any pen preset (`g_pen charcoal watercolor ...`).
  Closed loops are drawn past their start; joined ends are blunt.
- `shape` = a full pen part (fill, shade, hatch, texture, line, `clip` to a region). `edit {target, set}` regenerates
  any stroke/shape/glow/outline by id; `transform`, `stabilize`, `cleanup` (pen vector cleanup), `move_items`.
- `paint` on raster layers: `round soft oil watercolor dry smudge eraser pencil chalk` (pen's effector model, paper grain
  that modulates or, for dry media, breaks the stroke, oil colour pick-up, smudge, watercolour pooled edge + granulation).
- Colour: `flats`, `recolor`, `outline` (heavy silhouette line from the flats, heavier on the shadow side), `shade`,
  `rim`, `highlight`, `ao`, `glow` (eased rings, clip to a region), `gradient_map`, `texture` (paper/canvas/rough/fibre
  raster, or pen wood/stone/speckle/cloth), `palette_snap`. Palette edits propagate to every painted piece.
- `doll`: a 2D/2.5D pose doll with keylib joint names (pelvis, neck, head_c, crown, sh_n/el_n/wr_n/hd_n, *_f,
  hip/kn/an/toe), posed by local joint angles (bones never stretch), mirror, front/side; its joints become anchors
  (`"@doll.NAME.wr_n"`) that strokes can use as points.
- `timeline` (+ xsheet.py sheet), `frame`, `cel {from, to, frame, transform, edits}`.

## Clip Studio behaviour (from `_research/clip_studio/MANUAL_SPEC.md`, P1; our own code)
| CSP behaviour | easel / pen |
|---|---|
| Dynamics minimum is a floor | pen `effector`: `min + (1-min) x curve` (curve shape survives) |
| Starting & ending: per-target minimums, Fade, by speed | `taper.min`, `taper.unit: "fade"`, `taper.by_speed` (easel passes gesture speed) |
| Correction > Taper (follow-through) | stroke `follow_through: {"length"}` (only when pressure falls at release) |
| Post correction + Sharp angles | stroke `post_correct: {"amount", "sharp"}`; Taubin stabiliser (no shrinking); `smooth:false` corners survive sampling |
| Vector magnet / Connect (merge) | stroke `magnet: N` (an existing END wins); op `connect {"merge": true}` |
| Erase up to intersection | op `trim {"overshoot": k}` / `trim {"at": P}` |
| Control-point width/opacity, Pinch, Adjust line width | ops `fade`, `pinch {"grab", "to", "fix"}`, `rewidth {"mode": "scale"|"add", "span"}` / `{"profile"}` |
| Fill: close gap, fill narrow areas, to darkest pixel, enclose and fill, fill up to vector path, exclude draft layers | `flats {"close_gap", "fill_narrow", "grow": "darkest", "enclose", "boundary": "centreline"}`; layer `draft: true` |
| Do not cross lines of reference layer | stroke / paint `anti_overflow: "flats"` (paints only the region under its centreline) |
| Texture: per stroke vs Apply by each plot, Height/Outline mode, Emphasize density | pen `texture.space: paper|stamp|stroke`, `mode: "edge"`, `stress`; easel raster `per_stamp`, `mode: "edge"` |
| Shading Assist: 4 cel levels, ball vs directional light, refer to lines, presets | `shade {"levels": [..4], "light": {"type": "point", "pos"}, "respect_lines", "preset"}` |
| Blending mode Background (P2) | layer `blend: "behind"` |

## check codes
From pen: COMPAT, PALETTE_OFF, LINE_NO_HIERARCHY, LINE_WEAK_HIERARCHY, LINE_UNIFORM, NEAR_MISS, TANGENT (+ critique
with `--ref`). easel: FILL_LEFTOVER (unfilled regions, uncovered specks), SEED_OUTSIDE (with the close_gap that would
close it and where the leak is), LINE_GAP (WARN), VALUE_FLAT / VALUE_NARROW / VALUE_GROUPING, FOCAL_MISPLACED (with
`--focal`), FOCAL_COMPETE, SILHOUETTE_READ (IoU after a round trip through `--target-px`), SILHOUETTE_CONTRAST (whole
edge vs `--room`), SILHOUETTE_LOCAL (the parts of the edge whose fill does not separate from the room), BIBLE_PALETTE.
Passing `check` is necessary, not sufficient: always Read `look sheet` (and crops) before anyone sees the art.

## Export
`png` at any scale (vector layers re-rendered, not upscaled); `svg` layered (Inkscape layers, blend as CSS) or
`--vector-only` (pen/Illustrator/onion-clean: clipping baked into geometry, linted by pen); `psd` (own writer: layers,
blend modes, opacity, clipping; read back with psd-tools); `strokes` (toonz-compatible `{"canvas", "strokes": [{"ctrl":
[[x, y, width]...]}]}`); `frames` (timeline -> NNN.svg/png + xsheet.json; `--onion` runs `anim/onion.py` and returns its
verdict); `ops` (squashed history).

## MCP server (not registered; Mitch approves registration)
```
<TOOLS_DIR>/anim/mcp/.venv/bin/python <TOOLS_DIR>/easel/mcp_server.py
<TOOLS_DIR>/anim/mcp/.venv/bin/python <TOOLS_DIR>/easel/mcp_smoke.py   # PASS
```
Tools: `easel_new, easel_op, easel_batch, easel_history (log/layers/undo/redo/branch/checkout/replay/drop),
easel_amend, easel_look, easel_check, easel_export, easel_docs, easel_doctor`. Same guardrails as anim-toolkit: every
path (including `path`/`from_bible` inside op JSON) must resolve inside Games, key files are refused anywhere, argument
lists only, no shell. The CLI also refuses key files in ops.

## Demo: `examples/lantern/` (Grimwood oil lantern on a wall shelf, drawn by Claude with easel, 79 ops)
Rebuild: `new X --w 240 --h 280 --ppu 2 --seed 7` then `batch X examples/lantern/lantern.ops.jsonl` (same canvas hash).
Outputs: `lantern@2x.png`, `lantern_vector.svg` (pen lint clean), `lantern_eyes_sheet.png`, `flame_frames/` (4 cels,
xsheet random on threes, **onion PASS**), `lantern_flame.gif`. Final `check`: one WARN (bracket foot tips in the wall
shadow, 4% of the outline); focal peak on the flame; line hierarchy 1.83.

**v2 (review: "the wall shelf reads as a bench with cone legs").** `v1_final_bench.png` -> `lantern@2x.png`. The shelf is
redrawn in 1-point perspective with the eye level at y=150, so the brackets show their side profile; their vertical
arms sit on the wall plane (screws), and the shelf and both brackets cast shadows ON THE WALL. The handle is a cased
wire (`outline`), and the glass has 2-level form shading, a streak and a kick painted with `anti_overflow` so they
cannot leave the glass. What the eyes caught in v2:
1. Convex braces read as hanging fangs (`v2_first_brackets_fangs.png`): L-brackets with a concave brace instead.
2. `check` SILHOUETTE_LOCAL: dark brackets and their 3.7-unit arms vanished in the dark room (the 4.2-unit silhouette
   line swallowed them). Fix: lighter wood, 6-unit arms, flared feet (FAIL 29% -> 22% -> 8% -> WARN 4%).
3. The focal map put the strongest pull on the small glass kick, not the flame: kick quieted, streak strengthened.
4. History surgery did its job: an `amend` of the brackets was REFUSED because a later `recolor arm_r` would have
   broken. Fix order: drop that op, make the arm seeds anonymous, then amend.

**v1** (`process_v1/`, `first_*.png`): profile brackets read as a bench; tapered tips leaked flats (fixed in the engine:
loops overlap their start, joined ends are blunt); knots read as eyes; the iron cap vanished in the room (added
SILHOUETTE_LOCAL); palette edits left stale hexes (palette edits now propagate); handle tangent (rivets).

## Figures, inking and horror (from `_research/How-to-draw-books/NOTES_*.md`; our own code; `easel.py ops` lists all)
- **`figure`**: posable doll with a split torso (chest / abdomen / pelvis with its own tilt + `shoulder_tilt` for
  contrapposto), style proportion tables (real, hero, comic, chibi, mascot: chibi shrinks legs, not torso), two-bone
  **IK** for hands/feet, `foreshorten` per bone, a curved **line of action** (`gesture.pts`) the spine follows.
- **`limb`** (asymmetric two-sided contours: offset muscle peaks, trowel forearm, 3-bump elbow/knee, narrow joints,
  flex bulge), **`torso`** (ribcage + pelvis masses with a waist pinch), **`fist`**, **`foot`**, **`face`** (3D-ish head:
  yaw/pitch, eye line by style, polygonal eyes with a heavy upper lid, lid shadow on the iris, two highlights, nose on
  the shadow side, lower-lip highlight, ears, anchors), **`hair`** (outline first, volume off the skull, tufts that never
  split the mass, lock lines that join the contour, accent strands), **`folds`** (bending fan in bent joints, pulling,
  gathered at a cinch, piled at a hem). Costume = pen shapes intersected with body forms (`ref`).
- **`forms_to_flats`** (visible part of each form -> fill regions; shading uses each FULL form) and **`ink_forms`**
  (contours from the forms: near contour runs on, far contour stops at the T-junction with an occlusion KICK,
  outer weight on the silhouette, heavier away from the light). `rim {"silhouette_only": true}` = a real back light.
- **Effects / horror**: `spot_blacks` (masses on the shadow side, reflected-light gap, detail dropped inside), `ghost`
  (see-through body, broken outline, fading feet, darkened surroundings), `anomaly` (refused unless its anchor is in the
  darkest quartile), `fog` (quantised bands), `vignette`, `speedlines` / `focuslines` / `burst` (bundles + gaps, uneven),
  shade preset `horror_under`, hatch `value` ladder + presets + heavy-end `direction`, `build` gesture, stroke `family`.
- **Checks**: BALANCE, CONTACT, CONTRAPPOSTO, SYMMETRY_STIFF, GESTURE_STRAIGHT, PROPORTION, LIMB_SYMMETRIC, HAIR_FLAT,
  TIP_BLUNT, LINE_FAMILY_MONO, LINE_LIGHT_SIDE, HATCH_SCALE, SPOT_BLACKS (`--mood cute|normal|dramatic|horror`),
  (HORROR_)LIGHT_SOURCE, GHOST_SEE_THROUGH, ANOMALY_COUNT/CONTRAST and, with `--mood horror`, VALUE_KEY, NEGATIVE_SPACE,
  SHADOW_SHAPE, VALUE_FALLOFF. Full-frame scenes skip the sprite-vs-room silhouette checks.
- **Calibrated on our renders, not taken from the books**: SPOT_BLACKS measures black (L*<12) MASSES after removing
  line-width ink (lantern 0%, Kai 5%, ghost 20%; the books' 10-55% print estimates did not transfer); the hatch ladder
  uses a measured stroke coverage of 0.43 (the book spacings rendered at half the asked value); SILHOUETTE_LOCAL counts
  the outline only when the ink itself contrasts with the room; LINE_LIGHT_SIDE >= 1.12; TIP_BLUNT 0.55.
- Demos: `examples/kai/` (Mitch's original fighter: `before_kai_v0.png` -> `kai@2x.png`; generator scripts + ops),
  `examples/ghost/` (ghost in a Grimwood window, candle under-light, spot blacks, one anomaly; `--mood horror` WARN only).

## Weapons, props, costume, anime preset (NOTES_costumes_weapons.md + Mitch's anime direction; our own code)
- **`weapon`**: parts in order on ONE axis (pommel/grip/guard/blade/shaft/cap/head...), a band at every part boundary,
  blade bevel + fuller lines, materials `steel` (two hard bevel planes, continuous edge line, long streaks), `blackened`,
  `brass`, `lacquer`, `wood_haft` (long grain), `leather_wrap` / `cord_wrap` (helix / lattice). `attach` puts the axis
  THROUGH the figure's hands; the hand is drawn in two layers (palm behind the handle, fingers + thumb in front).
  Material shading lives in a CLIP layer on the flats (`{"op":"layer","name":"weapon_detail","clip":true,"above":"flats"}`).
- **Checks**: GRIP_DIAMETER (0.22-0.42 hand lengths, FAIL outside 0.15-0.55), GRIP_LENGTH, GRIP_SEAT, GRIP_THROUGH,
  PROP_READ (IoU >= 0.8 at target px), PROP_MIN_WIDTH (>= 1.5 px, FAIL < 1), EDGE_HIGHLIGHT_READ (>= 1 px, >= 25 L*),
  PROP_MERGE (< 25% of the prop outline within dE 15 of the body colour right next to it), FOLD_WEIGHT, PULL_OVERSHOOT.
- **`folds`**: fold V on the concave side of every joint bent < 160 deg (the heaviest wrinkles) + `{"pull": [A, B],
  "peak"}` lines that stop at the form peak. **`armor_plate`** (lames on arcs, rims, rivets). **`look turnaround`**
  (front / back / side construction re-pose).
- **`{"op": "style", "name": "anime"}`**: thin crisp lines (outer 1.9, inner 1.15), the `anime` proportion table
  (7 heads, long legs) + `anime_heroine` build, anime eyes (tall iris, dark lash mass with an outer flick, iris
  gradient, two highlights, thin lower lash, no crease), thin brows, tiny nose/mouth, V chin; `hair` gains layered
  pointed `bangs`, `spikes`, an `angel_ring` highlight and a crisp bang shadow; `ink_forms {"colors": {"skin": ...}}`
  for warm-brown skin lines. Cel recipe: one hard shadow tone (+ a deep accent on hair), subtle silhouette rim.
- Anime recipes (Kai rounds A/B, `examples/kai/rounds/`): the anime eye is built once in eye-local coords and mirrored
  (matched pair; the far eye narrows only by projection): lash mass thickening to two outer flicks, thin lower lash with
  a gap, upright tall iris (dark lid-shadow top, light lower crescent, coloured ring, pupil), light-locked highlights
  (soft box + dot); anime jaw (soft cheek into a narrow V), tick nose, smirk, far-cheek cel crescent. `hair`: `bangs` and
  `clumps` are `hair_lock`s (two converging curves, sharp tip, `taper`, `bend`, `kink`, `gather` for a tied ponytail,
  `edges` picks which separation line is inked); `angel_ring {"broken": true}` = dashes along the crown + brighter
  core + darker underside; strands take `spill` so flyaways may leave the mass.
- Demos: `examples/kai/kai_before_after.png`, `kai_anime@2x.png`, `kai_anime_face@2x.png` (Kai with her original
  crimson-lacquer bo staff: teal cord grips, brass ferrules); `examples/poker/` (Grimwood fire poker, 64 px sheet).

## Speed fundamentals (NOTES_speed_fundamentals.md P1; `speed.py`, all WARN, calibrated on selftest fixtures)
- **Mass first**: `plan` (three planned values + focal), `mass` (flat light/half/dark polygons on a draft `masses`
  layer, `from: "silhouette"` or a polygon), `thumb` (tiny reference of the current picture). `look masses` shows the
  subject squinted to 3 and 5 value groups with each mass's share.
- **VALUE_MASSES** (replaces VALUE_GROUPING; `--ignore VALUE_GROUPING` still works): too many significant masses for
  the value range ("measles"), < 85% of the subject in big masses, or the largest group outside 40-65% (88% allowed for
  `--mood horror|dramatic`: low key). **VALUE_EXTREMES**: > 3% pure black/white, or lopsided extremes.
- **Edges**: every silhouette/mass boundary at the squint scale is lost/soft/firm/hard. **EDGE_MONO** (> 85% one kind:
  cut-out or feeble), **EDGE_RUN** (one hard edge > 35% of the silhouette), **EDGE_FOCUS** (hardest edges not
  concentrated at `--focal`). The **`edges`** op sets lost/soft/firm/hard spans (or `auto`: thinner in the light,
  firmer at the focal point) on LINE items only; the silhouette line, line ends and fills are never touched.
- **CURVE_CIRCULAR**: a contour span turning > 60 deg at constant radius (compass arc). `arc` takes `bias`/`flat`
  (Speed arc: 0.35 / 0.15; default 0 so old documents replay unchanged); body masses, joint caps, deltoids, bust and
  hair volume are eggs with flats. Tag deliberately geometric items `"geometric": true`.
- **REPEAT** (aliases SHAPE_REPEAT, PATTERN_REPEAT): near-identical shapes, or equal intervals and sizes.
  **SYMMETRY_DEAD**: a figure that mirrors itself (organic subjects only; `--static` for props).
- **`look rhythm`** + **RHYTHM_CONTINUITY** (< 20% of major line ends hand the eye on to another line) and
  **CROSS_HARSH** (major lines crossing at 70-110 deg away from the focal point; names both items). Items tagged
  `"architecture": true` (window bars...) are exempt; `ink_forms` copies the tag from its sources.
- **HIGHLIGHT_EDGE** (a spec highlight on the edge of its form) and **SHADOW_MUD** (the deepest shade tone at the far
  side of the shadow instead of beside the terminator; fix: `shade {"core": true}`).
- **DIVISION_EQUAL** (a main region boundary at 1/2, 1/3 or 1/4 of the subject height) and **BALANCE_WEIGHT**
  (`look weight`: weight off centre/support with no counterweight).
- Run on the demos (before -> after): Kai CURVE_CIRCULAR (torso, joint caps, hair crown) and CROSS_HARSH (a hair
  strand) fixed; the ghost's SHADOW_MUD, DIVISION_EQUAL (sill at 3/4) and mullion CROSS_HARSH fixed; the lantern's
  SHADOW_MUD fixed (`core`). Still WARN: Kai VALUE_MASSES (the diagonal staff cuts every mass) and EDGE_FOCUS (a game
  sprite stays uniformly crisp); lantern VALUE_MASSES / EDGE_FOCUS.

## Construction templates (`construct.py`, `templates/*.json`)
The books' order is enforced: plan/thumb -> **construct** (head + body) -> features on the template anchors -> ink -> colour.
- Templates are data: one JSON per template in `templates/`; every number is `{"value", "spread", "n", "source":
  "measured"|"estimated", "cites"}`. `head.json` / `body.json` are PLACEHOLDERS from our own-words notes
  (NOTES_characters.md, page cites inside) until the measured specs in `_research/How-to-draw-books/TEMPLATES/` land;
  `check --construction` lists every estimated value a drawing relied on (TEMPLATE_ESTIMATED).
- `construct_head {view: front|3q|profile, turn, tilt, roll, style: anime|realistic|chibi, type}`: cranium sphere + jaw,
  centre line following the turn, brow / eye / nose / mouth / hairline lines wrapped on the form, eye boxes (width and
  one-eye spacing rule), cheekbone V, ear band (brow -> nose), neck; anchors `@head.NAME.*`.
- `construct_body {figure, style}`: box man, robot (joint balls), masses (rib/pelvis + cross-section curves that flip at
  the eye level, asymmetric limb masses), landmarks; anchors `@body.NAME.*` (collarbone_l/r, waist_l/r, crotch, knee_l_out...).
- Features ON the template: `face {"on": "@head.NAME"}` (eye recipe fitted to the eye boxes, mouth to the mouth line;
  `offsets` / `geom` for deliberate deviations, `hide` for features under hair), `hair {"on": ...}`, and any point as
  `{"head": NAME, "uv": [x, y]}` on the head surface. The cranium is a sphere, so its outline stays a circle as the head turns.
- `check --construction`: LANDMARK per feature (FAIL > 6% of head height; template-perfect faces measure <= 1.4%,
  chibi 3/4 3.2%), CENTRE_LINE, EYE_LINE, FEATURE_SPACING, PROPORTION (heads, crotch at 0.47H, knee at mid-leg, elbow at
  the waist, equal arms). Landmark comparison uses `_tools/measure`'s `compare` when it exists (fallback reported).
  `check` always warns CONSTRUCTION_MISSING when figure ink exists without construction. `look construction` = the guide
  layers per step over the faded drawing.
- The gate found real faults on the way: the anime arm bones were too long (elbow 28% below the waist; now 1.12/1.0 hu),
  the 3/4 head outline collapsed on the far side (now cranium sphere + turned jaw), and the chibi eyes did not fit the face
  at 3/4 (eye width w/3.7). Kai v2 (`examples/kai/gen_kai3.py`, `rounds/C_*`) is built entirely on the templates.

## Measured templates, ratio systems (golden / silver as OPTIONS) and composition aids
- `templates/head.json` / `body.json` now hold the MEASURED specs from `_research/How-to-draw-books/TEMPLATES/heads.md`
  and `bodies.md` (31 head / 33 body mark files; every value `measured|book|estimated` + n + cites). Styles:
  realistic, anime_heroine (alias anime/simple), exaggerated, anime_hero, chibi, child, elder; skull W/H per style,
  ear band, eye tilt, mouth at 0.22 of nose->chin for heroines. Body: anime_f 7.59 +- 0.54 heads, crotch 0.477 H, knee 0.43
  of crotch->sole. `construct_head {"head_scale": 1.08}` is a documented appeal option (not measured).
- `ratio_system: measured|golden|silver` on construct_head / construct_body. Golden / silver set ONLY skull H/W by default
  (the one division the book data support: realistic H/W 1.597 +- 0.037 ~ phi; anime heroine 1.443 +- 0.064 ~ silver).
  Anything else is opt-in `divisions` (head `eye_line`, `mouth_line`; body `legs`, with `figure {"crotch_frac"}` to build
  it) and `check --construction` WARNs UNSUPPORTED_DIVISION. `measure.py aggregate --vs phi,silver` gives the evidence: of
  ~450 ratio readings over all head/body/hand groups, only realistic skull H/W fits phi (median within 3% and a 95% CI
  half-width under 5%); nothing fits silver at that precision (anime H/W is 2% off but its CI is wider).
- `look composition` (thirds, phi grid, golden spiral in 4 orientations, silver rectangles) and
  `check --composition thirds,phi,spiral,silver` (WARN when the focal point is > 8% of the diagonal from every power point).
  Aids, not rules. Demo: `examples/kai/rounds/R_*`.

## Template families (`construct2.py`; data in `templates/{hand,foot,garments,folds,props,effects,horror,scene}.json`)
Loaded from TEMPLATES/bodies.md and costumes_props_effects_scenes.md; a value is measured when it carries mean/sd/n with
a measured provenance, otherwise book/estimated (and `check --construction` lists it).
- `construct_hand {figure+side | at+angle+L, pose: relaxed|open|flat|point|fist|claw|pinch}`: palm 0.447 L, fingers of
  middle .852/.907/.609 (n=6), phalanx split, knuckle arc, pose curls; anchors `@hand.NAME.tip_index...`; HAND_SIZE, FINGER_ORDER.
  Weapon grip hands use the same widths and draw finger separations + PIP/DIP creases.
- `construct_foot`: heel/ball/toe box, arch, malleoli (inner higher).
- `construct_garment {figure, type: top|coat|skirt|trousers|belt|wrap, ease, length}`: offsets from doll anchors; top
  hem 0.444 H (n=7), skirt hem 0.533 H (n=8), pleats aimed at a VP above the waist, hems on cross-section curves, folds
  from the fold engine; HEM_H.
- `construct_prop {type, at, angle, length | size, variant: historical|fantasy}`: axial types become a `weapon` with the
  measured fractions (sword hilt 0.226 +- 0.044 / fantasy 0.397, guard 0.101 / 0.212, grip 0.142, spear head 0.244);
  lantern / candlestick / book from their ratio sets; PROP_RATIO.
- `construct_effect {type: sparkle|debris|lightning|fire|water|wind|aura}` with long-tailed sizes and irregular gaps
  (EFFECT_STAMP); speedlines / focuslines / burst / fog keep their own ops.
- `construct_horror {type: eye_glow|distort|ghost|anomaly|room}` and `construct_scene {kind: perspective|room|focal|values,
  camera: low|eye|high, points}` (horizon from the camera mood, VPs as a perspective ruler, room back wall + focal feature
  anchors, values plan; CAMERA_HORIZON).
- `measure.py aggregate --measure JSON` takes custom measurement keys (as `ratios --measure`).
- Contact sheet: `examples/templates/contact_sheet.png` (ops in `fam.jsonl`, `scene.jsonl`).

## Full book data and per-segment facing
- `templates/load_data.py` loads `_research/How-to-draw-books/DATA/` (335 heads, 291 bodies, 352 profiled weapons, costumes, Speed, ink) with provenance. Differences the extraction marks as
  measurer spread keep the earlier value with a wider spread (anime eye/W 0.27, eye gap 0.95). The anime mouth is a per-book range (`construct_head {"book": "M2"}` gives 0.22 of nose->chin; A/B default 0.33). Real heads tall is a range (6.5-9).
  Golden/silver skull H/W is now only "weak": the larger sample reads realistic H/W 1.555 (3.9% off phi), anime about 1.35 (4.5% off sqrt2), inside measurer spread.
- `figure {"from_pose": ID}` uses the pose library (123 confident poses; `easel.py poses --kind run`). Dynamic poses are few. Grip hands stay ESTIMATED (grips n=11).
- Fold engine: wedge count by joint angle (1 / 2 / 2-3, max 4), pull lines 13 +- 6 deg off the limb axis ending at the form peak. Garment hems as fractions of height (skirt 0.549, top 0.455; cardigan = cuff, coat = cuff + 0.04 H).
- Recalibrated on the books: EDGE_FOCUS only below 0.5, EDGE_MONO 0.70, VALUE_MASSES subject max 8 / scene by range, frag 0.80 / 0.60, dominance 0.35-0.75, RHYTHM 0.10, DIVISION_EQUAL main divisions only (a half, or two+ near thirds/quarters), BALANCE scenes 0.10 / 0.30 with faces at 300x their area,
  composition 16% (dead centre reported), SPOT_BLACKS without the 12% horror minimum, TIP_BLUNT warns only below 30% tapered, focus lines' empty centre 0.27 diagonal (0.15 `mood: horror`), thicker outward x1.3.
- `style: "book"` = the books' ink ratio 1 : 0.73 : 0.44. The default weights are unchanged (old documents replay) and the anime preset stays thin by choice.
- `easel.py drills` = Speed's 37 exercises; 10 can be scored on a document (`--id X --doc D`), the rest are manual step lists.
- **Facing**: `figure {"yaw": {head, chest, pelvis, thigh_n/f, shin_n/f, foot_n/f}}` (0 front, -+90 side, 180 back; unset segments inherit along the twist chain). A front pelvis ends in the groin Y, thighs start at the inguinal crease and never wrap across it; toes and hip/shoulder widths follow yaw. `anatomy` draws front or back cues only where the segment faces that way. `check` FAILs FACING_MISMATCH (over-twist, or front and back cues together: a front face over the undeclared round-egg pelvis) and WARNs SEGMENT_TWIST (chest/pelvis 45 is a book number; other limits are estimated).

- `anatomy` part `centre_seam` draws the crotch fold on a front pelvis. `check --finished IMG` adds a WARN-only hip-arc heuristic for finished renders (`rasterfacing.py`, HIP_ARC_REAR): calibrated on n=4 of our own images (fixtures outside git), so never treat it as a gate; FACING_MISMATCH from the figure spec is the gate.
- Known defect: weapon grip hands. Fingers sit on top of the staff, thumbs are misplaced and the wraps misalign (Mitch, 2026-11-08). Grip data is n=11, marked estimated.

## Honest limits
- Claude still designs the shapes; easel makes intent cheap to state, see and fix. Read every PNG.
- Raster flats on symmetric line art can still differ by a pixel-grid neck (the demo's right bracket arm split off);
  `boundary: "centreline"` avoids it for clean vector line art.
- `soft` shading and paper/oil/watercolour layers are raster; vector-only SVG drops them (reported in `notes`).
- Region polygons come from a raster pass (ppu): keep ppu >= 2 for clean flats.
- onion's Lottie verification needs python-lottie + pycairo; pycairo will not build here without `pkg-config`
  (`brew install pkg-config`, then `uv pip install --python _tools/.venv/bin/python lottie pycairo`). Until then
  onion reports `lottie_verify: error` and still checks the frames.
