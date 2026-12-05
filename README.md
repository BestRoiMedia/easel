# easel

AI-facing 2D painting, vector drawing, anatomical measurement, and visual critique suite.

Documentation & catalog: https://bestroi.media/open-source/easel

## Included Tools
- `easel/` — Deterministic canvas engine, brush/layer ops, critique, and `easel/mcp_server.py` MCP server
- `pen/` — Code-driven vector SVG drawing, parametric brushes, and lint/critique CLI
- `measure/` — Anatomical landmark measurement, proportion ratios, and grid overlays

## License
MIT License (see `LICENSE`).

## Verified Tool Outputs

All outputs below were generated locally using synthetic/procedural inputs ($0 paid API calls). Browse interactive galleries at [bestroi.media/open-source](https://bestroi.media/open-source).

### `easel` — PASS (export & look) · 960x1120 sRGB PNG + 6-panel inspection sheet rendered from deterministic op log

```sh
python3 easel/easel.py batch ./demo/lantern easel/examples/lantern/lantern.ops.jsonl && python3 easel/easel.py look ./demo/lantern sheet --bg '#231e2c'
```

**Deterministic 2x PNG export (960x1120) with flats, cel shading, rim light, and glow**

![Procedural lantern rendered from deterministic easel op log](docs/showcase/easel/lantern.png)

**easel.py look sheet: value, silhouette, squint, palette, and focal inspection panels**

![Easel 6-panel look inspection sheet](docs/showcase/easel/sheet.png)

<details>
<summary>Actual CLI JSON verdict</summary>

```json
{
  "tool": "easel.export",
  "format": "png",
  "png": "./demo/lantern.png",
  "size": [
    960,
    1120
  ],
  "profile": "sRGB",
  "problems": [],
  "result": "PASS"
}
```

</details>

### `pen` — PASS · 111 vector paths · 0 lint problems · palette locked

```sh
python3 pen/cli.py draw pen/examples/brush_presets.json --out ./demo/brushes.svg --png ./demo/brushes.png --scales 2 --bg paper
```

**Synthetic brush preset sheet rendered via pen/cli.py and resvg (0 lint issues)**

![Pen vector brush presets showcase on paper background](docs/showcase/pen/brushes.png)

<details>
<summary>Actual CLI JSON verdict</summary>

```json
{
  "tool": "pen.draw",
  "svg": "./demo/brushes.svg",
  "bytes": 184394,
  "paths": 111,
  "problems": [],
  "lint": {
    "colours": 4,
    "near_misses": 0,
    "tangents": 0
  },
  "result": "PASS"
}
```

</details>

### `measure` — PASS · head_height 252.0 px · eye_line 0.4286 · mouth_line 0.7977 · tilt -0.45°

```sh
python3 measure/measure.py mark ./demo/study.png --schema head --snap 8 --out ./demo/marks.json --overlay ./demo/overlay.png && python3 measure/measure.py ratios ./demo/marks.json
```

**measure.py grid: labelled source-pixel coordinate grid and rulers**

![Measure pixel coordinate grid and rulers over synthetic head study](docs/showcase/measure/grid.png)

**measure.py lines: merged straight-line detection and intersection markers**

![Measure LSD line detection and intersections over synthetic head study](docs/showcase/measure/lines.png)

**measure.py mark: snapped head-schema landmarks with tilt-corrected axis**

![Measure snapped landmark overlay on synthetic head study](docs/showcase/measure/overlay.png)

<details>
<summary>Actual CLI JSON verdict</summary>

```json
{
  "result": "PASS",
  "problems": [],
  "schema": "head",
  "ref": {
    "name": "head_height",
    "px": 252.0079
  },
  "axis": {
    "points": [
      "crown",
      "chin"
    ],
    "tilt_deg": -0.4547
  },
  "measurements": {
    "eye_line": {
      "value": 0.4286,
      "unit": "head_height"
    },
    "mouth_line": {
      "value": 0.7977,
      "unit": "head_height"
    },
    "eye_centre_spacing": {
      "value": 0.3174,
      "unit": "head_height"
    }
  }
}
```

</details>
