# Rules for every agent building a phase of easel (Mitch's private AI drawing tool)

> **Read `../ART_PROCESS.md` first.** The easel build this brief served is stopped as of 2026-11-09. Do not start a new phase from it.

Scope: `easel/SPEC_AUTONOMOUS.md`. Tracker and plan: `easel/spec_status.json` (read your phase, `architecture_decisions`, `risks`, your sections' bullets and their `research` and `demo_required`). Background: `easel/README.md`, `easel/WORKSPACE_ROADMAP.md`.

- Every visible mark comes from explicit drawing operations. No image generation, no paid calls, no Qwen. Blender via `_tools/refstudio` is allowed as reference only.
- Use the research: `_research/How-to-draw-books/DATA/` (see each folder's SUMMARY), `TEMPLATES/`, `NOTES_*.md`, `_tools/measure`. Cite the source of every number in a comment. Numbers and your own words only; never copy book pages, traced outlines or passages into the repo. Do not invent a number and call it measured; say `estimated`.
- Additive only. New op kinds or optional keys; an absent key means the legacy path. Pixel-changing fixes are gated by `st.engine_level`. `easel/tests/test_golden.py` must stay green, and an accepted change needs a real reason.
- Tests: add `easel/tests/test_<phase>.py` (runs alone, prints one JSON verdict with `result`, `passed`, `total`, `problems`, exit 1 on FAIL). Include planted defects and varied inputs. Run with `<TOOLS_DIR>/.venv/bin/python`. Run the full `easel.py selftest` only at the end of your work, and at most twice, because it is slow.
- Done means demonstrated beyond the demo drawing. When a feature affects pictures, render it and actually Read the image, including close-ups at high zoom; re-render if a read fails, and never claim to have seen something you have not. Small contact strips hide defects. Keep checks honest: they do not prove beauty.
- Any new op or command needs an entry in `schema.EXAMPLES` or `schema.COMMAND_EXAMPLES`, or `tests/test_schema.py` fails. Add yours by appending to those tables only.
- Keep CPU modest: no parallel runs and no GPU.
- Stay inside your phase's files. Other agents run at once, so do not edit files outside your list. If you must, say so in your report rather than doing it.
- Do not commit or push. Do not edit `spec_status.json`. Write `easel/status_updates/phase<N>.json` as `{"updates": [{"section": n, "text": "exact bullet text", "status": "partial|done", "evidence": "..."}]}`. The main session merges and commits.
- Do not write .md files; put README text in your final report.
- Final report, kept tight: files changed, op and check shapes, test totals, golden status, what you looked at and what still looks wrong, what the next phases need.
