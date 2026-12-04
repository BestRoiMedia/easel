# easel drawing workspace roadmap (2026-11-08)

> **Read `../ART_PROCESS.md` first.** Written before Mitch's 2026-11-09 decision that characters come from AI image generation. Its no-generation rule and character goals no longer set direction.

Target: a workspace that helps the artist see, reason, compare and correct, with every mark still an explicit drawing operation. No generative pass. Source: review notes from two AI drawing sessions and Mitch's comparison of Kai, Vesna and Mira.

Order of work, after the portrait recipe:
1. Ownership and dependencies. Every shadow, highlight and garment names its parent form; changing the parent regenerates the dependents.
2. Next-correction report. Top three problems only, each with an annotated crop and evidence, labelled definite geometry error or aesthetic suggestion.
3. Branch sheet. Render several alternatives (head tilt, neckline, lighting) side by side from existing branches.
4. Staged workflow. Thumbnail, gesture, anatomy, clothing, hair, values, colour, finish; each stage gives a preview and lists unresolved construction issues before detail is added.
5. Reference overlays. Compare with an approved reference by alignment, transparency, landmark distance, silhouette and value masses (builds on `measure compare`). A guide only, never traced into the final.
6. Verified example library. Construction, corrections and final kept together, including failures and what fixed them.
7. Semantic edits. Requests like "more volume in this arm, keep shoulder and wrist" become explicit geometry operations with visible constraints. Depends on 1.

## Full drawing-only scope (GPT review, 2026-11-08; condensed)
Definition of done: take a brief, explore compositions, construct, inspect, revise specific features and deliver a beautiful editable result, preserving anatomy, identity, perspective, garment coverage, lighting and the user's corrections. Every finished mark comes from explicit operations. A feature list cannot guarantee artistic judgment, and passing checks never proves beauty.

Subsystems: 1 drawing brief; 2 art direction; 3 composition thumbnails; 4 staged workflow; 5 native Bezier curves and stable booleans; 6 expressive strokes; 7 cleanup and inking; 8 gesture and weight; 9 connected anatomy; 10 chest, torso and garment fit; 11 head construction; 12 expressions and gaze; 13 hands, feet, contact; 14 hair as volume; 15 clothing construction; 16 drapery; 17 character model consistency; 18 animals and creatures; 19 perspective; 20 props and architecture; 21 environments; 22 background painting; 23 natural media; 24 lighting from forms; 25 materials; 26 colour design and management; 27 edge design; 28 masks and fills; 29 semantic ownership; 30 high-level edits; 31 reference comparison; 32 agent inspection views; 33 ranked, bounded checks; 34 alternatives; 35 reviewed recipe library; 36 agent-friendly interface (warn when a safer construction is bypassed); 37 human editing; 38 document integrity and performance; 39 interchange; 40 quality benchmark.

Suggested order, with evidence of readiness:
1. Ownership, shared boundaries, clipping, dependencies: an arm or neckline edit updates contours and shading with no leaks or detached pieces.
2. Connected anatomy, head construction, hands, garment fit: one character convincing in several poses and angles.
3. Staged workflow, inspection crops, ranked diagnostics: important mistakes found before finishing, fewer irrelevant warnings.
4. Reviewed face, hair, body, clothing recipes: appealing across varied inputs, limits documented.
5. Lighting, materials, edges, painting: one construction supports cel and painterly treatments.
6. Environments, composition exploration, full scenes.
7. Performance, interoperability, delivery hardening.

Addition from the main session: start the benchmark (40) early, seeded with mistakes Mitch actually caught: rear hips on a front figure, muddled grips, the torn raised arm, flat helmet hair, oversized body blobs.

## Direction set by Mitch, 2026-11-08: an autonomous drawing instrument
easel is an instrument for an AI artist. Mitch gives a brief and, when he chooses, feedback. The AI handles composition, construction, drawing, painting, inspection, correction and delivery. Every visible mark comes from explicit drawing operations; no image generation. No part of the operating loop requires a person to draw, approve a stage or repair the result. Automated aesthetic evaluation stays uncertain, so the AI must look at the actual result and report limits honestly; no single beauty score.

Additions beyond the scope above: autonomous controller (brief to plan to execution to delivery); machine-readable art direction; correction planner (root cause, smallest fix, transactional apply, recheck, rollback, escalate to reconstruction); operating rules (budgets, diminishing returns, oscillation detection, completion decision); final-art review before delivery; automatic working-file package with every drawing; retained curves and semantic entities in exports.

Priority for this phase:
1. Semantic ownership and dependencies.
2. Reliable body and garment construction.
3. Automatic inspection crops and a correction planner.
4. Strong head, expression and hair recipes across views.
5. A disciplined staged controller.
6. Better material, edge and lighting treatment.
7. Automatic working-file packaging and reproducibility.
