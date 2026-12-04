# easel: autonomous drawing instrument specification (Mitch, 2026-11-08, verbatim)

> **Read `../ART_PROCESS.md` first.** Mitch closed this spec's character work on 2026-11-09, and its build-without-stopping order no longer applies. Do not resume it. Kept as a record.

This is the authoritative scope. Progress is tracked per bullet in `spec_status.json`. See also `WORKSPACE_ROADMAP.md`.

**Easel should be an autonomous drawing instrument for an AI artist.** You give me the brief and, when you choose, feedback. I handle composition, construction, drawing, painting, inspection, corrections, and delivery.

Every visible mark comes from explicit drawing operations. The system uses geometry, brush simulation, procedural tools, reference analysis, and my visual reasoning. It does not depend on image generation or a person correcting the artwork.

Below is the complete specification I would want for that application. It includes strengthening existing Easel features as well as adding missing systems.

The quality target is the construction, appeal, expression, atmosphere, and finish associated with exceptional studio artwork. Those qualities must be demonstrated through results; they cannot be guaranteed by a preset or checklist.

**1. An autonomous drawing controller**

This coordinates the entire job.

- Convert the request into an executable drawing plan.
- Identify the subject, action, emotion, setting, and intended treatment.
- Choose suitable construction methods and drawing recipes.
- Establish stages, dependencies, inspection points, and completion criteria.
- Execute the drawing through tools.
- Inspect rendered results after meaningful changes.
- Diagnose problems and choose corrections.
- Preserve successful regions while revising weak ones.
- Track unresolved issues until resolved or explicitly accepted as artistic choices.
- Deliver the working document and finished image automatically.

**2. A persistent artistic brief**

The drawing needs an explicit definition of success.

- Subject descriptions and identifying features.
- Character age, proportions, build, costume, and personality.
- Action, expression, gaze, and story moment.
- Environment, time of day, atmosphere, and weather.
- Camera height, viewpoint, framing, and output dimensions.
- Lighting and color intentions.
- Desired degree of realism, exaggeration, and simplification.
- Required details and prohibited changes.
- Relative importance of competing goals.
- All subsequent user corrections attached to the relevant entities.

The brief should distinguish requirements from choices the AI can explore.

**3. Machine-readable art direction**

“Beautiful anime scene” needs to become concrete decisions.

- Shape language and proportion families.
- Character design rules.
- Eye, mouth, jaw, hand, and hair treatment.
- Line-weight and edge conventions.
- Value grouping and contrast limits.
- Color relationships and saturation hierarchy.
- Material treatments.
- Background simplification and texture density.
- Rules for focal detail and omitted detail.
- Reference examples annotated by the AI with their specific purpose.

Art direction should describe relationships, not just name a studio.

**4. Automatic composition exploration**

The AI should compare actual alternatives before committing.

- Produce several distinct composition thumbnails.
- Vary framing, camera, subject placement, gesture, and depth.
- Preserve mandatory content across alternatives.
- Render silhouettes and three-value studies.
- Inspect negative spaces and overlap clarity.
- Evaluate narrative readability and focal hierarchy.
- Identify awkward crops, tangencies, and competing shapes.
- Compare alternatives at the intended viewing size.
- Select a composition with a recorded rationale.
- Preserve rejected alternatives for inexpensive reconsideration.

**5. A staged execution system**

The controller should work through meaningful drawing stages.

- Composition.
- Gesture.
- Structural construction.
- Rough drawing.
- Design refinement.
- Cleanup.
- Flat color.
- Lighting and materials.
- Atmospheric integration.
- Final polish and export.

Each stage needs a defined output, relevant checks, and a path for returning to earlier decisions. Expensive finishing should wait until the underlying construction is satisfactory.

**6. A semantic scene model**

The program must understand what its marks represent.

- Characters, body parts, garments, hair masses, props, and environmental objects.
- Persistent names and IDs.
- Parent–child relationships.
- Attachment, support, contact, coverage, and overlap relationships.
- Materials and light response.
- Structural landmarks.
- Protected features.
- Surface ownership.
- Visibility and occlusion.
- Links between semantic entities and the strokes or pixels depicting them.

A shadow should know which arm it belongs to. A neckline should know which garment and torso it follows.

**7. Reliable dependencies**

Edits must propagate correctly.

- Moving a body part updates attached clothing and accessories.
- Reshaping a surface updates its shading and texture.
- Changing a hair mass updates its highlights and internal divisions.
- Moving a light updates affected shadows.
- Changing a camera updates construction guides.
- Palette edits propagate through linked colors.
- Stable references survive ordinary shape revisions.
- Dependency cycles and broken references are detected.
- The AI can preview exactly what an edit will affect.
- A failed edit leaves the document intact.

**8. Native curve and shape geometry**

The drawing language must preserve artistic intent.

- Editable cubic and quadratic Bézier curves.
- Original control points retained throughout the workflow.
- Smooth, corner, cusp, and mixed joins.
- Tangent and curvature constraints.
- Shared boundaries and endpoints.
- Open and closed paths.
- Compound paths and holes.
- Robust unions, intersections, differences, and offsets.
- Variable-width ribbons and tubes.
- Simplification that preserves meaningful shape features.
- Accurate bounds, intersections, and nearest-point queries.
- Predictable behavior with small features and self-intersections.

Dense sampled polygons should be an implementation option, not the only surviving source.

**9. Expressive stroke synthesis**

The AI needs a controllable equivalent of a skilled hand.

- Editable centerlines and width profiles.
- Pressure, speed, tilt, rotation, and opacity.
- Broad sweeps, structural marks, tentative sketches, and delicate accents.
- Acceleration and deceleration.
- Controlled overshoot and follow-through.
- Tapered, blunt, broken, and fading ends.
- Local correction without redrawing the entire stroke.
- Stabilization that preserves gesture.
- Purposeful irregularity.
- Deterministic brush behavior.
- Stroke-family controls to prevent mechanical repetition.
- Resolution-independent stroke intent.

**10. Cleanup and inking intelligence**

Cleanup should strengthen the drawing.

- Correspondence between rough marks and finished contours.
- Classification of silhouette, overlap, structural, fold, and decorative lines.
- Line-weight hierarchy by depth, contact, light, and material.
- Selective interior contours.
- Deliberate line omissions and gaps.
- Intersection trimming and intended joins.
- Removal of duplicate or hidden edges.
- Colored outlines.
- Local smoothing and contour correction.
- Preservation of gesture during cleanup.
- Inspection at actual output size.
- Automatic comparison with the rough to detect lost character.

**11. Gesture and posing**

The figure must read before detail is added.

- Primary and secondary lines of action.
- Head, rib cage, pelvis, and shoulder relationships.
- Contrapposto and deliberate asymmetry.
- Weight-bearing limbs and support points.
- Compression, stretch, and balance.
- Clear action silhouettes.
- Foreshortening and depth-aware overlap.
- Seated, reclining, standing, and active poses.
- Interacting figures.
- Contact with furniture, terrain, and props.
- Pose changes that preserve character proportions.

**12. Connected anatomical construction**

Body parts need shared structure.

- Skeletal landmarks and joint limits.
- Rib cage, pelvis, spine, and shoulder girdle.
- Neck-to-head and neck-to-torso attachment.
- Shoulder-to-arm and hip-to-leg continuity.
- Elbow, knee, wrist, and ankle construction.
- Cross-sections explaining orientation and volume.
- Muscle and soft-tissue masses.
- Compression, twist, and foreshortening.
- Independent control of skeletal proportions and surface volume.
- Age, build, and body diversity.
- Deliberate stylization with declared exceptions.
- Local edits that preserve attachment and plausible volume.

**13. Head construction**

A head must remain coherent across views.

- Cranium, jaw, cheeks, muzzle, and facial planes.
- Front, profile, three-quarter, upward, and downward views.
- Features placed on the head surface.
- Perspective-aware spacing and far-side compression.
- Ear placement tied to orientation.
- Neck attachment.
- Character-specific proportion systems.
- Controlled asymmetry.
- Age and facial-structure variation.
- Head rotation that preserves identity.
- Optional geometric or simple 3D guides.
- A final result composed of editable drawing operations.

**14. Expressions and acting**

The AI should draw a character’s intention.

- Coordinated brows, eyelids, cheeks, mouth, and jaw.
- Shared gaze targets.
- Eyeballs rotating inside the sockets.
- Eyelids wrapping around the eyes.
- Smiles affecting cheeks and lower lids.
- Open mouths with coherent interior structure.
- Subtle and exaggerated expression ranges.
- Emotion blends and intensity controls.
- Expression continuity with character identity.
- Checks for contradictory expressions.
- Deliberate expressive asymmetry.
- Automatic expression comparison sheets.

**15. Hands, feet, and contact**

These need dedicated construction and inspection.

- Palm, thumb base, knuckle, and finger-segment construction.
- Finger grouping and simplification.
- Relaxed, open, pointing, clasped, and gripping poses.
- Perspective-aware finger overlap.
- Thumb placement and opposition.
- Grip geometry around objects.
- Front-to-back ordering of hand and object.
- Contact pressure and compression.
- Foot arches, heels, toes, and ankle landmarks.
- Shoes fitted to feet.
- Ground contact.
- Automatic close-up checks for difficult interactions.

**16. Chest and torso construction**

This must address the mistakes in our image directly.

- A sternum and torso centerline that follows the pose.
- Chest forms attached to the rib cage.
- Perspective, gravity, support, and compression.
- Separation of body structure from garment structure.
- Necklines fitted to the actual chest surface.
- Alignment of neckline dips, closures, seams, and ornaments.
- Consistent underarm and shoulder relationships.
- Soft-tissue forms represented without arbitrary circular outlines.
- Support for different builds and clothing structures.
- Detection of disconnected or contradictory construction.

**17. Clothing and tailoring**

Garments should be structured objects.

- Panels, seams, darts, closures, hems, and lining.
- Fit, ease, thickness, stiffness, and stretch.
- Attachment to body landmarks.
- Sleeves, collars, cuffs, waistbands, and layered garments.
- Necklines and armholes that survive pose changes.
- Fabric bridging between forms.
- Tucked, wrapped, tied, folded, and overlapping regions.
- Surface-following embroidery and patterns.
- Separate constructions for loose fabric, fitted fabric, corsetry, and armor.
- Coverage-aware edits.
- Garment changes that update dependent contours and shading.
- Automatic detection of unintended exposed torso.

**18. Fold and drapery construction**

Fold placement needs physical causes.

- Gravity, tension, compression, contact, and support.
- Fold families represented as editable structures.
- Cloth behavior appropriate to material.
- Fold direction tied to the underlying form.
- Large, medium, and small fold hierarchy.
- Simplification appropriate to the style.
- Thickness at hems and folded edges.
- Highlights and shadows attached to folds.
- Checks for unsupported folds and incompatible crossings.
- Local recalculation after pose or garment-fit edits.

**19. Hair construction**

Hair should have organized volume.

- Skull clearance, hairline, parting, roots, and growth direction.
- Overall mass and silhouette before strands.
- Large masses, secondary clumps, and selective accents.
- Locks with controllable thickness, cross-section, bend, curl, and taper.
- Explicit overlap relationships.
- Gravity, wind, and contact.
- Bangs wrapping around the forehead.
- Curls, braids, buns, ponytails, short cuts, and varied textures.
- Surface-following highlights.
- Controlled flyaways.
- Detection of detached ribbons, repeated spikes, and helmet-like masses.
- Hair edits that preserve attachment and character identity.

**20. Character consistency**

A character needs a persistent visual model.

- Approved proportions, landmarks, silhouette, and palette.
- Construction rules across viewing angles.
- Expression ranges.
- Costume and hairstyle variants.
- Distinguishing features.
- Identity checks after edits.
- Deliberate exaggeration bounds.
- A record of corrections that must persist.
- Comparison with the appropriate model version.
- Automatic model-sheet generation for the AI’s own inspection.

**21. Animals and creatures**

The construction system must extend beyond humans.

- Species-specific skeletal and mass structures.
- Quadrupeds, birds, reptiles, fish, insects, and invented creatures.
- Wings, paws, hooves, claws, beaks, muzzles, and tails.
- Fur, feathers, scales, and markings.
- Weight, balance, locomotion implied by a still pose, and contact.
- Species-aware expression.
- Stylization that preserves recognizable structure.
- Coherent combinations for fantasy creatures.
- Interaction with people, props, and environments.
- Dedicated anatomical and silhouette checks.

**22. Perspective and spatial reasoning**

The scene needs a shared spatial foundation.

- One-, two-, and three-point perspective.
- Curvilinear and wide-angle constructions.
- Camera height, direction, and projection controls.
- Boxes, cylinders, ellipses, arches, stairs, and inclined planes.
- Measured divisions and repeated spacing.
- Rotated objects with local perspective.
- Shared ground and support planes.
- Perspective-aware pattern placement.
- Optional simple 3D construction aids.
- Detection of contradictory convergence, scale, and contact.
- Reprojection when the camera changes.

**23. Props, architecture, and mechanical objects**

These need structure as well as appealing contours.

- Furniture, tools, weapons, vehicles, rooms, and buildings.
- Functional joins, hinges, handles, openings, and attachments.
- Material thickness.
- Visible inside surfaces.
- Accurate ellipses and intentional symmetry.
- Controlled wear and imperfection.
- Doors, windows, roofs, stairs, and interior layouts.
- Props fitted to hands and surrounding objects.
- Small-size simplification.
- Reusable components that retain individual editability.

**24. Landscapes and natural environments**

The AI needs more than decorative background stamps.

- Terrain planes, paths, slopes, cliffs, and shorelines.
- Tree branching, roots, and foliage masses.
- Species-informed plant growth.
- Rock planes and fracture structure.
- Water surfaces, waves, banks, and reflections.
- Cloud masses and their lighting.
- Buildings integrated into terrain.
- Foreground framing.
- Distance-dependent simplification.
- Variation that preserves underlying structure.
- Environmental details chosen for the story and composition.

**25. Painting and natural media**

The app should support clean and painterly drawing.

- Pencil, graphite, charcoal, ink, marker, pastel, chalk, gouache, watercolor, and oil.
- Brush-tip shape, spacing, rotation, and bristles.
- Pigment loading, dilution, pickup, and deposition.
- Opaque and translucent layering.
- Wet and dry interactions.
- Watercolor pooling, granulation, and blooms.
- Gouache coverage and opaque corrections.
- Paper and canvas interaction.
- Blending, smudging, lifting, and erasing.
- Deterministic simulation.
- Consistent behavior across resolutions.
- Practical presets with deeper controls available when needed.

**26. Lighting attached to forms**

Lighting should remain coherent across the drawing.

- Directional, point, area, and environmental light guides.
- Multiple lights with explicit roles.
- Form shadows and cast shadows.
- Receiving surfaces for projected shadows.
- Contact shadows and restrained ambient occlusion.
- Environmental bounce and reflected light.
- Skin translucency where appropriate.
- Occlusion-aware rim light.
- Cel, soft, painterly, and mixed treatments.
- Light changes propagated through affected entities.
- Editable artistic overrides.
- Checks for contradictory light cues.

**27. Materials and surfaces**

Material appearance should explain the object.

- Skin, hair, fabric, leather, metal, wood, stone, glass, ceramic, and water.
- Roughness and highlight behavior.
- Surface-oriented highlights.
- Transparency and translucency.
- Reflections constrained by receiving geometry.
- Satin highlights following folds and tension.
- Metal reflections that describe planes.
- Texture scale tied to object size and perspective.
- Style-appropriate simplification.
- Material changes that preserve construction and lighting.

**28. Color design and management**

Color should be both expressive and technically reliable.

- Named, linked palettes.
- Local, shadow, light, and accent color relationships.
- Alternate color studies.
- Warm–cool balance.
- Controlled saturation hierarchy.
- Value grouping independent of hue.
- Separation of surface color and illumination.
- Gradients without manual registration of hundreds of swatches.
- Reliable transparency and light compositing.
- Working and output color profiles.
- Gamut and export checks.
- Palette edits that preserve material distinctions.

**29. Edges and detail hierarchy**

This is essential for escaping the flat-cutout look.

- Hard, firm, soft, broken, and lost edges.
- Independent fill-edge and ink-edge treatment.
- Focal emphasis.
- Contact edges versus turning surfaces.
- Structural edges versus texture edges.
- Selective contour omission.
- Local sharpening and softening.
- Detail budgets by subject and depth.
- Atmospheric edge treatment.
- Checks for uniformly hard contours and competing detail.
- Protection of intentional crispness in clean styles.

**30. Fills, masks, and occlusion**

These should work reliably without repeated manual repair.

- Vector-topology and raster-boundary filling.
- Complete forms separated from their visible regions.
- Stable semantic region IDs.
- Shared boundaries without gaps or double outlines.
- Reference-aware filling.
- Deliberate holes distinguished from leaks.
- Correct antialiased clipping.
- Underpainting beneath linework.
- Nested transparent surfaces.
- Reliable overlap ordering.
- Automatic detection of skin slivers, detached shading, and uncovered pixels.
- Shape repair that preserves the intended silhouette.

**31. Semantic drawing commands**

I need meaningful edits that resolve into explicit operations.

Examples of desired capabilities:

- Thicken an arm while preserving its joints.
- Turn a head while preserving identity.
- Change a gaze target.
- Fit a sleeve to a bent elbow.
- Reshape a neckline while maintaining coverage.
- Rebuild a grip around a handle.
- Simplify foliage into readable masses.
- Change a material.
- Move a light and update shadows.
- Increase depth separation.
- Preserve everything outside a named region.

These commands must report assumptions, affected entities, and remaining ambiguities. They should produce alternatives when several interpretations are reasonable.

**32. Reference understanding**

References should guide construction and evaluation.

- Import images with provenance.
- Assign each reference a role.
- Align, scale, rotate, and compare.
- Extract landmarks, major axes, silhouettes, and value masses.
- Measure relative proportions.
- Analyze perspective.
- Compare palettes and edge treatments.
- Optional contour guides stored separately from final artwork.
- Distinguish intentional differences from errors.
- Support several references with different responsibilities.
- Avoid forcing a drawing toward an unrelated reference merely because it scores better numerically.

**33. Visual inspection built for an AI**

The app should present evidence I can reason about.

- Full-scene previews.
- Automatic face, hand, clothing, contact, and overlap crops.
- Actual-size and thumbnail views.
- Grayscale, silhouette, mirrored, and simplified-value views.
- Construction and cross-section overlays.
- Contour-only, fill-only, and lighting-only views.
- Visible entity IDs on request.
- Before-and-after comparisons.
- Change masks.
- Transparent-edge inspection against several backgrounds.
- Queries identifying which operations produced a suspicious edge or pixel.
- Compact inspection packages instead of unstructured image dumps.

**34. An autonomous critique system**

The controller needs several complementary forms of evaluation.

- Deterministic geometry validation.
- Character-model comparison.
- Perspective and contact checks.
- Garment coverage and clipping checks.
- Lighting and material consistency checks.
- Composition and readability analysis.
- Visual review through the AI’s image-understanding capability.
- Comparison against the brief.
- Comparison against the previous version.
- Ranking by consequence rather than warning count.
- Separation of definite errors from aesthetic suggestions.
- Confidence and supporting evidence for each finding.

A single contrast metric must not decide that a leaf is more important than a face.

**35. A correction planner**

Finding problems is only half the job.

- Identify the underlying cause rather than patching the symptom.
- Choose the smallest sufficient correction.
- Calculate affected dependencies.
- Preserve successful regions.
- Apply the correction transactionally.
- Render the affected crop and the full scene.
- Recheck the original problem.
- Check for newly introduced problems.
- Roll back unsuccessful changes.
- Retain useful alternatives.
- Escalate to reconstruction when local patching stops working.

This is how the AI avoids repeatedly fixing clothing with arbitrary masking polygons.

**36. Alternative search and selection**

The app should support deliberate exploration.

- Branches for framing, pose, expression, lighting, palette, and design.
- Controlled parameter variations.
- Equal-scale comparison sheets.
- One-variable studies when diagnosing a problem.
- Candidate ranking against explicit criteria.
- Visual confirmation before adopting a candidate.
- Preservation of user requirements across branches.
- Recorded selection rationale.
- Cheap rollback.
- Detection when alternatives are effectively identical.

**37. Reviewed recipes and reusable knowledge**

The AI needs a library of successful constructions.

- Heads, expressions, hands, bodies, hair, clothing, props, and environments.
- Complete intermediate stages.
- Multiple views and lighting conditions.
- Known valid parameter ranges.
- Dependencies and assumptions.
- Failure examples paired with corrections.
- Provenance for measurements and references.
- Separation of facts, estimates, and artistic choices.
- Recipe versions and regression examples.
- Promotion of successful constructions only after evaluation.
- Storage of project-specific corrections for future reuse.

This is explicit recipe improvement and memory, not a claim that the model retrains itself after each drawing.

**38. Capability discovery and tool usability**

The AI should not need to guess what Easel can do.

- Searchable capability descriptions.
- Small executable examples.
- Typed schemas.
- Validation before committing.
- Semantic queries for landmarks, bounds, materials, and attachments.
- Dry-run previews.
- Atomic batches.
- Clear error messages tied to entities and parameters.
- Compact tool results.
- Relevant documentation returned with failures.
- Identification of a suitable existing recipe before resorting to raw polygons.
- Reproducible examples for unexpected behavior.

**39. Autonomous operating rules**

The workflow needs disciplined limits.

- Defined compute, time, and iteration budgets.
- Coarse previews early and expensive renders late.
- Prioritization of high-impact corrections.
- Detection of diminishing returns.
- Detection of oscillation between revisions.
- Protection against optimizing one metric while degrading the picture.
- Checkpoints before risky edits.
- Recovery from failed renders or interrupted sessions.
- Continuation from the current document state.
- A completion decision based on the brief, unresolved issues, and visual review.
- Honest reporting of remaining limitations.

Autonomy should mean sustained, directed work—not endless polishing.

**40. Document integrity and performance**

The underlying system must support real drawing workloads.

- Portable documents and relative resource paths.
- Bundled palettes, brushes, references, and recipes.
- Versioned formats and migrations.
- Deterministic operation replay.
- Autosave and crash recovery.
- Recoverable history.
- Incremental rendering.
- Fast local previews.
- Tiled raster storage.
- Efficient vector handling.
- Stale-cache detection.
- Clear missing-resource and unsupported-feature diagnostics.
- Reproducible final rendering.

**41. Delivery and interoperability**

Finished images should always arrive with usable sources.

- Native `.easel` documents.
- Replayable operation exports.
- Original curves and semantic entities.
- Layered raster and vector exports.
- PNG, TIFF, JPEG, SVG, PSD, and PDF where appropriate.
- Documented export limitations.
- Color-profile preservation.
- High-quality antialiasing.
- Transparent-edge verification.
- Appropriate output sizing and print controls.
- A complete portable working-file package.
- Readback verification that exported files match the intended result.

The AI should package these automatically, rather than waiting for you to ask where the working file is.

**42. An automated quality benchmark**

Development needs repeatable evidence of progress.

- Fixed drawing briefs of increasing difficulty.
- Difficult head angles and expressions.
- Hands interacting with objects.
- Full figures with weight and foreshortening.
- Fitted and loose garments.
- Varied hairstyles.
- Animals and creatures.
- Interiors and architecture.
- Landscapes and atmospheric backgrounds.
- Multi-character interaction.
- Clean and painterly treatments.
- Technical validation plus AI visual evaluation.
- Comparison with permitted reference targets.
- Tests outside the examples used to build each recipe.
- Regression cases drawn from actual failures.
- Separate assessments of construction, readability, appeal, and finish.

Automated aesthetic evaluation remains uncertain. The benchmark should expose that uncertainty rather than manufacture a single authoritative “beauty score.”

**43. Self-testing and reliability**

Drawing features need meaningful engineering tests.

- Geometry and topology tests.
- Attachment and dependency tests.
- Pose and parameter-range tests.
- Mask and clipping tests.
- Palette and color-management tests.
- Deterministic replay tests.
- Export and import round-trip checks.
- Rendering comparisons at multiple resolutions.
- Stress tests on large documents.
- Recovery tests after interruption.
- Recipe tests using varied inputs.
- Regression images for defects that have already been fixed.

A feature is ready when it works reliably outside its demonstration drawing.

**44. An explicit final-art review**

Before delivery, the AI should inspect the actual result.

- Does it satisfy the request?
- Does the character read clearly?
- Are the pose and expression convincing?
- Are anatomy and perspective coherent?
- Are clothing fit and coverage correct?
- Are hands and contacts believable?
- Do hair and fabric describe volume?
- Are light, shadow, and materials consistent?
- Does the scene have a clear hierarchy?
- Are unintended gaps, tangencies, or clipping errors visible?
- Does it work at the intended viewing size?
- Do the exports match the working document?
- Have later edits preserved earlier corrections?

Passing software checks is one input to this review. The AI still has to look.

**How the complete autonomous loop should work**

| Stage | AI action | Required evidence |
|---|---|---|
| Understand | Convert the request into a brief and constraints | A coherent internal specification |
| Explore | Draw and compare compositions | Several materially different thumbnails |
| Construct | Establish space, gesture, anatomy, and attachments | Readable structural previews |
| Design | Resolve expression, hair, costume, and environment | Coherent rough drawing |
| Refine | Clean contours and assign regions and materials | Valid, editable construction |
| Paint | Apply color, lighting, texture, and edge treatment | Consistent form and visual hierarchy |
| Inspect | Run checks and examine rendered views | Ranked findings with relevant crops |
| Correct | Repair causes and re-evaluate | Demonstrated improvement without regressions |
| Finish | Inspect at output size and verify exports | Finished image and portable sources |

**The highest-priority work for Easel now**

Given what happened in our drawings, I would implement these first:

1. **Semantic ownership and dependencies**, so anatomy, clothing, shadows, and highlights stay connected.
2. **Reliable body and garment construction**, so edits preserve volume, coverage, and attachment.
3. **Automatic inspection crops and a correction planner**, so I catch the mistakes you caught.
4. **Strong head, expression, and hair recipes**, tested across varied views.
5. **A disciplined staged controller**, so I stop decorating weak construction.
6. **Better material, edge, and lighting treatment**, to move beyond flat polygon illustrations.
7. **Automatic working-file packaging and reproducibility**, so every finished drawing remains useful.

That is the full autonomous drawing scope I would want. It covers the major systems; further work would deepen their quality, reliability, and artistic range. **No part of the operating workflow requires a human to draw, paint over, edit, approve stages, or repair the result.**
