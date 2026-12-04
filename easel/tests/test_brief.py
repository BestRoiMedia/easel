#!/usr/bin/env python3
"""Phase 16, brief and art direction documents: fields round-trip and bind to real entities; requirements stay distinct from choices; prohibited edits are refused
with their source named; corrections follow an entity through regeneration; art direction numbers match the research files; direction changes with the brief in
sensible, measurable ways; declared limits change verdicts on real pictures; planted defects are caught; writing these files changes nothing in the document."""
import copy, hashlib, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Cases, EASEL, TOOLS, run_json, scratch  # noqa: E402
import numpy as np  # noqa: E402
import core, render as R  # noqa: E402
import brief as BR, artdirection as AD  # noqa: E402
from core import BadOp, Doc  # noqa: E402

C = Cases("easel.test_brief")
TD = scratch("easel_brief_")
EX = os.path.join(EASEL, "examples", "briefs")
DATA = os.path.join(os.path.dirname(os.path.dirname(TOOLS)), "Games", "_research", "How-to-draw-books", "DATA")
if not os.path.isdir(DATA): DATA = os.path.join(os.path.dirname(TOOLS), "_research", "How-to-draw-books", "DATA")
NAMES = ("kai", "vesna", "window_ghost")
n_docs = [0]


def example(name): return BR.normalize(json.load(open(os.path.join(EX, name + ".brief.json"))))


def mk(ops=(), w=200, h=200):
    n_docs[0] += 1
    d = Doc.create(os.path.join(TD, f"d{n_docs[0]}"), w, h, 2, 3)
    for op in ops: d.append(op)
    return d


def chash(st): return hashlib.sha1(R.composite(st, None).tobytes()).hexdigest()[:16]


def codes(probs): return {p["code"] for p in probs}


def raises(fn, needle=""):
    try: fn()
    except BadOp as e: return needle in str(e) + e.fix, str(e)
    return False, "no error"


def simple(**kw):
    s = {"id": "a", "kind": "character", "name": "A", "age": "adult"}
    s.update(kw)
    return BR.normalize({"easel_brief": 1, "title": "t", "subjects": [s], "treatment": {"idiom": "anime", "realism": 0.3, "exaggeration": 0.3, "simplification": 0.5}, "environment": {"time_of_day": "day"}, "camera": {"shot": "WS"}})


ENT = [{"op": "entity", "id": "kai", "kind": "character"}, {"op": "entity", "id": "kai.hair", "kind": "part", "parent": "kai"}, {"op": "entity", "id": "kai.hand_l", "kind": "part", "parent": "kai"},
       {"op": "entity", "id": "vesna", "kind": "character"}, {"op": "entity", "id": "scarf", "kind": "part", "parent": "vesna"},
       {"op": "layer", "name": "f", "kind": "vector"}, {"op": "shape", "layer": "f", "id": "s1", "shape": {"type": "ellipse", "c": [100, 100], "r": [40, 30]}, "fill": "#884422"}]


def storage():
    d = mk(ENT); st = d.state(keep=False); before = chash(st); log = open(d.p("log.jsonl"), "rb").read()
    k = example("kai"); v = example("vesna")
    two = copy.deepcopy(k); vs = copy.deepcopy(v["subjects"][0]); vs["entity"] = "vesna"; two["subjects"][0]["entity"] = "kai"; two["subjects"].append(vs)
    two["requirements"] = []; two["prohibitions"] = []; two["corrections"] = []
    C.case("two_character_brief_binds_to_real_entities", not [p for p in BR.validate(two, st) if p["code"] == "BRIEF_ENTITY_DANGLING"], BR.validate(two, st))
    saved = BR.save(d, two, author="test", note="first")
    C.case("first_save_is_revision_1", saved["revision"] == 1, saved["revision"])
    loaded = BR.load(d.path)
    C.case("round_trip_identical", loaded == saved, BR.diff(loaded, saved))
    C.case("round_trip_fields_survive", BR.value(loaded, "subjects.vesna.gaze") == BR.value(v, "subjects.vesna.gaze") and BR.value(loaded, "subjects.kai.expression") == "determined" and loaded["subjects"][1]["entity"] == "vesna")
    C.case("brief_lives_beside_the_log", os.path.exists(d.p("brief.json")) and os.path.exists(d.p("brief.history.jsonl")))
    d2 = Doc(d.path); st2 = d2.state(keep=False)
    C.case("brief_files_change_no_pixels", chash(st2) == before, (chash(st2), before))
    C.case("brief_files_leave_the_log_alone", open(d.p("log.jsonl"), "rb").read() == log)
    BR.set_field(loaded, "environment.atmosphere", "still and cold", origin="ai", why="test")
    s2 = BR.save(d, loaded, author="test", note="air", expect=1)
    C.case("save_increments_revision", s2["revision"] == 2, s2["revision"])
    h = BR.history(d)
    C.case("history_lists_each_revision", [x["revision"] for x in h] == [1, 2] and h[1]["author"] == "test" and h[1]["note"] == "air", h)
    C.case("history_names_changed_paths", any(p.startswith("environment.atmosphere") for p in h[1]["changed"]), h[1]["changed"])
    C.case("history_records_op_head", h[0]["doc_head"] == d.head, (h[0]["doc_head"], d.head))
    C.case("old_revision_retrievable", BR.value(BR.revision(d, 1), "environment.atmosphere") == BR.value(two, "environment.atmosphere"))
    ok, why = raises(lambda: BR.save(d, loaded, expect=1), "revision"); C.case("stale_writer_refused", ok, why)
    bad = copy.deepcopy(loaded); bad["camera"]["shot"]["value"] = "SIDEWAYS"
    ok, why = raises(lambda: BR.save(d, bad), "BRIEF_VALUE"); C.case("invalid_brief_refused_on_save", ok, why)
    C.case("rejected_saves_leave_disk_alone", BR.load(d)["revision"] == 2)
    fut = json.load(open(d.p("brief.json"))); fut["easel_brief"] = 99; json.dump(fut, open(d.p("brief.json"), "w"))
    ok, why = raises(lambda: BR.load(d), "reads up to"); C.case("newer_schema_refused", ok, why)
    json.dump(saved, open(d.p("brief.json"), "w"))
    ok, why = raises(lambda: BR.store(os.path.join(TD, "nope")), "not an easel"); C.case("no_document_refused", ok, why)
    C.case("query_doors_answer", BR.query(BR.load(d), "subject", sid="kai")["id"] == "kai" and "requirements" in BR.QUERIES)
    # the planted dangling binding
    gone = copy.deepcopy(two); gone["subjects"][0]["entity"] = "kai_old"
    C.case("planted_dangling_entity_caught", "BRIEF_ENTITY_DANGLING" in codes(BR.validate(gone, st)))


REQUESTS = [
    ("Tomo, a 16-year-old warrior girl with indigo hair and a long ponytail, wearing a teal top, holding a red staff, fierce, looking at the viewer, full body, low angle, anime style, at dusk in a mountain courtyard, windy. Do not change her hair colour.",
     {"subjects.tomo.age": ("teen", "inferred"), "subjects.tomo.age_years": (16, "given"), "subjects.tomo.sex": ("f", "given"), "camera.shot": ("WS", "given"), "camera.angle": ("low", "given"), "environment.time_of_day": ("dusk", "given"), "environment.weather": ("wind", "given"), "environment.place": ("a mountain courtyard", "given"), "treatment.idiom": ("anime", "given")}),
    ("portrait of an old woman in a rainy harbour at night, candlelit, muted colours, 1920x1080, no rain on the lens",
     {"subjects.subject.age": ("elder", "given"), "camera.shot": ("MCU", "given"), "environment.time_of_day": ("night", "given"), "environment.weather": ("rain", "given"), "output.w": (1920, "given"), "lighting.key": ("candle", "given"), "colour.saturation": ("restrained", "inferred")}),
    ("a ghost peering through a window at midnight, eerie, square",
     {"subjects.subject.kind": ("spirit", "given"), "mood": ("fear", "given"), "environment.time_of_day": ("night", "given"), "output.w": (1500, "inferred"), "treatment.idiom": ("horror_ink", "inferred")}),
    ("A very detailed dragon asleep on a hoard, oil painting, golden hour",
     {"subjects.subject.kind": ("creature", "given"), "treatment.idiom": ("painterly", "given"), "environment.time_of_day": ("golden_hour", "given"), "treatment.simplification": (0.0, "given"), "camera.viewpoint": ("three_quarter", "default")}),
    ("a small boy reading under a tree on a snowy afternoon, soft light, side view",
     {"subjects.subject.age": ("child", "given"), "subjects.subject.sex": ("m", "given"), "environment.weather": ("snow", "given"), "camera.viewpoint": ("profile", "given"), "environment.time_of_day": ("afternoon", "given")}),
]


def drafts():
    for i, (text, want) in enumerate(REQUESTS):
        b = BR.draft(text)
        C.case(f"draft_{i}_validates", not [p for p in BR.validate(b) if p["severity"] == "FAIL"], BR.validate(b))
        bad = {k: (BR.value(b, k), (BR.get(b, k) or {}).get("origin"), v) for k, v in want.items() if (BR.value(b, k), (BR.get(b, k) or {}).get("origin")) != v}
        C.case(f"draft_{i}_reads_the_request", not bad, bad)
        C.case(f"draft_{i}_given_is_required_choice_is_free", all(f["binding"] == "required" for f in BR.query(b, "given").values()) and all(f["binding"] == "choice" for p, f in BR.fields(b) if f["origin"] != "given"))
        C.case(f"draft_{i}_lists_open_questions", bool(b["open_questions"]) and all(q["ask"] for q in b["open_questions"]), len(b["open_questions"]))
    b = BR.draft(REQUESTS[0][0])
    C.case("draft_keeps_evidence_words", BR.get(b, "camera.shot")["evidence"] == "full body", BR.get(b, "camera.shot"))
    C.case("draft_gaze_is_not_a_place", BR.value(b, "environment.place") != "the viewer")
    C.case("draft_prohibition_found", any("hair colour" in p["text"] for p in b["prohibitions"]), b["prohibitions"])
    C.case("draft_requirements_found", {"indigo hair", "red staff"} <= {r["text"] for r in b["requirements"]}, b["requirements"])
    negated = BR.draft("a knight on a hill at noon, no rain, without a helmet")
    C.case("draft_negation_not_taken_as_weather", BR.value(negated, "environment.weather") != "rain", BR.value(negated, "environment.weather"))
    C.case("draft_negation_becomes_prohibition", any("helmet" in p["text"] for p in negated["prohibitions"]) and any("rain" in p["text"] for p in negated["prohibitions"]), negated["prohibitions"])
    named = BR.draft("a quiet forest in the style of Ghibli")
    C.case("draft_flags_a_studio_name_for_translation", any(q.get("name") == "ghibli" for q in named["open_questions"]), named["open_questions"])
    h = BR.draft("a warrior at dawn", environment__weather="fog")
    C.case("draft_caller_hint_is_given", BR.get(h, "environment.weather")["origin"] == "given" and BR.value(h, "environment.weather") == "fog")
    fill = BR.draft("a witch in a tower at night")
    BR.set_field(fill, "story.moment", "she hears the stairs creak", origin="ai", why="calling AI fills the rest")
    C.case("calling_ai_can_fill_and_stays_a_choice", BR.get(fill, "story.moment")["binding"] == "choice" and BR.get(fill, "story.moment")["origin"] == "ai")


def requirements_vs_choices():
    b = example("kai")
    req = BR.query(b, "required_fields"); cho = BR.query(b, "choices")
    C.case("requirements_and_choices_are_disjoint", not (set(req) & set(cho)) and req and cho)
    C.case("shot_is_a_requirement", "camera.shot" in req)
    C.case("time_of_day_is_a_choice", "environment.time_of_day" in cho)
    ok, why = raises(lambda: BR.set_field(b, "camera.shot", "CU", origin="ai"), "requirement"); C.case("ai_cannot_replace_a_requirement", ok, why)
    C.case("ai_can_replace_a_choice", BR.set_field(b, "environment.time_of_day", "golden_hour", origin="ai", why="try warmer")["value"] == "golden_hour")
    C.case("person_can_replace_a_requirement", BR.set_field(b, "camera.shot", "MS", origin="given", evidence="Mitch: tighter")["value"] == "MS")
    BR.require(b, "environment.time_of_day", why="Mitch liked it")
    C.case("promote_choice_to_requirement", BR.get(b, "environment.time_of_day")["binding"] == "required")
    BR.free(b, "camera.height", explore=["eye", "ground"])
    C.case("release_with_alternatives", BR.get(b, "camera.height")["binding"] == "choice" and BR.get(b, "camera.height")["explore"] == ["eye", "ground"])
    ok, why = raises(lambda: BR.set_field(b, "camera.nope", 1), "no brief field"); C.case("unknown_path_refused", ok, why)
    ok, why = raises(lambda: BR.set_field(b, "treatment.realism", 1.4, origin="given"), "between 0 and 1"); C.case("out_of_range_refused", ok, why)


def planted_brief_defects():
    base = example("vesna")
    def planted(name, mut, code):
        b = copy.deepcopy(base); mut(b)
        C.case(f"planted_{name}", code in codes(BR.validate(b)), sorted(codes(BR.validate(b))))
    planted("bad_enum", lambda b: b["environment"]["time_of_day"].update(value="brunch"), "BRIEF_VALUE")
    planted("bad_unit", lambda b: b["treatment"]["realism"].update(value=3), "BRIEF_VALUE")
    planted("typo_key", lambda b: b.update(enviroment={}), "BRIEF_UNKNOWN_KEY")
    planted("subject_typo", lambda b: b["subjects"][0].update(gazee="left"), "BRIEF_UNKNOWN_KEY")
    planted("duplicate_subject", lambda b: b["subjects"].append(copy.deepcopy(b["subjects"][0])), "BRIEF_DUP_ID")
    planted("bare_value", lambda b: b["camera"].update(shot="MCU"), "BRIEF_FIELD")
    planted("origin_junk", lambda b: b["camera"]["shot"].update(origin="vibes"), "BRIEF_ORIGIN")
    planted("binding_junk", lambda b: b["camera"]["shot"].update(binding="maybe"), "BRIEF_BINDING")
    planted("required_empty", lambda b: b["camera"].update(framing=BR.field(None, "given", "required")), "BRIEF_REQUIRED_EMPTY")
    planted("explore_on_requirement", lambda b: b["camera"]["shot"].update(explore=["CU"]), "BRIEF_EXPLORE_REQUIRED")
    planted("negative_goal", lambda b: b["goals"].update(detail=-1), "BRIEF_GOAL")
    planted("unknown_goal", lambda b: b["goals"].update(prettiness=1), "BRIEF_GOAL")
    planted("no_source", lambda b: b["requirements"][0].update(source=""), "BRIEF_RECORD")
    planted("correction_without_entity", lambda b: b["corrections"].append({"id": "x", "text": "t", "source": "s", "status": "active"}), "BRIEF_RECORD")
    planted("central_not_a_subject", lambda b: b["story"]["central_character"].update(value="nobody"), "BRIEF_CENTRAL")
    planted("bad_output", lambda b: b["output"]["w"].update(value=-5), "BRIEF_OUTPUT")
    planted("no_subject", lambda b: b.update(subjects=[]), "BRIEF_NO_SUBJECT")
    planted("contradiction", lambda b: (BR.add_requirement(b, "golden crown on the head", "v"), BR.add_prohibition(b, "golden crown", "v")), "BRIEF_CONTRADICTION")


def prohibitions_and_requirements():
    b = example("kai"); d = mk(ENT); st = d.state(keep=False)
    res = BR.check_change(b, "kai.hair", attrs=["hair.colour"], text="make the hair green")
    C.case("prohibited_edit_refused", not res["allowed"], res)
    C.case("refusal_names_its_source", "Mitch, character bible" in res["detail"] and res["refused_by"][0]["id"].startswith("p"), res["detail"])
    C.case("different_attribute_allowed", BR.check_change(b, "kai.hair", attrs=["hair.length"], text="longer")["allowed"])
    C.case("other_entity_allowed", BR.check_change(b, "vesna", attrs=["hair.colour"], text="darker")["allowed"])
    res = BR.check_change(b, "kai.costume", text="add sleeves to the top")
    C.case("keyword_match_refused", not res["allowed"], res)
    p = BR.add_prohibition(b, "keep the staff pose", "kai", attrs=["pose.staff"], source="review")
    C.case("rule_on_parent_covers_part_by_parent_chain", not BR.check_change(b, "kai.hand_l", attrs=["pose.staff"], entities=st)["allowed"])
    C.case("query_prohibitions_by_entity", any(x["id"] == p["id"] for x in BR.query(b, "prohibitions", entity="kai.hand_l", entities=st)))
    res = BR.check_change(b, "kai.sash", attrs=["sash"], text="remove the sash", kind="remove")
    C.case("removing_required_detail_refused", not res["allowed"] and res["refused_by"][0]["reason"] == "required detail", res)
    miss = BR.missing_requirements(b, ["very long indigo ponytail", "staff held in both hands, teal wraps"])
    C.case("redesign_missing_requirement_detected", [r["text"] for r in miss] == ["red waist sash with a hanging tail"], [r["text"] for r in miss])
    C.case("redesign_keeping_everything_passes", not BR.missing_requirements(b, ["long indigo ponytail", "staff in both hands with teal wraps", "red waist sash, hanging tail"]))
    g = example("window_ghost")
    C.case("global_rule_covers_any_entity", not BR.check_change(g, "candle", text="add blood on the sill")["allowed"])


def corrections():
    b = example("kai"); d = mk(ENT); st = d.state(keep=False)
    C.case("correction_attached_to_entity", [c["id"] for c in BR.corrections_for(b, "kai.hand_l")] == ["c1"], BR.corrections_for(b, "kai.hand_l"))
    all_kai = BR.corrections_for(b, "kai", entities=st)
    C.case("regenerating_a_parent_returns_part_corrections", {c["entity"] for c in all_kai} == {"kai.hand_l", "kai.hair"}, all_kai)
    C.case("corrections_are_oldest_first", [c["id"] for c in all_kai] == ["c1", "c2"])
    n = BR.rebind(b, "kai.hand_l", "kai.hand_l_v2")
    C.case("regeneration_with_new_id_moves_the_correction", n == 1 and [c["id"] for c in BR.corrections_for(b, "kai.hand_l_v2")] == ["c1"] and BR.corrections_for(b, "kai.hand_l_v2")[0]["instruction"]["thumb"] == "wraps_opposite", n)
    c = BR.add_correction(b, "kai.hair", "tie point a little higher", {"tie_point": "crown_high"}, source="Mitch, round 4", supersedes="c2")
    active = BR.corrections_for(b, "kai.hair")
    C.case("supersede_retires_the_old_one", [x["id"] for x in active] == [c["id"]], active)
    C.case("history_keeps_the_superseded_one", any(x["id"] == "c2" and x["status"] == "superseded" for x in BR.corrections_for(b, active=False)))
    d2 = mk([{"op": "entity", "id": "kai", "kind": "character"}]); BR.save(d2, b, author="t")
    C.case("corrections_survive_reload", [x["id"] for x in BR.corrections_for(BR.load(d2), "kai.hair")] == [c["id"]])
    gone = BR.validate(b, d2.state(keep=False))
    C.case("correction_on_missing_entity_flagged", any(p["code"] == "BRIEF_ENTITY_DANGLING" and "corrections" in p["where"] for p in gone), [p["where"] for p in gone])
    ok, why = raises(lambda: BR.add_correction(b, "kai", "x", supersedes="c99"), "does not exist"); C.case("supersede_unknown_refused", ok, why)


def goals_and_output():
    b = example("kai"); w = BR.query(b, "goals")
    C.case("weights_normalise", abs(sum(w.values()) - 1) < 1e-3 and w["readability"] > w["detail"], w)
    r = BR.resolve_goals(b, "detail", "readability"); C.case("conflict_goes_to_the_heavier_goal", r["winner"] == "readability" and r["how"] == "declared weights", r)
    ad = AD.derive(b); C.case("conflict_recorded_in_the_plan", ad["focal"]["goal_resolution"]["winner"] == "readability" and any(x["at"] == "focal.goal_resolution" for x in ad["decisions"]))
    flip = copy.deepcopy(b); flip["goals"] = {"detail": 5, "readability": 1}; flipad = AD.derive(flip)
    C.case("flipping_weights_flips_the_winner", flipad["focal"]["goal_resolution"]["winner"] == "detail")
    C.case("flipping_weights_changes_detail_allocation", flipad["background"]["detail_vs_subject"]["value"] > ad["background"]["detail_vs_subject"]["value"] and flipad["focal"]["detail_budget"]["periphery"] > ad["focal"]["detail_budget"]["periphery"], (flipad["background"]["detail_vs_subject"]["value"], ad["background"]["detail_vs_subject"]["value"]))
    tie = BR.normalize({"easel_brief": 1, "subjects": [{"id": "a"}], "goals": {"detail": 1, "readability": 1}})
    C.case("tie_uses_fixed_order_and_says_so", BR.resolve_goals(tie, "detail", "readability")["winner"] == "readability" and "tie" in BR.resolve_goals(tie, "detail", "readability")["how"])
    o = BR.output_spec(b)
    C.case("output_spec_answers_without_retyping", (o["w"], o["h"], o["target_px"], o["shot"]) == (800, 920, 512, "WS") and o["thumbnail"][1] == 240 and o["formats"] == ["png", "svg"], o)
    v = BR.output_spec(example("vesna")); C.case("output_spec_varies", v["aspect"] == round(800 / 600, 4) and v["thumbnail"][0] == 240, v)


# constants baked into artdirection.py -> the research record they cite
def walk(obj, *path):
    for p in path: obj = obj[p]
    return obj


def research_numbers():
    if not os.path.isdir(DATA):
        C.case("research_folder_present", False, f"{DATA} not found", severity="WARN"); return
    def stats(*p): return walk(json.load(open(os.path.join(DATA, "characters", p[0]))), "stats", *p[1:])
    fam = AD.FAMILIES; pairs = []
    bd = json.load(open(os.path.join(DATA, "characters", "bodies.json")))["stats"]; hd = json.load(open(os.path.join(DATA, "characters", "heads.json")))["stats"]; ey = json.load(open(os.path.join(DATA, "characters", "eyes.json")))["stats"]
    med = lambda t, group, key: t[group][key]["median"]
    pairs += [("realistic heads", fam["realistic"]["heads"]["value"], med(bd, "realistic|m|standing", "heads_tall")), ("realistic shoulder", fam["realistic"]["shoulder"]["value"], med(bd, "realistic|m|standing", "shoulder_width")), ("anime heads", fam["anime_adult"]["heads"]["value"], med(bd, "anime|f|standing", "heads_tall")),
              ("teen heads", fam["anime_teen"]["heads"]["value"], med(bd, "age:teen", "heads_tall")), ("teen shoulder", fam["anime_teen"]["shoulder"]["value"], med(bd, "age:teen", "shoulder_width")), ("child shoulder", fam["child"]["shoulder"]["value"], med(bd, "anime|age:child", "shoulder_width")), ("child leg", fam["child"]["leg_fraction"]["value"], med(bd, "anime|age:child", "leg_fraction")), ("elder shoulder", fam["elder"]["shoulder"]["value"], med(bd, "age:elder", "shoulder_width"))]
    for name, table in (("iris_w", ey),):
        for anchor, group in zip(AD.FEATURE_ANCHORS[name], ("realistic", "anime", "chibi")): pairs.append((f"{name} {group}", anchor[0], med(table, group, "iris_w")))
    keymap = {"eye_aspect": "eye_aspect", "eye_of_head_w": "eye_width_of_head_width", "head_w_over_h": "head_aspect", "jaw_width": "jaw_width", "mouth_width": "mouth_width", "mouth_between_nose_chin": "mouth_between_nose_chin"}
    for name, dk in keymap.items():
        for anchor, group in zip(AD.FEATURE_ANCHORS[name], ("age:adult|view:front", "anime|view:front", "chibi|view:front")): pairs.append((f"{name} {group}", anchor[0], med(hd, group, dk)))
        if name in AD.AGE_ANCHOR["child"]: pairs.append((f"{name} child", AD.AGE_ANCHOR["child"][name][0], med(hd, "age:child|view:front", dk)))
    comics = json.load(open(os.path.join(DATA, "comics", "proportions.json")))["groups"]["f_ideal_front"]
    pairs += [("comic heads", fam["comic_heroic"]["heads"]["value"], comics["heads_tall"]["mean"]), ("comic shoulder", fam["comic_heroic"]["shoulder"]["value"], comics["shoulder_width"]["mean"]), ("comic hip", fam["comic_heroic"]["hip"]["value"], comics["hip_width"]["mean"]), ("comic leg", fam["comic_heroic"]["leg_fraction"]["value"], comics["leg_fraction"]["mean"])]
    lines = json.load(open(os.path.join(DATA, "ink_fx_horror", "lines.json")))["silhouette_side_and_height"]["summary"]
    ad = AD.derive(example("kai"))
    pairs += [("silhouette permille", 2.55, lines["silhouette_mean_permille_H_full_figures"]["mean"]), ("near over far", ad["line"]["near_over_far"]["range"][1], lines["near_over_far"]["value"]), ("shadow over lit", ad["line"]["shadow_side_over_lit"]["value"], lines["shadow_over_lit_when_light_rule_applied"]["mean"])]
    black = json.load(open(os.path.join(DATA, "ink_fx_horror", "blacks.json")))["groups"]
    for key, group in (("normal", "inking_book_figures"), ("effects", "effects_book_comic_panels"), ("horror", "horror_book_panels"), ("ghost", "horror_book_ghost")):
        pairs += [(f"black {key} median", AD.BLACK_LIMITS[key]["value"], black[group]["black_pct"]["median"]), (f"black {key} p90", AD.BLACK_LIMITS[key]["range"][1], black[group]["black_pct"]["p90"])]
    plates = json.load(open(os.path.join(DATA, "speed", "plates_analysis.json")))["aggregates"]["drawing"]
    pairs += [("edge lost", ad["edges"]["mix"]["lost"]["range"][0], plates["edge_lost"]["min"]), ("edge hard ratio", ad["edges"]["hard_near_vs_far"]["value"], plates["edge_hard_near_far_ratio"]["median"]), ("thirds", ad["focal"]["thirds_distance"]["value"], plates["focal_d_thirds_point"]["median"]), ("dominance", ad["value"]["dominant_family_share"]["value"], plates["dominance"]["median"])]
    harm = json.load(open(os.path.join(DATA, "master_color", "harmony.json")))["role_proportions"]
    pairs += [("roles restrained base", AD.ROLES["restrained"][0], harm[0]["base"]), ("roles balanced accent", AD.ROLES["balanced"][2], harm[1]["accent"]), ("roles character accent", AD.ROLES["character_led"][2], harm[2]["accent"])]
    cal = json.load(open(os.path.join(DATA, "color_theory", "calibration.json")))
    pairs += [("main hue share", ad["colour"]["main_hue_share"]["value"], cal["main_hue_share"]["median"]), ("main hue p10", ad["colour"]["main_hue_share"]["range"][0], cal["main_hue_share"]["p10"]), ("loud count p90", 2, cal["loud_count"]["p90"])]
    shots = {x["id"]: x for x in json.load(open(os.path.join(DATA, "camera", "shot_types.json")))["shot_types"]}; angles = {x["id"]: x for x in json.load(open(os.path.join(DATA, "camera", "shot_types.json")))["angles"]}
    pairs += [("WS crown", AD.SHOT_FRAMING["WS"]["crown_y"]["value"], shots["WS"]["canonical_framing_for_shot_spec"]["crown_y"]["value"]), ("MCU eye", AD.SHOT_FRAMING["MCU"]["eye_y"]["value"], shots["MCU"]["canonical_framing_for_shot_spec"]["eye_y"]["value"]), ("horizon low", AD.ANGLE_HORIZON["low"]["value"], round(angles["low"]["horizon_y"]["value"], 3))]
    horror = json.load(open(os.path.join(DATA, "ink_fx_horror", "horror.json")))["manual"]["ghost_proportions_p50"]["glistening_white_ghost"]
    wraith = AD.derive(example("window_ghost"))["subjects"]["ghost"]["eye"]
    pairs += [("ghost eye y", wraith["y_from_top_over_h"]["value"], horror["eye_y_from_top_over_h"]), ("ghost eye gap", wraith["gap_over_w"]["value"], horror["eye_gap_over_w"])]
    off = [(n, a, b) for n, a, b in pairs if abs(float(a) - float(b)) > max(0.006, 0.006 * abs(float(b)))]
    C.case("baked_numbers_match_their_research_files", not off, off)
    C.case("baked_number_count", len(pairs) >= 40, len(pairs))
    p = json.load(open(os.path.join(DATA, "layout", "layout_rules.json")))
    names = {r["id"] for r in p["rules"]}; used = set(AD.derive(example("kai"))["background"]["rules"]) | set(AD.derive(example("kai"))["staging"]["rules"])
    C.case("layout_rule_ids_exist", used <= names, used - names)
    hid = {x["id"] for x in json.load(open(os.path.join(DATA, "master_color", "harmony.json")))["hue_relations"]}; tid = {x["id"] for x in json.load(open(os.path.join(DATA, "master_color", "harmony.json")))["tone_relations"]}
    C.case("colour_relation_ids_exist", all(v[0] in hid and v[1] in tid for v in AD.EMOTION_COLOUR.values()), [v for v in AD.EMOTION_COLOUR.values() if v[0] not in hid or v[1] not in tid])
    pat = set(p["pattern_mood_map"]["value"]); C.case("line_patterns_exist", all(AD._pattern(type("X", (), dict(kind="character", mood=m, energetic=e))())[0] in pat for m in AD.EMOTION_COLOUR for e in (True, False)))
    wp = set(json.load(open(os.path.join(DATA, "master_color", "world_palettes.json")))["catalog"]); C.case("world_palette_ids_exist", set(AD.TIME_WORLD.values()) <= wp, set(AD.TIME_WORLD.values()) - wp)
    every = [x for x in AD._nums(AD.derive(example("kai")))]
    C.case("every_number_carries_a_source", all(n.get("src") and n.get("prov") in AD.PROVENANCE for _, n in every), [w for w, n in every if not n.get("src")][:5])
    C.case("estimates_are_labelled_as_estimates", any(n["prov"] == "estimated" for _, n in every) and any(n["prov"] == "measured" for _, n in every))


def direction_follows_the_brief():
    ads = {n: AD.derive(example(n)) for n in NAMES}
    for n, a in ads.items(): C.case(f"example_{n}_valid", not AD.validate(a), AD.validate(a)); C.case(f"example_brief_{n}_valid", not [p for p in BR.validate(example(n)) if p["severity"] == "FAIL"], BR.validate(example(n)))
    cmp = AD.compare(ads); C.case("examples_differ_on_most_decisions", len(cmp["differs"]) >= 20, f"{len(cmp['differs'])}/{len(cmp['table'])}: same on {set(cmp['table']) - set(cmp['differs'])}")
    k, v, g = ads["kai"], ads["vesna"], ads["window_ghost"]
    C.case("value_key_follows_time_and_mood", (k["value"]["key"], v["value"]["key"], g["value"]["key"]) == ("mid_high", "mid_low", "low"), (k["value"]["key"], v["value"]["key"], g["value"]["key"]))
    C.case("action_gets_angular_shapes_and_zigzag", k["shape_language"]["primary"] == "angular" and k["staging"]["line_pattern"]["pattern"] == "zig_zag")
    C.case("wistful_portrait_gets_long_forms_and_s_curve", v["shape_language"]["primary"] == "elongated" and v["staging"]["line_pattern"]["pattern"] == "s_curve")
    C.case("ghost_is_a_wraith_with_no_figure_rig", g["subjects"]["ghost"]["proportions"]["family"] == "wraith" and AD.figure_spec(g, "ghost") is None)
    C.case("ghost_width_inside_the_measured_trend", 0.19 <= g["subjects"]["ghost"]["proportions"]["max_w_over_h"]["value"] <= 0.33)
    C.case("ghost_gets_a_diffuse_edge_not_a_closed_line", "ectoplasm" in g["materials"]["used"] and "diffuse" in g["materials"]["table"]["ectoplasm"]["edge"] and g["edges"]["mix"]["lost"]["value"] > k["edges"]["mix"]["lost"]["value"])
    C.case("candle_gets_no_face", set(AD.features(g, "candle")) == set())
    C.case("eye_treatment_follows_personality", (k["subjects"]["kai"]["eye"]["type"], v["subjects"]["vesna"]["eye"]["type"]) == ("determined", "mysterious"))
    C.case("hair_recipe_differs_for_action_and_quiet", (k["subjects"]["kai"]["hair"]["highlight_recipe"], v["subjects"]["vesna"]["hair"]["highlight_recipe"]) == ("contrast_hue", "similar_hue"))
    C.case("colour_relations_differ", len({(a["colour"]["hue_relation"], a["colour"]["tone_relation"]) for a in ads.values()}) == 3)
    C.case("night_fog_quiets_the_background", AD.saturation_ceiling(g) < AD.saturation_ceiling(v) < AD.saturation_ceiling(k), [AD.saturation_ceiling(a) for a in ads.values()])
    C.case("horror_ink_runs_heavier_than_anime", AD.weights_op(g)["outer"] > AD.weights_op(v)["outer"])
    C.case("interior_ratio_is_the_books_for_ink_and_the_preset_for_anime", g["line"]["ratio"]["interior"] == 0.73 and k["line"]["ratio"]["interior"] == 0.605)
    C.case("focal_targets_come_from_the_brief", k["focal"]["targets"] == ["kai.eyes", "kai.weapon"] and "ghost.eyes" in g["focal"]["targets"] and "candle.flame" in g["focal"]["targets"], k["focal"]["targets"])
    C.case("palette_seeds_are_real_book_colours", all(c.startswith("#") for s in k["colour"]["palette_seeds"] if "colors" in s for c in s["colors"]) and any(s["kind"] == "emotion" for s in v["colour"]["palette_seeds"]) and any(s["name"] == "night" for s in g["colour"]["palette_seeds"]), k["colour"]["palette_seeds"][:1])
    C.case("every_derived_choice_explains_itself", all(d.get("because") and d.get("src") for a in ads.values() for d in a["decisions"]), "")
    C.case("derive_is_deterministic", json.dumps(AD.derive(example("kai")), sort_keys=True) == json.dumps(AD.derive(example("kai")), sort_keys=True))
    for n in NAMES:
        saved = json.load(open(os.path.join(EX, n + ".artdirection.json")))
        C.case(f"example_{n}_direction_file_is_current", saved == json.loads(json.dumps(AD.derive(example(n)))), "stale: run artdirection.py derive")
    plan = {}
    for t, w in (("night", "clear"), ("afternoon", "clear"), ("afternoon", "snow"), ("afternoon", "fog"), ("dusk", "storm")):
        b = simple(); BR.set_field(b, "environment.time_of_day", t, origin="given"); BR.set_field(b, "environment.weather", w, origin="given"); a = AD.derive(b)
        plan[(t, w)] = (a["value"]["key"], a["value"]["contrast_p5_p95"]["range"], AD.saturation_ceiling(a), a["background"]["detail_vs_subject"]["value"], a["colour"]["palette_seeds"][0]["name"] if a["colour"]["palette_seeds"] else None)
    C.case("time_of_day_changes_the_plan", plan[("night", "clear")][0] == "mid_low" or plan[("night", "clear")][0] == "low", plan)
    C.case("night_darker_than_afternoon", AD.VALUE_KEYS.index(plan[("night", "clear")][0]) < AD.VALUE_KEYS.index(plan[("afternoon", "clear")][0]), plan)
    C.case("snow_lifts_the_key", AD.VALUE_KEYS.index(plan[("afternoon", "snow")][0]) > AD.VALUE_KEYS.index(plan[("afternoon", "clear")][0]), plan)
    C.case("fog_compresses_contrast_and_hides_detail", plan[("afternoon", "fog")][1][1] < plan[("afternoon", "clear")][1][1] and plan[("afternoon", "fog")][3] < plan[("afternoon", "clear")][3], plan)
    C.case("world_palette_follows_time", plan[("night", "clear")][4] == "night" and plan[("afternoon", "clear")][4] == "day" and plan[("dusk", "storm")][4] == "evening", plan)
    moods = {}
    for m in ("joy", "sadness", "fear", "anger"):
        b = simple(); BR.set_field(b, "mood", m, origin="given"); a = AD.derive(b); moods[m] = (a["value"]["key"], a["colour"]["hue_relation"], a["colour"]["saturation"], a["colour"]["loud_voices_max"]["value"])
    C.case("joy_is_brighter_than_sadness", AD.VALUE_KEYS.index(moods["joy"][0]) > AD.VALUE_KEYS.index(moods["sadness"][0]), moods)
    C.case("sadness_is_quieter_than_anger", moods["sadness"][2] == "restrained" and moods["sadness"][3] <= moods["anger"][3], moods)


def proportions_from_the_brief():
    import figure as FG
    def spec_for(**kw):
        b = simple(**kw); a = AD.derive(b); return b, a, a["subjects"]["a"]
    _, _, child = spec_for(age="child"); _, _, elder = spec_for(age="elder"); _, _, teen = spec_for(age="teen"); _, _, adult = spec_for(age="adult")
    C.case("child_and_elder_get_different_families", (child["proportions"]["family"], elder["proportions"]["family"]) == ("child", "elder"))
    C.case("child_is_shorter_in_heads_than_elder", child["proportions"]["heads_tall"]["value"] + 2 < elder["proportions"]["heads_tall"]["value"], (child["proportions"]["heads_tall"]["value"], elder["proportions"]["heads_tall"]["value"]))
    C.case("child_head_is_wider_relative_to_height", child["jaw"]["head_w_over_h"]["value"] > elder["jaw"]["head_w_over_h"]["value"] and child["eye"]["aspect_h_over_w"]["value"] > elder["eye"]["aspect_h_over_w"]["value"], (child["jaw"]["head_w_over_h"]["value"], elder["jaw"]["head_w_over_h"]["value"]))
    C.case("elder_carries_a_posture_rule", "posture" in elder["proportions"] and "posture" not in child["proportions"])
    C.case("teen_head_is_smaller_than_adult_by_the_ladder", teen["proportions"]["head_size_of_adult"]["value"] == 0.857)
    measured = {}
    for label, subj in (("child", child), ("elder", elder), ("teen", teen), ("adult", adult)):
        sp = dict(subj["proportions"]["figure_spec"], height=600.0, root=[300, 330], facing=1)
        F = FG.pose(sp); J = F["joints"]; hu = F["meta"]["hu"]; ys = [p[1] for p in J.values()]
        total = (max(ys) - min(ys)) / hu
        measured[label] = (round(float(total), 2), subj["proportions"]["heads_tall"]["value"], subj["proportions"]["figure_spec"]["build"], round(float(hu), 1))
    C.case("figure_op_reaches_the_target_head_count", all(abs(m[0] - m[1]) <= 0.15 for m in measured.values()), measured)
    d = mk([dict(child["proportions"]["figure_spec"], op="figure", name="c", layer="pose", height=320.0, root=[100, 300], facing=1), dict(elder["proportions"]["figure_spec"], op="figure", name="e", layer="pose", height=320.0, root=[100, 300], facing=1)], w=200, h=400)
    st = d.state(keep=False)
    C.case("spec_runs_through_the_real_figure_op", st.figures["c"]["meta"]["hu"] > 1.4 * st.figures["e"]["meta"]["hu"], (st.figures["c"]["meta"]["hu"], st.figures["e"]["meta"]["hu"]))
    C.case("figure_op_child_and_elder_differ", abs(measured["child"][0] - measured["elder"][0]) > 2 and measured["child"][2] != measured["elder"][2], measured)
    C.results_figure = measured
    # treatment levels: one subject, three levels, the difference measured
    levels = {}
    for r, x, s in ((0.9, 0.1, 0.1), (0.5, 0.4, 0.5), (0.1, 0.7, 0.85)):
        b = simple(age="adult"); BR.set_field(b, "treatment.realism", r, origin="given"); BR.set_field(b, "treatment.exaggeration", x, origin="given"); BR.set_field(b, "treatment.simplification", s, origin="given"); BR.set_field(b, "treatment.idiom", "anime", origin="given")
        a = AD.derive(b)["subjects"]["a"]; ad = AD.derive(b); levels[r] = (a["eye"]["iris_w_of_eye"]["value"], a["jaw"]["head_w_over_h"]["value"], a["hair"]["lock_count_large"]["value"], ad["focal"]["detail_budget"]["periphery"], ad["background"]["detail_vs_subject"]["value"])
    C.case("treatment_levels_change_eyes_and_head_monotonically", levels[0.9][0] < levels[0.5][0] < levels[0.1][0] and levels[0.9][1] < levels[0.5][1] < levels[0.1][1], levels)
    C.case("treatment_levels_change_simplification_measures", levels[0.9][2] > levels[0.5][2] > levels[0.1][2] and levels[0.9][4] > levels[0.5][4] > levels[0.1][4], levels)
    # two directions, one brief: different silhouettes through the figure op
    b1 = simple(age="adult", personality=["fierce"]); BR.set_field(b1, "treatment.idiom", "comic", origin="given"); BR.set_field(b1, "treatment.exaggeration", 0.8, origin="given"); BR.set_field(b1, "treatment.realism", 0.5, origin="given")
    b2 = simple(age="adult"); BR.set_field(b2, "treatment.idiom", "chibi", origin="given"); BR.set_field(b2, "treatment.exaggeration", 0.9, origin="given"); BR.set_field(b2, "treatment.realism", 0.05, origin="given")
    h = {}
    for name, b in (("comic", b1), ("chibi", b2)):
        F = FG.pose(dict(AD.figure_spec(AD.derive(b)), height=600.0, root=[300, 330], facing=1)); J = F["joints"]; ys = [p[1] for p in J.values()]; h[name] = ((max(ys) - min(ys)) / F["meta"]["hu"], F["meta"]["hu"])
    C.case("two_directions_two_silhouettes", abs(h["comic"][0] - h["chibi"][0]) > 3 and h["chibi"][1] > 1.5 * h["comic"][1], h)
    # character rules carry over without restating
    twob = BR.normalize({"easel_brief": 1, "subjects": [{"id": "a", "kind": "character", "age": "adult"}, {"id": "b", "kind": "character", "age": "elder"}], "story": {"central_character": "a"}})
    ta = AD.derive(twob)
    C.case("rules_apply_to_the_second_character_unrestated", {"line_of_action", "knuckle_arc"} <= {r["id"] for r in AD.rules(ta)} and set(ta["subjects"]) == {"a", "b"} and ta["subjects"]["b"]["proportions"]["family"] == "elder", list(ta["subjects"]))
    rr = AD.rules(AD.derive(example("window_ghost")))
    C.case("spirit_rules_replace_figure_rules", any(r["id"] == "ghost_taper" for r in rr) and not any(r["id"] == "knuckle_arc" for r in rr))
    # the treatment table answers for one head and one figure
    f = AD.features(AD.derive(simple(age="adult")))
    C.case("treatment_covers_eye_mouth_jaw_hand_hair", set(f) == {"eye", "mouth", "jaw", "hand", "hair"} and f["eye"]["aspect_h_over_w"]["value"] > 0 and f["hand"]["detail"], list(f))
    # given proportions beat the family
    tall = AD.derive(simple(age="adult", heads_tall=9.5))["subjects"]["a"]["proportions"]["heads_tall"]; C.case("given_heads_tall_wins_and_range_opens", tall["value"] == 9.5 and tall["range"][1] >= 9.5, tall)


def edits_and_refs():
    b = example("vesna"); a = AD.derive(b)
    AD.edit(a, "value.median_L", 30, why="Mitch: darker", source="user")
    C.case("edit_changes_the_value_keeps_the_record", AD.get(a, "value.median_L")["value"] == 30 and AD._is_num(AD.get(a, "value.median_L")))
    AD.edit(a, "line.ratio.interior", 0.5, why="thinner interior lines")
    AD.edit(a, "subjects.vesna.eye.type", "kind", why="softer", source="user")
    re_ = AD.derive(b, previous=a)
    C.case("locked_edits_survive_rederiving", AD.get(re_, "value.median_L")["value"] == 30 and AD.get(re_, "line.ratio.interior") == 0.5 and AD.get(re_, "subjects.vesna.eye.type") == "kind", re_["locked"])
    C.case("edits_are_recorded_with_old_value", any(d.get("edit") and d["at"] == "line.ratio.interior" and d["was"] == 0.605 for d in a["decisions"]))
    ok, why = raises(lambda: AD.edit(a, "line.nope", 1, why="x"), "no art direction path"); C.case("edit_unknown_path_refused", ok, why)
    ok, why = raises(lambda: AD.edit(a, "line.ratio.interior", 0.5, why=""), "needs a reason"); C.case("edit_without_reason_refused", ok, why)
    AD.edit(a, "value.black_share", 0.5, why="deliberately heavy blacks")
    C.case("edit_past_a_range_widens_it_with_a_note", AD.get(a, "value.black_share")["range"][1] >= 0.5 and "widened" in AD.get(a, "value.black_share").get("note", ""))
    C.case("edited_direction_still_valid", not AD.validate(a), AD.validate(a))
    r1 = AD.annotate_reference(a, "examples/vesna/ref/a.png", "hand pose", take="how the fingers close on the pendant", ignore=["the sleeve"], region=[10, 10, 80, 80])
    r2 = AD.annotate_reference(a, "examples/vesna/ref/b.png", "colour: dusk skyline", take="warm band meeting the violet sky")
    C.case("references_keep_their_purpose", [r["id"] for r in AD.references(a, purpose="colour")] == [r2["id"]] and AD.references(a, purpose="hand")[0]["ignore"] == ["the sleeve"] and r1["id"] != r2["id"])
    ok, why = raises(lambda: AD.annotate_reference(a, "x.png", "", take="y"), "purpose"); C.case("reference_without_purpose_refused", ok, why)
    C.case("references_survive_rederiving", len(AD.derive(b, previous=a)["references"]) == 2)
    b2 = AD.derive(b); C.case("three_props_share_one_material_table", {k: AD.material(b2, k)["src"] for k in ("wood", "metal_polished", "wrap_grip")} and AD.material(b2, "metal_polished")["highlight"].startswith("a single unbroken streak") and AD.material(a, "metal_gold")["edge"] == "hard")
    ok, why = raises(lambda: AD.material(b2, "unobtainium"), "no material"); C.case("unknown_material_refused", ok, why)
    d = mk(); s1 = AD.save(d, a, author="test", note="v1"); got = AD.load(d)
    C.case("direction_round_trips_beside_the_log", got == s1 and got["revision"] == 1 and os.path.exists(d.p("artdirection.json")))
    C.case("direction_keeps_history", AD.history(d)[0]["note"] == "v1")
    ok, why = raises(lambda: AD.query(a, "nope"), "no art direction query"); C.case("query_unknown_refused", ok, why)
    C.case("query_doors_answer", AD.query(a, "value_limits")["key"] == "mid_low" and AD.query(a, "weights_op", figure_h=300.0)["op"] == "weights" and AD.query(a, "detail_budget", zone="focal") == 1.0 and AD.query(a, "omissions") and AD.query(a, "rules", applies="hand") and AD.query(a, "palette_seed"))


def planted_ad_defects():
    base = AD.derive(example("kai"))
    def planted(name, mut, code):
        a = copy.deepcopy(base); mut(a)
        C.case(f"planted_ad_{name}", code in codes(AD.validate(a)), sorted(codes(AD.validate(a))))
    planted("schema", lambda a: a.update(easel_artdirection=7), "AD_SCHEMA")
    planted("missing_section", lambda a: a.pop("line"), "AD_MISSING")
    planted("studio_as_section", lambda a: a.update(background="Ghibli backgrounds"), "AD_NAME_ONLY")
    planted("studio_in_a_rule", lambda a: a["character_rules"][0].update(rule="eyes like Pixar"), "AD_NAME_ONLY")
    planted("value_out_of_range", lambda a: a["value"]["median_L"].update(value=200), "AD_RANGE")
    planted("backwards_range", lambda a: a["value"]["median_L"].update(range=[90, 10]), "AD_RANGE")
    planted("unsourced_number", lambda a: a["line"]["taper_share"].update(src=""), "AD_NO_SOURCE")
    planted("unknown_provenance", lambda a: a["line"]["taper_share"].update(prov="trust me"), "AD_PROVENANCE")
    planted("line_order", lambda a: a["line"]["ratio"].update(interior=2), "AD_LINE_ORDER")
    planted("roles_sum", lambda a: a["colour"]["roles"].update(base=95), "AD_ROLES")
    planted("roles_equal", lambda a: a["colour"]["roles"].update(base=40, subordinate=50, accent=10), "AD_ROLES")
    planted("saturation_order", lambda a: a["colour"]["hierarchy"][3].update(chroma_max=200), "AD_SATURATION_ORDER")
    planted("edge_mix", lambda a: a["edges"]["mix"]["hard"].update(value=0.9, range=[0, 1]), "AD_EDGE_MIX")
    planted("bad_key", lambda a: a["value"].update(key="medium"), "AD_VALUE")
    planted("reference_without_purpose", lambda a: a["references"].append({"id": "r", "path": "x.png"}), "AD_REFERENCE")
    d = mk(); bad = copy.deepcopy(base); bad["background"] = "Ghibli"
    ok, why = raises(lambda: AD.save(d, bad), "AD_NAME_ONLY"); C.case("invalid_direction_refused_on_save", ok, why)


def read_png(rel):
    from PIL import Image
    return np.asarray(Image.open(os.path.join(EASEL, "examples", rel)).convert("RGB"), float) / 255.0


def limits_against_pictures():
    ghost = read_png("ghost/ghost@2x.png"); kai = read_png("kai/kai_anime_v7@2x.png"); vesna = read_png("vesna/vesna_portrait_v1@2x.png")
    low = AD.derive(example("window_ghost"))
    hi = copy.deepcopy(low); hi["value"]["key"] = "high"; hi["value"]["median_L"] = {"value": 81, "range": [68, 94], "src": "test", "prov": "estimated"}
    a = AD.check_picture(low, ghost); b = AD.check_picture(hi, ghost)
    C.case("low_key_direction_accepts_a_dark_picture_key", "AD_VALUE_KEY" not in codes(a["problems"]), a["stats"])
    C.case("high_key_direction_flags_the_same_picture", "AD_VALUE_KEY" in codes(b["problems"]), b["problems"])
    C.case("kai_picture_is_lighter_than_the_ghost", AD.check_picture(low, kai)["stats"]["median_L"] > a["stats"]["median_L"] + 10)
    v_ad = AD.derive(example("vesna")); vs = AD.check_picture(v_ad, vesna)
    C.case("vesna_measured_against_her_direction", "median_L" in vs["stats"] and "loud_count" in vs["stats"], vs["stats"])
    C.results_pictures = {"ghost": a["stats"], "vesna": vs["stats"], "ghost_problems": [p["code"] for p in a["problems"]], "vesna_problems": [p["code"] for p in vs["problems"]], "kai_vs_ghost_dir": [p["code"] for p in AD.check_picture(low, kai)["problems"]]}
    # saturation hierarchy declared, checked with role masks: a loud background is caught, a quiet one passes
    H, W = 120, 160
    img = np.zeros((H, W, 3)) + np.array([0.32, 0.36, 0.42]); subj = np.zeros((H, W), bool); subj[30:100, 60:110] = True; accent = np.zeros((H, W), bool); accent[50:60, 80:90] = True
    img[subj] = [0.62, 0.42, 0.34]; img[accent] = [0.85, 0.15, 0.2]; bgm = ~subj
    ad = AD.derive(example("kai")); masks = {"accent": accent, "subject_local": subj & ~accent, "background": bgm}
    ok = AD.check_picture(ad, img, masks); C.case("quiet_background_passes_the_hierarchy", not [p for p in ok["problems"] if p["code"].startswith("AD_SATURATION")], ok["problems"])
    loud = img.copy(); loud[bgm] = [0.1, 0.8, 0.3]
    res = AD.check_picture(ad, loud, masks); C.case("loud_background_breaks_the_hierarchy", {"AD_SATURATION", "AD_SATURATION_ORDER"} & codes(res["problems"]), res["problems"])
    black = np.zeros((60, 60, 3)); C.case("solid_black_flagged", "AD_BLACK_SHARE" in codes(AD.check_picture(AD.derive(example("kai")), black)["problems"]))
    pal = np.zeros((60, 60, 3)); pal[:20] = [0.9, 0.2, 0.2]; pal[20:40] = [0.2, 0.8, 0.3]; pal[40:] = [0.2, 0.3, 0.9]
    quiet = AD.derive(example("window_ghost")); C.case("too_many_loud_voices_flagged", "AD_LOUD" in codes(AD.check_picture(quiet, pal)["problems"]), AD.check_picture(quiet, pal)["stats"])


def cli():
    py = os.path.join(EASEL, "brief.py"); art = os.path.join(EASEL, "artdirection.py")
    rc, v, _ = run_json(py, "draft", "a fox in the snow at dawn"); C.case("cli_draft_verdict", rc == 0 and v["result"] in ("PASS", "WARN") and v["brief"]["subjects"][0]["kind"]["value"] == "creature" and v["next_actions"], v["result"])
    p = os.path.join(EX, "kai.brief.json"); rc, v, _ = run_json(py, "validate", p); C.case("cli_validate_example", rc == 0 and v["result"] == "PASS", v["problems"])
    bad = os.path.join(TD, "bad.json"); raw = json.load(open(p)); raw["environment"]["time_of_day"] = "brunch"; json.dump(raw, open(bad, "w"))
    rc, v, _ = run_json(py, "validate", bad); C.case("cli_validate_fails_on_planted_defect", rc == 1 and any(x["code"] == "BRIEF_VALUE" for x in v["problems"]), v["problems"])
    rc, v, _ = run_json(art, "derive", p); C.case("cli_derive_verdict", rc == 0 and v["artdirection"]["value"]["key"] == "mid_high", v["result"])
    rc, v, _ = run_json(art, "compare", p, os.path.join(EX, "vesna.brief.json"), os.path.join(EX, "window_ghost.brief.json")); C.case("cli_compare", rc == 0 and len(v["differs"]) >= 20, len(v["differs"]))
    rc, v, _ = run_json(py, "nonsense", "x"); C.case("cli_bad_command", rc == 2, rc)


for name, fn in (("storage", storage), ("drafts", drafts), ("requirements_vs_choices", requirements_vs_choices), ("planted_brief_defects", planted_brief_defects), ("prohibitions", prohibitions_and_requirements), ("corrections", corrections), ("goals_and_output", goals_and_output), ("research_numbers", research_numbers),
                 ("direction_follows_the_brief", direction_follows_the_brief), ("proportions", proportions_from_the_brief), ("edits_and_refs", edits_and_refs), ("planted_ad_defects", planted_ad_defects), ("limits_against_pictures", limits_against_pictures), ("cli", cli)):
    C.guard(name, fn)
shutil.rmtree(TD, ignore_errors=True)
C.finish(figure_heads=getattr(C, "results_figure", None), pictures=getattr(C, "results_pictures", None))
