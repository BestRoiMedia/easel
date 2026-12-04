"""Character identity checks (Phase 15). Every head drawn from a character model (char_draw, char_figure) is compared with the model version it was drawn from, at its own view, reading the current items.

 CHAR_PROPORTION_DRIFT  a landmark group disagrees with the approved table interpolated at the head's yaw and pitch (WARN over the calibrated tolerance, FAIL over 2.2x)
 CHAR_LANDMARK_MISSING  a feature the model has at this view is not drawn
 CHAR_FACE_SILHOUETTE   the face outline differs from the approved outline at this view
 CHAR_HAIR_SILHOUETTE   the hair outline differs from the approved outline at this view
 CHAR_HAIRSTYLE_LOST    hair masses of the hairstyle are gone, or there is no hair left
 CHAR_COLOUR_DRIFT      an iris, hair, skin, lip or brow colour differs from the model (including the two irises disagreeing)
 CHAR_FEATURE_MISSING / CHAR_FEATURE_MOVED   a distinguishing feature visible at this view is gone or off its place on the head (a mirrored drawing lands here)
 CHAR_CORRECTION_LOST   a stored correction is no longer honoured
 CHAR_BODY_DRIFT, CHAR_COSTUME_MISSING, CHAR_COSTUME_COLOUR, CHAR_BODY_MISSING   a figure drawn from the model no longer agrees with its body ratios or costume
 CHAR_VIEW_MISMATCH     the head's eyes and nose fit a different yaw from the one recorded
 CHAR_EXPRESSION_RANGE, CHAR_EXAGGERATION_OVER   logged exceptions the model allowed only because "exceed" gave a reason
 CHAR_MODEL_SHA         the declared model version no longer matches what the drawing recorded
 CHAR_NO_APPROVED       nothing to compare with (the model was never approved or its file is gone)
Agreement with the model is what is measured. A check cannot say the likeness is good."""
import charmodel as CM


def check(st, ctx):
    if not getattr(st, "char_instances", None): return [], {}
    reports, probs = CM.check_all(st)
    return probs, {"char_identity": {k: r["result"] for k, r in reports.items()}}


CHECKS = {"charmodel": check}
