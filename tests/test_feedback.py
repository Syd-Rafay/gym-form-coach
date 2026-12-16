"""Tests for src/inference/feedback.py – written FAIL BEFORE / PASS AFTER."""

import pandas as pd
import pytest

# This import will fail before the module exists – that is intentional.
from src.inference.feedback import generate_feedback, CAVEAT, SESSION_CAVEAT


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_result(rows, class_counts=None, n_rows=None):
    """Build a minimal result dict as classify_dataframe() would produce."""
    if class_counts is None:
        from collections import Counter
        cc = dict(Counter(r["predicted_class"] for r in rows))
        class_counts = {k: cc.get(k, 0) for k in ("good", "elbow", "hip_swing", "spine_shoulder")}
    if n_rows is None:
        n_rows = len(rows)
    return {
        "schema_version": 1,
        "status": "ok",
        "video_filename": "test.csv",
        "scope_note": "test scope",
        "rows": rows,
        "summary": {
            "n_rows": n_rows,
            "class_counts": class_counts,
            "class_fractions": {k: v / max(n_rows, 1) for k, v in class_counts.items()},
        },
        "warnings": [],
    }


def _make_df(rows_data):
    """Build a small DataFrame matching training feature columns."""
    return pd.DataFrame(rows_data)


# ── Helper: known z-score DataFrame ──────────────────────────────────────────

FEAT_COLS = [
    "min_elbow_angle", "max_elbow_angle", "rom_elbow_angle", "mean_elbow_angle",
    "std_elbow_angle", "max_upper_arm_dev", "mean_upper_arm_dev", "std_upper_arm_dev",
    "max_wrist_lateral_dev", "mean_wrist_lateral_dev", "max_torso_dev", "mean_torso_dev",
    "std_torso_dev", "max_shoulder_tilt", "mean_shoulder_tilt",
    "min_contra_elbow_angle", "max_contra_elbow_angle", "mean_contra_elbow_angle",
    "max_contra_upper_arm_dev", "duration_sec", "rep_frames_count",
]

# Reference good-form means (from models/curl_good_reference.json):
# Use exact reference means as the baseline so all z-scores are ~0 except
# for the features we deliberately set far from their means.
#   max_torso_dev mean=14.282, std=0.248 → z for 20.0 ≈ 23
#   duration_sec  mean=2.109,  std=0.281 → z for 1.0  ≈ 3.9
#   mean_shoulder_tilt mean=0.672, std=0.208 → z for 2.0 ≈ 6.4
_REF_MEANS = {
    "min_elbow_angle": 73.09135, "max_elbow_angle": 150.56275,
    "rom_elbow_angle": 77.47085, "mean_elbow_angle": 95.7031,
    "std_elbow_angle": 24.30155, "max_upper_arm_dev": 19.19235,
    "mean_upper_arm_dev": 14.0081, "std_upper_arm_dev": 2.54105,
    "max_wrist_lateral_dev": 0.04775, "mean_wrist_lateral_dev": 0.02265,
    "max_torso_dev": 14.28215, "mean_torso_dev": 13.60215,
    "std_torso_dev": 0.4127, "max_shoulder_tilt": 1.53085,
    "mean_shoulder_tilt": 0.67205, "min_contra_elbow_angle": 73.09135,
    "max_contra_elbow_angle": 152.6536, "mean_contra_elbow_angle": 97.14405,
    "max_contra_upper_arm_dev": 19.1771, "duration_sec": 2.108985,
    "rep_frames_count": 127.29,
}

def _high_torso_df():
    """DataFrame with max_torso_dev, mean_shoulder_tilt and duration far from good mean.

    All other columns are set to their training good-form mean so only the
    three overridden features have high z-scores.
      max_torso_dev(20) → z≈23
      mean_shoulder_tilt(2.0) → z≈6.4
      duration_sec(1.0) → z≈3.9
    """
    base = {c: [_REF_MEANS[c], _REF_MEANS[c]] for c in FEAT_COLS}
    base["max_torso_dev"] = [20.0, 20.0]
    base["mean_torso_dev"] = [18.0, 18.0]
    base["mean_shoulder_tilt"] = [2.0, 2.0]
    base["duration_sec"] = [1.0, 1.0]
    return pd.DataFrame(base)


# ── Test: verdict ─────────────────────────────────────────────────────────────

class TestVerdict:
    def test_all_good(self):
        rows = [{"rep_number": i, "arm": "left", "predicted_class": "good",
                 "confidence": 0.95, "discard_reason": ""} for i in range(1, 6)]
        result = _make_result(rows)
        fb = generate_feedback(result)
        assert "good form" in fb["verdict"].lower()
        assert "5" in fb["verdict"]

    def test_mixed(self):
        rows = [
            {"rep_number": 1, "arm": "left", "predicted_class": "good",
             "confidence": 0.90, "discard_reason": ""},
            {"rep_number": 2, "arm": "right", "predicted_class": "hip_swing",
             "confidence": 0.85, "discard_reason": ""},
        ]
        result = _make_result(rows)
        fb = generate_feedback(result)
        assert "1 of 2" in fb["verdict"]
        assert "hip swing" in fb["verdict"].lower()

    def test_no_rows(self):
        result = _make_result([])
        fb = generate_feedback(result)
        assert "no reps" in fb["verdict"].lower()


# ── Test: borderline reps ─────────────────────────────────────────────────────

class TestBorderline:
    def test_borderline_rep_detected(self):
        rows = [
            {"rep_number": 3, "arm": "left", "predicted_class": "elbow",
             "confidence": 0.51, "discard_reason": ""},
            {"rep_number": 4, "arm": "right", "predicted_class": "good",
             "confidence": 0.95, "discard_reason": ""},
        ]
        result = _make_result(rows)
        fb = generate_feedback(result)
        assert len(fb["borderline_reps"]) == 1
        b = fb["borderline_reps"][0]
        assert b["rep"] == 3
        assert b["arm"] == "left"
        assert b["confidence"] < 0.60

    def test_exactly_at_threshold_not_borderline(self):
        rows = [{"rep_number": 1, "arm": "right", "predicted_class": "good",
                 "confidence": 0.60, "discard_reason": ""}]
        result = _make_result(rows)
        fb = generate_feedback(result)
        assert len(fb["borderline_reps"]) == 0


# ── Test: rejected reps ───────────────────────────────────────────────────────

class TestRejected:
    def test_rejected_rep_listed_separately(self):
        rows = [
            {"rep_number": 1, "arm": "left", "predicted_class": "hip_swing",
             "confidence": 0.80, "discard_reason": "REP_TOO_FAST (total 0.9s < 1.6s minimum)"},
            {"rep_number": 2, "arm": "right", "predicted_class": "good",
             "confidence": 0.90, "discard_reason": ""},
        ]
        result = _make_result(rows)
        fb = generate_feedback(result)
        assert len(fb["rejected_reps"]) == 1
        rj = fb["rejected_reps"][0]
        assert rj["rep"] == 1
        assert "fast" in rj["reason"].lower() or "rep" in rj["reason"].lower()

    def test_empty_discard_reason_not_rejected(self):
        rows = [{"rep_number": 1, "arm": "left", "predicted_class": "good",
                 "confidence": 0.95, "discard_reason": ""}]
        result = _make_result(rows)
        fb = generate_feedback(result)
        assert len(fb["rejected_reps"]) == 0


# ── Test: top deviations ──────────────────────────────────────────────────────

class TestTopDeviations:
    def test_top_deviations_computed(self):
        df = _high_torso_df()
        result = _make_result([
            {"rep_number": 1, "arm": "left", "predicted_class": "hip_swing",
             "confidence": 0.90, "discard_reason": ""},
        ])
        fb = generate_feedback(result, original_df=df)
        devs = fb["top_deviations"]
        assert len(devs) == 3
        # max_torso_dev should rank very high (z ≈ 23)
        feats = [d["feature"] for d in devs]
        assert "max_torso_dev" in feats

    def test_duration_sec_always_included_if_top5(self):
        """duration_sec is fast (z≈3.9) – should appear even if only rank ~3."""
        df = _high_torso_df()
        result = _make_result([
            {"rep_number": 1, "arm": "left", "predicted_class": "hip_swing",
             "confidence": 0.90, "discard_reason": ""},
        ])
        fb = generate_feedback(result, original_df=df)
        feats = [d["feature"] for d in fb["top_deviations"]]
        assert "duration_sec" in feats

    def test_no_df_returns_empty_deviations(self):
        result = _make_result([
            {"rep_number": 1, "arm": "left", "predicted_class": "good",
             "confidence": 0.90, "discard_reason": ""},
        ])
        fb = generate_feedback(result, original_df=None)
        assert fb["top_deviations"] == []


# ── Test: caveat ──────────────────────────────────────────────────────────────

class TestCaveat:
    def test_caveat_present(self):
        result = _make_result([])
        fb = generate_feedback(result)
        assert fb["caveat"] == CAVEAT
        assert "unweighted" in fb["caveat"].lower()
        assert "face-on" in fb["caveat"].lower()


# ── Test: structure ───────────────────────────────────────────────────────────

class TestStructure:
    def test_all_keys_present(self):
        result = _make_result([])
        fb = generate_feedback(result)
        for key in ("verdict", "top_deviations", "borderline_reps", "rejected_reps", "caveat"):
            assert key in fb, f"Missing key: {key}"


# ── Test: Task 3b Wording and Caveats ─────────────────────────────────────────

class TestTask3bWordingAndCaveats:
    def test_session_caveat_defined_and_in_feedback(self):
        result = _make_result([])
        fb = generate_feedback(result)
        assert "session_caveat" in fb
        assert fb["session_caveat"] == SESSION_CAVEAT
        assert "Training good reps come from one recording session" in fb["session_caveat"]

    def test_ui_contains_session_caveat_and_no_z_scores(self):
        from pathlib import Path
        ui_file = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "SetSummaryScreen.tsx"
        assert ui_file.is_file(), f"UI component not found: {ui_file}"
        ui_text = ui_file.read_text(encoding="utf-8")

        # 1. Must contain the exact session caveat text
        expected_session_caveat = (
            "Training good reps come from one recording session, so differences can reflect that session as well as form."
        )
        assert expected_session_caveat in ui_text, "SetSummaryScreen.tsx must contain the session caveat text"

        # 2. Must not contain raw z-score numbers in user-facing rendering
        assert "|z|=" not in ui_text, "SetSummaryScreen.tsx must hide raw |z|= labels from user"
        assert "{dev.z_score}" not in ui_text, "SetSummaryScreen.tsx must not render dev.z_score to the user"

        # 3. Must use neutral comparison wording ("this set: X, training good reps: Y")
        assert "this set:" in ui_text.lower(), "SetSummaryScreen.tsx must use neutral 'this set:' wording"
        assert "training good reps:" in ui_text.lower(), "SetSummaryScreen.tsx must use neutral 'training good reps:' wording"


# ── Test: Task 3c Truthful Rejected Rep Display ───────────────────────────────

class TestTask3cTruthfulRejectedRepDisplay:
    def test_ui_empty_rejected_text(self):
        from pathlib import Path
        ui_file = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "SetSummaryScreen.tsx"
        assert ui_file.is_file(), f"UI component not found: {ui_file}"
        ui_text = ui_file.read_text(encoding="utf-8")

        # Must not contain "passed" or "quality criteria"
        assert "passed quality criteria" not in ui_text.lower(), "Must not claim reps 'passed quality criteria'"
        assert "quality criteria" not in ui_text.lower(), "Must not mention 'quality criteria'"

        # Must contain the exact required text
        assert "None skipped. Every rep was scored by the model." in ui_text, (
            "Empty rejected reps must say 'None skipped. Every rep was scored by the model.'"
        )
