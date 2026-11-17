"""Per-set feedback for the Gym Form Coach review mode.

This module is a pure display layer. It does NOT change predictions,
re-train anything, or touch model files. Input: the prediction result
dict already produced by classify_dataframe(). Output: a "feedback"
sub-dict appended to that result dict (and persisted with the run).

Scope: unweighted, face-on curls, review mode only.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_PATH = PROJECT_ROOT / "models" / "curl_good_reference.json"

# ── Plain-language feature names ─────────────────────────────────────────────
FEATURE_LABELS: Dict[str, str] = {
    "min_elbow_angle":          "minimum elbow angle (deg)",
    "max_elbow_angle":          "maximum elbow angle (deg)",
    "rom_elbow_angle":          "elbow range of motion (deg)",
    "mean_elbow_angle":         "mean elbow angle (deg)",
    "std_elbow_angle":          "elbow angle variability (deg)",
    "max_upper_arm_dev":        "upper-arm lateral deviation (deg)",
    "mean_upper_arm_dev":       "mean upper-arm deviation (deg)",
    "std_upper_arm_dev":        "upper-arm deviation variability (deg)",
    "max_wrist_lateral_dev":    "wrist lateral deviation (m)",
    "mean_wrist_lateral_dev":   "mean wrist lateral deviation (m)",
    "max_torso_dev":            "torso lean (deg)",
    "mean_torso_dev":           "mean torso lean (deg)",
    "std_torso_dev":            "torso lean variability (deg)",
    "max_shoulder_tilt":        "shoulder tilt (deg)",
    "mean_shoulder_tilt":       "mean shoulder tilt (deg)",
    "min_contra_elbow_angle":   "contralateral minimum elbow angle (deg)",
    "max_contra_elbow_angle":   "contralateral maximum elbow angle (deg)",
    "mean_contra_elbow_angle":  "contralateral mean elbow angle (deg)",
    "max_contra_upper_arm_dev": "contralateral upper-arm deviation (deg)",
    "duration_sec":             "rep duration (s)",
    "rep_frames_count":         "rep frame count",
}

CAVEAT = (
    "This shows how this set differs from the training data. "
    "It does not prove what caused it. "
    "Built for unweighted, face-on curls."
)

SESSION_CAVEAT = (
    "Training good reps come from one recording session, so differences can reflect that session as well as form."
)


def _load_reference() -> Dict[str, Dict[str, float]]:
    """Load good-form reference stats from models/curl_good_reference.json."""
    if not REFERENCE_PATH.is_file():
        raise FileNotFoundError(f"Reference stats not found: {REFERENCE_PATH}")
    with REFERENCE_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["features"]  # {feature: {mean, std}}


def _plain_discard_reason(raw: str) -> str:
    """Convert a raw discard_reason code into a readable phrase."""
    if not raw or raw.strip() == "":
        return ""
    r = raw.strip()
    readable = {
        "ABORTED_RETURNED_TO_REST": "movement aborted – returned to rest too early",
        "REP_TOO_FAST": "rep too fast",
        "WRIST_TOO_CLOSE_TO_SHOULDER": "wrist too close to shoulder",
        "HEURISTIC_REJECT": "failed quality check",
    }
    # Compound reason strings (semicolon-separated)
    parts = [s.strip() for s in r.replace(",", ";").split(";") if s.strip()]
    translated = []
    for p in parts:
        # Try exact match first
        base = p.split("(")[0].strip()
        translated.append(readable.get(base, readable.get(p, p.lower())))
    return "; ".join(translated)


def generate_feedback(
    result: Dict[str, Any],
    original_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Generate per-set feedback from a classify_dataframe() result dict.

    Parameters
    ----------
    result:
        The dict returned by classify_dataframe(). Must contain 'rows' and
        'summary'. Not mutated.
    original_df:
        Optional – the original extracted DataFrame passed to
        classify_dataframe(). Used to read per-rep feature values for
        z-score analysis. If None, feature analysis is skipped.

    Returns
    -------
    A feedback dict with keys:
        verdict, top_deviations, borderline_reps, rejected_reps, caveat
    """
    rows: List[Dict[str, Any]] = result.get("rows", [])
    summary: Dict[str, Any] = result.get("summary", {})

    # ── (d) separate rejected reps from scored reps ───────────────────────────
    # Rows with a non-empty discard_reason are "not scored" – they must NOT
    # be counted as faults.
    rejected_reps: List[Dict[str, Any]] = []
    scored_rows: List[Dict[str, Any]] = []
    for row in rows:
        raw_reason = row.get("discard_reason", "")
        if raw_reason and str(raw_reason).strip():
            rejected_reps.append({
                "rep": row.get("rep_number"),
                "arm": row.get("arm"),
                "reason": _plain_discard_reason(str(raw_reason)),
            })
        else:
            scored_rows.append(row)

    # ── (a) verdict ──────────────────────────────────────────────────────────
    total_scored = len(scored_rows)
    scored_counts = Counter(r.get("predicted_class") for r in scored_rows)
    good_count = scored_counts.get("good", 0)
    fault_classes = {k: v for k, v in scored_counts.items() if k != "good" and v > 0}

    if total_scored == 0:
        if rejected_reps:
            verdict = f"No reps were scored; {len(rejected_reps)} rep{'s' if len(rejected_reps) != 1 else ''} not scored."
        else:
            verdict = "No reps were scored."
    elif not fault_classes:
        verdict = f"All {total_scored} rep{'s' if total_scored != 1 else ''} looked like good form."
        if rejected_reps:
            verdict += f" ({len(rejected_reps)} rep{'s' if len(rejected_reps) != 1 else ''} not scored)"
    elif good_count == 0:
        fault_parts = [
            f"{v} {_fault_label(k)}"
            for k, v in sorted(fault_classes.items(), key=lambda x: -x[1])
        ]
        verdict = f"0 of {total_scored} reps looked like good form; {_join_en(fault_parts)}."
        if rejected_reps:
            verdict += f" ({len(rejected_reps)} rep{'s' if len(rejected_reps) != 1 else ''} not scored)"
    else:
        fault_parts = [
            f"{v} {_fault_label(k)}"
            for k, v in sorted(fault_classes.items(), key=lambda x: -x[1])
        ]
        verdict = (
            f"{good_count} of {total_scored} rep{'s' if total_scored != 1 else ''} "
            f"looked like good form; {_join_en(fault_parts)}."
        )
        if rejected_reps:
            verdict += f" ({len(rejected_reps)} rep{'s' if len(rejected_reps) != 1 else ''} not scored)"

    # ── (b) top deviations ───────────────────────────────────────────────────
    top_deviations: List[Dict[str, Any]] = []
    if original_df is not None and not original_df.empty:
        try:
            ref = _load_reference()
            top_deviations = _compute_top_deviations(original_df, ref)
        except Exception as exc:
            top_deviations = [{"error": str(exc)}]

    # ── (c) borderline reps ──────────────────────────────────────────────────
    borderline_reps: List[Dict[str, Any]] = []
    for row in scored_rows:
        conf = row.get("confidence", 1.0)
        if conf is not None and conf < 0.60:
            borderline_reps.append({
                "rep": row.get("rep_number"),
                "arm": row.get("arm"),
                "predicted_class": row.get("predicted_class"),
                "confidence": round(float(conf), 3),
            })

    # ── (e) caveat ───────────────────────────────────────────────────────────
    return {
        "verdict": verdict,
        "top_deviations": top_deviations,
        "borderline_reps": borderline_reps,
        "rejected_reps": rejected_reps,
        "session_caveat": SESSION_CAVEAT,
        "caveat": CAVEAT,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fault_label(cls: str) -> str:
    labels = {
        "hip_swing": "hip swing",
        "elbow": "elbow flare",
        "spine_shoulder": "spine/shoulder tilt",
    }
    return labels.get(cls, cls.replace("_", " "))


def _join_en(parts: List[str]) -> str:
    """Oxford-comma join."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def _compute_top_deviations(
    df: pd.DataFrame,
    ref: Dict[str, Dict[str, float]],
    top_n: int = 3,
    always_include: str = "duration_sec",
) -> List[Dict[str, Any]]:
    """Return the top_n features by |z-score| of set median vs good-form mean.

    If always_include is in the top-5 but not top-3, it replaces rank #3.
    """
    available = [f for f in ref if f in df.columns]
    if not available:
        return []

    scored: List[Dict[str, Any]] = []
    for feat in available:
        vals = pd.to_numeric(df[feat], errors="coerce").dropna()
        if vals.empty:
            continue
        set_median = float(vals.median())
        ref_mean = ref[feat]["mean"]
        ref_std = ref[feat]["std"]
        if ref_std == 0:
            continue
        z = (set_median - ref_mean) / ref_std
        scored.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "set_value": round(set_median, 4),
            "training_good_value": round(ref_mean, 4),
            "direction": "higher" if z > 0 else "lower",
            "z_score": round(abs(z), 3),
        })

    scored.sort(key=lambda x: -x["z_score"])

    # Enforce always_include if it appears in top-5 but not top-3
    top3 = scored[:top_n]
    top3_feats = {d["feature"] for d in top3}
    top5_feats = {d["feature"] for d in scored[:5]}

    if (
        always_include not in top3_feats
        and always_include in top5_feats
        and len(top3) == top_n
    ):
        always_entry = next(d for d in scored if d["feature"] == always_include)
        top3[-1] = always_entry  # replace rank 3

    return top3
