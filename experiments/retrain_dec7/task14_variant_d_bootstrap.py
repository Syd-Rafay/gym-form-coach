#!/usr/bin/env python3
"""TASK 14 Parts A & B: Exact Variant D per-row predictions + rep-clustered bootstrap (2000 resamples).

Reads experiments/retrain_dec7/combined_sessions_dec7.csv and task13_ablation_report.json (read-only).
Does NOT modify task13_ablation_report.json or curl_form_classifier_retrained_dec7.joblib.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
COMBINED_CSV = OUT_DIR / "combined_sessions_dec7.csv"
TASK13_JSON = OUT_DIR / "task13_ablation_report.json"

CLASS_ORDER = ["good", "elbow", "hip_swing", "spine_shoulder"]
SESSIONS = ["original", "suffix_1", "IMG_0740", "IMG_0733"]
C_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]

DROPPED_D = {
    "max_torso_dev",
    "mean_torso_dev",
    "std_torso_dev",
    "duration_sec",
    "rep_frames_count",
    "max_shoulder_tilt",
    "mean_shoulder_tilt",
}
FEATURE_NAMES_22 = [
    "arm",
    "min_elbow_angle",
    "max_elbow_angle",
    "rom_elbow_angle",
    "mean_elbow_angle",
    "std_elbow_angle",
    "max_upper_arm_dev",
    "mean_upper_arm_dev",
    "std_upper_arm_dev",
    "max_wrist_lateral_dev",
    "mean_wrist_lateral_dev",
    "max_torso_dev",
    "mean_torso_dev",
    "std_torso_dev",
    "max_shoulder_tilt",
    "mean_shoulder_tilt",
    "min_contra_elbow_angle",
    "max_contra_elbow_angle",
    "mean_contra_elbow_angle",
    "max_contra_upper_arm_dev",
    "duration_sec",
    "rep_frames_count",
]
FEATURE_NAMES_15 = [f for f in FEATURE_NAMES_22 if f not in DROPPED_D]

PROTECTED_FILES = [
    REPO_ROOT / "models/curl_form_classifier.joblib",
    REPO_ROOT / "models/curl_form_classifier_meta.json",
    REPO_ROOT / "models/curl_good_reference.json",
    REPO_ROOT / "models/curl_score_model.joblib",
    REPO_ROOT / "data/proper_curls_output/curls_dataset_reps.csv",
    REPO_ROOT / "data/elbow_faulty_output/curls_dataset_reps.csv",
    REPO_ROOT / "data/faulty_torso_hip_output/curls_dataset_reps.csv",
    REPO_ROOT / "data/spine_shoulder_output_recovered/curls_dataset_reps.csv",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_hashes() -> dict[str, str]:
    return {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}


def make_pipeline_balanced(C: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver="lbfgs",
                    C=C,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def tune_C_inner_loso(X_train: pd.DataFrame, y_train: pd.Series, sess_train: pd.Series) -> float:
    logo = LeaveOneGroupOut()
    grid_rows = []
    for C in C_GRID:
        oof = pd.Series(index=X_train.index, dtype=object)
        for tr_idx, va_idx in logo.split(X_train, y_train, sess_train):
            pipe = make_pipeline_balanced(C)
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof.iloc[va_idx] = pipe.predict(X_train.iloc[va_idx])
        mf1 = float(f1_score(y_train, oof, labels=CLASS_ORDER, average="macro", zero_division=0))
        acc = float(accuracy_score(y_train, oof))
        grid_rows.append({"C": C, "inner_oof_macro_f1": mf1, "inner_oof_acc": acc})
    best = max(
        grid_rows,
        key=lambda d: (round(d["inner_oof_macro_f1"], 12), round(d["inner_oof_acc"], 12), -abs(np.log10(d["C"]))),
    )
    return float(best["C"])


def main() -> None:
    hashes_before = collect_hashes()
    df = pd.read_csv(COMBINED_CSV)
    task13 = json.loads(TASK13_JSON.read_text(encoding="utf-8"))
    variant_d = task13["variants"]["D"]
    assert variant_d["features"] == FEATURE_NAMES_15

    df["rep_id"] = (
        df["session_id"].astype(str)
        + "|"
        + df["source_file"].astype(str)
        + "|rep_"
        + df["rep_number"].astype(str)
    )

    X = df[FEATURE_NAMES_15].copy()
    y = df["label"].copy()
    groups = df["session_id"].copy()

    pred_rows = []
    grid_edge_folds = []

    for held_out in SESSIONS:
        te_mask = groups == held_out
        tr_mask = ~te_mask

        best_C = tune_C_inner_loso(X.loc[tr_mask], y.loc[tr_mask], groups.loc[tr_mask])
        pipe = make_pipeline_balanced(best_C)
        pipe.fit(X.loc[tr_mask], y.loc[tr_mask])
        pred = pipe.predict(X.loc[te_mask])

        # Verify exact match to Task 13 Variant D
        t13_fold = variant_d["folds"][held_out]
        cm_here = confusion_matrix(y.loc[te_mask], pred, labels=CLASS_ORDER).tolist()
        assert best_C == t13_fold["best_C"], f"C mismatch on {held_out}: {best_C} != {t13_fold['best_C']}"
        assert cm_here == t13_fold["confusion_matrix"], f"CM mismatch on {held_out}"

        if best_C == max(C_GRID) or best_C == min(C_GRID):
            grid_edge_folds.append({"session": held_out, "chosen_C": best_C})

        sub = df.loc[te_mask]
        for idx, p_cls in zip(sub.index, pred):
            pred_rows.append(
                {
                    "session": sub.loc[idx, "session_id"],
                    "true_class": sub.loc[idx, "label"],
                    "rep_id": sub.loc[idx, "rep_id"],
                    "arm": sub.loc[idx, "arm_str"],
                    "predicted_class": str(p_cls),
                    "chosen_C": best_C,
                }
            )

    pred_df = pd.DataFrame(pred_rows)
    pred_csv = OUT_DIR / "variant_d_per_row_predictions.csv"
    pred_df.to_csv(pred_csv, index=False)

    # Confirm pooled confusion matrices match Task 13
    phn_df = pred_df[pred_df["session"] != "original"].copy()
    assert confusion_matrix(phn_df["true_class"], phn_df["predicted_class"], labels=CLASS_ORDER).tolist() == variant_d["pooled_3_phone_sessions"]["confusion_matrix"]
    assert confusion_matrix(pred_df["true_class"], pred_df["predicted_class"], labels=CLASS_ORDER).tolist() == variant_d["pooled_all_4_folds"]["confusion_matrix"]

    # Part B: Rep-clustered bootstrap on 3 phone sessions pooled (2000 resamples, seed=42)
    rep_groups = []
    for rep_id, g in phn_df.groupby("rep_id", sort=True):
        rep_groups.append((g["true_class"].to_numpy(), g["predicted_class"].to_numpy()))

    n_reps = len(rep_groups)
    assert n_reps == 65, f"Expected 65 unique physical reps in 3 phone sessions, got {n_reps}"

    rng = np.random.default_rng(42)
    n_boot = 2000
    boot_acc = []
    boot_bal_acc = []
    boot_good_rec = []
    boot_hip_rec = []

    for _ in range(n_boot):
        idx_sample = rng.integers(0, n_reps, size=n_reps)
        yt = np.concatenate([rep_groups[i][0] for i in idx_sample])
        yp = np.concatenate([rep_groups[i][1] for i in idx_sample])
        boot_acc.append(float(accuracy_score(yt, yp)))
        boot_bal_acc.append(float(balanced_accuracy_score(yt, yp)))
        # Handle hypothetical 0-support class gracefully (though 20 good & 39 hip_swing rows make 0 rare)
        g_mask = yt == "good"
        h_mask = yt == "hip_swing"
        if g_mask.any():
            boot_good_rec.append(float((yp[g_mask] == "good").mean()))
        if h_mask.any():
            boot_hip_rec.append(float((yp[h_mask] == "hip_swing").mean()))

    def ci95(arr: list[float], point: float) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"point": float(point), "ci95_low": float(lo), "ci95_high": float(hi), "n_valid_boot": len(arr)}

    point_acc = float(accuracy_score(phn_df["true_class"], phn_df["predicted_class"]))
    point_bal = float(balanced_accuracy_score(phn_df["true_class"], phn_df["predicted_class"]))
    point_good = float(recall_score(phn_df["true_class"], phn_df["predicted_class"], labels=["good"], average=None)[0])
    point_hip = float(recall_score(phn_df["true_class"], phn_df["predicted_class"], labels=["hip_swing"], average=None)[0])

    orig_fold = variant_d["folds"]["original"]
    orig_gap = float(orig_fold["accuracy"] - orig_fold["majority_baseline_acc"])

    hashes_after = collect_hashes()
    assert hashes_before == hashes_after

    summary = {
        "hashes_before": hashes_before,
        "hashes_after": hashes_after,
        "hashes_unchanged": hashes_before == hashes_after,
        "reproduced_task13_variant_d_exact": True,
        "per_row_predictions_csv": str(pred_csv.relative_to(REPO_ROOT)),
        "total_prediction_rows": int(len(pred_df)),
        "grid_edge_folds_count": len(grid_edge_folds),
        "grid_edge_folds": grid_edge_folds,
        "bootstrap_pooled_3_phone_sessions": {
            "n_rows": int(len(phn_df)),
            "n_unique_reps": int(n_reps),
            "n_resamples": n_boot,
            "seed": 42,
            "accuracy": ci95(boot_acc, point_acc),
            "balanced_accuracy": ci95(boot_bal_acc, point_bal),
            "good_recall": ci95(boot_good_rec, point_good),
            "hip_swing_recall": ci95(boot_hip_rec, point_hip),
        },
        "original_session_fold_separate": {
            "n_rows": orig_fold["n_rows"],
            "accuracy": orig_fold["accuracy"],
            "balanced_accuracy": orig_fold["balanced_accuracy"],
            "majority_class": orig_fold["majority_class"],
            "majority_baseline_acc": orig_fold["majority_baseline_acc"],
            "accuracy_above_always_good_baseline": orig_gap,
        },
    }
    (OUT_DIR / "task14_variant_d_uncertainty.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("hashes_unchanged:", hashes_before == hashes_after)
    print("reproduced_task13_variant_d_exact:", True)
    print(f"grid_edge_folds ({len(grid_edge_folds)}/4):", grid_edge_folds)
    b = summary["bootstrap_pooled_3_phone_sessions"]
    for k in ["accuracy", "balanced_accuracy", "good_recall", "hip_swing_recall"]:
        v = b[k]
        print(f"  {k:18s}: {v['point']:.3f}  95% CI [{v['ci95_low']:.3f}, {v['ci95_high']:.3f}]")
    o = summary["original_session_fold_separate"]
    print(f"  original fold acc={o['accuracy']:.3f}, always-good={o['majority_baseline_acc']:.3f}, diff={o['accuracy_above_always_good_baseline']:+.3f}")


if __name__ == "__main__":
    main()
