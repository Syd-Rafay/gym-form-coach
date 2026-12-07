#!/usr/bin/env python3
"""TASK 13 (report-only, CSVs only): Declared feature-ablation study A/B/C/D across 4 sessions.

Reads experiments/retrain_dec7/combined_sessions_dec7.csv (read-only).
Does NOT modify earlier files, does NOT fit a final all-sessions model, and does NOT pick a winner.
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

CLASS_ORDER = ["good", "elbow", "hip_swing", "spine_shoulder"]
SESSIONS = ["original", "suffix_1", "IMG_0740", "IMG_0733"]
C_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]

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

VARIANTS = {
    "A": {
        "description": "All 22 original features",
        "removed": [],
        "features": list(FEATURE_NAMES_22),
    },
    "B": {
        "description": "Without torso-lean features (max_torso_dev, mean_torso_dev, std_torso_dev)",
        "removed": ["max_torso_dev", "mean_torso_dev", "std_torso_dev"],
        "features": [
            f for f in FEATURE_NAMES_22 if f not in {"max_torso_dev", "mean_torso_dev", "std_torso_dev"}
        ],
    },
    "C": {
        "description": "B without duration_sec and rep_frames_count",
        "removed": ["max_torso_dev", "mean_torso_dev", "std_torso_dev", "duration_sec", "rep_frames_count"],
        "features": [
            f
            for f in FEATURE_NAMES_22
            if f not in {"max_torso_dev", "mean_torso_dev", "std_torso_dev", "duration_sec", "rep_frames_count"}
        ],
    },
    "D": {
        "description": "C without max_shoulder_tilt and mean_shoulder_tilt",
        "removed": [
            "max_torso_dev",
            "mean_torso_dev",
            "std_torso_dev",
            "duration_sec",
            "rep_frames_count",
            "max_shoulder_tilt",
            "mean_shoulder_tilt",
        ],
        "features": [
            f
            for f in FEATURE_NAMES_22
            if f
            not in {
                "max_torso_dev",
                "mean_torso_dev",
                "std_torso_dev",
                "duration_sec",
                "rep_frames_count",
                "max_shoulder_tilt",
                "mean_shoulder_tilt",
            }
        ],
    },
}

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

SPREAD_FEATURES = [
    "duration_sec",
    "rep_frames_count",
    "max_shoulder_tilt",
    "mean_shoulder_tilt",
    "max_torso_dev",
    "mean_torso_dev",
    "std_torso_dev",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_hashes() -> dict[str, str]:
    return {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}


def make_pipeline(C: float) -> Pipeline:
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


def tune_C_inner_loso(X_train: pd.DataFrame, y_train: pd.Series, sess_train: pd.Series) -> tuple[float, list[dict]]:
    logo = LeaveOneGroupOut()
    grid_rows = []
    for C in C_GRID:
        oof = pd.Series(index=X_train.index, dtype=object)
        for tr_idx, va_idx in logo.split(X_train, y_train, sess_train):
            pipe = make_pipeline(C)
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof.iloc[va_idx] = pipe.predict(X_train.iloc[va_idx])
        mf1 = float(f1_score(y_train, oof, labels=CLASS_ORDER, average="macro", zero_division=0))
        acc = float(accuracy_score(y_train, oof))
        grid_rows.append({"C": C, "inner_oof_macro_f1": mf1, "inner_oof_acc": acc})
    best = max(
        grid_rows,
        key=lambda d: (round(d["inner_oof_macro_f1"], 12), round(d["inner_oof_acc"], 12), -abs(np.log10(d["C"]))),
    )
    return float(best["C"]), grid_rows


def score_subset(y_true: pd.Series, y_pred: np.ndarray, df_sub: pd.DataFrame) -> dict:
    counts = y_true.value_counts().to_dict()
    maj_cls = max(counts, key=counts.get)
    maj_acc = float(counts[maj_cls] / len(y_true))

    present = [c for c in CLASS_ORDER if counts.get(c, 0) > 0]
    absent = [c for c in CLASS_ORDER if counts.get(c, 0) == 0]

    rec_vals = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    per_class_recall = {c: None for c in CLASS_ORDER}
    for c, rv in zip(present, rec_vals):
        per_class_recall[c] = float(rv)

    bal_acc = float(np.mean(rec_vals))
    assert abs(bal_acc - float(balanced_accuracy_score(y_true, y_pred))) < 1e-12

    rows_per_class = {c: int(counts.get(c, 0)) for c in CLASS_ORDER}
    uniq_reps_per_class = {}
    for c in CLASS_ORDER:
        csub = df_sub[df_sub["label"] == c]
        uniq_reps_per_class[c] = int(csub.groupby("source_file")["rep_number"].nunique().sum()) if len(csub) else 0

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    return {
        "n_rows": int(len(y_true)),
        "rows_per_class": rows_per_class,
        "unique_reps_per_class": uniq_reps_per_class,
        "present_classes": present,
        "absent_classes": absent,
        "majority_class": maj_cls,
        "majority_baseline_acc": maj_acc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": bal_acc,
        "macro_f1_present": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "per_class_recall": per_class_recall,
        "confusion_matrix_labels": CLASS_ORDER,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_variant(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    X = df[feature_cols].copy()
    y = df["label"].copy()
    groups = df["session_id"].copy()

    oof_pred = pd.Series(index=df.index, dtype=object)
    folds = {}

    for held_out in SESSIONS:
        te_mask = groups == held_out
        tr_mask = ~te_mask

        best_C, grid_rows = tune_C_inner_loso(X.loc[tr_mask], y.loc[tr_mask], groups.loc[tr_mask])
        pipe = make_pipeline(best_C)
        pipe.fit(X.loc[tr_mask], y.loc[tr_mask])
        pred = pipe.predict(X.loc[te_mask])
        oof_pred.loc[te_mask] = pred

        fold_metrics = score_subset(y.loc[te_mask], pred, df.loc[te_mask])
        fold_metrics["best_C"] = best_C
        fold_metrics["inner_grid"] = grid_rows
        folds[held_out] = fold_metrics

    phone_mask = groups != "original"
    pooled_phone = score_subset(y.loc[phone_mask], oof_pred.loc[phone_mask].to_numpy(), df.loc[phone_mask])
    pooled_all4 = score_subset(y, oof_pred.to_numpy(), df)

    return {
        "n_features": len(feature_cols),
        "features": feature_cols,
        "folds": folds,
        "pooled_3_phone_sessions": pooled_phone,
        "pooled_all_4_folds": pooled_all4,
    }


def compute_spread_table(df: pd.DataFrame) -> dict:
    out = {}
    for sess in SESSIONS:
        out[sess] = {}
        ssub = df[df["session_id"] == sess]
        for cls in CLASS_ORDER:
            csub = ssub[ssub["label"] == cls]
            if len(csub) == 0:
                out[sess][cls] = {"rows": 0, "unique_reps": 0, "absent": True}
                continue
            feats_stats = {}
            for feat in SPREAD_FEATURES:
                s = csub[feat]
                q25, q75 = float(s.quantile(0.25)), float(s.quantile(0.75))
                feats_stats[feat] = {
                    "mean": float(s.mean()),
                    "std": float(s.std()),
                    "median": float(s.median()),
                    "iqr": float(q75 - q25),
                    "min": float(s.min()),
                    "max": float(s.max()),
                }
            out[sess][cls] = {
                "rows": int(len(csub)),
                "unique_reps": int(csub.groupby("source_file")["rep_number"].nunique().sum()),
                "absent": False,
                "features": feats_stats,
            }
    return out


def main() -> None:
    hashes_before = collect_hashes()
    df = pd.read_csv(COMBINED_CSV)
    assert len(df) == 492

    variants_out = {}
    for key, spec in VARIANTS.items():
        variants_out[key] = {
            "description": spec["description"],
            "removed_features": spec["removed"],
            **evaluate_variant(df, spec["features"]),
        }

    spread_table = compute_spread_table(df)
    hashes_after = collect_hashes()
    assert hashes_before == hashes_after

    report = {
        "note": "Report-only ablation (TASK 13). Do NOT pick a final model or fit an all-sessions model from these 4 folds; doing so would be tuning on the evaluation.",
        "hashes_before": hashes_before,
        "hashes_after": hashes_after,
        "hashes_unchanged": hashes_before == hashes_after,
        "variants": variants_out,
        "feature_spread_by_session_class": spread_table,
    }
    (OUT_DIR / "task13_ablation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Compact console printout
    print("hashes_unchanged:", hashes_before == hashes_after)
    for vk, vd in variants_out.items():
        print(f"\n=== Variant {vk} ({vd['n_features']} features): {vd['description']} ===")
        for sess in SESSIONS:
            fm = vd["folds"][sess]
            recs = ", ".join(
                f"{c}:ABSENT" if fm["per_class_recall"][c] is None else f"{c}:{fm['per_class_recall'][c]:.3f}"
                for c in CLASS_ORDER
            )
            print(
                f"  {sess:8s} (n={fm['n_rows']:3d}, maj={fm['majority_baseline_acc']:.3f} [{fm['majority_class']}], C={fm['best_C']:<4}): "
                f"acc={fm['accuracy']:.3f} bal_acc={fm['balanced_accuracy']:.3f} | {recs} | CM={fm['confusion_matrix']}"
            )
        pp = vd["pooled_3_phone_sessions"]
        pa = vd["pooled_all_4_folds"]
        print(
            f"  POOLED 3 phone (n={pp['n_rows']}, maj={pp['majority_baseline_acc']:.3f}): "
            f"acc={pp['accuracy']:.3f} bal_acc={pp['balanced_accuracy']:.3f} | CM={pp['confusion_matrix']}"
        )
        print(
            f"  POOLED all 4   (n={pa['n_rows']}, maj={pa['majority_baseline_acc']:.3f}): "
            f"acc={pa['accuracy']:.3f} bal_acc={pa['balanced_accuracy']:.3f} | CM={pa['confusion_matrix']}"
        )


if __name__ == "__main__":
    main()
