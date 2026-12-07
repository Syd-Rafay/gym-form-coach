#!/usr/bin/env python3
"""TASK 17 (report-only, CSVs only): Variant F (Variant D 15 features + 3 torso_dev features = 18 features).

Reads experiments/retrain_dec7/combined_sessions_dec7.csv and task13_ablation_report.json (read-only).
Does NOT overwrite earlier outputs, does NOT fit a final model, and does NOT pick a winner.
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

DROPPED_F = {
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
FEATURE_NAMES_18 = [f for f in FEATURE_NAMES_22 if f not in DROPPED_F]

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


def tune_C_inner_loso(X_train: pd.DataFrame, y_train: pd.Series, sess_train: pd.Series) -> tuple[float, list[dict]]:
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


def main() -> None:
    hashes_before = collect_hashes()
    df = pd.read_csv(COMBINED_CSV)
    task13 = json.loads(TASK13_JSON.read_text(encoding="utf-8"))
    variant_d = task13["variants"]["D"]
    assert len(FEATURE_NAMES_18) == 18

    X = df[FEATURE_NAMES_18].copy()
    y = df["label"].copy()
    groups = df["session_id"].copy()

    oof_pred = pd.Series(index=df.index, dtype=object)
    folds = {}

    for held_out in SESSIONS:
        te_mask = groups == held_out
        tr_mask = ~te_mask

        best_C, grid_rows = tune_C_inner_loso(X.loc[tr_mask], y.loc[tr_mask], groups.loc[tr_mask])
        pipe = make_pipeline_balanced(best_C)
        pipe.fit(X.loc[tr_mask], y.loc[tr_mask])
        pred = pipe.predict(X.loc[te_mask])
        oof_pred.loc[te_mask] = pred

        fm = score_subset(y.loc[te_mask], pred, df.loc[te_mask])
        fm["best_C"] = best_C
        fm["inner_grid"] = grid_rows
        folds[held_out] = fm

    phone_mask = groups != "original"
    pooled_phone = score_subset(y.loc[phone_mask], oof_pred.loc[phone_mask].to_numpy(), df.loc[phone_mask])
    pooled_all4 = score_subset(y, oof_pred.to_numpy(), df)

    d_vs_f = {}
    for sess in ["suffix_1", "IMG_0740", "IMG_0733"]:
        dm = variant_d["folds"][sess]
        fm = folds[sess]
        d_vs_f[sess] = {
            "D_hip_swing_recall": dm["per_class_recall"]["hip_swing"],
            "F_hip_swing_recall": fm["per_class_recall"]["hip_swing"],
            "D_good_recall": dm["per_class_recall"]["good"],
            "F_good_recall": fm["per_class_recall"]["good"],
            "D_elbow_recall": dm["per_class_recall"]["elbow"],
            "F_elbow_recall": fm["per_class_recall"]["elbow"],
            "D_spine_recall": dm["per_class_recall"]["spine_shoulder"],
            "F_spine_recall": fm["per_class_recall"]["spine_shoulder"],
            "D_acc": dm["accuracy"],
            "F_acc": fm["accuracy"],
            "D_bal_acc": dm["balanced_accuracy"],
            "F_bal_acc": fm["balanced_accuracy"],
            "D_best_C": dm["best_C"],
            "F_best_C": fm["best_C"],
        }
    d_vs_f["pooled_3_phone_sessions"] = {
        "D_hip_swing_recall": variant_d["pooled_3_phone_sessions"]["per_class_recall"]["hip_swing"],
        "F_hip_swing_recall": pooled_phone["per_class_recall"]["hip_swing"],
        "D_good_recall": variant_d["pooled_3_phone_sessions"]["per_class_recall"]["good"],
        "F_good_recall": pooled_phone["per_class_recall"]["good"],
        "D_elbow_recall": variant_d["pooled_3_phone_sessions"]["per_class_recall"]["elbow"],
        "F_elbow_recall": pooled_phone["per_class_recall"]["elbow"],
        "D_spine_recall": variant_d["pooled_3_phone_sessions"]["per_class_recall"]["spine_shoulder"],
        "F_spine_recall": pooled_phone["per_class_recall"]["spine_shoulder"],
        "D_acc": variant_d["pooled_3_phone_sessions"]["accuracy"],
        "F_acc": pooled_phone["accuracy"],
        "D_bal_acc": variant_d["pooled_3_phone_sessions"]["balanced_accuracy"],
        "F_bal_acc": pooled_phone["balanced_accuracy"],
    }

    hashes_after = collect_hashes()
    assert hashes_before == hashes_after

    out = {
        "note": "Report-only Variant F (TASK 17). Do NOT pick a final model or fit an all-sessions model; state comparison without interpreting it as confirming the hypothesis.",
        "hashes_before": hashes_before,
        "hashes_after": hashes_after,
        "hashes_unchanged": hashes_before == hashes_after,
        "variant_F": {
            "description": "Variant D (15 features) plus max_torso_dev, mean_torso_dev, std_torso_dev (18 features), class_weight='balanced'",
            "n_features": len(FEATURE_NAMES_18),
            "features": FEATURE_NAMES_18,
            "class_weight": "balanced",
            "folds": folds,
            "pooled_3_phone_sessions": pooled_phone,
            "pooled_all_4_folds": pooled_all4,
        },
        "variant_D_vs_F_phone_comparison": d_vs_f,
    }
    (OUT_DIR / "task17_variant_f_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("hashes_unchanged:", hashes_before == hashes_after)
    print("\n=== VARIANT F (18 features, class_weight='balanced') ===")
    for sess in SESSIONS:
        fm = folds[sess]
        recs = ", ".join(
            f"{c}:ABSENT" if fm["per_class_recall"][c] is None else f"{c}:{fm['per_class_recall'][c]:.3f}"
            for c in CLASS_ORDER
        )
        print(
            f"  {sess:8s} (n={fm['n_rows']:3d}, maj={fm['majority_baseline_acc']:.3f} [{fm['majority_class']}], C={fm['best_C']:<4}, absent={fm['absent_classes']}): "
            f"acc={fm['accuracy']:.3f} bal_acc={fm['balanced_accuracy']:.3f} | {recs} | CM={fm['confusion_matrix']}"
        )
    print(
        f"  POOLED 3 phone (n={pooled_phone['n_rows']}, maj={pooled_phone['majority_baseline_acc']:.3f}): "
        f"acc={pooled_phone['accuracy']:.3f} bal_acc={pooled_phone['balanced_accuracy']:.3f} | "
        f"recalls={ {k: round(v,3) for k,v in pooled_phone['per_class_recall'].items()} } | CM={pooled_phone['confusion_matrix']}"
    )
    print(
        f"  POOLED all 4   (n={pooled_all4['n_rows']}, maj={pooled_all4['majority_baseline_acc']:.3f}): "
        f"acc={pooled_all4['accuracy']:.3f} bal_acc={pooled_all4['balanced_accuracy']:.3f} | "
        f"recalls={ {k: round(v,3) for k,v in pooled_all4['per_class_recall'].items()} } | CM={pooled_all4['confusion_matrix']}"
    )
    print("\n=== VARIANT D vs VARIANT F (Phone sessions) ===")
    for k, row in d_vs_f.items():
        print(f"  {k}: {row}")


if __name__ == "__main__":
    main()
