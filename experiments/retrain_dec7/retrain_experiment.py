#!/usr/bin/env python3
"""Separate retraining experiment (TASK 12): CSV-only leave-one-session-out + final fit.

Saves all outputs inside experiments/retrain_dec7/ without touching models/, data/, src/, ios/, docs/,
or notebooks/curl_classifier.ipynb.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
ML_PROJECT_DIR = Path("/Users/drsyed/Downloads/ML project ")

CLASS_ORDER = ["good", "elbow", "hip_swing", "spine_shoulder"]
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
TORSO_LEAN_FEATURES = ["max_torso_dev", "mean_torso_dev", "std_torso_dev"]
FEATURE_NAMES_19 = [f for f in FEATURE_NAMES_22 if f not in TORSO_LEAN_FEATURES]
CONTRA_FEATURES = [
    "min_contra_elbow_angle",
    "max_contra_elbow_angle",
    "mean_contra_elbow_angle",
    "max_contra_upper_arm_dev",
]
C_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]

ORIGINAL_MODEL_FILES = [
    REPO_ROOT / "models/curl_form_classifier.joblib",
    REPO_ROOT / "models/curl_form_classifier_meta.json",
    REPO_ROOT / "models/curl_good_reference.json",
    REPO_ROOT / "models/curl_score_model.joblib",
]

ORIGINAL_CSV_FILES = {
    "good": REPO_ROOT / "data/proper_curls_output/curls_dataset_reps.csv",
    "elbow": REPO_ROOT / "data/elbow_faulty_output/curls_dataset_reps.csv",
    "hip_swing": REPO_ROOT / "data/faulty_torso_hip_output/curls_dataset_reps.csv",
    "spine_shoulder": REPO_ROOT / "data/spine_shoulder_output_recovered/curls_dataset_reps.csv",
}

PHONE_SESSIONS = {
    "suffix_1": [
        ("good", ML_PROJECT_DIR / "Good reps/good_reps_1.csv"),
        ("elbow", ML_PROJECT_DIR / "Elbow flare /elbow_flare_1.csv"),
        ("hip_swing", ML_PROJECT_DIR / "Hip swing /hipswing_1.csv"),
        ("spine_shoulder", ML_PROJECT_DIR / "Spine:Shoulder /spine_sh_1.csv"),
    ],
    "IMG_0740": [
        ("good", ML_PROJECT_DIR / "Good reps/good_reps2_5reps.csv"),
        ("elbow", ML_PROJECT_DIR / "Elbow flare /elbow_flare2_ 5reps .csv"),
        ("hip_swing", ML_PROJECT_DIR / "Hip swing /hipswing_2_5reps.csv"),
        ("spine_shoulder", ML_PROJECT_DIR / "Spine:Shoulder /spine_sh2_5reps .csv"),
    ],
    "IMG_0733": [
        ("hip_swing", ML_PROJECT_DIR / "Hip swing /hipswing3_5reps .csv"),
        ("spine_shoulder", ML_PROJECT_DIR / "Spine:Shoulder /spine_sh3_5reps.csv"),
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_protected_hashes() -> dict[str, str]:
    hashes = {}
    for p in ORIGINAL_MODEL_FILES + list(ORIGINAL_CSV_FILES.values()):
        hashes[str(p.relative_to(REPO_ROOT))] = sha256_file(p)
    return hashes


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


def load_all_sessions() -> pd.DataFrame:
    frames = []

    # 1. Original (laptop export)
    for label_expected, csv_path in ORIGINAL_CSV_FILES.items():
        df = pd.read_csv(csv_path)
        if "discard_reason" not in df.columns:
            df["discard_reason"] = "clean"
        else:
            df["discard_reason"] = df["discard_reason"].fillna("clean")
        df.loc[df["video_label"] == "unlabeled", "video_label"] = "good"
        assert (df["video_label"] == label_expected).all()
        df = df[df["discard_reason"] != "ABORTED_RETURNED_TO_REST"].copy()
        df["session_id"] = "original"
        df["source_type"] = "laptop_export"
        df["label"] = df["video_label"]
        df["source_file"] = str(csv_path.relative_to(REPO_ROOT))
        df["arm_str"] = df["arm"].astype(str)
        df["arm"] = (df["arm_str"] == "right").astype(int)
        frames.append(df)

    # 2. Phone sessions
    for session_id, items in PHONE_SESSIONS.items():
        for label, csv_path in items:
            df = pd.read_csv(csv_path)
            # Duplicate "arm" column check: keep first "arm", drop "arm.1"
            if "arm.1" in df.columns:
                assert (df["arm"].astype(str) == df["arm.1"].astype(str)).all(), (
                    f"Duplicate arm mismatch in {csv_path}"
                )
                df = df.drop(columns=["arm.1"])
            # Confirm zero non-empty discard_reason
            non_empty_dr = int(df["discard_reason"].notna().sum()) if "discard_reason" in df.columns else 0
            assert non_empty_dr == 0, f"Unexpected discard_reason in {csv_path}"
            df["session_id"] = session_id
            df["source_type"] = "phone_export"
            df["label"] = label
            df["source_file"] = str(csv_path.relative_to(ML_PROJECT_DIR))
            df["arm_str"] = df["arm"].astype(str)
            df["arm"] = (df["arm_str"] == "right").astype(int)
            frames.append(df)

    keep_cols = [
        "session_id",
        "source_type",
        "label",
        "source_file",
        "rep_number",
        "arm_str",
        "start_time_sec",
        "end_time_sec",
    ] + FEATURE_NAMES_22
    combined = pd.concat(frames, ignore_index=True)[keep_cols].copy()
    return combined


def eval_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    present_classes = sorted(set(y_true))
    return {
        "n_rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1_4class": float(f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)),
        "macro_f1_present": float(f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0)),
        "confusion_matrix_labels": CLASS_ORDER,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cls: {
                "support": int(report[cls]["support"]),
                "precision": float(report[cls]["precision"]),
                "recall": float(report[cls]["recall"]),
                "f1": float(report[cls]["f1-score"]),
            }
            for cls in CLASS_ORDER
        },
    }


def tune_C_inner_loso(X_train: pd.DataFrame, y_train: pd.Series, sess_train: pd.Series) -> tuple[float, list[dict]]:
    logo = LeaveOneGroupOut()
    candidates = []
    for C in C_GRID:
        oof_pred = pd.Series(index=X_train.index, dtype=object)
        for tr_idx, va_idx in logo.split(X_train, y_train, sess_train):
            pipe = make_pipeline(C)
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof_pred.iloc[va_idx] = pipe.predict(X_train.iloc[va_idx])
        macro_f1 = float(f1_score(y_train, oof_pred, labels=CLASS_ORDER, average="macro", zero_division=0))
        acc = float(accuracy_score(y_train, oof_pred))
        candidates.append({"C": C, "inner_oof_macro_f1": macro_f1, "inner_oof_acc": acc})

    # Maximize inner_oof_macro_f1, tie-break by inner_oof_acc then closest to C=1.0
    best = max(candidates, key=lambda d: (round(d["inner_oof_macro_f1"], 12), round(d["inner_oof_acc"], 12), -abs(np.log10(d["C"]))))
    return float(best["C"]), candidates


def run_loso(
    df: pd.DataFrame,
    feature_cols: list[str],
    orig_model: Pipeline | None = None,
) -> dict:
    X = df[feature_cols].copy()
    y = df["label"].copy()
    groups = df["session_id"].copy()

    logo = LeaveOneGroupOut()
    session_order = ["original", "suffix_1", "IMG_0740", "IMG_0733"]

    folds = {}
    oof_tuned_pred = pd.Series(index=df.index, dtype=object)
    oof_fixed_pred = pd.Series(index=df.index, dtype=object)

    for held_out in session_order:
        test_mask = groups == held_out
        train_mask = ~test_mask

        X_tr, y_tr, s_tr = X.loc[train_mask], y.loc[train_mask], groups.loc[train_mask]
        X_te, y_te = X.loc[test_mask], y.loc[test_mask]

        best_C, inner_grid = tune_C_inner_loso(X_tr, y_tr, s_tr)
        pipe_tuned = make_pipeline(best_C)
        pipe_tuned.fit(X_tr, y_tr)
        pred_tuned = pipe_tuned.predict(X_te)
        oof_tuned_pred.loc[test_mask] = pred_tuned

        pipe_fixed = make_pipeline(1.0)
        pipe_fixed.fit(X_tr, y_tr)
        pred_fixed = pipe_fixed.predict(X_te)
        oof_fixed_pred.loc[test_mask] = pred_fixed

        # Count unique reps per source_file in test fold
        sub_te = df.loc[test_mask]
        unique_reps_sum = int(sub_te.groupby("source_file")["rep_number"].nunique().sum())

        fold_entry = {
            "held_out_session": held_out,
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "test_unique_rep_numbers": unique_reps_sum,
            "best_C": best_C,
            "inner_cv_grid": inner_grid,
            "retrained_tuned": eval_metrics(y_te, pred_tuned),
            "retrained_C1": eval_metrics(y_te, pred_fixed),
        }

        if orig_model is not None and held_out != "original":
            pred_orig = orig_model.predict(df.loc[test_mask, FEATURE_NAMES_22])
            fold_entry["original_v1"] = eval_metrics(y_te, pred_orig)
        else:
            fold_entry["original_v1"] = None

        folds[held_out] = fold_entry

    pooled_all_tuned = eval_metrics(y, oof_tuned_pred.to_numpy())
    pooled_all_fixed = eval_metrics(y, oof_fixed_pred.to_numpy())

    phone_mask = groups != "original"
    pooled_phone_tuned = eval_metrics(y.loc[phone_mask], oof_tuned_pred.loc[phone_mask].to_numpy())
    pooled_phone_fixed = eval_metrics(y.loc[phone_mask], oof_fixed_pred.loc[phone_mask].to_numpy())
    pooled_phone_orig = (
        eval_metrics(y.loc[phone_mask], orig_model.predict(df.loc[phone_mask, FEATURE_NAMES_22]))
        if orig_model is not None
        else None
    )

    return {
        "n_features": len(feature_cols),
        "features": feature_cols,
        "folds": folds,
        "pooled_all_4_sessions_tuned": pooled_all_tuned,
        "pooled_all_4_sessions_C1": pooled_all_fixed,
        "pooled_3_phone_sessions_tuned": pooled_phone_tuned,
        "pooled_3_phone_sessions_C1": pooled_phone_fixed,
        "pooled_3_phone_sessions_original_v1": pooled_phone_orig,
    }


def main() -> None:
    hashes_before = collect_protected_hashes()
    df = load_all_sessions()
    df.to_csv(OUT_DIR / "combined_sessions_dec7.csv", index=False)

    # Assertions: no non-feature leakage columns in X
    X_full = df[FEATURE_NAMES_22].copy()
    assert list(X_full.columns) == FEATURE_NAMES_22
    assert len(df) == 492, f"Expected 492 rows, got {len(df)}"

    # Session & NaN & FPS & feature shift summary
    session_summary = {}
    for sess in ["original", "suffix_1", "IMG_0740", "IMG_0733"]:
        sub = df[df["session_id"] == sess]
        fps_vals = (sub["rep_frames_count"] - 1) / sub["duration_sec"]
        contra_nan_mask = sub[CONTRA_FEATURES].isna().any(axis=1)
        nan_by_cls = sub.loc[contra_nan_mask, "label"].value_counts().to_dict()
        per_cls = {}
        for cls in CLASS_ORDER:
            csub = sub[sub["label"] == cls]
            if len(csub) == 0:
                per_cls[cls] = {"rows": 0}
            else:
                per_cls[cls] = {
                    "rows": int(len(csub)),
                    "unique_rep_numbers": int(csub.groupby("source_file")["rep_number"].nunique().sum()),
                    "duration_sec_mean": float(csub["duration_sec"].mean()),
                    "duration_sec_std": float(csub["duration_sec"].std()),
                    "rep_frames_count_mean": float(csub["rep_frames_count"].mean()),
                    "rep_frames_count_std": float(csub["rep_frames_count"].std()),
                }
        session_summary[sess] = {
            "source_type": str(sub["source_type"].iloc[0]),
            "total_rows": int(len(sub)),
            "contra_nan_rows": int(contra_nan_mask.sum()),
            "contra_nan_by_class": nan_by_cls,
            "fps_est_min": float(fps_vals.min()),
            "fps_est_median": float(fps_vals.median()),
            "fps_est_max": float(fps_vals.max()),
            "per_class": per_cls,
        }

    # Laptop vs Phone feature shifts per class (using z-shift relative to original class std)
    laptop_vs_phone = {}
    for cls in CLASS_ORDER:
        lap = df[(df["source_type"] == "laptop_export") & (df["label"] == cls)]
        phn = df[(df["source_type"] == "phone_export") & (df["label"] == cls)]
        shifts = {}
        for feat in FEATURE_NAMES_22:
            if feat == "arm":
                continue
            lm, ls = float(lap[feat].mean()), float(lap[feat].std())
            pm, ps = float(phn[feat].mean()), float(phn[feat].std())
            z = (pm - lm) / ls if ls > 0 else 0.0
            shifts[feat] = {
                "laptop_mean": lm,
                "laptop_std": ls,
                "phone_mean": pm,
                "phone_std": ps,
                "shift_in_laptop_sd": float(z),
            }
        # Top shifted features by |z|
        top_shifted = sorted(shifts.items(), key=lambda kv: abs(kv[1]["shift_in_laptop_sd"]), reverse=True)
        laptop_vs_phone[cls] = {
            "n_laptop": int(len(lap)),
            "n_phone": int(len(phn)),
            "top_8_shifted": [{ "feature": k, **v } for k, v in top_shifted[:8]],
            "all_features": shifts,
        }

    orig_model = joblib.load(REPO_ROOT / "models/curl_form_classifier.joblib")

    # Step 2: 22-feature LOSO
    step2 = run_loso(df, FEATURE_NAMES_22, orig_model=orig_model)

    # Step 3: 19-feature (no torso-lean) report-only LOSO
    step3 = run_loso(df, FEATURE_NAMES_19, orig_model=None)

    # Step 4: Final model on ALL sessions using Step 2 (22 features) LOSO tuning ONLY
    final_C, final_cv_grid = tune_C_inner_loso(df[FEATURE_NAMES_22], df["label"], df["session_id"])
    final_pipe = make_pipeline(final_C)
    final_pipe.fit(df[FEATURE_NAMES_22], df["label"])

    model_out = OUT_DIR / "curl_form_classifier_retrained_dec7.joblib"
    meta_out = OUT_DIR / "curl_form_classifier_retrained_dec7_meta.json"
    joblib.dump(final_pipe, model_out)

    meta = {
        "experiment_note": "Separate CSV-only retraining experiment (TASK 12). This final model fit on all 4 sessions has NO independent test accuracy of its own; leave-one-session-out numbers in results_report.json are the only evidence.",
        "feature_names": FEATURE_NAMES_22,
        "class_names": final_pipe.classes_.tolist(),
        "best_C_from_outer_loso_cv": final_C,
        "outer_loso_cv_grid": final_cv_grid,
        "n_training_rows": int(len(df)),
        "rows_per_session": {k: int(v) for k, v in df["session_id"].value_counts().items()},
        "rows_per_class": {k: int(v) for k, v in df["label"].value_counts().items()},
        "sklearn_version": sklearn.__version__,
        "date": date.today().isoformat(),
    }
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    hashes_after = collect_protected_hashes()
    assert hashes_before == hashes_after, "Protected file hashes changed!"

    full_report = {
        "hashes_before": hashes_before,
        "hashes_after": hashes_after,
        "hashes_unchanged": hashes_before == hashes_after,
        "session_summary": session_summary,
        "laptop_vs_phone_shifts": laptop_vs_phone,
        "step2_loso_22_features": step2,
        "step3_loso_19_features_no_torso_report_only": step3,
        "step4_final_all_sessions_meta": meta,
    }
    (OUT_DIR / "results_report.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    # Print crisp terminal summary
    print("=== HASH CHECK ===")
    print("hashes_before == hashes_after:", hashes_before == hashes_after)
    print("\n=== STEP 2: 22-FEATURE LOSO SUMMARY ===")
    for s in ["original", "suffix_1", "IMG_0740", "IMG_0733"]:
        f = step2["folds"][s]
        rt = f["retrained_tuned"]
        r1 = f["retrained_C1"]
        ov = f["original_v1"]
        ov_str = f"{ov['accuracy']:.3f} ({ov['n_rows']}r)" if ov else "SKIPPED (train set)"
        print(
            f"  Held-out {s:8s} (n={rt['n_rows']:3d}, uniq_rep={f['test_unique_rep_numbers']:3d}) | "
            f"tuned C={f['best_C']:<4} acc={rt['accuracy']:.3f} macroF1_present={rt['macro_f1_present']:.3f} | "
            f"C=1.0 acc={r1['accuracy']:.3f} | Orig v1={ov_str}"
        )
    print("  Pooled 3 phone sessions (n=125):")
    print(f"    Retrained tuned: acc={step2['pooled_3_phone_sessions_tuned']['accuracy']:.3f}, macroF1={step2['pooled_3_phone_sessions_tuned']['macro_f1_4class']:.3f}")
    print(f"    Retrained C=1.0: acc={step2['pooled_3_phone_sessions_C1']['accuracy']:.3f}, macroF1={step2['pooled_3_phone_sessions_C1']['macro_f1_4class']:.3f}")
    print(f"    Original v1    : acc={step2['pooled_3_phone_sessions_original_v1']['accuracy']:.3f}, macroF1={step2['pooled_3_phone_sessions_original_v1']['macro_f1_4class']:.3f}")

    print("\n=== STEP 3: 19-FEATURE (NO TORSO-LEAN) REPORT-ONLY SUMMARY ===")
    for s in ["original", "suffix_1", "IMG_0740", "IMG_0733"]:
        f = step3["folds"][s]
        rt = f["retrained_tuned"]
        print(
            f"  Held-out {s:8s} (n={rt['n_rows']:3d}) | "
            f"tuned C={f['best_C']:<4} acc={rt['accuracy']:.3f} macroF1_present={rt['macro_f1_present']:.3f} | "
            f"C=1.0 acc={f['retrained_C1']['accuracy']:.3f}"
        )
    print(f"  Pooled 3 phone sessions (tuned): acc={step3['pooled_3_phone_sessions_tuned']['accuracy']:.3f}, macroF1={step3['pooled_3_phone_sessions_tuned']['macro_f1_4class']:.3f}")
    print(f"\n=== STEP 4: FINAL MODEL ===")
    print(f"  Final C (from Step 2 4-fold LOSO only): {final_C}")
    print(f"  Saved: {model_out.relative_to(REPO_ROOT)} ({len(df)} rows)")


if __name__ == "__main__":
    main()
