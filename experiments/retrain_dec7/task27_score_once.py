#!/usr/bin/env python3
"""TASK 27 Part B (score once): Verify frozen SHA-256 checksums and score 4 models on new CSV.

Reads:
  - /Users/drsyed/Downloads/curlcoach_results_1796662621.csv
  - models/curl_form_classifier.joblib (+ _meta.json)
  - experiments/retrain_dec7/candidate_d15.joblib (+ _meta.json)
  - experiments/retrain_dec7/candidate_d15_all5.joblib (+ _meta.json)
  - experiments/retrain_dec7/candidate_d15_elbow025.joblib (+ _meta.json)

Writes:
  - experiments/retrain_dec7/task27_predictions.csv
  - experiments/retrain_dec7/task27_report.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
COMBINED_5_CSV = OUT_DIR / "combined_5sessions.csv"
NEW_CSV = Path("/Users/drsyed/Downloads/curlcoach_results_1796662621.csv")

CLASS_ORDER = ["good", "elbow", "hip_swing", "spine_shoulder"]

PROTECTED_FILES = [
    REPO_ROOT / "models/curl_form_classifier.joblib",
    REPO_ROOT / "models/curl_form_classifier_meta.json",
    REPO_ROOT / "models/curl_good_reference.json",
    REPO_ROOT / "models/curl_score_model.joblib",
    OUT_DIR / "candidate_d15.joblib",
    OUT_DIR / "candidate_d15_all5.joblib",
    OUT_DIR / "candidate_d15_elbow025.joblib",
    OUT_DIR / "combined_sessions_dec7.csv",
    COMBINED_5_CSV,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def map_label(rep_number: int) -> str:
    if 1 <= rep_number <= 5:
        return "good"
    if 6 <= rep_number <= 10:
        return "elbow"
    if 11 <= rep_number <= 15:
        return "spine_shoulder"
    if 16 <= rep_number <= 20:
        return "hip_swing"
    raise ValueError(f"Unexpected rep_number: {rep_number}")


def main() -> None:
    hashes_before = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}

    # Step 3: Verify SHA-256 of elbow025 joblib, combined_5sessions.csv, and new CSV against candidate_d15_elbow025_meta.json
    meta_e025 = json.loads((OUT_DIR / "candidate_d15_elbow025_meta.json").read_text(encoding="utf-8"))
    meta_all5 = json.loads((OUT_DIR / "candidate_d15_all5_meta.json").read_text(encoding="utf-8"))

    actual_sha_e025 = sha256_file(OUT_DIR / "candidate_d15_elbow025.joblib")
    actual_sha_comb5 = sha256_file(COMBINED_5_CSV)
    actual_sha_new = sha256_file(NEW_CSV)
    actual_sha_all5 = sha256_file(OUT_DIR / "candidate_d15_all5.joblib")

    assert actual_sha_e025 == meta_e025["sha256_joblib"], f"elbow025 joblib hash mismatch: {actual_sha_e025}"
    assert actual_sha_comb5 == meta_e025["sha256_combined_5sessions_csv"], f"comb5 hash mismatch: {actual_sha_comb5}"
    assert actual_sha_new == meta_e025["sha256_new_csv"], f"new CSV hash mismatch: {actual_sha_new}"
    assert actual_sha_all5 == meta_all5["sha256_joblib"], f"all5 joblib hash mismatch: {actual_sha_all5}"

    # Step 4: Load new CSV and assign labels by rep_number
    df = pd.read_csv(NEW_CSV)
    assert len(df) == 40
    if "arm.1" in df.columns:
        assert (df["arm"] == df["arm.1"]).all()
        df = df.drop(columns=["arm.1"])

    df["arm_str"] = df["arm"].astype(str)
    df["arm"] = (df["arm_str"] == "right").astype(int)
    df["true_class"] = df["rep_number"].astype(int).map(map_label)

    models_spec = [
        ("original", REPO_ROOT / "models/curl_form_classifier.joblib", REPO_ROOT / "models/curl_form_classifier_meta.json"),
        ("candidate_d15", OUT_DIR / "candidate_d15.joblib", OUT_DIR / "candidate_d15_meta.json"),
        ("candidate_d15_all5", OUT_DIR / "candidate_d15_all5.joblib", OUT_DIR / "candidate_d15_all5_meta.json"),
        ("candidate_d15_elbow025", OUT_DIR / "candidate_d15_elbow025.joblib", OUT_DIR / "candidate_d15_elbow025_meta.json"),
    ]

    pred_df = df[["rep_number", "arm_str", "true_class", "predicted_class"]].rename(
        columns={"arm_str": "arm", "predicted_class": "csv_embedded_predicted_class"}
    ).copy()

    y_true = df["true_class"].to_numpy()
    results = {}

    for mname, model_path, meta_path in models_spec:
        model = joblib.load(model_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        feats = list(meta["feature_names"])
        assert list(model.classes_) == list(meta["class_names"]), f"class_names mismatch for {mname}"

        X = df[feats].copy()
        preds = model.predict(X)
        probs = model.predict_proba(X)
        classes = list(model.classes_)

        pred_df[f"{mname}_pred"] = preds
        for cls in CLASS_ORDER:
            idx = classes.index(cls)
            pred_df[f"{mname}_prob_{cls}"] = probs[:, idx]

        n_correct = int((preds == y_true).sum())
        acc = float(accuracy_score(y_true, preds))
        bal_acc = float(balanced_accuracy_score(y_true, preds))
        recs = recall_score(y_true, preds, labels=CLASS_ORDER, average=None, zero_division=0)
        cm = confusion_matrix(y_true, preds, labels=CLASS_ORDER).tolist()

        by_arm = {}
        for arm_name in ["left", "right"]:
            mask = df["arm_str"].to_numpy() == arm_name
            arm_corr = int((preds[mask] == y_true[mask]).sum())
            arm_n = int(mask.sum())
            by_arm[arm_name] = {
                "n_correct": arm_corr,
                "n_total": arm_n,
                "accuracy": float(arm_corr / arm_n),
            }

        per_class_recall = {}
        for c, r in zip(CLASS_ORDER, recs):
            c_mask = y_true == c
            c_corr = int((preds[c_mask] == y_true[c_mask]).sum())
            c_n = int(c_mask.sum())
            per_class_recall[c] = {
                "n_correct": c_corr,
                "n_total": c_n,
                "recall": float(r),
            }

        results[mname] = {
            "model_path": str(model_path.relative_to(REPO_ROOT)),
            "n_features": len(feats),
            "n_correct": n_correct,
            "n_total": int(len(y_true)),
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "per_class_recall": per_class_recall,
            "confusion_matrix_labels": CLASS_ORDER,
            "confusion_matrix": cm,
            "accuracy_by_arm": by_arm,
        }

    # Step 7: Pre-registered PASS/FAIL rule
    diff_rows = results["candidate_d15_elbow025"]["n_correct"] - results["candidate_d15_all5"]["n_correct"]
    elbow025_elbow_correct = results["candidate_d15_elbow025"]["per_class_recall"]["elbow"]["n_correct"]
    elbow025_elbow_total = results["candidate_d15_elbow025"]["per_class_recall"]["elbow"]["n_total"]
    rule_pass = bool(diff_rows >= 4 and elbow025_elbow_correct >= 8)

    report = {
        "new_csv_path": str(NEW_CSV),
        "sha256_checks": {
            "candidate_d15_elbow025_joblib": actual_sha_e025,
            "candidate_d15_all5_joblib": actual_sha_all5,
            "combined_5sessions_csv": actual_sha_comb5,
            "new_csv": actual_sha_new,
            "all_matched_meta": True,
        },
        "label_mapping": {
            "1-5": "good",
            "6-10": "elbow",
            "11-15": "spine_shoulder",
            "16-20": "hip_swing",
        },
        "models": results,
        "pre_registered_rule": {
            "definition": "PASS iff (elbow025_correct - all5_correct) >= 4 AND elbow025_elbow_recall >= 8/10",
            "elbow025_n_correct": results["candidate_d15_elbow025"]["n_correct"],
            "all5_n_correct": results["candidate_d15_all5"]["n_correct"],
            "elbow025_minus_all5_rows": int(diff_rows),
            "elbow025_elbow_recall_n": f"{elbow025_elbow_correct}/{elbow025_elbow_total}",
            "elbow025_elbow_recall": results["candidate_d15_elbow025"]["per_class_recall"]["elbow"]["recall"],
            "verdict": "PASS" if rule_pass else "FAIL",
        },
    }

    pred_path = OUT_DIR / "task27_predictions.csv"
    report_path = OUT_DIR / "task27_report.json"
    pred_df.to_csv(pred_path, index=False)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    hashes_after = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}
    assert hashes_before == hashes_after

    print("sha256_checks_passed:", True)
    print("protected_files_unchanged:", hashes_before == hashes_after)
    for mname, res in results.items():
        recs_str = ", ".join(f"{c}={res['per_class_recall'][c]['n_correct']}/{res['per_class_recall'][c]['n_total']}" for c in CLASS_ORDER)
        arms_str = f"L={res['accuracy_by_arm']['left']['n_correct']}/{res['accuracy_by_arm']['left']['n_total']}, R={res['accuracy_by_arm']['right']['n_correct']}/{res['accuracy_by_arm']['right']['n_total']}"
        print(f"{mname:20s}: acc={res['n_correct']}/{res['n_total']} ({res['accuracy']:.3f}) | {arms_str} | {recs_str} | CM={res['confusion_matrix']}")
    print("PRE-REGISTERED RULE:", json.dumps(report["pre_registered_rule"]))


if __name__ == "__main__":
    main()
