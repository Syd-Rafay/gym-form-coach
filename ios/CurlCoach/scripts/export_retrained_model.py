#!/usr/bin/env python3
"""Export frozen candidate_d15_elbow025.joblib to CurlCoach JSON format and create Stage 2 20-row parity fixture.

Reads candidate_d15_elbow025.joblib, candidate_d15_elbow025_meta.json, and combined_5sessions.csv
from the read-only retrain-sessions worktree (without modifying anything there).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

EXPECTED_JOBLIB_SHA256 = "2bf0fb643219be2712f4a4c3ca608be92b7c684c5384ed9e90fe9f6d23f780f8"

RETRAIN_DIR = Path("/Users/drsyed/Downloads/CPP_file/AI/gym-form-coach-retrain-sessions/experiments/retrain_dec7")
IOS_COACH_DIR = Path(__file__).resolve().parents[1]
EXPORT_JSON = IOS_COACH_DIR / "CurlCoach/Resources/candidate_d15_elbow025_export.json"
PARITY_FIXTURE_JSON = IOS_COACH_DIR / "LocalPackages/CurlCoachKit/Tests/CurlCoachKitTests/Fixtures/stage2_parity_20rows.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pure_python_predict(row: dict[str, str], export_doc: dict) -> tuple[str, list[float]]:
    names = export_doc["feature_names"]
    medians = export_doc["preprocessing"]["imputer_statistics"]
    means = export_doc["preprocessing"]["standard_scaler"]["mean"]
    scales = export_doc["preprocessing"]["standard_scaler"]["scale"]
    classes = export_doc["classifier"]["classes"]
    coefs = export_doc["classifier"]["coefficients"]
    intercepts = export_doc["classifier"]["intercepts"]

    z_vec: list[float] = []
    for idx, name in enumerate(names):
        raw = (row.get(name) or "").strip()
        if name == "arm":
            low = raw.lower()
            if low in ("left", "0"):
                val = 0.0
            elif low in ("right", "1"):
                val = 1.0
            else:
                raise ValueError(f"Unexpected arm: {raw!r}")
        else:
            if raw == "" or raw.lower() == "nan" or raw.lower() == "none":
                val = float(medians[idx])
            else:
                parsed = float(raw)
                val = float(parsed) if math.isfinite(parsed) else float(medians[idx])
        z_vec.append((val - means[idx]) / scales[idx])

    logits = [
        intercepts[c] + sum(coefs[c][j] * z_vec[j] for j in range(len(names)))
        for c in range(len(classes))
    ]
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    denom = sum(exps)
    probs = [e / denom for e in exps]
    best = max(range(len(classes)), key=probs.__getitem__)
    return classes[best], probs


def main() -> None:
    joblib_path = RETRAIN_DIR / "candidate_d15_elbow025.joblib"
    meta_path = RETRAIN_DIR / "candidate_d15_elbow025_meta.json"
    comb5_path = RETRAIN_DIR / "combined_5sessions.csv"

    actual_sha = sha256_file(joblib_path)
    if actual_sha != EXPECTED_JOBLIB_SHA256:
        raise RuntimeError(f"SHA-256 mismatch: expected {EXPECTED_JOBLIB_SHA256}, got {actual_sha}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pipe = joblib.load(joblib_path)

    feature_names = list(meta["feature_names"])
    assert len(feature_names) == 15

    imputer = pipe.named_steps["imputer"]
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]

    classes = clf.classes_.tolist()
    assert classes == meta["class_names"]

    export_doc = {
        "format": "gym-form-coach-sklearn-pipeline-export-v1",
        "model_id": "candidate_d15_elbow025",
        "display_name": "Retrained (experimental)",
        "source_model_path": "experiments/retrain_dec7/candidate_d15_elbow025.joblib",
        "source_model_sha256": actual_sha,
        "sklearn_version": meta["sklearn_version"],
        "pipeline_steps": [
            {
                "name": "imputer",
                "estimator": "SimpleImputer",
                "module": type(imputer).__module__,
                "parameters": {
                    "missing_values": "NaN",
                    "strategy": str(imputer.strategy),
                },
            },
            {
                "name": "scaler",
                "estimator": "StandardScaler",
                "module": type(scaler).__module__,
                "parameters": {
                    "with_mean": bool(scaler.with_mean),
                    "with_std": bool(scaler.with_std),
                },
            },
            {
                "name": "clf",
                "estimator": "LogisticRegression",
                "module": type(clf).__module__,
                "parameters": {
                    "C": float(clf.C),
                    "class_weight": {str(k): float(v) for k, v in clf.class_weight.items()}
                    if isinstance(clf.class_weight, dict)
                    else str(clf.class_weight),
                    "fit_intercept": bool(clf.fit_intercept),
                    "max_iter": int(clf.max_iter),
                    "random_state": int(clf.random_state),
                    "solver": str(clf.solver),
                },
            },
        ],
        "feature_names": feature_names,
        "class_order": classes,
        "preprocessing": {
            "imputer": {
                "strategy": str(imputer.strategy),
                "missing_values": "NaN",
                "n_features_in": len(feature_names),
                "feature_names_in": feature_names,
            },
            "imputer_statistics": [float(v) for v in imputer.statistics_.tolist()],
            "standard_scaler": {
                "with_mean": bool(scaler.with_mean),
                "with_std": bool(scaler.with_std),
                "mean": [float(v) for v in scaler.mean_.tolist()],
                "variance": [float(v) for v in scaler.var_.tolist()],
                "scale": [float(v) for v in scaler.scale_.tolist()],
                "n_samples_seen": float(scaler.n_samples_seen_),
                "n_features_in": len(feature_names),
                "feature_names_in": feature_names,
            },
        },
        "classifier": {
            "estimator": "sklearn.linear_model.LogisticRegression",
            "classes": classes,
            "coefficients": [[float(x) for x in row] for row in clf.coef_.tolist()],
            "intercepts": [float(x) for x in clf.intercept_.tolist()],
            "n_iter": [int(x) for x in clf.n_iter_.tolist()],
            "n_features_in": len(feature_names),
            "feature_names_in": feature_names,
        },
        "probability_formula": {
            "method": "multinomial softmax (4 classes)",
            "decision_score": "z_k = intercept_k + sum_j(coef[k][j] * ((imputed_x[j] - scaler_mean[j]) / scaler_scale[j]))",
            "probability": "P(class=k|x) = exp(z_k - max(z)) / sum_c(exp(z_c - max(z)))",
            "predicted_class": "class_order[argmax_k(P(class=k|x))]",
        },
    }

    EXPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_JSON.write_text(json.dumps(export_doc, indent=2) + "\n", encoding="utf-8")

    # Verify full 531-row math parity against sklearn pipeline
    df = pd.read_csv(comb5_path)
    X_all = df[feature_names].copy()
    sk_preds = pipe.predict(X_all)
    sk_probs = pipe.predict_proba(X_all)

    max_diff = 0.0
    mismatches = 0
    for i in range(len(df)):
        row_dict = {f: ("" if pd.isna(df.loc[i, f]) else repr(float(df.loc[i, f]))) for f in feature_names}
        row_dict["arm"] = str(df.loc[i, "arm_str"])
        py_cls, py_probs = pure_python_predict(row_dict, export_doc)
        if py_cls != sk_preds[i]:
            mismatches += 1
        diff = max(abs(py_probs[c] - float(sk_probs[i, c])) for c in range(len(classes)))
        max_diff = max(max_diff, diff)

    assert mismatches == 0, f"Class mismatches: {mismatches}"
    assert max_diff < 1e-12, f"Max diff too high: {max_diff}"

    # Build deterministic 20-row parity fixture from combined_5sessions.csv (covering all 4 classes,
    # both arms, multiple sessions, and NaN contralateral rows)
    chosen_indices = [
        0, 1, 100, 150,          # original good
        200, 220, 240,           # original elbow
        260, 280, 300,           # original hip_swing
        317, 328,                # original spine_shoulder (328 has NaN contra features!)
        367, 377, 397, 425,      # suffix_1 (425 has NaN contra features!)
        433, 443,                # IMG_0740
        472, 482,                # IMG_0733
    ]
    assert len(chosen_indices) == 20
    fixture_rows = []
    for idx in chosen_indices:
        row_map = {
            f: ("" if pd.isna(df.loc[idx, f]) else str(df.loc[idx, f]))
            for f in feature_names
        }
        row_map["arm"] = str(df.loc[idx, "arm_str"])
        fixture_rows.append(
            {
                "combined_index": int(idx),
                "session_id": str(df.loc[idx, "session_id"]),
                "rep_number": int(df.loc[idx, "rep_number"]),
                "arm_str": str(df.loc[idx, "arm_str"]),
                "row": row_map,
                "sklearn_predicted_class": str(sk_preds[idx]),
                "sklearn_probabilities": [float(sk_probs[idx, c]) for c in range(len(classes))],
            }
        )

    PARITY_FIXTURE_JSON.parent.mkdir(parents=True, exist_ok=True)
    PARITY_FIXTURE_JSON.write_text(
        json.dumps(
            {
                "source_csv": "experiments/retrain_dec7/combined_5sessions.csv",
                "model_id": "candidate_d15_elbow025",
                "class_order": classes,
                "rows": fixture_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"sha256 verified: {actual_sha}")
    print(f"exported: {EXPORT_JSON}")
    print(f"531-row Python-vs-sklearn max_prob_diff={max_diff:.3e}, class_mismatches={mismatches}")
    print(f"20-row parity fixture: {PARITY_FIXTURE_JSON}")


if __name__ == "__main__":
    main()
