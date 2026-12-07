#!/usr/bin/env python3
"""TASK 27 Part A (freeze control before any scoring): Train candidate_d15_all5.

Reuses task26_freeze_elbow025.py method exactly with ELBOW_FACTOR = 1.0 on all 531 rows
of experiments/retrain_dec7/combined_5sessions.csv.
Does NOT run predict or predict_proba on any CSV. Does NOT touch models/.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
COMBINED_5_CSV = OUT_DIR / "combined_5sessions.csv"
CANDIDATE_D15_META = OUT_DIR / "candidate_d15_meta.json"
NEW_CSV = Path("/Users/drsyed/Downloads/curlcoach_results_1796662621.csv")

MODEL_PATH = OUT_DIR / "candidate_d15_all5.joblib"
META_PATH = OUT_DIR / "candidate_d15_all5_meta.json"

ELBOW_FACTOR = 1.0
C_VALUE = 0.1

PROTECTED_FILES = [
    REPO_ROOT / "models/curl_form_classifier.joblib",
    REPO_ROOT / "models/curl_form_classifier_meta.json",
    REPO_ROOT / "models/curl_good_reference.json",
    REPO_ROOT / "models/curl_score_model.joblib",
    OUT_DIR / "candidate_d15.joblib",
    OUT_DIR / "candidate_d15_elbow025.joblib",
    OUT_DIR / "candidate_d15_elbow025_meta.json",
    OUT_DIR / "combined_sessions_dec7.csv",
    COMBINED_5_CSV,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    hashes_before = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}

    comb5 = pd.read_csv(COMBINED_5_CSV)
    assert len(comb5) == 531, f"Expected 531 rows in combined_5sessions.csv, got {len(comb5)}"

    cand_d15_meta = json.loads(CANDIDATE_D15_META.read_text(encoding="utf-8"))
    feats15 = list(cand_d15_meta["feature_names"])
    assert len(feats15) == 15

    X_tr = comb5[feats15].copy()
    y_tr = comb5["label"].copy()

    classes = np.array(sorted(y_tr.unique()))
    bal_w = compute_class_weight("balanced", classes=classes, y=y_tr)
    cw = {c: float(w) for c, w in zip(classes, bal_w)}
    cw["elbow"] *= ELBOW_FACTOR

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="lbfgs", C=C_VALUE, class_weight=cw, max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)

    # Confirm exact equivalence to class_weight="balanced" when factor == 1.0 (fit check only, no scoring)
    pipe_bal = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="lbfgs", C=C_VALUE, class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    pipe_bal.fit(X_tr, y_tr)
    assert np.allclose(pipe.named_steps["clf"].coef_, pipe_bal.named_steps["clf"].coef_, atol=1e-12)

    joblib.dump(pipe, MODEL_PATH)

    sha_joblib = sha256_file(MODEL_PATH)
    sha_comb5 = sha256_file(COMBINED_5_CSV)
    sha_new_csv = sha256_file(NEW_CSV)
    timestamp = datetime.now().astimezone().isoformat()
    git_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()

    meta = {
        "name": "candidate_d15_all5",
        "note": "TASK 27 Part A frozen control model fitted on all 531 rows of combined_5sessions.csv with elbow_factor=1.0 before any scoring.",
        "elbow_factor": ELBOW_FACTOR,
        "C": C_VALUE,
        "class_weight_method": "compute_class_weight('balanced') then cw['elbow'] *= 1.0",
        "computed_class_weights": cw,
        "feature_names": feats15,
        "class_names": pipe.classes_.tolist(),
        "training_sessions": ["original", "suffix_1", "IMG_0740", "IMG_0733", "fresh_1"],
        "n_training_rows": int(len(comb5)),
        "rows_per_session": {k: int(v) for k, v in comb5["session_id"].value_counts().items()},
        "rows_per_class": {k: int(v) for k, v in comb5["label"].value_counts().items()},
        "sha256_joblib": sha_joblib,
        "sha256_combined_5sessions_csv": sha_comb5,
        "new_csv_path": str(NEW_CSV),
        "sha256_new_csv": sha_new_csv,
        "timestamp": timestamp,
        "git_commit_before_task27_part_a": git_commit,
        "sklearn_version": sklearn.__version__,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    hashes_after = {str(p.relative_to(REPO_ROOT)): sha256_file(p) for p in PROTECTED_FILES}
    assert hashes_before == hashes_after

    print("protected_files_unchanged:", hashes_before == hashes_after)
    print("sha256_joblib:", sha_joblib)
    print("sha256_combined_5sessions_csv:", sha_comb5)
    print("sha256_new_csv:", sha_new_csv)
    print("timestamp:", timestamp)


if __name__ == "__main__":
    main()
