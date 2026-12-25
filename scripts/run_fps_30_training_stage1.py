#!/usr/bin/env python3
"""Stage 1 of exploratory 30 fps training experiment (no video processing).

Models:
  A:  Frozen original model (models/curl_form_classifier.joblib, 22 features)
  B1: Features rebuilt from every 2nd row of saved 60 fps training angles.csv,
      re-filtered at 30 Hz with filter_csv(cutoff_hz=6.0, order=4), using saved
      60 fps angles_reps.csv boundaries (22 features)
  C:  Original 60 fps training rows without rep_frames_count (21 features)

Usage:
  .venv/bin/python scripts/run_fps_30_training_stage1.py --build-only
  .venv/bin/python scripts/run_fps_30_training_stage1.py --score-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.batch.aggregation import extract_rep_features_from_csvs
from src.recording.filter import filter_csv


TRAIN_SPECS = [
    (
        "proper_curls.mov",
        "good",
        "data/proper_curls_output/intermediate/proper_curls",
        "data/proper_curls_output/curls_dataset_reps.csv",
    ),
    (
        "elbow_faulty.mov",
        "elbow",
        "data/elbow_faulty_output/intermediate/elbow_faulty",
        "data/elbow_faulty_output/curls_dataset_reps.csv",
    ),
    (
        "faulty_torso_hip.mov",
        "hip_swing",
        "data/faulty_torso_hip_output/intermediate/faulty_torso_hip",
        "data/faulty_torso_hip_output/curls_dataset_reps.csv",
    ),
    (
        "spine_shoulder.mov",
        "spine_shoulder",
        "data/spine_shoulder_output_recovered/intermediate/spine_shoulder",
        "data/spine_shoulder_output_recovered/curls_dataset_reps.csv",
    ),
]

TEST_SPECS = [
    ("Test 1", "testing_curls2", "good"),
    ("Test 2", "testing_curls", "good"),
    ("Test 3", "my_curls", "good"),
    ("Test 4", "without_weights", "good"),
    ("Test 5", "without_weights2", "good"),
    ("Test 8", "swing2", "hip_swing"),
]

MODEL_A_PATH = REPO_ROOT / "models" / "curl_form_classifier.joblib"
MODEL_A_META = REPO_ROOT / "models" / "curl_form_classifier_meta.json"
OUT_DIR = REPO_ROOT / "experiments" / "fps_30_training"
MODEL_B1_PATH = OUT_DIR / "model_b1_30fps_subsampled.joblib"
MODEL_B1_META = OUT_DIR / "model_b1_30fps_subsampled_meta.json"
MODEL_C_PATH = OUT_DIR / "model_c_no_rep_frames.joblib"
MODEL_C_META = OUT_DIR / "model_c_no_rep_frames_meta.json"
TRAIN_B1_CSV = OUT_DIR / "train_b1_30fps_subsampled.csv"
CONTROLS_JSON = OUT_DIR / "controls_report.json"
SCORES_JSON = OUT_DIR / "stage1_scores.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])


def prep_df(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    d = df.copy()
    if "discard_reason" in d.columns:
        r = d["discard_reason"].fillna("").astype(str).str.strip().str.upper()
        d = d.loc[r != "ABORTED_RETURNED_TO_REST"].copy().reset_index(drop=True)
    d["arm"] = (
        d["arm"].astype(str).str.lower().str.strip().map(lambda v: 1 if v in ("right", "1") else 0)
    )
    for col in feature_names:
        if col != "arm" and col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    return d


def rebuild_training_features(step: int, feature_names: List[str]) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for vname, lbl, idir, _ in TRAIN_SPECS:
            raw_p = REPO_ROOT / idir / "angles.csv"
            reps_p = REPO_ROOT / idir / "angles_reps.csv"
            if step == 1:
                in_raw = raw_p
            else:
                df_raw = pd.read_csv(raw_p)
                in_raw = tmp_p / f"{lbl}_step{step}_raw.csv"
                df_raw.iloc[::step].to_csv(in_raw, index=False)
            flt_p = tmp_p / f"{lbl}_step{step}_flt.csv"
            filter_csv(str(in_raw), str(flt_p), cutoff_hz=6.0, order=4)
            recs = extract_rep_features_from_csvs(
                str(flt_p), str(reps_p), source_video=vname, video_label=lbl
            )
            records.extend(recs)
    return prep_df(pd.DataFrame(records), feature_names)


def load_test_dfs(feature_names: List[str]) -> Dict[str, Dict[str, pd.DataFrame]]:
    out: Dict[str, Dict[str, pd.DataFrame]] = {"60fps": {}, "30fps": {}}
    for session, stem, lbl in TEST_SPECS:
        for fps_key, sub in (("60fps", "fps60_all_frames"), ("30fps", "fps30_every_2nd")):
            p = REPO_ROOT / "data" / "fps_60_vs_30_output" / stem / sub / "curls_dataset_reps.csv"
            df = prep_df(pd.read_csv(p), feature_names)
            df["video_label"] = lbl
            out[fps_key][session] = df
    return out


def run_build() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_a = json.load(MODEL_A_META.open("r", encoding="utf-8"))
    f22: List[str] = meta_a["feature_names"]
    f21: List[str] = [f for f in f22 if f != "rep_frames_count"]

    df_orig = prep_df(
        pd.concat([pd.read_csv(REPO_ROOT / s[3]) for s in TRAIN_SPECS], ignore_index=True),
        f22,
    )
    df_reb60 = rebuild_training_features(step=1, feature_names=f22)

    # Control 1: exact 367-row reproduction
    diff_cells = 0
    max_abs = 0.0
    if len(df_orig) == 367 and len(df_reb60) == 367:
        for col in f22:
            a = df_orig[col].to_numpy(dtype=float)
            b = df_reb60[col].to_numpy(dtype=float)
            same_nan = np.isnan(a) & np.isnan(b)
            d = np.where(same_nan, 0.0, np.abs(a - b))
            n_d = int(np.sum(np.isnan(d) | (d > 1e-9)))
            if n_d:
                diff_cells += n_d
                max_abs = max(max_abs, float(np.nanmax(d)))
    ctrl1_pass = (len(df_orig) == 367 and len(df_reb60) == 367 and diff_cells == 0)

    # Control 2: retrain on rebuilt 60 fps rows reproduces A's predictions
    clf_a = joblib.load(MODEL_A_PATH)
    clf_reb = make_pipeline()
    clf_reb.fit(df_reb60[f22], df_reb60["video_label"])

    test_dfs = load_test_dfs(f22)
    ctrl2_details: Dict[str, Any] = {}
    ctrl2_mismatches = 0
    for fps_key in ("60fps", "30fps"):
        comb = pd.concat(list(test_dfs[fps_key].values()), ignore_index=True)
        p_a = clf_a.predict(comb[f22])
        p_r = clf_reb.predict(comb[f22])
        m = int(np.sum(p_a != p_r))
        ctrl2_mismatches += m
        ctrl2_details[fps_key] = {"total": int(len(comb)), "matches": int(len(comb) - m), "mismatches": m}
    ctrl2_pass = ctrl2_mismatches == 0

    controls = {
        "sklearn_version": sklearn.__version__,
        "control_1": {
            "pass": ctrl1_pass,
            "orig_rows": int(len(df_orig)),
            "rebuilt_rows": int(len(df_reb60)),
            "diff_cells": diff_cells,
            "total_cells": int(len(df_orig) * len(f22)),
            "max_abs": max_abs,
        },
        "control_2": {
            "pass": ctrl2_pass,
            "total_mismatches": ctrl2_mismatches,
            "details": ctrl2_details,
        },
    }
    with CONTROLS_JSON.open("w", encoding="utf-8") as cf:
        json.dump(controls, cf, indent=2)

    print(f"CONTROL 1: {'PASS' if ctrl1_pass else 'FAIL'} ({len(df_reb60)} rows, diff_cells={diff_cells}, max_abs={max_abs})")
    print(f"CONTROL 2: {'PASS' if ctrl2_pass else 'FAIL'} (mismatches={ctrl2_mismatches})")
    if not (ctrl1_pass and ctrl2_pass):
        print("[STOP] A control failed. Stopping without building B1/C.", file=sys.stderr)
        return 2

    # Build B1 (every 2nd row of saved 60 fps training angles.csv, re-filtered at 30 Hz)
    df_b1 = rebuild_training_features(step=2, feature_names=f22)
    df_b1.to_csv(TRAIN_B1_CSV, index=False)
    clf_b1 = make_pipeline()
    clf_b1.fit(df_b1[f22], df_b1["video_label"])
    joblib.dump(clf_b1, MODEL_B1_PATH)
    b1_sha = sha256_file(MODEL_B1_PATH)
    with MODEL_B1_META.open("w", encoding="utf-8") as mf:
        json.dump(
            {
                "name": "B1",
                "feature_names": f22,
                "n_training_rows": int(len(df_b1)),
                "sklearn_version": sklearn.__version__,
                "sha256_joblib": b1_sha,
                "note": "Exploratory; built from every 2nd row of saved 60 fps training angles.csv, re-filtered at 30 Hz.",
            },
            mf,
            indent=2,
        )

    # Build C (original 60 fps training rows without rep_frames_count)
    clf_c = make_pipeline()
    clf_c.fit(df_orig[f21], df_orig["video_label"])
    joblib.dump(clf_c, MODEL_C_PATH)
    c_sha = sha256_file(MODEL_C_PATH)
    with MODEL_C_META.open("w", encoding="utf-8") as mf:
        json.dump(
            {
                "name": "C",
                "feature_names": f21,
                "n_training_rows": int(len(df_orig)),
                "sklearn_version": sklearn.__version__,
                "sha256_joblib": c_sha,
                "note": "Exploratory; original 60 fps training rows without rep_frames_count (21 features).",
            },
            mf,
            indent=2,
        )

    print(f"A  SHA-256: {sha256_file(MODEL_A_PATH)}")
    print(f"B1 SHA-256: {b1_sha} (n_train={len(df_b1)})")
    print(f"C  SHA-256: {c_sha} (n_train={len(df_orig)})")
    return 0


def run_score() -> int:
    meta_a = json.load(MODEL_A_META.open("r", encoding="utf-8"))
    meta_b1 = json.load(MODEL_B1_META.open("r", encoding="utf-8"))
    meta_c = json.load(MODEL_C_META.open("r", encoding="utf-8"))
    f22: List[str] = meta_a["feature_names"]
    test_dfs = load_test_dfs(f22)

    models = [
        ("A", MODEL_A_PATH, meta_a["feature_names"]),
        ("B1", MODEL_B1_PATH, meta_b1["feature_names"]),
        ("C", MODEL_C_PATH, meta_c["feature_names"]),
    ]

    results: Dict[str, Any] = {}
    for name, path, feats in models:
        clf = joblib.load(path)
        mres: Dict[str, Any] = {"sha256": sha256_file(path), "n_features": len(feats)}
        for fps_key in ("60fps", "30fps"):
            per_video: Dict[str, Any] = {}
            tot_c = 0
            tot_n = 0
            for session, _, _ in TEST_SPECS:
                df = test_dfs[fps_key][session]
                preds = clf.predict(df[feats])
                c = int(np.sum(preds == df["video_label"].to_numpy()))
                n = int(len(df))
                per_video[session] = {"correct": c, "total": n}
                tot_c += c
                tot_n += n
            mres[fps_key] = {
                "correct": tot_c,
                "total": tot_n,
                "test8_correct": per_video["Test 8"]["correct"],
                "test8_total": per_video["Test 8"]["total"],
                "per_video": per_video,
            }
        results[name] = mres

    a60_t8 = results["A"]["60fps"]["test8_correct"]
    min_t8 = a60_t8 - 4
    for name in ("A", "B1", "C"):
        r30 = results[name]["30fps"]
        r60 = results[name]["60fps"]
        pass_30 = (r30["correct"] >= 93) and (r30["test8_correct"] >= min_t8)
        pass_60 = (r60["correct"] >= 93) and (r60["test8_correct"] >= min_t8)
        results[name]["pass_30fps"] = pass_30
        results[name]["pass_60fps"] = pass_60
        results[name]["overall_pass"] = (pass_30 and pass_60) if name == "C" else pass_30

    payload = {
        "rule": {
            "min_correct_rows": 93,
            "a_60fps_test8_correct": a60_t8,
            "min_test8_correct": min_t8,
            "c_must_also_pass_60fps": True,
        },
        "models": results,
    }
    with SCORES_JSON.open("w", encoding="utf-8") as sf:
        json.dump(payload, sf, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build-only", action="store_true")
    group.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    return run_build() if args.build_only else run_score()


if __name__ == "__main__":
    sys.exit(main())
