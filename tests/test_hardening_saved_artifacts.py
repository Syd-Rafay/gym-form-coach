import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from scripts.eval_day_one import (
    TEST_SESSIONS,
    TRAIN_CSV_MAP,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURE_METADATA = ROOT / "models" / "curl_form_classifier_meta.json"
CLASSIFIER_PATH = ROOT / "models" / "curl_form_classifier.joblib"
SCORE_MODEL_PATH = ROOT / "models" / "curl_score_model.joblib"
PREDICTIONS_PATH = ROOT / "docs" / "day_one_predictions.csv"
TEST3_REPS_PATH = (
    ROOT / "data" / "testing" / "test3" / "testing_curl_output3"
    / "intermediate" / "my_curls" / "angles_reps.csv"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_saved_training_angles_rebuild_367_feature_rows():
    stage1 = pytest.importorskip(
        "scripts.run_fps_30_training_stage1",
        reason="rebuild helper is not included in the release-readme file scope",
    )
    metadata = json.loads(FEATURE_METADATA.read_text(encoding="utf-8"))
    feature_names = metadata["feature_names"]
    rebuilt = stage1.rebuild_training_features(step=1, feature_names=feature_names)

    original_rows = pd.concat(
        [pd.read_csv(path) for path in TRAIN_CSV_MAP.values()],
        ignore_index=True,
    )
    original = stage1.prep_df(original_rows, feature_names)

    assert len(rebuilt) == 367
    assert len(original) == 367
    assert_frame_equal(
        rebuilt.loc[:, feature_names].reset_index(drop=True),
        original.loc[:, feature_names].reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )


def test_frozen_model_hashes_and_saved_predictions_match():
    assert _sha256(CLASSIFIER_PATH) == (
        "fdeb6c5ef0d138db5c6d3474ac9f5c2a4d247519f6fcb161146d059fffc627a4"
    )
    assert _sha256(SCORE_MODEL_PATH) == (
        "307c8d2ceb3fb5524b01f8410bcbea33cccf0ac96ed359fd1e1529793f7e9238"
    )

    feature_names = json.loads(FEATURE_METADATA.read_text(encoding="utf-8"))[
        "feature_names"
    ]
    classifier = joblib.load(CLASSIFIER_PATH)
    saved_predictions = pd.read_csv(PREDICTIONS_PATH)

    for session in TEST_SESSIONS:
        rows = pd.read_csv(session["path"])
        rows["arm"] = (rows["arm"] == "right").astype(int)
        actual = pd.DataFrame({
            "rep_number": rows["rep_number"].astype(int),
            "arm": rows["arm"],
            "prediction": classifier.predict(rows.loc[:, feature_names]),
        })
        expected = saved_predictions.loc[
            saved_predictions["session"] == session["session"],
            ["rep_number", "arm", "pred_lr_fit367"],
        ].copy()
        expected["arm"] = (expected["arm"] == "right").astype(int)
        joined = actual.merge(
            expected,
            on=["rep_number", "arm"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        assert joined["_merge"].eq("both").all(), session["session"]
        assert joined["prediction"].tolist() == joined["pred_lr_fit367"].tolist()


def test_training_and_inference_feature_orders_match():
    metadata = json.loads(FEATURE_METADATA.read_text(encoding="utf-8"))
    raw = pd.concat(
        [pd.read_csv(path) for path in TRAIN_CSV_MAP.values()],
        ignore_index=True,
    )
    drop_admin = {
        "quality_status", "quality", "quality_faults", "discard_reason",
        "source_video", "session_id", "rep_number", "start_frame", "end_frame",
        "start_time_sec", "end_time_sec", "group_id", "video_label",
    }
    training_feature_order = [
        column for column in raw.columns
        if column not in drop_admin | {"exercise", "arm_variation"}
    ]

    assert training_feature_order == metadata["feature_names"]


def test_test3_saved_baseline_and_recorded_30fps_double_count():
    saved_reps = pd.read_csv(TEST3_REPS_PATH)
    report_path = ROOT / "docs" / "fps_60_vs_30_results.md"
    if not report_path.is_file():
        pytest.skip(
            "30-fps comparison report is not included in the release-readme file scope"
        )
    report = report_path.read_text(encoding="utf-8")

    assert len(saved_reps) == 20
    assert saved_reps.groupby("arm").size().to_dict() == {"left": 10, "right": 10}
    assert "Test 3** `my_curls.mov` (`good`) | **20 / 21**" in report


@pytest.mark.xfail(
    strict=True,
    reason="Known issue: eval_day_one maps the literal 'unlabeled' to 'good' (see docs/hardening_report.md).",
)
def test_unlabeled_saved_video_row_is_rejected_from_training():
    from scripts import eval_day_one

    prepare_training_labels = getattr(eval_day_one, "prepare_training_labels", None)
    if not callable(prepare_training_labels):
        pytest.skip(
            "prepare_training_labels helper is not included in the release-readme file scope"
        )
    test3_csv = (
        ROOT / "data" / "testing" / "test3" / "testing_curl_output3"
        / "curls_dataset_reps.csv"
    )
    test3_rows = pd.read_csv(test3_csv)
    unlabeled_rows = test3_rows.loc[test3_rows["video_label"] == "unlabeled"]

    assert not unlabeled_rows.empty
    with pytest.raises(ValueError, match="unlabeled"):
        prepare_training_labels(unlabeled_rows)


def test_saved_csv_upload_through_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.api import server

    csv_path = (
        ROOT / "data" / "testing" / "test4" / "testing_curl_output4"
        / "curls_dataset_reps.csv"
    )
    csv_bytes = csv_path.read_bytes()
    monkeypatch.setattr(server, "RUNS_DIR", tmp_path / "app_runs")

    with TestClient(server.app) as client:
        response = client.post(
            "/api/analyze-csv",
            files={"file": (csv_path.name, csv_bytes, "text/csv")},
        )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "ok"
    assert len(result["rows"]) == 20
    saved_original = server.RUNS_DIR / result["run_id"] / "original.csv"
    assert saved_original.read_bytes() == csv_bytes
