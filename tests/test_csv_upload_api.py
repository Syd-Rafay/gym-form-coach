import json
import urllib.request
import urllib.error
from pathlib import Path
import pytest

BASE_URL = "http://localhost:8000/api"
TEST4_CSV = Path("data/testing/test4/testing_curl_output4/curls_dataset_reps.csv")
TEST5_CSV = Path("data/testing/test5/testing_curl_output5/curls_dataset_reps.csv")

def upload_file(url: str, file_path: Path = None, filename: str = None, raw_bytes: bytes = None) -> tuple[int, dict | str]:
    if raw_bytes is None:
        assert file_path is not None
        raw_bytes = file_path.read_bytes()
        if filename is None:
            filename = file_path.name
    elif filename is None:
        filename = "test.csv"

    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + raw_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw

def http_get(url: str) -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read(), resp.headers.get_content_type()
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get_content_type()

def http_post_empty(url: str) -> tuple[int, dict | str]:
    req = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def test_analyze_csv_test4_and_test5():
    assert TEST4_CSV.is_file(), f"Test CSV not found: {TEST4_CSV}"
    assert TEST5_CSV.is_file(), f"Test CSV not found: {TEST5_CSV}"

    # 1. Test 4
    status4, res4 = upload_file(f"{BASE_URL}/analyze-csv", TEST4_CSV)
    assert status4 == 200, f"Expected 200 OK, got {status4}: {res4}"
    assert res4.get("status") == "ok"
    assert len(res4.get("rows", [])) == 20
    counts4 = res4.get("summary", {}).get("class_counts", {})
    assert counts4.get("good") == 5
    assert counts4.get("hip_swing") == 15
    run_id_4 = res4.get("run_id")
    assert run_id_4 is not None

    # 2. Test 5
    status5, res5 = upload_file(f"{BASE_URL}/analyze-csv", TEST5_CSV)
    assert status5 == 200, f"Expected 200 OK, got {status5}: {res5}"
    assert res5.get("status") == "ok"
    assert len(res5.get("rows", [])) == 20
    counts5 = res5.get("summary", {}).get("class_counts", {})
    assert counts5.get("good") == 20
    assert counts5.get("hip_swing", 0) == 0
    run_id_5 = res5.get("run_id")
    assert run_id_5 is not None

    # 3. GET /api/runs (list)
    status_runs, raw_runs, _ = http_get(f"{BASE_URL}/runs")
    assert status_runs == 200
    runs_list = json.loads(raw_runs.decode("utf-8"))
    assert isinstance(runs_list, list)
    run_ids = [r["id"] for r in runs_list]
    assert run_id_4 in run_ids
    assert run_id_5 in run_ids

    # 4. GET /api/runs/<id>
    status_detail, raw_detail, _ = http_get(f"{BASE_URL}/runs/{run_id_4}")
    assert status_detail == 200
    detail = json.loads(raw_detail.decode("utf-8"))
    assert detail["run_id"] == run_id_4
    assert detail["status"] == "ok"
    assert len(detail["rows"]) == 20

    # 5. GET /api/runs/<id>/csv (verify byte-identical)
    status_csv, downloaded_bytes, _ = http_get(f"{BASE_URL}/runs/{run_id_4}/csv")
    assert status_csv == 200
    assert downloaded_bytes == TEST4_CSV.read_bytes(), "Downloaded CSV bytes differ from uploaded CSV!"

    # 6. POST /api/runs/<id>/repredict
    status_repred, repred_res = http_post_empty(f"{BASE_URL}/runs/{run_id_4}/repredict")
    assert status_repred == 200
    assert repred_res.get("status") == "ok"
    assert repred_res.get("summary", {}).get("class_counts", {}).get("good") == 5


def test_analyze_csv_error_cases():
    # Error case 1: Bad CSV (missing required columns)
    raw_csv = "rep_number,arm,random_col\n1,left,123\n"
    status, res = upload_file(f"{BASE_URL}/analyze-csv", filename="broken.csv", raw_bytes=raw_csv.encode("utf-8"))
    assert status == 400
    assert isinstance(res, dict)
    assert "Missing required classifier feature columns" in res.get("detail", "")

    # Error case 2: Non-CSV file (.txt)
    status, res = upload_file(f"{BASE_URL}/analyze-csv", filename="not_csv.txt", raw_bytes=b"hello world")
    assert status == 400
    assert "Only .csv files are supported" in res.get("detail", "")

    # Error case 3: Empty CSV file
    status, res = upload_file(f"{BASE_URL}/analyze-csv", filename="empty.csv", raw_bytes=b"")
    assert status == 400
    assert "Uploaded CSV file is empty" in res.get("detail", "")
