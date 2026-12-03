"""API tests: auth, roles, job lifecycle, report/result, entities, audit."""

from __future__ import annotations

import json

JOB_TEXT = (
    "CNP 1850312400012, telefon 0722 314 556, "
    "cont RO49 AAAA 1B31 0075 9384 0000, data 14 iunie 2025."
)


def test_healthz_ok(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert "gpu" in body and "models" in body


def test_missing_api_key_rejected(client):
    resp = client.post("/api/v1/jobs", json={"text": JOB_TEXT})
    assert resp.status_code == 401


def test_invalid_api_key_rejected(client):
    resp = client.get("/api/v1/jobs", headers={"X-API-Key": "wrong"})
    assert resp.status_code == 401


def test_auditor_cannot_create_jobs(client, auditor_headers):
    resp = client.post("/api/v1/jobs", json={"text": JOB_TEXT}, headers=auditor_headers)
    assert resp.status_code == 403


def test_create_job_json_and_full_lifecycle(client, operator_headers):
    resp = client.post("/api/v1/jobs", json={"text": JOB_TEXT}, headers=operator_headers)
    assert resp.status_code == 201
    job = resp.json()
    assert job["status"] in ("done", "review", "queued", "processing")
    job_id = job["id"]

    detail = client.get(f"/api/v1/jobs/{job_id}", headers=operator_headers).json()
    assert detail["status"] in ("done", "review")
    assert detail["risk_band"] == "OK"

    result = client.get(f"/api/v1/jobs/{job_id}/result", headers=operator_headers)
    assert result.status_code == 200
    assert "[CNP_01]" in result.text
    assert "1850312400012" not in result.text

    report = client.get(f"/api/v1/jobs/{job_id}/report", headers=operator_headers)
    assert report.status_code == 200
    assert report.json()["band"] == "OK"


def test_create_job_multipart_file_upload(client, operator_headers):
    files = {"file": ("doc.txt", JOB_TEXT.encode("utf-8"), "text/plain")}
    data = {"policy": "legal", "mode": "irreversible"}
    resp = client.post("/api/v1/jobs", files=files, data=data,
                       headers=operator_headers)
    assert resp.status_code == 201
    job_id = resp.json()["id"]
    detail = client.get(f"/api/v1/jobs/{job_id}", headers=operator_headers).json()
    assert detail["source_type"] == "file"
    assert detail["status"] in ("done", "review")


def test_unsupported_file_type_rejected(client, operator_headers):
    files = {"file": ("evil.exe", b"MZ...", "application/octet-stream")}
    resp = client.post("/api/v1/jobs", files=files, headers=operator_headers)
    assert resp.status_code == 400


def test_unknown_policy_rejected(client, operator_headers):
    resp = client.post("/api/v1/jobs", json={"text": "x", "policy": "nope"},
                       headers=operator_headers)
    assert resp.status_code == 400


def test_reversible_mode_returns_501_until_phase2(client, operator_headers):
    resp = client.post("/api/v1/jobs",
                       json={"text": "x", "mode": "reversible"},
                       headers=operator_headers)
    assert resp.status_code == 501


def test_reidentify_stub_501(client, admin_headers):
    resp = client.post("/api/v1/reidentify", headers=admin_headers)
    assert resp.status_code == 501


def test_entities_registry_tokens_only(client, operator_headers):
    client.post("/api/v1/jobs", json={"text": JOB_TEXT}, headers=operator_headers)
    resp = client.get("/api/v1/entities?namespace=default",
                      headers=operator_headers)
    assert resp.status_code == 200
    tokens = resp.json()["tokens"]
    types = {t["type"] for t in tokens}
    assert "CNP" in types and "IBAN" in types
    # no plaintext values anywhere in the registry response
    assert "1850312400012" not in json.dumps(tokens)


def test_audit_query_requires_admin_or_auditor(client, operator_headers,
                                               auditor_headers):
    client.post("/api/v1/jobs", json={"text": JOB_TEXT}, headers=operator_headers)

    forbidden = client.get("/api/v1/audit", headers=operator_headers)
    assert forbidden.status_code == 403

    ok = client.get("/api/v1/audit", headers=auditor_headers)
    assert ok.status_code == 200
    actions = [e["action"] for e in ok.json()]
    assert "job.created" in actions


def test_batch_endpoint_processes_folder(client, operator_headers, tmp_path):
    (tmp_path / "a.txt").write_text(JOB_TEXT, encoding="utf-8")
    (tmp_path / "b.txt").write_text("fara date personale aici", encoding="utf-8")
    (tmp_path / "skip.exe").write_bytes(b"x")

    resp = client.post("/api/v1/batch", json={"folder": str(tmp_path)},
                       headers=operator_headers)
    assert resp.status_code == 201
    jobs = resp.json()
    assert len(jobs) == 2  # .exe skipped
    statuses = {j["status"] for j in jobs}
    assert statuses <= {"done", "review"}


def test_job_not_found_404(client, operator_headers):
    resp = client.get("/api/v1/jobs/doesnotexist", headers=operator_headers)
    assert resp.status_code == 404
