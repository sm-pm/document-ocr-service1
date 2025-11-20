import base64
import io
from typing import Dict, Any

import httpx
import pytest
import pytest_asyncio
from PIL import Image

import api.main as api_main


def _make_image_bytes(width: int = 480, height: int = 320) -> bytes:
    image = Image.new("RGB", (width, height), color=(200, 200, 200))
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _reset_request_state(monkeypatch):
    api_main.active_requests.clear()
    api_main.request_count = 0
    monkeypatch.setattr(api_main, "log_event", lambda *args, **kwargs: None)


@pytest_asyncio.fixture
async def verify_client(monkeypatch):
    async def _init_ok():
        return True

    class _StubPipeline:
        is_initialized = True

    monkeypatch.setattr(api_main, "initialize_pipeline", _init_ok)
    api_main.ocr_pipeline = _StubPipeline()

    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


@pytest.mark.asyncio
async def test_verify_success_happy_flow(verify_client, monkeypatch):
    def ok_quality(_bytes: bytes):
        return True, "OK"

    monkeypatch.setattr(api_main, "validate_image_quality", ok_quality)

    async def fake_process_image_async(
        image_data: bytes,
        request_id: str,
        extract_entities,
        confidence_threshold: float,
    ) -> Dict[str, Any]:
        return {
            "status": "success",
            "extracted_data": {
                "AADHAAR_NUMBER": "1000 0000 0004",
                "NAME": "ANITA VERMA",
                "DOB": "10/11/1990",
                "GENDER": "F",
            },
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.92, "segments": 6},
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    response = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert payload["name"] == "ANITA VERMA"
    assert payload["gender"] == "Female"  # normalized from "F"
    assert payload["aadhaar_number"].endswith("0004")
    assert payload["checksum_valid"] is True
    assert payload.get("warning") is None


@pytest.mark.asyncio
async def test_verify_missing_required_fields(verify_client, monkeypatch):
    def ok_quality(_bytes: bytes):
        return True, "OK"

    monkeypatch.setattr(api_main, "validate_image_quality", ok_quality)

    async def fake_process_image_async(
        image_data: bytes,
        request_id: str,
        extract_entities,
        confidence_threshold: float,
    ) -> Dict[str, Any]:
        return {
            "status": "success",
            "extracted_data": {
                "AADHAAR_NUMBER": "1000 0000 0004",
                "NAME": "JOHN",
                # DOB intentionally missing to trigger missing_required_fields
            },
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.95, "segments": 4},
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    response = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "failed"
    assert payload["error_code"] == "missing_required_fields"
    assert "dob" in payload["message"].lower()


@pytest.mark.asyncio
async def test_verify_rejects_invalid_mime_type(verify_client):
    files = {"aadhaar_front": ("note.txt", b"hello", "text/plain")}
    response = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    assert response.status_code == 400
    detail = response.json()["detail"].lower()
    assert "invalid" in detail and "image" in detail


@pytest.mark.asyncio
async def test_health_and_status_endpoints(verify_client):
    health = await verify_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    status = await verify_client.get("/status")
    assert status.status_code == 200
    body = status.json()
    assert body["service"] == "Aadhaar OCR Service"
    assert "configuration" in body


@pytest.mark.asyncio
async def test_extract_base64_success(monkeypatch, verify_client):
    def ok_quality(_bytes: bytes):
        return True, "OK"

    monkeypatch.setattr(api_main, "validate_image_quality", ok_quality)

    async def fake_process_image_async(
        image_data: bytes,
        request_id: str,
        extract_entities,
        confidence_threshold: float,
    ) -> Dict[str, Any]:
        return {
            "status": "success",
            "extracted_data": {
                "AADHAAR_NUMBER": "1000 0000 0004",
                "NAME": "BASE64 USER",
                "DOB": "01/02/1993",
            },
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.9, "segments": 3},
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    img_bytes = _make_image_bytes()
    payload = {
        "request_id": "req-1",
        "image_base64": api_main.base64.b64encode(img_bytes).decode("ascii"),
    }
    response = await verify_client.post("/extract-base64", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["extracted_data"]["NAME"] == "BASE64 USER"


@pytest.mark.asyncio
async def test_extract_base64_low_quality(monkeypatch, verify_client):
    monkeypatch.setattr(api_main, "validate_image_quality", lambda _bytes: (False, "blurry"))

    payload = {
        "request_id": "req-low",
        "image_base64": api_main.base64.b64encode(_make_image_bytes()).decode("ascii"),
    }

    response = await verify_client.post("/extract-base64", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["error_code"] == "low_quality"


@pytest.mark.asyncio
async def test_verify_low_quality_rejected(monkeypatch, verify_client):
    monkeypatch.setattr(api_main, "validate_image_quality", lambda _bytes: (False, "too blurry"))

    async def _should_not_run(*_args, **_kwargs):
        raise AssertionError("process_image_async should not run when quality fails")

    monkeypatch.setattr(api_main, "process_image_async", _should_not_run)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    resp = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["error_code"] == "low_quality"


@pytest.mark.asyncio
async def test_verify_blocks_large_file(monkeypatch, verify_client):
    monkeypatch.setattr(api_main, "MAX_IMAGE_SIZE", 10)
    monkeypatch.setattr(api_main, "validate_image_quality", lambda _bytes: (True, "OK"))

    async def _should_not_run(*_args, **_kwargs):
        raise AssertionError("process_image_async should not run for large payloads")

    monkeypatch.setattr(api_main, "process_image_async", _should_not_run)

    files = {"aadhaar_front": ("front.jpg", b"x" * 64, "image/jpeg")}
    resp = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["error_code"] == "image_too_large"


@pytest.mark.asyncio
async def test_verify_checksum_failure(monkeypatch, verify_client):
    monkeypatch.setattr(api_main, "ENFORCE_VERHOEFF", True)
    monkeypatch.setattr(api_main, "validate_image_quality", lambda _bytes: (True, "OK"))

    async def fake_process(*_args, **_kwargs):
        return {
            "extracted_data": {
                "AADHAAR_NUMBER": "1111 2222 3334",
                "NAME": "CHECK FAIL",
                "DOB": "10/10/1990",
            },
            "meta": {"avg_conf": 0.9, "segments": 4},
            "ocr_text": "",
            "error_message": None,
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    resp = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    payload = resp.json()
    assert payload["error_code"] == "invalid_aadhaar_checksum"
    assert payload.get("checksum_valid") is False


@pytest.mark.asyncio
async def test_verify_reliability_guard(monkeypatch, verify_client):
    monkeypatch.setattr(api_main, "validate_image_quality", lambda _bytes: (True, "OK"))
    monkeypatch.setitem(api_main.CONFIG["reliability"], "min_agg_conf", 0.95)

    async def fake_process(*_args, **_kwargs):
        return {
            "extracted_data": {
                "AADHAAR_NUMBER": "1000 0000 0004",
                "NAME": "LOW CONF",
                "DOB": "01/01/1990",
            },
            "meta": {"avg_conf": 0.1, "segments": 30},
            "ocr_text": "",
            "error_message": None,
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    resp = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    payload = resp.json()
    assert payload["error_code"] == "unreliable_extraction"


@pytest.mark.asyncio
async def test_verify_handles_pipeline_unreliable(monkeypatch, verify_client):
    monkeypatch.setattr(api_main, "validate_image_quality", lambda _bytes: (True, "OK"))

    async def fake_process(*_args, **_kwargs):
        raise api_main.AadhaarNotFound("not found")

    monkeypatch.setattr(api_main, "process_image_async", fake_process)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    resp = await verify_client.post("/api/customer/verify-aadhaar", files=files)

    payload = resp.json()
    assert payload["error_code"] == "unreliable_extraction"


@pytest.mark.asyncio
async def test_extract_alias_delegates_to_verify(monkeypatch, verify_client):
    async def fake_verify(*, aadhaar_front, confidence_threshold):
        data = await aadhaar_front.read()
        return api_main.JSONResponse(status_code=200, content={"status": "alias", "size": len(data)})

    monkeypatch.setattr(api_main, "verify_aadhaar", fake_verify)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    resp = await verify_client.post("/api/customer/extract-aadhaar", files=files)

    assert resp.status_code == 200
    assert resp.json()["status"] == "alias"


@pytest.mark.asyncio
async def test_verify_full_feature_disabled(monkeypatch, verify_client):
    monkeypatch.setitem(api_main.CONFIG["features"], "back_endpoint_enabled", False)

    files = {"aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg")}
    resp = await verify_client.post("/api/customer/verify-aadhaar-full", files=files)

    assert resp.status_code == 404
    assert resp.json()["error_code"] == "feature_disabled"


@pytest.mark.asyncio
async def test_verify_full_with_back_success(monkeypatch, verify_client):
    monkeypatch.setitem(api_main.CONFIG["features"], "back_endpoint_enabled", True)
    monkeypatch.setattr(api_main, "validate_image_quality", lambda _bytes: (True, "OK"))

    async def fake_process(image_data, request_id, extract_entities, confidence_threshold):
        if extract_entities == ["ADDRESS"]:
            return {
                "extracted_data": {"ADDRESS": "Back Address"},
                "confidence_scores": {"ADDRESS": 0.8},
                "meta": {},
                "ocr_text": "",
                "error_message": None,
            }
        return {
            "extracted_data": {
                "AADHAAR_NUMBER": "1000 0000 0004",
                "NAME": "FRONT",
                "DOB": "05/05/1995",
                "GENDER": "M",
                "ADDRESS": "Front Address",
            },
            "confidence_scores": {
                "AADHAAR_NUMBER": 0.95,
                "NAME": 0.9,
                "DOB": 0.85,
                "GENDER": 0.8,
                "ADDRESS": 0.5,
            },
            "meta": {"avg_conf": 0.95, "segments": 4},
            "ocr_text": "",
            "error_message": None,
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process)

    files = {
        "aadhaar_front": ("front.jpg", _make_image_bytes(), "image/jpeg"),
        "aadhaar_back": ("back.jpg", _make_image_bytes(), "image/jpeg"),
    }
    resp = await verify_client.post("/api/customer/verify-aadhaar-full", files=files)

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "success"
    assert payload["address"] == "Back Address"
