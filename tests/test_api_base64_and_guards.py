import io
import os
import base64
from typing import Dict, Any

import pytest
import pytest_asyncio
import httpx
import pytest
from PIL import Image, ImageDraw

import api.main as api_main


@pytest_asyncio.fixture
async def client(monkeypatch):
    # Bypass heavy OCR init
    async def _init_ok():
        return True

    class _StubPipeline:
        is_initialized = True

    monkeypatch.setattr(api_main, "initialize_pipeline", _init_ok)
    api_main.ocr_pipeline = _StubPipeline()

    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


def make_image_bytes(width=256, height=256, pattern=False) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    if pattern:
        draw = ImageDraw.Draw(img)
        # simple grid to ensure non-zero Laplacian variance
        step = 32
        for x in range(0, width, step):
            draw.line([(x, 0), (x, height)], fill=(0, 0, 0), width=1)
        for y in range(0, height, step):
            draw.line([(0, y), (width, y)], fill=(0, 0, 0), width=1)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@pytest.mark.asyncio
async def test_extract_base64_success_schema(client, monkeypatch):
    # Mock pipeline result
    async def fake_process_image_async(image_data: bytes, request_id: str, extract_entities, confidence_threshold: float) -> Dict[str, Any]:
        return {
            "status": "success",
            "extracted_data": {
                "AADHAAR_NUMBER": "1234 5678 9123",
                "NAME": "Test User",
                "DOB": "01/01/1990",
                "GENDER": "Male",
            },
            
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.9, "segments": 10},
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    img_bytes = make_image_bytes(pattern=True)
    body = {"request_id": "t1", "image_base64": b64(img_bytes)}
    res = await client.post("/extract-base64", json=body)
    assert res.status_code == 200
    j = res.json()
    assert j["status"] == "success"
    assert "extracted_data" in j
    assert j["extracted_data"].get("AADHAAR_NUMBER") == "1234 5678 9123"


@pytest.mark.asyncio
async def test_extract_base64_invalid_b64_returns_400(client):
    body = {"request_id": "t2", "image_base64": "not_base64"}
    res = await client.post("/extract-base64", json=body)
    assert res.status_code == 400
    j = res.json()
    assert "detail" in j


@pytest.mark.asyncio
async def test_verify_low_quality_returns_failed_low_quality(client):
    # Construct a tiny, very blurry image (16x16 plain) to trigger low quality
    tiny = Image.new("RGB", (16, 16), color=(0, 0, 0))
    buf = io.BytesIO()
    tiny.save(buf, format="JPEG")
    lowq_bytes = buf.getvalue()

    files = {"aadhaar_front": ("lowq.jpg", lowq_bytes, "image/jpeg")}
    res = await client.post("/api/customer/verify-aadhaar", files=files)
    assert res.status_code == 200
    j = res.json()
    assert j.get("status") == "failed"
    assert j.get("error_code") == "low_quality" or j.get("code") == "low_quality"


@pytest.mark.asyncio
async def test_verify_image_too_large_returns_failed_image_too_large(client, monkeypatch):
    # Reduce max size to 1KB for test and submit a 2KB blob
    monkeypatch.setattr(api_main, "MAX_IMAGE_SIZE", 1024, raising=False)
    big_bytes = b"0" * 2048
    files = {"aadhaar_front": ("big.jpg", big_bytes, "image/jpeg")}
    res = await client.post("/api/customer/verify-aadhaar", files=files)
    assert res.status_code == 200
    j = res.json()
    assert j.get("status") == "failed"
    assert j.get("error_code") == "image_too_large"


@pytest.mark.asyncio
async def test_verify_unreliable_extraction_guard(client, monkeypatch):
    # Skip quality gating for this test
    def ok_quality(_bytes: bytes):
        return True, "OK"

    monkeypatch.setattr(api_main, "validate_image_quality", ok_quality)

    async def fake_process_image_async(image_data: bytes, request_id: str, extract_entities, confidence_threshold: float) -> Dict[str, Any]:
        return {
            "status": "success",
            "extracted_data": {"NAME": "User", "DOB": "01/01/1990", "AADHAAR_NUMBER": "1234 5678 9123"},
            
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.2, "segments": 0},  # triggers unreliable by avg_conf
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    img_bytes = make_image_bytes(pattern=True)
    files = {"aadhaar_front": ("ok.jpg", img_bytes, "image/jpeg")}
    res = await client.post("/api/customer/verify-aadhaar", files=files)
    assert res.status_code == 200
    j = res.json()
    assert j.get("status") == "failed"
    assert j.get("error_code") == "unreliable_extraction"


@pytest.mark.asyncio
async def test_verify_checksum_enforced_invalid(client, monkeypatch):
    # Force checksum enforcement and simulate invalid number
    monkeypatch.setattr(api_main, "ENFORCE_VERHOEFF", True, raising=False)

    def ok_quality(_bytes: bytes):
        return True, "OK"

    monkeypatch.setattr(api_main, "validate_image_quality", ok_quality)

    async def fake_process_image_async(image_data: bytes, request_id: str, extract_entities, confidence_threshold: float) -> Dict[str, Any]:
        return {
            "status": "success",
            "extracted_data": {"NAME": "User", "DOB": "10/10/1998", "AADHAAR_NUMBER": "5896 4780 3695"},
            
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.9, "segments": 5},
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    img_bytes = make_image_bytes(pattern=True)
    files = {"aadhaar_front": ("ok.jpg", img_bytes, "image/jpeg")}
    res = await client.post("/api/customer/verify-aadhaar", files=files)
    assert res.status_code == 200
    j = res.json()
    assert j.get("status") == "failed"
    assert j.get("error_code") == "invalid_aadhaar_checksum"


@pytest.mark.asyncio
async def test_alias_parity_with_verify(client, monkeypatch):
    # Same mocked output should yield identical payloads from canonical and alias
    def ok_quality(_bytes: bytes):
        return True, "OK"

    monkeypatch.setattr(api_main, "validate_image_quality", ok_quality)

    async def fake_process_image_async(image_data: bytes, request_id: str, extract_entities, confidence_threshold: float) -> Dict[str, Any]:
        return {
            "status": "success",
            "extracted_data": {"NAME": "User", "DOB": "10/10/1998", "AADHAAR_NUMBER": "1234 5678 9123", "GENDER": "Male"},
            
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.9, "segments": 5},
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    img_bytes = make_image_bytes(pattern=True)
    files = {"aadhaar_front": ("ok.jpg", img_bytes, "image/jpeg")}

    r1 = await client.post("/api/customer/verify-aadhaar", files=files)
    assert r1.status_code == 200
    # Resubmit since files stream is consumed
    files2 = {"aadhaar_front": ("ok.jpg", img_bytes, "image/jpeg")}
    r2 = await client.post("/api/customer/extract-aadhaar", files=files2)
    assert r2.status_code == 200

    j1 = r1.json()
    j2 = r2.json()

    for key in ["status", "name", "dob", "aadhaar_number", "aadhaar_masked", "error_code"]:
        assert j1.get(key) == j2.get(key)
