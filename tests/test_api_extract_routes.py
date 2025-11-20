import io
from typing import Dict, Any

import httpx
import pytest
import pytest_asyncio
from PIL import Image

import api.main as api_main


def _image_bytes() -> bytes:
    img = Image.new("RGB", (400, 300), color=(250, 250, 250))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest_asyncio.fixture
async def extraction_client(monkeypatch):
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
async def test_extract_endpoint_success(extraction_client, monkeypatch):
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
                "NAME": "Extractor",
                "DOB": "12/12/1992",
            },
            "ocr_text": "",
            "error_message": None,
            "meta": {},
        }

    monkeypatch.setattr(api_main, "process_image_async", fake_process_image_async)

    files = {"file": ("front.jpg", _image_bytes(), "image/jpeg")}
    resp = await extraction_client.post("/extract", files=files)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["extracted_data"]["NAME"] == "Extractor"


@pytest.mark.asyncio
async def test_extract_endpoint_invalid_entities(extraction_client, monkeypatch):
    async def unexpected(*args, **kwargs):
        raise AssertionError("process_image_async should not run for invalid entities")

    monkeypatch.setattr(api_main, "process_image_async", unexpected)

    files = {"file": ("front.jpg", _image_bytes(), "image/jpeg")}
    resp = await extraction_client.post(
        "/extract",
        files=files,
        params={"extract_entities": "NAME,DOB,UNKNOWN"},
    )

    assert resp.status_code == 400
    assert "Invalid entities" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_extract_base64_invalid_data(extraction_client):
    payload = {"request_id": "x", "image_base64": "not-base64"}
    resp = await extraction_client.post("/extract-base64", json=payload)
    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("Invalid base64")


@pytest.mark.asyncio
async def test_reload_endpoint_success(monkeypatch, extraction_client):
    async def fake_cleanup():
        return None

    async def fake_init():
        return True

    monkeypatch.setattr(api_main, "cleanup_pipeline", fake_cleanup)
    monkeypatch.setattr(api_main, "initialize_pipeline", fake_init)

    resp = await extraction_client.post("/reload")
    assert resp.status_code == 200
    assert resp.json()["status"] == "reloaded"
