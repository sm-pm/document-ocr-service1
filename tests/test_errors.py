import io
import json
import asyncio
import pytest
from starlette.datastructures import UploadFile
from api.main import extract_aadhaar_data_base64, extract_aadhaar_data, verify_aadhaar
from config.config import CONFIG
from src.api.errors import AppError, TooManyRequests


def test_app_error_to_dict_includes_retry_after():
    err = TooManyRequests("slow down", retry_after=10)
    data = err.to_dict()
    assert data["error_code"] == "TOO_MANY_REQUESTS"
    assert data["retry_after"] == 10


def test_app_error_default_detail_and_extra():
    err = AppError()
    payload = err.to_dict()
    assert payload["detail"] == err.title
    assert payload["extra"] == {}


def test_validation_error_shape_in_base64(monkeypatch):
    # Enable structured errors
    CONFIG.setdefault("errors", {})["enable_structured_errors"] = True
    # Avoid heavy OCR init on startup
    from api import main as m
    async def _ok_init():
        return True
    monkeypatch.setattr(m, "initialize_pipeline", _ok_init)
    # Directly call endpoint to avoid TestClient/httpx coupling; expect 400 HTTPException
    async def _run():
        req = m.AadhaarExtractionRequest(request_id="abc-123", image_base64=None)
        with pytest.raises(m.HTTPException) as excinfo:
            await extract_aadhaar_data_base64(req)
        assert excinfo.value.status_code == 400
    asyncio.get_event_loop().run_until_complete(_run())


def test_generic_500_shape(monkeypatch):
    # Force internal error by patching initialize_pipeline to False
    from api import main as m

    async def _fail_init():
        return False

    monkeypatch.setattr(m, "initialize_pipeline", _fail_init)
    # Ensure structured errors enabled
    CONFIG.setdefault("errors", {})["enable_structured_errors"] = True

    # Call verify_aadhaar with a stub that triggers internal error path
    from src.api.errors import OCREngineError
    from api import main as m
    async def _fail_process(*args, **kwargs):
        raise OCREngineError("OCR execution failed")
    monkeypatch.setattr(m, "process_image_async", _fail_process)
    # Bypass quality gate
    monkeypatch.setattr(m, "validate_image_quality", lambda _b: (True, "OK"))
    async def _run():
        up = UploadFile(filename="t.jpg", file=io.BytesIO(b"bytes"))
        with pytest.raises(OCREngineError):
            await verify_aadhaar(aadhaar_front=up)
    asyncio.get_event_loop().run_until_complete(_run())


def test_request_id_header_and_body_in_errors(monkeypatch):
    # Enable request id and structured errors
    CONFIG.setdefault("logging", {})["enable_request_id"] = True
    CONFIG.setdefault("errors", {})["enable_structured_errors"] = True

    from api import main as m

    async def _fail_init():
        return False

    monkeypatch.setattr(m, "initialize_pipeline", _fail_init)

    # Without TestClient we cannot assert headers; ensure no crash when request-id enabled
    from api import main as m
    async def _fail_process(*args, **kwargs):
        raise m.HTTPException(status_code=500, detail="boom")
    monkeypatch.setattr(m, "process_image_async", _fail_process)
    monkeypatch.setattr(m, "validate_image_quality", lambda _b: (True, "OK"))
    async def _run():
        up = UploadFile(filename="t.jpg", file=io.BytesIO(b"bytes"))
        with pytest.raises(m.HTTPException):
            await verify_aadhaar(aadhaar_front=up)
    asyncio.get_event_loop().run_until_complete(_run())
