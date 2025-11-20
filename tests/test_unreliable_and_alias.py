import sys, types, json, asyncio, io
# Minimal stubs so FastAPI/Starlette won't require python-multipart in CI
if 'multipart' not in sys.modules:
    mpkg = types.ModuleType('multipart')
    msub = types.ModuleType('multipart.multipart')
    def _parse_options_header(*args, **kwargs):
        return "", {}
    setattr(msub, 'parse_options_header', _parse_options_header)
    sys.modules['multipart'] = mpkg
    sys.modules['multipart.multipart'] = msub
    sys.modules['python_multipart'] = mpkg

from starlette.datastructures import UploadFile
from api.main import verify_aadhaar, extract_aadhaar_alias
from config.config import CONFIG


def test_alias_route_mirrors_verify(monkeypatch):
    # Avoid initializing real OCR
    from api import main as m

    async def fake_process_image_async(image_data, request_id, extract_entities, confidence_threshold):
        return {
            "status": "success",
            "extracted_data": {"NAME": "JOHN DOE", "DOB": "01/01/1990", "AADHAAR_NUMBER": "1234 5678 9012"},
            
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.95, "segments": 10},
        }

    monkeypatch.setattr(m, "process_image_async", fake_process_image_async)
    async def _ok_init():
        return True
    monkeypatch.setattr(m, "initialize_pipeline", _ok_init)
    # Bypass quality gate
    def _ok_quality(_bytes: bytes):
        return True, "OK"
    monkeypatch.setattr(m, "validate_image_quality", _ok_quality)

    async def _run():
        up = UploadFile(filename="t.jpg", file=io.BytesIO(b"bytes"))
        resp1 = await verify_aadhaar(aadhaar_front=up, confidence_threshold=0.5)
        up2 = UploadFile(filename="t.jpg", file=io.BytesIO(b"bytes"))
        resp2 = await extract_aadhaar_alias(aadhaar_front=up2, confidence_threshold=0.5)
        import json as _json
        body1 = _json.loads(resp1.body)
        body2 = _json.loads(resp2.body)
        body1.pop("processing_time_ms", None)
        body2.pop("processing_time_ms", None)
        assert body1 == body2
    asyncio.get_event_loop().run_until_complete(_run())


def test_unreliable_extraction_guard_by_segments(monkeypatch):
    # Configure tight threshold to trigger guard
    CONFIG.setdefault("reliability", {})["min_agg_conf"] = 0.6
    CONFIG.setdefault("reliability", {})["max_ocr_segments"] = 5

    from api import main as m

    async def fake_process_image_async(image_data, request_id, extract_entities, confidence_threshold):
        return {
            "status": "success",
            "extracted_data": {"NAME": "JOHN DOE", "DOB": "01/01/1990", "AADHAAR_NUMBER": "1234 5678 9012"},
            
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.9, "segments": 50},  # exceeds max
        }

    monkeypatch.setattr(m, "process_image_async", fake_process_image_async)
    async def _ok_init():
        return True
    monkeypatch.setattr(m, "initialize_pipeline", _ok_init)
    def _ok_quality(_bytes: bytes):
        return True, "OK"
    monkeypatch.setattr(m, "validate_image_quality", _ok_quality)

    async def _run():
        up = UploadFile(filename="t.jpg", file=io.BytesIO(b"bytes"))
        r = await verify_aadhaar(aadhaar_front=up, confidence_threshold=0.5)
        import json as _json
        body = _json.loads(r.body)
        assert body.get("status") == "failed"
        assert body.get("error_code") == "unreliable_extraction"
        assert body.get("code") == "unreliable_extraction"
    asyncio.get_event_loop().run_until_complete(_run())


def test_unreliable_extraction_guard_by_conf(monkeypatch):
    # Configure threshold to trip on low avg confidence
    CONFIG.setdefault("reliability", {})["min_agg_conf"] = 0.8
    CONFIG.setdefault("reliability", {})["max_ocr_segments"] = 500

    from api import main as m

    async def fake_process_image_async(image_data, request_id, extract_entities, confidence_threshold):
        return {
            "status": "success",
            "extracted_data": {"NAME": "JOHN DOE", "DOB": "01/01/1990", "AADHAAR_NUMBER": "1234 5678 9012"},
            
            "ocr_text": "",
            "error_message": None,
            "meta": {"avg_conf": 0.5, "segments": 10},  # below min
        }

    monkeypatch.setattr(m, "process_image_async", fake_process_image_async)
    async def _ok_init():
        return True
    monkeypatch.setattr(m, "initialize_pipeline", _ok_init)
    def _ok_quality(_bytes: bytes):
        return True, "OK"
    monkeypatch.setattr(m, "validate_image_quality", _ok_quality)

    async def _run():
        up = UploadFile(filename="t.jpg", file=io.BytesIO(b"bytes"))
        r = await verify_aadhaar(aadhaar_front=up, confidence_threshold=0.5)
        import json as _json
        body = _json.loads(r.body)
        assert body.get("status") == "failed"
        assert body.get("error_code") == "unreliable_extraction"
    asyncio.get_event_loop().run_until_complete(_run())
