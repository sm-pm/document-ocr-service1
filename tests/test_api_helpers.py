import builtins
import io
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from api import main as api_main


def _image_bytes(width: int = 400, height: int = 300) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(200, 200, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def _install_fake_fitz(monkeypatch, *, page_count: int = 1, raise_open: bool = False):
    class DummyPix:
        n = 3
        height = 8
        width = 8

        @property
        def samples(self):
            return bytes([0] * self.height * self.width * self.n)

    class DummyPage:
        def get_pixmap(self, matrix, alpha=False):
            return DummyPix()

    class DummyDoc:
        def __init__(self):
            self.page_count = page_count

        def load_page(self, _index):
            return DummyPage()

        def close(self):
            pass

    def fake_open(stream, filetype):
        if raise_open:
            raise RuntimeError("bad pdf")
        return DummyDoc()

    module = SimpleNamespace(Matrix=lambda sx, sy: None, open=fake_open)
    monkeypatch.setitem(sys.modules, "fitz", module)


def test_build_error_payload_preserves_core_fields():
    payload = api_main.build_error_payload(
        error_code="ERR_SAMPLE",
        message="failure",
        legacy_code="LEG-1",
        processing_time_ms=12.5,
        blur_metric=0.42,
        extra={"status": "override", "custom": "value"},
        warning="careful"
    )

    assert payload["status"] == "failed"
    assert payload["code"] == "LEG-1"
    assert payload["processing_time_ms"] == 12.5
    assert payload["blur_metric"] == 0.42
    assert payload["custom"] == "value"
    assert payload["warning"] == "careful"


def test_validate_image_file_rejects_unknown_extension():
    dummy = SimpleNamespace(filename="card.txt", content_type="image/jpeg")
    ok, msg = api_main.validate_image_file(dummy)
    assert not ok
    assert "Unsupported" in msg


def test_validate_image_file_rejects_content_type():
    dummy = SimpleNamespace(filename="card.png", content_type="text/plain")
    ok, msg = api_main.validate_image_file(dummy)
    assert not ok
    assert "Invalid content type" in msg


def test_validate_image_file_accepts_pdf():
    dummy = SimpleNamespace(filename="aadhaar.pdf", content_type="application/pdf")
    ok, msg = api_main.validate_image_file(dummy)
    assert ok
    assert msg == "Valid"


def test_merge_front_back_prefers_front_for_core_fields():
    front = {
        "extracted_data": {
            "NAME": "Front Name",
            "DOB": "01/01/1990",
            "AADHAAR_NUMBER": "1000 0000 0004",
            "ADDRESS": "Front Address",
        },
        "confidence_scores": {
            "NAME": 0.9,
            "DOB": 0.8,
            "AADHAAR_NUMBER": 0.95,
            "ADDRESS": 0.1,
        },
    }
    back = {
        "extracted_data": {"ADDRESS": "Back Address"},
        "confidence_scores": {"ADDRESS": 0.88},
    }

    merged_data, merged_conf = api_main._merge_front_back(front, back)

    assert merged_data == {
        "NAME": "Front Name",
        "DOB": "01/01/1990",
        "AADHAAR_NUMBER": "1000 0000 0004",
        "ADDRESS": "Back Address",
    }
    assert merged_conf == {
        "NAME": 0.9,
        "DOB": 0.8,
        "AADHAAR_NUMBER": 0.95,
        "ADDRESS": 0.88,
    }


def test_verhoeff_validate_known_values():
    assert api_main.verhoeff_validate("100000000004") is True
    assert api_main.verhoeff_validate("100000000005") is False
    assert api_main.verhoeff_validate("ABC") is False


@pytest.mark.asyncio
async def test_rate_limit_check_halts_when_threshold_met(monkeypatch):
    monkeypatch.setattr(api_main, "active_requests", {"a": {}, "b": {}})
    monkeypatch.setitem(api_main.CONFIG["api"], "max_concurrent_requests", 1)

    allowed, message = await api_main.rate_limit_check()

    assert allowed is False
    assert "Too many" in message


@pytest.mark.asyncio
async def test_process_image_async_success(monkeypatch, tmp_path):
    class DummyPipeline:
        is_initialized = True

        async def process(self, image_path, extract_entities, confidence_threshold):
            DummyPipeline.called = (image_path, tuple(extract_entities), confidence_threshold)
            with open(image_path, "rb") as fh:
                DummyPipeline.payload = fh.read()
            return {
                "entities": {"NAME": "Tester"},
                "ocr_text": "hello",
                "ocr_details": {"avg_confidence": 0.85, "total_lines": 7},
            }

    monkeypatch.setattr(api_main, "ocr_pipeline", DummyPipeline())
    monkeypatch.setattr(api_main, "TEMP_DIR", tmp_path)

    result = await api_main.process_image_async(b"raw-image", "req-123", ["NAME"], 0.7)

    assert result["status"] == "success"
    assert result["extracted_data"] == {"NAME": "Tester"}
    assert result["meta"] == {"avg_conf": 0.85, "segments": 7}
    assert DummyPipeline.payload == b"raw-image"


@pytest.mark.asyncio
async def test_process_image_async_pdf_import_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "ocr_pipeline", SimpleNamespace(is_initialized=True))
    monkeypatch.setattr(api_main, "TEMP_DIR", tmp_path)

    orig_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "fitz":
            raise ImportError("fitz not available")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(api_main.AppError):
        await api_main.process_image_async(b"%PDF-1.7\ncontent", "req-pdf", ["NAME"], 0.5)


@pytest.mark.asyncio
async def test_process_image_async_init_failure(monkeypatch, tmp_path):
    async def fake_init():
        return False

    monkeypatch.setattr(api_main, "ocr_pipeline", None)
    monkeypatch.setattr(api_main, "initialize_pipeline", fake_init)
    monkeypatch.setattr(api_main, "TEMP_DIR", tmp_path)

    with pytest.raises(api_main.OCRNotInitialized):
        await api_main.process_image_async(b"abc", "req-init", ["NAME"], 0.5)


@pytest.mark.asyncio
async def test_startup_event_initializes(monkeypatch):
    logs: list[str] = []

    class DummyLogger:
        def info(self, msg):
            logs.append(msg)

        def warning(self, msg):
            logs.append(msg)

    class DummyEngine:
        called = False

        async def ocr(self, _blank):
            type(self).called = True
            return {}

        def get_model_source(self):
            return {"mode": "local", "det": "d", "rec": "r", "cls": "c"}

    async def fake_init():
        api_main.ocr_pipeline = SimpleNamespace(ocr_engine=DummyEngine(), is_initialized=True)
        return True

    monkeypatch.setattr(api_main, "setup_logging", lambda: DummyLogger())
    monkeypatch.setattr(api_main, "validate_config", lambda: True)
    monkeypatch.setattr(api_main, "initialize_pipeline", fake_init)
    monkeypatch.setattr(api_main, "register_exception_handlers", lambda app, cfg: None)
    monkeypatch.setitem(api_main.CONFIG["logging"], "enable_request_id", False)

    await api_main.startup_event()

    assert DummyEngine.called is True
    assert any("Aadhaar OCR Service Started" in msg for msg in logs)


@pytest.mark.asyncio
async def test_shutdown_event_waits_for_requests(monkeypatch):
    class DummyLogger:
        def __init__(self):
            self.messages = []

        def info(self, msg):
            self.messages.append(msg)

    dummy_logger = DummyLogger()

    async def fake_cleanup():
        fake_cleanup.called = True

    fake_cleanup.called = False

    async def fast_sleep(_seconds):
        fast_sleep.called = True

    fast_sleep.called = False

    monkeypatch.setattr(api_main, "get_logger", lambda: dummy_logger)
    monkeypatch.setattr(api_main, "cleanup_pipeline", fake_cleanup)
    monkeypatch.setattr(api_main.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(api_main, "active_requests", {"req": {}})

    await api_main.shutdown_event()

    assert fake_cleanup.called is True
    assert fast_sleep.called is True
    assert any("Shutdown Complete" in msg for msg in dummy_logger.messages)


@pytest.mark.asyncio
async def test_not_found_handler_returns_problem_json():
    response = await api_main.not_found_handler(SimpleNamespace(), Exception())
    assert response.status_code == 404
    body = json.loads(response.body)
    assert body["error_code"] == "not_found"


@pytest.mark.asyncio
async def test_internal_error_handler_masks_exception(monkeypatch):
    class DummyLogger:
        def __init__(self):
            self.logged = []

        def error(self, msg):
            self.logged.append(msg)

    dummy_logger = DummyLogger()
    monkeypatch.setattr(api_main, "get_logger", lambda: dummy_logger)

    response = await api_main.internal_error_handler(SimpleNamespace(), RuntimeError("boom"))
    assert response.status_code == 500
    body = json.loads(response.body)
    assert body["error_code"] == "internal_server_error"
    assert any("boom" in msg for msg in dummy_logger.logged)


def test_validate_image_quality_rejects_large_payload(monkeypatch):
    monkeypatch.setattr(api_main, "MAX_IMAGE_SIZE", 10)
    ok, msg = api_main.validate_image_quality(b"x" * 20)
    assert not ok
    assert "exceeds" in msg


def test_validate_image_quality_detects_blurry(monkeypatch):
    class DummyLaplacian:
        def __init__(self, value):
            self._value = value

        def var(self):
            return self._value

    monkeypatch.setattr(api_main.cv2, "Laplacian", lambda *_args, **_kwargs: DummyLaplacian(10.0))
    ok, msg = api_main.validate_image_quality(_image_bytes())
    assert not ok
    assert "blurry" in msg.lower()


def test_validate_image_quality_warns_low_resolution(monkeypatch):
    class DummyLaplacian:
        def __init__(self, value):
            self._value = value

        def var(self):
            return self._value

    monkeypatch.setattr(api_main.cv2, "Laplacian", lambda *_args, **_kwargs: DummyLaplacian(200.0))
    ok, msg = api_main.validate_image_quality(_image_bytes(width=150, height=120))
    assert ok
    assert "low_resolution" in msg


def test_validate_image_quality_handles_pdf(monkeypatch):
    _install_fake_fitz(monkeypatch)
    class DummyLaplacian:
        def var(self):
            return 200.0

    monkeypatch.setattr(api_main.cv2, "Laplacian", lambda *_args, **_kwargs: DummyLaplacian())
    ok, msg = api_main.validate_image_quality(b"%PDF-1.7 sample")
    assert ok
    assert msg in {"OK", "WARN: low_resolution"} or msg.startswith("WARN")


def test_validate_image_quality_pdf_render_failure(monkeypatch):
    _install_fake_fitz(monkeypatch, page_count=0)
    ok, msg = api_main.validate_image_quality(b"%PDF-1.7 sample")
    assert not ok
    assert "PDF" in msg


def test_validate_image_quality_pdf_open_error(monkeypatch):
    _install_fake_fitz(monkeypatch, raise_open=True)
    ok, msg = api_main.validate_image_quality(b"%PDF-1.7 sample")
    assert not ok
    assert "PDF" in msg