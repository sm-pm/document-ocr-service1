import asyncio
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from config.config import CONFIG
from src.pipeline.ocr_pipeline import (
    AadhaarOCRPipeline,
    AadhaarNotFound,
    InvalidPayload,
    OCREngineError,
    ImageTooBlurry,
    _verhoeff_validate,
    _verhoeff_calc_check_digit,
    _format_aadhaar,
)


class _StubOCREngine:
    def __init__(self, lines, confidences=None, raise_exc=False):
        self._lines = lines
        self._confidences = confidences
        self._raise_exc = raise_exc

    async def initialize(self):
        return True

    async def cleanup(self):
        return None

    async def ocr(self, image, preprocessed=False):
        if self._raise_exc:
            raise RuntimeError("forced ocr failure")
        confidences = self._confidences or [0.95 for _ in self._lines]
        return {
            "lines": list(self._lines),
            "line_confidences": confidences,
            "avg_confidence": float(sum(confidences) / max(1, len(confidences))),
            "total_lines": len(self._lines),
        }


def _write_dummy_image(tmp_path: Path) -> str:
    arr = np.full((800, 800, 3), 255, dtype=np.uint8)
    out_path = tmp_path / "dummy_front.jpg"
    cv2.imwrite(str(out_path), arr)
    return str(out_path)


def _setup_pipeline(monkeypatch, lines, blur_value: float = 500.0, engine=None):
    engine = engine or _StubOCREngine(lines)
    monkeypatch.setattr("src.pipeline.ocr_pipeline.create_ocr_engine", lambda use_onnx=False: engine)
    monkeypatch.setattr("src.pipeline.ocr_pipeline.assess_blur", lambda img, _val=blur_value: _val)
    monkeypatch.setattr("src.pipeline.ocr_pipeline.adaptive_preprocess", lambda img: (img, {"preprocess": "noop"}))
    pipeline = AadhaarOCRPipeline()
    return pipeline


@pytest.mark.asyncio
async def test_pipeline_process_extracts_entities(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "ANITA VERMA",
        "DOB: 15/08/1995",
        "FEMALE",
        "1000 0000 0004",
    ]

    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()

    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    entities = result["entities"]
    assert entities["NAME"] == "ANITA VERMA"
    assert entities["DOB"] == "15/08/1995"
    assert entities["GENDER"] == "Female"
    assert entities["AADHAAR_NUMBER"].endswith("0004")


@pytest.mark.asyncio
async def test_pipeline_raises_when_aadhaar_missing(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "ONLY TEXT",
        "DOB: 01/01/1990",
    ]

    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()

    image_path = _write_dummy_image(tmp_path)
    with pytest.raises(AadhaarNotFound):
        await pipeline.process(image_path)


@pytest.mark.asyncio
async def test_pipeline_rejects_blurry_image(monkeypatch, tmp_path):
    lines = ["TEXT"]

    pipeline = _setup_pipeline(monkeypatch, lines, blur_value=1.0)
    await pipeline.initialize()

    image_path = _write_dummy_image(tmp_path)
    with pytest.raises(ImageTooBlurry):
        await pipeline.process(image_path)


@pytest.mark.asyncio
async def test_pipeline_salvages_name_after_relationship_prefix(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "W/O RAJESH",
        "PRiya Devi",
        "DOB 05/05/1980",
        "GENDER : FEMALE",
        "VID 9601 2345 6789 0123",
        "2712.9582 4951",
    ]

    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    entities = result["entities"]
    assert entities["NAME"].lower() == "priya devi"
    assert entities["DOB"] == "05/05/1980"
    aadhaar_digits = entities["AADHAAR_NUMBER"].replace(" ", "")
    assert len(aadhaar_digits) == 12 and aadhaar_digits.isdigit()


@pytest.mark.asyncio
async def test_pipeline_uses_year_of_birth_fallback(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "SAMEER KUMAR",
        "Valid till 31/12/2025",
        "Year of Birth : 1992",
        "Gender : M",
        "Aadhar No",
        "123456789012",
    ]

    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    entities = result["entities"]
    assert entities["DOB"] == "1992"
    assert entities["NAME"].startswith("SAMEER")


@pytest.mark.asyncio
async def test_pipeline_process_honors_entity_filter(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "KAVITA MEHTA",
        "DOB 07/07/1991",
        "MALE",
        "1234 5678 9012",
    ]

    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path, extract_entities=["NAME"])

    assert "NAME" in result["entities"]
    assert "DOB" not in result["entities"]


@pytest.mark.asyncio
async def test_pipeline_cleanup_invokes_engine_cleanup(monkeypatch):
    pipeline = _setup_pipeline(monkeypatch, ["TEXT"])

    class DummyEngine:
        def __init__(self):
            self.cleaned = False

        async def cleanup(self):
            self.cleaned = True

    dummy = DummyEngine()
    pipeline.ocr_engine = dummy
    pipeline.is_initialized = True

    await pipeline.cleanup()
    assert dummy.cleaned is True
    assert pipeline.is_initialized is False


def test_verhoeff_helpers_cover_common_cases():
    assert _verhoeff_validate("100000000004") is True
    assert _verhoeff_validate("100000000005") is False
    check = _verhoeff_calc_check_digit("10000000000")
    assert isinstance(check, str) and len(check) == 1
    assert _format_aadhaar("123456789012") == "1234 5678 9012"


def test_verhoeff_helpers_handle_invalid_input():
    assert _verhoeff_validate("abcd") is False
    assert _verhoeff_calc_check_digit("abcd") is None


@pytest.mark.asyncio
async def test_pipeline_returns_debug_payload_on_blur(monkeypatch, tmp_path):
    monkeypatch.setitem(CONFIG["errors"], "debug_mode", True)
    pipeline = _setup_pipeline(monkeypatch, [])
    pipeline.ocr_engine = _StubOCREngine([])
    pipeline.is_initialized = True
    monkeypatch.setattr("src.pipeline.ocr_pipeline.assess_blur", lambda _img: 0.0)

    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    assert result["success"] is False
    assert result["ocr_details"].get("status") == "failed"


@pytest.mark.asyncio
async def test_pipeline_handles_aadhaar_digit_fallback(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "WELCOME",
        "RAHUL KUMAR",
        "DOB: 07/07/1991",
        "Gender: M",
        "Ref 2712.9582 4951",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()

    monkeypatch.setitem(CONFIG["processing"], "ocr_max_width", 400)
    resize_called = {}

    def fake_resize(img, size, interpolation):
        resize_called["called"] = True
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    monkeypatch.setattr("src.pipeline.ocr_pipeline.cv2.resize", fake_resize)

    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    entities = result["entities"]
    assert entities["AADHAAR_NUMBER"].replace(" ", "") == "271295824951"
    assert entities["DOB"] == "07/07/1991"
    assert resize_called.get("called") is True


@pytest.mark.asyncio
async def test_pipeline_recovers_dob_from_compact_digits(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "RAVI KUMAR",
        "Valid till 31/12/2025",
        "DOB23071992",
        "MALE",
        "1000 0000 0004",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    assert result["entities"]["DOB"] == "23/07/1992"


@pytest.mark.asyncio
async def test_pipeline_repairs_corrupted_year_digits(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "RITA SHARMA",
        "Valid till 31/12/2025",
        "ID 23079999",
        "Female",
        "1000 0000 0004",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    assert result["entities"]["DOB"] == "23/07/1999"


@pytest.mark.asyncio
async def test_pipeline_finds_dob_from_adjacent_line_when_download_present(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "Download e-Aadhaar 07/07/1991 from portal",
        "RAHUL KUMAR",
        "DOB",
        "07/07/1991",
        "FEMALE",
        "1000 0000 0004",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    assert result["entities"]["DOB"] == "07/07/1991"


@pytest.mark.asyncio
async def test_pipeline_handles_low_confidence_rejection(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "SOME NAME",
        "DOB 01/01/1990",
        "FEMALE",
        "1000 0000 0004",
    ]
    low_conf_engine = _StubOCREngine(lines, confidences=[0.2 for _ in lines])
    pipeline = _setup_pipeline(monkeypatch, lines, engine=low_conf_engine)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)

    with pytest.raises(AadhaarNotFound):
        await pipeline.process(image_path)


@pytest.mark.asyncio
async def test_pipeline_initialize_failure_returns_false(monkeypatch):
    class FailingEngine:
        async def initialize(self):
            return False

    monkeypatch.setattr("src.pipeline.ocr_pipeline.create_ocr_engine", lambda use_onnx=False: FailingEngine())
    pipeline = AadhaarOCRPipeline()
    ok = await pipeline.initialize()
    assert ok is False
    assert pipeline.is_initialized is False


@pytest.mark.asyncio
async def test_pipeline_invalid_image_raises(monkeypatch, tmp_path):
    monkeypatch.setitem(CONFIG["errors"], "debug_mode", False)
    pipeline = _setup_pipeline(monkeypatch, ["TEXT"])
    await pipeline.initialize()
    monkeypatch.setattr("src.pipeline.ocr_pipeline.cv2.imread", lambda _path: None)

    with pytest.raises(InvalidPayload):
        await pipeline.process(str(tmp_path / "missing.jpg"))


@pytest.mark.asyncio
async def test_pipeline_ocr_exception_raises_engine_error(monkeypatch, tmp_path):
    monkeypatch.setitem(CONFIG["errors"], "debug_mode", False)
    lines = [
        "GOVERNMENT OF INDIA",
        "SUNITA",
        "DOB 01/01/1990",
        "FEMALE",
        "1000 0000 0004",
    ]
    failing_engine = _StubOCREngine(lines, raise_exc=True)
    pipeline = _setup_pipeline(monkeypatch, lines, engine=failing_engine)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)

    with pytest.raises(OCREngineError):
        await pipeline.process(image_path)


@pytest.mark.asyncio
async def test_pipeline_flags_digit_name_unreliable(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "AB12",
        "DOB 01/01/1990",
        "MALE",
        "1000 0000 0004",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)

    with pytest.raises(AadhaarNotFound):
        await pipeline.process(image_path)


@pytest.mark.asyncio
async def test_pipeline_salvages_name_after_gender_noise(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "ye MALE",
        "DOB 01/01/1990",
        "SANDEEP MEHRA",
        "MALE",
        "1000 0000 0004",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    assert result["entities"]["NAME"] == "SANDEEP MEHRA"


@pytest.mark.asyncio
async def test_pipeline_handles_dob_marker_same_line(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "RAHUL KUMAR",
        "DOB download 05/05/1980",
        "FEMALE",
        "1000 0000 0004",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    assert result["entities"]["DOB"] == "05/05/1980"


@pytest.mark.asyncio
async def test_pipeline_locates_aadhaar_via_anchor_search(monkeypatch, tmp_path):
    lines = [
        "GOVERNMENT OF INDIA",
        "RAHUL KUMAR",
        "DOB 05/05/1980",
        "FEMALE",
        "1000",
        "0000",
        "0004",
    ]
    pipeline = _setup_pipeline(monkeypatch, lines)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)
    result = await pipeline.process(image_path)

    assert result["entities"]["AADHAAR_NUMBER"] == "1000 0000 0004"


@pytest.mark.asyncio
async def test_pipeline_debug_payload_on_image_load_failure(monkeypatch, tmp_path):
    monkeypatch.setitem(CONFIG["errors"], "debug_mode", True)
    pipeline = _setup_pipeline(monkeypatch, ["TEXT"])
    await pipeline.initialize()
    monkeypatch.setattr("src.pipeline.ocr_pipeline.cv2.imread", lambda _path: None)

    image_path = str(tmp_path / "missing.jpg")
    result = await pipeline.process(image_path)

    assert result["success"] is False
    assert result["ocr_details"]["error"] == "Failed to load image"


@pytest.mark.asyncio
async def test_pipeline_debug_payload_on_ocr_exception(monkeypatch, tmp_path):
    monkeypatch.setitem(CONFIG["errors"], "debug_mode", True)
    lines = [
        "GOVERNMENT OF INDIA",
        "NIDHI ARORA",
        "DOB 11/11/1991",
        "FEMALE",
        "1000 0000 0004",
    ]
    failing_engine = _StubOCREngine(lines, raise_exc=True)
    pipeline = _setup_pipeline(monkeypatch, lines, engine=failing_engine)
    await pipeline.initialize()
    image_path = _write_dummy_image(tmp_path)

    result = await pipeline.process(image_path)

    assert result["success"] is False
    assert "forced ocr failure" in result["ocr_details"].get("error", "")
