import os
import sys
import types

import numpy as np
import pytest

from src.ocr.lean_paddle_wrapper import LeanPaddleOCR


class _DummyPaddleOCR:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def ocr(self, image):
        return [
            [
                [
                    [[0, 0], [1, 0], [1, 1], [0, 1]],
                    ("HELLO", 0.95),
                ]
            ]
        ]


def _patch_dependencies(monkeypatch):
    monkeypatch.setattr("src.ocr.lean_paddle_wrapper.validate_paddle_models", lambda: True)
    fake_module = types.SimpleNamespace(PaddleOCR=_DummyPaddleOCR)
    monkeypatch.setitem(sys.modules, "paddleocr", fake_module)


def _ready_engine_with_response(response):
    engine = LeanPaddleOCR()
    class _StubEngine:
        def __init__(self, payload):
            self.payload = payload

        def ocr(self, image):
            return self.payload() if callable(self.payload) else self.payload

    engine._ocr_engine = _StubEngine(response)
    engine.is_initialized = True
    return engine


@pytest.mark.asyncio
async def test_lean_paddle_wrapper_ocr_flow(monkeypatch):
    _patch_dependencies(monkeypatch)

    engine = LeanPaddleOCR()
    ok = await engine.initialize()
    assert ok is True

    image = np.zeros((32, 32, 3), dtype=np.uint8)
    result = await engine.ocr(image)

    assert result["lines"] == ["HELLO"]
    assert result["line_confidences"] == [0.95]
    assert result["detected_boxes"] == 1

    await engine.cleanup()


@pytest.mark.asyncio
async def test_initialize_cache_mode_when_models_missing(monkeypatch):
    _patch_dependencies(monkeypatch)
    monkeypatch.setattr("src.ocr.lean_paddle_wrapper.validate_paddle_models", lambda: False)

    engine = LeanPaddleOCR()
    ok = await engine.initialize()
    assert ok is True


@pytest.mark.asyncio
async def test_initialize_returns_false_when_model_dirs_present(monkeypatch):
    monkeypatch.setattr("src.ocr.lean_paddle_wrapper.validate_paddle_models", lambda: False)
    engine = LeanPaddleOCR(model_dirs={"det": "det-path"})
    ok = await engine.initialize()
    assert ok is False


@pytest.mark.asyncio
async def test_initialize_offline_mode_patches_requests(monkeypatch):
    _patch_dependencies(monkeypatch)
    monkeypatch.setenv("AOS_OFFLINE", "1")

    class DummyRequests:
        def __init__(self):
            self.head = lambda *_a, **_k: None

    dummy_requests = DummyRequests()
    monkeypatch.setitem(sys.modules, "requests", dummy_requests)

    engine = LeanPaddleOCR()
    ok = await engine.initialize()
    assert ok is True
    assert dummy_requests.head.__name__ == "_fast_head"


@pytest.mark.asyncio
async def test_initialize_sets_local_model_source(monkeypatch):
    _patch_dependencies(monkeypatch)
    engine = LeanPaddleOCR(model_dirs={"det": "det-dir"})
    ok = await engine.initialize()
    assert ok is True
    source = engine.get_model_source()
    assert source["mode"] == "local"
    assert source["det"] == "det-dir"


def test_preprocess_returns_original_on_error(monkeypatch):
    engine = LeanPaddleOCR()
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("src.ocr.lean_paddle_wrapper.cv2.fastNlMeansDenoisingColored", _boom)

    output = engine.preprocess(image)
    assert output is image


def test_postprocess_filters_low_confidence():
    engine = LeanPaddleOCR()
    inputs = [
        ("HELLO", 0.95),
        ("DOB:01/01/1990", 0.10),
    ]

    result = engine.postprocess(inputs)

    assert result["lines"] == ["HELLO"]
    assert "DOB: 01/01/1990" not in result["text"]  # low-confidence entry removed


@pytest.mark.asyncio
async def test_detect_handles_dict_payload():
    boxes = [[[0, 0], [1, 0], [1, 1], [0, 1]]]
    engine = _ready_engine_with_response([{"dt_polys": boxes}])

    output = await engine.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    assert output == boxes


@pytest.mark.asyncio
async def test_detect_handles_list_payload():
    payload = [
        [
            [
                [[0, 0], [1, 0], [1, 1], [0, 1]],
                ("TXT", (0.8)),
            ]
        ]
    ]
    engine = _ready_engine_with_response(payload)

    output = await engine.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    assert output == [[[0, 0], [1, 0], [1, 1], [0, 1]]]


@pytest.mark.asyncio
async def test_detect_handles_rec_polys_dict():
    payload = [{"rec_polys": [[[2, 2], [4, 2], [4, 4], [2, 4]]]}]
    engine = _ready_engine_with_response(payload)

    boxes = await engine.detect(np.zeros((4, 4, 3), dtype=np.uint8))
    assert boxes == [[[2, 2], [4, 2], [4, 4], [2, 4]]]


@pytest.mark.asyncio
async def test_detect_returns_empty_on_exception():
    engine = LeanPaddleOCR()

    class FailingEngine:
        def ocr(self, image):  # noqa: D401
            raise RuntimeError("fail")

    engine._ocr_engine = FailingEngine()
    engine.is_initialized = True

    boxes = await engine.detect(np.zeros((2, 2, 3), dtype=np.uint8))
    assert boxes == []


@pytest.mark.asyncio
async def test_recognize_handles_dict_payload():
    response = [{"rec_texts": ["A"], "rec_scores": [0.9]}]
    engine = _ready_engine_with_response(response)

    output = await engine.recognize(np.zeros((8, 8, 3), dtype=np.uint8), [])
    assert output == [("A", 0.9)]


@pytest.mark.asyncio
async def test_recognize_handles_list_payload():
    payload = [
        [
            [
                [[0, 0], [1, 0], [1, 1], [0, 1]],
                ("B", 0.85),
            ]
        ]
    ]
    engine = _ready_engine_with_response(payload)

    output = await engine.recognize(np.zeros((8, 8, 3), dtype=np.uint8), [])
    assert output == [("B", 0.85)]


@pytest.mark.asyncio
async def test_recognize_returns_empty_on_exception():
    engine = LeanPaddleOCR()

    class FailingEngine:
        def ocr(self, image):  # noqa: D401
            raise RuntimeError("fail")

    engine._ocr_engine = FailingEngine()
    engine.is_initialized = True

    result = await engine.recognize(np.zeros((2, 2, 3), dtype=np.uint8), [])
    assert result == []


def test_clean_text_for_aadhaar_normalizes_tokens():
    engine = LeanPaddleOCR()
    text = "DOB:01/01/1990 Address:123 Main"
    cleaned = engine._clean_text_for_aadhaar(text)
    assert "DOB: 01/01/1990" in cleaned
    assert "Address: 123" in cleaned


def test_postprocess_handles_exception(monkeypatch):
    engine = LeanPaddleOCR()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("fail")

    monkeypatch.setattr(engine, "_clean_text_for_aadhaar", _boom)
    result = engine.postprocess([("A", 0.9)])
    assert result["lines"] == []


@pytest.mark.asyncio
async def test_ocr_gracefully_handles_engine_failure():
    def _raise():
        raise RuntimeError("fail")

    engine = _ready_engine_with_response(lambda: (_raise()))

    result = await engine.ocr(np.zeros((8, 8, 3), dtype=np.uint8), preprocessed=True)
    assert result["text"] == ""
    assert result["detected_boxes"] == 0


@pytest.mark.asyncio
async def test_ocr_handles_dict_payload(monkeypatch):
    boxes = [[[1, 1], [2, 1], [2, 2], [1, 2]]]

    def _response():
        return [{"dt_polys": boxes, "rec_texts": ["OK"], "rec_scores": [0.91]}]

    engine = _ready_engine_with_response(_response)
    result = await engine.ocr(np.zeros((8, 8, 3), dtype=np.uint8), preprocessed=True)
    assert result["lines"] == ["OK"]
    assert result["detected_boxes"] == 1
    assert result["boxes"] == boxes


def test_get_model_source_returns_copy():
    engine = LeanPaddleOCR(model_dirs={"det": "det-dir"})
    snapshot = engine.get_model_source()
    snapshot["mode"] = "mutated"
    assert engine.get_model_source()["mode"] != "mutated"
