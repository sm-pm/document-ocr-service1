from config import config as cfg
import src.ocr as ocr_module


def test_dir_if_present_detects_valid_model_dir(tmp_path):
    model_dir = tmp_path / "det"
    model_dir.mkdir()
    (model_dir / "inference.yml").write_text("ok")

    assert ocr_module._dir_if_present(model_dir) == str(model_dir)


def test_dir_if_present_suppresses_missing_files(tmp_path):
    model_dir = tmp_path / "rec"
    model_dir.mkdir()

    assert ocr_module._dir_if_present(model_dir) is None


def test_create_ocr_engine_uses_configured_dirs(monkeypatch):
    captures = {}

    class DummyEngine:
        def __init__(self, model_dirs, ocr_params, use_onnx=False):
            captures["model_dirs"] = model_dirs
            captures["ocr_params"] = ocr_params
            captures["use_onnx"] = use_onnx

    monkeypatch.setattr(ocr_module, "LeanPaddleOCR", DummyEngine)

    custom_cfg = {
        "det_model_dir": "det-path",
        "rec_model_dir": "rec-path",
        "cls_model_dir": "cls-path",
        "det_db_thresh": 0.42,
        "det_db_box_thresh": 0.73,
        "det_db_unclip_ratio": 2.0,
    }

    monkeypatch.setitem(cfg.CONFIG, "ocr", custom_cfg)
    monkeypatch.setitem(ocr_module.CONFIG, "ocr", custom_cfg)

    engine = ocr_module.create_ocr_engine()

    assert captures["model_dirs"] == {
        "det": "det-path",
        "rec": "rec-path",
        "cls": "cls-path",
    }
    assert captures["ocr_params"] == {
        "det_db_thresh": 0.42,
        "det_db_box_thresh": 0.73,
        "det_db_unclip_ratio": 2.0,
    }
    assert isinstance(engine, DummyEngine)
