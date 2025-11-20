import io
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils import logging_setup


def test_masking_filter_masks_aadhaar():
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="AADHAAR 1234 5678 9123",
        args=(),
        exc_info=None,
    )
    mask_filter = logging_setup.MaskingFilter()
    assert mask_filter.filter(record)
    assert "****" in record.msg


def test_masking_filter_handles_mask_errors(monkeypatch):
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=12,
        msg="value",
        args=(),
        exc_info=None,
    )

    def _boom(*_args, **_kwargs):
        raise RuntimeError("fail")

    monkeypatch.setattr(logging_setup, "mask_aadhaar_in_text", _boom)
    mask_filter = logging_setup.MaskingFilter()
    assert mask_filter.filter(record) is True


def test_request_id_filter_injects_value(monkeypatch):
    monkeypatch.setattr(logging_setup, "get_request_id", lambda: "req-42")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=20,
        msg="hello",
        args=(),
        exc_info=None,
    )
    req_filter = logging_setup.RequestIdFilter()
    assert req_filter.filter(record)
    assert getattr(record, "request_id") == "req-42"


def test_request_id_filter_handles_errors(monkeypatch):
    def _raise():
        raise RuntimeError("boom")

    monkeypatch.setattr(logging_setup, "get_request_id", _raise)
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=30,
        msg="hello",
        args=(),
        exc_info=None,
    )
    req_filter = logging_setup.RequestIdFilter()
    assert req_filter.filter(record)
    assert getattr(record, "request_id") is None


def test_init_logging_configures_handlers(tmp_path):
    cfg = {
        "logging": {
            "enable_json_console": True,
            "enable_plain_file": False,
            "enable_json_file": False,
            "enable_request_id": True,
            "json_file_path": str(tmp_path / "structured.log"),
            "retention_days": 1,
        },
        "paths": {"log_file": str(tmp_path / "plain.log")},
        "monitoring": {},
    }

    logger = logging_setup.init_logging(cfg)

    assert logger.handlers, "expected handlers to be configured"
    assert any(
        isinstance(f, logging_setup.MaskingFilter)
        for handler in logger.handlers
        for f in handler.filters
    )

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(logging_setup.MaskingFilter())
    logger.addHandler(handler)
    logger.info("Masked 4321 8765 2109")
    logger.removeHandler(handler)

    output = stream.getvalue()
    assert "****" in output


def test_json_formatter_handles_invalid_format():
    formatter = logging_setup.JsonFormatter(datefmt="%Q")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg=json.dumps({"event": "extract", "ms": 12}),
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    payload = json.loads(formatted)
    assert payload["event"] == "extract"
    assert payload["ts"].endswith("Z")


def test_json_formatter_falls_back_when_strftime_raises(monkeypatch):
    class DummyDT:
        def __init__(self):
            self.created = 0

        def strftime(self, *_args, **_kwargs):  # noqa: D401
            raise ValueError("bad fmt")

        def isoformat(self, *_, **__):
            return "fallbackZ"

    class DummyDatetime:
        def fromtimestamp(self, *_args, **_kwargs):
            return DummyDT()

    monkeypatch.setattr(logging_setup, "datetime", DummyDatetime())
    formatter = logging_setup.JsonFormatter(datefmt="%Q")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=60,
        msg="{}",
        args=(),
        exc_info=None,
    )
    payload = json.loads(formatter.format(record))
    assert payload["ts"] == "fallbackZ"


def test_json_formatter_bubbles_known_fields():
    formatter = logging_setup.JsonFormatter()
    message = json.dumps({
        "event": "verify_completed",
        "ms": 12,
        "entities": {"NAME": "X"},
        "error_code": "ERR",
    })
    record = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=50,
        msg=message,
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    payload = json.loads(formatted)
    assert payload["event"] == "verify_completed"
    assert payload["ms"] == 12
    assert payload["entities"] == {"NAME": "X"}
    assert payload["error_code"] == "ERR"


def test_json_formatter_includes_request_id():
    formatter = logging_setup.JsonFormatter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=70,
        msg="{}",
        args=(),
        exc_info=None,
    )
    setattr(record, "request_id", "rid-9")
    payload = json.loads(formatter.format(record))
    assert payload["request_id"] == "rid-9"


def test_gz_handler_rotates_and_gzips(tmp_path):
    source = tmp_path / "app.log"
    dest = tmp_path / "app.log.1"
    source.write_text("hello")
    handler = logging_setup.GZTimedRotatingFileHandler(str(source))
    handler.close()
    handler.rotate(str(source), str(dest))
    gz_path = Path(str(dest) + ".gz")
    assert gz_path.exists()


def test_init_logging_with_plain_file(tmp_path):
    cfg = {
        "logging": {
            "enable_plain_file": True,
            "enable_json_console": False,
            "enable_json_file": False,
            "enable_request_id": True,
            "json_file_path": str(tmp_path / "structured.log"),
            "retention_days": 1,
        },
        "paths": {"log_file": str(tmp_path / "plain.log")},
        "monitoring": {},
    }

    logger = logging_setup.init_logging(cfg)
    plain_handlers = [h for h in logger.handlers if isinstance(h, logging_setup.GZTimedRotatingFileHandler)]
    assert plain_handlers
    assert any(isinstance(f, logging_setup.RequestIdFilter) for h in plain_handlers for f in h.filters)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)


def test_init_logging_with_queue_handler(tmp_path, monkeypatch):
    cfg = {
        "logging": {
            "enable_json_file": True,
            "use_queue_handler": True,
            "json_file_path": str(tmp_path / "structured.log"),
            "retention_days": 1,
            "enable_request_id": True,
        },
        "paths": {"log_file": str(tmp_path / "plain.log")},
        "errors": {},
        "monitoring": {},
    }

    started = {}

    class DummyListener:
        def __init__(self, queue_obj, handler, respect_handler_level=False):
            started["handler"] = handler

        def start(self):
            started["started"] = True

    monkeypatch.setattr(logging_setup, "QueueListener", DummyListener)

    logger = logging_setup.init_logging(cfg)

    assert any(isinstance(h, logging_setup.QueueHandler) for h in logger.handlers)
    assert started.get("started") is True
    for handler in list(logger.handlers):
        logger.removeHandler(handler)


def test_init_logging_with_json_file_no_queue(tmp_path):
    cfg = {
        "logging": {
            "enable_json_file": True,
            "use_queue_handler": False,
            "json_file_path": str(tmp_path / "structured.log"),
            "retention_days": 1,
            "enable_request_id": False,
        },
        "paths": {"log_file": str(tmp_path / "plain.log")},
        "monitoring": {},
    }

    logger = logging_setup.init_logging(cfg)
    assert any(isinstance(h, logging_setup.GZTimedRotatingFileHandler) for h in logger.handlers)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)


def test_init_logging_initializes_sentry(monkeypatch):
    cfg = {
        "logging": {
            "enable_json_file": False,
            "json_file_path": "unused",
            "enable_plain_file": False,
            "enable_request_id": False,
        },
        "paths": {"log_file": "unused"},
        "monitoring": {"sentry_dsn": "http://example"},
    }

    called = {}

    def _init(dsn, traces_sample_rate=0.0):
        called["dsn"] = dsn

    monkeypatch.setitem(sys.modules, "sentry_sdk", SimpleNamespace(init=_init))

    logger = logging_setup.init_logging(cfg)
    assert called["dsn"] == "http://example"
    # Clean up handlers to avoid bleed across tests
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
