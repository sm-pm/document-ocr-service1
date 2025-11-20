"""Structured logging initialization for Aadhaar OCR service.

- Preserves existing human-readable console output by default.
- Optionally adds JSON file logging with daily rotation and gzip retention.
- Optionally enables a QueueHandler/QueueListener for file IO.
- Masks Aadhaar-like numbers in all log messages using mask_aadhaar.
- Injects request_id into every record when request-id is enabled.
"""
from __future__ import annotations

import io
import json
import gzip
import logging
import queue
import re
import shutil
from datetime import datetime, timezone
from logging.handlers import TimedRotatingFileHandler, QueueHandler, QueueListener
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.masking import mask_aadhaar_in_text
from src.api.middleware import get_request_id


AadhaarPattern = re.compile(r"\b(\d{4})\s?(\d{4})\s?(\d{4})\b")


class MaskingFilter(logging.Filter):
    """Filter that masks Aadhaar-like numbers in log messages."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003 - signature
        try:
            msg = record.getMessage()
            if msg:
                masked = mask_aadhaar_in_text(msg, keep_last=4)
                if masked != msg:
                    # Update the raw msg/args to avoid double formatting
                    record.msg = masked
                    record.args = None
        except Exception:
            pass
        return True


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003 - signature
        try:
            rid = get_request_id()
            setattr(record, "request_id", rid)
        except Exception:
            setattr(record, "request_id", None)
        return True


class JsonFormatter(logging.Formatter):
    def formatTime(self, record: logging.LogRecord, datefmt: Optional[str] = None) -> str:  # noqa: A003
        """Return an ISO8601 UTC timestamp with millisecond precision.

        Python's default logging.Formatter uses time.strftime when a datefmt is
        provided, which doesn't support %f (microseconds) and raises
        ValueError on Windows. We override to use datetime, which supports %f,
        and default to Zulu time.
        """
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
        if datefmt:
            try:
                return dt.strftime(datefmt)
            except Exception:
                # Fallback to a safe default if the provided format is invalid
                return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003 - signature
        base: Dict[str, Any] = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "process": record.process,
            "thread": record.thread,
        }
        # request id
        rid = getattr(record, "request_id", None)
        if rid:
            base["request_id"] = rid
        # Try to parse JSON payload from msg (from log_event), merge selected fields
        try:
            payload = json.loads(base["msg"]) if isinstance(base.get("msg"), str) else None
            if isinstance(payload, dict):
                # Bubble up key fields for easier ingestion
                if "event" in payload:
                    base["event"] = payload.get("event")
                if "ms" in payload:
                    base["ms"] = payload.get("ms")
                if "entities" in payload:
                    base["entities"] = payload.get("entities")
                if "error_code" in payload:
                    base["error_code"] = payload.get("error_code")
        except Exception:
            pass
        return json.dumps(base, ensure_ascii=False)


class GZTimedRotatingFileHandler(TimedRotatingFileHandler):
    """TimedRotatingFileHandler that gzips rotated logs and enforces retention."""

    def __init__(self, filename: str, when: str = "midnight", interval: int = 1, backupCount: int = 14):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        super().__init__(filename, when=when, interval=interval, backupCount=backupCount, encoding="utf-8")

    def rotate(self, source: str, dest: str) -> None:  # type: ignore[override]
        super().rotate(source, dest)
        try:
            # gzip the rotated file
            if Path(dest).exists() and not str(dest).endswith(".gz"):
                gz_path = f"{dest}.gz"
                with open(dest, "rb") as f_in, gzip.open(gz_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
                Path(dest).unlink(missing_ok=True)
        except Exception:
            pass


def init_logging(config: Dict[str, Any]) -> logging.Logger:
    logger = logging.getLogger("AadhaarOCRService")
    logger.setLevel(logging.INFO)

    # Preserve existing console handler format unless JSON console is enabled
    rid_enabled = bool(config.get("logging", {}).get("enable_request_id", False))
    json_console = bool(config.get("logging", {}).get("enable_json_console", False))
    base_fmt = (
        "[%(asctime)s] [%(processName)s:%(process)d-%(threadName)s:%(thread)d] [%(levelname)s] %(message)s"
    )
    # Only include request_id placeholder when feature is enabled to avoid KeyError
    console_formatter = JsonFormatter() if json_console else logging.Formatter(
        base_fmt + (" [rid=%(request_id)s]" if rid_enabled else "")
    )
    # Reset handlers to avoid duplicates on reload
    for h in list(logger.handlers):
        logger.removeHandler(h)

    # Console handler as before
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(MaskingFilter())
    # Inject request_id on all handlers if enabled
    if rid_enabled:
        console_handler.addFilter(RequestIdFilter())
    logger.addHandler(console_handler)

    # Optional plain text file handler to CONFIG.paths.log_file
    if bool(config.get("logging", {}).get("enable_plain_file", False)):
        try:
            log_path = (config.get("paths", {}) or {}).get("log_file")
            if log_path:
                text_handler: logging.Handler = GZTimedRotatingFileHandler(
                    filename=str(log_path), when="midnight", interval=1, backupCount=int(config.get("logging", {}).get("retention_days", 14))
                )
                text_handler.setFormatter(console_formatter)
                text_handler.addFilter(MaskingFilter())
                if rid_enabled:
                    text_handler.addFilter(RequestIdFilter())
                logger.addHandler(text_handler)
        except Exception:
            # Don't fail app startup on handler issues; console logging still works
            pass

    # Optional JSON file handler
    if bool(config.get("logging", {}).get("enable_json_file", False)):
        json_path = config.get("logging", {}).get("json_file_path")
        retention = int(config.get("logging", {}).get("retention_days", 14))
        file_handler: logging.Handler = GZTimedRotatingFileHandler(
            filename=str(json_path), when="midnight", interval=1, backupCount=retention
        )
        file_handler.setFormatter(JsonFormatter())
        file_handler.addFilter(MaskingFilter())
        if rid_enabled:
            file_handler.addFilter(RequestIdFilter())

        if bool(config.get("logging", {}).get("use_queue_handler", False)):
            q: queue.Queue = queue.Queue(-1)
            qh = QueueHandler(q)
            logger.addHandler(qh)
            listener = QueueListener(q, file_handler, respect_handler_level=False)
            listener.daemon = True
            listener.start()
        else:
            logger.addHandler(file_handler)

    # Optional sentry integration
    dsn = (config.get("monitoring", {}) or {}).get("sentry_dsn")
    if dsn:
        try:
            import sentry_sdk  # type: ignore
            sentry_sdk.init(dsn=dsn, traces_sample_rate=0.0)
            logger.info("Sentry SDK initialized")
        except Exception:
            logger.warning("Sentry SDK could not be initialized; continuing without monitoring")

    return logger
