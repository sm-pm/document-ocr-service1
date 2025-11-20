"""FastAPI exception handlers emitting canonical problem+json errors.

Handlers cover AppError, RequestValidationError, Starlette/HTTPException, and
uncaught Exception. Shape is RFC7807-inspired with fields: type, title, status,
detail, instance, error_code, timestamp, and optional request_id and errors[].
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .errors import (
    AppError,
    InvalidPayload,
    ValidationFailed,
    TooManyRequests,
    InternalError,
)
from .middleware import get_request_id
from config.config import CONFIG


# Configurable base for RFC7807 type URIs; default to a safe local namespace or URN.
PROBLEM_TYPE_BASE = (
    (CONFIG.get("errors", {}) or {}).get("type_base")
    or "https://errors.local/olsc"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _build_problem(
    *,
    error_code: str,
    title: str,
    status: int,
    detail: str,
    instance: str,
    include_request_id: bool,
    errors: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "type": f"{PROBLEM_TYPE_BASE}/{error_code}",
        "title": title,
        "status": status,
        "detail": detail,
        "instance": instance,
        "error_code": error_code,
        "timestamp": _utc_now_iso(),
    }
    if errors:
        body["errors"] = errors
    if include_request_id:
        rid = get_request_id()
        if rid:
            body["request_id"] = rid
    return body


def register_exception_handlers(app: FastAPI, config: Dict[str, Any]) -> None:
    enable_structured = bool(config.get("errors", {}).get("enable_structured_errors", True))

    async def handle_app_error(request: Request, exc: AppError):
        include_request_id = bool(config.get("logging", {}).get("enable_request_id", False))
        problem = _build_problem(
            error_code=exc.error_code,
            title=exc.title,
            status=exc.status_code,
            detail=exc.detail,
            instance=str(request.url.path),
            include_request_id=include_request_id,
            errors=exc.extra.get("errors") if isinstance(exc.extra, dict) else None,
        )
        headers = {"Content-Type": "application/problem+json"}
        if include_request_id and get_request_id():
            headers["X-Request-ID"] = get_request_id()  # type: ignore[arg-type]
        if exc.retry_after:
            headers["Retry-After"] = str(exc.retry_after)
        return JSONResponse(status_code=exc.status_code, content=problem, headers=headers)

    async def handle_validation_error(request: Request, exc: RequestValidationError):
        include_request_id = bool(config.get("logging", {}).get("enable_request_id", False))
        errors_list: List[Dict[str, Any]] = []
        try:
            for err in exc.errors():
                loc = ".".join(str(x) for x in err.get("loc", []) if x is not None)
                errors_list.append({
                    "field": loc or "request",
                    "message": err.get("msg", "validation error"),
                    "type": err.get("type", ""),
                })
        except Exception:
            errors_list = [{"field": "request", "message": "validation error"}]
        problem = _build_problem(
            error_code=ValidationFailed.error_code,
            title=ValidationFailed.title,
            status=ValidationFailed.status_code,
            detail="Request validation failed",
            instance=str(request.url.path),
            include_request_id=include_request_id,
            errors=errors_list,
        )
        headers = {"Content-Type": "application/problem+json"}
        if include_request_id and get_request_id():
            headers["X-Request-ID"] = get_request_id()  # type: ignore[arg-type]
        return JSONResponse(status_code=ValidationFailed.status_code, content=problem, headers=headers)

    async def handle_http_exception(request: Request, exc: StarletteHTTPException):
        include_request_id = bool(config.get("logging", {}).get("enable_request_id", False))
        # Map 429 to typed error with optional Retry-After
        if exc.status_code == 429:
            app_exc = TooManyRequests(detail=str(exc.detail) if exc.detail else "Too many requests")
            return await handle_app_error(request, app_exc)
        # Map 400 to InvalidPayload
        if exc.status_code == 400:
            app_exc = InvalidPayload(detail=str(exc.detail) if exc.detail else "Invalid request")
            return await handle_app_error(request, app_exc)
        # Otherwise generic mapping
        problem = _build_problem(
            error_code=f"HTTP_{exc.status_code}",
            title=str(exc.detail) if exc.detail else "HTTP error",
            status=exc.status_code,
            detail=str(exc.detail) if exc.detail else "",
            instance=str(request.url.path),
            include_request_id=include_request_id,
        )
        headers = {"Content-Type": "application/problem+json"}
        if include_request_id and get_request_id():
            headers["X-Request-ID"] = get_request_id()  # type: ignore[arg-type]
        return JSONResponse(status_code=exc.status_code, content=problem, headers=headers)

    async def handle_generic_exception(request: Request, exc: Exception):
        include_request_id = bool(config.get("logging", {}).get("enable_request_id", False))
        # Log stack trace via standard logger; avoid exposing in body
        try:
            import logging
            logging.getLogger("AadhaarOCRService").exception("Unhandled exception")
        except Exception:
            pass
        app_exc = InternalError(detail="An unexpected error occurred")
        return await handle_app_error(request, app_exc)

    # Only register if structured errors are enabled (default True). If disabled,
    # FastAPI defaults will be used to preserve legacy behavior.
    if enable_structured:
        app.add_exception_handler(AppError, handle_app_error)
        app.add_exception_handler(RequestValidationError, handle_validation_error)
        app.add_exception_handler(StarletteHTTPException, handle_http_exception)
        app.add_exception_handler(Exception, handle_generic_exception)
