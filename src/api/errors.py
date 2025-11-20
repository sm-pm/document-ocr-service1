"""Centralized typed error system for Aadhaar OCR service.

Defines AppError base and domain-specific errors with error codes and HTTP
status codes. These are handled by global exception handlers to produce a
canonical RFC7807-inspired JSON error schema.
"""
from __future__ import annotations

from typing import Any, Dict, Optional


class AppError(Exception):
    error_code: str = "APP_ERROR"
    title: str = "Application error"
    status_code: int = 500
    retry_after: Optional[int] = None  # seconds

    def __init__(self, detail: str = "", *, extra: Optional[Dict[str, Any]] = None, retry_after: Optional[int] = None) -> None:
        super().__init__(detail)
        self.detail = detail or self.title
        self.extra = extra or {}
        if retry_after is not None:
            self.retry_after = retry_after

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.error_code,
            "title": self.title,
            "status_code": self.status_code,
            "detail": self.detail,
            "extra": self.extra,
            "retry_after": self.retry_after,
        }


# 4xx client-side errors
class InvalidPayload(AppError):
    error_code = "INVALID_PAYLOAD"
    title = "Invalid payload"
    status_code = 400


class ValidationFailed(AppError):
    error_code = "VALIDATION_ERROR"
    title = "Request validation failed"
    status_code = 422


class ImageTooBlurry(AppError):
    error_code = "IMAGE_TOO_BLURRY"
    title = "Image too blurry"
    status_code = 422


class AadhaarNotFound(AppError):
    error_code = "AADHAAR_NOT_FOUND"
    title = "Aadhaar not found"
    status_code = 422


class ChecksumFailed(AppError):
    error_code = "CHECKSUM_FAILED"
    title = "Aadhaar checksum failed"
    status_code = 422


class TooManyRequests(AppError):
    error_code = "TOO_MANY_REQUESTS"
    title = "Too many requests"
    status_code = 429


# 5xx server-side
class OCRNotInitialized(AppError):
    error_code = "OCR_NOT_INITIALIZED"
    title = "OCR not initialized"
    status_code = 503


class OCREngineError(AppError):
    error_code = "OCR_ENGINE_ERROR"
    title = "OCR engine error"
    status_code = 500


class InternalError(AppError):
    error_code = "INTERNAL_ERROR"
    title = "Internal server error"
    status_code = 500


ERROR_CODE_MAP = {
    "INVALID_PAYLOAD": InvalidPayload,
    "VALIDATION_ERROR": ValidationFailed,
    "IMAGE_TOO_BLURRY": ImageTooBlurry,
    "AADHAAR_NOT_FOUND": AadhaarNotFound,
    "CHECKSUM_FAILED": ChecksumFailed,
    "TOO_MANY_REQUESTS": TooManyRequests,
    "OCR_NOT_INITIALIZED": OCRNotInitialized,
    "OCR_ENGINE_ERROR": OCREngineError,
    "INTERNAL_ERROR": InternalError,
}
