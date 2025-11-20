import httpx
import pytest
from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError

from src.api.errors import InvalidPayload, AppError
from src.api.exception_handlers import register_exception_handlers


@pytest.mark.asyncio
async def test_app_error_handler_returns_problem_detail(monkeypatch):
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": True},
    }
    register_exception_handlers(app, config)

    router = APIRouter()

    @router.get("/boom")
    async def boom():
        raise InvalidPayload("bad data")

    app.include_router(router)

    monkeypatch.setattr(
        "src.api.exception_handlers.get_request_id",
        lambda: "req-123",
    )

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/boom")

    assert resp.status_code == 400
    body = resp.json()
    assert body["error_code"] == "INVALID_PAYLOAD"
    assert body["type"].endswith("INVALID_PAYLOAD")
    assert body["request_id"] == "req-123"


@pytest.mark.asyncio
async def test_generic_exception_handler_wraps_internal_error():
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/crash")
    async def crash():
        raise RuntimeError("boom")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/crash")

    assert resp.status_code == 500
    body = resp.json()
    assert body["error_code"] == "INTERNAL_ERROR"
    assert body["title"] == "Internal server error"


@pytest.mark.asyncio
async def test_validation_error_handler_formats_errors():
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/items")
    async def items(count: int):  # pragma: no cover - signature needed for validation
        return {"count": count}

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/items", params={"count": "not-a-number"})

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["errors"][0]["field"].startswith("query")


@pytest.mark.asyncio
async def test_http_exception_handler_maps_429():
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/limit")
    async def limit():
        raise HTTPException(status_code=429, detail="Too many")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/limit")

    assert resp.status_code == 429
    body = resp.json()
    assert body["error_code"] == "TOO_MANY_REQUESTS"


@pytest.mark.asyncio
async def test_http_exception_handler_maps_400_to_invalid_payload():
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/bad")
    async def bad():
        raise HTTPException(status_code=400, detail="bad request")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/bad")

    assert resp.status_code == 400
    assert resp.json()["error_code"] == "INVALID_PAYLOAD"


@pytest.mark.asyncio
async def test_http_exception_handler_generic_maps_status():
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/teapot")
    async def teapot():
        raise HTTPException(status_code=418, detail="i'm a teapot")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/teapot")

    assert resp.status_code == 418
    body = resp.json()
    assert body["error_code"] == "HTTP_418"
    assert body["detail"] == "i'm a teapot"


@pytest.mark.asyncio
async def test_app_error_handler_sets_retry_after(monkeypatch):
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/retry")
    async def retry():
        raise AppError("slow", retry_after=7)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/retry")

    assert resp.headers["Retry-After"] == "7"


@pytest.mark.asyncio
async def test_validation_handler_fallbacks_on_errors(monkeypatch):
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/items")
    async def items(count: int):  # pragma: no cover
        return {"count": count}

    def _broken_errors(self):  # noqa: ANN001
        raise RuntimeError("boom")

    monkeypatch.setattr(RequestValidationError, "errors", _broken_errors, raising=False)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/items", params={"count": "bad"})

    assert resp.status_code == 422
    assert resp.json()["errors"][0]["field"] == "request"


@pytest.mark.asyncio
async def test_http_handler_includes_request_id(monkeypatch):
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": True},
    }
    register_exception_handlers(app, config)

    @app.get("/teapot2")
    async def teapot2():
        raise HTTPException(status_code=418, detail="steep")

    monkeypatch.setattr("src.api.exception_handlers.get_request_id", lambda: "rid-1")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/teapot2")

    assert resp.headers["X-Request-ID"] == "rid-1"


@pytest.mark.asyncio
async def test_generic_handler_logs_even_when_logger_fails(monkeypatch):
    app = FastAPI()
    config = {
        "errors": {"enable_structured_errors": True, "type_base": "urn:test"},
        "logging": {"enable_request_id": False},
    }
    register_exception_handlers(app, config)

    @app.get("/oops")
    async def oops():
        raise RuntimeError("boom")

    import logging

    original_get_logger = logging.getLogger

    def _raise_logger(name=None):  # noqa: ARG001
        if name == "AadhaarOCRService":
            class _BadLogger(logging.getLoggerClass()):  # type: ignore[misc]
                def exception(self, *_args, **_kwargs):  # noqa: D401
                    raise RuntimeError("log fail")

            return _BadLogger(name or "AadhaarOCRService")
        return original_get_logger(name)

    monkeypatch.setattr(logging, "getLogger", _raise_logger)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/oops")

    assert resp.status_code == 500
    assert resp.json()["error_code"] == "INTERNAL_ERROR"
