import httpx
import pytest
from fastapi import FastAPI

from src.api.middleware import RequestIdMiddleware, get_request_id, set_request_id


@pytest.mark.asyncio
async def test_request_id_middleware_generates_and_propagates_id():
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)

    @app.get("/rid")
    async def rid():
        return {"request_id": get_request_id()}

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/rid")

    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"]
    assert resp.headers["X-Request-ID"] == body["request_id"]


@pytest.mark.asyncio
async def test_request_id_middleware_respects_incoming_header():
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)

    @app.get("/rid")
    async def rid():
        return {"request_id": get_request_id()}

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/rid", headers={"X-Request-ID": "abc-123"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "abc-123"
    assert resp.headers["X-Request-ID"] == "abc-123"


def test_set_request_id_helpers_roundtrip():
    set_request_id("custom")
    assert get_request_id() == "custom"
    set_request_id(None)
    assert get_request_id() is None
