"""E2E smoke test for the base64 endpoint using a tiny image.

This exercises the FastAPI stack end-to-end without requiring heavy OCR models,
by leveraging the early image quality gate to return a graceful failure payload.
Uses httpx.ASGITransport for compatibility with modern httpx/starlette.
"""

import pytest
import httpx

from api.main import app


@pytest.mark.asyncio
async def test_base64_low_quality_returns_failed_status():
    # 1x1 transparent PNG (valid image but too small/blurred for OCR)
    tiny_png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8BwQACfsD/VPgXh8AAAAASUVORK5CYII="
    )
    payload = {"image_base64": tiny_png_b64}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/extract-base64", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("status") == "failed"
        assert data.get("code") == "low_quality"
