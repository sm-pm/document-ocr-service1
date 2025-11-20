import io
import pytest
import httpx
from PIL import Image
import api.main as api_main

@pytest.mark.asyncio
async def test_debug_verify_print_body():
    # Build image
    img = Image.new("RGB", (16, 16), color=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    data = buf.getvalue()
    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        files = {"aadhaar_front": ("lowq.jpg", data, "image/jpeg")}
        r = await client.post("/api/customer/verify-aadhaar", files=files)
        print("STATUS=", r.status_code)
        print("RESP=", r.text)
        assert r.status_code == 200
