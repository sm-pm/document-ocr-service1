import asyncio
import json
import sys
import os
import tempfile
from pathlib import Path

from src.pipeline.ocr_pipeline import AadhaarOCRPipeline


async def main(path_str: str):
    p = AadhaarOCRPipeline()
    ok = await p.initialize()
    if not ok:
        print('Initialization failed', file=sys.stderr)
        return 2

    path = Path(path_str)
    temp_img = None
    try:
        if path.suffix.lower() == '.pdf':
            try:
                import fitz  # PyMuPDF
            except Exception:
                print('PDF support requires PyMuPDF. Install with `pip install PyMuPDF`', file=sys.stderr)
                return 2
            # render first page at 2x for OCR
            doc = fitz.open(str(path))
            if doc.page_count < 1:
                print('PDF contains no pages', file=sys.stderr)
                return 2
            page = doc.load_page(0)
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            fd, tmp_path = tempfile.mkstemp(suffix='.jpg')
            os.close(fd)
            pix.save(tmp_path)
            temp_img = tmp_path
            img_path = temp_img
        else:
            img_path = str(path)

        res = await p.process_image(img_path)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    finally:
        try:
            if temp_img and os.path.exists(temp_img):
                os.unlink(temp_img)
        except Exception:
            pass


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python scripts/run_single_image.py <image_path>')
        sys.exit(2)
    path = sys.argv[1]
    sys.exit(asyncio.run(main(path)))
