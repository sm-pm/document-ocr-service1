"""FastAPI application for Aadhaar OCR Service
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
import asyncio
import time
import uuid
import base64
import tempfile
import os
import sys
from datetime import datetime
import json
import traceback
from pathlib import Path
import numpy as np
import cv2
import threading
import re
# ---------------------------------------------------------------------------
# Feature/environment flags (non-breaking defaults)
# ---------------------------------------------------------------------------
ENFORCE_VERHOEFF = os.getenv("ENFORCE_VERHOEFF", "1").lower() in {"1","true","yes","on"}

# Note: python-multipart is listed in requirements and should be installed.
# Avoid injecting stubs for 'multipart' to prevent interfering with Starlette's parser.


# ---------------------------------------------------------------------------
# Unified error response builder (additive: preserves legacy fields)
# ---------------------------------------------------------------------------
def build_error_payload(
    *,
    status: str = "failed",
    error_code: str,
    message: str,
    legacy_code: Optional[str] = None,
    processing_time_ms: Optional[float] = None,
    confidence_scores: Optional[Dict[str, Any]] = None,
    blur_metric: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
    warning: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a non-breaking unified error payload.

    Existing clients may rely on 'code' so we keep it when provided.
    New consumers can use 'error_code'.
    """
    payload: Dict[str, Any] = {
        "status": status,
        "error_code": error_code,
        "message": message,
    }
    if legacy_code:
        payload["code"] = legacy_code  # backward compatibility
    if processing_time_ms is not None:
        payload["processing_time_ms"] = processing_time_ms
    # confidence scores removed from API payloads (no-op kept for backward callers)
    if blur_metric is not None:
        payload["blur_metric"] = blur_metric
    if warning:
        payload["warning"] = warning
    if extra:
        # do not overwrite existing top-level keys
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v
    return payload

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CONFIG, get_logger, setup_logging, validate_config,
    PATH_DIR, TEMP_DIR, SUPPORTED_FORMATS, MAX_IMAGE_SIZE, log_event
)
from src.utils.masking import mask_all_aadhaar_in_entities, mask_aadhaar
from src.api.middleware import RequestIdMiddleware
from src.api.exception_handlers import register_exception_handlers
from src.api.errors import AppError, OCRNotInitialized, AadhaarNotFound

# Initialize logging - production pattern
logger = None

# Global pipeline instance
ocr_pipeline = None

# Request tracking for rate limiting
active_requests = {}
request_count = 0
reload_lock = threading.Lock()

class AadhaarExtractionRequest(BaseModel):
    """Request model for Aadhaar data extraction"""
    request_id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    image_base64: Optional[str] = Field(None, description="Base64 encoded image")
    extract_entities: List[str] = Field(
        default=["NAME", "DOB", "ADDRESS", "AADHAAR_NO"],
        description="List of entities to extract (only NAME, DOB, ADDRESS, AADHAAR_NO supported)"
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for entity extraction"
    )

class AadhaarExtractionResponse(BaseModel):
    """Response model for Aadhaar data extraction"""
    request_id: str
    status: str
    processing_time_ms: float
    timestamp: str
    extracted_data: Dict[str, Any]
    ocr_text: Optional[str] = None
    error_message: Optional[str] = None

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    service: str
    version: str
    uptime_seconds: float
    active_requests: int
    total_requests: int

class AadhaarVerifyResponse(BaseModel):
    """Response model for final verify-aadhaar endpoint"""
    request_id: str
    status: str
    processing_time_ms: float
    timestamp: str
    data: Dict[str, Any]
    verified: Optional[bool] = None
    verification_reason: Optional[str] = None
    error_message: Optional[str] = None

# FastAPI app initialization - production pattern
app = FastAPI(
    title="Aadhaar OCR Service",
    description="Production-grade Aadhaar card OCR and data extraction service",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Optional CORS setup (enabled only if CORS_ORIGINS env var is set)
_cors_origins = os.getenv("CORS_ORIGINS")  # comma-separated origins, e.g. http://localhost:3000,https://app.example.com
if _cors_origins:
    origins = [o.strip() for o in _cors_origins.split(",") if o.strip()]
    allow_headers = os.getenv("CORS_ALLOW_HEADERS", "*")
    allow_methods = os.getenv("CORS_ALLOW_METHODS", "*")
    allow_credentials = os.getenv("CORS_ALLOW_CREDENTIALS", "0").lower() in {"1","true","yes","on"}
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=[m.strip() for m in allow_methods.split(",")] if allow_methods != "*" else ["*"],
        allow_headers=[h.strip() for h in allow_headers.split(",")] if allow_headers != "*" else ["*"],
    )

# Startup time tracking
startup_time = time.time()

async def initialize_pipeline():
    """Initialize OCR and NER pipeline components"""
    global ocr_pipeline
    logger = get_logger()
    
    try:
        logger.info("Initializing OCR and NER pipeline...")
        
        # Import pipeline components
        from src.pipeline.ocr_pipeline import AadhaarOCRPipeline
        
        # Initialize pipeline
        ocr_pipeline = AadhaarOCRPipeline()
        await ocr_pipeline.initialize()
        
        logger.info("Pipeline initialization completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}")
        logger.error(traceback.format_exc())
        return False

async def cleanup_pipeline():
    """Cleanup pipeline resources"""
    global ocr_pipeline
    logger = get_logger()
    
    try:
        if ocr_pipeline:
            await ocr_pipeline.cleanup()
            logger.info("Pipeline cleanup completed")
    except Exception as e:
        logger.error(f"Error during pipeline cleanup: {e}")

def validate_image_file(file: UploadFile) -> tuple[bool, str]:
    """Validate uploaded image file - production pattern"""
    try:
        # Size check is performed after reading bytes (UploadFile has no reliable size attribute)
        
        # Check file extension
        if file.filename:
            file_ext = Path(file.filename).suffix.lower()
            # Accept image formats listed in SUPPORTED_FORMATS and PDF explicitly
            if file_ext != ".pdf" and file_ext not in SUPPORTED_FORMATS:
                return False, f"Unsupported file format. Supported: {', '.join(SUPPORTED_FORMATS)} and .pdf"
        
        # Check content type
        # Allow 'image/*' and PDFs
        if file.content_type and not (file.content_type.startswith('image/') or file.content_type == 'application/pdf'):
            return False, "Invalid content type. Must be an image file or PDF"
        
        return True, "Valid"
        
    except Exception as e:
        return False, f"File validation error: {str(e)}"

def validate_image_quality(image_bytes: bytes) -> tuple[bool, str]:
    """Quick quality screening: resolution and blur check"""
    try:
        if not image_bytes:
            return False, "Empty image data"
        if len(image_bytes) > MAX_IMAGE_SIZE:
            return False, f"Image size exceeds maximum limit of {MAX_IMAGE_SIZE / (1024*1024):.1f}MB"
        # ADDITIVE: Support PDFs by rendering first page for quality assessment.
        # Do NOT alter existing image flow; only extend for PDF bytes.
        is_pdf = False
        try:
            if image_bytes.lstrip().startswith(b"%PDF"):
                is_pdf = True
        except Exception:
            is_pdf = False

        if is_pdf:
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(stream=image_bytes, filetype="pdf")
                try:
                    if doc.page_count < 1:
                        return False, "PDF contains no pages"
                    page = doc.load_page(0)
                    img = None
                    # Try multiple scales for robustness (2.0 primary, then 1.75, 2.5)
                    for scale in (2.0, 1.75, 2.5):
                        try:
                            mat = fitz.Matrix(scale, scale)
                            pix = page.get_pixmap(matrix=mat, alpha=False)
                            arr = np.frombuffer(pix.samples, dtype=np.uint8)
                            channels = pix.n
                            if channels not in (3, 4):
                                continue
                            arr = arr.reshape(pix.height, pix.width, channels)
                            if channels == 4:
                                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                            else:
                                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                            if arr is not None and arr.size > 0:
                                img = arr
                                break
                        except Exception:
                            continue
                    if img is None:
                        return False, "Unable to render PDF page"
                finally:
                    try:
                        doc.close()
                    except Exception:
                        pass
            except Exception:
                return False, "PDF render failed"
        else:
            npbuf = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)
            if img is None:
                return False, "Unable to decode image"
        h, w = img.shape[:2]
        # CONFIG-driven quality thresholds (marked change)
        quality_cfg = CONFIG.get("quality", {})
        min_short_side = int(quality_cfg.get("min_short_side_px", 300))
        # Soft-gate on resolution: warn but do NOT block processing
        # Notebook parity: allow processing even when short side < threshold
        low_res_warn = False
        if min(h, w) < min_short_side:
            low_res_warn = True
        # Blur check (CONFIG-driven)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        fm = cv2.Laplacian(gray, cv2.CV_64F).var()
        strict_blur = float(quality_cfg.get("strict_blur_threshold", 100.0))
        soft_blur = float(quality_cfg.get("soft_blur_threshold", strict_blur * 0.6))
        # Adaptive gating: fail only if below soft threshold; warn if between soft & strict
        if fm < soft_blur:
            return False, "Image too blurry (low blur variance); please retake a clearer photo"
        if fm < strict_blur:
            # If low resolution too, surface combined warning
            return True, "WARN: low_blur" + ("; low_resolution" if low_res_warn else "")
        # High enough blur metric; pass with optional low-resolution warning
        return True, ("WARN: low_resolution" if low_res_warn else "OK")
    except Exception as e:
        return False, f"Image quality validation error: {e}"

def verhoeff_validate(num: str) -> bool:
    """Validate a numeric string using the Verhoeff checksum algorithm.

    Returns True if valid, False otherwise.
    """
    d = [
        [0,1,2,3,4,5,6,7,8,9],
        [1,2,3,4,0,6,7,8,9,5],
        [2,3,4,0,1,7,8,9,5,6],
        [3,4,0,1,2,8,9,5,6,7],
        [4,0,1,2,3,9,5,6,7,8],
        [5,9,8,7,6,0,4,3,2,1],
        [6,5,9,8,7,1,0,4,3,2],
        [7,6,5,9,8,2,1,0,4,3],
        [8,7,6,5,9,3,2,1,0,4],
        [9,8,7,6,5,4,3,2,1,0],
    ]
    p = [
        [0,1,2,3,4,5,6,7,8,9],
        [1,5,7,6,2,8,3,0,9,4],
        [5,8,0,3,7,9,6,1,4,2],
        [8,9,1,6,0,4,3,5,2,7],
        [9,4,5,3,1,2,6,8,7,0],
        [4,2,8,6,5,7,3,9,0,1],
        [2,7,9,3,8,0,6,4,1,5],
        [7,0,4,6,9,1,3,2,5,8],
    ]
    try:
        c = 0
        for i, ch in enumerate(reversed(num)):
            c = d[c][p[i % 8][int(ch)]]
        return c == 0
    except Exception:
        return False

async def process_image_async(
    image_data: bytes,
    request_id: str,
    extract_entities: List[str],
    confidence_threshold: float
) -> Dict[str, Any]:
    """Asynchronous image processing with proper error handling"""
    logger = get_logger()
    
    try:
        # Ensure OCR pipeline is initialized (handles in-process test clients without lifespan)
        global ocr_pipeline
        if ocr_pipeline is None or not getattr(ocr_pipeline, "is_initialized", False):
            init_ok = await initialize_pipeline()
            if not init_ok:
                raise OCRNotInitialized("OCR pipeline not initialized")

        # Create temporary file for processing. Support PDF by rendering first page to an image.
        temp_pdf_path = None
        temp_img_path = None
        temp_file_path = None
        try:
            is_pdf = False
            try:
                if image_data and image_data.lstrip().startswith(b"%PDF"):
                    is_pdf = True
            except Exception:
                is_pdf = False

            if is_pdf:
                # Write PDF to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf', dir=TEMP_DIR) as tf:
                    tf.write(image_data)
                    temp_pdf_path = tf.name
                # Render first page via PyMuPDF (fitz)
                try:
                    import fitz  # PyMuPDF
                except Exception as ie:
                    raise AppError("PDF support requires PyMuPDF (install PyMuPDF/PyMuPDF>=1.18)")
                doc = fitz.open(temp_pdf_path)
                try:
                    if doc.page_count < 1:
                        raise AppError("PDF contains no pages")
                    page = doc.load_page(0)
                    mat = fitz.Matrix(2.0, 2.0)
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    fd, temp_img_path = tempfile.mkstemp(suffix='.jpg', dir=TEMP_DIR)
                    os.close(fd)
                    pix.save(temp_img_path)
                    temp_file_path = temp_img_path
                finally:
                    try:
                        doc.close()
                    except Exception:
                        pass
            else:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix='.jpg',
                    dir=TEMP_DIR
                ) as temp_file:
                    temp_file.write(image_data)
                    temp_file_path = temp_file.name

            # Process through pipeline
            result = await ocr_pipeline.process(
                image_path=temp_file_path,
                extract_entities=extract_entities,
                confidence_threshold=confidence_threshold
            )

            # Prepare meta for reliability guard (additive, internal use)
            ocr_meta = {}
            try:
                details = result.get("ocr_details", {}) if isinstance(result, dict) else {}
                ocr_meta = {
                    "avg_conf": float(details.get("avg_confidence") or 0.0),
                    "segments": int(details.get("total_lines") or 0),
                }
            except Exception:
                ocr_meta = {}

            return {
                "status": "success",
                "extracted_data": result.get("entities", {}),
                # confidence scores removed from API payload
                "ocr_text": result.get("ocr_text", ""),
                "error_message": None,
                "meta": ocr_meta,
            }
            
        finally:
            # Cleanup temporary files (image and pdf if used)
            try:
                if temp_file_path and os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)
            except Exception as e:
                logger.warning(f"Failed to cleanup temp image file {temp_file_path}: {e}")
            try:
                if temp_img_path and os.path.exists(temp_img_path):
                    os.unlink(temp_img_path)
            except Exception:
                pass
            try:
                if temp_pdf_path and os.path.exists(temp_pdf_path):
                    os.unlink(temp_pdf_path)
            except Exception as e:
                logger.warning(f"Failed to cleanup temp pdf file {temp_pdf_path}: {e}")
                
    except Exception as e:
        logger.error(f"Error processing image for request {request_id}: {e}")
        logger.error(traceback.format_exc())
        # Legacy/dev behavior: return error payload instead of raising
        if CONFIG.get("errors", {}).get("debug_mode", False) or not CONFIG.get("errors", {}).get("enable_structured_errors", True):
            return {
                "status": "error",
                "extracted_data": {},
                "ocr_text": None,
                "error_message": str(e)
            }
        # Structured errors: bubble up to global handlers
        if isinstance(e, AppError):
            raise
        raise

def _merge_front_back(front: Dict[str, Any], back: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, float]]:
    """Merge front and back entities, prefer front for NAME/DOB/GENDER/AADHAAR, back for ADDRESS"""
    merged_data: Dict[str, Any] = {}
    merged_conf: Dict[str, float] = {}
    # Front-priority fields
    for key in ["NAME", "DOB", "GENDER", "AADHAAR_NUMBER"]:
        if key in front.get("extracted_data", {}) and front["extracted_data"].get(key):
            merged_data[key] = front["extracted_data"][key]
            merged_conf[key] = front.get("confidence_scores", {}).get(key, 0.0)
    # Address from back if available, else try front
    addr = None
    addr_conf = 0.0
    if back and back.get("extracted_data", {}).get("ADDRESS"):
        addr = back["extracted_data"]["ADDRESS"]
        addr_conf = back.get("confidence_scores", {}).get("ADDRESS", 0.0)
    elif front.get("extracted_data", {}).get("ADDRESS"):
        addr = front["extracted_data"]["ADDRESS"]
        addr_conf = front.get("confidence_scores", {}).get("ADDRESS", 0.0)
    if addr:
        merged_data["ADDRESS"] = addr
        merged_conf["ADDRESS"] = addr_conf
    return merged_data, merged_conf

async def rate_limit_check() -> tuple[bool, str]:
    """Check rate limiting - production pattern"""
    current_active = len(active_requests)
    max_concurrent = CONFIG["api"]["max_concurrent_requests"]
    
    if current_active >= max_concurrent:
        return False, f"Too many concurrent requests. Maximum: {max_concurrent}"
    
    return True, "OK"

@app.on_event("startup")
async def startup_event():
    """System startup - production pattern"""
    global logger
    
    # Setup logging first
    logger = setup_logging()
    logger.info("=== Aadhaar OCR Service Starting ===")
    # Optionally enable request-id and structured exception handlers
    try:
        if bool(CONFIG.get("logging", {}).get("enable_request_id", False)):
            app.add_middleware(RequestIdMiddleware)
        register_exception_handlers(app, CONFIG)
    except Exception as _e:
        logger.warning(f"Optional middleware/handlers registration skipped: {_e}")
    
    # Validate configuration
    if not validate_config():
        logger.error("Configuration validation failed")
        raise RuntimeError("Configuration validation failed")
    
    # Initialize pipeline
    if not await initialize_pipeline():
        logger.error("Pipeline initialization failed")
        raise RuntimeError("Pipeline initialization failed")

    # Log feature flags and OCR model source for operational clarity
    try:
        features_cfg = CONFIG.get("features", {})
        processing_cfg = CONFIG.get("processing", {})
        logger.info(
            f"Feature flags: back_endpoint_enabled={features_cfg.get('back_endpoint_enabled', False)}, "
            f"enable_address_processing={processing_cfg.get('enable_address', True)}"
        )
        if ocr_pipeline and getattr(ocr_pipeline, 'ocr_engine', None) and hasattr(ocr_pipeline.ocr_engine, 'get_model_source'):
            src = ocr_pipeline.ocr_engine.get_model_source()
            logger.info(
                "OCR model source: mode=%s det=%s rec=%s cls=%s" % (
                    src.get('mode'), src.get('det'), src.get('rec'), src.get('cls')
                )
            )
            # Warm-up: run a tiny blank image through OCR once to prime caches and reduce first-request latency
            try:
                import numpy as _np
                _blank = _np.zeros((32, 128, 3), dtype=_np.uint8)
                _ = await ocr_pipeline.ocr_engine.ocr(_blank)
                logger.info("OCR warm-up completed")
            except Exception as warm_e:
                logger.warning(f"OCR warm-up skipped: {warm_e}")
    except Exception as e:
        logger.warning(f"Startup model source logging failed: {e}")
    
    logger.info("=== Aadhaar OCR Service Started Successfully ===")

@app.on_event("shutdown")
async def shutdown_event():
    """System shutdown - production pattern"""
    logger = get_logger()
    logger.info("=== Aadhaar OCR Service Shutting Down ===")
    
    # Cleanup pipeline
    await cleanup_pipeline()
    
    # Wait for active requests to complete
    if active_requests:
        logger.info(f"Waiting for {len(active_requests)} active requests to complete...")
        await asyncio.sleep(2)  # Give some time for requests to finish
    
    logger.info("=== Aadhaar OCR Service Shutdown Complete ===")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint - production pattern"""
    global request_count
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        service="Aadhaar OCR Service",
        version="1.0.0",
        uptime_seconds=time.time() - startup_time,
        active_requests=len(active_requests),
        total_requests=request_count
    )

@app.get("/status")
async def get_status():
    """Detailed status endpoint - production pattern"""
    global request_count
    
    quality_cfg = CONFIG.get("quality", {})
    features_cfg = CONFIG.get("features", {})
    processing_cfg = CONFIG.get("processing", {})

    ocr_info = None
    try:
        if ocr_pipeline and getattr(ocr_pipeline, 'ocr_engine', None):
            if hasattr(ocr_pipeline.ocr_engine, 'get_model_source'):
                ocr_info = {
                    "initialized": True,
                    "model_source": ocr_pipeline.ocr_engine.get_model_source()
                }
            else:
                ocr_info = {"initialized": True}
        else:
            ocr_info = {"initialized": False}
    except Exception:
        ocr_info = {"initialized": False}

    return {
        "service": "Aadhaar OCR Service",
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "uptime_seconds": time.time() - startup_time,
        "pipeline_status": "initialized" if ocr_pipeline else "not_initialized",
        "configuration": {
            "max_concurrent_requests": CONFIG["api"]["max_concurrent_requests"],
            "request_timeout": CONFIG["api"]["request_timeout"],
            "supported_formats": processing_cfg.get("supported_formats"),
            "max_image_size_mb": processing_cfg.get("max_image_size", 0) / (1024*1024),
            "quality": {
                "min_short_side_px": quality_cfg.get("min_short_side_px"),
                "strict_blur_threshold": quality_cfg.get("strict_blur_threshold"),
                "soft_blur_threshold": quality_cfg.get("soft_blur_threshold"),
            },
            "features": {
                "back_endpoint_enabled": features_cfg.get("back_endpoint_enabled", False),
                "enable_address_processing": processing_cfg.get("enable_address", True),
            },
            "ocr": ocr_info,
        },
        "statistics": {
            "active_requests": len(active_requests),
            "total_requests": request_count,
            "supported_entities": list(CONFIG["entities"].keys())
        }
    }

@app.post("/extract", response_model=AadhaarExtractionResponse)
async def extract_aadhaar_data(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    extract_entities: str = "NAME,DOB,ADDRESS,AADHAAR_NUMBER",
    confidence_threshold: float = 0.5
):
    """
    Extract data from Aadhaar card image
    Main processing endpoint - production pattern
    """
    global request_count
    start_time = time.time()
    request_id = str(uuid.uuid4())
    logger = get_logger()
    
    # Increment request counter
    request_count += 1
    
    # Track active request
    active_requests[request_id] = {
        "start_time": start_time,
        "filename": file.filename
    }
    
    try:
        logger.info(f"Processing request {request_id} - file: {file.filename}")
        
        # Rate limiting check
        rate_ok, rate_msg = await rate_limit_check()
        if not rate_ok:
            raise HTTPException(status_code=429, detail=rate_msg)
        
        # Validate file
        is_valid, validation_msg = validate_image_file(file)
        if not is_valid:
            raise HTTPException(status_code=400, detail=validation_msg)
        
        # Parse entities list - only allow the 4 required entities
        entity_list = [e.strip() for e in extract_entities.split(",")]
        # Accept legacy alias AADHAAR_NO but normalize internally to AADHAAR_NUMBER
        valid_entities = ["NAME", "DOB", "ADDRESS", "AADHAAR_NUMBER", "AADHAAR_NO"]
        invalid_entities = [e for e in entity_list if e not in valid_entities]
        if invalid_entities:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid entities: {invalid_entities}. Only supported: {valid_entities}"
            )
        # Normalize alias
        entity_list = ["AADHAAR_NUMBER" if e == "AADHAAR_NO" else e for e in entity_list]
        
        # Read file content
        image_data = await file.read()
        # Enforce max size after read
        if len(image_data) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Image size exceeds maximum limit of {MAX_IMAGE_SIZE / (1024*1024):.1f}MB"
            )
        
        # Process image
        result = await process_image_async(
            image_data=image_data,
            request_id=request_id,
            extract_entities=entity_list,
            confidence_threshold=confidence_threshold
        )
        
        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        logger.info(
            f"Request {request_id} completed in {processing_time:.2f}ms - status: {result['status']}"
        )
        # Structured log entry (mask only if enabled in config)
        if CONFIG.get("masking", {}).get("enabled", True):
            masked = mask_all_aadhaar_in_entities(result.get("extracted_data", {}), keep_last=4)
        else:
            masked = dict(result.get("extracted_data", {}))
        log_event(
            "extract_completed",
            {
                "request_id": request_id,
                "ms": round(processing_time,2),
                "status": result["status"],
                "entities": masked,
                # per-entity confidence removed
            }
        )
        
        # Ensure no legacy alias leaks out
        extracted = result["extracted_data"]
        if "AADHAAR_NO" in extracted and "AADHAAR_NUMBER" not in extracted:
            extracted["AADHAAR_NUMBER"] = extracted.pop("AADHAAR_NO")
        elif "AADHAAR_NO" in extracted:
            extracted.pop("AADHAAR_NO")

        return AadhaarExtractionResponse(
            request_id=request_id,
            status=result["status"],
            processing_time_ms=processing_time,
            timestamp=datetime.now().isoformat(),
            extracted_data=extracted,
            ocr_text=result["ocr_text"],
            error_message=result["error_message"]
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        logger.error(f"Unexpected error in request {request_id}: {e}")
        logger.error(traceback.format_exc())
        # In structured error mode, bubble up to global handlers
        if CONFIG.get("errors", {}).get("enable_structured_errors", True) and not CONFIG.get("errors", {}).get("debug_mode", False):
            raise
        return AadhaarExtractionResponse(
            request_id=request_id,
            status="error",
            processing_time_ms=processing_time,
            timestamp=datetime.now().isoformat(),
            extracted_data={},
            ocr_text=None,
            error_message=f"Internal server error: {str(e)}"
        )
        
    finally:
        # Remove from active requests
        active_requests.pop(request_id, None)

@app.post("/api/customer/verify-aadhaar", response_model=None)
async def verify_aadhaar(
    aadhaar_front: UploadFile = File(...),
    confidence_threshold: float = 0.5
):
    """Front-side only verification: extract NAME, DOB, AADHAAR_NUMBER and return simplified JSON."""
    global request_count
    start_time = time.time()
    request_id = str(uuid.uuid4())
    logger = get_logger()

    request_count += 1
    active_requests[request_id] = {
        "start_time": start_time,
        "filename_front": aadhaar_front.filename
    }

    try:
        logger.info(f"verify-aadhaar {request_id} - front: {aadhaar_front.filename}")

        # Rate limit
        rate_ok, rate_msg = await rate_limit_check()
        if not rate_ok:
            raise HTTPException(status_code=429, detail=rate_msg)

        # Validate file
        ok, msg = validate_image_file(aadhaar_front)
        if not ok:
            raise HTTPException(status_code=400, detail=f"Front image invalid: {msg}")

        # Read bytes and quality check
        front_bytes = await aadhaar_front.read()
        # Explicit byte-size guard (non-breaking 200/failed for this endpoint)
        if len(front_bytes) > MAX_IMAGE_SIZE:
            limit_mb = MAX_IMAGE_SIZE / (1024*1024)
            return JSONResponse(
                status_code=200,
                content=build_error_payload(
                    error_code="image_too_large",
                    legacy_code="image_too_large",
                    message=f"Image size exceeds maximum limit of {limit_mb:.1f}MB",
                ),
            )
        # Compute blur metric for observability
        blur_metric = None
        try:
            _np = np.frombuffer(front_bytes, dtype=np.uint8)
            _img = cv2.imdecode(_np, cv2.IMREAD_COLOR)
            if _img is not None:
                _gray = cv2.cvtColor(_img, cv2.COLOR_BGR2GRAY)
                blur_metric = float(cv2.Laplacian(_gray, cv2.CV_64F).var())
        except Exception:
            pass

        ok_q, msg_q = validate_image_quality(front_bytes)
        if not ok_q:
            # Early discard with explicit message as requested
            generic_msg = "Image quality too low for OCR. Please upload a clearer Aadhaar image."
            log_event(
                "verify_rejected",
                {
                    "request_id": request_id,
                    "reason": "low_quality",
                    "detail": msg_q
                }
            )
            return JSONResponse(
                status_code=200,
                content=build_error_payload(
                    error_code="low_quality",
                    legacy_code="low_quality",
                    message=generic_msg,
                    blur_metric=blur_metric,
                ),
            )

        # Process front image
        try:
            front_result = await process_image_async(
                image_data=front_bytes,
                request_id=request_id,
                extract_entities=["NAME", "DOB", "AADHAAR_NUMBER", "GENDER"],
                confidence_threshold=confidence_threshold
            )
        except AadhaarNotFound:
            # Pipeline flagged unreliable extraction; return graceful 200 with failed status
            processing_time = (time.time() - start_time) * 1000
            msg = "OCR content appears unreliable. Please retake a clearer photo."
            log_event(
                "verify_unreliable",
                {"request_id": request_id, "agg_conf": None, "segments": None}
            )
            return JSONResponse(
                status_code=200,
                content=build_error_payload(
                    error_code="unreliable_extraction",
                    legacy_code="unreliable_extraction",
                    message=msg,
                    processing_time_ms=processing_time,
                    blur_metric=blur_metric,
                ),
            )

        # Reliability guard: aggregate confidence and OCR segments
        try:
            rel_cfg = CONFIG.get("reliability", {})
            min_agg_conf = float(rel_cfg.get("min_agg_conf", 0.6))
            max_segments = int(rel_cfg.get("max_ocr_segments", 20))
            meta = front_result.get("meta", {}) if isinstance(front_result, dict) else {}
            agg_conf = float(meta.get("avg_conf") or 0.0)
            segments = int(meta.get("segments") or 0)
            if (agg_conf and agg_conf < min_agg_conf) or (segments and segments > max_segments):
                msg = "OCR content appears unreliable. Please retake a clearer photo."
                log_event(
                    "verify_unreliable",
                    {"request_id": request_id, "agg_conf": agg_conf, "segments": segments}
                )
                return JSONResponse(
                    status_code=200,
                    content=build_error_payload(
                        error_code="unreliable_extraction",
                        legacy_code="unreliable_extraction",
                        message=msg,
                        processing_time_ms=(time.time() - start_time) * 1000,
                        blur_metric=blur_metric,
                    ),
                )
        except Exception:
            # Non-fatal guard failures must not break flow
            pass

        merged_entities = dict(front_result.get("extracted_data", {}))
        # per-entity confidences removed; keep empty placeholder if needed internally
        merged_conf = {}
        # Ensure address not present
        merged_entities.pop("ADDRESS", None)
        merged_conf.pop("ADDRESS", None)

        # Mask only if enabled in config (fix indentation bug)
        if CONFIG.get("masking", {}).get("enabled", True):
            masked_entities = mask_all_aadhaar_in_entities(merged_entities, keep_last=4)
        else:
            masked_entities = dict(merged_entities)

        processing_time = (time.time() - start_time) * 1000
        # Build simplified response contract
        # Unmask number for test/dev if masking disabled
        def pick_unmasked(val: str) -> str:
            if not val:
                return val
            if CONFIG.get("masking", {}).get("enabled", True):
                return mask_aadhaar(val, keep_last=4)
            return val

        name_val = merged_entities.get("NAME")
        dob_val = merged_entities.get("DOB")
        aadhaar_val = merged_entities.get("AADHAAR_NUMBER") or merged_entities.get("AADHAAR_NO")

        # Success only if all three are present
        missing = [k for k,v in [("name", name_val),("dob", dob_val),("aadhaar_number", aadhaar_val)] if not v]
        if missing:
            msg = f"Could not extract: {', '.join(missing)}. Please retake a clearer photo."
            log_event(
                "verify_incomplete",
                {"request_id": request_id, "ms": round(processing_time,2), "missing": missing}
            )
            return JSONResponse(
                status_code=200,
                content=build_error_payload(
                    error_code="missing_required_fields",
                    legacy_code="missing_required_fields",
                    message=msg,
                    processing_time_ms=processing_time,
                    blur_metric=blur_metric,
                ),
            )

            # Note: return above on missing required fields

        
        # Optional Verhoeff checksum enforcement controlled by ENFORCE_VERHOEFF flag
        cleaned_aadhaar = re.sub(r"\D", "", aadhaar_val or "")
        checksum_valid = len(cleaned_aadhaar) == 12 and verhoeff_validate(cleaned_aadhaar)
        if ENFORCE_VERHOEFF and not checksum_valid:
            log_event(
                "verify_checksum_failed",
                {"request_id": request_id, "ms": round(processing_time,2)}
            )
            return JSONResponse(
                status_code=200,
                content=build_error_payload(
                    error_code="invalid_aadhaar_checksum",
                    legacy_code="invalid_aadhaar_checksum",
                    message="Extracted Aadhaar number failed checksum validation. Please retake a clearer photo.",
                    processing_time_ms=processing_time,
                    blur_metric=blur_metric,
                    extra={"checksum_valid": False},
                ),
            )

        # Canonicalize gender tokens (e.g., "man" -> "Male", "woman" -> "Female")
        def _canonicalize_gender(val: Optional[str]) -> Optional[str]:
            if not val:
                return None
            s = str(val).strip().lower()
            s = s.replace(".", "").replace(":", "").replace("-", "").replace(" ", "")
            male_set = {"m", "male", "man", "malegender", "msex"}
            female_set = {"f", "female", "woman", "femalegender", "fsex", "femal", "femail"}
            if s in male_set:
                return "Male"
            if s in female_set:
                return "Female"
            # Fallback: simple startswith
            if s.startswith("male") or s.startswith("man"):
                return "Male"
            if s.startswith("female") or s.startswith("wom"):
                return "Female"
            return None

        resp = {
            "status": "success",
            "error_code": None,  # explicit for schema uniformity
            "aadhaar_number": pick_unmasked(aadhaar_val),
            "aadhaar_masked": mask_aadhaar(aadhaar_val, keep_last=4) if aadhaar_val else None,
            "name": name_val,
            "dob": dob_val,
            "message": "Aadhaar and DOB verified successfully.",
            "processing_time_ms": processing_time,
            "blur_metric": blur_metric,
            "checksum_valid": checksum_valid,
            "checksum_enforced": ENFORCE_VERHOEFF,
        }

        # Include gender if available (optional field in response)
        gender_val = merged_entities.get("GENDER")
        gender_norm = _canonicalize_gender(gender_val)
        if gender_norm:
            resp["gender"] = gender_norm

        # Processing time warning if > 5s
        if processing_time > 5000:
            resp["warning"] = "processing_time_exceeded_5s"

        logger.info(
            f"verify-aadhaar {request_id} completed in {processing_time:.2f}ms - success"
        )
        log_event(
            "verify_completed",
            {
                "request_id": request_id,
                "ms": round(processing_time,2),
                "entities": {k: masked_entities.get(k) for k in ["NAME","DOB","GENDER","AADHAAR_NUMBER"] if k in masked_entities},
            }
        )

        return JSONResponse(status_code=200, content=resp)

    except HTTPException:
        raise
    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        logger.error(f"Unexpected error in verify-aadhaar {request_id}: {e}")
        logger.error(traceback.format_exc())
        if CONFIG.get("errors", {}).get("enable_structured_errors", True) and not CONFIG.get("errors", {}).get("debug_mode", False):
            raise
        return AadhaarVerifyResponse(
            request_id=request_id,
            status="error",
            processing_time_ms=processing_time,
            timestamp=datetime.now().isoformat(),
            data={},
            verified=None,
            verification_reason=None,
            error_message=f"Internal server error: {str(e)}"
        )
    finally:
        active_requests.pop(request_id, None)


@app.post("/api/customer/extract-aadhaar", response_model=None)
async def extract_aadhaar_alias(
    aadhaar_front: UploadFile = File(...),
    confidence_threshold: float = 0.5
):
    """Alias: delegating route that mirrors verify-aadhaar response body exactly."""
    return await verify_aadhaar(aadhaar_front=aadhaar_front, confidence_threshold=confidence_threshold)

@app.post("/reload")
async def reload_pipeline():
    """Reload OCR pipeline at runtime (no process restart)."""
    logger = get_logger()
    with reload_lock:
        logger.info("Reload requested: cleaning up current pipeline...")
        await cleanup_pipeline()
        ok = await initialize_pipeline()
        if not ok:
            return JSONResponse(status_code=500, content={"status": "error", "message": "Reload failed"})
        logger.info("Reload completed successfully")
        return JSONResponse(status_code=200, content={"status": "reloaded"})

_BACK_ENABLED = bool(CONFIG.get("features", {}).get("back_endpoint_enabled", False))

@app.post("/api/customer/verify-aadhaar-full", response_model=None, include_in_schema=_BACK_ENABLED)
async def verify_aadhaar_full(
    aadhaar_front: UploadFile = File(...),
    aadhaar_back: UploadFile | None = File(None),
    confidence_threshold: float = 0.5
):
    """Combined front/back verification including ADDRESS if back provided."""
    if not CONFIG.get("features", {}).get("back_endpoint_enabled", False):
        return JSONResponse(
            status_code=404,
            content={
                "status": "failed",
                "error_code": "feature_disabled",
                "code": "feature_disabled",
                "error": "Not Found",
                "message": "Back-side verification is disabled on this deployment",
                "timestamp": datetime.now().isoformat(),
            },
        )
    start_time = time.time()
    request_id = str(uuid.uuid4())
    logger = get_logger()
    active_requests[request_id] = {"start_time": start_time, "front": aadhaar_front.filename, "back": getattr(aadhaar_back, 'filename', None)}
    try:
        # Rate limit
        rate_ok, rate_msg = await rate_limit_check()
        if not rate_ok:
            raise HTTPException(status_code=429, detail=rate_msg)

        # Validate front
        ok_front, msg_front = validate_image_file(aadhaar_front)
        if not ok_front:
            raise HTTPException(status_code=400, detail=f"Front image invalid: {msg_front}")
        front_bytes = await aadhaar_front.read()
        ok_qf, msg_qf = validate_image_quality(front_bytes)
        if not ok_qf:
            return JSONResponse(
                status_code=200,
                content=build_error_payload(
                    error_code="low_quality",
                    legacy_code="low_quality",
                    message="Front image quality too low for OCR.",
                ),
            )

        # Process front
        front_result = await process_image_async(
            image_data=front_bytes,
            request_id=request_id,
            extract_entities=["NAME", "DOB", "AADHAAR_NUMBER", "GENDER", "ADDRESS"],
            confidence_threshold=confidence_threshold
        )

        back_result = None
        if aadhaar_back is not None:
            ok_back, msg_back = validate_image_file(aadhaar_back)
            if ok_back:
                back_bytes = await aadhaar_back.read()
                if len(back_bytes) > MAX_IMAGE_SIZE:
                    limit_mb = MAX_IMAGE_SIZE / (1024*1024)
                    return JSONResponse(
                        status_code=200,
                        content=build_error_payload(
                            error_code="image_too_large",
                            legacy_code="image_too_large",
                            message=f"Image size exceeds maximum limit of {limit_mb:.1f}MB",
                        ),
                    )
                ok_qb, msg_qb = validate_image_quality(back_bytes)
                if ok_qb:
                    back_result = await process_image_async(
                        image_data=back_bytes,
                        request_id=request_id,
                        extract_entities=["ADDRESS"],
                        confidence_threshold=confidence_threshold
                    )

        # Merge
        merged_entities, merged_conf = _merge_front_back(front_result, back_result or {"extracted_data": {}, "confidence_scores": {}})
        # Canonicalize Aadhaar alias
        if "AADHAAR_NO" in merged_entities and "AADHAAR_NUMBER" not in merged_entities:
            merged_entities["AADHAAR_NUMBER"] = merged_entities.pop("AADHAAR_NO")
        elif "AADHAAR_NO" in merged_entities:
            merged_entities.pop("AADHAAR_NO")

        name_val = merged_entities.get("NAME")
        dob_val = merged_entities.get("DOB")
        aadhaar_val = merged_entities.get("AADHAAR_NUMBER")
        missing = [k for k,v in [("name", name_val), ("dob", dob_val), ("aadhaar_number", aadhaar_val)] if not v]
        processing_time = (time.time() - start_time) * 1000

        if missing:
            return JSONResponse(
                status_code=200,
                content=build_error_payload(
                    error_code="missing_required_fields",
                    legacy_code="missing_required_fields",
                    message=f"Missing required fields: {', '.join(missing)}",
                    processing_time_ms=processing_time,
                ),
            )

        def _canonicalize_gender(val: Optional[str]) -> Optional[str]:
            if not val:
                return None
            s = str(val).strip().lower().replace(".", "").replace(":", "").replace("-", "").replace(" ", "")
            if s in {"m", "male", "man"}:
                return "Male"
            if s in {"f", "female", "woman"}:
                return "Female"
            if s.startswith("male") or s.startswith("man"):
                return "Male"
            if s.startswith("female") or s.startswith("wom"):
                return "Female"
            return None

        gender_norm = _canonicalize_gender(merged_entities.get("GENDER"))
        # Optional Aadhaar checksum metadata (does not fail this endpoint currently)
        cleaned_aadhaar_fb = re.sub(r"\D", "", aadhaar_val or "")
        checksum_valid_fb = len(cleaned_aadhaar_fb) == 12 and verhoeff_validate(cleaned_aadhaar_fb)

        resp = {
            "status": "success",
            "error_code": None,
            "aadhaar_number": mask_aadhaar(aadhaar_val, keep_last=4) if CONFIG.get("masking", {}).get("enabled", True) else aadhaar_val,
            "name": name_val,
            "dob": dob_val,
            "gender": gender_norm if gender_norm else None,
            "address": merged_entities.get("ADDRESS"),
            "processing_time_ms": processing_time,
            "checksum_valid": checksum_valid_fb,
            "checksum_enforced": ENFORCE_VERHOEFF,
        }
        if processing_time > 5000:
            resp["warning"] = "processing_time_exceeded_5s"
        return JSONResponse(status_code=200, content=resp)
    finally:
        active_requests.pop(request_id, None)

@app.post("/extract-base64", response_model=AadhaarExtractionResponse)
async def extract_aadhaar_data_base64(request: AadhaarExtractionRequest):
    """
    Extract data from base64 encoded Aadhaar card image
    Alternative endpoint for base64 input - production pattern
    """
    global request_count
    start_time = time.time()
    request_id = request.request_id
    logger = get_logger()
    
    # Increment request counter
    request_count += 1
    
    # Track active request
    active_requests[request_id] = {
        "start_time": start_time,
        "input_type": "base64"
    }
    
    try:
        logger.info(f"Processing base64 request {request_id}")
        
        # Rate limiting check
        rate_ok, rate_msg = await rate_limit_check()
        if not rate_ok:
            raise HTTPException(status_code=429, detail=rate_msg)
        
        # Validate base64 input
        if not request.image_base64:
            raise HTTPException(status_code=400, detail="image_base64 is required")
        
        # Decode base64 image
        try:
            image_data = base64.b64decode(request.image_base64)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 data: {str(e)}")
        
        # Check size
        if len(image_data) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Image size exceeds maximum limit of {MAX_IMAGE_SIZE / (1024*1024):.1f}MB"
            )
        # Quality screening to avoid hard 500s on tiny/blurred inputs (parity with file upload route)
        try:
            ok_q, msg_q = validate_image_quality(image_data)
            if not ok_q:
                generic_msg = "Image quality too low for OCR. Please upload a clearer Aadhaar image."
                log_event(
                    "extract_base64_rejected",
                    {
                        "request_id": request_id,
                        "reason": "low_quality",
                        "detail": msg_q,
                    }
                )
                return JSONResponse(
                    status_code=200,
                    content=build_error_payload(
                        error_code="low_quality",
                        legacy_code="low_quality",
                        message=generic_msg,
                    ),
                )
        except Exception:
            # Non-fatal; proceed to pipeline which has its own guards
            pass
        
        # Validate entities - support alias and normalize
        valid_entities = ["NAME", "DOB", "ADDRESS", "AADHAAR_NUMBER", "AADHAAR_NO"]
        invalid_entities = [e for e in request.extract_entities if e not in valid_entities]
        if invalid_entities:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid entities: {invalid_entities}. Only supported: {valid_entities}"
            )
        # Normalize alias
        request.extract_entities = ["AADHAAR_NUMBER" if e == "AADHAAR_NO" else e for e in request.extract_entities]
        
        # Process image
        result = await process_image_async(
            image_data=image_data,
            request_id=request_id,
            extract_entities=request.extract_entities,
            confidence_threshold=request.confidence_threshold
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        logger.info(
            f"Base64 request {request_id} completed in {processing_time:.2f}ms - status: {result['status']}"
        )
        if CONFIG.get("masking", {}).get("enabled", True):
            masked = mask_all_aadhaar_in_entities(result.get("extracted_data", {}), keep_last=4)
        else:
            masked = dict(result.get("extracted_data", {}))
        log_event(
            "extract_base64_completed",
            {
                "request_id": request_id,
                "ms": round(processing_time,2),
                "status": result["status"],
                "entities": masked,
                # per-entity confidence removed
            }
        )
        
        # Ensure no legacy alias leaks out
        extracted = result["extracted_data"]
        if "AADHAAR_NO" in extracted and "AADHAAR_NUMBER" not in extracted:
            extracted["AADHAAR_NUMBER"] = extracted.pop("AADHAAR_NO")
        elif "AADHAAR_NO" in extracted:
            extracted.pop("AADHAAR_NO")

        return AadhaarExtractionResponse(
            request_id=request_id,
            status=result["status"],
            processing_time_ms=processing_time,
            timestamp=datetime.now().isoformat(),
            extracted_data=extracted,
            ocr_text=result["ocr_text"],
            error_message=result["error_message"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        logger.error(f"Unexpected error in base64 request {request_id}: {e}")
        logger.error(traceback.format_exc())
        if CONFIG.get("errors", {}).get("enable_structured_errors", True) and not CONFIG.get("errors", {}).get("debug_mode", False):
            raise
        return AadhaarExtractionResponse(
            request_id=request_id,
            status="error",
            processing_time_ms=processing_time,
            timestamp=datetime.now().isoformat(),
            extracted_data={},
            ocr_text=None,
            error_message=f"Internal server error: {str(e)}"
        )
        
    finally:
        # Remove from active requests
        active_requests.pop(request_id, None)

# Exception handlers - production pattern
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={
            "status": "failed",
            "error_code": "not_found",
            "code": "not_found",
            "error": "Not Found",
            "message": "The requested endpoint does not exist",
            "timestamp": datetime.now().isoformat(),
        },
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger = get_logger()
    logger.error(f"Internal server error: {exc}")
    logger.error(traceback.format_exc())
    
    return JSONResponse(
        status_code=500,
        content={
            "status": "failed",
            "error_code": "internal_server_error",
            "code": "internal_server_error",
            "error": "Internal Server Error",
            "message": "An unexpected error occurred",
            "timestamp": datetime.now().isoformat(),
        },
    )

# Main entry point - production pattern
if __name__ == "__main__":
    import uvicorn
    
    # Initialize logging first
    logger = setup_logging()
    
    try:
        # Configuration for production deployment
        log_config = {
            "version": 1,
            "disable_existing_loggers": False,
        }
        
        port = CONFIG.get("api", {}).get("port", 8000)
        host = CONFIG.get("api", {}).get("host", "0.0.0.0")
        
        logger.info(f"Starting Aadhaar OCR Service on {host}:{port}")
        
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_config=log_config,
            access_log=False  # We handle our own logging
        )
        
    except Exception as e:
        logger.exception("Failed to start server")
        sys.exit(1)