# config/config.py
""""Centralized configuration management for Aadhaar OCR Service
"""

import os
import json
import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler
import sys
from datetime import datetime

# Configure paths and constants - following production pattern
PATH_DIR = Path(__file__).parent.parent.absolute()
CONFIG_FILE = PATH_DIR / "config" / "settings.json"
LOG_FILE = PATH_DIR / "logs" / "aadhaar_ocr_service.log"
JSON_LOG_FILE = PATH_DIR / "logs" / "aadhaar_ocr_service.json.log"

# API Configuration defaults
DEFAULT_PORT = 8000
DEFAULT_HOST = "0.0.0.0"

# Model paths and settings
MODELS_DIR = PATH_DIR / "data" / "models"
PADDLEOCR_MODEL_DIR = MODELS_DIR / "paddleocr"
ONNX_MODEL_DIR = MODELS_DIR / "onnx"  # Phase 3: ONNX models
NER_MODEL_DIR = MODELS_DIR / "ner"

# Data paths
DATA_DIR = PATH_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TEMP_DIR = PATH_DIR / "temp"

# Processing settings
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB max file size
SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
IMAGE_RESIZE_MAX = 1920  # Max dimension for processing (short/long side cap)

# OCR Configuration - Lean wrapper with only essential parameters
def _existing_model_dir_or_none(p: Path) -> str | None:
    try:
        # Consider a model dir "existing" if it contains either the canonical
        # `inference.yml` OR one of the inference model files that PaddleOCR
        # uses (`inference.pdmodel` / `inference.pdiparams`). This lets us
        # accept model folders copied from the PaddleOCR cache even when the
        # YAML manifest is missing.
        if not p.exists():
            return None
        if (p / "inference.yml").exists():
            return str(p)
        if (p / "inference.pdmodel").exists() or (p / "inference.pdiparams").exists():
            return str(p)
    except Exception:
        pass
    return None

_DET_DIR = _existing_model_dir_or_none(PADDLEOCR_MODEL_DIR / "det")
_REC_DIR = _existing_model_dir_or_none(PADDLEOCR_MODEL_DIR / "rec")
_CLS_DIR = _existing_model_dir_or_none(PADDLEOCR_MODEL_DIR / "cls")

OCR_CONFIG = {
    "det_model_dir": _DET_DIR,
    "rec_model_dir": _REC_DIR,
    "cls_model_dir": _CLS_DIR,
    # Model variant hint (not yet wired to PaddleOCR; used for future selection)
    "model_variant": os.getenv("OCR_MODEL_VARIANT", "mobile"),
    "lang": os.getenv("OCR_LANG", "en"),
    "det_db_thresh": 0.3,
    "det_db_box_thresh": 0.6,
    "det_db_unclip_ratio": 1.5,
    "min_text_confidence": 0.6,
    "min_line_conf": 0.6,
}

ONNX_CONFIG = {
    "enabled": False,
    "det_model_path": str(ONNX_MODEL_DIR / "det_model.onnx"),
    "rec_model_path": str(ONNX_MODEL_DIR / "rec_model.onnx"),
    "cls_model_path": str(ONNX_MODEL_DIR / "cls_model.onnx"),
    "providers": ["CPUExecutionProvider"],
    "session_options": {
        "inter_op_num_threads": 4,
        "execution_mode": 0,
        "graph_optimization_level": 99
    }
}

NER_CONFIG = {
    "enabled": False,
    "model_name": "distilbert-base-uncased",
    "model_path": None,
    "max_length": 512,
    "batch_size": 1,
    "device": "cpu",
}

API_CONFIG = {
    "host": os.getenv("AOS_API_HOST", DEFAULT_HOST),
    "port": int(os.getenv("AOS_API_PORT", DEFAULT_PORT)),
    "max_concurrent_requests": 5,
    "request_timeout": 30,
    "max_retries": 3,
    "retry_delay": 1.0,
}

QUALITY_CONFIG = {
    "strict_blur_threshold": 100.0,
    "soft_blur_threshold": 60.0,
    "min_short_side_px": 300,
}

PROCESSING_FLAGS = {
    "image_resize_max": IMAGE_RESIZE_MAX,
    "enable_address": True,
    "upscale_small_width": 1400,
    "upscale_large_width": 1200,
    # New: hard cap for OCR input width before feeding to OCR
    "ocr_max_width": int(os.getenv("OCR_MAX_WIDTH", "0") or 0),
}

FEATURE_FLAGS = {
    "back_endpoint_enabled": False,
}

AADHAAR_ENTITIES = {
    "NAME": "Person's full name in English",
    "DOB": "Date of birth in DD/MM/YYYY format",
    "ADDRESS": "Complete residential address in English",
    "AADHAAR_NUMBER": "12-digit Aadhaar number (canonical)",
    "AADHAAR_NO": "Legacy alias for Aadhaar number (deprecated)"
}

LABEL_MAPPING = {
    "O": 0,
    "B-NAME": 1,
    "I-NAME": 2,
    "B-DOB": 3,
    "I-DOB": 4,
    "B-ADDRESS": 5,
    "I-ADDRESS": 6,
    "B-AADHAAR_NO": 7,
    "I-AADHAAR_NO": 8
}

logger = None

def load_config():
    """Load configuration from JSON file if exists, otherwise use defaults"""
    config = {
        "api": API_CONFIG,
        "ocr": OCR_CONFIG,
        "onnx": ONNX_CONFIG,
        "ner": NER_CONFIG,
        "masking": {
            "enabled": (os.getenv("MASK_AADHAAR", "1") != "0") and (os.getenv("PYTEST_CURRENT_TEST") is None)
        },
        "logging": {
            "enable_json_file": False,
            "enable_plain_file": False,
            "enable_json_console": False,
            "enable_request_id": False,
            "use_queue_handler": False,
            "json_file_path": str(JSON_LOG_FILE),
            "retention_days": 14,
        },
        "errors": {
            "enable_structured_errors": True,
            "debug_mode": False,
            "type_base": "urn:aadhaar-ocr:errors",
        },
        "monitoring": {
            "sentry_dsn": None,
        },
        "paths": {
            "models_dir": str(MODELS_DIR),
            "data_dir": str(DATA_DIR),
            "temp_dir": str(TEMP_DIR),
            "log_file": str(LOG_FILE)
        },
        "processing": {
            "max_image_size": MAX_IMAGE_SIZE,
            "supported_formats": SUPPORTED_FORMATS,
            "image_resize_max": PROCESSING_FLAGS["image_resize_max"],
            "enable_address": PROCESSING_FLAGS["enable_address"],
            "upscale_small_width": PROCESSING_FLAGS["upscale_small_width"],
            "upscale_large_width": PROCESSING_FLAGS["upscale_large_width"],
            "ocr_max_width": PROCESSING_FLAGS["ocr_max_width"],
        },
        "reliability": {
            "min_agg_conf": float(os.getenv("MIN_AGG_CONF", "0.6")),
            "max_ocr_segments": int(os.getenv("MAX_OCR_SEGMENTS", "20")),
        },
        "debug": {
            "parity_dumps": True,
            "strict_notebook_mode": True
        },
        "quality": QUALITY_CONFIG,
        "features": FEATURE_FLAGS,
        "entities": AADHAAR_ENTITIES,
        "labels": LABEL_MAPPING
    }

    try:
        if CONFIG_FILE.exists():
            with open(CONFIG_FILE, "r") as f:
                loaded_config = json.load(f)
                config.update(loaded_config)
                return config
    except Exception as e:
        print(f"Warning: Could not load config file {CONFIG_FILE}: {e}")

    return config

def save_config(config):
    try:
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving config: {e}")
        return False

def setup_logging():
    global logger
    if logger is not None:
        return logger

    # Initialize via structured logging initializer while preserving default console format
    try:
        from src.utils.logging_setup import init_logging
        logger = init_logging(CONFIG)
        return logger
    except Exception:
        # Fallback to legacy setup if new initializer is unavailable
        logger = logging.getLogger("AadhaarOCRService")
        logger.setLevel(logging.INFO)

        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=10 * 1024 * 1024,
            backupCount=3
        )

        formatter = logging.Formatter(
            "[%(asctime)s] [%(processName)s:%(process)d-%(threadName)s:%(thread)d] [%(levelname)s] %(message)s"
        )
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)

        logger.handlers = []
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        return logger

def get_logger():
    global logger
    if logger is None:
        logger = setup_logging()
    return logger

def log_event(event: str, payload: dict, level: str = "info"):
    lg = get_logger()
    try:
        record = {"event": event, "ts": datetime.utcnow().isoformat(timespec="milliseconds")}
        record.update(payload or {})
        line = json.dumps(record, ensure_ascii=False)
        log_fn = getattr(lg, level.lower(), lg.info)
        log_fn(line)
    except Exception as e:
        lg.info(f"{event} {payload} (logging error: {e})")

def ensure_directories():
    directories = [
        MODELS_DIR,
        PADDLEOCR_MODEL_DIR,
        ONNX_MODEL_DIR,
        NER_MODEL_DIR,
        DATA_DIR,
        PROCESSED_DATA_DIR,
        TEMP_DIR,
        LOG_FILE.parent
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def get_model_paths():
    return {
        "paddleocr_det": OCR_CONFIG.get("det_model_dir"),
        "paddleocr_rec": OCR_CONFIG.get("rec_model_dir"),
        "paddleocr_cls": OCR_CONFIG.get("cls_model_dir"),
        "onnx_det": ONNX_MODEL_DIR / "det_model.onnx",
        "onnx_rec": ONNX_MODEL_DIR / "rec_model.onnx",
        "onnx_cls": ONNX_MODEL_DIR / "rec_model.onnx",
        "ner_model": NER_MODEL_DIR / "pytorch_model.bin",
        "ner_config": NER_MODEL_DIR / "config.json",
        "ner_tokenizer": NER_MODEL_DIR / "tokenizer.json"
    }

def validate_paddle_models() -> bool:
    logger = get_logger()

    if OCR_CONFIG.get("det_model_dir") is None:
        logger.info("Using PaddleOCR auto-downloaded models from cache")
        return True

    # Require at least one inference artifact (params or pdmodel). The
    # original code required `inference.yml` which is not always present
    # when copying model binaries from the PaddleOCR cache; relax that
    # requirement so repo-local model binaries are accepted.
    required_files = [
        "inference.pdiparams",
    ]

    missing_files = []
    corrupt_files = []
    advisory_missing = []
    model_types = ["det", "rec", "cls"]

    for model_type in model_types:
        model_dir = PADDLEOCR_MODEL_DIR / model_type
        if not model_dir.exists():
            missing_files.append(f"{model_type} directory missing")
            continue
        # At minimum there should be an `inference.pdiparams` OR
        # `inference.pdmodel`. Validate params file size to catch obvious
        # truncation; if only `inference.pdmodel` exists, accept it as well.
        params_path = model_dir / "inference.pdiparams"
        pdmodel_path = model_dir / "inference.pdmodel"
        if not params_path.exists() and not pdmodel_path.exists():
            missing_files.append(f"{model_type}/ missing inference.pdiparams or inference.pdmodel")
        else:
            # If params file exists, sanity-check its size
            if params_path.exists():
                try:
                    file_size = params_path.stat().st_size
                    if file_size < 100000:
                        corrupt_files.append(f"{params_path.name} in {model_type}/ (only {file_size:,} bytes)")
                except Exception as e:
                    corrupt_files.append(f"{params_path} (cannot read: {e})")
        # Keep an informational check for manifest files but do not require them
        if not (model_dir / "inference.yml").exists() and not (model_dir / "inference.json").exists() and not (model_dir / "config.json").exists():
            # Advisory only: manifests are helpful but not required when binary
            # artifacts are present (we copied model binaries from cache).
            advisory_missing.append(f"{model_type}/ manifest (inference.yml/json or config.json) not present")

    if corrupt_files:
        logger.error(f"CORRUPT model files detected: {corrupt_files}")
        logger.error("Local models are incomplete/corrupt!")
        return False

    if missing_files:
        logger.error(f"Missing PaddleOCR model files: {missing_files}")
        logger.error("Please download models using: python scripts/download_paddle_models.py")
        return False

    if advisory_missing:
        logger.info(f"Advisory: missing model manifests: {advisory_missing}")

    logger.info("All PaddleOCR model files validated successfully")
    return True

def validate_config():
    logger = get_logger()
    ensure_directories()
    test_file = TEMP_DIR / "test_write.tmp"
    try:
        test_file.write_text("test")
        test_file.unlink()
        logger.info(f"Temp directory writable: {TEMP_DIR}")
    except Exception as e:
        logger.error(f"Temp directory not writable: {TEMP_DIR} - {e}")
        return False
    logger.info(f"Configuration loaded successfully")
    logger.info(f"Project directory: {PATH_DIR}")
    logger.info(f"Models directory: {MODELS_DIR}")
    logger.info(f"Data directory: {DATA_DIR}")
    logger.info(f"Log file: {LOG_FILE}")
    return True

CONFIG = load_config()

# Allow environment overrides for logging sinks without editing files
try:
    # Write plain text logs to aadhaar_ocr_service.log when AOS_LOG_TO_FILE=1
    if os.getenv("AOS_LOG_TO_FILE", "0") not in ("0", "false", "False", ""):
        CONFIG.setdefault("logging", {})
        CONFIG["logging"]["enable_plain_file"] = True
    # Write JSON logs when AOS_JSON_LOG=1 (path uses CONFIG[logging][json_file_path])
    if os.getenv("AOS_JSON_LOG", "0") not in ("0", "false", "False", ""):
        CONFIG.setdefault("logging", {})
        CONFIG["logging"]["enable_json_file"] = True
    # Write JSON logs to console when AOS_JSON_CONSOLE=1
    if os.getenv("AOS_JSON_CONSOLE", "0") not in ("0", "false", "False", ""):
        CONFIG.setdefault("logging", {})
        CONFIG["logging"]["enable_json_console"] = True
    # Backward-compatible alias: AOS_JSON_FILE=1 to enable JSON file sink
    if os.getenv("AOS_JSON_FILE", "0") not in ("0", "false", "False", ""):
        CONFIG.setdefault("logging", {})
        CONFIG["logging"]["enable_json_file"] = True
    # Request ID in logs when AOS_REQUEST_ID=1
    if os.getenv("AOS_REQUEST_ID", "0") not in ("0", "false", "False", ""):
        CONFIG.setdefault("logging", {})
        CONFIG["logging"]["enable_request_id"] = True
    # OCR width cap override
    if os.getenv("OCR_MAX_WIDTH"):
        CONFIG.setdefault("processing", {})
        CONFIG["processing"]["ocr_max_width"] = int(os.getenv("OCR_MAX_WIDTH", "0") or 0)
    # OCR model variant override
    if os.getenv("OCR_MODEL_VARIANT"):
        CONFIG.setdefault("ocr", {})
        CONFIG["ocr"]["model_variant"] = os.getenv("OCR_MODEL_VARIANT")
    # Cap OpenMP threads for OCR libraries if requested
    if os.getenv("OMP_THREAD_CAP"):
        val = str(int(os.getenv("OMP_THREAD_CAP") or "0"))
        os.environ["OMP_NUM_THREADS"] = val
        # Keep in CONFIG for visibility
        CONFIG.setdefault("ocr", {})
        CONFIG["ocr"]["omp_thread_cap"] = int(val)
    # Max image size override (in MB) for request payloads
    if os.getenv("MAX_IMAGE_SIZE_MB"):
        try:
            _mb = float(os.getenv("MAX_IMAGE_SIZE_MB", "0").strip())
            if _mb > 0:
                _bytes = int(_mb * 1024 * 1024)
                CONFIG.setdefault("processing", {})
                CONFIG["processing"]["max_image_size"] = _bytes
                # Update module-level constant to keep existing imports working
                globals()["MAX_IMAGE_SIZE"] = _bytes
        except Exception:
            pass
except Exception:
    pass

if __name__ == "__main__":
    validate_config()