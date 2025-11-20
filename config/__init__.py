"""
Configuration package for Aadhaar OCR Service
"""

from .config import (
    CONFIG,
    get_logger,
    setup_logging,
    validate_config,
    load_config,
    save_config,
    ensure_directories,
    get_model_paths
)

__all__ = [
    'CONFIG',
    'get_logger', 
    'setup_logging',
    'validate_config',
    'load_config',
    'save_config',
    'ensure_directories',
    'get_model_paths'
]