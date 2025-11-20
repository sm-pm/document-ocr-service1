import sys
from pathlib import Path

# Ensure project root is on sys.path for imports like `from api.main import app`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Provide a minimal fallback only if the real 'multipart' package is missing
try:  # pragma: no cover - best-effort
    import multipart  # type: ignore
    # Ensure FastAPI's import check passes
    try:
        from multipart.multipart import parse_options_header as _poh  # type: ignore
    except Exception:
        # If submodule import fails, leave it alone; real parser may still be available
        pass
except Exception:  # pragma: no cover
    import types
    mpkg = types.ModuleType('multipart')
    msub = types.ModuleType('multipart.multipart')
    def _parse_options_header(*args, **kwargs):
        return "", {}
    setattr(msub, 'parse_options_header', _parse_options_header)
    sys.modules['multipart'] = mpkg
    sys.modules['multipart.multipart'] = msub