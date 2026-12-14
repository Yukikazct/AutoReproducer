"""Load the current PDF input module into a long-running Streamlit host."""
import hashlib
import importlib.util
import threading
from pathlib import Path
import sys


PDF_INPUT_API_VERSION = 3
REPOSITORY_ENTRYPOINT_API_VERSION = 5
_load_lock = threading.RLock()
_project_root = Path(__file__).resolve().parents[1]


def _isolated_source(relative, prefix):
    source = _project_root / relative
    content_hash = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    name = prefix + "_" + content_hash
    with _load_lock:
        module = sys.modules.get(name)
        if module is not None:
            return module
        spec = importlib.util.spec_from_file_location(name, source)
        if spec is None or spec.loader is None:
            raise RuntimeError("无法加载论文解析入口")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return module


def load_pdf_input():
    loader = _isolated_source("frontend/pdf_entrypoint.py", "frontend._current_pdf_loader")
    return loader.load_pdf_input()
