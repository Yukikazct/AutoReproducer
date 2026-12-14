"""Recover a cached web entrypoint without changing an active worker's globals."""
import importlib
import importlib.util
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

import frontend.history_manager as history
import frontend.pipeline_entrypoint as entrypoint
import src.runtime_preparation as runtime


CURRENT_BACKEND = importlib.import_module("frontend.backend_pipeline")
APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(autouse=True)
def isolated_upgrade_cache():
    name = entrypoint._UPGRADED_MODULE
    previous = sys.modules.pop(name, None)
    try:
        yield
    finally:
        sys.modules.pop(name, None)
        if previous is not None:
            sys.modules[name] = previous


def cached_legacy_backend(monkeypatch):
    legacy = ModuleType("frontend.backend_pipeline")
    legacy.owner_state = {"active": True}
    exec("def run_pipeline_core():\n    return owner_state\n", vars(legacy))
    legacy.run_pipeline_background = Mock(side_effect=AssertionError("cached legacy entrypoint ran"))
    monkeypatch.setitem(sys.modules, "frontend.backend_pipeline", legacy)
    return legacy


def test_current_backend_returns_same_module_and_preserves_test_mocks(monkeypatch):
    start = Mock()
    monkeypatch.setattr(CURRENT_BACKEND, "run_pipeline_background", start)
    module = entrypoint.load_backend_pipeline()
    assert module is CURRENT_BACKEND
    assert module.run_pipeline_background is start
    assert entrypoint._UPGRADED_MODULE not in sys.modules


def test_stale_backend_upgrade_keeps_existing_worker_globals(monkeypatch):
    legacy = cached_legacy_backend(monkeypatch)
    old_core, old_start, old_globals = legacy.run_pipeline_core, legacy.run_pipeline_background, vars(legacy)
    upgraded = entrypoint.load_backend_pipeline()
    assert upgraded is not legacy and upgraded.BACKEND_API_VERSION == entrypoint.BACKEND_API_VERSION
    assert Path(upgraded.__file__).resolve() == APP.parent / "frontend" / "backend_pipeline.py"
    assert upgraded.run_pipeline_core.__globals__ is vars(upgraded)
    assert sys.modules["frontend.backend_pipeline"] is legacy
    assert legacy.run_pipeline_core is old_core and legacy.run_pipeline_background is old_start
    assert old_core.__globals__ is old_globals and old_core() is legacy.owner_state
    assert legacy.owner_state == {"active": True}
    assert entrypoint.load_backend_pipeline() is upgraded
    old_start.assert_not_called()


def test_receipt_publication_upgrade_replaces_cached_version_five(monkeypatch):
    legacy = cached_legacy_backend(monkeypatch)
    legacy.BACKEND_API_VERSION = 5
    legacy.ProgressStore = Mock()
    upgraded = entrypoint.load_backend_pipeline()
    assert upgraded is not legacy
    assert upgraded.BACKEND_API_VERSION > 5
    assert sys.modules['frontend.backend_pipeline'] is legacy
    assert legacy.run_pipeline_core() is legacy.owner_state


def test_concurrent_upgrade_loads_publish_one_complete_module(monkeypatch):
    legacy = cached_legacy_backend(monkeypatch)
    real_spec = importlib.util.spec_from_file_location
    executions = []

    def spec(name, path):
        result = real_spec(name, path)
        real_execute = result.loader.exec_module
        def execute(module):
            executions.append(module)
            time.sleep(.03)  # expose the partially registered module to other callers
            real_execute(module)
        result.loader.exec_module = execute
        return result

    monkeypatch.setattr(entrypoint.importlib.util, "spec_from_file_location", spec)
    barrier = threading.Barrier(6)
    def load():
        barrier.wait(timeout=5)
        return entrypoint.load_backend_pipeline()
    with ThreadPoolExecutor(max_workers=6) as pool:
        modules = list(pool.map(lambda _: load(), range(6)))
    assert len(executions) == 1
    assert all(module is modules[0] for module in modules)
    assert all(entrypoint._compatible(module) for module in modules)
    assert sys.modules["frontend.backend_pipeline"] is legacy


@pytest.mark.parametrize("failure", ["exception", "cancel", "incompatible"])
def test_failed_upgrade_removes_partial_alias_and_preserves_legacy(monkeypatch, failure):
    legacy = cached_legacy_backend(monkeypatch)
    error = KeyboardInterrupt("cancel") if failure == "cancel" else RuntimeError("broken backend source")
    class BrokenLoader:
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            assert sys.modules[entrypoint._UPGRADED_MODULE] is module
            module.partially_initialized = True
            if failure != "incompatible":
                raise error
    monkeypatch.setattr(entrypoint.importlib.util, "spec_from_file_location",
                        lambda name, source: importlib.util.spec_from_loader(name, BrokenLoader()))
    expected = KeyboardInterrupt if failure == "cancel" else RuntimeError
    with pytest.raises(expected):
        entrypoint.load_backend_pipeline()
    assert entrypoint._UPGRADED_MODULE not in sys.modules
    assert sys.modules["frontend.backend_pipeline"] is legacy
    assert legacy.run_pipeline_core() is legacy.owner_state
    legacy.run_pipeline_background.assert_not_called()
