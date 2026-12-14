"""PDF uploads exercise the actual web/backend entrypoints without training."""
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest

import frontend.backend_pipeline as backend
import frontend.history_manager as history
import frontend.repository_entrypoint as repository_entrypoint
import src.local_llm_settings as local_settings
import src.pdf_input as pdf_input
import src.runtime_preparation as runtime
from src.audit.audit_logger import AuditLogger
from src.repository_reproduction import RepositoryReproduction
from test_pdf_input_routing import TITLE, write_pdf


APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def safe_handoff(monkeypatch, tmp_path):
    prepared = runtime.RuntimePreparation(str(tmp_path / "safe-python.exe"),
                                          True, False, "Store host", "cpython-312")
    requirement = Mock(return_value="Switch Store host to safe Python")
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(runtime, "runtime_requirement", requirement)
    monkeypatch.setattr(runtime, "prepare_runtime", prepare)
    host_factory = Mock(side_effect=AssertionError("Host must not construct an orchestrator"))
    monkeypatch.setattr(backend, "_create_orchestrator", host_factory)
    requests = []

    def worker(command, **kwargs):
        request = json.loads(kwargs["input"])
        # Background tasks now parse inside the owned worker. Emulate that
        # boundary instead of assuming the host has already parsed the upload.
        if request.get('pdf_path'):
            request = pdf_input.resolve_pdf_request(request)
        requests.append(request)
        assert command[0] == prepared.executable
        assert "LLM_API_KEY" not in kwargs["env"]
        child = backend.ProgressStore(request["progress_path"], reset=False)
        child.emit({"type": "done", "result": {
            "state": "COMPLETED", "error": None,
            "data": {"pdf_resolution": request.get("pdf_resolution")},
        }})
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(runtime, "run_owned_process", worker)
    return requests, requirement, prepare, host_factory


@pytest.mark.parametrize("review", [True, False])
def test_explicit_pdf_profile_is_verified_before_store_handoff_and_disables_legacy_review(tmp_path, safe_handoff, review):
    requests, requirement, prepare, host_factory = safe_handoff
    source = write_pdf(tmp_path / "paper.pdf", [TITLE, "Authors", "Abstract"])
    progress = tmp_path / "progress.jsonl"
    result = backend.run_pipeline_core(str(progress), pdf_path=str(source),
                                       experiment_profile="neural_ode_spiral",
                                       use_llm_review=review, allow_result_summary_review=False)
    request, = requests
    assert request["experiment_profile"] == "neural_ode_spiral"
    assert request["pdf_resolution"]["title"] == TITLE
    assert request["pdf_resolution"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert request["use_llm_review"] is False
    assert request["allow_result_summary_review"] is False
    assert request["optimization_mode"] == "off"
    assert request["_managed_runtime"] is True
    assert result["data"]["pdf_resolution"] == request["pdf_resolution"]
    requirement.assert_called_once()
    prepare.assert_called_once()
    host_factory.assert_not_called()
    events = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    assert events[0]["type"] == "pdf_resolution"
    assert backend.ProgressStore.read_snapshot(str(progress))["done"] is True


@pytest.mark.parametrize('execution_only', [True, False])
def test_generic_pdf_upload_preserves_execution_objective_through_managed_worker(
        monkeypatch, tmp_path, safe_handoff, execution_only):
    requests, _, _, host_factory = safe_handoff
    source = write_pdf(tmp_path / 'new-paper.pdf', [
        'Unregistered Native Experiment', 'Authors', 'Abstract',
        'Our code is available at https://github.com/invented-fixtures/signals'])
    upload = UploadedFile(UploadedFileRec('objective-fixture', 'new-paper.pdf', 'application/pdf',
                                         source.read_bytes()), FileURLs())

    def uploaded_file(*args, **kwargs):
        st.session_state[kwargs['key']] = upload
        return upload

    monkeypatch.setattr(st, 'file_uploader', uploaded_file)
    monkeypatch.setattr(local_settings, 'load_local_llm_settings', Mock())
    monkeypatch.setattr(history, 'get_project_data_dir', lambda: tmp_path)
    monkeypatch.delenv('AUTOREPRO_RESUME_PROGRESS', raising=False)
    monkeypatch.setenv('LLM_BASE_URL', 'https://api.invalid')
    monkeypatch.setenv('LLM_MODEL', 'fixture-model')
    monkeypatch.setenv('LLM_API_KEY', 'fixture-key')
    threads = []
    fresh_backend = repository_entrypoint.load_repository_backend()
    real_start = fresh_backend.run_pipeline_background
    progress_paths = []

    def start(path, **kwargs):
        progress_paths.append(Path(path))
        thread = real_start(path, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(fresh_backend, 'run_pipeline_background', start)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state['input_mode'] = '上传PDF'
    app.session_state['mock_mode'] = False
    app.session_state['docker_probe'] = (False, 'local execution fixture')
    try:
        app.run()
        assert not app.exception
        assert not any(item.label == '先运行作者仓库代码' for item in app.sidebar.checkbox)
        next(button for button in app.sidebar.button if '开始复现' in button.label).click().run()
        assert not app.exception
        assert len(threads) == 1
        threads[0].join(timeout=5)
        assert not threads[0].is_alive()
        request, = requests
        assert request['author_execution_only'] is True
        assert request['experiment_profile'] is None
        assert request['pdf_path'] != str(source) and not Path(request['pdf_path']).exists()
        host_factory.assert_not_called()
    finally:
        for thread in threads:
            thread.join(timeout=5)
        for path in progress_paths:
            path.unlink(missing_ok=True)


@pytest.mark.parametrize("kind", ["missing", "invalid", "blank"])
def test_invalid_backend_pdf_rejected_before_constructing_llm_or_orchestrator(monkeypatch, tmp_path, kind):
    source = tmp_path / "paper.pdf"
    if kind == "invalid":
        source.write_text("not PDF content", encoding="utf-8")
    elif kind == "blank":
        write_pdf(source)
    llm = Mock(side_effect=AssertionError("Rejected PDF must not construct LLM"))
    host = Mock(side_effect=AssertionError("Rejected PDF must not construct orchestrator"))
    prepare = Mock(side_effect=AssertionError("Invalid bytes do not require training runtime"))
    monkeypatch.setattr(backend, "LLMClient", llm)
    monkeypatch.setattr(backend, "_create_orchestrator", host)
    monkeypatch.setattr(runtime, "prepare_runtime", prepare)
    progress = tmp_path / "progress.jsonl"
    result = backend.run_pipeline_core(str(progress), pdf_path=str(source), paper_title=TITLE)
    assert result["state"] == "ERROR"
    assert result["data"]["pdf_input"]["status"] == "rejected"
    assert "execution" not in result["data"]
    assert backend.ProgressStore.read_snapshot(str(progress))["running"] is False
    llm.assert_not_called()
    host.assert_not_called()
    prepare.assert_not_called()


def test_missing_pdf_parser_recovers_before_host_agents_and_resolves_again_in_managed_worker(monkeypatch, tmp_path):
    source = write_pdf(tmp_path / "paper.pdf", [TITLE, "Authors", "Abstract"])
    progress = tmp_path / "progress.jsonl"
    real_resolve = pdf_input.resolve_pdf_request
    resolver = Mock(side_effect=[pdf_input.PDFParserUnavailable("parser missing"),
                                real_resolve({"pdf_path": str(source)})])
    monkeypatch.setattr(pdf_input, "resolve_pdf_request", resolver)
    prepared = runtime.RuntimePreparation(str(tmp_path / "safe-python.exe"), True, False,
                                          "PDF parser recovery", "cpython-312")
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(runtime, "prepare_runtime", prepare)
    requirement = Mock(side_effect=AssertionError("Known missing parser already requires recovery"))
    monkeypatch.setattr(runtime, "runtime_requirement", requirement)
    logger = Mock(session_id="pdf-fixture")
    logger.get_summary.return_value = []
    logger.get_stats.return_value = {"duration_sec": 0, "llm_calls": 0}
    monkeypatch.setattr(backend, "AuditLogger", Mock(return_value=logger))
    managed = {"active": False}
    requests = []

    class ReaderFixture:
        def run(self, request, on_event):
            requests.append(request)
            document = pdf_input.extract_pdf_input(request["pdf_path"])
            return {"state": "COMPLETED", "error": None,
                    "data": {"pdf_input": {"sha256": document.sha256}}}

    def factory(**kwargs):
        assert managed["active"], "Host agents ran before parser recovery"
        return ReaderFixture()

    monkeypatch.setattr(backend, "_create_orchestrator", factory)

    def worker(command, **kwargs):
        payload = json.loads(kwargs["input"])
        assert payload["experiment_profile"] is None
        assert payload["pdf_path"] == str(source)
        managed["active"] = True
        try:
            result = backend.run_pipeline_core(**payload)
        finally:
            managed["active"] = False
        assert result["state"] == "COMPLETED"
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(runtime, "run_owned_process", worker)
    result = backend.run_pipeline_core(str(progress), pdf_path=str(source), use_llm_review=False)
    assert result["state"] == "COMPLETED", result.get("error")
    prepare.assert_called_once()
    requirement.assert_not_called()
    assert resolver.call_count == 2
    request, = requests
    assert request["experiment_profile"] is None and request["pdf_resolution"] is None
    assert result["data"]["pdf_input"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


@pytest.mark.parametrize("title,profile", [
    (TITLE, "neural_ode_spiral"),
    ("Are Transformers Effective for Time Series Forecasting?", "dlinear_etth1_reference"),
])
def test_pdf_provenance_survives_author_source_failure_in_both_reviewed_pipeline_types(
        monkeypatch, tmp_path, title, profile):
    import src.repository_reproduction as repository
    source = write_pdf(tmp_path / "paper.pdf", [title, "Authors", "Abstract"])
    request = pdf_input.resolve_pdf_request({"pdf_path": str(source), "use_llm_review": False,
                                             "experiment_profile": profile})
    unavailable = Mock(side_effect=RuntimeError("author source unavailable fixture"))
    monkeypatch.setattr(repository, "export_repository", unavailable)
    logger = AuditLogger(log_dir=str(tmp_path / "logs"))
    result = RepositoryReproduction(tmp_path / "data", logger).run(request)
    unavailable.assert_called_once()
    assert "author source unavailable fixture" in result["error"]
    assert result["data"]["pdf_resolution"] == request["pdf_resolution"]
    assert result["data"]["pdf_resolution"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


@pytest.mark.parametrize("review", [None, False, True])
@pytest.mark.parametrize("stale_action", ["仅准备源码和命令", "准备实验环境"])
def test_actual_upload_start_verifies_bytes_and_ignores_stale_preset_controls(monkeypatch, tmp_path, safe_handoff, review, stale_action):
    requests, requirement, prepare, host_factory = safe_handoff
    source = write_pdf(tmp_path / "real-upload.pdf", [TITLE, "Authors", "Abstract", "Actual upload text"])
    payload = source.read_bytes()
    upload = UploadedFile(UploadedFileRec("fixture-file", "unrelated-name.pdf", "application/pdf", payload), FileURLs())
    monkeypatch.delenv("AUTOREPRO_RESUME_PROGRESS", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://api.invalid")
    monkeypatch.setenv("LLM_MODEL", "fixture-model")
    monkeypatch.setenv("LLM_API_KEY", "fixture-key")
    monkeypatch.setattr(local_settings, "load_local_llm_settings", Mock())
    monkeypatch.setattr(history, "get_project_data_dir", lambda: tmp_path)

    def uploaded_file(*args, **kwargs):
        st.session_state[kwargs["key"]] = upload
        return upload

    monkeypatch.setattr(st, "file_uploader", uploaded_file)
    threads, progress_paths = [], []
    fresh_backend = repository_entrypoint.load_repository_backend()
    real_start = fresh_backend.run_pipeline_background

    def start(path, **kwargs):
        assert not Path(path).exists(), "Do not overwrite an existing user run"
        assert Path(kwargs["pdf_path"]).read_bytes() == payload
        progress_paths.append(Path(path))
        thread = real_start(path, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(fresh_backend, "run_pipeline_background", start)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["input_mode"] = "上传PDF"
    app.session_state["mock_mode"] = False
    app.session_state["docker_probe"] = (False, "test uses local execution")
    if review is not None:
        app.session_state["pdf_llm_review"] = review
    app.session_state["method_action"] = stale_action
    app.session_state["method_optimization"] = "validate"
    app.session_state["method_llm_review"] = True
    try:
        app.run()
        assert not app.exception
        assert not any("rtqichen/torchdiffeq" in notice.value for notice in app.success)
        assert not any(item.label == '先运行作者仓库代码' for item in app.sidebar.checkbox)
        assert not any(item.key == 'pdf_llm_review' for item in app.sidebar.checkbox)
        next(button for button in app.sidebar.button if "开始复现" in button.label).click().run()
        assert not app.exception
        assert len(threads) == 1
        threads[0].join(timeout=5)
        assert not threads[0].is_alive()
        request, = requests
        assert request["experiment_profile"] is None and not request.get("pdf_resolution")
        assert request["mock_mode"] is False and request["author_execution_only"] is True
        assert request["base_url"] == "https://api.invalid" and request["model_name"] == "fixture-model"
        assert request["api_key"] == "fixture-key"
        assert request["use_llm_review"] is False
        assert request["prepare_only"] is False and request["prepare_environment"] is False
        assert request["optimization_mode"] == "off" and request["enable_optimization"] is False
        assert request["allow_result_summary_review"] is False
        assert request["pdf_path"] != str(source)
        assert not Path(request["pdf_path"]).exists(), "Background owner must clean its upload copy"
        host_factory.assert_not_called()
        prepare.assert_called_once()
        requirement.assert_not_called()
        app.run()
        assert not app.exception
        assert app.session_state["running"] is False
    finally:
        for thread in threads:
            thread.join(timeout=5)
        for path in progress_paths:
            path.unlink(missing_ok=True)
