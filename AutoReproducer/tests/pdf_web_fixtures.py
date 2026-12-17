"""Drive the ordinary PDF page and inspect the local worker pipe without starting a model."""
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
import src.local_llm_settings as settings
import src.runtime_preparation as runtime
from test_pdf_input_routing import write_pdf

APP = Path(__file__).resolve().parents[1] / 'app.py'
GENERIC_TITLE = 'A New Independent Evaluation Study'


@pytest.fixture
def pdf_page(monkeypatch, tmp_path, request):
    paper = write_pdf(tmp_path / 'paper.pdf', [getattr(request, 'param', GENERIC_TITLE), 'Abstract'])
    upload = UploadedFile(UploadedFileRec('upload', 'paper.pdf', 'application/pdf', paper.read_bytes()), FileURLs())

    def upload_pdf(*args, **kwargs):
        st.session_state[kwargs['key']] = upload
        return upload

    start = Mock()
    monkeypatch.setattr(st, 'file_uploader', upload_pdf)
    monkeypatch.setattr(history, 'get_project_data_dir', lambda: tmp_path)
    monkeypatch.setattr(settings, 'load_local_llm_settings', Mock())
    monkeypatch.setattr(backend, 'run_pipeline_background', start)
    monkeypatch.setenv('LLM_BASE_URL', 'https://api.invalid')
    monkeypatch.setenv('LLM_MODEL', 'fixture-model')
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    monkeypatch.setenv('AUTOREPRO_DATA_ROOT', str(tmp_path / 'data'))
    monkeypatch.setenv('AUTOREPRO_DEPS_ROOT', str(tmp_path / 'deps'))
    monkeypatch.delenv('AUTOREPRO_RESUME_PROGRESS', raising=False)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    assert not app.exception
    yield app, start
    for call in start.call_args_list:
        Path(call.kwargs['pdf_path']).unlink(missing_ok=True)


@pytest.fixture
def worker_request(monkeypatch, tmp_path):
    """Capture the request after thread creation, normalization and serialization."""
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    monkeypatch.setenv('AUTOREPRO_DATA_ROOT', str(tmp_path / 'data'))
    monkeypatch.setenv('AUTOREPRO_DEPS_ROOT', str(tmp_path / 'deps'))
    pdf = write_pdf(tmp_path / 'paper.pdf', [GENERIC_TITLE, 'Abstract'])
    progress = tmp_path / 'progress.jsonl'
    prepared = runtime.RuntimePreparation(str(tmp_path / 'safe-python.exe'), True, False,
                                          'isolated runtime fixture', 'cpython-312')
    monkeypatch.setattr(runtime, 'prepare_runtime', Mock(return_value=prepared))
    requests = []

    def worker(command, **kwargs):
        request = json.loads(kwargs['input'])
        requests.append(request)
        backend.ProgressStore(request['progress_path'], reset=False).emit({
            'type': 'done', 'result': {'state': 'COMPLETED', 'data': {}}})
        return subprocess.CompletedProcess(command, 0, '', '')

    monkeypatch.setattr(runtime, 'run_owned_process', worker)

    def submit(**options):
        thread = backend.run_pipeline_background(str(progress), pdf_path=str(pdf), cleanup_pdf=False, **options)
        thread.join(timeout=5)
        assert not thread.is_alive()
        request, = requests
        assert request['_managed_runtime'] is True
        snapshot = backend.ProgressStore.read_snapshot(str(progress))
        assert snapshot['done'] is True and snapshot['result']['state'] == 'COMPLETED'
        return request

    return submit
