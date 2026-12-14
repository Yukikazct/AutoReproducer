"""The SGC PDF shortcut is explicit and bound to the current upload."""
import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest

from frontend import history_manager, repository_entrypoint
from src import pdf_input
from src.sgc_profile import SGC_PDF_SHA256, SGC_PROFILE_ID


ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / 'examples/papers/pdf/sgc_1902.07153_holdout_01.pdf'


def test_sgc_explicit_profile_binds_current_pdf_and_rejects_replaced_bytes(monkeypatch, tmp_path):
    raw = PDF.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SGC_PDF_SHA256
    # Keep parsing and hashing real. Markdown conversion is unrelated to identity.
    monkeypatch.setattr(pdf_input, 'convert_pdf_pages', lambda payload, pages: (pages, {}))
    path = tmp_path / 'renamed.pdf'
    path.write_bytes(raw)
    request = {'pdf_path': str(path), 'experiment_profile': SGC_PROFILE_ID,
               'pdf_resolution': {'sha256': 'old-preview'}}
    evidence = pdf_input.resolve_pdf_request(request)['pdf_resolution']
    assert evidence['sha256'] == SGC_PDF_SHA256 and evidence['bytes'] == len(raw)
    assert evidence['profile'] == SGC_PROFILE_ID and evidence['source'] == 'exact_pdf_sha256'
    assert evidence['title'] == 'Simplifying Graph Convolutional Networks'
    assert evidence['scope'] == 'selected_paper_experiment' and evidence['pages'] > 1
    assert request['pdf_resolution'] == {'sha256': 'old-preview'}
    path.write_bytes(raw + b'\n')
    with pytest.raises(pdf_input.PDFInputError, match='SGC'):
        pdf_input.resolve_pdf_request({**request, 'pdf_resolution': evidence})


def test_sgc_document_alone_does_not_override_generic_or_strict_requests():
    document = pdf_input.PDFInput('', 'Simplifying Graph Convolutional Networks', '', 1, SGC_PDF_SHA256, 10)
    for strict in (False, True):
        request = {'strict_validation': strict, 'pdf_resolution': {'profile': SGC_PROFILE_ID}}
        assert pdf_input._resolve_document_request(request, document) == {'strict_validation': strict}


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(history_manager, 'get_project_data_dir', lambda: tmp_path)
    monkeypatch.setattr('src.local_llm_settings.load_local_llm_settings', lambda: None)
    monkeypatch.setenv('AUTOREPRO_DATA_ROOT', str(tmp_path / 'data'))
    monkeypatch.setenv('AUTOREPRO_DEPS_ROOT', str(tmp_path / 'deps'))
    monkeypatch.delenv('AUTOREPRO_RESUME_PROGRESS', raising=False)
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    instance = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=45)
    instance.session_state['progress_file'] = None
    instance.session_state['mock_mode'] = False
    return instance


def test_upload_offers_opt_in_and_submits_fixed_profile_without_api(app, monkeypatch):
    upload = UploadedFile(UploadedFileRec('sgc', 'paper.pdf', 'application/pdf', PDF.read_bytes()), FileURLs())

    def uploaded(*args, **kwargs):
        st.session_state[kwargs['key']] = upload
        return upload

    start = Mock()
    monkeypatch.setattr(st, 'file_uploader', uploaded)
    monkeypatch.setattr(repository_entrypoint, 'background_entrypoint', lambda background: start)
    app.session_state['input_mode'] = '上传PDF'
    app.run()
    assert not app.exception
    checkbox = app.sidebar.checkbox(key='pdf_sgc_citation')
    assert not checkbox.value and app.sidebar.checkbox(key='pdf_strict_validation') is not None
    checkbox.check().run()
    assert not app.exception
    assert not any(w.key in ('pdf_strict_validation', 'pdf_source_repair') for w in app.sidebar.checkbox)
    next(button for button in app.sidebar.button if button.label == '开始复现').click().run()
    assert not app.exception and start.call_count == 1
    request = start.call_args.kwargs
    saved = Path(request['pdf_path'])
    try:
        assert saved.read_bytes() == PDF.read_bytes()
        assert request['experiment_profile'] == SGC_PROFILE_ID
        assert not request['strict_validation'] and not request['source_repair']
        assert not request['intelligent_recovery'] and not request['api_key']
        assert not any('未填写 API Key' in w.value for w in app.warning)
    finally:
        saved.unlink()


def test_sgc_result_shows_observed_means_separately_from_references(app):
    rows = [{'dataset': dataset, 'actual': actual, 'reference': reference}
            for dataset, actual, reference in [('Cora', 81.03, 81.0), ('Citeseer', 71.87, 71.9),
                                                ('Pubmed', 78.94, 78.9)]]
    app.session_state['result'] = {'state': 'COMPLETED', 'data': {
        'experiment_spec': {'id': SGC_PROFILE_ID},
        'validation': {'status': 'reproduced', 'is_reproduced': True, 'comparisons': rows}}}
    app.run()
    assert not app.exception
    assert any('SGC 表 2' in item.value for item in app.success)
    for row in rows:
        assert any(row['dataset'] in item.value and f"{row['actual']:.2f}%" in item.value
                   and f"{row['reference']:.1f}%" in item.value for item in app.markdown)
