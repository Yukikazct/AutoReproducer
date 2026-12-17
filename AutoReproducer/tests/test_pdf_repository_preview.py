"""Uploaded bytes expose repository evidence before any model or search call."""
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest

import frontend.history_manager as history
import frontend.pdf_entrypoint as entrypoint
import src.local_llm_settings as settings
import src.pdf_input as current_pdf
from src.llm.llm_client import LLMClient
from pdf_web_fixtures import pdf_page, worker_request
from test_pdf_repository_pipeline import write_repository_pdf


APP = Path(__file__).resolve().parents[1] / "app.py"
URL = "https://github.com/independent-lab/small-solver"


@pytest.fixture
def isolated_upgrade(monkeypatch):
    previous = sys.modules.pop(entrypoint._UPGRADED_MODULE, None)
    yield
    sys.modules.pop(entrypoint._UPGRADED_MODULE, None)
    if previous is not None:
        sys.modules[entrypoint._UPGRADED_MODULE] = previous


def test_current_pdf_entrypoint_preserves_current_parser_and_mocks(monkeypatch, isolated_upgrade):
    parser = Mock()
    monkeypatch.setattr(current_pdf, "extract_pdf_input", parser)
    assert entrypoint.load_pdf_input() is current_pdf
    assert entrypoint.load_pdf_input().extract_pdf_input is parser


def test_stale_pdf_module_upgrade_preserves_active_old_reader_globals(monkeypatch, tmp_path, isolated_upgrade):
    legacy = ModuleType("src.pdf_input")
    legacy.owner_state = {"running": True}
    exec("def extract_pdf_input(path):\n    return owner_state\n", vars(legacy))
    old_extract = legacy.extract_pdf_input
    monkeypatch.setitem(sys.modules, "src.pdf_input", legacy)
    current = entrypoint.load_pdf_input()
    assert current is not legacy and current.PDF_INPUT_API_VERSION == entrypoint.PDF_INPUT_API_VERSION
    assert sys.modules["src.pdf_input"] is legacy
    assert old_extract.__globals__ is vars(legacy) and old_extract("anything") is legacy.owner_state
    assert legacy.owner_state == {"running": True}
    paper = write_repository_pdf(tmp_path / "paper.pdf", [
        ["Independent paper", "Abstract"],
        ["Our source code is published at https://github.", "com/independent-lab/small-solver"],
    ])
    evidence = current.extract_pdf_input(paper).repository_links
    assert evidence[0]["url"] == URL and evidence[0]["page"] == 2
    assert evidence[0]["is_author_code"]


def test_binary_upload_preview_displays_later_page_author_link_without_model(monkeypatch, tmp_path):
    paper = write_repository_pdf(tmp_path / "paper.pdf", [
        ["Independent paper", "Abstract", "No repository on this page."],
        ["Our source code is published at https://github.", "com/independent-lab/small-solver"],
    ])
    upload = UploadedFile(UploadedFileRec("repository-preview", "input.pdf", "application/pdf",
                                         paper.read_bytes()), FileURLs())
    extract = Mock(wraps=current_pdf._extract_pdf_payload)
    monkeypatch.setattr(current_pdf, "_extract_pdf_payload", extract)
    markdown = Mock(side_effect=AssertionError("Preview only uses visible title and repository evidence"))
    monkeypatch.setattr(current_pdf, "convert_pdf_pages", markdown)

    def uploaded_file(*args, **kwargs):
        st.session_state[kwargs["key"]] = upload
        return upload

    monkeypatch.setattr(st, "file_uploader", uploaded_file)
    monkeypatch.setattr(settings, "load_local_llm_settings", Mock())
    monkeypatch.setattr(LLMClient, "chat", Mock(side_effect=AssertionError("Preview must not call a model")))
    monkeypatch.setattr(history, "get_project_data_dir", lambda: tmp_path)
    monkeypatch.delenv("AUTOREPRO_RESUME_PROGRESS", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["input_mode"] = "上传PDF"
    app.session_state["mock_mode"] = False
    app.session_state["docker_probe"] = (False, "local preview test")
    app.run()
    assert not app.exception
    assert any("PDF 原文代码声明链接" in item.value and URL in item.value for item in app.success)
    assert any("第 2 页" in item.value for item in app.caption)
    assert any("代码公开声明" in item.value for item in app.markdown)
    assert not app.session_state["running"] and app.session_state["progress_file"] is None
    LLMClient.chat.assert_not_called()
    extract.assert_called_once_with(paper.read_bytes(), preview=True)
    markdown.assert_not_called()


@pytest.mark.parametrize('mode', ['assess', 'run', 'explore'])
def test_uploaded_pdf_submits_opted_in_probe_budget(pdf_page, mode):
    app, start = pdf_page
    assert not app.sidebar.checkbox(key='pdf_resource_probe').value
    app.sidebar.checkbox(key='pdf_resource_only').set_value(mode == 'assess').run()
    if mode == 'explore':
        app.sidebar.checkbox(key='pdf_resource_explore').set_value(True).run()
        app.sidebar.number_input(key='pdf_study_budget').set_value(180).run()
        app.sidebar.number_input(key='pdf_study_candidates').set_value(1).run()
    app.sidebar.checkbox(key='pdf_resource_probe').set_value(True).run()
    app.sidebar.number_input(key='pdf_resource_vram_cap').set_value(1536).run()
    next(b for b in app.sidebar.button if '开始复现' in b.label).click().run()
    assert not app.exception
    assert start.call_count == 1, [item.value for item in app.error]
    options = start.call_args.kwargs['resource_options']
    expected = {'mode': mode, 'probe': True, 'vram_mib': 1536}
    if mode == 'explore':
        expected.update(budget_seconds=180, max_candidates=1)
    assert options == expected
    assert 'experiment_profile' not in start.call_args.kwargs
    assert not start.call_args.kwargs.get('strict_validation')


def test_custom_score_weights_must_total_100_before_submitting_pdf(pdf_page):
    app, start = pdf_page
    app.sidebar.checkbox(key='custom_reproducibility_weights').set_value(True).run()
    app.sidebar.number_input(key='weight_metrics').set_value(50).run()
    next(b for b in app.sidebar.button if b.label == '开始复现').click().run()
    assert not app.exception and not start.called
    assert any('评分权重合计' in error.value for error in app.sidebar.error)
    app.sidebar.number_input(key='weight_code').set_value(20).run()
    next(b for b in app.sidebar.button if b.label == '开始复现').click().run()
    assert not app.exception
    start.assert_called_once()
    assert start.call_args.kwargs['reproducibility_weights'] == {'environment': 30, 'metrics': 50, 'code': 20}
    assert 'resource_options' not in start.call_args.kwargs


def test_switch_to_static_assessment_ignores_previous_exploration_and_weights(pdf_page):
    app, start = pdf_page
    app.sidebar.checkbox(key='pdf_resource_explore').set_value(True).run()
    app.sidebar.checkbox(key='custom_reproducibility_weights').set_value(True).run()
    app.sidebar.number_input(key='weight_metrics').set_value(1).run()
    app.sidebar.checkbox(key='pdf_resource_only').set_value(True).run()
    assert app.sidebar.checkbox(key='pdf_resource_explore').disabled
    next(b for b in app.sidebar.button if b.label == '开始复现').click().run()
    assert not app.exception
    start.assert_called_once()
    assert start.call_args.kwargs['resource_options'] == {'mode': 'assess', 'probe': False}
    assert 'reproducibility_weights' not in start.call_args.kwargs
    assert not start.call_args.kwargs['source_repair']
    assert not start.call_args.kwargs['intelligent_recovery']


def test_same_pdf_preview_refreshes_for_new_source_generation_without_restarting(monkeypatch, tmp_path):
    """A cached upload must not hide an extraction repair on a running host."""
    import hashlib
    import frontend.repository_entrypoint as repository_entrypoint

    paper = write_repository_pdf(tmp_path / "generation.pdf", [
        ["Independent cache generation paper", "Abstract", "Our code is available at " + URL],
    ])
    payload = paper.read_bytes()
    old_url = "https://github.com/independent-lab/truncated"
    new_url = "https://github.com/independent-lab/complete-repository"

    def generation(name, url):
        module = ModuleType(name)
        module.PDF_SOURCE_FINGERPRINT = name
        module.PDFInputError = current_pdf.PDFInputError
        module.PDFParserUnavailable = current_pdf.PDFParserUnavailable
        module.owner = {"running": True, "calls": 0}
        module.payload = payload
        module.document = SimpleNamespace(
            sha256=hashlib.sha256(payload).hexdigest(), page_count=1,
            repository_links=({"url": url, "page": 1, "is_author_code": True,
                               "evidence_type": "author_code_statement",
                               "context": "Our code is available at " + url},))
        exec("def preview_pdf_input(upload, mock_mode):\n"
             "    assert upload == payload and not mock_mode\n"
             "    owner['calls'] += 1\n"
             "    return {'resolution': {}, 'repository_links': list(document.repository_links),\n"
             "            'pdf_input': {'sha256': document.sha256, 'pages': document.page_count}}\n", vars(module))
        return module

    old_parser = generation("preview-old-source-generation", old_url)
    new_parser = generation("preview-new-source-generation", new_url)
    old_extract = old_parser.preview_pdf_input
    selected = {"module": old_parser}
    monkeypatch.setattr(repository_entrypoint, "load_pdf_input", lambda: selected["module"])
    upload = UploadedFile(UploadedFileRec("source-generation-preview", "generation.pdf",
                                         "application/pdf", payload), FileURLs())

    def uploaded_file(*args, **kwargs):
        st.session_state[kwargs["key"]] = upload
        return upload

    monkeypatch.setattr(st, "file_uploader", uploaded_file)
    monkeypatch.setattr(settings, "load_local_llm_settings", Mock())
    monkeypatch.setattr(LLMClient, "chat", Mock(side_effect=AssertionError("Preview must not call a model")))
    monkeypatch.setattr(history, "get_project_data_dir", lambda: tmp_path)
    monkeypatch.delenv("AUTOREPRO_RESUME_PROGRESS", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.session_state["input_mode"] = "上传PDF"
    app.session_state["mock_mode"] = False
    app.session_state["docker_probe"] = (False, "preview source generation test")
    app.run()
    assert not app.exception
    assert any("PDF 原文代码声明链接" in item.value and old_url in item.value for item in app.success)

    app.run()
    assert not app.exception
    assert old_parser.owner == {"running": True, "calls": 1}

    selected["module"] = new_parser
    app.run()
    assert not app.exception
    assert any("PDF 原文代码声明链接" in item.value and new_url in item.value for item in app.success)
    assert not any("PDF 原文代码声明链接" in item.value and old_url in item.value for item in app.success)
    assert new_parser.owner["calls"] == 1
    assert old_extract.__globals__ is vars(old_parser)
    assert old_parser.owner == {"running": True, "calls": 1}
    assert not app.session_state["running"] and app.session_state["progress_file"] is None
    assert not list(tmp_path.rglob("progress_*.jsonl"))
    LLMClient.chat.assert_not_called()
