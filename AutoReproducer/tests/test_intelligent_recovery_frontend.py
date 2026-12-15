"""Recovery permission survives web and worker boundaries without stale consent."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import frontend.backend_pipeline as backend
import frontend.pipeline_entrypoint as loader
from src.corpus import list_papers
from test_pdf_input_routing import TITLE, write_pdf
from pdf_web_fixtures import GENERIC_TITLE, pdf_page, worker_request


@pytest.mark.parametrize('enabled', [False, True])
def test_backend_passes_explicit_recovery_permission_to_service(monkeypatch, tmp_path, enabled):
    pdf = write_pdf(tmp_path / 'paper.pdf', [GENERIC_TITLE, 'Abstract'])
    service = SimpleNamespace(run=Mock(return_value={'state': 'COMPLETED', 'data': {}}))
    monkeypatch.setattr(backend, '_create_orchestrator', lambda **kwargs: service)
    backend.run_pipeline_core(str(tmp_path / 'progress.jsonl'), pdf_path=str(pdf),
                              intelligent_recovery=enabled, _managed_runtime=True,
                              use_llm_review=True, allow_result_summary_review=True)
    request = service.run.call_args.args[0]
    assert request['intelligent_recovery'] is enabled
    assert request['use_llm_review'] is False
    assert request['allow_result_summary_review'] is False


@pytest.mark.parametrize('invalid', ['true', 'false', 1, 0, None, {}, []])
def test_backend_rejects_implicit_recovery_consent_before_loading_models(monkeypatch, tmp_path, invalid):
    model = Mock(side_effect=AssertionError('invalid input must not load a model'))
    worker = Mock(side_effect=AssertionError('invalid input must not start a worker'))
    monkeypatch.setattr(backend, 'LLMClient', model)
    monkeypatch.setattr(backend, '_run_prepared_pipeline', worker)
    result = backend.run_pipeline_core(str(tmp_path / 'progress.jsonl'),
                                      intelligent_recovery=invalid)
    assert result['state'] == 'ERROR'
    assert 'intelligent_recovery' in result['error']
    model.assert_not_called()
    worker.assert_not_called()


def test_backend_default_leaves_recovery_disabled(monkeypatch, tmp_path):
    service = SimpleNamespace(run=Mock(return_value={'state': 'COMPLETED', 'data': {}}))
    monkeypatch.setattr(backend, '_create_orchestrator', lambda **kwargs: service)
    backend.run_pipeline_core(str(tmp_path / 'progress.jsonl'), paper_title=GENERIC_TITLE,
                              _managed_runtime=True)
    assert service.run.call_args.args[0]['intelligent_recovery'] is False


@pytest.mark.parametrize('enabled', [False, True])
def test_recovery_permission_survives_background_and_managed_worker(worker_request, enabled):
    request = worker_request(intelligent_recovery=enabled)
    assert request['intelligent_recovery'] is enabled


def test_cached_backend_is_upgraded_for_new_recovery_argument(monkeypatch):
    from types import ModuleType
    import sys

    old = ModuleType('frontend.backend_pipeline')
    old.BACKEND_API_VERSION = 12
    old.ProgressStore = Mock()
    old.run_pipeline_background = Mock()
    monkeypatch.setitem(sys.modules, 'frontend.backend_pipeline', old)
    upgraded = loader.load_backend_pipeline()
    assert upgraded is not old
    assert upgraded.BACKEND_API_VERSION == loader.BACKEND_API_VERSION
    assert sys.modules['frontend.backend_pipeline'] is old


@pytest.mark.parametrize('enabled', [False, True])
def test_generic_pdf_recovery_checkbox_defaults_on_and_submits_bool(pdf_page, enabled):
    app, capture = pdf_page
    checkbox = app.sidebar.checkbox(key='pdf_intelligent_recovery')
    assert checkbox.value is True
    assert app.sidebar.selectbox(key='pdf_intelligent_recovery_mode').value == 'collaborative'
    if not enabled:
        checkbox.uncheck().run()
        assert 'pdf_intelligent_recovery_mode' not in [row.key for row in app.sidebar.selectbox]
    next(button for button in app.sidebar.button if button.label == '开始复现').click().run()
    assert not app.exception
    request = capture.call_args.kwargs
    assert request['intelligent_recovery'] is enabled
    assert not request.get('use_llm_review')


@pytest.mark.parametrize('route', ['mock', 'corpus', 'assessment'])
def test_other_routes_ignore_stale_pdf_recovery_selection(pdf_page, route):
    app, capture = pdf_page
    app.sidebar.selectbox(key='pdf_intelligent_recovery_mode').select('single').run()
    if route == 'mock':
        app.sidebar.toggle[0].set_value(True).run()
    elif route == 'corpus':
        app.sidebar.selectbox(key='corpus_paper_select').select(list_papers()[0]['id']).run()
    else:
        app.sidebar.checkbox(key='pdf_resource_only').check().run()
    assert not app.exception
    assert 'pdf_intelligent_recovery' not in [row.key for row in app.sidebar.checkbox]
    next(button for button in app.sidebar.button if button.label == '开始复现').click().run()
    assert not app.exception
    request = capture.call_args.kwargs
    assert request['intelligent_recovery'] is False
    assert request['intelligent_recovery_mode'] == 'collaborative'
    assert request['source_repair'] is False
    if route != 'assessment':
        assert 'resource_options' not in request and 'reproducibility_weights' not in request


@pytest.mark.parametrize('pdf_page', [TITLE], indirect=True)
def test_known_paper_still_uses_ordinary_pdf_recovery(pdf_page):
    app, capture = pdf_page
    assert app.sidebar.checkbox(key='pdf_intelligent_recovery').value
    assert not any(row.key == 'pdf_strict_validation' for row in app.sidebar.checkbox)
    next(button for button in app.sidebar.button if button.label == '开始复现').click().run()
    assert not app.exception
    request = capture.call_args.kwargs
    assert request['intelligent_recovery'] is True
    assert request['author_execution_only'] is True
    assert 'experiment_profile' not in request
