"""User URL fallback retains source provenance and all experiment gates."""
from copy import deepcopy
import hashlib
from unittest.mock import Mock

import pytest

from discovered_fixtures import identity_review, write_pdf
from frontend.repository_fallback import fallback_for_pdf, manual_repository, repository_widget_key
from src.agents.repository_verifier import identity_view, validate_identity_review
from src.discovered_repository_reproduction import author_repository_input
from src.discovered_repository_plan import build_evidence_packet
from test_discovered_repository_service import (setup_service, use_preinstalled_cache,
                                              cpu_dependency_cache)


def test_fallback_is_available_only_for_same_failed_pdf():
    result = {"data": {"repository_fallback": {"available": True, "pdf_sha256": "a" * 64, "reason": "Not confirmed"}}}
    assert fallback_for_pdf(result, "a" * 64)["reason"] == "Not confirmed"
    assert fallback_for_pdf(result, "b" * 64) is None
    assert fallback_for_pdf({}, "a" * 64) is None
    assert repository_widget_key("a" * 64) != repository_widget_key("b" * 64)


@pytest.mark.parametrize("value", ["https://example.com/owner/repo", "file:///C:/data", "https://github.com/search", "not a URL"])
def test_manual_url_cannot_bypass_github_url_validation(value):
    url, error = manual_repository(value)
    assert not url and error


def test_manual_url_normalizes_repository_root():
    assert manual_repository("https://github.com/fixture-lab/model/blob/main/train.py") == ("https://github.com/fixture-lab/model", "")
    assert manual_repository("") == ("", "")


def test_failed_auto_confirmation_exposes_fallback_and_preserves_original_run(tmp_path, monkeypatch):
    fixture, runner, request, _ = setup_service(tmp_path, monkeypatch)
    write_pdf(fixture["pdf"], [["Separating Signed Signals", "Abstract", "No repository link was printed."]])
    # A missing literal PDF link alone does not block a discovered candidate.
    # Exercise the real last resort: discovery supplied no valid repository.
    request['resources'] = {}
    runner.runner.run = Mock(side_effect=AssertionError("Missing repository cannot execute"))
    result = runner.run(request)
    fallback = result["data"]["repository_fallback"]
    assert result["state"] == "ERROR" and result["data"]["validation"]["is_reproduced"] is None
    assert fallback["available"] and fallback["pdf_sha256"] == hashlib.sha256(fixture["pdf"].read_bytes()).hexdigest()
    assert result["data"]["run_dir"]
    runner.runner.run.assert_not_called()


def test_discovered_candidate_without_literal_pdf_link_can_prepare_without_claiming_authorship(
        tmp_path, monkeypatch):
    from src.pdf_input import extract_pdf_input
    fixture, runner, request, llm = setup_service(tmp_path, monkeypatch)
    document = extract_pdf_input(fixture['pdf'])
    url = fixture['snapshot']['url']
    write_pdf(fixture['pdf'], [[line for line in page.splitlines() if url not in line]
                              for page in document.page_texts])
    runner.runner.run = Mock(side_effect=AssertionError('Prepare-only cannot execute'))
    result = runner.run({**request, 'prepare_only': True})
    assert result['state'] == 'COMPLETED', result['error']
    data = result['data']
    assert data['reproduction_scope'] == 'author_code_execution'
    assert data['validation']['status'] == 'prepared'
    assert data['validation']['is_reproduced'] is None
    assert not data['repository_executed']
    assert data['resources']['repository_identity']['author_identity_confirmed'] is False
    assert data['resources']['selection_evidence']['source'] == 'model_discovered'
    assert {options['task'] for _, options in llm.calls} == {'author_execution_plan'}
    runner.runner.run.assert_not_called()


def test_user_url_is_candidate_provenance_and_does_not_claim_pdf_authorship(tmp_path, monkeypatch):
    fixture, _, request, _ = setup_service(tmp_path, monkeypatch)
    write_pdf(fixture["pdf"], [["Separating Signed Signals", "Abstract", "No repository link was printed."]])
    request["preferred_repo_url"] = fixture["snapshot"]["url"]
    document, url, evidence = author_repository_input(request, require_author=False)
    assert evidence["source"] == "user_supplied" and evidence["is_author_code"] is False and evidence["page"] is None
    with pytest.raises(ValueError):
        author_repository_input(request)
    packet = build_evidence_packet(fixture["pdf"], fixture["workspace"], fixture["snapshot"], for_identity_review=True)
    with pytest.raises(ValueError):
        identity_view(packet)
    packet["repository_input"] = {"source": "user_supplied", "url": url}
    view = identity_view(packet)
    # Use source IDs as the real model does, with honest unconfirmed ownership.
    model_view = deepcopy(view)
    for page in model_view["pdf"]["pages"]:
        page.pop("text")
    review = validate_identity_review(packet, identity_review(model_view))
    assert review["accepted"] and not review["author_identity_confirmed"]
    assert review["selection_source"] == "user_supplied"
    packet.pop("repository_input")
    with pytest.raises(ValueError):
        validate_identity_review(packet, review)


def test_user_provided_repository_completes_native_execution_without_claiming_authorship(
        tmp_path, monkeypatch, cpu_dependency_cache):
    fixture, runner, request, _ = setup_service(tmp_path, monkeypatch)
    request["preferred_repo_url"] = fixture["snapshot"]["url"]
    use_preinstalled_cache(monkeypatch, runner, cpu_dependency_cache)
    result = runner.run(request)
    assert result["state"] == "COMPLETED", result["error"]
    data = result["data"]
    assert data["execution_source"] == "user_supplied_repository" and data["repository_executed"] is True
    identity = data["resources"]["repository_identity"]
    assert identity["status"] == "unreviewed_execution" and identity["author_identity_confirmed"] is False
    assert data["validation"]["status"] == "author_code_completed"
    assert data["validation"]["is_reproduced"] is None
    assert data["resources"]["selection_evidence"]["source"] == "user_supplied"
    assert "原始作者命令" in data["report"] or "作者命令结束记录" in data["report"]
