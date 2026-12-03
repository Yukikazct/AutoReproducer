"""Planning gates run before any execution and use complete original evidence."""
from copy import deepcopy
import hashlib
import io
import json
from unittest.mock import Mock

import pytest

from discovered_fixtures import PlannedLLM, accepted_review, make_experiment
from src import discovered_repository_plan as planner
from src.dependency_versions import compatibility_pins


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    # Only this test module isolates the runtime validator; service/runtime
    # integration tests use the real capture implementation and real scripts.
    monkeypatch.setattr(planner, "_validate_capture", lambda value, *_: deepcopy(value))
    monkeypatch.setattr(planner, "_capture_schema", lambda: "fixture capture schema")
    fixture = make_experiment(tmp_path)
    fixture["packet"] = planner.build_evidence_packet(fixture["pdf"], fixture["workspace"], fixture["snapshot"])
    return fixture


def validate(fixture, proposal=None):
    return planner.validate_plan(proposal or fixture["proposal"], fixture["packet"], fixture["workspace"])


def test_strict_preload_leaves_room_to_read_a_later_experiment(experiment):
    workspace, snapshot = experiment['workspace'], experiment['snapshot']
    for number in range(8):
        name = f'variant-{number}/training.py'
        source = ('# frozen author source\n' * 1100).encode()
        (workspace / name).parent.mkdir()
        (workspace / name).write_bytes(source)
        snapshot['files'][name] = hashlib.sha256(source).hexdigest()

    def packet(reserve):
        return planner.build_evidence_packet(experiment['pdf'], workspace, snapshot,
            max_source_bytes=105000, reserve_protocol_reads=reserve)

    requested = ['variant-6/training.py', 'variant-7/training.py']
    unreserved = packet(False)
    with pytest.raises(planner.PlanEvidenceError, match='bounded source budget'):
        planner._add_requested_files(requested, unreserved, workspace)
    strict = packet(True)
    initially_read = dict(strict['repository']['files'])
    space = planner._planning_view(strict)['remaining_source_budget']
    assert space['bytes'] >= sum(strict['file_inventory'][name]['bytes'] for name in requested)
    planner._add_requested_files(requested, strict, workspace)
    for name in requested:
        assert strict['repository']['files'][name]['sha256'] == snapshot['files'][name]
    assert strict['limits'] == unreserved['limits']
    assert all(strict['repository']['files'][name] == entry for name, entry in initially_read.items())
    before = deepcopy(strict)
    with pytest.raises(planner.PlanEvidenceError, match=r'bytes and \d+ files remain.*variant-5'):
        planner._add_requested_files(['variant-4/training.py', 'variant-5/training.py'], strict, workspace)
    assert strict == before


def test_strict_preload_reserves_file_slots_for_many_small_sources(experiment):
    workspace, snapshot = experiment['workspace'], experiment['snapshot']
    raw = b'# small source\n'
    for number in range(70):
        name = f'variant_{number:02}.py'
        (workspace / name).write_bytes(raw)
        snapshot['files'][name] = hashlib.sha256(raw).hexdigest()
    strict = planner.build_evidence_packet(experiment['pdf'], workspace, snapshot,
        max_files=64, reserve_protocol_reads=True)
    assert strict['limits']['source_files'] == 64
    assert planner._planning_view(strict)['remaining_source_budget']['files'] == 32
    target = 'variant_69.py'
    assert target not in strict['repository']['files']
    planner._add_requested_files([target], strict, workspace)
    assert strict['repository']['files'][target]['sha256'] == snapshot['files'][target]


def test_strict_preload_defers_a_readme_that_would_exhaust_the_budget(experiment):
    workspace, snapshot = experiment['workspace'], experiment['snapshot']
    for name, raw in [('README.md', b'x' * 12000), ('selected.py', b'#' * 6200)]:
        (workspace / name).write_bytes(raw)
        snapshot['files'][name] = hashlib.sha256(raw).hexdigest()
    strict = planner.build_evidence_packet(experiment['pdf'], workspace, snapshot,
        max_source_bytes=12000, reserve_protocol_reads=True)
    assert 'README.md' not in strict['repository']['files']
    assert 'selected.py' not in strict['repository']['files']
    assert planner._planning_view(strict)['remaining_source_budget']['bytes'] >= 6200
    planner._add_requested_files(['selected.py'], strict, workspace)
    assert strict['repository']['files']['selected.py']['sha256'] == snapshot['files']['selected.py']


def test_strict_preload_uses_smallest_seed_when_no_two_sources_fit(experiment):
    workspace, snapshot = experiment['workspace'], experiment['snapshot']
    snapshot['files'] = {}
    for name, raw in [('README.md', b'x' * 9000), ('selected.py', b'#' * 6100)]:
        (workspace / name).write_bytes(raw)
        snapshot['files'][name] = hashlib.sha256(raw).hexdigest()
    strict = planner.build_evidence_packet(experiment['pdf'], workspace, snapshot,
        max_source_bytes=10000, reserve_protocol_reads=True)
    assert list(strict['repository']['files']) == ['selected.py']
    with pytest.raises(planner.PlanEvidenceError, match='3900 bytes.*README.md'):
        planner._add_requested_files(['README.md'], strict, workspace)


@pytest.mark.parametrize('first,second,request_limit,outcome,expected_requests', [
    ('cutoff', 'accepted', 2, 'accepted', 2),
    ('cutoff', 'cutoff', 3, 'invalid', 2),
    ('cutoff', 'invalid', 3, 'invalid', 2),
    ('cutoff', 'rejected', 3, 'rejected', 2),
    ('cutoff', None, 1, 'budget_exhausted', 1),
    ('invalid', None, 2, 'invalid', 1),
    ('rejected', None, 2, 'rejected', 1),
    ('empty_stop', None, 2, 'invalid', 1),
])
def test_semantic_review_transport_retains_frozen_inputs_and_shared_budget(
        experiment, monkeypatch, first, second, request_limit, outcome, expected_requests):
    from src.intelligent_recovery import RecoveryBudgetExceeded, RecoverySession
    from src.llm import llm_client

    credential = 'test-credential-for-review'
    private_reasoning = 'private provider reasoning for test'
    rejected = accepted_review()
    rejected['checks']['same_experiment'].update(passed=False, reason='different author experiment')
    messages = {'cutoff': '', 'empty_stop': '', 'accepted': json.dumps(accepted_review()),
                'invalid': 'invalid ' + credential, 'rejected': json.dumps(rejected)}
    responses = iter([first, second])
    requests = []

    def reply(request, timeout):
        kind = next(responses)
        requests.append(json.loads(request.data))
        assert kind is not None, 'unexpected transport attempt'
        choice = {'finish_reason': 'length' if kind in ('cutoff', 'invalid') else 'stop',
                  'message': {'content': messages[kind], 'reasoning_content': private_reasoning}}
        return io.BytesIO(json.dumps({'choices': [choice], 'usage': {
            'prompt_tokens': 30, 'completion_tokens': 10, 'total_tokens': 40}}).encode())

    monkeypatch.setattr(llm_client.urllib.request, 'urlopen', reply)
    client = llm_client.LLMClient(base_url='https://api.deepseek.com', model='deepseek-flash', api_key=credential)
    session = RecoverySession(client, budget={'max_model_requests': request_limit})
    plan = validate(experiment)
    original = deepcopy(plan)
    if outcome == 'accepted':
        result = planner.review_plan(session.wrap_llm(), plan, experiment['packet'])
        evidence = result['semantic_review']
        assert evidence['accepted'] and evidence['reviewed_plan_sha256'] == original['plan_sha256']
    else:
        error_type = RecoveryBudgetExceeded if outcome == 'budget_exhausted' else planner.PlanEvidenceError
        with pytest.raises(error_type) as error:
            planner.review_plan(session.wrap_llm(), plan, experiment['packet'])
        evidence = getattr(error.value, 'planning_evidence', {})
        if outcome == 'rejected':
            assert 'different author experiment' in str(error.value)
    assert plan == original
    assert len(requests) == client.get_call_count() == expected_requests
    usage = session.state['usage']['roles']['discovered_repository_plan_review']
    assert usage['model_requests'] == expected_requests and usage['total_tokens'] == expected_requests * 40
    if expected_requests == 2:
        assert requests[1] == {**requests[0], 'thinking': {'type': 'disabled'}}
        assert evidence['transport_retry'] == {'reason': 'provider_reasoning_only_length', 'requests': 2}
    else:
        assert 'transport_retry' not in evidence
    for value in (credential, private_reasoning):
        assert value not in json.dumps([evidence, session.state])


def test_original_downloader_import_uses_reviewed_pin_only_when_required(tmp_path):
    from src.agents.experiment_protocol import ExperimentProtocolAgent
    from src.audit.audit_logger import AuditLogger

    fixture = make_experiment(tmp_path)

    def selected_packet():
        packet = planner.build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
        packet['experiment_protocol'] = ExperimentProtocolAgent(
            PlannedLLM(fixture['proposal']), AuditLogger()).run(packet, fixture['workspace'])
        return packet

    packet = selected_packet()
    plain = planner.propose_plan(PlannedLLM(fixture['proposal']), packet, fixture['workspace'])
    assert 'gdown==5.2.0' not in plain['requirements']['compatibility']
    path = fixture['workspace'] / 'train.py'
    source = 'import gdown\n' + path.read_text('utf-8')
    path.write_text(source, 'utf-8')
    fixture['snapshot']['files']['train.py'] = hashlib.sha256(path.read_bytes()).hexdigest()
    next(item for item in fixture['proposal']['citations'] if item.get('path') == 'train.py')['quote'] = source
    packet = selected_packet()
    plan = planner.propose_plan(PlannedLLM(fixture['proposal']), packet, fixture['workspace'])
    assert 'gdown==5.2.0' in plan['requirements']['compatibility']
    assert any(item['package'] == 'gdown' and item['statement'] == 'import gdown'
               for item in plan['requirements']['import_evidence'])
    assert any(item.get('dependency_of') == 'gdown' and item['package'] == 'requests'
               for item in plan['requirements']['import_evidence'])


def test_protocol_evidence_reuses_reader_recovered_pages_without_reparsing(tmp_path, monkeypatch):
    import src.pdf_input as pdf_input
    fixture = make_experiment(tmp_path)
    original, title, annotations = pdf_input._extract_pypdf(fixture['pdf'].read_bytes())
    primary = [*original[:-1], original[-1] + '\nModel 73:25\x062:50']
    secondary = [*original[:-1], original[-1] + '\nModel 73.25±2.50']
    primary_parser = Mock(return_value=(primary, title, annotations))
    secondary_parser = Mock(return_value=(secondary, title, annotations))
    monkeypatch.setattr(pdf_input, '_extract_pypdf', primary_parser)
    monkeypatch.setattr(pdf_input, '_extract_pdfplumber', secondary_parser)
    # Isolate the pre-Markdown glyph-recovery contract. Canonical Markdown
    # sharing and its page hashes are exercised in test_pdf_markdown.py.
    monkeypatch.setattr(pdf_input, 'convert_pdf_pages', lambda _raw, pages: (tuple(pages), {}))
    packet = planner.build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    assert [p['text'] for p in packet['pdf']['pages']] == secondary
    assert all(p['sha256'] == hashlib.sha256(p['text'].encode()).hexdigest() for p in packet['pdf']['pages'])
    primary_parser.assert_called_once_with(fixture['pdf'].read_bytes())
    secondary_parser.assert_called_once_with(fixture['pdf'].read_bytes())
    refs = [ref for ref in planner._planning_view(packet)['evidence_excerpts'].values()
            if ref['source'] == 'pdf' and ref['page'] == len(secondary)]
    assert planner._has_value(73.25, refs)


@pytest.mark.parametrize("family", ["signals", "pairs"])
def test_two_unregistered_papers_keep_all_pages_and_independent_verifier(tmp_path, monkeypatch, family):
    monkeypatch.setattr(planner, "_validate_capture", lambda value, *_: deepcopy(value))
    monkeypatch.setattr(planner, "_capture_schema", lambda: "fixture capture schema")
    fixture = make_experiment(tmp_path, family)
    packet = planner.build_evidence_packet(fixture["pdf"], fixture["workspace"], fixture["snapshot"])
    assert [page["page"] for page in packet["pdf"]["pages"]] == [1, 2, 3]
    assert "100.0" in packet["pdf"]["pages"][-1]["text"]
    assert str(tmp_path) not in json.dumps(packet)
    assert packet["pdf"]["sha256"] == hashlib.sha256(fixture["pdf"].read_bytes()).hexdigest()
    llm = PlannedLLM(fixture["proposal"])
    result = planner.propose_plan(llm, packet, fixture["workspace"])
    assert [call[1]["task"] for call in llm.calls] == [
        "discovered_repository_plan", "discovered_repository_plan_review"]
    assert all(call[1]["temperature"] == 0 for call in llm.calls)
    assert planner._canonical(packet) in llm.calls[1][0]
    assert result["semantic_review"]["accepted"] is True
    assert result["semantic_review"]["reviewed_plan_sha256"] != result["plan_sha256"]
    frozen = deepcopy(result)
    expected = frozen.pop("plan_sha256")
    assert hashlib.sha256(planner._canonical(frozen).encode()).hexdigest() == expected
    assert result["requirements"]["author"] == ["torch==1.13.1"]
    assert result["requirements"]["runtime_required"] == ["torch==" + compatibility_pins()["torch"], "numpy==1.26.4"]
    assert result["datasets"][0]["files_sha256"] == {
        "dataset.json": fixture["snapshot"]["files"]["dataset.json"]}


@pytest.mark.parametrize("change,match", [
    (lambda p: p["citations"][1].update(quote="A fabricated reference value is 100.0"), "verbatim"),
    (lambda p: p["citations"][1].update(page=1), "verbatim"),
    (lambda p: p["citations"][1].update(page=4), "missing PDF page"),
    (lambda p: p["metrics"][0].update(reference=97.123), "exact PDF citation"),
    (lambda p: p["metrics"][0].update(tolerance_relative=0.5), "tolerance"),
    (lambda p: p["metrics"][0].update(unit="fraction"), "unit"),
    (lambda p: p.update(training_code="print(1)"), "Generated implementation"),
    (lambda p: p["repository"].update(revision="b" * 40), "another repository"),
    (lambda p: p["requirements"].update(author=["numpy==1.26.4"]), "Original dependencies"),
    (lambda p: p["requirements"].update(author=["torch==1.13"]), "Original dependencies"),
    (lambda p: p["requirements"].update(compatibility=["torch==1.0", "numpy==1.26.4"]), "version map"),
    (lambda p: p["requirements"].update(compatibility=["torch==" + compatibility_pins()["torch"]]), "torch and numpy"),
    (lambda p: p["requirements"]["compatibility"].append("scipy==1.14.1"), "lacks source/import"),
    (lambda p: p["steps"][0].update(argv=["python", "-c", "print(1)"]), "Generated code"),
    # Modules can be original author entrypoints, but this protocol route
    # still requires a cited script; inline -c above remains generated code.
    (lambda p: p["steps"][0].update(argv=["python", "-m", "train"]), "cited Python script"),
    (lambda p: p["steps"][0].update(argv=["bash", "train.py"]), "structured original Python argv"),
    (lambda p: p["steps"][0].update(env={"EPOCHS": "1"}), "environment"),
    (lambda p: p["steps"][0].update(required=False), "optionalize"),
    (lambda p: p["steps"][0].update(timeout_s=7201), "timeouts"),
    (lambda p: p["steps"][0]["argv"].extend(["--subset", "1"]), "shortened"),
    (lambda p: p["datasets"][0].update(paths=["*.json"]), "explicit"),
    (lambda p: p["datasets"][0].update(paths=["../dataset.json"]), "snapshot"),
    (lambda p: p["capture"].update(expected_test_samples=12345), "source-backed"),
])
def test_pretraining_deterministic_rejections(experiment, change, match):
    proposal = deepcopy(experiment["proposal"])
    change(proposal)
    with pytest.raises((planner.PlanEvidenceError, ValueError), match=match):
        validate(experiment, proposal)


def test_parameter_number_elsewhere_does_not_authorize_different_cli_value(experiment):
    proposal = deepcopy(experiment["proposal"])
    # 7 is in the seed documentation, but it is not the author's epoch count.
    proposal["steps"][0]["argv"][3] = "7"
    with pytest.raises(planner.PlanEvidenceError, match="CLI defaults"):
        validate(experiment, proposal)


@pytest.mark.parametrize("target", ["train.py", "dataset.json"])
def test_source_or_dataset_mutation_fails_closed(experiment, target):
    path = experiment["workspace"] / target
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(planner.PlanEvidenceError, match="changed"):
        validate(experiment)


def test_pdf_page_mutation_fails_even_if_quote_still_present(experiment):
    experiment["packet"]["pdf"]["pages"][2]["text"] += " edited"
    with pytest.raises(planner.PlanEvidenceError, match="PDF page evidence changed"):
        validate(experiment)


def test_derived_capture_diagnostics_receive_validated_command_and_citations(experiment, monkeypatch):
    proposal = deepcopy(experiment['proposal'])
    proposal['capture']['expected_test_samples'] = {'kind': 'stratified_remainder'}
    citations = planner._citations(proposal, experiment['packet'], experiment['workspace'])
    steps = planner._steps(proposal['steps'], citations, experiment['packet'], experiment['workspace'])
    capture_validator = Mock(return_value=deepcopy(proposal['capture']))
    monkeypatch.setattr(planner, '_validate_capture', capture_validator)
    primary = planner.PlanEvidenceError('Independent loader rejection')
    problems = planner._planning_diagnostics(proposal, experiment['packet'], experiment['workspace'], primary)
    assert problems == ['PlanEvidenceError: Independent loader rejection']
    capture_validator.assert_called_once_with(proposal['capture'], experiment['packet'], experiment['workspace'],
        selected_steps=steps, selected_citations=list(citations.values()))
    assert capture_validator.call_args.kwargs['selected_steps'] is not proposal['steps']
    assert capture_validator.call_args.kwargs['selected_steps'][0]['required'] is True


def test_derived_capture_diagnostics_never_use_invalid_author_command(experiment, monkeypatch):
    proposal = deepcopy(experiment['proposal'])
    proposal['capture']['expected_test_samples'] = {'kind': 'stratified_remainder'}
    proposal['steps'][0]['argv'] = ['python', '-c', 'print(1)']
    capture_validator = Mock()
    monkeypatch.setattr(planner, '_validate_capture', capture_validator)
    problems = planner._planning_diagnostics(proposal, experiment['packet'], experiment['workspace'],
                                             planner.PlanEvidenceError('Independent loader rejection'))
    assert any('Generated code' in problem for problem in problems)
    assert not any('validated author command' in problem for problem in problems)
    capture_validator.assert_not_called()


@pytest.mark.parametrize("failure", ["wrong_row", "train_split", "shortened_epochs", "wrong_flag_value"])
def test_independent_semantic_rejection_is_final_before_execution(experiment, failure):
    proposal = deepcopy(experiment["proposal"])
    if failure == "wrong_row":
        # 98.0 exists, but belongs to a different method and split.
        proposal["metrics"][0]["reference"] = 98.0
        gate = "same_experiment"
    elif failure == "train_split":
        proposal["capture"]["test_indices"] = None
        gate = "capture_uses_test_data"
    elif failure == "shortened_epochs":
        proposal["parameters"]["epochs"] = 7
        gate = "complete_author_protocol"
    else:
        proposal["parameters"]["seed"] = 40
        gate = "complete_author_protocol"
    # Lexically all these values occur in real source. Only a contextual
    # protocol review can establish the cross-source relationships.
    validate(experiment, proposal)
    review = accepted_review()
    review["accepted"] = False
    review["checks"][gate] = {"passed": False, "reason": failure, "citations": ["script", "paper_results"]}
    llm = PlannedLLM(proposal, review)
    with pytest.raises(planner.PlanEvidenceError, match="semantic review"):
        planner.propose_plan(llm, experiment["packet"], experiment["workspace"])
    assert len(llm.calls) == 2


@pytest.mark.parametrize("change", [
    lambda v: v.update(accepted="true"),
    lambda v: v["checks"].pop("same_experiment"),
    lambda v: v["checks"]["same_experiment"].update(passed=False),
    lambda v: v["checks"]["same_experiment"].update(reason=""),
    lambda v: v["checks"]["same_experiment"].update(citations=["script"]),
    lambda v: v["checks"]["same_experiment"].update(citations=["invented"]),
])
def test_incomplete_or_uncertain_semantic_review_cannot_accept(experiment, change):
    verdict = accepted_review()
    change(verdict)
    llm = PlannedLLM(experiment["proposal"], verdict)
    with pytest.raises(planner.PlanEvidenceError):
        planner.propose_plan(llm, experiment["packet"], experiment["workspace"])
    assert len(llm.calls) == 2


def test_dependency_uncertainty_can_defer_to_mandatory_runtime_checks(experiment):
    review = accepted_review()
    review['accepted'] = False
    review['checks']['dependency_compatibility'].update(passed=False, severity='warning',
        reason='Modern reviewed pins cover the imports; actual API compatibility needs runtime verification.')
    llm = PlannedLLM(experiment['proposal'], review)
    plan = planner.propose_plan(llm, experiment['packet'], experiment['workspace'])
    audit = plan['semantic_review']
    assert audit['accepted'] is True
    assert audit['checks']['dependency_compatibility']['passed'] is False
    assert audit['checks']['dependency_compatibility']['severity'] == 'warning'
    assert audit['deferred_checks'] == ['dependency_compatibility']
    assert audit['checks']['dependency_compatibility']['verification_stage'] == 'runtime_preparation_and_execution'
    assert audit['model_aggregate_verdict'] is False
    assert len(llm.calls) == 2


def test_review_can_cite_actual_original_excerpt_ids_instead_of_planner_aliases(experiment):
    excerpts = planner._planning_excerpts(experiment['packet'])
    review = accepted_review()
    pdf_id = next(key for key, ref in excerpts.items() if ref['source'] == 'pdf')
    repo_id = next(key for key, ref in excerpts.items() if ref['source'] == 'repository')
    review['checks']['same_experiment']['citations'] = [pdf_id, repo_id]
    review['checks']['model_selection_and_evaluation_weights']['citations'] = [repo_id]
    result = planner.propose_plan(PlannedLLM(experiment['proposal'], review), experiment['packet'], experiment['workspace'])
    assert result['semantic_review']['checks']['same_experiment']['citations'] == [pdf_id, repo_id]
    citations = {item['id']: item for item in result['citations']}
    assert citations[pdf_id]['quote'] == excerpts[pdf_id]['quote']
    assert citations[repo_id]['quote'] == excerpts[repo_id]['quote']
    assert citations[repo_id]['revision'] == experiment['packet']['repository']['revision']
    assert citations[pdf_id]['pdf_sha256'] == experiment['packet']['pdf']['sha256']


def test_original_review_ids_still_require_unchanged_pinned_sources(experiment):
    plan = validate(experiment)
    excerpts = planner._planning_excerpts(experiment['packet'])
    repo_id = next(key for key, ref in excerpts.items() if ref['source'] == 'repository')
    review = accepted_review()
    review['checks']['dependency_compatibility']['citations'] = [repo_id]
    path = experiment['workspace'] / excerpts[repo_id]['path']
    path.write_bytes(path.read_bytes() + b'\nchanged')
    with pytest.raises(planner.PlanEvidenceError, match='changed'):
        planner.review_plan(PlannedLLM(experiment['proposal'], review), plan, experiment['packet'], experiment['workspace'])


@pytest.mark.parametrize('gate', list(planner._SEMANTIC_GATES.keys()))
def test_known_incompatibility_or_experiment_failure_still_blocks(experiment, gate):
    review = accepted_review()
    review['checks'][gate].update(passed=False, severity='blocking',
                                  reason='Original evidence contradicts this selected experiment.')
    with pytest.raises(planner.PlanEvidenceError, match='semantic review'):
        planner.propose_plan(PlannedLLM(experiment['proposal'], review), experiment['packet'], experiment['workspace'])


@pytest.mark.parametrize('gate', [gate for gate in planner._SEMANTIC_GATES if gate != 'dependency_compatibility'])
def test_protocol_failure_cannot_be_downgraded_to_warning(experiment, gate):
    review = accepted_review()
    review['checks'][gate].update(passed=False, severity='warning',
                                  reason='Original evidence contradicts this selected experiment.')
    with pytest.raises(planner.PlanEvidenceError, match='semantic review'):
        planner.propose_plan(PlannedLLM(experiment['proposal'], review), experiment['packet'], experiment['workspace'])


@pytest.mark.parametrize('change', [
    lambda c: c.update(citations=['invented']),
    lambda c: c.update(citations=['paper_results']),
    lambda c: c.update(reason=''),
    lambda c: c.update(severity=['warning']),
    lambda c: c.update(passed='false'),
])
def test_deferred_dependency_warning_still_requires_typed_source_evidence(experiment, change):
    review = accepted_review()
    check = review['checks']['dependency_compatibility']
    check.update(passed=False, severity='warning')
    change(check)
    with pytest.raises(planner.PlanEvidenceError):
        planner.propose_plan(PlannedLLM(experiment['proposal'], review), experiment['packet'], experiment['workspace'])


def test_quote_repairs_are_bounded_and_review_happens_only_after_validation(experiment):
    invalid = deepcopy(experiment["proposal"])
    invalid["citations"][1]["quote"] = "This quote was hallucinated."
    llm = PlannedLLM(experiment["proposal"], prefixes=[invalid])
    result = planner.propose_plan(llm, experiment["packet"], experiment["workspace"])
    assert len(llm.calls) == 3 and result["semantic_review"]["accepted"]
    assert "not verbatim" in llm.calls[1][0]
    invalid_llm = PlannedLLM(invalid)
    with pytest.raises(planner.PlanEvidenceError, match="No validated"):
        planner.propose_plan(invalid_llm, experiment["packet"], experiment["workspace"])
    assert len(invalid_llm.calls) == 2
    assert all(call[1]["task"] == "discovered_repository_plan" for call in invalid_llm.calls)


def test_quote_whitespace_is_reconciled_to_exact_original_without_editing_proposal(experiment):
    proposal = deepcopy(experiment["proposal"])
    citation = proposal["citations"][1]
    original = citation["quote"]
    citation["quote"] = "\n\t".join(original.split())
    accepted = validate(experiment, proposal)
    evidence = next(item for item in accepted["citations"] if item["id"] == citation["id"])
    canonical = experiment['packet']['pdf']['pages'][citation['page'] - 1]['text']
    assert evidence['quote'] == canonical.strip()
    assert evidence['quote'].split() == original.split()
    assert evidence["proposed_quote"] == citation["quote"]
    assert citation["quote"] != original
    assert planner._citations({'citations': accepted['citations']},
                              experiment['packet'], experiment['workspace']) == {
        item['id']: item for item in accepted['citations']}


def test_preserved_citation_proposal_cannot_change_source_content(experiment):
    proposal = deepcopy(experiment['proposal'])
    proposal['citations'][1]['proposed_quote'] = 'Fabricated value 123.456'
    with pytest.raises(planner.PlanEvidenceError, match='Preserved citation proposal'):
        validate(experiment, proposal)


def test_quote_whitespace_reconciliation_cannot_change_reference_number(experiment):
    proposal = deepcopy(experiment["proposal"])
    proposal["citations"][1]["quote"] = "\n".join(
        proposal["citations"][1]["quote"].replace("100.0", "100.1").split())
    with pytest.raises(planner.PlanEvidenceError, match="not verbatim"):
        validate(experiment, proposal)


def test_quote_feedback_identifies_all_invalid_citations_in_one_attempt(experiment):
    proposal = deepcopy(experiment["proposal"])
    invalid = proposal["citations"][:2]
    for item in invalid:
        item["quote"] = "Fabricated quote with different numbers 123.456."
    with pytest.raises(planner.PlanEvidenceError, match="not verbatim") as failure:
        validate(experiment, proposal)
    assert all(item["id"] in str(failure.value) for item in invalid)


def test_source_request_is_bounded_and_added_before_evidence_is_frozen(experiment):
    packet = experiment["packet"]
    del packet["repository"]["files"]["train.py"]
    llm = PlannedLLM(experiment["proposal"], prefixes=[{"request_files": ["train.py"]}])
    accepted = planner.propose_plan(llm, packet, experiment["workspace"])
    assert "train.py" in packet["repository"]["files"]
    assert accepted["evidence_sha256"] == hashlib.sha256(planner._canonical(packet).encode()).hexdigest()
    assert len(llm.calls) == 3
    excessive = PlannedLLM(experiment["proposal"], prefixes=[{"request_files": ["train.py"]}] * 4)
    with pytest.raises(planner.PlanEvidenceError, match="discovery rounds are exhausted"):
        planner.propose_plan(excessive, packet, experiment["workspace"])
    assert len(excessive.calls) == 4


def test_unidentified_external_dataset_is_not_downloaded(experiment):
    proposal = deepcopy(experiment["proposal"])
    proposal["datasets"] = [{"kind": "https", "url": "https://example.com/dataset.bin",
                             "target": "download.bin", "sha256": "a" * 64, "bytes": 100,
                             "citations": ["readme"]}]
    with pytest.raises(planner.PlanEvidenceError, match="cited canonical HTTPS"):
        validate(experiment, proposal)


def test_binary_text_suffix_is_skipped_without_hiding_real_source_mutation(experiment):
    fixture = experiment
    binary = b"\xff\x00pickle-like data"
    (fixture["workspace"] / "data.txt").write_bytes(binary)
    fixture["snapshot"]["files"]["data.txt"] = hashlib.sha256(binary).hexdigest()
    packet = planner.build_evidence_packet(fixture["pdf"], fixture["workspace"], fixture["snapshot"])
    assert not packet["file_inventory"]["data.txt"]["text_available"]
    assert "data.txt" not in packet["repository"]["files"]
    (fixture["workspace"] / "train.py").write_text("changed", encoding="utf-8")
    with pytest.raises(planner.PlanEvidenceError, match="changed after snapshot"):
        planner.build_evidence_packet(fixture["pdf"], fixture["workspace"], fixture["snapshot"])


def test_dependency_markdown_formatting_restores_original_without_changing_versions(experiment):
    fixture = experiment
    path = fixture['workspace'] / 'requirements.txt'
    path.write_text('- `torch==1.13.1`\n', encoding='utf-8')
    fixture['snapshot']['files']['requirements.txt'] = hashlib.sha256(path.read_bytes()).hexdigest()
    fixture['packet'] = planner.build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    proposal = deepcopy(fixture['proposal'])
    next(item for item in proposal['citations'] if item['id'] == 'requirements')['quote'] = path.read_text('utf-8')
    accepted = validate(fixture, proposal)
    assert accepted['requirements']['author'] == ['- `torch==1.13.1`']
    proposal['requirements']['author'] = ['torch==1.13']
    with pytest.raises(planner.PlanEvidenceError, match='Original dependencies'):
        validate(fixture, proposal)


def test_one_repair_receives_independent_dependency_and_capture_errors(experiment):
    invalid = deepcopy(experiment['proposal'])
    invalid['parameters']['epochs'] = 123456
    invalid['requirements']['compatibility'].extend(['scipy==1.14.1', 'tqdm==4.67.1'])
    invalid['capture'] = {'single_run': invalid['capture']}
    llm = PlannedLLM(experiment['proposal'], prefixes=[invalid])
    assert planner.propose_plan(llm, experiment['packet'], experiment['workspace'])['semantic_review']['accepted']
    repair = llm.calls[1][0]
    assert 'Parameter value is unsupported' in repair
    assert 'scipy, tqdm' in repair


@pytest.mark.parametrize('checks_pass', [False, True])
def test_aggregate_is_derived_from_all_verified_checks_without_tuning(experiment, checks_pass):
    from unittest.mock import Mock
    inconsistent = accepted_review()
    inconsistent['accepted'] = False
    if not checks_pass:
        inconsistent['accepted'] = True
        inconsistent['checks']['same_experiment'].update(passed=False, reason='Paper method is a different variant.')
    llm = Mock()
    llm.chat.return_value = json.dumps(inconsistent)
    candidate = validate(experiment)
    if checks_pass:
        result = planner.review_plan(llm, candidate, experiment['packet'])
        assert result['semantic_review']['aggregate_verdict_consistent'] is False
        assert result['semantic_review']['model_aggregate_verdict'] is False
    else:
        with pytest.raises(planner.PlanEvidenceError, match='different variant'):
            planner.review_plan(llm, candidate, experiment['packet'])
    assert llm.chat.call_count == 1
    assert llm.chat.call_args.kwargs['task'] == 'discovered_repository_plan_review'
    assert planner._canonical(candidate) in llm.chat.call_args.args[0]
