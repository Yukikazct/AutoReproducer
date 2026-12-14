"""User experiment selection is optional and cannot replace source evidence."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from src.experiment_request import bind_experiment_request, normalize_experiment_request
from src.agents.experiment_protocol import validate_experiment_protocol
from src.discovered_repository_plan import PlanEvidenceError
from test_experiment_protocol import protocol_fixture
from test_verify_browser_pdf_holdout import Page
from scripts import verify_browser_pdf_holdout as browser


def test_selection_normalizes_empty_names_and_preserves_original_spelling():
    assert normalize_experiment_request() == {}
    assert normalize_experiment_request({'method': '  ', 'dataset': ' Grid '}) == {'dataset': 'Grid'}
    assert bind_experiment_request({'method': {'name': 'GCN*'}, 'dataset': {'name': 'Cora'}},
        {'method': 'gcn', 'dataset': 'cora'}) == {'method': 'gcn', 'dataset': 'cora'}


@pytest.mark.parametrize('value', [[], '', {'epochs': 5}, {'dataset': 4},
    {'dataset': 'a' * 129}, {'method': 'GCN\nother'}, {'dataset': 'Cora\x00'}])
def test_selection_rejects_malformed_requests(value):
    with pytest.raises(ValueError):
        normalize_experiment_request(value)


@pytest.mark.parametrize('kind', ['method', 'dataset'])
def test_protocol_cannot_switch_requested_experiment(tmp_path, kind):
    fixture, packet, raw, _ = protocol_fixture(tmp_path)
    packet['experiment_request'] = {kind: raw[kind]['name']}
    assert validate_experiment_protocol(raw, packet, fixture['workspace'])
    packet['experiment_request'][kind] = 'Another experiment'
    with pytest.raises(PlanEvidenceError, match='differs from the user request'):
        validate_experiment_protocol(raw, packet, fixture['workspace'])


def test_browser_sets_target_and_detects_changed_backend_selection():
    page = Page()
    requested = browser.configure_experiment_request(page,
        SimpleNamespace(experiment_method='Fixture', experiment_dataset='Grid'))
    assert requested == {'method': 'Fixture', 'dataset': 'Grid'}
    assert page.fields['实验数据集（可选）'].presses == ['Enter']
    result = {'data': {'experiment_request': requested,
        'grounded_repository_plan': {'experiment_protocol': {
            'method': {'name': 'Fixture'}, 'dataset': {'name': 'Grid'}}}}}
    browser.verify_experiment_request(result, requested, True)
    altered = deepcopy(result)
    altered['data']['grounded_repository_plan']['experiment_protocol']['dataset']['name'] = 'Other'
    with pytest.raises(ValueError, match='differs from the user request'):
        browser.verify_experiment_request(altered, requested, True)
    altered['data']['experiment_request'] = {}
    with pytest.raises(AssertionError, match='backend received'):
        browser.verify_experiment_request(altered, requested, False)
    assert browser.configure_experiment_request(page, SimpleNamespace()) == {}
    assert page.fields['实验数据集（可选）'].value == ''


def test_browser_submits_table_and_method_separately():
    page = Page()
    requested = browser.configure_experiment_request(page, SimpleNamespace(
        experiment_method='Table 1 GPR-LS', experiment_dataset='Cora'))
    assert requested == {'method': 'GPR-LS', 'dataset': 'Cora', 'table': '1'}
    assert page.fields['论文表号（可选）'].value == '1'
    assert page.fields['实验方法 / 模型（可选）'].value == 'GPR-LS'
    assert normalize_experiment_request({'method': '表 1： GPR-LS', 'table': 'Table 1'}) == {
        'table': '1', 'method': 'GPR-LS'}
    with pytest.raises(ValueError, match='different tables'):
        normalize_experiment_request({'method': 'Table 1 GPR-LS', 'table': '2'})


@pytest.mark.parametrize('case', ['verified', 'wrong_number', 'wrong_value', 'wrong_method', 'variant',
    'wrong_dataset', 'wrong_citation', 'wrong_context', 'mixed_context', 'duplicate_caption', 'duplicate_row'])
def test_protocol_binds_original_numbered_table_cell(tmp_path, case):
    fixture, packet, raw, _ = protocol_fixture(tmp_path)
    page = packet['pdf']['pages'][-1]
    block = ('\nTable 1: Accuracy (%) on held-out nodes.\nMethod | Fixture Grid | Other\n'
             'Fixture Linear | 100 | 71\n')
    if case == 'duplicate_row':
        block += 'Fixture Linear | 82 | 75\n'
    page['text'] += block + 'Table 2: Accuracy (%) under another split.\nMethod | Fixture Grid | Other\nFixture Linear | 82 | 75\n'
    if case == 'duplicate_caption':
        page['text'] += block
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    packet['experiment_request'] = {'method': 'Table 1 Fixture Linear', 'dataset': 'Fixture Grid'}
    metric = raw['metrics'][0]
    metric['table_context'] = 'Table 1. Fixture Linear row, Fixture Grid column.'
    if case == 'wrong_number':
        packet['experiment_request']['method'] = 'Table 2 Fixture Linear'
        metric['table_context'] = 'Table 2. Fixture Linear row, Fixture Grid column.'
    elif case == 'wrong_value':
        metric['reference'] = 71
    elif case in ('wrong_method', 'variant'):
        packet['experiment_request']['method'] += '+' if case == 'variant' else ' model'
    elif case == 'wrong_dataset':
        packet['experiment_request']['dataset'] = 'Other'
    elif case == 'wrong_citation':
        # The cited page still contains the number, but contains no selected table row.
        other = packet['pdf']['pages'][0]
        other['text'] += ' The separate baseline scored 100.'
        other['sha256'] = hashlib.sha256(other['text'].encode()).hexdigest()
        metric['citations'] = ['pdf_p1_0']
    elif case in ('wrong_context', 'mixed_context'):
        metric['table_context'] = 'Table 2' if case == 'wrong_context' else 'Table 1 and Table 2'
    if case != 'verified':
        with pytest.raises(PlanEvidenceError):
            validate_experiment_protocol(raw, packet, fixture['workspace'])
        return
    protocol = validate_experiment_protocol(raw, packet, fixture['workspace'])
    proof = protocol['requested_table_evidence']
    assert (proof['table'], proof['page'], proof['method'], proof['dataset']) == ('1', 3, 'Fixture Linear', 'Fixture Grid')
    assert proof['cells'][0]['column_index'] == 0 and proof['cells'][0]['reference'] == 100
    result = {'data': {'experiment_request': normalize_experiment_request(packet['experiment_request']),
                       'run_dir': str(tmp_path), 'grounded_repository_plan': {'experiment_protocol': protocol}}}
    (tmp_path / 'source_packet.json').write_text(json.dumps(packet), encoding='utf-8')
    browser.verify_experiment_request(result, result['data']['experiment_request'], True)
    proof['table'] = '2'
    with pytest.raises(AssertionError, match='Saved table selection'):
        browser.verify_experiment_request(result, result['data']['experiment_request'], True)
