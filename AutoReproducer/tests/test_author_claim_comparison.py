"""Comparisons are evidence bound and never replace code completion checks."""
from copy import deepcopy
import hashlib
import io
import json
from unittest.mock import Mock

import pytest

from discovered_fixtures import make_experiment
from src.author_claim_comparison import _selected_paper_metric, collect_author_metrics, compare_author_claims, validate_comparisons
from src.discovered_repository_plan import build_evidence_packet
from src.agents.report_generator import ReportGeneratorAgent
from src.runtime_metrics import parse_runtime_metrics


def actual_execution(value=1.0):
    return {'success': True, 'steps': [{'id': 'train', 'success': True, 'exit_code': 0,
        'stdout': f'Validation Accuracy: 0.88 Test Accuracy: {value}', 'stderr': ''}]}


@pytest.fixture
def sources(tmp_path):
    fixture = make_experiment(tmp_path)
    packet = build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    records, _ = collect_author_metrics(actual_execution())
    test = next(record for record in records if record['split'] == 'test')
    reference = {'name': 'accuracy', 'value': 100.0, 'unit': 'percent', 'method': 'Signal Linear',
        'dataset': 'SignGrid', 'split': 'test', 'aggregation': 'single', 'runs': 1,
        'value_quote': 'Signal Linear SignGrid test 100.0', 'citations': ['paper_results']}
    actual = {'unit': 'fraction', 'method': 'Signal Linear', 'dataset': 'SignGrid', 'split': 'test',
        'aggregation': 'single', 'runs': 1, 'citations': ['readme', 'script']}
    payload = {'citations': deepcopy(fixture['proposal']['citations']), 'comparisons': [
        {'actual_id': test['id'], 'reference': reference, 'actual_context': actual, 'direction': 'higher',
         'settings': {'status': 'matched', 'reason': 'The fixed complete test split and full command agree.',
                      'citations': ['paper_results', 'readme', 'script']}}]}
    return fixture, packet, records, payload


def test_separate_validation_and_test_on_one_line_and_keep_metric_source():
    records, errors = parse_runtime_metrics('Validation Accuracy: 0.88 Test Accuracy: 0.81', preserve_contexts=True)
    assert not errors
    assert [(r['split'], r['value']) for r in records] == [('validation', 0.88), ('test', 0.81)]
    assert all(r['source'] == 'stdout:1' for r in records)
    records, _ = parse_runtime_metrics('Train Accuracy: 0.9 Test Accuracy: 0.7')
    assert records[0]['split'] == 'test' and records[0]['value'] == 0.7


def test_qualified_metric_labels_are_parsed_for_author_output():
    records, _ = parse_runtime_metrics('val_acc: 0.88\ntest_acc: 0.81', preserve_contexts=True)
    assert [(r['name'], r['split']) for r in records] == [('accuracy', 'validation'), ('accuracy', 'test')]


def test_multiple_paper_numbers_on_one_line_cannot_be_used_as_measurements():
    records, errors = parse_runtime_metrics('Paper accuracy:0.99 f1:0.90\nTest accuracy:0.81', preserve_contexts=True)
    assert not errors
    assert [(r['name'], r['value']) for r in records] == [('accuracy', 0.81)]


def test_fraction_conversion_and_percent_point_difference(sources):
    fixture, packet, records, payload = sources
    next(r for r in records if r['split'] == 'test')['value'] = 0.94
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    row = rows[0]
    assert row['status'] == 'comparable'
    assert row['difference'] == pytest.approx(-6.0)
    assert row['relative_difference'] == pytest.approx(-0.06)
    assert row['difference_unit'] == 'percentage_points'
    assert row['meets_reference'] is False and row['within_tolerance'] is False


def test_method_label_in_name_is_repaired_only_with_cited_metric_header(sources):
    fixture, packet, records, payload = sources
    payload['comparisons'][0]['reference']['name'] = 'Signal Linear'
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['name'] == 'accuracy'
    assert rows[0]['reference']['proposed_metric_name'] == 'Signal Linear'
    payload['comparisons'][0]['reference']['name'] = 'mse'
    with pytest.raises(ValueError, match='Reference name must'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_single_run_and_paper_mean_show_difference_without_claiming_acceptance(sources):
    fixture, packet, records, payload = sources
    payload['comparisons'][0]['reference'].update(aggregation='mean', runs=40)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['status'] == 'reference_only'
    assert rows[0]['difference'] == 0
    assert rows[0]['meets_reference'] is None
    assert any('统计方式' in item for item in rows[0]['limitations'])


@pytest.mark.parametrize('change', [
    lambda row: row['actual_context'].update(dataset=''),
    lambda row: row['actual_context'].update(method=''),
])
def test_incompatible_or_unconfirmed_context_is_visible_without_numeric_verdict(sources, change):
    fixture, packet, records, payload = sources
    change(payload['comparisons'][0])
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['status'] == 'not_comparable' and rows[0]['difference'] is None


def test_settings_differences_show_numeric_gap_without_acceptance(sources):
    fixture, packet, records, payload = sources
    payload['comparisons'][0]['settings']['status'] = 'different'
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['status'] == 'reference_only' and rows[0]['difference'] == 0
    assert rows[0]['meets_reference'] is None


def test_validation_metric_cannot_stand_in_for_paper_test(sources):
    fixture, packet, records, payload = sources
    row = payload['comparisons'][0]
    row['actual_id'] = records[0]['id']
    row['actual_context']['split'] = 'validation'
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['status'] == 'not_comparable' and rows[0]['difference'] is None


@pytest.mark.parametrize('change', [
    lambda row: row['reference'].update(value=91.3),
    lambda row: row['reference'].update(value=98.0, value_quote='Baseline SignGrid train 98.0'),
    lambda row: row.update(actual_id='invented'),
    lambda row: row['actual_context'].update(split='validation'),
])
def test_invented_values_baseline_rows_and_relabelled_output_are_rejected(sources, change):
    fixture, packet, records, payload = sources
    change(payload['comparisons'][0])
    with pytest.raises(ValueError):
        validate_comparisons(payload, packet, fixture['workspace'], records)


@pytest.mark.parametrize('old,new', [
    ('SignGrid', 'SignGridExtended'), ('SignGrid', 'OtherSignGrid'),
    ('Signal Linear', 'Signal Linear+'), ('Signal Linear', 'Signal Linear-Variant'),
])
def test_a_label_substring_is_not_original_evidence_for_another_dataset_or_method(sources, old, new):
    fixture, packet, records, payload = sources
    text = packet['repository']['files']['README.md']['text'].replace(old, new)
    raw = text.encode('utf-8')
    checksum = hashlib.sha256(raw).hexdigest()
    (fixture['workspace'] / 'README.md').write_bytes(raw)
    packet['repository']['files']['README.md'].update(text=text, sha256=checksum, bytes=len(raw))
    packet['file_inventory']['README.md'].update(sha256=checksum, bytes=len(raw))
    next(ref for ref in payload['citations'] if ref['id'] == 'readme')['quote'] = text
    with pytest.raises(ValueError, match='must occur in its cited original evidence'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_explicit_output_unit_cannot_be_rewritten(sources):
    fixture, packet, records, payload = sources
    next(r for r in records if r['split'] == 'test')['unit'] = 'percent'
    with pytest.raises(ValueError, match='explicit output unit'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_api_failure_keeps_actual_measurements_and_successful_execution(sources):
    fixture, packet, _, _ = sources
    execution = actual_execution()
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = RuntimeError('API unavailable')
    comparison = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    assert comparison['status'] == 'unavailable'
    assert len(comparison['metric_records']) == 2
    assert execution['success'] is True


def test_comparison_persists_and_sends_actual_static_defaults_without_using_launcher(sources, tmp_path):
    from test_frozen_cli_inputs import case
    _, original_packet, _, _ = sources
    workspace = tmp_path / 'cli'
    packet, plan = case(workspace)
    packet['pdf'] = deepcopy(original_packet['pdf'])
    before = deepcopy((packet, plan))
    execution = actual_execution()
    llm = Mock(mock_mode=False, api_key='')
    llm.chat.return_value = json.dumps({'comparisons': [], 'reason': 'No corresponding paper claim'})

    comparison = compare_author_claims(llm, packet, plan, workspace, execution)

    context = comparison['frozen_cli_inputs']
    assert context['status'] == 'observed'
    assert context['steps'][0]['values']['lr']['value'] == 0.156
    assert context['steps'][0]['values']['weight_decay']['value'] == 3.544e-5
    prompt = llm.chat.call_args.args[0]
    sent = prompt.split('Frozen CLI inputs (static, not runtime-effective verification):\n', 1)[1].split('\nObserved metrics:', 1)[0]
    assert json.loads(sent) == context
    assert 'Never replace these inputs with values from an unexecuted launcher' in prompt
    assert 'reference.name must retain the metric reported by the selected paper table' in prompt
    assert 'keep both metric names and values' in prompt
    assert 'reference.name must exactly copy' not in prompt
    assert '0.627' in prompt  # The original documented command remains evidence, with its own role.
    assert (packet, plan) == before
    assert execution['success'] is True


def test_reference_absence_preserves_real_metrics(sources):
    fixture, packet, _, _ = sources
    llm = Mock(mock_mode=False)
    llm.chat.return_value = json.dumps({'comparisons': [], 'reason': 'No corresponding paper claim'})
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'unavailable' and result['metric_records'][-1]['value'] == 1.0


def test_report_exposes_gap_scope_and_sources_without_reproduction_success(sources):
    fixture, packet, records, payload = sources
    rows, citations = validate_comparisons(payload, packet, fixture['workspace'], records)
    report = ReportGeneratorAgent(logger=Mock())._build_report({'execution': {'mode': 'repository'},
        'validation': {'status': 'author_code_completed', 'is_reproduced': None,
            'author_claim_comparison': {'comparisons': rows, 'citations': citations,
                'relative_tolerance': 0.05, 'reason': 'Observed author output only.'}}})
    assert '作者输出与论文宣称对比' in report and '个百分点' in report
    assert 'PDF 第 3 页' in report and '尚未独立复算' in report
    assert '整篇论文数值复现通过' not in report


@pytest.mark.parametrize('field,wrong', [('aggregation', 'single'), ('runs', 1), ('std', 0.03), ('runs', True)])
def test_llm_cannot_rewrite_observed_summary_statistics(sources, field, wrong):
    fixture, packet, records, payload = sources
    record = next(row for row in records if row['split'] == 'test')
    record.update(aggregation='mean', runs=10, std=0.01)
    payload['comparisons'][0]['actual_context'].update(aggregation='mean', runs=10, std=0.01)
    payload['comparisons'][0]['actual_context'][field] = wrong
    with pytest.raises(ValueError, match='observed|Invalid actual'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_program_summary_fills_unknown_fields_and_report_keeps_std(sources):
    fixture, packet, records, payload = sources
    record = next(row for row in records if row['split'] == 'test')
    record.update(aggregation='mean', runs=10, std=0.01)
    payload['comparisons'][0]['actual_context'].update(aggregation='unknown', runs=None)
    rows, citations = validate_comparisons(payload, packet, fixture['workspace'], records)
    actual = rows[0]['actual']
    assert actual['runs'] == 10 and actual['aggregation'] == 'mean' and actual['std'] == 0.01
    assert rows[0]['status'] == 'reference_only'
    report = ReportGeneratorAgent(logger=Mock())._build_report({'execution': {'mode': 'repository'},
        'validation': {'status': 'author_code_completed', 'is_reproduced': None,
            'author_claim_comparison': {'comparisons': rows, 'citations': citations}}})
    assert '± 0.01' in report and '10 次' in report and '仅供参考' in report


def _confidence_record(records):
    record = next(row for row in records if row['split'] == 'test')
    record.update(reported_uncertainty=0.015536, uncertainty_kind='bootstrap_confidence_interval',
                  confidence_level=95, uncertainty_source={'path': 'train.py',
                  'source_sha256': 'a' * 64, 'definition_line': 5, 'print_line': 6})
    return record


def test_observed_confidence_half_width_survives_comparison_and_report(sources):
    fixture, packet, records, payload = sources
    original = _confidence_record(records)
    rows, citations = validate_comparisons(payload, packet, fixture['workspace'], records)
    actual = rows[0]['actual']
    assert actual['reported_uncertainty'] == original['reported_uncertainty']
    assert actual['uncertainty_kind'] == 'bootstrap_confidence_interval'
    assert actual['confidence_level'] == 95
    assert actual['uncertainty_source'] == original['uncertainty_source']
    assert actual.get('std') is None
    report = ReportGeneratorAgent(logger=Mock())._build_report({'execution': {'mode': 'repository'},
        'validation': {'status': 'author_code_completed', 'is_reproduced': None,
            'author_claim_comparison': {'comparisons': rows, 'citations': citations}}})
    assert '± 0.015536' in report and '95% bootstrap 置信区间半宽' in report


@pytest.mark.parametrize('field,value', [('reported_uncertainty', 0.1),
    ('uncertainty_kind', 'standard_deviation'), ('confidence_level', 99),
    ('uncertainty_source', {'path': 'invented.py'})])
def test_model_cannot_change_observed_uncertainty_context(sources, field, value):
    fixture, packet, records, payload = sources
    _confidence_record(records)
    payload['comparisons'][0]['actual_context'][field] = value
    with pytest.raises(ValueError, match='observed'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_model_cannot_invent_unobserved_confidence_context(sources):
    fixture, packet, records, payload = sources
    payload['comparisons'][0]['actual_context'].update(reported_uncertainty=0.1,
        uncertainty_kind='bootstrap_confidence_interval', confidence_level=95)
    with pytest.raises(ValueError, match='unobserved'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_unpaired_actual_evidence_table_keeps_confidence_half_width(sources):
    _, _, records, _ = sources
    _confidence_record(records)
    report = ReportGeneratorAgent(logger=Mock())._build_report({'execution': {'mode': 'repository'},
        'validation': {'status': 'author_code_completed', 'is_reproduced': None, 'metric_records': records,
            'author_claim_comparison': {'status': 'unavailable', 'metric_records': records}}})
    assert '± 0.015536' in report and '95% bootstrap 置信区间半宽' in report


def _two_step_proposal(payload):
    execution = actual_execution()
    execution['steps'].append({'id': 'another', 'success': True, 'exit_code': 0,
                               'stdout': 'Test accuracy: 0.9', 'stderr': ''})
    records, _ = collect_author_metrics(execution)
    second = deepcopy(payload['comparisons'][0])
    second['actual_id'] = next(row['id'] for row in records if row['step_id'] == 'another')
    return execution, second


def test_bad_row_does_not_discard_valid_row_and_correction_merges_results(sources):
    fixture, packet, _, payload = sources
    execution, second = _two_step_proposal(payload)
    first = deepcopy(payload)
    broken = deepcopy(second); broken['reference']['value'] = 91.3
    first['comparisons'].append(broken)
    corrected = deepcopy(payload); corrected['comparisons'] = [second]
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(first), json.dumps(corrected)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    assert llm.chat.call_count == 2 and len(result['comparisons']) == 2
    assert result['status'] == 'compared' and not result['validation_errors']
    assert [row['actual']['value'] for row in result['comparisons']] == [1.0, 0.9]
    assert result['extraction_attempts'][0]['validation_errors']
    assert first['comparisons'][1]['reference']['value'] == 91.3


@pytest.mark.parametrize('response', ['empty', 'api_failure', 'bad_citation', 'bad_identifier'])
def test_unresolved_row_is_reported_while_valid_rows_survive(sources, response):
    fixture, packet, _, payload = sources
    execution, second = _two_step_proposal(payload)
    first = deepcopy(payload)
    second['reference']['value'] = 91.3
    if response == 'bad_citation':
        second['reference']['citations'] = ['does_not_exist']
    if response == 'bad_identifier':
        second['actual_id'] = ['not', 'a', 'string']
    first['comparisons'].insert(0, second)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(first), RuntimeError('API unavailable') if response == 'api_failure'
                           else json.dumps({'comparisons': []})]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    assert llm.chat.call_count == 2
    assert result['status'] == 'partial' and len(result['comparisons']) == 1
    assert result['comparisons'][0]['actual']['value'] == 1.0 and result['validation_errors']
    if response == 'api_failure':
        assert 'API unavailable' in result['diagnostic']
    report = ReportGeneratorAgent(logger=Mock())._build_report({'execution': {'mode': 'repository'},
        'validation': {'status': 'author_code_completed', 'author_claim_comparison': result}})
    assert '未完成的配对' in report and '作者输出与论文宣称对比' in report


def _flat_table(sources, annotation=None):
    import hashlib
    fixture, packet, records, payload = sources
    packet = deepcopy(packet)
    paper = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    header = 'Method SignGrid OtherGrid'
    method = 'Signal Linear' + (f' ({annotation})' if annotation else '')
    row = method + ' test 100.0 98.0'
    text = 'Test accuracy (%)\n' + header + '\n' + row + '\nWe report a single run.'
    page = next(page for page in packet['pdf']['pages'] if page['page'] == paper['page'])
    page['text'] += '\n' + text; page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    paper['quote'] = text
    reference = payload['comparisons'][0]['reference']
    reference.update(value_quote=row, column_quote=header, method=method)
    return fixture, packet, records, payload


def test_flat_table_value_must_belong_to_the_correct_dataset_column(sources):
    fixture, packet, records, payload = _flat_table(sources)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['column_verified'] is True
    payload['comparisons'][0]['reference']['value'] = 98.0
    with pytest.raises(ValueError, match='dataset column'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


@pytest.mark.parametrize('previous_table,caption,matching_caption', [
    pytest.param('', 'Table 2: Training time in seconds to reach a target accuracy.', True,
                 id='accuracy-is-a-target'),
    pytest.param('Table 1: Average accuracy across splits.\nDataset Accuracy\nOld 100\n',
                 'Table 2: Training time in seconds.', False, id='accuracy-belongs-to-previous-table'),
])
def test_positioned_cell_without_reported_metric_keeps_values_without_difference(
        sources, previous_table, caption, matching_caption):
    fixture, packet, records, payload = sources
    header = 'Method SignGrid Other Grid'
    row = 'Signal Linear 81.5 79.4'
    citation = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    page = next(p for p in packet['pdf']['pages'] if p['page'] == citation['page'])
    page['text'] = previous_table + '\n'.join([header, row, caption])
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    citation['quote'] = page['text']
    proposal = payload['comparisons'][0]['reference']
    proposal.update(value=81.5, value_quote=row, column_quote=header, runs=None, aggregation='unknown')
    physical_caption = caption if matching_caption else caption.removesuffix('.')
    layout = previous_table + '\n'.join([physical_caption, 'Method           SignGrid       OtherGrid',
                                         'Signal Linear    81.5           79.4'])

    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records,
                                   allow_reference_only=True, layout_reader=lambda _: layout)
    compared, = rows
    paper = compared['reference']
    assert paper['column_verified'] is True
    located = paper['column_evidence']
    assert located['cell_quote'] == '81.5'
    assert located['positioned_table'].get('caption_quote') == (caption if matching_caption else None)
    assert paper['metric_evidence']['status'] == 'unknown'
    assert paper['value'] == 81.5 and compared['actual']['value'] == 1.0
    assert compared['status'] == 'reference_only'
    assert compared['difference'] is None and compared['relative_difference'] is None


@pytest.mark.parametrize('target', ['1', '2', 'different_method'])
def test_ordinary_comparison_keeps_the_requested_table_selection(sources, target):
    fixture, packet, records, payload = _flat_table(sources)
    ref = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    page = next(page for page in packet['pdf']['pages'] if page['page'] == ref['page'])
    page['text'] = page['text'].replace(ref['quote'], 'Table 1: Results.\n' + ref['quote'])
    page['text'] += '\nTable 2: Alternative split.\nMethod OtherGrid SignGrid\nSignal Linear test 92 89\n'
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    packet['experiment_request'] = {'method': 'Signal Linear', 'dataset': 'SignGrid', 'table': target}
    if target == 'different_method':
        packet['experiment_request'].update(table='1', method='Signal Linear+')
    if target != '1':
        with pytest.raises(ValueError, match='requested'):
            validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)
        return
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)
    assert rows[0]['reference']['requested_table_evidence']['table'] == '1'


def test_numbered_table_resolves_only_the_paper_dataset_label(sources):
    fixture, packet, records, payload = sources
    caption = 'Table 3: Mean test accuracy (%) over 2 datasets.'
    header = 'Method Other. Sign. Avg. Rank'
    row = 'Linear 89±2 (0) 95±3 (0, 3-4) 1.0'
    page = next(p for p in packet['pdf']['pages'] if p['page'] == 3)
    page['text'] = '\n'.join([caption, header, 'Baseline 76±2 (0) 84±3 (0) 2.0', row,
        'We evaluate using 2 datasets: OtherGrid and SignGrid. We report the mean in Table 3. '
        'The values in the parentheses denote neighborhood layers.'])
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')['quote'] = page['text']
    packet['experiment_request'] = {'table': '3', 'method': 'Linear', 'dataset': 'SignGrid'}
    proposal = payload['comparisons'][0]
    proposal['actual_context'].update(method='Linear')
    proposal['reference'].update(method='Linear', dataset='Sign.', value=95, std=3, value_quote=row,
                                 column_quote=header, column_labels=['Sign.'], metric_quote=caption)
    checked, _ = validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)
    result, = checked
    reference = result['reference']
    assert result['status'] == 'reference_only' and result['within_tolerance'] is None
    assert result['difference'] == pytest.approx(5.0)
    assert reference['dataset'] == 'SignGrid' and reference['requested_table_evidence']['table'] == '3'
    assert reference['column_evidence']['dataset_definition']['label'] == 'Sign.'
    proposal['actual_context']['dataset'] = 'OtherGrid'
    with pytest.raises(ValueError, match='Actual experiment'):
        validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)


@pytest.mark.parametrize('separator', ['±', '+/-', '\x06'])
def test_reference_deviation_cannot_come_from_another_dataset_column(sources, separator):
    import hashlib
    fixture, packet, records, payload = _flat_table(sources)
    reference = payload['comparisons'][0]['reference']
    old = reference['value_quote']
    row = f'Signal Linear test 100.0 {separator} 0.1 98.0 {separator} 0.2'
    paper = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    page = next(page for page in packet['pdf']['pages'] if page['page'] == paper['page'])
    page['text'] = page['text'].replace(old, row)
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    paper['quote'] = paper['quote'].replace(old, row)
    reference.update(value_quote=row, std=0.1)
    accepted, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert accepted[0]['reference']['std'] == 0.1
    reference['std'] = 0.2
    with pytest.raises(ValueError, match='standard deviation.*dataset column'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


@pytest.mark.parametrize('header', [None, 'Method OtherGrid'])
def test_multi_dataset_row_requires_its_exact_identifying_header(sources, header):
    fixture, packet, records, payload = _flat_table(sources)
    payload['comparisons'][0]['reference']['column_quote'] = header
    with pytest.raises(ValueError, match='column_quote'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def _spaced_method_table(sources, label='SIG NAL LIN EAR', first='100.0 ±0.1'):
    import hashlib
    fixture, packet, records, payload = _flat_table(sources)
    paper = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    page = next(page for page in packet['pdf']['pages'] if page['page'] == paper['page'])
    header = 'Type Model Non-linearity PDE-solver Input-G SignGrid OtherGrid'
    row = f'{label} - - - {first} 98.0 ±0.2'
    text = 'Test accuracy (%)\n' + header + '\n' + row + '\nWe report a single run.'
    page['text'] += '\n' + text
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    paper['quote'] = text
    payload['comparisons'][0]['reference'].update(value_quote=row, column_quote=header, std=0.1)
    return fixture, packet, records, payload


def test_pdf_method_kerning_and_metadata_placeholders_keep_exact_column_evidence(sources):
    fixture, packet, records, payload = _spaced_method_table(sources)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    ref = rows[0]['reference']
    assert ref['method'] == 'SIG NAL LIN EAR' and ref['proposed_method_label'] == 'Signal Linear'
    assert ref['column_verified'] is True and ref['value'] == 100 and ref['std'] == 0.1
    assert payload['comparisons'][0]['reference']['method'] == 'Signal Linear'
    payload['comparisons'][0]['reference']['std'] = 0.2
    with pytest.raises(ValueError, match='standard deviation.*dataset column'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


@pytest.mark.parametrize('label', ['SIG NAL LIN EAR (PPR)', 'SIG NAL LIN EAR-s', 'OTHER METHOD'])
def test_pdf_typography_does_not_drop_variant_suffixes_or_change_methods(sources, label):
    fixture, packet, records, payload = _spaced_method_table(sources, label=label)
    with pytest.raises(ValueError, match='method row'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_dataset_column_placeholder_is_not_a_neighboring_dataset_result(sources):
    fixture, packet, records, payload = _spaced_method_table(sources, first='-')
    payload['comparisons'][0]['reference'].update(value=98.0, std=0.2)
    with pytest.raises(ValueError, match='column.*(?:value|reported)'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_separator_spelling_does_not_merge_distinct_variants():
    from src.author_claim_comparison import _context
    assert _context('Signal_Linear') == _context('Signal-Linear')
    assert _context('DGC_Euler') != _context('DGC-PPR')


@pytest.mark.parametrize('annotation', ['ours', 'our method', 'this work'])
def test_author_table_annotation_is_not_an_algorithm_variant(sources, annotation):
    fixture, packet, records, payload = _flat_table(sources, annotation)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['status'] == 'comparable' and rows[0]['difference'] == 0
    assert rows[0]['reference']['method'].endswith(f'({annotation})')


@pytest.mark.parametrize('annotation', ['Euler', 'PPR', 'GAT'])
def test_real_parenthetical_variants_are_not_stripped(sources, annotation):
    fixture, packet, records, payload = _flat_table(sources, annotation)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['status'] == 'not_comparable' and rows[0]['difference'] is None


def test_method_row_name_correction_handles_only_cosmetic_author_annotations(sources):
    fixture, packet, records, payload = _flat_table(sources, 'ours')
    reference = payload['comparisons'][0]['reference']
    reference.update(name='Signal Linear (ours)', method='Signal Linear')
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['metric'] == 'accuracy' and rows[0]['status'] == 'comparable'
    assert rows[0]['reference']['proposed_metric_name'] == 'Signal Linear (ours)'
    reference['name'] = 'Signal Linear (Euler)'
    with pytest.raises(ValueError, match='Reference name'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def _paired_metric_table(sources, selected='f1_macro'):
    import hashlib
    fixture, packet, records, payload = _flat_table(sources)
    paper = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    page = next(page for page in packet['pdf']['pages'] if page['page'] == paper['page'])
    header = 'Method SignGrid OtherGrid'
    caption = 'Test results (AUC, Macro-F1) in percent.'
    row = 'Signal Linear (87.5 ±0.9, 68.9 ±0.8) (90.2 ±0.4, 70.1 ±1.2)'
    text = caption + '\n' + header + '\n' + row
    # Replace this fixture's old table. Repeating the same header elsewhere
    # on a page is deliberately ambiguous to the production locator.
    page['text'] = page['text'].replace(paper['quote'], text)
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    paper['quote'] = text
    record = next(r for r in records if r['split'] == 'test')
    record.update(name=selected, value=0.6859)
    payload['comparisons'][0]['reference'].update(name=selected, value=68.9, std=0.8,
        value_quote=row, column_quote=header, metric_quote=caption)
    return fixture, packet, records, payload


def test_binary_f1_cannot_stand_in_for_paper_macro_f1_even_if_model_copies_runtime_name(sources):
    fixture, packet, records, payload = _paired_metric_table(sources, selected='f1_score')
    with pytest.raises(ValueError, match='metric.*evidence'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_tuple_table_pairs_the_dataset_and_metric_columns(sources):
    fixture, packet, records, payload = _paired_metric_table(sources)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['column_verified'] is True
    assert rows[0]['difference'] == pytest.approx(-0.31)
    payload['comparisons'][0]['reference'].update(value=87.5, std=0.9)
    with pytest.raises(ValueError, match='dataset column'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_truncated_table_row_can_expand_only_to_its_exact_original_physical_line(sources):
    fixture, packet, records, payload = _paired_metric_table(sources)
    reference = payload['comparisons'][0]['reference']
    complete = reference['value_quote']
    prefix = complete[:complete.index(')') + 1]
    reference['value_quote'] = prefix
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    validated = rows[0]['reference']
    assert validated['value_quote'] == complete
    assert validated['proposed_value_quote'] == prefix
    assert validated['column_evidence']['status'] == 'verified'
    assert payload['comparisons'][0]['reference']['value_quote'] == prefix


def test_authoritative_context_does_not_use_an_unverified_optional_model_quote(sources):
    fixture, packet, records, payload = sources
    record = next(row for row in records if row['split'] == 'test')
    record.update(runs=1, aggregation='single', unit='fraction')
    proposed = {'runs': 'parser.add_argument("--runs", default=999)',
                'aggregation': 'This invented statistic is not in the source.',
                'split': 'An invented evaluation split.', 'unit': 'An invented unit statement.'}
    payload['comparisons'][0]['actual_context']['context_quotes'] = proposed.copy()
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    actual = rows[0]['actual']
    assert not actual['context_quotes']
    assert actual['field_evidence']['runs']['value'] == 1
    assert actual['field_evidence']['runs']['reason'] == 'Authoritative observed metric field'
    assert payload['comparisons'][0]['actual_context']['context_quotes'] == proposed


def test_tuple_metric_order_requires_exact_same_page_evidence(sources):
    fixture, packet, records, payload = _paired_metric_table(sources)
    payload['comparisons'][0]['reference']['metric_quote'] = 'Test results (Macro-F1, AUC) in percent.'
    with pytest.raises(ValueError, match='metric_quote'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_pdf_row_header_and_metric_quotes_recover_only_verbatim_whitespace(sources):
    fixture, packet, records, payload = _paired_metric_table(sources)
    reference = payload['comparisons'][0]['reference']
    original = reference['metric_quote']
    reference['metric_quote'] = original.replace('results ', 'results\n')
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['metric_quote'] == original
    assert rows[0]['reference']['proposed_metric_quote'] == original.replace('results ', 'results\n')
    assert rows[0]['reference']['column_evidence']['status'] == 'verified'
    reference['metric_quote'] = original.replace('Macro-F1', 'Micro-F1')
    with pytest.raises(ValueError, match='metric_quote'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def _replace_comparison_table(sources, header, row, caption='Test accuracy (%) in a single run.'):
    fixture, packet, records, payload = _flat_table(sources)
    paper = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    page = next(page for page in packet['pdf']['pages'] if page['page'] == paper['page'])
    text = caption + '\n' + header + '\n' + row
    page['text'] = page['text'].replace(paper['quote'], text)
    page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
    paper['quote'] = text
    payload['comparisons'][0]['reference'].update(value_quote=row, column_quote=header)
    return fixture, packet, records, payload


@pytest.mark.parametrize('fault', [None, 'uncited', 'digest', 'adjacent_value', 'partial_row', 'header_order'])
def test_cited_geometry_table_recovers_interleaved_columns_only_for_identical_rows(sources, fault):
    from src.pdf_markdown import TABLE_VIEW_SEPARATOR

    fixture, packet, records, payload = sources
    packet['experiment_request'] = {'method': 'Signal Linear', 'dataset': 'SignGrid', 'table': '2'}
    pdf = packet['pdf']
    citation = next(ref for ref in payload['citations'] if ref['id'] == 'paper_results')
    page = next(item for item in pdf['pages'] if item['page'] == citation['page'])
    caption = 'Table 2. Test accuracy (%) in a single run.'
    header = 'SignGrid OtherGrid'
    row = 'Signal Linear 100.0 98.0'
    physical = f'Table 1. Splits. {caption}\nTrain Test {header}\n50 100 Base 30.0 20.0\n{row}'
    md_header = '|  | SignGrid | OtherGrid |'
    if fault == 'header_order':
        md_header = '|  | OtherGrid | SignGrid |'
    md_row = '| Signal Linear | 100.0 | 98.0 |'
    grid = '\n'.join([md_header, '| --- | --- | --- |', '| Base | 30.0 | 20.0 |', md_row])
    text = physical + TABLE_VIEW_SEPARATOR + caption + '\n\n' + grid
    page.update(text=text, sha256=hashlib.sha256(text.encode()).hexdigest())
    pdf['extraction'] = {'pdf_sha256': pdf['sha256'], 'pages': [{
        'page': page['page'], 'text_sha256': page['sha256'], 'status': 'fallback_with_tables',
        'source_text_sha256': hashlib.sha256(physical.encode()).hexdigest(),
        'tables': [{'caption': caption, 'markdown': grid, 'engine': 'pdfplumber_geometry+markitdown_html',
                    'markdown_sha256': '' if fault == 'digest' else hashlib.sha256(grid.encode()).hexdigest()}]}]}
    citation['quote'] = physical if fault == 'uncited' else text
    proposal = payload['comparisons'][0]['reference']
    proposal.update(value_quote='Signal Linear 100.0' if fault == 'partial_row' else row,
                    value=98.0 if fault == 'adjacent_value' else 100.0,
                    column_quote=header, metric_quote=caption)
    if fault:
        with pytest.raises(ValueError, match='verified original cell|dataset column'):
            validate_comparisons(payload, packet, fixture['workspace'], records)
        return
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    ref = rows[0]['reference']
    assert ref['requested_table_evidence']['table'] == '2'
    assert ref['column_quote'] == md_header and ref['value_quote'] == md_row
    assert ref['proposed_value_quote'] == proposal['value_quote'] == row
    assert ref['proposed_column_quote'] == proposal['column_quote'] == header
    assert ref['column_evidence']['column_index'] == 0


@pytest.mark.parametrize('paper, actual, direction, within, met', [
    (100.0, .95, 'higher', True, True),
    (80.0, .76, 'higher', True, True),
    (60.0, .63, 'lower', True, True),
    (60.0, .630001, 'lower', False, False),
    (60.0, .630001, 'higher', False, True),
    (80.0, .759999, 'higher', False, False),
    (80.0, .759999, 'lower', False, True),
    (0.0, 0, 'lower', True, True),
    (0.0, .001, 'lower', False, False),
    (0.0, .001, 'higher', False, True),
])
def test_comparison_and_score_share_the_inclusive_boundary(sources, paper, actual, direction, within, met):
    from src.reproducibility_analysis import analysis_config, build_analysis

    fixture, packet, records, payload = _replace_comparison_table(
        sources, 'Method SignGrid OtherGrid', f'Signal Linear test {paper} 98.0')
    payload['comparisons'][0]['reference']['value'] = paper
    payload['comparisons'][0]['direction'] = direction
    record = next(row for row in records if row['split'] == 'test')
    record['value'] = actual
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['within_tolerance'] is within
    assert rows[0]['meets_reference'] is met
    comparison = {'metric_records': [record], 'comparisons': rows}
    data = {'reproducibility_analysis_config': analysis_config(),
            'validation': {'author_claim_comparison': comparison}}
    analysis = build_analysis(data, {'execution': {'status': 'completed'}})
    assert analysis['metrics'][0]['score'] == (100 if within else 0)


def test_complete_multilevel_header_is_bound_to_hashed_page(sources):
    header = 'SignGrid OtherGrid\nMethod\nFixed Random Fixed Random'
    fixture, packet, records, payload = _replace_comparison_table(sources, header,
        'Signal Linear test 100.0 98.0 96.0 94.0')
    payload['comparisons'][0]['reference']['column_labels'] = ['SignGrid', 'Fixed']
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    evidence = rows[0]['reference']['column_evidence']
    assert evidence['status'] == 'verified' and evidence['column_index'] == 0
    assert evidence['column_labels'] == ['SignGrid', 'Fixed']
    page = next(page for page in packet['pdf']['pages'] if page['page'] == evidence['page'])
    assert evidence['page_sha256'] == page['sha256']
    assert page['text'][slice(*evidence['row_span'])] == payload['comparisons'][0]['reference']['value_quote']
    assert rows[0]['status'] == 'comparable'


def test_transposed_table_comparison_keeps_dataset_method_identity(sources):
    fixture, packet, records, payload = _replace_comparison_table(sources,
        'Datasets | Baseline | Signal Linear', 'SignGrid | 98.0 | 100.0')
    payload['comparisons'][0]['reference']['column_labels'] = ['Signal Linear']
    payload['comparisons'][0]['reference']['context_quotes'] = {'split': 'Test accuracy (%) in a single run.'}
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['column_evidence']['orientation'] == 'datasets_in_rows'
    assert rows[0]['reference']['column_evidence']['column_index'] == 1
    assert rows[0]['status'] == 'comparable'
    payload['comparisons'][0]['reference']['value'] = 98.0
    with pytest.raises(ValueError, match='does not belong'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


@pytest.mark.parametrize('grouped', [False, True])
def test_adjacent_dataset_row_group_uses_hashed_original_metric_position(sources, grouped):
    header = 'Dataset Model Test Accuracy Recall'
    row = 'SignGridSignal Linear 100.0 98.0' if grouped else 'Signal Linear 100.0 98.0'
    fixture, packet, records, payload = _replace_comparison_table(sources, header,
        row if grouped else 'SignGrid\n'+row)
    reference = payload['comparisons'][0]['reference']
    reference.update(value_quote=row, column_labels=['SignGrid', 'Test Accuracy'])
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)
    evidence = rows[0]['reference']['column_evidence']
    assert evidence['status'] == 'verified' and evidence['column_index'] == 0
    assert evidence['dataset_group']['quote'] == 'SignGrid'
    page = next(page for page in packet['pdf']['pages'] if page['page'] == evidence['page'])
    assert page['text'][slice(*evidence['dataset_group']['span'])] == 'SignGrid'
    reference['value'] = 98.0
    with pytest.raises(ValueError, match='does not belong'):
        validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)


def test_glued_method_cannot_bypass_group_verification_when_dataset_is_repeated_in_row(sources):
    fixture, packet, records, payload = _replace_comparison_table(sources,
        'Dataset Model Test Accuracy Recall Precision', 'SignGridSignal Linear SignGrid 100.0 98.0')
    with pytest.raises(ValueError, match='Grouped dataset/method'):
        validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)


@pytest.mark.parametrize('metric,split,label,index,value', [
    ('accuracy', 'train', 'Train.\nAcc.', 0, 100.0),
    ('accuracy', 'validation', 'Val.\nAcc.', 1, 97.63),
    ('f1_score', 'validation', 'F1', 2, 97.6),
])
def test_grouped_comparison_retains_selected_abbreviated_metric_and_observed_values(sources, metric, split, label, index, value):
    header = 'Dataset Model Train.\nAcc.Val.\nAcc.F1'
    native_row = 'SignGridSignal Linear 100.0 97.63 97.6'
    fixture, packet, records, payload = _replace_comparison_table(sources, header, native_row)
    reference = payload['comparisons'][0]['reference']
    reference.update(name=metric, split=split, value=value, column_labels=['SignGrid', label])
    observed = next(record for record in records if record['id'] == payload['comparisons'][0]['actual_id'])
    original_records = deepcopy(records)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records, allow_reference_only=True)
    compared = rows[0]
    assert compared['reference']['name'] == metric
    assert compared['reference']['split'] == split and compared['reference']['value'] == value
    assert compared['reference']['column_evidence']['column_index'] == index
    assert compared['reference']['metric_evidence']['value'] == metric
    assert compared['reference']['metric_evidence'].get('split') == (split if metric == 'accuracy' else None)
    assert compared['actual']['name'] == observed['name']
    assert compared['actual']['value'] == observed['value']
    assert compared['actual'].get('std') in (None, observed.get('std'))
    assert records == original_records
    if metric == 'f1_score':
        assert compared['reference']['name'] not in {'f1_macro', 'f1_micro', 'f1_weighted'}
        assert compared['difference'] is None


@pytest.mark.parametrize('leaf,metric,expected', [
    ('Acc.', 'accuracy', 'accuracy'), ('Val.\nAcc.', 'accuracy', 'accuracy'),
    ('Acc.', 'f1_score', 'accuracy'), ('F1', 'f1_score', 'f1_score'),
    ('Macro-F1', 'f1_macro', 'f1_macro'), ('Score', 'f1_score', None),
])
def test_verified_selected_metric_leaf_cannot_borrow_semantics_from_other_header_columns(leaf, metric, expected):
    header = 'Dataset Model Acc. Val.\nAcc. Score F1 Macro-F1'
    row = 'AlphaSignal 90 91 92 93 94'
    page = header+'\n'+row
    reference = {'name': metric, 'value_quote': row, 'column_quote': header,
                 'column_evidence': {'status': 'verified', 'column_labels': ['Alpha', leaf],
                                     'dataset_group': {'quote': 'Alpha'}}}
    evidence = _selected_paper_metric(reference, [{'page': 1, 'quote': page}], {1: page})
    if expected is None:
        assert evidence['status'] == 'unknown' and 'value' not in evidence
    else:
        assert evidence['value'] == expected
        assert evidence['status'] == ('verified' if expected == metric else 'contradicted')


def test_word_repetition_count_can_be_paired_without_changing_observed_runs(sources):
    fixture, packet, records, payload = _replace_comparison_table(sources,
        'Method SignGrid OtherGrid', 'Signal Linear test 100.0 98.0',
        caption='Mean test accuracy (%) over ten runs.')
    payload['comparisons'][0]['reference'].update(aggregation='mean', runs=10)
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['field_evidence']['runs']['value'] == 10
    assert rows[0]['actual']['runs'] == 1
    assert rows[0]['status'] == 'reference_only'


@pytest.mark.parametrize('incomplete', [False, True])
def test_multilevel_ambiguity_preserves_gap_without_verdict(sources, incomplete):
    header = 'SignGrid OtherGrid\nMethod\nFixed Random Fixed Random'
    fixture, packet, records, payload = _replace_comparison_table(sources, header,
        'Signal Linear test 100.0 98.0 96.0 94.0')
    reference = payload['comparisons'][0]['reference']
    reference.update(column_verified=True, column_evidence={'status': 'verified'})
    if incomplete:
        reference.update(column_quote='SignGrid OtherGrid', column_labels=['SignGrid'])
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['column_evidence']['status'] == 'unknown'
    assert rows[0]['status'] == 'reference_only' and rows[0]['difference'] == 0
    assert rows[0]['within_tolerance'] is None and rows[0]['meets_reference'] is None


def test_inline_dataset_with_multiple_metrics_still_checks_metric_column(sources):
    fixture, packet, records, payload = _replace_comparison_table(sources, 'Method Accuracy Recall',
        'Signal Linear SignGrid test 100.0 98.0')
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    assert rows[0]['reference']['column_evidence']['column_labels'] == ['Accuracy']
    payload['comparisons'][0]['reference']['value'] = 98.0
    with pytest.raises(ValueError, match='dataset column'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_reported_uncertainty_cannot_be_borrowed_from_neighbor_column(sources):
    fixture, packet, records, payload = _replace_comparison_table(sources, 'Method SignGrid OtherGrid',
        'Signal Linear test 100.0 ±0.1 98.0 ±0.2')
    reference = payload['comparisons'][0]['reference']
    reference['reported_uncertainty'] = 0.2
    with pytest.raises(ValueError, match='standard deviation.*dataset column'):
        validate_comparisons(payload, packet, fixture['workspace'], records)


def test_correction_repeats_authoritative_single_run_mean_without_changing_output(sources):
    fixture, packet, _, payload = sources
    execution = actual_execution()
    execution['steps'][0]['stdout'] = 'Test Accuracy: 1.0 ± 0.0 (runs=1)'
    payload['comparisons'][0]['actual_id'] = 'train:stdout:0'
    corrected = deepcopy(payload)
    corrected['comparisons'][0]['actual_context'].update(aggregation='mean', runs=1, std=0.0)
    def reply(prompt, **kwargs):
        if llm.chat.call_count == 1:
            return json.dumps(payload)
        assert 'Authoritative observed records for invalid rows' in prompt
        assert '"aggregation":"mean"' in prompt and '"runs":1' in prompt
        return json.dumps(corrected)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = reply
    comparison = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    assert len(comparison['comparisons']) == 1 and not comparison['validation_errors']
    assert comparison['comparisons'][0]['actual']['aggregation'] == 'mean'
    assert comparison['comparisons'][0]['actual']['value'] == 1.0
    assert comparison['extraction_attempts'][0]['validation_errors']


@pytest.mark.parametrize('definition,kind', [
    ('95% confidence interval', 'confidence_interval'), ('standard error', 'standard_error')])
def test_reference_ci_and_sem_survive_validation_without_becoming_sd(sources, definition, kind):
    caption = f'Test accuracy (%) with {definition}, in a single run.'
    fixture, packet, records, payload = _replace_comparison_table(sources, 'Method SignGrid OtherGrid',
        'Signal Linear test 100.0 ±0.1 98.0 ±0.2', caption)
    payload['comparisons'][0]['reference'].update(std=0.1, uncertainty_kind='standard_deviation',
        confidence_level=99, context_quotes={'uncertainty': caption})
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    reference = rows[0]['reference']
    assert reference.get('std') is None and reference['reported_uncertainty'] == 0.1
    assert reference['uncertainty_kind'] == kind
    assert reference.get('confidence_level') == (95 if kind == 'confidence_interval' else None)
    assert rows[0]['status'] == 'reference_only' and rows[0]['meets_reference'] is None


def test_exact_selected_evidence_id_can_recover_an_omitted_citation_declaration(sources):
    fixture, packet, _, payload = sources
    from src.discovered_repository_plan import _planning_view
    excerpts = _planning_view(packet)['evidence_excerpts']
    identifier = next(key for key, ref in excerpts.items() if ref['source'] == 'pdf' and ref['page'] == 3)
    payload['citations'] = [ref for ref in payload['citations'] if ref['id'] != 'paper_results']
    for field in ('reference', 'settings'):
        node = payload['comparisons'][0][field]
        node['citations'] = [identifier if key == 'paper_results' else key for key in node['citations']]
    llm = Mock(mock_mode=False)
    llm.chat.return_value = json.dumps(payload)
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'compared' and llm.chat.call_count == 1
    assert result['extraction_attempts'][0]['citation_repairs'] == [
        {'id': identifier, 'evidence_id': identifier, 'reason': 'Selected exact evidence ID omitted from citation declarations'}]
    assert all(ref['id'] != identifier for ref in payload['citations'])


def test_malformed_comparison_response_is_retained_and_corrected_with_current_feedback(sources):
    fixture, packet, _, payload = sources
    malformed = '{"comparisons": [BROKEN_CURRENT_RESPONSE]}'
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [malformed, json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    attempts = result['extraction_attempts']
    assert result['status'] == 'compared' and llm.chat.call_count == 2
    assert len(attempts) == 2 and [item['attempt'] for item in attempts] == [1, 2]
    assert attempts[0]['status'] == 'invalid_response' and 'error' in attempts[0]
    assert 'proposal' not in attempts[0]
    assert attempts[0]['response_sha256'] == hashlib.sha256(malformed.encode()).hexdigest()
    assert attempts[0]['response_excerpt'] == malformed
    assert attempts[0]['json_error']['line'] == 1 and attempts[0]['json_error']['column'] > 1
    feedback = llm.chat.call_args_list[1].args[0].split('\n\nCorrection feedback', 1)[1]
    assert 'BROKEN_CURRENT_RESPONSE' in feedback and 'line 1' in feedback
    assert 'valid JSON object' in feedback and len(feedback) <= 12000
    assert attempts[1]['status'] == 'validated' and attempts[1]['proposal'] == payload


@pytest.mark.parametrize('partial', [
    '{\n  "citations": [{"quote":"first line ends in an open string',
    '{"comparisons":[{"settings":{"reason":"line with an escaped quote \\"',
    '{"comparisons":[{"actual_id":',
    None,
])
def test_measured_reasoning_cutoff_uses_existing_comparison_correction(sources, monkeypatch, partial):
    from src.llm import llm_client
    fixture, packet, _, good = sources
    rejected_semantics = deepcopy(good)
    rejected_semantics['comparisons'][0]['actual_id'] = 'absent_from_original_execution'
    requests = []
    usage = []
    def reply(request, timeout):
        requests.append(json.loads(request.data))
        assert len(requests) <= 2
        first = len(requests) == 1
        first_content = partial if partial is not None else json.dumps(rejected_semantics)
        message = {'content': first_content if first else json.dumps(good), 'reasoning_content': 'private provider text'}
        return io.BytesIO(json.dumps({'choices': [{'message': message, 'finish_reason': 'length' if first else 'stop'}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': 100, 'total_tokens': 120,
                      'completion_tokens_details': {'reasoning_tokens': 85 if first else 0}}}).encode())
    monkeypatch.setattr(llm_client.urllib.request, 'urlopen', reply)
    client = llm_client.LLMClient(base_url='https://api.deepseek.com', model='deepseek-flash',
        api_key='test-credential-for-comparison', usage_hook=lambda **kw: usage.append(kw))
    result = compare_author_claims(client, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    rejected, accepted = result['extraction_attempts']
    assert client.get_call_count() == len(requests) == len(usage) == 2
    if partial is None:
        assert result['status'] == 'partial' and result['validation_errors']
        assert rejected['status'] == 'validation_failed' and 'correction_transport' not in rejected
        assert 'thinking' not in requests[1]
    else:
        assert result['status'] == 'compared' and accepted['status'] == 'validated'
        assert rejected['correction_transport'] == 'disable_thinking_after_truncated_json'
        assert requests[1]['thinking'] == {'type': 'disabled'}
    assert rejected['transport'] == {'prompt_tokens': 20, 'completion_tokens': 100, 'total_tokens': 120,
                                     'reasoning_tokens': 85, 'finish_reason': 'length'}
    assert accepted['transport']['finish_reason'] == 'stop' and client.total_completion_tokens == 200
    assert 'thinking' not in requests[0]
    assert 'Correction feedback' in requests[1]['messages'][-1]['content']
    assert not client.has_reasoning_cutoff_retry('author_claim_comparison')
    assert 'private provider text' not in json.dumps(result) and client.api_key not in json.dumps(result)


def test_each_malformed_response_has_its_own_attempt_and_finite_retry(sources):
    fixture, packet, _, _ = sources
    responses = ['first invalid response', 'second invalid response']
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = responses
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'unavailable' and llm.chat.call_count == 2
    assert len(result['extraction_attempts']) == 2
    assert [item['response_excerpt'] for item in result['extraction_attempts']] == responses
    assert all(item['status'] == 'invalid_response' and item['error'] for item in result['extraction_attempts'])
    assert 'not valid JSON' in result['diagnostic']


def test_api_exception_is_retained_without_inventing_response_or_retrying(sources):
    fixture, packet, _, _ = sources
    exact_secret = 'private-client-credential'
    generic_secret = 'sk-' + 'a' * 32
    llm = Mock(mock_mode=False, api_key=exact_secret)
    llm.chat.side_effect = RuntimeError(f'API unavailable {exact_secret}; Bearer generic-value; {generic_secret}')
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'unavailable' and llm.chat.call_count == 1
    attempt, = result['extraction_attempts']
    assert attempt['status'] == 'api_error' and attempt['error_type'] == 'RuntimeError'
    assert 'API unavailable' in attempt['error'] and 'response_excerpt' not in attempt
    persisted = json.dumps(result)
    assert all(secret not in persisted for secret in (exact_secret, generic_secret, 'generic-value'))


def test_parse_failure_does_not_overwrite_previous_proposal_or_valid_rows(sources):
    fixture, packet, _, payload = sources
    execution, second = _two_step_proposal(payload)
    first = deepcopy(payload)
    second['reference']['value'] = 91.3
    first['comparisons'].append(second)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(first), 'latest malformed response']
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    assert result['status'] == 'partial' and len(result['comparisons']) == 1
    assert result['comparisons'][0]['actual']['value'] == 1.0 and result['validation_errors']
    attempts = result['extraction_attempts']
    assert len(attempts) == 2
    assert attempts[0]['proposal'] == first and attempts[0]['validation_errors']
    assert 'error' not in attempts[0]
    assert attempts[1]['status'] == 'invalid_response' and 'proposal' not in attempts[1]
    assert attempts[1]['response_excerpt'] == 'latest malformed response'


def test_api_exception_does_not_overwrite_previous_validation_attempt(sources):
    fixture, packet, _, payload = sources
    execution, second = _two_step_proposal(payload)
    first = deepcopy(payload)
    second['reference']['value'] = 91.3
    first['comparisons'].append(second)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(first), RuntimeError('second request unavailable')]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    assert result['status'] == 'partial' and len(result['comparisons']) == 1
    assert len(result['extraction_attempts']) == 2 and llm.chat.call_count == 2
    assert result['extraction_attempts'][0]['validation_errors']
    assert 'error' not in result['extraction_attempts'][0]
    assert result['extraction_attempts'][1]['status'] == 'api_error'


def test_long_malformed_response_is_bounded_redacted_and_hashed_before_redaction(sources):
    fixture, packet, _, payload = sources
    exact_secret = 'private-client-credential'
    generic_secret = 'sk-' + 'b' * 32
    response = (f'{{"api_key": "labelled-secret", "message": "{exact_secret} {generic_secret}"}}\n'
                + 'x' * 30000 + '\nBearer trailing-secret')
    llm = Mock(mock_mode=False, api_key=exact_secret)
    llm.chat.side_effect = [response, json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    attempt = result['extraction_attempts'][0]
    assert attempt['response_sha256'] == hashlib.sha256(response.encode()).hexdigest()
    assert attempt['response_chars'] == len(response) and attempt['response_truncated'] is True
    assert len(attempt['response_excerpt']) <= 6000
    feedback = llm.chat.call_args_list[1].args[0].split('\n\nCorrection feedback', 1)[1]
    assert len(feedback) <= 12000
    persisted = json.dumps(result) + feedback
    assert all(secret not in persisted for secret in
               (exact_secret, generic_secret, 'labelled-secret', 'trailing-secret'))


def test_nontext_response_is_recorded_without_serializing_arbitrary_objects(sources):
    fixture, packet, _, payload = sources
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [None, json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'compared' and len(result['extraction_attempts']) == 2
    attempt = result['extraction_attempts'][0]
    assert attempt['status'] == 'invalid_response' and attempt['response_type'] == 'NoneType'
    assert 'response_excerpt' not in attempt and 'response_sha256' not in attempt


def test_invalid_structure_feedback_uses_only_current_parsed_proposal(sources):
    fixture, packet, _, payload = sources
    invalid = {'reason': 'CURRENT_SCHEMA_FAILURE'}
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(invalid), json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'compared' and len(result['extraction_attempts']) == 2
    attempt = result['extraction_attempts'][0]
    assert attempt['status'] == 'validation_error' and attempt['proposal'] == invalid
    assert 'Expected a JSON object with comparisons' in attempt['error']
    feedback = llm.chat.call_args_list[1].args[0].split('\n\nCorrection feedback', 1)[1]
    assert 'CURRENT_SCHEMA_FAILURE' in feedback


def test_valid_parsed_proposals_and_diagnostics_also_redact_client_credentials(sources):
    fixture, packet, _, payload = sources
    exact_secret = 'private-client-credential'
    payload['comparisons'][0]['settings']['reason'] += ' ' + exact_secret
    llm = Mock(mock_mode=False, api_key=exact_secret)
    llm.chat.return_value = json.dumps(payload)
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'compared' and len(result['comparisons']) == 1
    assert exact_secret not in json.dumps(result)
    assert payload['comparisons'][0]['settings']['reason'].endswith(exact_secret)
    assert result['comparisons'][0]['reference']['value'] == 100


def test_oversized_parsed_proposal_is_bounded_without_bypassing_evidence_validation(sources):
    fixture, packet, _, payload = sources
    payload['reason'] = 'x' * 50000
    llm = Mock(mock_mode=False)
    response = json.dumps(payload)
    llm.chat.return_value = response
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'compared' and llm.chat.call_count == 1
    attempt, = result['extraction_attempts']
    assert 'proposal' not in attempt and attempt['proposal_truncated'] is True
    assert len(attempt['proposal_excerpt']) <= 6000 and len(attempt['response_excerpt']) <= 6000
    assert attempt['response_sha256'] == hashlib.sha256(response.encode()).hexdigest()
    assert result['comparisons'][0]['actual']['value'] == 1.0


def test_json_escaped_client_key_is_redacted_in_malformed_response_and_feedback(sources):
    fixture, packet, _, payload = sources
    credential = 'opaque_"client_雪_value'
    response = json.dumps({'reason': credential}) + ' malformed tail'
    llm = Mock(mock_mode=False, api_key=credential)
    llm.chat.side_effect = [response, json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    persisted = json.dumps(result, ensure_ascii=False) + llm.chat.call_args_list[1].args[0]
    assert credential not in persisted and json.dumps(credential)[1:-1] not in persisted
    assert '[REDACTED]' in result['extraction_attempts'][0]['response_excerpt']


@pytest.mark.parametrize('invalid_number', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_rejected_row_does_not_preempt_other_valid_comparisons(sources, invalid_number):
    fixture, packet, _, payload = sources
    execution, second = _two_step_proposal(payload)
    first = deepcopy(payload)
    second['reference']['value'] = invalid_number
    first['comparisons'].append(second)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(first), json.dumps({'comparisons': []})]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    assert result['status'] == 'partial' and len(result['comparisons']) == 1
    assert result['comparisons'][0]['actual']['value'] == 1.0
    attempt = result['extraction_attempts'][0]
    assert attempt['status'] == 'validation_failed' and attempt['validation_errors']
    assert attempt['proposal']['comparisons'][1]['reference']['value'] == str(invalid_number)
    json.dumps(result, allow_nan=False)


def _assert_reference_only_numbers(row, *, actual_method='Signal Linear', difference=0.0):
    assert row['status'] == 'reference_only'
    assert row['reference']['method'] == 'Signal Linear' and row['actual']['method'] == actual_method
    assert row['difference'] == pytest.approx(difference) and row['difference_unit'] == 'percentage_points'
    assert row['meets_reference'] is None and row['within_tolerance'] is None


def _assert_context_quote_quarantined(row, side, field, quote):
    node = row[side]
    rejected = [item for item in node['rejected_context_quotes'] if item['field'] == field]
    assert len(rejected) == 1 and rejected[0]['proposed_quote'] == quote and rejected[0]['reason']
    assert quote not in node.get('context_quotes', {}).values()
    assert all(item.get('quote') != quote for item in node['field_evidence'].values())


def _comparison_source_bytes(fixture):
    return {name: (fixture['workspace'] / name).read_bytes() for name in fixture['snapshot']['files']}


def test_invalid_method_feedback_points_to_original_excerpts_without_rewriting_proposal(sources):
    fixture, packet, records, payload = sources
    rejected = deepcopy(payload)
    rejected['comparisons'][0]['actual_context']['method'] = 'Signal Linear (invented combined label)'
    before = deepcopy((packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)))
    with pytest.raises(ValueError, match=r'actual_context\.method') as strict_error:
        validate_comparisons(rejected, packet, fixture['workspace'], records)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(rejected), json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    attempt = result['extraction_attempts'][0]
    assert attempt['status'] == 'validated' and not attempt['validation_errors']
    assert attempt['proposal'] == rejected and len(result['extraction_attempts']) == 1
    _assert_reference_only_numbers(result['comparisons'][0], actual_method=rejected['comparisons'][0]['actual_context']['method'])
    from src.author_claim_comparison import _label_evidence_hints, _correction_feedback
    strict_attempt = {'proposal': rejected, 'validation_errors': [{'index': 0, 'error': str(strict_error.value)}]}
    from src.author_comparison_context import comparison_view, prepare_comparison_packet
    view = comparison_view(prepare_comparison_packet(packet, fixture['proposal'], fixture['workspace']),
                           fixture['proposal'], result['metric_records'])
    hints = _label_evidence_hints(strict_attempt, view['evidence_excerpts'])
    assert hints and all(item['field'] == 'actual_context.method' for item in hints)
    for item in hints:
        excerpt = view['evidence_excerpts'][item['evidence_id']]
        assert excerpt['source'] == 'repository'
        assert item['quote'] in excerpt['quote'] and len(item['quote']) <= 600
    feedback = _correction_feedback({**strict_attempt, 'label_evidence_hints': hints}, [], '')
    assert hints[0]['evidence_id'] in feedback and 'navigation only' in feedback
    assert result['status'] == 'partial' and llm.chat.call_count == 1
    assert (packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)) == before


def test_label_feedback_never_synthesizes_an_unsupported_name_or_unprovided_source(sources):
    from src.author_claim_comparison import _label_evidence_hints
    from src.author_comparison_context import comparison_view, prepare_comparison_packet
    fixture, packet, records, payload = sources
    payload['comparisons'][0]['actual_context']['method'] = 'EntirelyInventedMethod'
    before = deepcopy((packet, payload, _comparison_source_bytes(fixture)))
    with pytest.raises(ValueError, match=r'actual_context\.method') as strict_error:
        validate_comparisons(payload, packet, fixture['workspace'], records)
    llm = Mock(mock_mode=False, chat=Mock(return_value=json.dumps(payload)))
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['status'] == 'partial' and llm.chat.call_count == 1
    _assert_reference_only_numbers(result['comparisons'][0], actual_method='EntirelyInventedMethod')
    assert not result['extraction_attempts'][0].get('label_evidence_hints')
    view = comparison_view(prepare_comparison_packet(packet, fixture['proposal'], fixture['workspace']),
                           fixture['proposal'], records)
    assert not _label_evidence_hints({'proposal': payload, 'validation_errors': [
        {'index': 0, 'error': str(strict_error.value)}]}, view['evidence_excerpts'])
    assert result['extraction_attempts'][0]['proposal'] == payload
    assert (packet, payload, _comparison_source_bytes(fixture)) == before


@pytest.mark.parametrize('correct_second', [True, False])
def test_context_failure_also_exposes_composite_label_within_existing_retry_budget(sources, correct_second):
    from src.author_comparison_context import comparison_view, prepare_comparison_packet
    fixture, packet, records, payload = sources
    view = comparison_view(prepare_comparison_packet(packet, fixture['proposal'], fixture['workspace']),
                           fixture['proposal'], records)
    payload['citations'] = [{'id': ref['id'], 'evidence_id': next(key for key, excerpt in
        view['evidence_excerpts'].items() if excerpt['source'] == ref['source']
        and all(excerpt.get(name) == ref[name] for name in ('path', 'page') if name in ref))}
        for ref in payload['citations']]
    rejected = deepcopy(payload)
    rejected['comparisons'][0]['actual_context']['method'] = 'Signal-Linear'
    rejected['comparisons'][0]['reference']['context_quotes'] = {
        'split': 'Signal Linear SignGrid test 100.0 Full methods on the next page.'}
    before = deepcopy((packet, fixture['proposal'], rejected, payload))
    with pytest.raises(ValueError, match=r'reference\.context_quotes\.split must occur') as strict_error:
        validate_comparisons(rejected, packet, fixture['workspace'], records)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(rejected), json.dumps(payload if correct_second else rejected)]

    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())

    first = result['extraction_attempts'][0]
    assert first['status'] == 'validated' and not first['validation_errors'] and first['proposal'] == rejected
    from src.author_claim_comparison import _label_evidence_hints, _correction_feedback
    strict_attempt = {'proposal': rejected, 'validation_errors': [
        {'index': 0, 'field': 'reference.context_quotes.split', 'error': str(strict_error.value)}]}
    hints = [hint for hint in _label_evidence_hints(strict_attempt, view['evidence_excerpts'])
             if hint['field'] == 'actual_context.method']
    assert hints and all(hint['proposed_label'] == 'Signal-Linear' for hint in hints)
    assert any(hint['already_selected'] and hint['label_missing_from_selected'] for hint in hints)
    assert {'Signal', 'Linear'} <= {label for hint in hints for label in hint['literal_labels']}
    assert all(label in hint['quote'] for hint in hints for label in hint['literal_labels'])
    feedback = _correction_feedback({**strict_attempt, 'label_evidence_hints': hints}, [], '')
    assert 'Requested or planned method names can be synthetic' in feedback
    assert 'later label fault hidden' in feedback and 'unchanged source tokens' in feedback
    assert first['proposal'] == rejected
    assert llm.chat.call_count == 1 and len(result['extraction_attempts']) == 1
    assert result['status'] == 'partial'
    assert result['metric_records'][-1]['value'] == 1.0
    row = result['comparisons'][0]
    _assert_reference_only_numbers(row, actual_method='Signal-Linear')
    _assert_context_quote_quarantined(row, 'reference', 'reference.context_quotes.split',
        rejected['comparisons'][0]['reference']['context_quotes']['split'])
    assert (packet, fixture['proposal'], rejected, payload) == before


def test_label_navigation_keeps_original_identifiers_and_respects_own_source():
    from src.author_claim_comparison import _label_evidence_hints
    attempt = {'proposal': {'citations': [{'id': 'model', 'evidence_id': 'repo_model'}],
        'comparisons': [{'actual_context': {'method': 'Variant-Backbone', 'citations': ['model']}}]},
        'validation_errors': [{'index': 0, 'actual_id': 'metric', 'error':
            "actual_context.method 'Variant-Backbone' must occur in its cited original evidence"}]}
    excerpts = {'repo_model': {'source': 'repository', 'path': 'model.py',
                              'quote': "model = Variant_Block(backbone='Backbone')"},
                'paper': {'source': 'pdf', 'page': 7, 'quote': 'Variant-Backbone is the paper method.'}}
    before = deepcopy((attempt, excerpts))
    hints = _label_evidence_hints(attempt, excerpts)
    assert len(hints) == 1 and hints[0]['evidence_id'] == 'repo_model'
    assert {'Variant_Block', 'Backbone'} <= set(hints[0]['literal_labels'])
    assert all(label in hints[0]['quote'] for label in hints[0]['literal_labels'])
    assert hints[0]['proposed_label'] == 'Variant-Backbone'
    assert 'Variant-Backbone' not in hints[0]['literal_labels']
    assert hints[0]['already_selected'] is True
    assert (attempt, excerpts) == before


def test_label_navigation_names_distant_original_identifiers_without_joining_quotes():
    from src.author_claim_comparison import _label_evidence_hints
    quote = "mode = 'Backbone'\n" + '# intervening original source\n' * 50 + 'class Variant_Block: pass\n'
    attempt = {'proposal': {'citations': [{'id': 'model', 'evidence_id': 'repo_model'}],
        'comparisons': [{'actual_context': {'method': 'Backbone-Variant', 'citations': ['model']}}]},
        'validation_errors': [{'index': 0, 'error': 'another context field rejected'}]}
    excerpts = {'repo_model': {'source': 'repository', 'path': 'model.py', 'quote': quote}}
    hint, = _label_evidence_hints(attempt, excerpts)
    assert hint['literal_labels'] == ['Backbone', 'Variant_Block']
    assert 'Variant_Block' not in hint['quote']  # It remains in the complete supplied source.
    assert hint['quote'] in quote and len(hint['quote']) <= 600
    assert all(label in quote for label in hint['literal_labels'])


@pytest.mark.parametrize('correct_second', [True, False])
def test_cross_page_context_feedback_preserves_rejection_and_requires_model_correction(sources, correct_second):
    fixture, packet, records, payload = sources
    rejected = deepcopy(payload)
    quote = 'Signal Linear SignGrid test 100.0 Full methods on the next page.'
    rejected['comparisons'][0]['reference']['context_quotes'] = {'split': quote}
    assert not any(quote in page['text'] for page in packet['pdf']['pages'])
    before = deepcopy((packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)))
    with pytest.raises(ValueError, match=r'reference\.context_quotes\.split must occur') as strict_error:
        validate_comparisons(rejected, packet, fixture['workspace'], records)
    corrected = deepcopy(payload)
    corrected['comparisons'][0]['reference']['context_quotes'] = {'split': 'Signal Linear SignGrid test 100.0'}
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(rejected), json.dumps(corrected if correct_second else rejected)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    attempt = result['extraction_attempts'][0]
    assert attempt['proposal'] == rejected and attempt['status'] == 'validated'
    assert not attempt['validation_errors'] and not result['validation_errors']
    row = result['comparisons'][0]
    _assert_reference_only_numbers(row)
    _assert_context_quote_quarantined(row, 'reference', 'reference.context_quotes.split', quote)
    from src.author_claim_comparison import _correction_feedback
    from src.author_comparison_feedback import context_quote_hints
    from src.author_comparison_context import comparison_view, prepare_comparison_packet
    view = comparison_view(prepare_comparison_packet(packet, fixture['proposal'], fixture['workspace']),
                           fixture['proposal'], result['metric_records'])
    strict_attempt = {'proposal': rejected, 'validation_errors': [
        {**error, 'index': 0} for error in strict_error.value.errors]}
    hints = context_quote_hints(strict_attempt, view['evidence_excerpts'])
    assert hints and all(item['field'] == 'reference.context_quotes.split' for item in hints)
    for hint in hints:
        excerpt = view['evidence_excerpts'][hint['evidence_id']]
        assert hint['source'] == excerpt['source'] == 'pdf'
        assert hint['quote'] in excerpt['quote'] and len(hint['quote']) <= 600
    feedback = _correction_feedback({**strict_attempt, 'context_quote_hints': hints}, [], '')
    assert 'navigation only' in feedback and 'Do not join pages' in feedback
    assert hints[0]['evidence_id'] in feedback
    assert llm.chat.call_count == 1 and len(result['extraction_attempts']) == 1
    assert result['status'] == 'partial'
    assert (packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)) == before


def test_repository_context_feedback_names_actual_side_and_allows_optional_omission(sources):
    from src.author_comparison_feedback import context_quote_hints
    from src.author_comparison_context import comparison_view, prepare_comparison_packet
    fixture, packet, records, payload = sources
    rejected = deepcopy(payload)
    rejected['comparisons'][0]['actual_context']['context_quotes'] = {
        'unit': 'Signal Linear accuracy uses an invented unit statement'}
    before = deepcopy((packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)))
    with pytest.raises(ValueError, match=r'actual_context\.context_quotes\.unit must occur') as strict_error:
        validate_comparisons(rejected, packet, fixture['workspace'], records)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(rejected), json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    attempt = result['extraction_attempts'][0]
    assert attempt['status'] == 'validated' and attempt['proposal'] == rejected and not attempt['validation_errors']
    row = result['comparisons'][0]
    _assert_reference_only_numbers(row)
    _assert_context_quote_quarantined(row, 'actual', 'actual_context.context_quotes.unit',
        rejected['comparisons'][0]['actual_context']['context_quotes']['unit'])
    view = comparison_view(prepare_comparison_packet(packet, fixture['proposal'], fixture['workspace']),
                           fixture['proposal'], records)
    hints = context_quote_hints({'proposal': rejected, 'validation_errors': [
        {**error, 'index': 0} for error in strict_error.value.errors]}, view['evidence_excerpts'])
    assert hints and all(hint['source'] == 'repository' for hint in hints)
    assert result['status'] == 'partial' and llm.chat.call_count == 1
    assert len(result['extraction_attempts']) == 1
    assert (packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)) == before


@pytest.mark.parametrize('correction', ['both', 'split_only', 'unchanged'])
def test_all_context_quote_faults_are_visible_in_one_correction_and_stale_faults_clear(sources, correction):
    from discovered_fixtures import write_pdf
    fixture, packet, records, payload = sources
    runs_quote = 'We conduct a single run for each experiment.'
    pages = [page['text'].splitlines() for page in packet['pdf']['pages']]
    write_pdf(fixture['pdf'], [*pages, ['Unrelated fourth page.'], ['Unrelated fifth page.'], [runs_quote]])
    packet = build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    rejected = deepcopy(payload)
    rejected['comparisons'][0]['reference']['context_quotes'] = {
        'split': 'Signal Linear SignGrid test 100.0 Full methods on the next page.',
        'runs': runs_quote,
    }
    corrected = deepcopy(rejected)
    if correction != 'unchanged':
        corrected['comparisons'][0]['reference']['context_quotes']['split'] = 'Signal Linear SignGrid test 100.0'
    if correction == 'both':
        corrected['citations'].append({'id': 'run_protocol', 'evidence_id': 'pdf_p6_0'})
        corrected['comparisons'][0]['reference']['citations'].append('run_protocol')
    before = deepcopy((packet, rejected, corrected))
    with pytest.raises(ValueError, match=r'reference\.context_quotes') as strict_error:
        validate_comparisons(rejected, packet, fixture['workspace'], records)
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(rejected), json.dumps(corrected)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    first, = result['extraction_attempts']
    assert llm.chat.call_count == 1 and first['status'] == 'validated' and first['proposal'] == rejected
    assert not first['validation_errors'] and not result['validation_errors'] and result['status'] == 'partial'
    row = result['comparisons'][0]
    _assert_reference_only_numbers(row)
    for field, quote in rejected['comparisons'][0]['reference']['context_quotes'].items():
        _assert_context_quote_quarantined(row, 'reference', 'reference.context_quotes.' + field, quote)
    assert {error['field'] for error in strict_error.value.errors} == {
        'reference.context_quotes.split', 'reference.context_quotes.runs'}
    from src.author_comparison_context import comparison_view, prepare_comparison_packet
    from src.author_comparison_feedback import context_quote_hints, correction_source_view
    from src.author_claim_comparison import _correction_feedback
    strict_attempt = {'proposal': rejected, 'validation_errors': [
        {**error, 'index': 0} for error in strict_error.value.errors]}
    original_view = comparison_view(prepare_comparison_packet(packet, fixture['proposal'], fixture['workspace']),
                                    fixture['proposal'], records)
    hints = context_quote_hints(strict_attempt, original_view['evidence_excerpts'])
    assert any(hint['field'] == 'reference.context_quotes.runs' and hint['evidence_id'] == 'pdf_p6_0'
               and not hint['already_selected'] and runs_quote in hint['quote'] for hint in hints)
    view = correction_source_view(strict_attempt, original_view)
    assert view['evidence_excerpts']['pdf_p6_0']['quote'] == packet['pdf']['pages'][5]['text']
    feedback = _correction_feedback({**strict_attempt, 'context_quote_hints': hints}, [], '')
    summary = feedback.split('by proposal row index ', 1)[1].split('\nCorrect only', 1)[0]
    assert '"split"' in summary and '"runs"' in summary
    assert 'pdf_p6_0' in feedback and len(feedback) <= 12000
    if correction == 'both':
        rows, _ = validate_comparisons(corrected, packet, fixture['workspace'], records)
        assert rows[0]['status'] == 'comparable'
    else:
        with pytest.raises(ValueError, match=r'reference\.context_quotes') as corrected_error:
            validate_comparisons(corrected, packet, fixture['workspace'], records)
        outstanding = {error['field'] for error in corrected_error.value.errors}
        assert outstanding == ({'reference.context_quotes.runs'} if correction == 'split_only' else {
            'reference.context_quotes.split', 'reference.context_quotes.runs'})
    assert (packet, rejected, corrected) == before


def test_multiple_quote_faults_in_another_row_preserve_an_already_accepted_row(sources):
    fixture, packet, _, payload = sources
    execution, second = _two_step_proposal(payload)
    broken = deepcopy(second)
    broken['reference']['context_quotes'] = {
        'split': 'Signal Linear test split stitched to an invented passage.',
        'runs': 'We conduct a single run in an invented passage.',
    }
    first = deepcopy(payload)
    first['comparisons'].append(broken)
    attempted_replacement = deepcopy(payload['comparisons'][0])
    attempted_replacement['reference']['value'] = 22.0
    corrected = {**deepcopy(payload), 'comparisons': [attempted_replacement, second]}
    before = deepcopy((packet, fixture['proposal'], first, corrected, _comparison_source_bytes(fixture)))
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(first), json.dumps(corrected)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], execution)
    attempt, = result['extraction_attempts']
    assert attempt['status'] == 'validated' and attempt['proposal'] == first and not attempt['validation_errors']
    assert llm.chat.call_count == 1 and result['status'] == 'partial'
    assert not result['validation_errors'] and len(result['comparisons']) == 2
    assert result['comparisons'][0]['reference']['value'] == 100.0
    assert [row['actual']['value'] for row in result['comparisons']] == [1.0, 0.9]
    assert result['comparisons'][0]['status'] == 'comparable'
    _assert_reference_only_numbers(result['comparisons'][1], difference=-10)
    for field, quote in broken['reference']['context_quotes'].items():
        _assert_context_quote_quarantined(result['comparisons'][1], 'reference', 'reference.context_quotes.' + field, quote)
    assert (packet, fixture['proposal'], first, corrected, _comparison_source_bytes(fixture)) == before


def test_malformed_citations_do_not_interrupt_correction_feedback(sources):
    fixture, packet, _, payload = sources
    rejected = {**deepcopy(payload), 'citations': None}
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(rejected), json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    assert result['extraction_attempts'][0]['status'] == 'validation_failed'
    assert result['status'] == 'compared' and llm.chat.call_count == 2


def test_context_retry_projects_complete_sources_but_preserves_request_and_measurements(sources):
    from src.discovered_repository_plan import _planning_excerpts
    fixture, packet, _, payload = sources
    excerpts = _planning_excerpts(packet)
    for ref in payload['citations']:
        key = next(key for key, item in excerpts.items() if item['source'] == ref['source']
                   and all(item.get(loc) == ref.get(loc) for loc in ('page', 'path')))
        identifier = ref['id']
        ref.clear()
        ref.update(id=identifier, evidence_id=key)
    rejected = deepcopy(payload)
    rejected['comparisons'][0]['reference']['context_quotes'] = {
        'split': 'Signal Linear SignGrid test accuracy combines unrelated pages'}
    before = deepcopy((packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)))
    llm = Mock(mock_mode=False)
    llm.chat.side_effect = [json.dumps(rejected), json.dumps(payload)]
    result = compare_author_claims(llm, packet, fixture['proposal'], fixture['workspace'], actual_execution())
    first, = [call.args[0] for call in llm.chat.call_args_list]
    prefix, original_json = first.split('\nOriginal sources:\n', 1)
    original = json.loads(original_json)
    assert prefix and 'Correction feedback' not in first
    from src.author_comparison_feedback import context_quote_hints, correction_source_view
    records, _ = collect_author_metrics(actual_execution())
    with pytest.raises(ValueError, match=r'reference\.context_quotes\.split must occur') as strict_error:
        validate_comparisons(rejected, packet, fixture['workspace'], records)
    strict_attempt = {'proposal': rejected, 'validation_errors': [
        {**error, 'index': 0} for error in strict_error.value.errors]}
    strict_attempt['context_quote_hints'] = context_quote_hints(strict_attempt, original['evidence_excerpts'])
    assert strict_attempt['context_quote_hints']
    retry = correction_source_view(strict_attempt, original)
    assert retry['source_selection']['scope'] == 'context_quote_correction'
    assert all(value == original['evidence_excerpts'][key] for key, value in retry['evidence_excerpts'].items())
    assert result['status'] == 'partial' and llm.chat.call_count == 1
    assert result['extraction_attempts'][0]['proposal'] == rejected
    _assert_reference_only_numbers(result['comparisons'][0])
    _assert_context_quote_quarantined(result['comparisons'][0], 'reference', 'reference.context_quotes.split',
        rejected['comparisons'][0]['reference']['context_quotes']['split'])
    assert result['metric_records'][-1]['value'] == 1.0
    assert (packet, fixture['proposal'], rejected, _comparison_source_bytes(fixture)) == before


_CITATION_CONTEXT_CASES = [
    ('We use at most 7 runs.', '7 runs', 7, 'unknown'),
    ('We do not use 7 runs.', '7 runs', 7, 'unknown'),
    ('7 runs were not performed.', '7 runs', 7, 'unknown'),
    ('We plan 7 runs.', '7 runs', 7, 'unknown'),
    ('We use 7 runs or fewer.', '7 runs', 7, 'unknown'),
    ('We use 1,007 runs.', '7 runs', 7, 'unknown'),
    ('We use runs: 70.', 'runs: 7', 7, 'unknown'),
    ('We use runs: 7/10.', 'runs: 7', 7, 'unknown'),
    ('We use 7 runstats.', '7 runs', 7, 'unknown'),
    ('We report results over 7 runs.', '7 runs', 7, 'verified'),
    ('We use at most 200 epochs. We report results over 7 runs.', '7 runs', 7, 'verified'),
    ('We use at most 7 runs. Other experiments use 7 runs.', '7 runs', 7, 'unknown'),
    ('We use at most 7 runs. Other experiments use 7 runs.', 'Other experiments use 7 runs.', 7, 'verified'),
]

@pytest.mark.parametrize('side', ['reference', 'actual_context'])
@pytest.mark.parametrize('statement,quote,count,status', _CITATION_CONTEXT_CASES)
def test_citation_crop_cannot_hide_run_count_boundary(sources, side, statement, quote, count, status):
    fixture, packet, records, payload = sources
    node = payload['comparisons'][0][side]
    node.update(runs=count, context_quotes={'runs': quote})
    node['citations'].append('run_count')
    if side == 'reference':
        page = packet['pdf']['pages'][-1]
        page['text'] += '\n' + statement
        page['sha256'] = hashlib.sha256(page['text'].encode()).hexdigest()
        citation = {'id': 'run_count', 'source': 'pdf', 'page': page['page'], 'quote': quote}
    else:
        source = packet['repository']['files']['README.md']
        source['text'] += '\n' + statement
        raw = source['text'].encode()
        source.update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        (fixture['workspace'] / 'README.md').write_bytes(raw)
        packet['file_inventory']['README.md'].update(sha256=source['sha256'], bytes=len(raw))
        citation = {'id': 'run_count', 'source': 'repository', 'path': 'README.md', 'quote': quote}
    citation['source_texts'] = {'run_count': quote}
    payload['source_texts'] = {'run_count': quote}
    payload['citations'].append(citation)
    from copy import deepcopy
    before = deepcopy(payload)
    rows, accepted_citations = validate_comparisons(payload, packet, fixture['workspace'], records)
    accepted = rows[0]['reference' if side == 'reference' else 'actual']
    assert accepted['field_evidence']['runs']['status'] == status

    assert payload == before
    accepted_citation = next(item for item in accepted_citations if item['id'] == 'run_count')
    assert accepted_citation['quote'] == quote
    assert 'source_texts' not in accepted_citation

@pytest.mark.parametrize('side', ['reference', 'actual_context'])
def test_selected_excerpt_boundary_keeps_original_qualifier(sources, side):
    from src.discovered_repository_plan import _planning_excerpts
    fixture, packet, records, payload = sources
    node = payload['comparisons'][0][side]
    node.update(runs=7, context_quotes={'runs': '7 runs'})
    node['citations'].append('run_count')
    if side == 'reference':
        original = packet['pdf']['pages'][-1]
    else:
        original = packet['repository']['files']['README.md']
    # Force the second selectable excerpt to begin immediately after "at most".
    original['text'] = original['text'].rstrip() + '. '
    original['text'] += 'x' * (5000 - len(original['text']) - len(' at most ')) + ' at most 7 runs. End.' + 'x' * 1200
    raw = original['text'].encode()
    original.update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    if side == 'actual_context':
        (fixture['workspace'] / 'README.md').write_bytes(raw)
        packet['file_inventory']['README.md'].update(sha256=original['sha256'], bytes=len(raw))
    excerpts = _planning_excerpts(packet)
    expected_source = 'pdf' if side == 'reference' else 'repository'
    identifier = next(key for key, ref in excerpts.items()
                      if ref['source'] == expected_source and ref['quote'].startswith('7 runs'))
    payload['citations'].append({'id': 'run_count', 'evidence_id': identifier})
    rows, _ = validate_comparisons(payload, packet, fixture['workspace'], records)
    accepted = rows[0]['reference' if side == 'reference' else 'actual']
    assert accepted['field_evidence']['runs']['status'] == 'unknown'


@pytest.mark.parametrize('field',['unit','aggregation'])
@pytest.mark.parametrize('definition,kind',[('95% confidence interval','confidence_interval'),('standard error','standard_error')])
def test_metric_caption_uncertainty_is_kept_without_redundant_uncertainty_quote(sources,field,definition,kind):
    caption=f'Test accuracy (%) with {definition}, in a single run.'
    fixture,packet,records,payload=_replace_comparison_table(sources,'Method SignGrid OtherGrid',
        'Signal Linear test 100.0 ±0.1 98.0 ±0.2',caption)
    payload['comparisons'][0]['reference'].update(std=0.1,context_quotes={field:caption})
    rows,_=validate_comparisons(payload,packet,fixture['workspace'],records)
    reference=rows[0]['reference']
    assert reference.get('std') is None
    assert reference['reported_uncertainty']==0.1
    assert reference['uncertainty_kind']==kind
    assert reference['uncertainty_source']['quote']==caption
    assert reference.get('confidence_level')==(95 if kind=='confidence_interval' else None)
    assert any('误差类型' in item for item in rows[0]['limitations'])
