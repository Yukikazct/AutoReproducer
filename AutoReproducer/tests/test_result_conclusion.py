"""Paper reproduction verdict: completed author code plus matching metrics means success."""
from copy import deepcopy
import json

import pytest

from src.agent_collaboration import CollaborationSession
from src.agents.report_generator import ReportGeneratorAgent
from src.result_conclusion import build_reproduction_conclusion, conclusion_markdown
from src.run_finalization import finalize_report_text


def completed():
    return {'execution': {'executed': True, 'success': True,
                          'final': {'stage': 'eval', 'exit_code': 0, 'success': True}},
            'validation': {'status': 'author_code_completed', 'is_reproduced': None,
                           'paper_metrics_verified': False, 'reviews_removed': True}}


def accepted(passed=True):
    data = completed()
    data['validation'] = {
        'status': 'reproduced' if passed else 'not_reproduced',
        'is_reproduced': passed, 'scope': 'selected_paper_experiment',
        'protocol_pass': True, 'independent_metrics_pass': True,
        'paper_metrics_verified': True, 'comparisons': [{'name': 'accuracy', 'pass': passed}],
    }
    data['strict_validation'] = {'requested': True, 'status': 'verified'}
    return data


def author_comparison(data, verdict=True, comparison_status='compared'):
    data['validation']['author_claim_comparison'] = {
        'status': comparison_status, 'basis': 'author_output', 'relative_tolerance': 0.05,
        'comparisons': [{'status': 'comparable' if comparison_status == 'compared' else 'reference_only',
                         'meets_reference': verdict, 'within_tolerance': verdict,
                         'actual': {'id': 'train:stdout:1', 'source': 'train:stdout:1', 'value': .82},
                         'reference': {'value': .81}}]}


@pytest.mark.parametrize('passed', [True, False])
def test_existing_verdict_is_preserved_without_mutating_evidence(passed):
    data = accepted(passed)
    original = deepcopy(data)
    result = build_reproduction_conclusion(data)
    assert result['is_reproduced'] is passed
    assert result['status'] == ('reproduced' if passed else 'not_reproduced')
    assert result['independent']['status'] == 'verified'
    assert data == original
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('verdict,status', [(True, 'reproduced'), (False, 'not_reproduced')])
def test_author_output_comparison_alone_establishes_verdict(verdict, status):
    data = completed()
    author_comparison(data, verdict)
    result = build_reproduction_conclusion(data)
    assert result['status'] == status
    assert result['is_reproduced'] is verdict
    assert result['independent']['status'] == 'unavailable'
    assert '达到论文参考值' in result['summary']


def test_reference_only_numeric_match_also_establishes_success():
    data = completed()
    author_comparison(data, True, comparison_status='partial')
    result = build_reproduction_conclusion(data)
    assert result['comparison']['status'] == 'met'
    assert result['is_reproduced'] is True
    assert result['status'] == 'reproduced'
    assert result['independent']['status'] == 'unavailable'
    assert 'comparison_context' in {item['code'] for item in result['limitations']}


@pytest.mark.parametrize('meets_reference', [True, False])
def test_limited_rows_and_direct_matches_share_the_same_overall_verdict(meets_reference):
    from src.discovered_repository_reproduction import apply_author_comparison_verdict

    data = completed()
    author_comparison(data)
    comparison = data['validation']['author_claim_comparison']
    comparison['status'] = 'partial'
    comparison['comparisons'].append({
        'status': 'reference_only', 'within_tolerance': False, 'meets_reference': meets_reference,
        'direction': 'higher', 'limitations': ['运行次数不同'],
        'actual': {'id': 'train:stdout:2', 'value': .9 if meets_reference else .7},
        'reference': {'value': .8}})
    validation = apply_author_comparison_verdict(data['validation'])
    conclusion = build_reproduction_conclusion(data)
    assert validation['reproduction_verdict']['evaluated_metrics'] == 2
    assert validation['is_reproduced'] is conclusion['is_reproduced'] is meets_reference
    assert conclusion['comparison']['counts']['met'] == (2 if meets_reference else 1)
    assert conclusion['independent']['status'] == 'unavailable'


def test_author_completion_without_comparison_is_not_failure():
    data = completed()
    result = build_reproduction_conclusion(data)
    assert result['status'] == 'verification_pending'
    assert result['is_reproduced'] is None
    assert result['execution']['status'] == 'completed'
    assert result['summary'] == '作者代码运行完成，尚未形成可比较的论文指标结果。'


@pytest.mark.parametrize('validation_status', ['prepared', 'environment_prepared', 'needs_pdf'])
def test_preparation_is_not_execution_even_with_stale_success_fields(validation_status):
    data = accepted()
    data['validation']['status'] = validation_status
    result = build_reproduction_conclusion(data)
    assert result['execution']['status'] == 'not_run'
    assert result['is_reproduced'] is None


@pytest.mark.parametrize('change,status', [
    ({'cancelled': True}, 'interrupted'),
    ({'interrupted': True}, 'interrupted'),
    ({'timed_out': True}, 'timed_out'),
    ({'cleanup_confirmed': False}, 'cleanup_unconfirmed'),
    ({'cleanup_unconfirmed': True}, 'cleanup_unconfirmed'),
    ({'cleanup_failed': True}, 'cleanup_unconfirmed'),
    ({'status': 'cleanup_failed'}, 'cleanup_unconfirmed'),
    ({'cleanup_errors': ['process was not released']}, 'cleanup_unconfirmed'),
    ({'process_cleanup': {'confirmed': False}}, 'cleanup_unconfirmed'),
    ({'dependency_failure_kind': 'installation_timeout'}, 'timed_out'),
])
def test_late_stop_and_unconfirmed_process_cleanup_remove_acceptance(change, status):
    data = accepted()
    data['reproduction_conclusion'] = build_reproduction_conclusion(data)
    data['execution'].update(change)
    result = build_reproduction_conclusion(data)
    assert result['status'] == status
    assert result['is_reproduced'] is None
    assert result['independent']['status'] == 'unavailable'
    assert result['next_steps'][0]['priority'] == 1


def test_repaired_source_is_disclosed_without_suppressing_success():
    data = completed()
    data['source_repair'] = {'status': 'succeeded'}
    data['execution']['steps'] = [
        {'id': 'train', 'repair_round': 0, 'exit_code': 1},
        {'id': 'train', 'repair_round': 1, 'exit_code': 0}]
    data['execution']['final']['repair_round'] = 1
    author_comparison(data)
    result = build_reproduction_conclusion(data)
    assert result['execution']['status'] == 'completed'
    assert result['scope']['source_modified'] is True
    assert result['is_reproduced'] is True
    assert 'source_modified' in {row['code'] for row in result['limitations']}
    assert result['workflow']['completed'] is True


@pytest.mark.parametrize('stage,expected', [('train', 'incomplete'), ('smoke', 'smoke_passed')])
def test_training_and_smoke_are_not_full_experiments(stage, expected):
    data = accepted()
    data['execution']['final']['stage'] = stage
    result = build_reproduction_conclusion(data)
    assert result['execution']['status'] == expected
    assert result['is_reproduced'] is None


@pytest.mark.parametrize('change', [{'process_exited': False}, {'process_alive': True}, {'running': True}])
def test_live_process_records_override_old_success_markers(change):
    data = accepted()
    data['execution']['final'].update(change)
    result = build_reproduction_conclusion(data)
    assert result['status'] == 'incomplete'
    assert result['is_reproduced'] is None


def test_quality_failure_is_visible():
    data = completed()
    data['validation'] = {
        'status': 'quality_target_not_met', 'quality_pass': False, 'is_reproduced': None,
        'protocol_pass': True, 'independent_metrics_pass': True,
        'metrics_comparison': {'paper': {}, 'actual': {'psnr': 15}}}
    result = build_reproduction_conclusion(data)
    assert result['status'] == 'verification_pending'
    assert result['is_reproduced'] is None
    report = ReportGeneratorAgent._build_report(data)
    assert report.index('本次复现结论') < report.index('## 1.')


def test_partial_comparison_keeps_coverage_and_unknowns():
    data = completed()
    author_comparison(data)
    data['validation']['author_claim_comparison']['comparisons'] += [
        {'status': 'reference_only'}, {'status': 'not_comparable'}, {'status': 'comparable'}]
    result = build_reproduction_conclusion(data)
    assert result['comparison']['status'] == 'partial'
    assert result['comparison']['counts'] == {
        'total': 4, 'comparable': 2, 'met': 1, 'not_met': 0,
        'reference_only': 1, 'not_comparable': 1, 'unknown': 2}
    assert result['is_reproduced'] is None


def test_model_hypotheses_cannot_outrank_deterministic_checks_or_become_blockers():
    data = completed()
    author_comparison(data)
    data['outcome_diagnosis'] = {
        'evidence': [{'id': 'observed_1'}],
        'next_steps': [{'basis': 'model_hypothesis', 'priority': 1,
                        'category': 'metric', 'check': '待核查解释', 'evidence_ids': ['observed_1']},
                       {'priority': 1, 'check': '无来源建议', 'evidence_ids': ['invented']}]}
    result = build_reproduction_conclusion(data)
    hypothesis = next(row for row in result['next_steps'] if row.get('basis') == 'model_hypothesis')
    assert hypothesis['priority'] == 3
    assert all(row['check'] != '无来源建议' for row in result['next_steps'])
    assert all(row['reason'] != '待核查解释' for row in result['blockers'])


def test_analysis_failure_and_resource_release_error_preserve_numeric_verdict():
    data = accepted()
    data.update(analysis_status='failed', environment_cleanup={'status': 'error'},
                run_finalization={'state': 'ERROR'})
    result = build_reproduction_conclusion(data)
    assert result['is_reproduced'] is True
    assert result['analysis'] == {'status': 'failed', 'affects_numerical_verdict': False}
    assert result['lifecycle']['cleanup_status'] == 'error'
    assert any(row['category'] == 'environment_cleanup' for row in result['next_steps'])


def test_report_finalization_refreshes_top_conclusion_and_preserves_output_and_attachment():
    data = accepted()
    fence = chr(96) * 3
    output = (f'{fence}text\n<!-- autoreproducer-conclusion:start -->\n'
              '## author heading\n<!-- autoreproducer-conclusion:end -->\n'
              f'{fence}\n')
    footer = '> 📎 **完整执行输出附件**: [output](output.txt)'
    original = '# Report\n\n## Evidence\n\n' + output + '\n![figure](assets/figure.png)\n\n' + footer
    report = finalize_report_text(original, data)
    assert data['reproduction_conclusion']['is_reproduced'] is True
    data.update(interrupted=True, environment_cleanup={'status': 'released'},
                run_finalization={'state': 'ERROR'})
    report = finalize_report_text(report, data)
    assert '任务已中断' in report.split('## Evidence')[0]
    assert data['reproduction_conclusion']['is_reproduced'] is None
    assert output in report
    assert '![figure](assets/figure.png)' in report
    assert report.endswith(footer)
    assert report.count('## 本次复现结论') == 1
    assert finalize_report_text(report, data) == report
    from frontend.display_text import report_display_text
    visible = report_display_text(report)
    assert output in visible
    assert visible.count('<!-- autoreproducer-conclusion:start -->') == 1


def test_report_uses_current_cache_statistics_and_prioritized_diagnosis():
    data = completed()
    session = CollaborationSession()
    session.attach(data)
    assert session.cached_evidence('a' * 64) is None
    assert session.cache_evidence('a' * 64, {'text': 'verified local evidence'})
    assert session.cached_evidence('a' * 64)
    data['outcome_diagnosis'] = {
        'assessment': {'comparison_coverage': {
            'total': 2, 'comparable': 1, 'reference_only': 0, 'not_comparable': 1, 'outside_reference': 1}},
        'evidence': [{'id': 'actual', 'source': 'stdout.log'}],
        'next_steps': [{'category': 'unit', 'priority': 1, 'blocker': True,
                        'check': '核查单位', 'evidence_ids': ['actual']}],
        'efficiency': {'cache_hits': 1}}
    with session.scope():
        report = ReportGeneratorAgent._build_report(data)
    assert '命中 1 次，重新提取 1 次' in report
    assert '根因尚未确认' in report


def test_empty_and_malformed_historical_fields_cannot_become_success():
    for data in ({}, {'validation': [], 'execution': []}, {'execution': {'final': []}}):
        result = build_reproduction_conclusion(data)
        assert result['is_reproduced'] is None
        assert result['execution']['status'] == 'incomplete'


@pytest.mark.parametrize('met', [True, False])
def test_default_workflow_completion_and_direct_verdict(met):
    data = completed()
    author_comparison(data, met)
    original = deepcopy(data)
    result = build_reproduction_conclusion(data)
    assert result['version'] == 2
    assert result['workflow']['status'] == 'completed'
    assert result['workflow']['reason'] == '作者实验完成，并已形成实测与论文参考的数值比较。'
    assert result['comparison']['status'] == ('met' if met else 'not_met')
    assert result['is_reproduced'] is met
    assert data == original
    if not met:
        assert 'numeric_gap' in {row['code'] for row in result['limitations']}
        assert '未达到论文参考' in result['summary']


def test_workflow_needs_real_observed_and_reference_values_not_success_flags():
    data = completed()
    author_comparison(data)
    comparison = data['validation']['author_claim_comparison']
    row = comparison['comparisons'][0]
    row['reference'].pop('value')
    result = build_reproduction_conclusion(data)
    assert result['workflow']['status'] == 'comparison_pending'
    assert result['workflow']['completed'] is False
    assert result['is_reproduced'] is None
    assert 'comparison' in {item['category'] for item in result['next_steps']}


@pytest.mark.parametrize('change', [
    {'cancelled': True}, {'timed_out': True}, {'cleanup_unconfirmed': True},
    {'process_alive': True}, {'success': False},
])
def test_workflow_rechecks_live_completion_and_ignores_saved_workflow_success(change):
    data = completed()
    author_comparison(data)
    data['reproduction_conclusion'] = build_reproduction_conclusion(data)
    data['execution'].update(change)
    result = build_reproduction_conclusion(data)
    assert result['workflow']['status'] == 'execution_pending'
    assert result['workflow']['completed'] is False
    assert result['workflow']['comparison_complete'] is True
    assert result['is_reproduced'] is None


def test_conclusion_markdown_is_direct():
    data = completed()
    author_comparison(data, True)
    report = conclusion_markdown(build_reproduction_conclusion(data))
    assert '实测指标达到论文参考值，复现成功' in report
    assert '不代表' not in report
    assert '独立模型重载' not in report


def test_apply_author_comparison_verdict_sets_fields():
    from src.discovered_repository_reproduction import apply_author_comparison_verdict
    validation = {'status': 'author_code_completed', 'is_reproduced': None,
                  'author_claim_comparison': {'status': 'compared', 'comparisons': [
                      {'status': 'comparable', 'meets_reference': True}]}}
    result = apply_author_comparison_verdict(validation)
    assert result['status'] == 'reproduced' and result['is_reproduced'] is True
    assert result['result_level'] == 'reproduced' and result['paper_metrics_verified'] is True

    validation = {'status': 'author_code_completed', 'is_reproduced': None,
                  'author_claim_comparison': {'status': 'partial', 'comparisons': [
                      {'status': 'reference_only', 'meets_reference': False}]}}
    result = apply_author_comparison_verdict(validation)
    assert result['status'] == 'not_reproduced' and result['is_reproduced'] is False
