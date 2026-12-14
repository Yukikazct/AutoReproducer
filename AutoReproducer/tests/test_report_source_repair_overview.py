"""Compatibility reruns remain visible when investigation is disabled."""
from copy import deepcopy
import json

import pytest

from src.agents.report_generator import ReportGeneratorAgent
from src.report_revisions import needs_report_upgrade, regenerate_report
from src.report_view_model import build_report_view_model


def repaired_result():
    execution = {'mode': 'repository', 'success': True, 'executed': True,
                 'final': {'id': 'train', 'executed': True, 'stage': 'full',
                           'exit_code': 0, 'success': True,
                           'stdout': 'Test accuracy: 0.81'}}
    return {'state': 'COMPLETED', 'data': {
        'paper_info': {'title': 'A source-bound experiment'},
        'execution': deepcopy(execution),
        'validation': {'status': 'patched_author_code_completed',
                       'source_modified': True, 'paper_metrics_verified': False,
                       'is_reproduced': None},
        'source_repair': {'requested': True, 'status': 'succeeded',
                          'editable': ['utils/process.py'],
                          'attempts': [{'round': 1, 'status': 'succeeded',
                                        'reason': 'Move a removed public import.',
                                        'execution': execution}]}}}


def test_source_only_repair_is_reported_without_upgrading_scientific_acceptance():
    result = repaired_result()
    before = deepcopy(result)
    view = build_report_view_model(result['data'])
    assert '原命令重跑完成，兼容修复已验证' in view['answers']['recovery']
    assert '1 轮补丁尝试、1 轮实际重跑' in view['answers']['recovery']
    assert view['recovery_recorded'] is True
    assert view['recovery_contributions'] == []
    assert view['conclusion']['independent']['status'] != 'verified'
    assert view['conclusion']['is_reproduced'] is None
    assert result == before


def test_disabled_investigation_does_not_hide_compatibility_repair():
    data = repaired_result()['data']
    data['intelligent_recovery'] = {'enabled': False}
    answer = build_report_view_model(data)['answers']['recovery']
    assert '本次未启用智能恢复' in answer
    assert '兼容性源码修复：原命令重跑完成，兼容修复已验证' in answer


def test_inapplicable_repair_does_not_suggest_a_missing_execution_record():
    data = repaired_result()['data']
    data['source_repair'].update(status='not_applicable', attempts=[])
    answer = build_report_view_model(data)['answers']['recovery']
    assert '本次不适用' in answer
    assert '0 轮补丁尝试、0 轮实际重跑' in answer
    assert '兼容修复已验证' not in answer


@pytest.mark.parametrize('mutation', ['missing_execution', 'not_executed', 'failed',
                                      'cancelled', 'cleanup_unconfirmed', 'required_failed',
                                      'outer_execution_failed'])
def test_success_label_cannot_replace_successful_final_rerun(mutation):
    data = repaired_result()['data']
    attempt = data['source_repair']['attempts'][0]
    candidate = attempt['execution']
    if mutation == 'missing_execution':
        attempt.pop('execution')
    elif mutation == 'not_executed':
        candidate['executed'] = candidate['final']['executed'] = False
    elif mutation == 'failed':
        candidate['success'] = False
        candidate['final'].update(exit_code=1, success=False)
    elif mutation == 'cancelled':
        candidate['final']['cancelled'] = True
    elif mutation == 'cleanup_unconfirmed':
        candidate['process_cleanup_confirmed'] = False
    elif mutation == 'required_failed':
        candidate['steps'] = [{'id': 'preprocess', 'required': True, 'success': False, 'exit_code': 1}]
    else:
        data['execution']['final'].update(exit_code=1, success=False)
    answer = build_report_view_model(data)['answers']['recovery']
    assert '完成证据不足' in answer
    assert '兼容修复已验证' not in answer


def test_latest_failed_attempt_is_not_hidden_by_previous_success():
    data = repaired_result()['data']
    repair = data['source_repair']
    failed = deepcopy(repair['attempts'][0])
    failed.update(round=2, status='failed')
    failed['execution']['final'].update(exit_code=1, success=False)
    repair['attempts'].append(failed)
    repair['status'] = 'failed'
    answer = build_report_view_model(data)['answers']['recovery']
    assert '未解决执行失败' in answer
    assert '2 轮补丁尝试、2 轮实际重跑' in answer
    assert '兼容修复已验证' not in answer


def test_compatibility_attempts_are_not_added_to_the_investigation_ledger():
    data = repaired_result()['data']
    data['intelligent_recovery'] = {'enabled': True, 'actions': [
        {'id': 'patch', 'kind': 'apply_patch', 'status': 'verified',
         'execution': {'status': 'completed', 'original_command_rerun': True},
         'verification': {'success': True}}]}
    view = build_report_view_model(data)
    assert len(view['recovery_contributions']) == 1
    assert view['collaboration']['actions_executed'] == 1
    assert '实际执行 1 项恢复动作' in view['answers']['recovery']
    assert '1 轮补丁尝试、1 轮实际重跑' in view['answers']['recovery']


def test_v6_history_offers_upgrade_and_preserves_original_evidence(tmp_path):
    result = repaired_result()
    original_report = '<!-- autoreproducer-report-format: 6 -->\nOld report'
    path = tmp_path / 'report.md'
    path.write_text(original_report, encoding='utf-8')
    result['data'].update(report=original_report, report_path=str(path))
    result_before = deepcopy(result)
    assert needs_report_upgrade(result)
    regenerated = regenerate_report(result, data_root=tmp_path)
    assert '兼容修复已验证' in regenerated['data']['report']
    assert not needs_report_upgrade(regenerated)
    assert path.read_text('utf-8') == original_report
    assert result == result_before


def test_report_summary_redacts_credentials_in_repair_details(tmp_path):
    result = repaired_result()
    result['data']['source_repair']['attempts'][0]['reason'] = 'Bearer abcdefghijklmnopqrstuvwxyz012345'
    report = ReportGeneratorAgent.build_report(result['data'], report_path=tmp_path / 'report.md')
    assert '自动修复解决了什么' in report and '兼容修复已验证' in report
    assert 'abcdefghijklmnopqrstuvwxyz012345' not in json.dumps(build_report_view_model(result['data']))
