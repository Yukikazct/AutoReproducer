"""Build the reproduction verdict from execution and paper-metric comparison."""
import math

from src.author_claim_comparison import _redact_text
from src.execution_safety import cleanup_is_unconfirmed


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _text(value, limit=700):
    return _redact_text(value, '')[:limit] if isinstance(value, str) else ''


def _rows(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _workflow_level(validation, execution_level, execution):
    comparison = _mapping(validation.get('author_claim_comparison'))
    rows = _rows(comparison.get('comparisons'))
    compared = 0
    if comparison:
        if comparison.get('status') in {'compared', 'partial'}:
            for row in rows:
                actual, reference = _mapping(row.get('actual')), _mapping(row.get('reference'))
                if (row.get('status') in {'comparable', 'reference_only'}
                        and _finite(actual.get('value')) and _finite(reference.get('value'))
                        and (_text(actual.get('source')) or _text(actual.get('id')))):
                    compared += 1
    elif (validation.get('status') in {'reproduced', 'not_reproduced', 'reference_not_met', 'inconclusive'}
          and not validation.get('invalid_metrics')
          and not _mapping(validation.get('validation')).get('invalid_metrics')
          and not _mapping(validation.get('validation')).get('missing_metrics')):
        rows = _rows(validation.get('comparisons'))
        compared = sum(_finite(row.get('actual')) and _finite(row.get('reference')) for row in rows)
        if not rows:
            values = _mapping(validation.get('metrics_comparison'))
            paper, actual = _mapping(values.get('paper')), _mapping(values.get('actual'))
            rows = [{'reference': value, 'actual': actual.get(name)} for name, value in paper.items()]
            compared = sum(_finite(row['reference']) and _finite(row['actual']) for row in rows)
    substitute = (execution.get('best_effort') is True or execution.get('fallback_used') is True
                  or validation.get('status') == 'best_effort')
    execution_complete = execution_level['status'] == 'completed' and not substitute
    comparison_complete = compared > 0
    completed = execution_complete and comparison_complete
    state = 'completed' if completed else 'comparison_pending' if execution_complete else 'execution_pending'
    label = {'completed': '作者实验与论文指标比较已完成',
             'comparison_pending': '作者实验已完成，等待论文指标比较',
             'execution_pending': '等待完整作者实验'}[state]
    return {'standard': 'author_execution_and_metric_comparison', 'status': state,
            'label': label, 'completed': completed, 'execution_complete': execution_complete,
            'comparison_complete': comparison_complete, 'compared_metrics': compared,
            'pending_metrics': max(0, len(rows) - compared),
            'reason': ('作者实验完成，并已形成实测与论文参考的数值比较。' if completed
                       else '作者实验已完成，尚无实测与论文参考的数值比较。' if execution_complete
                       else '作者实验尚未完整执行。')}


def _assessment_level(validation):
    assessment = _mapping(validation.get('reproduction_assessment'))
    labels = {'reproduced': 'AI 评估：复现成功', 'partially_reproduced': 'AI 评估：部分复现',
              'not_reproduced': 'AI 评估：未复现', 'insufficient_evidence': 'AI 评估：证据不足'}
    verdict = assessment.get('verdict')
    complete = assessment.get('status') == 'completed' and isinstance(verdict, str) and verdict in labels
    return {'status': 'completed' if complete else 'unavailable' if assessment else 'not_recorded',
            'verdict': verdict if complete else None,
            'label': labels[verdict] if complete else 'AI 评估尚未完成',
            'reason': _text(assessment.get('reason')),
            'evidence_paths': ['validation.reproduction_assessment']}


def _current_records(execution):
    history = _rows(execution.get('steps') or execution.get('stages'))
    final = (_mapping(execution.get('final')) or (history[-1] if history else {})
             or _mapping(execution.get('execution')))
    if final.get('repair_round') is not None:
        history = [row for row in history if row.get('repair_round') == final['repair_round']]
    current = {}
    for index, row in enumerate(history):
        key = row.get('id') or row.get('stage')
        current[key if isinstance(key, str) else index] = row
    return [execution, final, _mapping(execution.get('execution')),
            *[row for row in current.values() if row.get('required') is not False]]


def _execution_level(data, validation, execution):
    # The worker keeps its interruption flag for cancellation recovery. Training
    # and comparison already finished before the optional study could start.
    if (data.get('interrupted') is True and data.get('repository_executed') is True
            and validation.get('execution_status') == 'author_code_completed'
            and _mapping(data.get('optimization')).get('status') == 'interrupted'):
        data = {**data, 'interrupted': False}
    records = [data, validation, *_current_records(execution),
               _mapping(execution.get('effective_env_config')),
               _mapping(data.get('intelligent_recovery'))]
    for key, label in (('cancelled', '已取消'), ('interrupted', '已中断'), ('timed_out', '已超时')):
        code = 124 if key == 'timed_out' else 130
        if any(row.get(key) is True or row.get('status') == key
               or row.get('exit_code') == code
               or (key == 'timed_out' and row.get('dependency_failure_kind') == 'installation_timeout')
               for row in records):
            return {'status': 'timed_out' if key == 'timed_out' else 'interrupted',
                    'label': label, 'reason': '执行被中断，已保留现有记录。'}
    if cleanup_is_unconfirmed(records):
        return {'status': 'cleanup_unconfirmed', 'label': '进程清理未确认',
                'reason': '所属进程清理尚未确认。'}
    if any(row.get('process_exited') is False or row.get('process_alive') is True
           or row.get('running') is True for row in records):
        return {'status': 'incomplete', 'label': '执行尚未结束',
                'reason': '仍有进程运行或未退出。'}
    status = validation.get('status')
    if status == 'mock_demo' or execution.get('mock_mode') is True:
        return {'status': 'mock_demo', 'label': '模拟流程', 'reason': '本记录没有执行真实论文实验。'}
    if status in {'prepared', 'environment_prepared', 'environment_ready', 'needs_pdf',
                  'insufficient_evidence', 'not_runnable', 'analysis_failed'}:
        return {'status': 'not_run', 'label': '尚未执行实验',
                'reason': _text(validation.get('reason')) or '尚未执行实验。'}
    if status == 'smoke_passed' or validation.get('execution_status') == 'smoke_passed':
        return {'status': 'smoke_passed', 'label': '仅冒烟通过', 'reason': '尚无完整实验完成记录。'}
    if status == 'execution_incomplete' or validation.get('execution_status') == 'incomplete':
        return {'status': 'incomplete', 'label': '完成证据不足', 'reason': '权威核验记录未确认完整执行。'}
    if execution.get('executed') is False and status != 'execution_failed':
        return {'status': 'not_run', 'label': '尚未执行实验', 'reason': '执行记录明确标注本次未运行。'}
    # Reuse the existing executor-level interpretation, including required
    # steps and replaced repair rounds, rather than deriving success from logs.
    from src.agents.result_validator import ResultValidatorAgent
    try:
        observed, _ = ResultValidatorAgent._execution_state(execution)
    except (AttributeError, TypeError, ValueError):
        observed = 'incomplete'  # Malformed historical evidence cannot supply completion.
    if status == 'execution_failed' or validation.get('execution_status') == 'failed' or observed == 'failed':
        return {'status': 'failed', 'label': '执行失败',
                'reason': _text(validation.get('reason')) or '至少一个当前必需执行步骤未正常结束。'}
    if observed == 'smoke_passed':
        return {'status': 'smoke_passed', 'label': '仅冒烟通过', 'reason': '最终记录仅覆盖冒烟检查。'}
    if observed == 'experiment_completed':
        return {'status': 'completed', 'label': '已完成运行',
                'reason': '完整执行步骤均已正常结束。'}
    return {'status': 'incomplete', 'label': '完成证据不足',
            'reason': '缺少最终正常结束或完整必需步骤记录；不据此判定论文数值失败。'}


def _comparison_level(validation):
    comparison = _mapping(validation.get('author_claim_comparison'))
    rows = _rows(comparison.get('comparisons'))
    counts = {'total': len(rows), 'comparable': 0, 'met': 0, 'not_met': 0,
              'reference_only': 0, 'not_comparable': 0, 'unknown': 0}
    if comparison:
        for row in rows:
            state = row.get('status')
            verdict = row.get('meets_reference')
            if type(verdict) is not bool:
                verdict = row.get('within_tolerance')
            if state == 'comparable':
                counts['comparable'] += 1
            elif state == 'reference_only':
                counts['reference_only'] += 1
            elif state == 'not_comparable':
                counts['not_comparable'] += 1
            if state in {'comparable', 'reference_only'}:
                actual, reference = _mapping(row.get('actual')), _mapping(row.get('reference'))
                if (type(verdict) is bool and _finite(actual.get('value'))
                        and _finite(reference.get('value'))):
                    counts['met' if verdict else 'not_met'] += 1
                else:
                    counts['unknown'] += 1
            elif state not in {'not_comparable'}:
                counts['unknown'] += 1
        evaluated = counts['met'] + counts['not_met']
        complete = (bool(rows) and comparison.get('status') in {'compared', 'partial'}
                    and evaluated == counts['total'] and not counts['unknown']
                    and not comparison.get('validation_errors'))
        state = ('not_met' if counts['not_met'] else 'met') if complete else (
            'partial' if evaluated else 'reference_only' if rows else 'unavailable')
        return {'status': state,
                'label': {'met': '实测指标达到论文参考值', 'not_met': '实测指标未达到论文参考值',
                          'partial': '部分指标已与论文参考值比较', 'reference_only': '仅有论文参考值',
                          'unavailable': '暂无可用论文指标配对'}[state],
                'reason': _text(comparison.get('reason')) or '按作者实测输出与论文参考值比较。',
                'basis': comparison.get('basis') if comparison.get('basis') in
                         {'author_output', 'patched_author_output'} else 'author_output',
                'counts': counts, 'evidence_paths': ['validation.author_claim_comparison']}
    inner = _mapping(validation.get('validation'))
    values = _mapping(validation.get('metrics_comparison'))
    independent_rows = _rows(validation.get('comparisons'))
    state = 'unavailable'
    if (validation.get('status') in {'reproduced', 'not_reproduced', 'reference_not_met', 'inconclusive'}
            and not inner.get('missing_metrics') and not inner.get('invalid_metrics')):
        verdict = inner.get('metrics_within_tolerance')
        if type(verdict) is not bool:
            verdict = validation.get('is_reproduced')
        if type(verdict) is bool and (values.get('paper') or independent_rows):
            state = 'met' if verdict else 'not_met'
            counts['total'] = len(independent_rows) or len(_mapping(values.get('paper')))
            counts['comparable'] = counts['total']
            if independent_rows and all(type(row.get('pass')) is bool for row in independent_rows):
                counts['met'] = sum(row['pass'] for row in independent_rows)
                counts['not_met'] = counts['total'] - counts['met']
                if bool(counts['not_met']) is verdict:
                    state = 'unavailable'
            elif verdict:
                counts['met'] = counts['total']
            else:
                counts['unknown'] = counts['total']
    return {'status': state,
            'label': {'met': '实测指标达到论文参考值', 'not_met': '实测指标未达到论文参考值',
                      'unavailable': '暂无论文指标比较'}[state],
            'reason': _text(validation.get('reason')) if state != 'unavailable' else '暂无论文指标比较。',
            'basis': 'validated_metrics' if state != 'unavailable' else 'unavailable',
            'counts': counts, 'evidence_paths': ['validation.metrics_comparison', 'validation.comparisons']}


def build_reproduction_conclusion(data):
    """Build a fresh conclusion: code completion plus matching metrics means success."""
    data = _mapping(data)
    validation, execution = _mapping(data.get('validation')), _mapping(data.get('execution'))
    strict = _mapping(data.get('strict_validation'))
    strict_requested = strict.get('requested') is True
    execution_level = _execution_level(data, validation, execution)
    comparison = _comparison_level(validation)
    workflow = _workflow_level(validation, execution_level, execution)
    assessment = _assessment_level(validation)
    modified = (validation.get('source_modified') is True
                or _mapping(data.get('source_repair')).get('status') == 'succeeded'
                or data.get('execution_source') == 'patched_author_repository')
    scope = _text(validation.get('scope') or validation.get('reproduction_scope')
                  or data.get('reproduction_scope'))
    scope_label = ('兼容性修复副本的原作者命令与输出' if modified else
                   '选定论文实验' if scope == 'selected_paper_experiment'
                   else '本次运行与指标比较')
    protocol = validation.get('protocol_pass')
    metrics = validation.get('independent_metrics_pass')
    if type(protocol) is not bool:
        protocol = _mapping(execution.get('protocol_verification')).get('pass')
    if type(metrics) is not bool:
        metrics = _mapping(execution.get('independent_metrics')).get('pass')
    protocol = protocol if type(protocol) is bool else None
    metrics = metrics if type(metrics) is bool else None
    stop = execution_level['status'] in {'interrupted', 'timed_out', 'cleanup_unconfirmed'}
    strict_blocked = strict_requested and strict.get('status') != 'verified'
    validation_complete = validation.get('status') in {
        'reproduced', 'not_reproduced', 'reference_not_met', 'inconclusive'}
    evidence_ok = (execution_level['status'] == 'completed' and validation_complete
                   and protocol is True and metrics is True and not stop and not strict_blocked)
    independent_status = ('verified' if evidence_ok else
                          'failed' if (protocol is False or metrics is False) and not stop else 'unavailable')
    independent = {'status': independent_status,
        'label': {'verified': '协议与独立指标复算已核验', 'failed': '独立核验未通过',
                  'unavailable': '未进行独立复算'}[independent_status],
        'requested': strict_requested,
        'protocol_verified': protocol, 'metrics_recomputed': metrics,
        'reason': ('独立复算已通过。' if independent_status == 'verified' else
                   _text(strict.get('reason')) or '本次按作者输出与论文参考值比较。'),
        'evidence_paths': ['validation.protocol_pass', 'validation.independent_metrics_pass',
                           'execution.protocol_verification', 'execution.independent_metrics']}
    reproduced = validation.get('is_reproduced')
    reproduced = reproduced if type(reproduced) is bool else None
    if execution_level['status'] == 'completed' and reproduced is None and comparison['status'] in {'met', 'not_met'}:
        reproduced = comparison['status'] == 'met'
    if stop or execution_level['status'] != 'completed':
        reproduced = None
    status = execution_level['status']
    if status == 'completed':
        status = ('reproduced' if reproduced is True else
                  'not_reproduced' if reproduced is False else
                  'verification_pending')
    summaries = {
        'reproduced': '作者代码运行完成，实测指标达到论文参考值，复现成功。',
        'not_reproduced': '作者代码运行完成，实测指标未达到论文参考值，复现未成功。',
        'reference_met': '作者代码运行完成，实测指标达到论文参考值，复现成功。',
        'reference_not_met': '作者代码运行完成，实测指标未达到论文参考值。',
        'verification_pending': '作者代码运行完成，尚未形成可比较的论文指标结果。',
        'failed': '执行失败，已保留日志与结果。',
        'incomplete': '执行尚未完整结束，已保留现有结果。',
        'not_run': '尚未执行完整实验。',
        'smoke_passed': '仅完成冒烟检查。',
        'mock_demo': '模拟流程结束，未执行真实论文实验。',
        'interrupted': '任务已中断，已保留现有结果。',
        'timed_out': '任务已超时，已保留现有结果。',
        'cleanup_unconfirmed': '进程清理尚未确认。'}
    summary = summaries.get(status, '作者代码运行完成。')
    blockers, next_steps, limitations = [], [], []
    def add(code, reason, check, priority, paths):
        blockers.append({'code': code, 'reason': reason, 'evidence_paths': paths})
        next_steps.append({'priority': priority, 'category': code, 'check': check, 'evidence_paths': paths})
    if execution_level['status'] != 'completed':
        add('execution', execution_level['reason'],
            '检查执行日志和未完成步骤。', 1,
            ['execution', 'validation.execution_status'])
    if modified:
        paths = ['source_repair', 'validation.source_modified']
        limitations.append({'code': 'source_modified', 'reason': '本次运行使用兼容性修复副本，补丁记录已保存。',
                            'evidence_paths': paths})
    if not workflow['comparison_complete']:
        next_steps.append({'priority': 2, 'category': 'comparison',
            'check': '核对论文方法、数据集与指标名称，补齐可与论文参考值比较的实测指标。',
            'evidence_paths': comparison['evidence_paths']})
    if comparison['counts']['reference_only'] or comparison['status'] in {'partial', 'reference_only'}:
        limitations.append({'code': 'comparison_context',
            'reason': '部分指标附有实验设置差异说明。',
            'evidence_paths': comparison['evidence_paths']})
    if comparison['status'] == 'not_met':
        limitations.append({'code': 'numeric_gap', 'reason': '实测指标未达到论文参考值。',
                            'evidence_paths': comparison['evidence_paths']})
    cleanup = _mapping(data.get('environment_cleanup'))
    if cleanup.get('status') == 'error':
        add('environment_cleanup', '任务运行资源释放未完成。',
            '查看 environment_cleanup 的释放诊断。', 1, ['environment_cleanup'])
    diagnosis = _mapping(data.get('outcome_diagnosis'))
    analysis_status = data.get('analysis_status')
    model_status = _mapping(diagnosis.get('model_analysis')).get('status')
    analysis_failed = analysis_status in {'failed', 'result_analysis_failed'} or model_status == 'failed'
    if analysis_failed:
        next_steps.append({'priority': 4, 'category': 'analysis',
            'check': '可基于已保存证据重新生成解释分析。',
            'evidence_paths': ['analysis_status', 'outcome_diagnosis.model_analysis']})
    known = {row.get('id') for row in _rows(diagnosis.get('evidence')) if isinstance(row.get('id'), str)}
    for item in _rows(diagnosis.get('next_steps'))[:5]:
        if not strict_requested and item.get('category') in {'independent', 'independent_metrics', 'strict_validation'}:
            continue
        ids = item.get('evidence_ids')
        refs = [ref for ref in ids if isinstance(ref, str) and ref in known] if isinstance(ids, list) else []
        if _text(item.get('check')) and refs:
            priority = item.get('priority')
            if item.get('basis') == 'model_hypothesis':
                priority = 3
            next_steps.append({'priority': priority if type(priority) is int and priority in {1, 2, 3} else 3,
                               'category': _text(item.get('category')),
                               'check': _text(item['check']), 'evidence_ids': refs,
                               'basis': 'model_hypothesis' if item.get('basis') == 'model_hypothesis' else 'observed'})
    return {'version': 2, 'status': status, 'summary': summary, 'is_reproduced': reproduced,
            'scope': {'name': scope, 'label': scope_label, 'source_modified': modified},
            'execution': {**execution_level, 'evidence_paths': ['execution', 'validation.execution_status'],
                          'training_observed': validation.get('training_observed') if
                          type(validation.get('training_observed')) is bool else None},
            'workflow': workflow, 'comparison': comparison, 'independent': independent,
            'quality': {'status': 'not_recorded', 'label': '未记录单独质量门槛',
                        'evidence_paths': ['validation.quality_pass']},
            'assessment': assessment, 'limitations': limitations,
            'analysis': {'status': 'failed' if analysis_failed else _text(analysis_status or model_status) or 'not_recorded',
                         'affects_numerical_verdict': False},
            'lifecycle': {'cleanup_status': _text(cleanup.get('status')) or 'not_recorded'},
            'blockers': blockers, 'next_steps': sorted(next_steps, key=lambda item: item['priority'])[:10]}


def _markdown(value):
    text = ' '.join(_text(value).split())
    for character in '\\' + chr(96) + '*_{}[]()<>!|':
        text = text.replace(character, '\\' + character)
    return text


def conclusion_markdown(conclusion):
    """Render the conclusion and its supporting facts."""
    lines = ['## 本次复现结论', '', '**' + _markdown(conclusion['summary']) + '**', '',
             '- **结论范围**: ' + _markdown(conclusion['scope']['label']),
             '- **实验执行**: ' + _markdown(conclusion['execution']['label']),
             '- **论文参考比较**: ' + _markdown(conclusion['comparison']['label'])]
    workflow = _mapping(conclusion.get('workflow'))
    if workflow:
        lines.append('- **流程完成**: ' + _markdown(workflow['label']))
    independent = _mapping(conclusion.get('independent'))
    if independent.get('status') == 'verified' or independent.get('requested'):
        lines.append('- **独立核验**: ' + _markdown(independent['label']))
        if independent.get('status') != 'verified' and independent.get('reason'):
            lines.append('- **核验说明**: ' + _markdown(independent['reason']))
    assessment = _mapping(conclusion.get('assessment'))
    if assessment.get('status') == 'completed':
        lines.append('- **AI 评估**: ' + _markdown(assessment['label']) + '；' + _markdown(assessment['reason']))
    counts = conclusion['comparison']['counts']
    if counts['total']:
        lines.append(f"- **指标覆盖**: 共 {counts['total']} 项；达标 {counts['met']} 项，"
                     f"未达标 {counts['not_met']} 项，逐项判定未知 {counts['unknown']} 项。")
    if conclusion.get('limitations'):
        lines += ['', '**实验范围与差异**', '']
        for item in conclusion['limitations']:
            lines.append('- ' + _markdown(item['reason']))
            lines += ['- ' + _markdown(detail) for detail in item.get('details', [])]
    if conclusion['blockers']:
        lines += ['', '**未完成项**', '']
        lines += ['- ' + _markdown(item['reason']) for item in conclusion['blockers']]
    if conclusion['next_steps']:
        lines += ['', '**后续检查**', '']
        for item in conclusion['next_steps'][:6]:
            basis = '；待核实假设' if item.get('basis') == 'model_hypothesis' else ''
            lines.append(f"- P{item['priority']}{basis}：" + _markdown(item['check']))
    return '\n'.join(lines)
