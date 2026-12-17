"""Presentation must preserve the boundaries of source-checked comparisons."""
from copy import deepcopy
import io
from unittest.mock import Mock
import zipfile

import pytest

from frontend.report_renderer import render_report, report_downloads
from src.agents.report_generator import (
    ReportGeneratorAgent, _author_claim_comparison_lines, _metric_value_text,
    _reproduction_assessment_lines, _raw_author_observation_lines,
    _outcome_recovery_lines,
)


def comparison():
    return {'relative_tolerance': 0.05, 'reason': '基于作者输出的信息性比较',
            'comparisons': [{'metric': 'accuracy', 'status': 'reference_only',
                'reference': {'value': 84.0, 'std': 0.4, 'unit': 'percent',
                    'aggregation': 'mean', 'runs': 20, 'split': 'test',
                    'dataset': 'Example', 'method': 'Model', 'value_quote': 'Model 84.0 ± 0.4',
                    'column_quote': 'Example Fixed Random', 'citations': ['paper']},
                'actual': {'value': 0.837, 'std': 0.005, 'unit': 'fraction',
                    'aggregation': 'mean', 'runs': 20, 'split': 'test',
                    'source': 'train:stdout:2', 'source_quote': 'Test Accuracy: 0.837 ± 0.005'},
                'settings': {'status': 'matched', 'reason': '源码与引文均说明固定划分、20 次运行。',
                    'assessment_basis': 'model_with_citations'},
                'difference': -0.3, 'difference_unit': 'percentage_points',
                'relative_difference': -0.003571, 'limitations': []}],
            'citations': [{'id': 'paper', 'source': 'pdf', 'page': 4}]}


def render(value):
    return '\n'.join(_author_claim_comparison_lines(value))


def test_static_cli_inputs_are_separate_from_unchanged_model_settings():
    value = comparison()
    model_reason = '模型分析引用了未执行脚本的 lr=0.627；原文需保留供核对。'
    value['comparisons'][0]['settings']['reason'] = model_reason
    value['frozen_cli_inputs'] = {'status': 'observed', 'effective_runtime_verified': False,
        'steps': [{'status': 'observed', 'argv': ['python', 'main.py', '--dataset', 'pubmed'],
            'parser': {'source_path': 'main.py', 'source_sha256': 'a' * 64},
            'values': {'dataset': {'value': 'pubmed', 'origin': 'explicit'},
                       'lr': {'value': 0.156, 'origin': 'parser_default'},
                       'weight_decay': {'value': 3.544e-5, 'origin': 'parser_default'}}}]}
    before = deepcopy(value)
    text = render(value)
    assert '**本次静态 CLI 输入**' in text
    assert '**显式输入**: dataset = "pubmed"' in text
    assert r'**解析器默认输入**: lr = 0.156；weight\_decay = 3.544e-05' in text
    assert 'SHA-256 ' + 'a' * 64 in text
    assert model_reason in text
    assert '以下来自本次冻结作者命令和校验过的解析源码。' in text
    assert value == before


def test_unavailable_static_input_keeps_frozen_argv_without_inventing_settings():
    value = comparison()
    value['comparisons'] = []
    value['frozen_cli_inputs'] = {'status': 'unavailable', 'steps': [
        {'status': 'unavailable', 'argv': ['python', 'main.py', '--unknown'], 'values': {}}]}
    text = render(value)
    assert '--unknown' in text
    assert '静态解析证据不足；保留命令，未推断参数值' in text
    assert '**解析器默认输入**' not in text


def test_outcome_report_shows_original_command_beside_independent_correction():
    data = {'outcome_recovery': {'status': 'corrected', 'reason': '原文完整命令已运行',
        'original_attempt_dir': 'runs/original',
        'original_commands': [{'argv': ['python', 'main.py', '--dataset', 'pubmed'], 'cwd': '.'}],
        'attempts': [{'run_dir': 'runs/original/outcome_recovery/attempt_1',
                      'corrected_spec_sha256': 'b' * 64, 'validation_status': 'ai_reproduced'}]}}
    before = deepcopy(data)
    text = '\n'.join(_outcome_recovery_lines(data))
    assert '**原运行**: runs/original' in text
    assert '**原始作者命令**: ' in text and '"--dataset", "pubmed"' in text
    assert r'**纠正尝试**: runs/original/outcome\_recovery/attempt' in text
    assert 'b' * 64 in text and r'ai\_reproduced' in text
    assert '最终结论使用纠正尝试的实际状态和证据' in text
    assert data == before


def test_outcome_report_does_not_invent_a_correction_when_no_command_was_proposed():
    data = {'outcome_recovery': {'status': 'unresolved', 'reason': '没有唯一的作者完整命令',
        'original_attempt_dir': 'runs/original', 'attempts': []}}
    before = deepcopy(data)
    text = '\n'.join(_outcome_recovery_lines(data))
    assert '未启动纠正运行；最终结论仍使用原运行' in text
    assert '**原运行**: runs/original' in text
    assert '**纠正尝试**' not in text and '分别冻结' not in text
    assert data == before


def test_outcome_report_preserves_original_result_when_correction_preparation_failed():
    data = {'outcome_recovery': {'status': 'failed', 'reason': '作者源码导出失败',
        'original_attempt_dir': 'runs/original', 'original_execution_preserved': True,
        'attempts': [{'run_dir': 'runs/original/outcome_recovery/attempt_1', 'status': 'failed'}]}}
    before = deepcopy(data)
    text = '\n'.join(_outcome_recovery_lines(data))
    assert '准备未完成，未执行纠正后的作者命令' in text
    assert '最终结论仍使用保留的原运行' in text
    assert r'**纠正尝试**: runs/original/outcome\_recovery/attempt' in text
    assert '**纠正后状态**: failed' in text
    assert '分别冻结' not in text
    assert '最终结论使用纠正尝试的实际状态和证据' not in text
    assert data == before


def test_verified_column_path_is_shown_from_structured_evidence():
    value = comparison()
    value['comparisons'][0]['reference']['column_evidence'] = {
        'status': 'verified', 'column_index': 0, 'column_labels': ['Example', 'Fixed'],
        'basis': 'source_table_headers', 'reason': '完整表头确定该单元格。'}
    text = render(value)
    assert '**论文列位置核验**: 已核验' in text
    assert '**已核验列路径**: Example → Fixed' in text
    assert '完整表头确定该单元格。' in text


@pytest.mark.parametrize('state,label', [('unknown', '未完成'), ('rejected', '未通过')])
def test_unverified_column_never_presents_candidate_path_as_verified(state, label):
    value = comparison()
    value['comparisons'][0]['reference'].update(column_verified=True, column_evidence={
        'status': state, 'column_labels': ['Example', 'Random'], 'reason': '多层表头证据不足。'})
    text = render(value)
    assert '**论文列位置核验**: ' + label in text
    assert '**已核验列路径**' not in text
    assert '多层表头证据不足。' in text
    assert '附设置说明' in text


@pytest.mark.parametrize('legacy,label', [(True, '已核验'), (False, '未完成'), (None, '未记录')])
def test_legacy_column_status_does_not_invent_a_path(legacy, label):
    value = comparison()
    if legacy is not None:
        value['comparisons'][0]['reference']['column_verified'] = legacy
    text = render(value)
    assert '**论文列位置核验**: ' + label in text
    assert '**已核验列路径**' not in text
    assert 'Example Fixed Random' in text


def test_matched_model_assessment_is_separate_from_independent_protocol_verification():
    text = render(comparison())
    assert '所引设置相符' in text
    assert '带引文的模型分析' in text
    assert '本表按作者程序实际输出与论文原文数值对比' in text
    assert '20 次' in text and '± 0.005' in text
    assert '不等于独立协议核验通过' not in text


def test_legacy_missing_settings_and_column_evidence_remain_unknown():
    value = comparison()
    value['comparisons'][0].pop('settings')
    text = render(value)
    assert '**论文列位置核验**: 未记录' in text
    assert '设置证据不足或未记录' in text
    assert '带引文的模型分析' not in text
    assert '**字段核对' not in text


@pytest.mark.parametrize('kind,level,label', [
    ('confidence_interval', 95.0, '95% 置信区间半宽'),
    ('confidence_interval', None, '置信区间半宽'),
    ('bootstrap_confidence_interval', 95, '95% bootstrap 置信区间半宽'),
    ('standard_error', None, '标准误'),
    ('unknown', None, '误差含义未明确'),
])
def test_reported_uncertainty_retains_its_declared_kind(kind, level, label):
    node = {'value': 0.837, 'reported_uncertainty': 0.015, 'uncertainty_kind': kind}
    if level is not None:
        node['confidence_level'] = level
    assert _metric_value_text(node, '（比例）') == f'0.837 ± 0.015（比例）（{label}）'
    assert node.get('std') is None


def test_standard_deviation_remains_separate_from_confidence_and_standard_error():
    assert _metric_value_text({'value': 0.837, 'std': 0.005}) == '0.837 ± 0.005'


def test_field_statuses_and_distinct_original_quotations_are_preserved_concisely():
    value = comparison()
    row = value['comparisons'][0]
    support = {'status': 'verified', 'quote': 'mean accuracy over 20 runs', 'citation': 'paper'}
    row['reference']['field_evidence'] = {'unit': {'status': 'unknown'},
        'split': {'status': 'unknown'}, 'aggregation': support, 'runs': deepcopy(support)}
    row['actual']['field_evidence'] = {'split': {'status': 'contradicted',
        'quote': 'validation accuracy: 0.837', 'citation': 'train:stdout:2'}}
    text = render(value)
    assert '**字段核对（论文）**: 单位：未知；划分：未知；统计方式：已核验；重复次数：已核验' in text
    assert '**字段依据（论文：统计方式、重复次数）**: paper；mean accuracy over 20 runs' in text
    assert text.count('mean accuracy over 20 runs') == 1
    assert '**字段核对（实际）**: 单位：未记录；划分：与原文矛盾' in text
    assert 'train:stdout:2；validation accuracy: 0.837' in text


def test_long_field_quotation_is_explicitly_an_excerpt_and_escapes_markup():
    value = comparison()
    quote = '|[original] ' + 'x' * 450
    value['comparisons'][0]['reference']['field_evidence'] = {
        'unit': {'status': 'verified', 'quote': quote, 'citation': 'paper'}}
    text = render(value)
    assert r'paper；\|\[original\]' in text
    assert '（引用节选）' in text
    assert quote not in text


def test_column_evidence_plain_text_cannot_break_markdown_or_change_input():
    value = comparison()
    value['comparisons'][0]['reference']['column_evidence'] = {
        'status': 'verified', 'column_labels': ['Example | Other', '[Fixed](https://example.org)'],
        'reason': 'line one\n**line two**'}
    before = deepcopy(value)
    text = render(value)
    assert r'Example \| Other → \[Fixed\]\(https://example.org\)' in text
    assert r'line one \*\*line two\*\*' in text
    assert value == before


def test_page_markdown_and_zip_downloads_share_column_and_protocol_explanation(tmp_path):
    value = comparison()
    value['comparisons'][0]['reference']['column_evidence'] = {
        'status': 'verified', 'column_labels': ['Example', 'Fixed']}
    report = render(value)
    path = tmp_path / 'comparison.md'
    path.write_text(report, encoding='utf-8')
    result = {'state': 'COMPLETED', 'report_path': str(path), 'data': {'report': report}}
    page, downloads = Mock(), Mock()
    render_report(report, path, st_module=page)
    report_downloads(result, key='comparison', st_module=downloads)
    shown = ''.join(call.args[0] for call in page.markdown.call_args_list)
    assert shown == report
    payloads = {call.kwargs['mime']: call.kwargs['data']
                for call in downloads.download_button.call_args_list}
    assert payloads['text/markdown'] == report
    with zipfile.ZipFile(io.BytesIO(payloads['application/zip'])) as archive:
        assert archive.read(path.name).decode('utf-8') == report
    assert 'Example → Fixed' in shown and '本表按作者程序实际输出与论文原文数值对比' in shown


def ai_assessment(verdict='reproduced'):
    return {'status': 'completed', 'source': 'ai', 'scope': 'executed_experiment',
            'verdict': verdict, 'confidence': 0.86,
            'reason': '实测准确率接近论文，允许随机种子造成的小幅波动。',
            'metric_assessments': [{'actual_id': 'train:stdout:0', 'verdict': verdict,
                'reason': '准确率相差 0.3 个百分点。',
                'tolerance': {'absolute': 0.5, 'relative': 0.01,
                              'reason': '结合论文标准差与单次运行的随机性。'}}],
            'limitations': ['实际为单次运行，论文报告多次均值。']}


@pytest.mark.parametrize('verdict,label', [
    ('reproduced', 'AI 评估：复现成功'),
    ('partially_reproduced', 'AI 评估：部分复现'),
    ('not_reproduced', 'AI 评估：未复现'),
    ('insufficient_evidence', 'AI 评估：证据不足'),
])
def test_ai_decision_supplements_completed_workflow_without_claiming_strict_verification(verdict, label):
    value = comparison()
    value['status'] = 'partial'
    value['comparisons'][0]['actual']['id'] = 'train:stdout:0'
    value['comparisons'][0].update(meets_reference=True, within_tolerance=True)
    assessment = ai_assessment(verdict)
    data = {'execution': {'mode': 'repository', 'executed': True, 'success': True,
                          'final': {'success': True, 'exit_code': 0}},
            'grounded_repository_plan': {'scope': 'author_code_execution'},
            'validation': {'status': 'author_code_completed', 'is_reproduced': None,
                           'paper_metrics_verified': False, 'author_claim_comparison': value,
                           'reproduction_assessment': assessment}}
    before = deepcopy(data)
    report = ReportGeneratorAgent()._build_report(data)
    summary = report.split('## 5. 运行结果', 1)[1].split('\n', 2)[1]
    assert '复现成功' in summary
    assert label not in summary
    assert '**指标判断**: accuracy；' + label in report
    assert '达到参考（附设置说明）' in report
    assert '未达到参考（附设置说明）' not in report
    assert '模型置信度**: 86%' in report
    assert '相对误差 1.00%' in report and '绝对误差 0.5' in report
    assert '结合论文标准差与单次运行的随机性。' in report
    assert '实际为单次运行，论文报告多次均值。' in report
    assert '本表按作者程序实际输出与论文原文数值对比' in report
    assert '数值对照，尚未验收' not in report
    assert '不进行论文、协议或数值审核' not in report
    assert data == before


@pytest.mark.parametrize('state', ['unavailable', 'blocked'])
def test_unavailable_ai_preserves_completion_and_explains_missing_decision(state):
    assessment = {'status': state, 'reason': '模型响应尚未通过结构校验。'}
    report = ReportGeneratorAgent()._build_report({
        'execution': {'mode': 'repository', 'executed': True, 'success': True,
                      'final': {'exit_code': 0, 'success': True}},
        'validation': {'status': 'author_code_completed', 'reproduction_assessment': assessment}})
    assert '作者代码运行完成' in report
    assert 'AI 评估暂未完成' in report and assessment['reason'] in report
    assert 'AI 评估：复现成功' not in report


def test_literal_output_table_preserves_labels_qualifiers_values_and_scope(tmp_path):
    from src.author_literal_observations import collect_author_observations
    from src.report_view_model import ReportViewModel
    output = ('orig ROC:0.9124, precision @ rank n:0.4595\n'
              'new ROC:0.9263, precision @ rank n:0.5405\n'
              'orig moa ROC:0.9164, precision @ rank n:0.4595\n'
              'new moa ROC:0.9307, precision @ rank n:0.5405\nFit time: 33.71004581451416')
    execution = {'mode': 'repository', 'executed': True, 'success': True,
                 'steps': [{'id': 'train', 'success': True, 'exit_code': 0, 'stdout': output, 'stderr': ''}]}
    observations, errors = collect_author_observations(execution)
    comparison = {'status': 'unavailable', 'metric_records': [], 'comparisons': [],
                  'raw_observations': observations, 'reason': '原始数值已保留，含义尚未核验。'}
    data = {'execution': execution, 'grounded_repository_plan': {'scope': 'author_code_execution'},
            'validation': {'status': 'author_code_completed', 'is_reproduced': None,
                           'paper_metrics_verified': False, 'metric_records': [],
                           'raw_observations': observations, 'raw_observation_errors': errors,
                           'author_claim_comparison': comparison}}
    before = deepcopy(data)
    reports = [ReportGeneratorAgent._build_report(data),
               ReportGeneratorAgent._build_readable_report(ReportViewModel.from_data(data), data,
                                                          report_path=tmp_path / 'report.md')]
    for report in reports:
        assert '### 作者原始数值输出' in report
        assert '| 输出标签 | 指标原文 | 实际数值 | 来源 |' in report
        assert '| orig | ROC | 0.9124 | train:stdout:1 |' in report
        assert '| new | precision @ rank n | 0.5405 | train:stdout:2 |' in report
        assert '| orig moa | ROC | 0.9164 | train:stdout:3 |' in report
        assert '| new moa | ROC | 0.9307 | train:stdout:4 |' in report
        assert '| 未单列 | Fit time | 33.71004581451416 | train:stdout:5 |' in report
        assert '以下数值按作者打印的标签保留' in report
        assert '作者代码运行完成' in report and 'AI 评估：复现成功' not in report
        assert '作者输出中未识别到可比较的数值指标。' not in report
    assert data == before


def test_literal_observation_cells_are_escaped_as_plain_markdown_text():
    observations = [{'row_label': 'orig | new', 'metric_label': '<ROC> [link]',
                     'value': .9, 'value_text': '0.9', 'source': 'train:stdout:1\n| inserted'}]
    before = deepcopy(observations)
    text = '\n'.join(_raw_author_observation_lines(observations))
    assert r'orig \| new' in text and r'\<ROC\> \[link\]' in text
    assert r'train:stdout:1 \| inserted' in text
    assert observations == before


def test_ai_explanations_are_plain_text_and_do_not_change_the_assessment():
    value = ai_assessment()
    value['reason'] = '**override** [link](https://example.org)\n| new row'
    value['metric_assessments'][0]['tolerance']['reason'] = '<script>alert(1)</script>'
    value['limitations'] = ['[unsafe](file://C:/secret)']
    before = deepcopy(value)
    text = '\n'.join(_reproduction_assessment_lines(value))
    assert r'\*\*override\*\* \[link\]\(https://example.org\)' in text
    assert r'\| new row' in text and r'\<script\>' in text
    assert r'\[unsafe\]\(file://C:/secret\)' in text
    assert value == before


def test_report_details_agree_with_completed_default_workflow_and_disclose_patch():
    value = comparison()
    value['status'] = 'compared'
    data = {'execution': {'mode': 'repository', 'executed': True, 'success': True,
                          'final': {'success': True, 'exit_code': 0}},
            'validation': {'status': 'author_code_completed', 'is_reproduced': None,
                           'paper_metrics_verified': False, 'source_modified': True,
                           'author_claim_comparison': value},
            'source_repair': {'requested': True, 'status': 'succeeded', 'attempts': []}}
    before = deepcopy(data)
    report = ReportGeneratorAgent._build_report(data)
    assert '作者实验与论文指标比较已完成' in report
    assert '兼容性源码修复' in report and '结果披露补丁' in report
    assert '尚未独立核验论文数值' not in report
    assert data == before
