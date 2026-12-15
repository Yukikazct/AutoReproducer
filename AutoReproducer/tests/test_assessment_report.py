"""Assessment text must show only the evidence a run actually collected."""
import pytest

from src.assessment_report import assessment_lines
from src.reproducibility_analysis import analysis_config, build_analysis, metric_scope


def _analysis(comparisons=(), records=(), status='insufficient_evidence', evidence=True):
    data = {'reproducibility_analysis_config': analysis_config(),
            'validation': {'author_claim_comparison': {'comparisons': list(comparisons),
                                                       'metric_records': list(records),
                                                       'citations': []}}}
    if evidence:  # A frozen snapshot and entrypoint make the code check scorable.
        data.update(grounded_repository_plan={'steps': [{'entrypoint': {'source_path': 'train.py'}}]},
                    repository={'resolved_sha': 'revision', 'files': {'train.py': 'sha'}})
    return build_analysis(data, {'execution': {'status': status}})


def _record(identifier, dataset, value):
    return {'id': identifier, 'step_id': 'train', 'name': 'accuracy', 'dataset': dataset,
            'value': value, 'source': 'train:stdout:' + identifier}


def test_missing_evidence_is_not_reported_as_a_score():
    text = '\n'.join(assessment_lines({'reproducibility_analysis': _analysis(evidence=False)}))
    assert '**论文指标**' not in text  # No invented metric row.
    assert '尚无可评分证据（覆盖率 0%）' in text and '0.00–100.00' not in text
    # An unscored dimension must not claim a zero score.
    assert '指标偏差　权重 40，本维度暂无评分证据' in text
    assert '指标偏差　权重 40，已得' not in text and '代码完整性　权重 30，已得' not in text


def test_metric_rows_and_score_checks_distinguish_datasets_and_splits():
    comparisons = [{'metric': 'accuracy', 'status': 'reference_only',
                    'reference': {'value': .85}, 'actual': {'id': 'm1', 'value': .8}},
                   {'metric': 'accuracy', 'status': 'reference_only',
                    'reference': {'value': .72}, 'actual': {'id': 'm2', 'value': .71}},
                   {'metric': 'accuracy', 'status': 'reference_only',
                    'reference': {'value': .74}, 'actual': {'id': 'm3', 'value': .7}}]
    records = [_record('m1', 'cora', .8), _record('m2', 'citeseer', .71),
               {**_record('m3', None, .7), 'step_id': 'train', 'split': 'test'}]
    text = '\n'.join(assessment_lines(
        {'reproducibility_analysis': _analysis(comparisons, records)}))
    assert '**accuracy**（cora）' in text and '**accuracy**（citeseer）' in text
    assert 'accuracy（cora） · 待核对' in text and 'accuracy（citeseer） · 待核对' in text
    # A split-only record still names its scope instead of repeating "accuracy".
    assert '**accuracy**（测试集）' in text and 'accuracy（测试集） · 待核对' in text
    assert text.count('**accuracy**') == 3


def test_reference_only_rows_state_how_far_the_paper_overstates():
    def row(name, direction, difference):
        return {'metric': name, 'status': 'reference_only', 'direction': direction,
                'difference': difference, 'difference_unit': 'fraction',
                'reference': {'value': .85}, 'actual': {'id': 'm1', 'value': .83}}
    text = '\n'.join(assessment_lines({'reproducibility_analysis': _analysis(
        [row('accuracy', 'higher', -.02),
         {**row('error', 'lower', -.01), 'actual': {'id': 'm2', 'value': .84}}],
        [_record('m1', 'cora', .83), _record('m2', 'cora', .84)], status='completed')}))
    assert '实测减论文 -2 个百分点（参考差值）' in text
    # accuracy: the paper claims 2 points more than this run reached.
    assert '论文相对高估 2 个百分点（设置或统计尚未核对，仅作参考）' in text
    # error: the run is lower than the paper, so the paper does not overstate it.
    assert text.count('论文相对高估') == 1


def test_comparable_metric_needs_corroborated_shortfall_to_claim_overstatement():
    row = {'metric': 'accuracy', 'status': 'comparable', 'direction': 'higher',
           'difference': -.02, 'difference_unit': 'fraction',
           'reference': {'value': .85}, 'actual': {'id': 'm1', 'value': .83}}
    for kind in ('comparable', 'reference_only'):
        for status in ('completed', 'interrupted', 'failed', 'insufficient_evidence'):
            analysis = _analysis([{**row, 'status': kind}], [_record('m1', 'cora', .83)], status=status)
            text = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
            assert '实测减论文 -2 个百分点' in text
            assert ('论文相对高估 2 个百分点' in text) == (status == 'completed')


def test_different_dataset_or_split_is_never_labeled_as_paper_overstatement():
    for observed, label in [({'dataset': 'CiteSeer'}, '数据集'), ({'split': 'validation'}, '数据划分'),
                            ({'method': 'GCN+'}, '方法')]:
        record = _record('m1', 'Cora', .8)
        row = {'metric': 'accuracy', 'direction': 'higher', 'status': 'reference_only',
               'reference': {'value': .85, 'dataset': 'Cora', 'split': 'test', 'method': 'GCN'},
               'actual': {'value': .8, 'id': 'm1', **observed},
               'difference': -.05, 'difference_unit': 'fraction'}
        result = _analysis([row], [record], status='completed')
        text = '\n'.join(assessment_lines({'reproducibility_analysis': result}))
        assert '实测减论文 -5 个百分点' in text and f'{label}的记录不一致' in text
        assert '论文相对高估' not in text and result['metrics'][0]['score'] is None


def test_strict_report_resolves_the_selected_plan_citations_and_independent_output():
    data = {'reproducibility_analysis_config': analysis_config(),
            'grounded_repository_plan': {'citations': [{'id': 'table', 'page': 7}]},
            'validation': {'paper_metrics_verified': True, 'protocol_pass': True,
                           'independent_metrics_pass': True,
                           'author_claim_comparison': {'citations': [{'id': 'table', 'page': 2}]},
                           'comparisons': [{'name': 'accuracy', 'reference': .85, 'actual': .83,
                                            'citations': ['table'], 'unit': 'fraction', 'direction': 'maximize'}]}}
    analysis = build_analysis(data, {'execution': {'status': 'completed'}})
    text = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert '论文依据 论文第 7 页' in text and '论文第 2 页' not in text
    assert '实测依据 validation.comparisons:0' in text


def test_resource_section_states_the_requested_option():
    resources = {'estimate': {'per_epoch_seconds': None, 'per_run_seconds': None,
                              'total_seconds': None, 'peak_vram_bytes': None,
                              'peak_ram_bytes': None},
                 'host': {'logical_cpus': 8}, 'probe': {'status': 'not_requested'},
                 'recommendation': {'reason': '缺少实测耗时或峰值证据；资源可行性待确认。'},
                 'method': 'static', 'workload': {},
                 'options': {'mode': 'explore', 'probe': False, 'budget_seconds': 1200,
                             'max_candidates': 2, 'vram_mib': 4096}}
    text = '\n'.join(assessment_lines({'resource_assessment': resources}))
    assert '- 本次请求 按预算验证候选，时间预算 1200 秒，候选上限 2 个，显存上限 4096 MiB' in text


def test_assessment_only_reports_the_probe_instead_of_default_limits():
    resources = {'estimate': {}, 'host': {}, 'probe': {'status': 'not_requested'},
                 'recommendation': {'reason': '缺少实测耗时或峰值证据；资源可行性待确认。'},
                 'method': 'static', 'workload': {},
                 'options': {'mode': 'assess', 'probe': True, 'budget_seconds': 900,
                             'max_candidates': 3, 'vram_mib': 2048}}
    text = '\n'.join(assessment_lines({'resource_assessment': resources}))
    # 900 秒 / 3 个候选 are defaults, not what this request asked for.
    assert '- 本次请求 仅评估资源，运行短程资源探针，显存上限 2048 MiB' in text
    assert '时间预算' not in text and '候选上限' not in text


def test_budget_scenario_and_observed_reserve_are_separate_from_full_run_estimates():
    assessment = {'estimate': {'at_step_limit': {'steps_per_run': 100, 'per_run_seconds': [12, 21],
                                                 'total_seconds': [36, 63]}},
                  'recommendation': {'probe_capacity': {'ram_bytes': 256 * 1024**2, 'vram_bytes': None,
                                                        'headroom_fraction': .25}},
                  'workload': {'max_epochs': {'value': 50}}, 'method': 'measured_prefix', 'probe': {}, 'host': {}}
    text = '\n'.join(assessment_lines({'resource_assessment': assessment}))
    assert '总耗时 待估' in text and '每次训练轮数上限 50' in text
    assert '跑满每次 100 步上限' in text and '全部重复实验约 36.00–63.00 秒' in text
    assert '25% 余量' in text and '训练进程内存 256.00 MiB' in text and 'PyTorch 保留显存' not in text


def test_report_shows_why_an_originally_affordable_candidate_was_skipped():
    from src.report_view_model import build_report_view_model

    plan = {'candidate_count': 1, 'reserve_s': 40}
    check = {'phase': 'candidate_training', 'candidate': 1, 'remaining_s': 61.4,
             'estimate_s': 25, 'reserve_s': 65, 'admitted': False}
    data = {'study_resource_assessment': {'study': plan},
            'optimization': {'status': 'budget_insufficient', 'baseline_elapsed_s': 23.5, 'budget_checks': [check]}}
    text = '\n'.join(assessment_lines(build_report_view_model(data)))
    assert '探索基线实测 23.50 秒' in text and '候选 1 预计 25 秒' in text
    assert '确认需预留 65 秒，预算不足，跳过' in text


def test_metric_scope_names_the_dataset_split_or_step():
    assert metric_scope({'dataset': 'cora', 'split': 'test'}) == 'cora · 测试集'
    # Raw split names from stdout are translated instead of leaking into the report.
    assert metric_scope({'split': 'validation'}) == '验证集'
    # A record without dataset or split still names the step it came from.
    assert metric_scope({'step': 'train'}) == 'train'
    assert metric_scope({}) == ''


def test_full_run_reports_explicit_probe_and_vram_but_omits_unused_study_defaults():
    from src.resource_assessment import normalize_resource_request

    options = normalize_resource_request({})
    resources = {'estimate': {}, 'host': {}, 'probe': {}, 'recommendation': {},
                 'method': 'static', 'options': options}
    assert '本次请求' not in '\n'.join(assessment_lines({'resource_assessment': resources}))
    for probe, vram, expected in ((True, None, '运行短程资源探针'), (False, 512, '显存上限 512 MiB'),
                                  (True, 512, '运行短程资源探针，显存上限 512 MiB')):
        options.update(probe=probe, vram_mib=vram)
        lines = assessment_lines({'resource_assessment': resources})
        assert [line for line in lines if '本次请求' in line] == ['- 本次请求 ' + expected]


def test_web_preview_hides_block_markers_that_downloads_retain():
    from frontend.display_text import report_display_text

    report = '\n'.join(['<!-- autoreproducer-assessment:start -->', '## 可复现性评分', '',
                        '- 尚无可评分证据（覆盖率 0%），本次不给分数或区间。',
                        '<!-- autoreproducer-assessment:end -->'])
    visible = report_display_text(report)
    assert 'autoreproducer-assessment' not in visible
    assert '## 可复现性评分' in visible


def _reference_only_run():
    """One run that matches the paper's number but was never verified comparable."""
    comparisons = [{'metric': 'accuracy', 'status': 'reference_only', 'difference': 0.0,
                    'relative_difference': 0.0, 'difference_unit': 'percentage_points',
                    'reference': {'value': 81.0, 'unit': 'percent', 'split': 'test'},
                    'actual': {'id': 'm1', 'value': 81.0, 'unit': 'percent', 'split': 'test'}}]
    return comparisons, [_record('m1', 'cora', 81.0)]


def test_score_section_states_why_each_check_stays_unscored():
    comparisons, records = _reference_only_run()
    text = '\n'.join(assessment_lines({'reproducibility_analysis': _analysis(
        comparisons, records, status='completed')}))
    # A whole dimension without evidence still names the check that stayed unscored.
    assert '指标偏差　权重 40，本维度暂无评分证据' in text
    assert ('accuracy（cora · 测试集） · 待核对（权重 40）：已记录差值 0 个百分点、'
            '相对偏差 +0.00%；按 5% 容差直接判定会通过，但可比性为“仅参考差值”，故不计分') in text
    # A partly scored dimension explains the one check that stayed unscored.
    assert '原始作者命令完整退出 · 待核对（权重 15）' in text
    assert '本次运行未在这些记录里留下可判定的结论' in text
    # The section also names the records that would turn the gap into a score.
    assert '证据覆盖率 15% 对应 4 个待核对检查项' in text
    assert '补齐运行设备的论文取值或本次运行记录' in text
    assert '补齐数值精度的论文取值或本次运行记录' in text
    assert '使“仅参考差值”的行转为可比较' in text


def test_metric_header_puts_a_fraction_output_on_the_paper_scale():
    comparisons, records = _reference_only_run()
    comparisons[0]['actual'] = {'id': 'm1', 'value': .81, 'unit': 'fraction', 'split': 'test'}
    line = '\n'.join(assessment_lines({'reproducibility_analysis': _analysis(
        comparisons, [{**_record('m1', 'cora', .81), 'unit': 'fraction'}])}))
    # 81.0 against 0.81 reads like a 100× error until the record's unit is quoted.
    assert '论文 81.0 / 本次 0.81（按小数记录，折合 81%）' in line
    assert '实测减论文 +0 个百分点' in line


def test_completed_run_quotes_measured_time_and_peaks_instead_of_a_projection():
    from src.resource_assessment import apply_measured_execution

    resources = {'estimate': {'repeat_count': 2, 'peak_ram_bytes': None, 'peak_vram_bytes': None},
                 'host': {'logical_cpus': 8, 'available_ram_bytes': 32 * 1024**3, 'gpus': []},
                 'device': 'cpu', 'probe': {'status': 'not_requested'}, 'workload': {},
                 'method': 'static', 'options': {}, 'recommendation': {}}
    execution = {'steps': [{'id': 'train', 'kind': 'train', 'success': True, 'elapsed_s': 42.5,
                            'measurement': {'status': 'measured', 'peak_ram_bytes': 512 * 1024**2,
                                            'peak_vram_bytes': None}}]}
    apply_measured_execution(resources, execution,
                             plan={'capture': {'expected_optimizer_steps': 400}})
    text = '\n'.join(assessment_lines({'resource_assessment': resources}))
    assert '本次完整运行实测耗时 42.50 秒' in text and '共 400 步' in text
    assert '覆盖 2 次重复，单次约 21.25 秒' in text
    assert '进程峰值内存 512.00 MiB' in text and '本次在 CPU 上执行，显存不适用' in text
    assert '总耗时 待估' not in text and '待定' not in text
    assert resources['method'] == 'measured_run'
    assert resources['actual']['per_run_seconds'] == pytest.approx(21.25)


def test_a_run_without_receipts_does_not_claim_measured_costs():
    from src.resource_assessment import apply_measured_execution

    resources = {'estimate': {'per_run_seconds': None, 'total_seconds': None},
                 'host': {}, 'device': 'cpu', 'probe': {'status': 'not_requested'},
                 'workload': {}, 'method': 'static', 'options': {}, 'recommendation': {}}
    execution = {'steps': [{'id': 'train', 'kind': 'train', 'success': False, 'elapsed_s': 3.0}]}
    apply_measured_execution(resources, execution)
    assert 'actual' not in resources and resources['method'] == 'static'
