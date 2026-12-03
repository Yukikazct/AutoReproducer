"""Assessment text must show only the evidence a run actually collected."""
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
        [row('accuracy', 'higher', -.02), row('error', 'lower', -.01)],
        [_record('m1', 'cora', .83)])}))
    assert '实测减论文 -2 个百分点（参考差值）' in text
    # accuracy: the paper claims 2 points more than this run reached.
    assert '论文相对高估 2 个百分点（设置或统计尚未核对，仅作参考）' in text
    # error: the run is lower than the paper, so the paper does not overstate it.
    assert text.count('论文相对高估') == 1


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


def test_metric_scope_names_the_dataset_split_or_step():
    assert metric_scope({'dataset': 'cora', 'split': 'test'}) == 'cora · 测试集'
    # Raw split names from stdout are translated instead of leaking into the report.
    assert metric_scope({'split': 'validation'}) == '验证集'
    # A record without dataset or split still names the step it came from.
    assert metric_scope({'step': 'train'}) == 'train'
    assert metric_scope({}) == ''


def test_web_preview_hides_block_markers_that_downloads_retain():
    from frontend.display_text import report_display_text

    report = '\n'.join(['<!-- autoreproducer-assessment:start -->', '## 可复现性评分', '',
                        '- 尚无可评分证据（覆盖率 0%），本次不给分数或区间。',
                        '<!-- autoreproducer-assessment:end -->'])
    visible = report_display_text(report)
    assert 'autoreproducer-assessment' not in visible
    assert '## 可复现性评分' in visible