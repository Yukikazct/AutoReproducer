"""Web panels must show the same evidence as the report and never invent a score."""
from src.reproducibility_analysis import analysis_config, build_analysis
from src.report_view_model import build_report_view_model
from frontend.assessment_panels import assessment_sections, render_assessment_panels


class FakeColumn:
    def __init__(self, calls):
        self.calls = calls

    def metric(self, label, value):
        self.calls.append(('metric', label, value))


class FakeStreamlit:
    """Records widget calls so panel content can be asserted without a browser."""

    def __init__(self):
        self.calls = []

    def markdown(self, text, **kwargs):
        self.calls.append(('markdown', text))

    def caption(self, text, **kwargs):
        self.calls.append(('caption', text))

    def dataframe(self, rows, **kwargs):
        self.calls.append(('dataframe', rows))

    def progress(self, value):
        self.calls.append(('progress', value))

    def columns(self, count):
        return [FakeColumn(self.calls) for _ in range(count)]


def _flat(fake):
    return '\n'.join(str(part) for call in fake.calls for part in call[1:])


def _sections(sections):
    return {section['id']: section for section in sections}


def reference_only_data():
    return {'validation': {'author_claim_comparison': {'comparisons': [
        {'metric': 'accuracy', 'status': 'reference_only', 'difference': -2.35,
         'difference_unit': 'percentage_points',
         'reference': {'value': 87.84, 'unit': 'percent', 'split': 'test'},
         'actual': {'id': 'm1', 'value': 85.49, 'unit': 'percent', 'split': 'test'}}]}}}


def scored_data():
    """A comparable metric plus frozen code evidence so two dimensions are scorable."""
    return {'reproducibility_analysis_config': analysis_config(),
            'validation': {'author_claim_comparison': {
                'comparisons': [{'metric': 'accuracy', 'status': 'comparable', 'direction': 'higher',
                                 'difference': -0.02, 'relative_difference': -0.02 / 85,
                                 'difference_unit': 'percentage_points',
                                 'reference': {'value': 85.0, 'citations': ['table']},
                                 'actual': {'id': 'm1', 'value': 83.0, 'source': 'train:stdout:1'}}],
                'metric_records': [{'id': 'm1', 'step_id': 'train', 'name': 'accuracy', 'value': 83.0,
                                    'unit': 'percent', 'split': 'test', 'source': 'train:stdout:1'}],
                'citations': []}},
            'grounded_repository_plan': {'steps': [{'entrypoint': {'source_path': 'train.py'}}]},
            'repository': {'resolved_sha': 'revision', 'files': {'train.py': 'sha'}},
            'execution': {'steps': [{'id': 'train', 'success': True, 'exit_code': 0,
                                     'argv': ['python', 'train.py']}]},
            'repository_executed': True}


def resource_data():
    return {'estimate': {'per_run_seconds': [12.0, 21.0], 'total_seconds': None,
                         'peak_vram_bytes': None, 'peak_ram_bytes': None},
            'host': {'logical_cpus': 8, 'gpu_status': 'none'},
            'probe': {'status': 'not_requested'}, 'method': 'static', 'workload': {},
            'options': {'mode': 'run', 'budget_seconds': 900},
            'recommendation': {'status': 'unknown',
                               'reason': '缺少实测耗时或峰值证据；资源可行性待确认。',
                               'strategy': '补齐完整训练步数、重复次数与单步实测后，可估算候选数量和总耗时。'}}


def observed_cpu_data():
    """One CPU run whose accuracy equals the paper value but was never verified as comparable."""
    data = scored_data()
    comparison = data['validation']['author_claim_comparison']
    comparison['comparisons'] = [{'metric': 'accuracy', 'status': 'reference_only',
                                  'difference': 0.0, 'relative_difference': 0.0,
                                  'difference_unit': 'percentage_points',
                                  'reference': {'value': 81.0, 'unit': 'percent', 'split': 'test'},
                                  'actual': {'id': 'm1', 'value': 81.0, 'unit': 'percent',
                                             'split': 'test'}}]
    comparison['metric_records'] = [{'id': 'm1', 'step_id': 'train', 'name': 'accuracy',
                                     'value': 81.0, 'unit': 'percent', 'split': 'test',
                                     'source': 'train:stdout:1'}]
    data['validation']['author_execution'] = [{'step': {'id': 'train'}, 'natural_return': True,
                                               'runtime_settings': {'device': 'cpu'}}]
    return data


def test_score_panel_names_the_missing_side_instead_of_a_bare_placeholder():
    analysis = build_analysis(observed_cpu_data(), {'execution': {'status': 'completed'}})
    score = _sections(assessment_sections({'metrics': [], 'reproducibility_analysis': analysis,
                                           'resource_assessment': {},
                                           'adaptive_optimization': {}}))['score']
    flat = '\n'.join(score['notes'])
    assert dict(score['metrics'])['证据覆盖率'] == '30%'
    # The recorded side is quoted; the absent side is named as absent.
    assert '运行设备：论文未记录，本次为 cpu，无法配对' in flat
    assert '数值精度：论文与本次运行都未记录取值' in flat
    # A reference-only delta keeps its numbers and its conditional verdict.
    assert ('相对偏差 +0.00%；按 5% 容差直接判定会通过，'
            '但可比性为“仅参考差值”，故不计分') in flat
    assert '证据覆盖率 30% 对应 3 个待核对检查项' in flat
    # The table explains each row rather than leaving the cell blank.
    assert any(row[1] == '运行设备' and row[4].startswith('运行设备：论文未记录') for row in score['table']['rows'])
    assert [bar['label'] for bar in score['bars']] == ['代码完整性　已得 30/30 分']


def test_cpu_run_reports_vram_as_inapplicable_and_names_the_missing_probe():
    resources = {**resource_data(), 'device': 'cpu'}
    resources['estimate'] = {**resource_data()['estimate'], 'repeat_count': 1}
    resource = _sections(assessment_sections(
        {'metrics': [], 'reproducibility_analysis': {}, 'adaptive_optimization': {},
         'resource_assessment': resources}))['resource']
    metrics = dict(resource['metrics'])
    assert metrics['设备要求'] == 'cpu'
    assert metrics['峰值显存'] == '不适用（作者入口记录为 CPU 执行）'
    assert metrics['原协议总耗时'] == '待估（单次 12.00–21.00 秒 × 重复 1 次）'
    notes = ' '.join(resource['notes'])
    assert '本次记录的执行设备为 CPU，因此显存需求不适用' in notes
    assert '本次没有成功的训练步骤回执' in notes
    assert '只差 每次运行的完整步数、一次成功的训练步骤回执' in notes


def test_tuning_separates_budget_arithmetic_from_this_run_status():
    tuning = _sections(assessment_sections(
        {'metrics': [], 'reproducibility_analysis': {}, 'adaptive_optimization': {},
         'resource_assessment': resource_data(),
         'conclusion': {'execution': {'label': '已完成'}}}))['tuning']
    metrics = dict(tuning['metrics'])
    assert metrics['本次执行'] == '已完成'
    assert metrics['预计单次耗时'] == '12.00–21.00 秒'
    notes = ' '.join(tuning['notes'])
    # The budget is converted into how many full runs it can hold.
    assert '预算 900 秒折合完整运行 42.9–75.0 次' in notes
    assert '本次执行记录为“已完成”，两者不互相替代' in notes


def test_tuning_says_why_no_measured_time_exists_without_blaming_a_probe():
    """A run without receipts is a run fact; a probe was never the mechanism."""
    blank = {'per_run_seconds': None, 'total_seconds': None,
             'peak_vram_bytes': None, 'peak_ram_bytes': None}
    base = resource_data()
    tuning = _sections(assessment_sections(
        {'metrics': [], 'reproducibility_analysis': {}, 'adaptive_optimization': {},
         'resource_assessment': {**base, 'estimate': blank}}))['tuning']
    assert dict(tuning['metrics'])['预计单次耗时'] == '待估'
    notes = ' '.join(tuning['notes'])
    assert '“预计单次耗时”没有实测来源：本次没有成功的训练步骤回执' in notes
    assert '探针' not in notes
    # Resource-only requests never ran training, so the note says exactly that.
    assess = _sections(assessment_sections(
        {'metrics': [], 'reproducibility_analysis': {}, 'adaptive_optimization': {},
         'resource_assessment': {**base, 'estimate': blank,
                                 'options': {**base['options'], 'mode': 'assess'}}}))['tuning']
    assert '“预计单次耗时”没有实测来源：本次仅评估资源、未运行训练' in ' '.join(assess['notes'])


def test_panels_reuse_the_report_view_model_values():
    view = build_report_view_model(reference_only_data())
    fake = FakeStreamlit()
    sections = render_assessment_panels({'data': reference_only_data()}, st_module=fake)
    comparison = _sections(sections)['comparison']
    assert comparison['metrics'] == [('指标数', '1'), ('已配对', '1'), ('可比较', '0')]
    shown = _flat(fake)
    assert '87.84%' in shown and '85.49' in shown
    assert '-2.35 个百分点' in shown and '仅参考差值' in shown
    # The panel renders the delta the view model carries; it never recomputes it.
    assert view['metrics'][0]['difference'] == -2.35


def test_missing_scoring_config_explains_why_gap_and_score_are_absent():
    sections = _sections(assessment_sections(build_report_view_model(reference_only_data())))
    assert 'reproducibility_analysis_config' in sections['gap']['caption']
    assert 'score' not in sections


def test_score_panel_shows_range_and_marks_unscored_dimensions():
    analysis = build_analysis(scored_data(), {'execution': {'status': 'completed'}})
    fake = FakeStreamlit()
    sections = render_assessment_panels(
        {'data': {'report_view_model': {
            'version': 6, 'metrics': [], 'reproducibility_analysis': analysis,
            'resource_assessment': {}, 'adaptive_optimization': {}}}},
        st_module=fake)
    score = _sections(sections)['score']
    metrics = dict(score['metrics'])
    assert metrics['证据覆盖率'] == '70%'
    assert '区间' in metrics['可复现性得分'] and metrics['可复现性得分'] != '待核对'
    # Environment settings were never observed: no bar and no fake zero.
    assert [bar['label'] for bar in score['bars']] == ['指标偏差率　已得 40/40 分',
                                                      '代码完整性　已得 30/30 分']
    assert '环境匹配度：本维度暂无评分证据（权重 30）。' in _flat(fake)
    assert '已得 0/30 分' not in _flat(fake)


def test_no_evidence_means_no_score_and_no_progress_bar():
    analysis = build_analysis({'reproducibility_analysis_config': analysis_config()},
                              {'execution': {'status': 'insufficient_evidence'}})
    fake = FakeStreamlit()
    sections = _sections(assessment_sections({'metrics': [], 'reproducibility_analysis': analysis,
                                             'resource_assessment': {}, 'adaptive_optimization': {}}))
    assert dict(sections['score']['metrics'])['可复现性得分'] == '待核对'
    assert '尚无可评分证据（覆盖率 0%），本次不给分数或区间。' in sections['score']['notes']
    assert sections['score']['bars'] == []
    render_assessment_panels(
        {'data': {'report_view_model': {'version': 6, 'metrics': [],
                                        'reproducibility_analysis': analysis}}},
        st_module=fake)
    assert 'progress' not in [call[0] for call in fake.calls]


def test_resource_panel_states_feasibility_limits_and_local_advice():
    sections = _sections(assessment_sections(
        {'metrics': [], 'reproducibility_analysis': {}, 'adaptive_optimization': {},
         'resource_assessment': resource_data()}))
    metrics = dict(sections['resource']['metrics'])
    assert metrics['可行性结论'] == '待确认' and metrics['单次运行耗时'] == '12.00–21.00 秒'
    assert metrics['原协议总耗时'] == '待估' and metrics['估算方式'] == '静态粗预估'
    assert '本机 CPU 逻辑核数 8；GPU 当前无可见设备' in sections['resource']['notes']
    assert '补齐完整训练步数' in ' '.join(sections['resource']['notes'])
    assert '不做参数搜索' in ' '.join(sections['tuning']['notes'])
    assert dict(sections['tuning']['metrics'])['时间预算'] == '900 秒'


def test_resource_panel_quotes_the_completed_runs_own_receipts():
    resources = {**resource_data(), 'device': 'cpu', 'method': 'measured_run',
                 'actual': {'elapsed_s': 42.5, 'per_run_seconds': 21.25, 'runs': 2, 'steps': 400,
                            'peak_ram_bytes': 512 * 1024**2, 'peak_vram_bytes': None}}
    sections = _sections(assessment_sections(
        {'metrics': [], 'reproducibility_analysis': {}, 'adaptive_optimization': {},
         'resource_assessment': resources}))
    metrics = dict(sections['resource']['metrics'])
    assert metrics['单次运行耗时'] == '21.25 秒（本次实测）'
    assert metrics['原协议总耗时'] == '42.50 秒（本次实测，覆盖 2 次重复）'
    assert metrics['峰值进程内存'] == '512.00 MiB（本次实测）'
    assert metrics['估算方式'] == '本次作者训练完整运行实测'
    notes = ' '.join(sections['resource']['notes'])
    assert '不是外推值' in notes and '保持待估' not in notes
    tuning = dict(sections['tuning']['metrics'])
    assert tuning['预计单次耗时'] == '21.25 秒（本次实测）'


def test_budget_checks_and_candidates_are_listed_when_a_study_exists():
    adaptive = {'plan': {'candidate_count': 1, 'reserve_s': 40,
                         'candidates': [{'parameter': 'batch_time', 'value': 2.0, 'estimate_s': 25}]},
                'baseline_elapsed_s': 23.5, 'status': 'budget_insufficient',
                'reason': '预算无法同时容纳基线、一个候选和完整的留出确认。',
                'budget_checks': [{'phase': 'candidate_training', 'candidate': 1, 'remaining_s': 61.4,
                                   'estimate_s': 25, 'reserve_s': 65, 'admitted': False}]}
    tuning = _sections(assessment_sections(
        {'metrics': [], 'reproducibility_analysis': {}, 'resource_assessment': {},
         'adaptive_optimization': adaptive}))['tuning']
    assert dict(tuning['metrics'])['候选数'] == '1'
    assert tuning['table']['rows'] == [['batch_time', 2.0, '25']]
    assert any('候选 1 预计 25 秒' in note and '预算不足，跳过' in note
               for note in tuning['notes'])


def test_gap_panel_scopes_each_note_and_names_the_missing_side():
    analysis = build_analysis(observed_cpu_data(), {'execution': {'status': 'completed'}})
    gap = _sections(assessment_sections({'metrics': [], 'reproducibility_analysis': analysis,
                                         'resource_assessment': {},
                                         'adaptive_optimization': {}}))['gap']
    scope = analysis['metrics'][0]['scope']
    # Two metric rows share field names, so every note keeps the scope it came from.
    assert f'accuracy（{scope}） · 运行设备：论文未记录，本次为 cpu，无法配对' in gap['notes']
    assert not any(note.endswith('待核对') for note in gap['notes'] if ' · ' in note)


def test_dimension_note_names_each_check_that_stays_unscored():
    """Two unscored metrics must not merge into one ambiguous sentence."""
    analysis = {'metrics': [
        {'metric': 'accuracy', 'scope': 'cora · 测试集', 'comparability': 'reference_only',
         'difference': 0.0, 'relative_difference': 0.0, 'difference_unit': 'percentage_points'},
        {'metric': 'accuracy', 'scope': '验证集', 'comparability': 'not_comparable',
         'paper_value': .72, 'actual_value': .7, 'difference': .02,
         'difference_unit': 'percentage_points'}],
        'score': {'coverage': 0, 'value': None, 'range': None, 'dimensions': {'metrics': {
            'weight': 40, 'earned': 0, 'coverage': 0, 'checks': [
                {'label': 'accuracy（cora · 测试集）', 'weight': 20, 'score': None, 'evidence': []},
                {'label': 'accuracy（验证集）', 'weight': 20, 'score': None, 'evidence': []}]}}}}
    score = _sections(assessment_sections({'metrics': [], 'reproducibility_analysis': analysis,
                                           'resource_assessment': {},
                                           'adaptive_optimization': {}}))['score']
    note = next(item for item in score['notes'] if item.startswith('指标偏差率'))
    assert 'accuracy（cora · 测试集）：已记录差值 0 个百分点' in note
    assert 'accuracy（验证集）：指标名称或统计口径不对应' in note
    # Each table row explains itself instead of leaving the last column blank.
    assert [row[4] for row in score['table']['rows']] == [
        '已记录差值 0 个百分点、相对偏差 +0.00%；按 5% 容差直接判定会通过，'
        '但可比性为“仅参考差值”，故不计分',
        '指标名称或统计口径不对应，不做数值判定']


def test_empty_run_renders_nothing():
    fake = FakeStreamlit()
    assert render_assessment_panels({}, st_module=fake) == []
    assert fake.calls == []

