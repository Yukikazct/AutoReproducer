from copy import deepcopy

import pytest

from src.reproducibility_analysis import analysis_config, build_analysis, setting_evidence, paired_factor_effect


def _data(*, reference=.85, actual=.8, relative=-.05/.85, status='comparable', direction='higher'):
    return {'reproducibility_analysis_config': analysis_config(),
            'grounded_repository_plan': {'steps': [{'entrypoint': {'source_path': 'train.py'}}]},
            'repository': {'resolved_sha': 'revision', 'files': {'train.py': 'sha'}},
            'repository_executed': True, 'validation': {
                'author_execution': [{'step': {'id': 'train'}, 'natural_return': True,
                                      'runtime_settings': {'device': 'cpu'}}],
                'author_claim_comparison': {'metric_records': [{'id': 'm1', 'step_id': 'train', 'name': 'accuracy'}],
                    'citations': [{'id': 'pdf_device', 'page': 5}],
                    'comparisons': [{'metric': 'accuracy', 'status': status, 'direction': direction,
                        'difference': actual-reference, 'difference_unit': 'fraction', 'relative_difference': relative,
                        'reference': {'value': reference, 'citations': ['pdf_device'],
                                      'setting_evidence': {'device': {'source': 'pdf_device', 'value': 'cpu'}}},
                        'actual': {'id': 'm1', 'value': actual, 'source': 'train:stdout'}}]}}}


COMPLETED = {'execution': {'status': 'completed'}}


@pytest.mark.parametrize(('direction', 'reference', 'actual', 'shortfall'), [
    ('higher', .85, .8, 5), ('lower', .85, .8, 0), ('lower', 0.0, .1, 10),
])
def test_metric_direction_and_percentage_points(direction, reference, actual, shortfall):
    relative = (actual-reference) / reference if reference else None
    analysis = build_analysis(_data(reference=reference, actual=actual, relative=relative, direction=direction), COMPLETED)
    row = analysis['metrics'][0]
    assert row['shortfall'] == pytest.approx(shortfall)
    assert row['difference'] == pytest.approx(100*(actual-reference))
    assert row['relative_difference'] == relative
    assert analysis['score']['value'] is None
    assert analysis['score']['coverage'] == 85


def test_reference_only_retains_delta_and_reports_missing_repetitions():
    data = _data(reference=.855, actual=.85, status='reference_only')
    row = data['validation']['author_claim_comparison']['comparisons'][0]
    row['reference']['field_evidence'] = {'runs': {'status': 'verified', 'value': 100, 'source': 'pdf_device'}}
    row['actual']['field_evidence'] = {'runs': {'status': 'verified', 'value': 1, 'source': 'train:stdout'}}
    analysis = build_analysis(data, COMPLETED)
    assert analysis['metrics'][0]['difference'] == pytest.approx(-.5)
    assert analysis['metrics'][0]['shortfall'] is None and analysis['metrics'][0]['score'] is None
    assert next(factor for factor in analysis['metrics'][0]['factors'] if factor['field'] == 'runs')['status'] == 'different'
    assert analysis['generalization']['status'] == 'not_evaluated'
    assert analysis['score']['range'] == [45, 100]


def test_wrong_split_and_interrupted_execution_cannot_score():
    data = _data()
    row = data['validation']['author_claim_comparison']['comparisons'][0]
    row['reference']['field_evidence'] = {'split': {'status': 'verified', 'value': 'test'}}
    row['actual']['field_evidence'] = {'split': {'status': 'verified', 'value': 'validation'}}
    assert build_analysis(data, COMPLETED)['metrics'][0]['score'] is None
    assert build_analysis(_data(), {'execution': {'status': 'interrupted'}})['score']['coverage'] == 15


def test_custom_weights_and_stale_results():
    data = _data(reference=.85, actual=.84, relative=-.01/.85)
    data['reproducibility_analysis_config'] = analysis_config({'environment': 0, 'metrics': 100, 'code': 0})
    assert build_analysis(data, COMPLETED)['score']['value'] == 100
    data.pop('reproducibility_analysis_config')
    assert build_analysis(data, COMPLETED) == {}
    with pytest.raises(ValueError, match='权重'):
        analysis_config({'environment': 30, 'metrics': True, 'code': 69})


def test_tolerance_includes_decimal_boundary_but_not_an_unknown_relative_difference():
    data = _data(reference=.8, actual=.76, relative=(.76 - .8) / .8)
    assert build_analysis(data, COMPLETED)['metrics'][0]['score'] == 100
    for relative, expected in ((-.050001, 0), (None, None)):
        assert build_analysis(_data(relative=relative), COMPLETED)['metrics'][0]['score'] == expected


def test_observed_cpu_conflicts_with_gpu_but_parameter_dtype_is_only_context():
    from src.assessment_report import assessment_lines

    data = _data()
    observed = data['validation']['author_execution'][0]
    observed.update(parameter_dtypes=['float32'])
    observed['runtime_settings']['torch_cpu_seed'] = 0
    settings = data['validation']['author_claim_comparison']['comparisons'][0]['reference']['setting_evidence']
    settings.update(device={'value': 'nvidia a100'}, precision={'value': 'fp32'}, seed={'value': 0})
    analysis = build_analysis(data, COMPLETED)
    row = analysis['metrics'][0]
    factors = {f['field']: f['status'] for f in row['factors']}
    assert factors['device'] == 'different' and row['score'] is None
    assert factors['precision'] == factors['seed'] == 'run_unknown'
    assert [c['score'] for c in analysis['score']['dimensions']['environment']['checks']] == [0, None]
    text = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert '默认生成器种子　0' in text and '参数类型　float32' in text
    observed['runtime_settings'].update(device='cuda', torch_cpu_seed='multiple')
    analysis = build_analysis(data, COMPLETED)
    assert analysis['score']['dimensions']['environment']['coverage'] == 0
    assert '观测到多个值' in '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    observed['natural_return'] = False
    assert not build_analysis(data, COMPLETED)['metrics'][0]['runtime_context']


def test_settings_are_bound_to_existing_exact_quotations():
    refs = [{'id': 'page7', 'source': 'pdf', 'quote': 'random seed = 42; used FP32; normalized input'}]
    out = setting_evidence({'seed': 'random seed = 42', 'precision': 'used FP32', 'device': 'CPU',
                            'preprocessing': 'normalized input'}, refs)
    assert set(out) == {'seed', 'precision', 'preprocessing'}
    assert out['seed']['value'] == 42 and out['precision']['source'] == 'page7'


def test_setting_quotes_preserve_token_boundaries_and_short_device_names():
    refs = [{'id': 'source', 'source': 'pdf', 'quote': 'We used CPU and random seed = 428.'}]
    out = setting_evidence({'device': 'CPU', 'seed': 'random seed = 42'}, refs)
    assert list(out) == ['device'] and out['device']['value'] == 'cpu'


@pytest.mark.parametrize(('citation', 'selected'), [
    ('We used random seeds 1, 2, and 3.', 'random seeds 1, 2, and 3'),
    ('Training used seed 1 or seed 2.', 'seed 2'),
    ('Training used seeds 10–20.', 'seeds 10'),
])
def test_seed_list_cannot_be_reduced_to_one_fixed_training_seed(citation, selected):
    refs = [{'id': 'p', 'source': 'pdf', 'quote': citation}]
    evidence = setting_evidence({'seed': selected}, refs)['seed']
    assert evidence['value'] == evidence['quote'] and evidence['quote'] in citation
    data = _data()
    row = data['validation']['author_claim_comparison']['comparisons'][0]
    row['reference']['setting_evidence']['seed'] = {**evidence, 'value': 1}  # Earlier archive format
    data['validation']['author_execution'][0]['runtime_settings']['seed'] = 42
    factor = next(f for f in build_analysis(data, COMPLETED)['metrics'][0]['factors'] if f['field'] == 'seed')
    assert factor['paper']['value'] == evidence['quote'] and factor['status'] == 'context_only'
    refs[0]['quote'] += ' For the ablation we fixed seed 42.'
    assert setting_evidence({'seed': 'seed 42'}, refs)['seed']['value'] == 42


def test_paired_effect_uses_both_actual_holdout_seeds():
    data = {'study_sha256': 'hash', 'status': 'tested_no_gain',
            'selected_candidate': {'parameter': 'learning_rate', 'value': .5},
            'confirmation': [{'status': 'completed', 'seed': seed, 'metric': 'mae', 'baseline': .8,
                              'candidate': value} for seed, value in ((2021, .7), (2022, .9))]}
    result = paired_factor_effect(data)
    assert [row['difference'] for row in result['pairs']] == pytest.approx([-.1, .1])
    altered = deepcopy(data)
    altered['confirmation'][1]['status'] = 'timed_out'
    assert paired_factor_effect(altered) is None


def _variation_data():
    # TDGNN-s / Wisconsin, Table 3. The author's stdout is a fraction and
    # the PDF reports a percentage (docs/evidence/tdgnn_wisconsin_browser_20261204.json).
    actual, paper = .8535294117647061, 85.47
    data = _data(reference=paper, actual=actual, status='reference_only')
    comparison = data['validation']['author_claim_comparison']
    row = comparison['comparisons'][0]
    row.update(difference=100 * actual - paper, difference_unit='percentage_points')
    row['reference'].update(unit='percent', aggregation='mean', std=3.88, field_evidence={
        'unit': {'status': 'verified', 'value': 'percent'},
        'aggregation': {'status': 'verified', 'value': 'mean', 'quote': 'accuracy (%) ±stdev over 8 datasets'},
        'runs': {'status': 'verified', 'value': 100}})
    row['actual'].update(unit='fraction', aggregation='mean', field_evidence={
        'runs': {'status': 'verified', 'value': 100}})
    comparison['metric_records'][0].update(value=actual, unit='fraction', aggregation='mean', runs=100,
        std=.037250257708456254, source='train:stdout', source_quote='Acc: 0.8535294117647061 Std: 0.037250257708456254')
    return data


@pytest.mark.parametrize('layout', ['numbered', 'explicit_list'])
def test_printed_run_spread_and_confidence_width_are_separate_and_log_bound(layout):
    from src.assessment_report import assessment_lines
    data = _data(actual=80, reference=81, status='reference_only')
    comparison = data['validation']['author_claim_comparison']
    record = comparison['metric_records'][0]
    values = [.77, .80, .83]
    rows = [f'run_{i} test_acc: {v:.4f}' for i, v in enumerate(values, 1)]
    evidence = [{'run': i, 'line': i, 'value': v, 'source_quote': rows[i - 1]} for i, v in enumerate(values, 1)]
    if layout == 'explicit_list':
        rows = ['test acc list:[0.7700, 0.8000, 0.8300]']
        for obs in evidence:
            obs.update(line=1, source_quote=rows[0])
    record.update(unit='percent', split='test', value=80, runs=3, aggregation='mean', source=f'train:stdout:{len(rows)+1}',
                  uncertainty_kind='bootstrap_confidence_interval', reported_uncertainty=2.1,
                  unit_source={'kind': 'scaled_mean_of_printed_runs', 'scale': 100, 'run_unit': 'fraction',
                               'layout': layout, 'path': 'train.py', 'source_sha256': 'sha', 'observations': evidence,
                               'scaled_printed_mean': 80., 'rounding_tolerance': .00505})
    step = {'id': 'train', 'success': True, 'stdout': '\n'.join([*rows, 'test acc mean = 80.0000 ± 2.1000'])}
    data['execution'] = {'steps': [step]}
    analysis = build_analysis(data, COMPLETED)
    metric = analysis['metrics'][0]
    assert metric['printed_accuracy_series']['sample_std_pp'] == pytest.approx(3)
    assert metric['reported_variation']['actual']['value'] == 2.1
    assert metric['score'] is None and 'repetitions' not in metric
    text = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert '77%–83%' in text and '样本标准差约为 3 个百分点' in text
    assert metric['printed_accuracy_series']['observation_lines'] == list(range(1, len(rows)+1))
    # Preserve the mean but falsify the spread, keeping the original source quotes.
    evidence[0]['value'], evidence[2]['value'] = .75, .85
    assert build_analysis(data, COMPLETED)['metrics'][0]['printed_accuracy_series'] is None
    evidence[0]['value'], evidence[2]['value'] = .77, .83
    step['stdout'] = step['stdout'].replace('0.8000', '0.9000')
    assert build_analysis(data, COMPLETED)['metrics'][0]['printed_accuracy_series'] is None


def test_reported_variation_preserves_scales_and_does_not_promote_a_reference_comparison():
    from src.assessment_report import assessment_lines

    data = _variation_data()
    result = build_analysis(data, COMPLETED)
    metric = result['metrics'][0]
    variation = metric['reported_variation']
    assert metric['score'] is None and metric['comparability'] == 'reference_only'
    assert variation['actual']['value'] == pytest.approx(3.7250257708456256)
    assert variation['reference']['value'] == 3.88
    assert variation['gap_in_observed_sd'] == pytest.approx(.117058823529 / 3.7250257708456256)
    text = '\n'.join(assessment_lines({'reproducibility_analysis': result}))
    assert '本次作者输出的标准差为 3.725 个百分点' in text
    assert '论文的标准差为 3.88 个百分点' in text
    assert '100 次运行标准差的 0.03142 倍' in text


@pytest.mark.parametrize('kind', ['bootstrap_confidence_interval', 'standard_error', 'unknown'])
def test_confidence_widths_and_unknown_error_bars_are_never_run_standard_deviations(kind):
    data = _variation_data()
    comparison = data['validation']['author_claim_comparison']
    record = comparison['metric_records'][0]
    record.pop('std')
    record.update(reported_uncertainty=.0037, uncertainty_kind=kind, confidence_level=95)
    comparison['comparisons'][0]['actual']['std'] = .3  # Stale proposal cannot supply an observed SD.
    variation = build_analysis(data, COMPLETED)['metrics'][0]['reported_variation']
    assert variation['actual']['value'] == pytest.approx(.37)
    assert variation['actual']['kind'] == ('unspecified' if kind == 'unknown' else kind)
    assert ('confidence_level' in variation['actual']) is (kind == 'bootstrap_confidence_interval')
    assert 'gap_in_observed_sd' not in variation


@pytest.mark.parametrize('case', ['unit_unknown', 'mixed_split', 'interrupted', 'stale_mean', 'zero_sd'])
def test_gap_relative_to_run_variation_needs_matching_means_units_and_positive_sd(case):
    data = _variation_data()
    comparison = data['validation']['author_claim_comparison']
    row, record = comparison['comparisons'][0], comparison['metric_records'][0]
    if case == 'unit_unknown':
        row['reference']['field_evidence']['unit']['status'] = 'unknown'
    elif case == 'mixed_split':
        row['reference']['split'], row['actual']['split'] = 'test', 'train'
    elif case == 'stale_mean':
        record['value'] = .5
    elif case == 'zero_sd':
        record['std'] = 0.0
    conclusion = {'execution': {'status': 'failed'}} if case == 'interrupted' else COMPLETED
    variation = build_analysis(data, conclusion)['metrics'][0]['reported_variation']
    assert 'gap_in_observed_sd' not in variation


@pytest.mark.parametrize(('passes', 'status', 'expected', 'seeds', 'report_text'), [
    ((True, True), 'validated_gain', 'threshold_met', [], '均达到预设门槛'),
    ((True, False), 'tested_no_gain', 'threshold_not_met', [2022], '种子 2022 的留出集上未达到预设门槛'),
])
def test_generalization_reports_only_completed_paired_holdout(passes, status, expected, seeds, report_text):
    from src.assessment_report import assessment_lines

    data = _data()
    data['optimization'] = {'study_sha256': 'frozen-study', 'status': status,
                            'selected_candidate': {'parameter': 'learning_rate', 'value': .003},
                            'confirmation': [{'status': 'completed', 'seed': seed, 'metric': 'mae', 'pass': passed,
                                              'baseline': .8, 'candidate': .7 if passed else .9}
                                             for seed, passed in zip((2021, 2022), passes)]}
    analysis = build_analysis(data, COMPLETED)
    assert analysis['generalization']['status'] == 'holdout_evaluated'
    holdout = analysis['generalization']['holdout_confirmation']
    assert (holdout['status'], holdout['seeds_below_threshold']) == (expected, seeds)
    assert holdout['evidence'] == 'optimization.confirmation'
    assert holdout['seed_spread']['baseline'] == 0
    assert holdout['seed_spread']['candidate'] == pytest.approx(0 if all(passes) else .2)
    assert holdout['effect_reversed'] == (not all(passes))
    report = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert report_text in report and '跨数据集泛化性待评估' in report
    assert ('效果方向相反' in report) == (not all(passes))

    data['optimization']['confirmation'][1]['metric'] = 'rmse'
    assert build_analysis(data, COMPLETED)['generalization']['status'] == 'not_evaluated'
    data['optimization']['confirmation'][1].update(metric='mae', status='interrupted')
    assert build_analysis(data, COMPLETED)['generalization']['status'] == 'not_evaluated'


def test_resource_shortlist_does_not_require_legacy_model_suggestions(tmp_path):
    from src.agents.report_generator import ReportGeneratorAgent

    decision = {'status': 'ready', 'candidate_count': 1, 'reserve_s': 70,
                'candidates': [{'parameter': 'learning_rate', 'value': .003, 'estimate_s': 20}]}
    data = {'study_resource_assessment': {'study': decision},
            'optimization': {'mode': 'validate', 'status': 'tested_no_gain',
                             'resource_plan': decision, 'suggestions': decision['candidates'],
                             'reason': '没有候选在固定验证集超过实测基线',
                             'trials': [{'candidate': 1, 'status': 'completed', 'elapsed_s': 19}]}}
    report = ReportGeneratorAgent.build_report(data, report_path=tmp_path / 'report.md')
    assert '## 算力感知调优' in report and '预计 20 秒' in report
    assert '真实候选记录' in report


def test_fixed_dlinear_scalar_test_records_keep_their_reference_only_scope():
    from src.repository_profiles import get_profile
    from src.repository_reproduction import spec_digest

    profile = get_profile('dlinear_etth1_reference')
    frozen = spec_digest(profile)
    record = {'name': 'mse', 'value': .38, 'unit': 'scalar', 'split': 'test',
              'spec_sha256': frozen, 'source': 'train_and_eval.stdout.log'}
    data = {'experiment_spec': profile, 'spec_sha256': frozen, 'reproducibility_analysis_config': analysis_config(),
            'validation': {'metric_records': [record]}}
    row = build_analysis(data, COMPLETED)['metrics'][0]
    assert row['metric'] == 'mse' and row['difference'] == pytest.approx(.005)
    assert row['comparability'] == 'reference_only' and row['score'] is None
    assert row['evidence']['paper'] == [profile['paper']['reference_source']]
    record['split'] = 'validation'
    assert build_analysis(data, COMPLETED)['metrics'][0]['difference'] is None
    record['spec_sha256'] = 'another run'
    assert build_analysis(data, COMPLETED)['metrics'][0]['actual_value'] is None


def test_fixed_profile_code_score_requires_the_recorded_author_arguments():
    from src.repository_profiles import get_profile

    profile = get_profile('dlinear_etth1_reference')
    step = next(s for s in profile['steps'] if s['kind'] == 'train')
    actual = {'id': step['id'], 'executed': True, 'exit_code': 0, 'argv': ['/venv/python', *step['argv'][1:]]}
    data = {'experiment_spec': profile, 'reproducibility_analysis_config': analysis_config(),
            'execution': {'steps': [actual]}}
    def command_score():
        score = build_analysis(data, COMPLETED)['score']
        return score['dimensions']['code']['checks'][1]['score']
    assert command_score() == 100
    actual['argv'].extend(['--train_epochs', '1'])
    assert command_score() is None


def _strict_data(unit='percent'):
    from src.repository_reproduction import spec_digest

    accuracy = unit != 'scalar'
    metric = {'name': 'accuracy' if accuracy else 'cross_entropy', 'unit': unit,
              'reference': 82 if unit == 'percent' else .82}
    protocol = {'protocol_sha256': 'protocol', 'dataset': {'name': 'Cora', 'split': 'public split',
                'preprocessing': 'normalize features'}, 'repetitions': {'count': 3, 'aggregation': 'mean'},
                'metrics': [metric]}
    plan = {'plan_sha256': 'plan', 'experiment_protocol': protocol}
    digest = spec_digest(plan)
    runs = [{'index': i, metric['name']: v, 'predictions_match': True, 'numpy_torch_crosscheck': True}
            for i, v in enumerate((.76, .8, .84))]
    return {'grounded_repository_plan': plan, 'spec_sha256': digest,
            'reproducibility_analysis_config': analysis_config(),
            'validation': {'paper_metrics_verified': True, 'protocol_pass': True, 'independent_metrics_pass': True,
                'strict_plan_verification': {'status': 'verified', 'plan_sha256': 'plan', 'protocol_sha256': 'protocol'},
                'training_summary': {'complete': True, 'runs_required': 3, 'runs_completed': 3},
                'capture': {'kind': 'torch_classification_series', 'pass': True, 'training_device': 'cuda', 'spec_sha256': digest},
                'independent_metrics': {'device': 'cpu', 'pass': True, 'aggregation': 'mean', 'spec_sha256': digest, 'runs': runs},
                'comparisons': [{**metric, 'actual': 80 if unit == 'percent' else .8,
                                 'direction': 'maximize' if accuracy else 'minimize'}]}}


@pytest.mark.parametrize('unit,spread,worse', [('percent', 4, 2), ('fraction', 4, 2), ('scalar', .04, 1)])
def test_strict_repetitions_compare_every_independent_run_in_paper_units(unit, spread, worse):
    from src.assessment_report import assessment_lines

    analysis = build_analysis(_strict_data(unit), COMPLETED)
    row = analysis['metrics'][0]
    series = row['repetitions']
    assert row['scope'] == 'Cora · 测试集' and series['training_device'] == 'cuda'
    assert series['sample_std'] == pytest.approx(spread)
    assert series['range'] == pytest.approx([76, 84] if unit == 'percent' else [.76, .84])
    assert series['below_reference_count'] == worse
    assert row['score'] == 100 and analysis['generalization']['tested_settings'] == ['Cora']
    text = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert '3 次独立复算' in text and 'normalize features' in text and 'public split' in text
    assert '重复次数 · 一致' in text and f'{worse} 次表现低于论文参考值' in text
    assert ('样本标准差为 4 个百分点' in text) == (unit != 'scalar')


@pytest.mark.parametrize('invalid', ['truncated', 'duplicate', 'mismatch', 'failed', 'other_plan', 'wrong_source',
                                     'aggregate_mismatch', 'aggregate_failed'])
def test_strict_repetitions_require_complete_matching_evidence(invalid):
    from src.assessment_report import assessment_lines

    data = _strict_data()
    measured = data['validation']['independent_metrics']
    runs = measured['runs']
    if invalid == 'truncated':
        runs.pop()
    elif invalid == 'duplicate':
        runs[1]['index'] = 0
    elif invalid == 'mismatch':
        runs[0]['accuracy'] = .99
    elif invalid == 'failed':
        runs[0]['predictions_match'] = False
    elif invalid == 'other_plan':
        data['grounded_repository_plan']['experiment_protocol']['dataset']['name'] = 'Other'
    elif invalid == 'aggregate_mismatch':
        measured['accuracy'] = .81
    elif invalid == 'aggregate_failed':
        measured['predictions_match'] = False
    else:
        measured['spec_sha256'] = 'unrelated'
    analysis = build_analysis(data, COMPLETED)
    row = analysis['metrics'][0]
    assert 'repetitions' not in row and row['dataset'] is None
    assert row['actual_value'] == 80 and row['difference'] == -2
    assert row['comparability'] == 'reference_only' and row['score'] is None
    text = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert '未能相互核实' in text and '论文相对高估' not in text


def _strict_with_training_runs():
    from src.repository_reproduction import spec_digest

    data = _strict_data()
    plan, validation = data['grounded_repository_plan'], data['validation']
    plan['metrics'] = [{**plan['experiment_protocol']['metrics'][0], 'direction': 'maximize'}]
    plan['capture'] = {'expected_runs': 3, 'expected_test_samples': [100, 100, 100]}
    data['spec_sha256'] = spec_digest(plan)
    capture, measured = validation['capture'], validation['independent_metrics']
    for receipt in (capture, measured):
        receipt.update(spec_sha256=data['spec_sha256'], test_samples=[100, 100, 100])
    capture['runs'] = []
    for run in measured['runs']:
        run['test_samples'] = 100
        capture['runs'].append({'index': run['index'], 'natural_return': False, 'native_loop_completed': True,
                                'test_samples': 100, 'validation_selection': {'accuracy': run['accuracy']}})
    validation['completion_checks'] = {'author_metric_reconciled': True, 'paper_reference_met': True}
    return data


@pytest.mark.parametrize('conflict', [
    'short_capture', 'duplicate_capture', 'incomplete_loop', 'changed_split', 'changed_summary',
    'selected_accuracy', 'failed_reconciliation', 'reversed_direction',
])
def test_conflicting_training_receipts_cannot_score_independent_runs(conflict):
    data = _strict_with_training_runs()
    validation = data['validation']
    training = validation['capture']['runs']
    assert build_analysis(data, COMPLETED)['metrics'][0]['score'] == 100
    if conflict == 'short_capture':
        training.pop()
    elif conflict == 'duplicate_capture':
        training[1]['index'] = 0
    elif conflict == 'incomplete_loop':
        training[1]['native_loop_completed'] = False
    elif conflict == 'changed_split':
        training[1]['test_samples'] = 99
    elif conflict == 'changed_summary':
        validation['training_summary']['test_samples'] = [100, 99, 100]
    elif conflict == 'selected_accuracy':
        training[1]['validation_selection']['accuracy'] = .81
    elif conflict == 'failed_reconciliation':
        validation['completion_checks']['author_metric_reconciled'] = False
    else:
        validation['comparisons'][0]['direction'] = 'minimize'
    metric = build_analysis(data, COMPLETED)['metrics'][0]
    assert metric['comparability'] == 'reference_only' and metric['score'] is None
    assert 'repetitions' not in metric and metric['reference_shortfall'] is None


def test_valid_training_and_failed_reference_still_score_the_gap():
    data = _strict_with_training_runs()
    validation = data['validation']
    validation['completion_checks']['paper_reference_met'] = False
    for trained, measured in zip(validation['capture']['runs'], validation['independent_metrics']['runs']):
        trained['validation_selection']['accuracy'] = measured['accuracy'] = .6
    validation['comparisons'][0]['actual'] = 60
    metric = build_analysis(data, COMPLETED)['metrics'][0]
    assert metric['score'] == 0 and metric['shortfall'] == 22


def test_legacy_summary_only_loses_score_for_explicitly_failed_completion():
    data = _strict_data()
    validation = data['validation']
    for key in ('strict_plan_verification', 'capture', 'independent_metrics'):
        del validation[key]
    assert build_analysis(data, COMPLETED)['metrics'][0]['score'] == 100
    validation['completion_checks'] = {'all_native_runs_evaluated': False}
    metric = build_analysis(data, COMPLETED)['metrics'][0]
    assert metric['score'] is None and metric['comparability'] == 'reference_only'


def test_modified_author_reference_cannot_establish_a_shortfall():
    from src.assessment_report import assessment_lines

    data = _data(status='reference_only')
    data['validation']['source_modified'] = True
    analysis = build_analysis(data, COMPLETED)
    text = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert '实测减论文 -5 个百分点' in text and '论文相对高估' not in text
