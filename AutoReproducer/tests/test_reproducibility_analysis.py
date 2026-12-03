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
    report = '\n'.join(assessment_lines({'reproducibility_analysis': analysis}))
    assert report_text in report and '跨数据集泛化性待评估' in report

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
