"""Source-bound restoration of old NumPy heterogeneous result-table reductions."""
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from src.experiments.author_numeric_compatibility import diagnose_ragged_summary, run_entrypoint
from test_discovered_repository_service import cpu_dependency_cache


SOURCE = '''import numpy as np
results = [[.7, .8, np.array([1., 2.], dtype=np.float32)],
           [.9, .6, np.array([3., 4.], dtype=np.float32)]]
original = [row[2].copy() for row in results]
test_mean, val_mean, weights_mean = np.mean(results, axis=0)
test_var, val_var, weights_var = np.var(results, axis=0)
assert all(np.array_equal(a, row[2]) for a, row in zip(original, results))
'''


def failed_summary(tmp_path, source=SOURCE):
    script = tmp_path / 'train.py'
    script.write_text(source, encoding='utf-8')
    sources = {script.name: hashlib.sha256(script.read_bytes()).hexdigest()}
    try:
        run_entrypoint(script, [], tmp_path, sources)
    except ValueError as error:
        return script, sources, diagnose_ragged_summary(error, script, tmp_path, sources)
    pytest.fail('The original heterogeneous reduction must genuinely fail')


def test_scalar_and_vector_means_and_variances_preserve_legacy_statistics(tmp_path):
    script, sources, fix = failed_summary(tmp_path)
    assert fix['kind'] == 'numpy_ragged_summary'
    assert [call['operation'] for call in fix['calls']] == ['mean', 'var']
    before = script.read_bytes()
    result = run_entrypoint(script, [fix], tmp_path, sources)
    np.testing.assert_allclose([result['test_mean'], result['val_mean']], [.8, .7], rtol=0, atol=1e-14)
    np.testing.assert_allclose([result['test_var'], result['val_var']], [.01, .01], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(result['weights_mean'], [2., 3.])
    np.testing.assert_array_equal(result['weights_var'], [1., 1.])
    assert script.read_bytes() == before


def test_changed_source_cannot_receive_the_recorded_summary_repair(tmp_path):
    script, sources, fix = failed_summary(tmp_path)
    script.write_text(script.read_text() + '\nprint("changed")\n')
    with pytest.raises(ValueError, match='pinned entrypoint'):
        run_entrypoint(script, [fix], tmp_path, sources)


def test_inconsistent_vector_shapes_remain_an_original_error(tmp_path):
    source = SOURCE.replace('np.array([3., 4.]', 'np.array([3., 4., 5.]')
    _, _, fix = failed_summary(tmp_path, source)
    assert fix is None


def test_other_reduction_axis_is_not_automatically_changed(tmp_path):
    _, _, fix = failed_summary(tmp_path, SOURCE.replace('axis=0', 'axis=1'))
    assert fix is None


def test_structure_change_between_recorded_reductions_is_rejected(tmp_path):
    source = SOURCE.replace('test_var, val_var, weights_var =',
                            "results = [[1., 2., np.array([1., 2., 3.])], [3., 4., np.array([4., 5., 6.])]]\n"
                            'test_var, val_var, weights_var =')
    script, sources, fix = failed_summary(tmp_path, source)
    with pytest.raises(ValueError, match='changed shape or dtype'):
        run_entrypoint(script, [fix], tmp_path, sources)


def test_explicit_dtype_and_other_keywords_are_not_overridden(tmp_path):
    _, _, fix = failed_summary(tmp_path, SOURCE.replace('axis=0', 'axis=0, dtype=np.float64'))
    assert fix is None


def test_same_named_function_argument_keeps_its_original_regular_reduction(tmp_path):
    source = SOURCE + '\ndef ordinary(results):\n    return np.mean(results, axis=0)\nregular = ordinary([[1., 2.], [3., 4.]])\n'
    script, sources, fix = failed_summary(tmp_path, source)
    assert len(fix['calls']) == 2
    result = run_entrypoint(script, [fix], tmp_path, sources)
    np.testing.assert_array_equal(result['regular'], [2., 3.])


COLUMN = 'values = np.asarray(results)[:,0]'


def with_column(line):
    return SOURCE.replace('assert all(', line + '\nassert all(')


def test_only_new_receipt_applies_to_exact_scalar_projection_and_strict_capture(tmp_path):
    from src.experiments.strict_numeric_compatibility import numeric_compatibility
    script, sources, fix = failed_summary(tmp_path, with_column(COLUMN))
    column, = fix['scalar_columns']
    assert column['scalar_index'] == 0 and column['original_expression'] == 'np.asarray(results)[:,0]'
    config = {'source_files': sources, 'numeric_compatibility': [fix]}
    assert numeric_compatibility(config, tmp_path) == [fix]
    values = run_entrypoint(script, [fix], tmp_path, sources)['values']
    assert values.dtype == object and values.tolist() == [.7, .9]
    old = deepcopy(fix)
    del old['scalar_columns']
    with pytest.raises(ValueError, match='inhomogeneous'):
        run_entrypoint(script, [old], tmp_path, sources)
    fix['scalar_columns'][0]['scalar_index'] = 1
    with pytest.raises(ValueError, match='original slice'):
        numeric_compatibility(config, tmp_path)


@pytest.mark.parametrize('line', [
    'values = np.asarray(results)', 'values = np.asarray(results)[0,:]',
    'values = np.asarray(results)[:,2]', 'values = np.asarray(results)[:,-1]',
    'values = np.asarray(results)[:,3]', 'values = np.asarray(results)[::2,0]',
    'values = np.asarray(results)[:,False]', 'values = np.asarray(results)[:,i]',
    'values = np.asarray(results, dtype=float)[:,0]', 'values = np.array(results)[:,0]',
    'values = np.asarray(other)[:,0]', 'values = np.asarray(results)[:,0].mean()',
    'def another(results):\n    values = np.asarray(results)[:,0]',
    'np = different_numpy\n' + COLUMN,
])
def test_unrelated_conversions_or_unproven_scalar_columns_are_never_changed(tmp_path, line):
    _, _, fix = failed_summary(tmp_path, with_column(line))
    assert fix['kind'] == 'numpy_ragged_summary' and 'scalar_columns' not in fix


def test_unsliced_array_failure_cannot_initiate_repair(tmp_path):
    _, _, fix = failed_summary(tmp_path, SOURCE.split('test_mean,')[0] + COLUMN + '\n')
    assert fix is None


def test_full_service_can_repair_post_training_summary_and_complete_original_command(
        tmp_path, monkeypatch, cpu_dependency_cache):
    from test_author_execution_plan import AuthorLLM
    from test_discovered_repository_service import setup_service, use_preinstalled_cache

    fixture, service, request, _ = setup_service(tmp_path, monkeypatch)
    script = fixture['workspace'] / 'train.py'
    source = script.read_text('utf-8') + '\n' + with_column(COLUMN)
    script.write_text(source, encoding='utf-8')
    fixture['snapshot']['files']['train.py'] = hashlib.sha256(script.read_bytes()).hexdigest()
    next(item for item in fixture['proposal']['citations'] if item['id'] == 'script')['quote'] = source
    service.llm = AuthorLLM(fixture)
    request['author_execution_only'] = True
    use_preinstalled_cache(monkeypatch, service, cpu_dependency_cache)
    result = service.run(request)
    assert result['state'] == 'COMPLETED', result['error']
    data = result['data']
    assert len(data['numeric_repair_attempts']) == 1
    assert data['numeric_repair_attempts'][0]['kind'] == 'numpy_ragged_summary'
    assert data['numeric_repair_attempts'][0]['scalar_columns'][0]['scalar_index'] == 0
    assert data['validation']['author_execution'][0]['optimizer_steps'] == 40
    assert data['validation']['paper_metrics_verified'] is False
    assert hashlib.sha256((Path(data['run_dir']) / 'repo/train.py').read_bytes()).hexdigest() == fixture['snapshot']['files']['train.py']
