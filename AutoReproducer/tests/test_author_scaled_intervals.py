"""Percent claims need the frozen evaluator, printed samples and the same scaled column."""
import hashlib

import pytest

from src.author_claim_comparison import collect_author_metrics
from src.author_metric_context import annotate_uncertainty
from src.runtime_metrics import parse_runtime_metrics


SOURCE = r'''import numpy as arrays
import seaborn as stats
from tqdm import tqdm

def trial():
    def evaluate():
        scores, losses = [], []
        for mask in masks:
            score = pred.eq(labels[mask]).sum().item() / mask.sum().item()
            scores.append(score)
            losses.append(loss)
        return scores, losses

    best = test = 0
    for epoch in range(epochs):
        [train, valid, current], losses = evaluate()
        if valid > best:
            best = valid
            test = current
    return test, best, losses

if __name__ == '__main__':
    results = []
    for i in tqdm(range(args.runs)):
        test, validation, losses = trial()
        results.append([test, validation])
        print(f'run_{str(i + 1)} \t test_acc: {test:.4f}')
    print("Timing", seconds)
    center, second = arrays.mean(results, axis=0) * 100
    deviation = arrays.sqrt(arrays.var(results, axis=0)[0]) * 100
    values = arrays.asarray(results, dtype=object)[:, 0]
    width = arrays.max(arrays.abs(stats.utils.ci(stats.algorithms.bootstrap(values, func=arrays.mean, n_boot=1000), 95) - values.mean()))
    print(f'Summary over {args.runs} runs:')
    print(f'test acc mean = {center:.4f} ± {width * 100:.4f} \t val acc mean = {second:.4f}')
'''
VALUES = ['0.6280', '0.6543', '0.5842', '0.6127', '0.6630',
          '0.6630', '0.7133', '0.5624', '0.6149', '0.6521']
OUTPUT = '\n'.join(['begin', '---', *(f'run_{i} \t test_acc: {x}' for i, x in enumerate(VALUES, 1)),
                    'Timing 5', 'Summary over 10 runs:',
                    'test acc mean = 63.4792 ± 2.5388 \t val acc mean = 63.4792'])


def context(source=SOURCE, output=OUTPUT):
    parsed, _ = parse_runtime_metrics(output, preserve_contexts=True)
    rows = annotate_uncertainty(parsed, source, 'evaluate.py', 'a' * 64,
                                output_lines=output.splitlines(), step_id='train')
    assert not any('unit_source' in r for r in parsed)
    return next(r for r in rows if r['split'] == 'test')


def test_numbered_original_ratios_prove_a_scaled_mean_and_preserve_the_observed_interval(tmp_path):
    path = tmp_path / 'evaluate.py'
    path.write_text(SOURCE, encoding='utf-8')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    plan = {'steps': [{'id': 'train', 'entrypoint': {'source_path': path.name}}]}
    output = OUTPUT + '\n{"author_command_finished":"train","optimizer_steps":80}'
    execution = {'steps': [{'id': 'train', 'success': True, 'exit_code': 0, 'stdout': output}]}

    def collect():
        return collect_author_metrics(execution, workspace=tmp_path, plan=plan, sources={path.name: sha})

    (test, validation), errors = collect()
    assert not errors and validation['unit'] == '' and 'unit_source' not in validation
    assert test['unit'] == 'percent' and test['value'] == 63.4792 and test['runs'] == 10
    assert test['source'] == 'train:stdout:15' and test['source_quote'] == OUTPUT.splitlines()[-1]
    assert 'std' not in test and test['uncertainty_kind'] == 'bootstrap_confidence_interval'
    assert test['confidence_level'] == 95 and test['reported_uncertainty'] == 2.5388
    evidence = test['unit_source']
    assert evidence['kind'] == 'scaled_mean_of_printed_runs' and evidence['source_sha256'] == sha
    assert evidence['path'] == path.name and evidence['column'] == 0 and evidence['scale'] == 100
    assert evidence['run_unit'] == 'fraction' and evidence['scaled_printed_mean'] == pytest.approx(63.479)
    assert evidence['rounding_tolerance'] == pytest.approx(.00505)
    assert evidence['mean_expression'] == 'arrays.mean(results, axis=0) * 100'
    for key, excerpt in [('append_line', 'results.append'), ('observation_line', "print(f'run_"),
                         ('definition_line', 'center, second ='), ('print_line', "print(f'test acc mean")]:
        assert excerpt in SOURCE.splitlines()[evidence[key] - 1]
    assert evidence['observations'] == [{'run': i, 'line': i + 2,
        'source_quote': OUTPUT.splitlines()[i + 1], 'value': float(x)} for i, x in enumerate(VALUES, 1)]
    path.write_text(SOURCE + '# changed\n', encoding='utf-8')
    rows, errors = collect()
    assert errors and 'unit_source' not in rows[0] and not rows[0]['unit']


@pytest.mark.parametrize('old,new', [
    ('run_6', 'run_5'), ('run_1 ', 'run_0 '), ('run_10 ', 'run_11 '),
    ('run_7 \t test_acc: 0.7133\n', ''), ('run_9', 'run_9 \t test_acc: 0.6149\nrun_9'),
    ('0.6280', '0.628'), ('0.6280', 'nan'), ('0.6280', '0.6280%'), ('0.6280', '0.6270'),
    ('10 runs:', '9 runs:'), ('10 runs:', 'runs:'), ('63.4792', '63.4841'), ('63.4792', '63.47920'),
    ('Timing 5', 'run_11 \t test_acc: 0.6000'), ('begin', 'run_0 \t test_acc: 0.6000'),
    ('begin', 'test acc mean = 60.4280 ± 2.5388 \t val acc mean = 63.4792'),
])
def test_partial_or_inconsistent_printed_series_cannot_supply_units(old, new):
    result = context(output=OUTPUT.replace(old, new))
    assert result['unit'] == '' and 'unit_source' not in result


@pytest.mark.parametrize('old,new', [
    ('score = pred.eq(labels[mask]).sum().item() / mask.sum().item()', 'score = unknown_metric(pred)'),
    ('scores.append(score)', 'scores.append(100 * score)'),
    ('[train, valid, current], losses', 'losses, [train, valid, current]'),
    ('test = current', 'test = loss'), ('return test, best, losses', 'return losses, best, test'),
    ('results.append([test, validation])', 'results.append([validation, test])'),
    ('results = []', 'results = [prior]'), ('results.append', 'results.extend'),
    ('results.append', 'other = results\n        results.append'),
    ('print("Timing", seconds)', 'results[0][0] = 0'),
    ('{test:.4f}', '{validation:.4f}'), ('{test:.4f}', '{test:.3f}'),
    ('str(i + 1)', 'str(i + 2)'), ('range(args.runs)', 'range(9)'),
    ('center, second = ', 'second, center = '),
    ('arrays.mean(results, axis=0)', 'arrays.mean(other, axis=0)'),
    ('arrays.mean(results, axis=0)', 'arrays.mean(results, axis=1)'),
    ('arrays.mean(results, axis=0)', 'arrays.median(results, axis=0)'),
    ('arrays.mean(results, axis=0) * 100', 'arrays.mean(results, axis=0)'),
    ('arrays.mean(results, axis=0) * 100', 'arrays.mean(results, axis=0) * 10'),
    ('deviation = ', 'center = second\n    deviation = '),
    ('deviation = ', 'results[1][0] = 0\n    deviation = '),
    ("print(f'Summary", "width += 2\n    print(f'Summary"),
    ('[:, 0]', '[:, 1]'), ('arrays.asarray(results', 'arrays.asarray(other'),
    ('width * 100', 'width'), ('width * 100', 'width * 10'),
    ('import seaborn', 'arrays.mean = other\nimport seaborn'),
    ('import seaborn', 'from other import arrays\nimport seaborn'),
    ('import seaborn', 'from other import print\nimport seaborn'),
    ('import seaborn', 'range = fake_runs\nimport seaborn'),
    ('import seaborn', 'def str(i): return "3"\nimport seaborn'),
    ('if __name__', "def other(i, value):\n    print(f'run_{i} \\t test_acc: {value:.4f}')\nif __name__"),
])
def test_scaled_mean_and_bootstrap_must_be_connected_to_the_same_original_column(old, new):
    assert old in SOURCE
    result = context(source=SOURCE.replace(old, new))
    assert result['unit'] == '' and 'unit_source' not in result


def test_small_percentages_use_the_same_rule_and_column_order_can_change():
    source = SOURCE.replace('[test, validation]', '[validation, test]').replace('[:, 0]', '[:, 1]').replace(
        'center, second = arrays.mean(results, axis=0) * 100', 'second, center = 100.0 * arrays.mean(results, axis=0)')
    output = ('run_1 \t test_acc: 0.0010\nrun_2 \t test_acc: 0.0030\nSummary over 2 runs:\n'
              'test acc mean = 0.2000 ± 0.1000 \t val acc mean = 0.2000')
    result = context(source, output)
    assert result['unit'] == 'percent' and result['value'] == .2
    assert result['unit_source']['column'] == 1 and result['unit_source']['scaled_printed_mean'] == .2
