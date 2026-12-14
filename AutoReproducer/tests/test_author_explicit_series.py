"""Raw lists, scaled summaries and CI widths must belong to one author computation."""
import hashlib

import pytest

from src.author_claim_comparison import collect_author_metrics
from src.author_metric_context import annotate_uncertainty
from src.runtime_metrics import parse_runtime_metrics


SOURCE = r'''import numpy as arrays
import seaborn as stats
import torch as tensor
from tqdm import tqdm

def evaluate():
    scores, losses = [], []
    with tensor.no_grad():
        for mask in masks:
            pred = logits[mask].argmax(dim=1)
            score = pred.eq(labels[mask]).sum().item() / mask.sum().item()
            scores.append(score)
            losses.append(loss.item())
    return scores, losses

def run():
    best = test = 0
    for epoch in range(epochs):
        [train, valid, current], losses = evaluate()
        if valid > best:
            best = valid
            test = current
    return best, test, losses

if __name__ == '__main__':
    left = []
    right = []
    for i in tqdm(range(args.runs)):
        print(f'run:{i}')
        train, test, losses = run()
        left.append(train)
        right.append(test)
    for j in range(args.runs):
        print('{} : {}'.format(j, right[j]))
    average = arrays.mean(arrays.array(right))
    spread = arrays.max(arrays.abs(
        stats.utils.ci(stats.algorithms.bootstrap(arrays.array(right), func=arrays.mean, n_boot=1000), 95)
        - arrays.array(right).mean()))
    print(f'test acc mean = {average * 100:.4f} ± {spread * 100:.4f}')
    other = arrays.mean(arrays.array(left))
    other_err = width = arrays.max(arrays.abs(
        stats.utils.ci(stats.algorithms.bootstrap(arrays.array(left), func=arrays.mean, n_boot=1000), 95)
        - arrays.array(left).mean()))
    print(f'train acc mean = {other * 100:.4f} ± {other_err * 100:.4f}')
    print('train acc list:{}\ntest acc list:{}'.format(left, right))
    print('finish')
'''
VALUES = [0.37264150943396224, 0.17570754716981132, 0.25471698113207547, 0.17099056603773585,
          0.35377358490566035, 0.30778301886792453, 0.3856132075471698, 0.3785377358490566,
          0.3596698113207547, 0.33962264150943394]
TRAIN = [0.75, 0.4, 0.45, 0.4, 0.65, 0.25, 0.5, 0.6, 0.6, 0.3]
SUMMARY = 'test acc mean = 30.9906 ± 5.0130'
OUTPUT = '\n'.join([*(f'run:{i}' for i in range(10)), *(f'{i} : {v}' for i, v in enumerate(VALUES)),
                    SUMMARY, 'train acc mean = 49.0000 ± 9.0000',
                    f'train acc list:{TRAIN}', f'test acc list:{VALUES}', 'finish'])


def context(source=SOURCE, output=OUTPUT):
    rows, errors = parse_runtime_metrics(output, preserve_contexts=True)
    assert not errors
    annotated = annotate_uncertainty(rows, source, 'evaluate.py', 'a' * 64,
                                     output_lines=output.splitlines(), step_id='train')
    assert all('unit_source' not in r for r in rows)
    return next(r for r in annotated if r['split'] == 'test')


def test_explicit_lists_bind_to_separate_observed_splits_and_frozen_source(tmp_path):
    path = tmp_path / 'evaluate.py'
    path.write_text(SOURCE, encoding='utf-8')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    plan = {'steps': [{'id': 'fit', 'entrypoint': {'source_path': path.name}}]}
    execution = {'steps': [{'id': 'fit', 'success': True, 'exit_code': 0, 'stdout': OUTPUT}]}

    def collect():
        return collect_author_metrics(execution, workspace=tmp_path, plan=plan, sources={path.name: sha})

    (test, train), errors = collect()
    assert not errors
    for row, split, value, width, numbers, line in [(test, 'test', 30.9906, 5.013, VALUES, 24),
                                                  (train, 'train', 49.0, 9., TRAIN, 23)]:
        assert row['split'] == split and row['unit'] == 'percent' and row['runs'] == 10
        assert row['value'] == value and row['reported_uncertainty'] == width and 'std' not in row
        assert row['uncertainty_kind'] == 'bootstrap_confidence_interval' and row['confidence_level'] == 95
        quote = OUTPUT.splitlines()[line - 1]
        assert row['runs_source'] == {'kind': 'observed_explicit_list', 'value': 10,
            'source': f'fit:stdout:{line}', 'source_quote': quote}
        proof = row['unit_source']
        assert proof['kind'] == 'scaled_mean_of_printed_runs' and proof['layout'] == 'explicit_list'
        assert proof['source_sha256'] == sha and proof['path'] == path.name and proof['scale'] == 100
        assert proof['run_unit'] == 'fraction' and proof['rounding_tolerance'] == pytest.approx(.00005)
        assert proof['scaled_printed_mean'] == pytest.approx(100 * sum(numbers) / len(numbers))
        assert proof['observations'] == [{'run': i, 'value': v, 'line': line, 'source_quote': quote}
                                         for i, v in enumerate(numbers, 1)]
        for key, literal in [('append_line', '.append('), ('definition_line', proof['mean_expression']),
                             ('print_line', proof['scale_expression']), ('observation_line', 'acc list:')]:
            assert literal in SOURCE.splitlines()[proof[key] - 1]
    path.write_text(SOURCE + '# revision\n', encoding='utf-8')
    rows, errors = collect()
    assert errors and not rows[0]['unit'] and 'unit_source' not in rows[0]


@pytest.mark.parametrize('old,new', [
    ('tensor.no_grad()', 'unknown_context()'),
    ('score = pred.eq(labels[mask]).sum().item() / mask.sum().item()', 'score = physical_measurement()'),
    ('scores.append(score)', 'scores.append(100 * score)'),
    ('right.append(test)', 'right.append(losses)'),
    ('right.append(test)', 'right.append(test)\n        right.append(train)'),
    ('right = []', 'right = [previous]'),
    ('print(f\'run:{i}\')', 'print(f\'run:{i+1}\')'),
    ('right.append(test)', 'right.append(test)\n        if stop: break'),
    ('average = ', 'alias = right\n    average = '),
    ('average = ', 'right[0] = hidden\n    average = '),
    ('average = arrays.mean(arrays.array(right))', 'average = arrays.mean(arrays.array(left))'),
    ('average = arrays.mean', 'average = arrays.median'),
    ('average * 100', 'other * 100'), ('average * 100', 'average * 10'),
    ('spread * 100', 'spread'), ('average * 100:.4f', 'average * 100:.3f'),
    ('format(left, right)', 'format(right, left)'),
    ('format(left, right)', 'format(left, left)'),
    ('other = ', 'right.clear()\n    other = '),
    ('import seaborn', 'arrays.mean = unknown\nimport seaborn'),
    ('import seaborn', 'print = fake\nimport seaborn'),
    ('import seaborn', "def duplicate(a, b):\n    print(f'test acc mean = {a:.4f} ± {b:.4f}')\nimport seaborn"),
])
def test_missing_evaluator_or_mismatched_original_print_cannot_establish_units(old, new):
    assert old in SOURCE
    result = context(SOURCE.replace(old, new))
    assert result['unit'] == '' and 'unit_source' not in result and 'runs' not in result


@pytest.mark.parametrize('old,new', [
    ('run:7', 'run:6'), ('run:9\n', ''), ('run:0', 'run:10\nrun:0'),
    ('30.9906', '30.9907'), ('30.9906', '30.99060'),
    ('test acc list:', 'validation acc list:'), ('test acc list:', 'test acc list:[0.1, 0.2]\ntest acc list:'),
    (str(VALUES), str(TRAIN)), (str(VALUES), str(VALUES[:-1])),
    (str(VALUES), str(VALUES[::-1])), ('0 : 0.37264150943396224', '0 : 0.38'),
    ('run:9', 'run:9\nmodel on dataset toy, in 9 repeated experiments:'),
    (str(VALUES), '[0.309906, 0.309906]'), (str(VALUES), '[nan, 1]'),
    (str(VALUES), '[1, False]'), (str(VALUES), '[1, invoke()]'), (str(VALUES), ''),
    ('finish', SUMMARY),
])
def test_malformed_incomplete_or_unverified_list_leaves_ci_without_inferred_unit(old, new):
    result = context(output=OUTPUT.replace(old, new))
    assert not result['unit'] and 'runs' not in result and 'unit_source' not in result
    assert result['uncertainty_kind'] == 'bootstrap_confidence_interval' and 'std' not in result


@pytest.mark.parametrize('old,new', [
    ('bootstrap(arrays.array(right)', 'bootstrap(arrays.array(left)'),
    ('func=arrays.mean', 'func=arrays.median'),
    ('from tqdm import tqdm', 'from tqdm import tqdm\nstats.utils.ci = unsupported'),
    ('- arrays.array(right).mean()', '- arrays.array(left).mean()'),
    ('spread = arrays.max', 'spread = 2 * arrays.max'),
])
def test_derived_or_mismatched_interval_is_not_promoted_to_bootstrap(old, new):
    result = context(SOURCE.replace(old, new))
    assert not result['unit'] and 'uncertainty_source' not in result and 'runs' not in result


def test_direct_mean_and_single_literal_f_string_list():
    source = SOURCE.replace('average = arrays.mean(arrays.array(right))', 'average = arrays.mean(right)').replace(
        r"print('train acc list:{}\ntest acc list:{}'.format(left, right))", "print(f'test acc list:{right}')")
    row = context(source, OUTPUT.replace(f'train acc list:{TRAIN}\n', ''))
    assert row['unit'] == 'percent' and row['runs'] == 10
    assert row['unit_source']['mean_expression'] == 'arrays.mean(right)'
