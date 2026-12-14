import hashlib

import pytest

from src.author_unlabelled_metrics import numeric_summaries, validate_summary_labels


SOURCE = """from numpy import mean, std
def evaluate(pred, labels):
    accuracy = pred.eq(labels).sum().item() / len(labels)
    return {'test_acc': accuracy}

def train(model):
    values = []
    for run in range(3):
        model.reset_parameters()
        for epoch in range(5):
            model.train()
        scores = evaluate(pred, labels)
        for key, value in scores.items():
            print(key, value)
        values.append(scores['test_acc'])
    print(mean(values))
    print(std(values))
"""

OUTPUT = ['test_acc 0.5', 'test_acc 0.75', 'test_acc 1.0',
          '0.75', '0.2041241452319315', '{"author_command_finished": "train", "optimizer_steps": 15}']


def candidates(lines):
    return numeric_summaries({'success': True, 'steps': [
        {'id': 'train', 'success': True, 'exit_code': 0, 'stdout': '\n'.join(lines)}]})


def interpret(path, source=SOURCE, **overrides):
    file = path / 'train.py'
    file.write_text(source, encoding='utf-8')
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    rev = 'c' * 40
    packet = {'pdf': {'pages': []}, 'file_inventory': {},
              'repository': {'revision': rev, 'files': {'train.py': {'text': source, 'sha256': sha}}}}
    citation = {'id': 'trainer', 'source': 'repository', 'path': 'train.py', 'sha256': sha,
                'revision': rev, 'quote': source}
    outputs = candidates(OUTPUT)
    prints = 'print(mean(values))\n    print(std(values))'
    item = {'candidate_id': outputs[0]['id'], 'name': 'accuracy', 'split': 'test', 'unit': 'fraction',
            'aggregation': 'mean', 'runs': 3, 'column': 0, 'std_column': 1, 'citations': ['trainer'],
            'print_quote': prints, 'order_quote': prints, 'aggregation_quote': prints,
            'metric_quote': 'accuracy = pred.eq(labels).sum().item() / len(labels)', **overrides}
    return validate_summary_labels({'citations': [citation], 'metrics': [item]}, outputs, packet, path)


def test_bare_values_require_observations_and_frozen_original_reducer(tmp_path):
    record, = interpret(tmp_path)
    assert (record['value'], record['std'], record['runs']) == (0.75, 0.2041241452319315, 3)
    assert record['runs_source']['lines'] == [1, 2, 3]
    assert [ref['source'] for ref in record['output_sources']] == ['train:stdout:4', 'train:stdout:5']
    assert record['summary_source']['reset_line'] < record['summary_source']['observation_print_line']


@pytest.mark.parametrize('lines', [
    OUTPUT[3:], ['test_acc 0.5', *OUTPUT[2:]], [*OUTPUT[:4], '0.25', OUTPUT[-1]],
    ['val_acc 0.5', 'val_acc 0.75', 'val_acc 1.0', *OUTPUT],
    ['test_acc nan', *OUTPUT], ['test_acc 1e308', 'test_acc 1e308', '1e308', '0'],
])
def test_bare_values_do_not_create_a_metric_without_unique_full_series(lines):
    assert candidates(lines) == []


@pytest.mark.parametrize(('old', 'new'), [
    ("values.append(scores['test_acc'])", "values.append(scores['val_acc'])"),
    ('model.reset_parameters()', 'model.eval()'),
    ('for key, value in scores.items():', 'for key, value in other.items():'),
    ('print(key, value)', 'print(key, 1)'),
    ('from numpy import mean, std', 'from other import mean, std'),
    ('def train(model):', 'def train(model):\n    mean = model.mean'),
])
def test_run_count_and_reductions_require_matching_source(tmp_path, old, new):
    with pytest.raises(ValueError):
        interpret(tmp_path, SOURCE.replace(old, new))


@pytest.mark.parametrize('overrides', [{'runs': 4}, {'split': 'validation'}, {'name': 'loss'}])
def test_model_cannot_relabel_repetition_evidence(tmp_path, overrides):
    with pytest.raises(ValueError):
        interpret(tmp_path, **overrides)
