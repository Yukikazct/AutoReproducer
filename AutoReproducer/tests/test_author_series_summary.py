import hashlib

import pytest

from src.author_claim_comparison import collect_author_metrics


SOURCE = """import numpy as library
scores = []
for i in range(3):
    print('Split {}:'.format(i + 1))
    value = evaluate(i)
    print('Test accuracy: {:.3f}'.format(value))
    scores.append(value)
print('Result A {:.4f} / B {:.4f}'.format(library.mean(scores), library.std(scores)))
"""
FSTRING = SOURCE.replace("'Split {}:'.format(i + 1)", "f'Split {i + 1}:'").replace(
    "'Test accuracy: {:.3f}'.format(value)", "f'Test accuracy: {value:.3f}'").replace(
    "'Result A {:.4f} / B {:.4f}'.format(library.mean(scores), library.std(scores))",
    "f'Result A {library.mean(scores):.4f} / B {library.std(scores):.4f}'")
OUTPUT = [
    'Split 1:', 'Test loss: 0.2', 'Test accuracy: 0.800',
    'Split 2:', 'Test loss: 0.6', 'Test accuracy: 0.900',
    'Split 3:', 'Test loss: 0.3', 'Test accuracy: 0.850',
    'Result A 0.8500 / B 0.0408', '{"author_command_finished": "train", "optimizer_steps": 60}',
]


def collect(tmp_path, source=SOURCE, lines=OUTPUT, **step_fields):
    raw = source.encode()
    (tmp_path / 'train.py').write_bytes(raw)
    execution = {'steps': [{'id': 'train', 'success': True, 'exit_code': 0,
                            'stdout': '\n'.join(lines), **step_fields}]}
    plan = {'steps': [{'id': 'train', 'entrypoint': {'source_path': 'train.py'}}]}
    records, errors = collect_author_metrics(execution, workspace=tmp_path, plan=plan,
                                             sources={'train.py': hashlib.sha256(raw).hexdigest()})
    assert not errors
    return records


@pytest.mark.parametrize('source', [SOURCE, FSTRING])
def test_reconstructs_numbered_results_and_their_terminal_reductions(tmp_path, source):
    rows = collect(tmp_path, source)
    assert [(r['name'], r['value']) for r in rows] == [('loss', .3), ('accuracy', .85)]
    row = rows[-1]
    assert (row['std'], row['runs'], row['aggregation'], row['unit'], row['split']) == (.0408, 3, 'mean', '', 'test')
    assert row['source'] == 'train:stdout:10' and row['source_quote'] == OUTPUT[9]
    assert row['runs_source']['observation_lines'] == [3, 6, 9]
    assert row['runs_source']['marker_lines'] == [1, 4, 7]
    assert row['uncertainty_source']['sha256'] == hashlib.sha256(source.encode()).hexdigest()
    assert row['uncertainty_source']['reduction_line'] == 8


@pytest.mark.parametrize(('old', 'new'), [
    ('scores.append(value)', 'scores.append(other)'),
    ('library.std(scores)', 'library.std(scores, ddof=1)'),
    ('library.std(scores)', 'library.std(other_scores)'),
    ('    scores.append(value)', '    other = scores\n    scores.append(value)'),
    ('import numpy as library', 'import numpy as library\nlibrary = other'),
    ('import numpy as library', 'import numpy as library\nprint = other'),
    ('    scores.append(value)', '    value += 1\n    scores.append(value)'),
])
def test_requires_an_unaliased_list_and_identical_printed_and_appended_observations(tmp_path, old, new):
    assert all('runs_source' not in row for row in collect(tmp_path, SOURCE.replace(old, new)))


@pytest.mark.parametrize(('old', 'new'), [
    ('Split 2:', 'Split 4:'), ('Split 2:', 'Split 1:'),
    ('Test accuracy: 0.900', 'Test accuracy: 0.55'), ('Test accuracy: 0.900', 'Test accuracy: 0.900\nTest accuracy: 0.900'),
    ('A 0.8500', 'A 0.9000'), ('B 0.0408', 'B 0.0300'), ('B 0.0408','B 0.04'),
    ('"train"', '"other"'), ('B 0.0408', 'B 0.0408\nother final result'),
])
def test_rejects_incomplete_or_inconsistent_stdout(tmp_path, old, new):
    rows = collect(tmp_path, lines=[line.replace(old, new) for line in OUTPUT])
    assert all('runs_source' not in row for row in rows)


def test_rejects_epoch_counts_and_preserves_authoritative_structured_metrics(tmp_path):
    source = SOURCE.replace('Split ', 'Epoch ')
    assert all('runs_source' not in row for row in collect(tmp_path, source,
                [line.replace('Split ', 'Epoch ') for line in OUTPUT]))
    rows = collect(tmp_path, metric_records={'accuracy': .7})
    assert len(rows) == 1 and rows[0]['value'] == .7 and 'runs' not in rows[0]


@pytest.mark.parametrize(('label', 'proven'), [('Mean test accuracy:', True), ('Mean test loss:', False),
                                               ('Paper accuracy:', False)])
def test_does_not_duplicate_or_override_an_explicit_terminal_label(tmp_path, label, proven):
    source = SOURCE.replace('Result A', label)
    rows = collect(tmp_path, source, [line.replace('Result A', label) for line in OUTPUT])
    verified = [row for row in rows if 'uncertainty_source' in row]
    assert len(verified) == int(proven)
    if proven:
        assert [row['value'] for row in rows if row['name'] == 'accuracy'] == [.85]
