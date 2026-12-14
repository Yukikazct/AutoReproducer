"""Explicit final prose is a measurement; ordinary epoch prose is not."""
import json

import pytest

from src.author_claim_comparison import collect_author_metrics
from src.runtime_metrics import METRICS_MARKER, parse_runtime_metrics


@pytest.mark.parametrize('line,name,value,split,unit', [
    ('The final test acc is 0.841.', 'accuracy', .841, 'test', ''),
    ('Final evaluation macro F1 is 8.41e-1', 'f1_macro', .841, 'test', ''),
    ('The final validation accuracy is 84.1%.', 'accuracy', 84.1, 'validation', 'percent'),
    ('Final loss is 1.2e-4.', 'loss', .00012, '', ''),
])
def test_explicit_final_prose_preserves_observation_and_context(line, name, value, split, unit):
    rows, errors = parse_runtime_metrics(line, preserve_contexts=True)
    assert not errors and len(rows) == 1
    row = rows[0]
    assert (row['name'], row['value'], row['split'], row['unit']) == (name, value, split, unit)
    assert row['stage'] == ('validation' if split == 'validation' else 'final')
    assert row['source'] == 'stdout:1' and row['source_quote'] == line
    assert not any(key in row for key in ('aggregation', 'runs', 'std'))


PROGRESS = ('For the 499 epoch, the train acc is 0.9714285714285714, '
            'the val acc is 0.796, the test acc is 0.83.')


def test_epoch_prose_does_not_become_a_final_measurement():
    rows, errors = parse_runtime_metrics(PROGRESS, preserve_contexts=True)
    assert not errors and rows == []


def test_completed_author_output_keeps_the_explicit_final_line_after_epoch_logs():
    final = 'The final test acc is 0.841.'
    output = '\n'.join([PROGRESS, 'Mission completes.', final, PROGRESS,
        json.dumps({'author_command_finished': 'train', 'optimizer_steps': 500})])
    records, errors = collect_author_metrics({'steps': [{
        'id': 'train', 'success': True, 'exit_code': 0, 'stdout': output}]})
    assert not errors and len(records) == 1
    assert records[0]['value'] == .841 and records[0]['split'] == 'test'
    assert records[0]['stage'] == 'final' and records[0]['unit'] == ''
    assert records[0]['source'] == 'train:stdout:3' and records[0]['source_quote'] == final


@pytest.mark.parametrize('line', [
    'The final test acc is 0.841.2.',
    'The final test acc is 0.841foo.',
    'The final test acc is 0.841 (paper reference).',
    'Expected final test acc is 0.841.',
    'The final test acc is not 0.841.',
    "print('The final test acc is 0.841.')",
    'Final train/validation/test acc is 0.841.',
])
def test_final_prose_requires_one_explicit_observed_measurement(line):
    rows, errors = parse_runtime_metrics(line, preserve_contexts=True)
    assert not errors and rows == []


@pytest.mark.parametrize('structured', [True, False])
def test_final_prose_never_supplements_authoritative_structured_metrics(structured):
    payload = [{'name': 'accuracy', 'value': .7, 'split': 'test', 'unit': 'fraction'}]
    text = 'The final test acc is 0.841.'
    if structured:
        rows, errors = parse_runtime_metrics(text, structured=payload)
    else:
        rows, errors = parse_runtime_metrics(METRICS_MARKER + json.dumps(payload) + '\n' + text)
    assert not errors and len(rows) == 1
    assert rows[0]['value'] == .7 and rows[0]['unit'] == 'fraction'


def test_final_prose_invalid_number_remains_a_validation_error():
    rows, errors = parse_runtime_metrics('The final test acc is nan.')
    assert len(rows) == 1 and rows[0]['value'] is None and errors
