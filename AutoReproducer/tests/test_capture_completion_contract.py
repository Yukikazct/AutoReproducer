"""Reject impossible exact-step contracts before unchanged author training."""
from copy import deepcopy
import hashlib
import textwrap

import pytest

from discovered_fixtures import PlannedLLM
from src.discovered_repository_plan import propose_plan
from src.discovered_repository_runtime import validate_capture
from test_discovered_repository_series import series_fixture


def contract_fixture(tmp_path, body, *, helpers=''):
    source = (helpers + '\ndef train_one():\n'
              + textwrap.indent(textwrap.dedent(body).strip(), '    ') + '\n')
    path = tmp_path / 'author.py'
    path.write_text(source, encoding='utf-8')
    packet = {'repository': {'files': {'author.py': {
        'text': source, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}}}
    capture = {
        'kind': 'torch_classification_series', 'device': 'cpu',
        'scope': {'path': 'author.py', 'function': 'train_one'},
        'model': 'model', 'forward_args': ['features'], 'labels': 'labels',
        'test_indices': 'idx_test', 'expected_runs': 2, 'aggregation': 'mean',
        'expected_optimizer_steps': 1000, 'expected_test_samples': [4, 4],
        'completion': {'kind': 'fixed_steps'},
        'reported_metric': {'label': 'Test accuracy:', 'unit': 'fraction'},
        'citations': ['original_source'],
    }
    # These values need only exist in pinned source: validation executes none
    # of the author program, imports, model construction or optimizer work.
    prelude = 'model = features = labels = idx_test = None\n'
    source = prelude + source
    path.write_text(source, encoding='utf-8')
    packet['repository']['files']['author.py'].update(
        text=source, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return capture, packet, source


@pytest.mark.parametrize('exit_statement', [
    'if epoch > patience:\n    break',
    'if epoch > patience:\n    return model',
])
def test_original_early_exit_requires_counter_completion_before_execution(tmp_path, exit_statement):
    body = ('for epoch in range(1000):\n    optimizer.step()\n'
            + textwrap.indent(exit_statement, '    ') + '\nreturn model')
    capture, packet, original = contract_fixture(tmp_path, body)
    with pytest.raises(ValueError, match=r'author_epoch_counter.*epoch_counter=\x27epoch\x27'):
        validate_capture(capture, packet, tmp_path)
    assert (tmp_path / 'author.py').read_text('utf-8') == original
    assert capture['completion'] == {'kind': 'fixed_steps'}
    assert not (tmp_path / '_autorepro_capture').exists()


def test_original_training_helper_is_followed_without_executing_it(tmp_path):
    helpers = '''
def update(optimizer):
    optimizer.step()
def train(model, optimizer, data):
    update(optimizer)
    return model
'''
    capture, packet, _ = contract_fixture(tmp_path, '''
        for epoch in range(1000):
            train(model, optimizer, features)
            if epoch > patience and val_loss > historical_mean:
                break
        return model
    ''', helpers=helpers)
    with pytest.raises(ValueError, match='per-run upper bound.*original author command'):
        validate_capture(capture, packet, tmp_path)
    capture['completion'] = {'kind': 'author_epoch_counter', 'epoch_counter': 'epoch',
                             'epoch_offset': 1, 'updates_per_epoch': 1}
    accepted = validate_capture(capture, packet, tmp_path)
    assert accepted['expected_optimizer_steps'] == 1000
    assert accepted['completion'] == capture['completion']


@pytest.mark.parametrize('iterator,offered,expected', [
    ('range(1000)', '0', 1),
    ('range(1, 1001)', '1', 0),
    ('range(start, stop)', 0, 0),
])
def test_author_epoch_offset_preserves_numeric_contract_and_uses_original_range(tmp_path, iterator, offered, expected):
    capture, packet, _ = contract_fixture(tmp_path, f'for epoch in {iterator}:\n    optimizer.step()')
    capture['completion'] = {'kind': 'author_epoch_counter', 'epoch_counter': 'epoch',
                             'epoch_offset': offered, 'updates_per_epoch': 1}
    accepted = validate_capture(capture, packet, tmp_path)
    assert accepted['completion']['epoch_offset'] == expected
    assert type(accepted['completion']['epoch_offset']) is int
    assert capture['completion']['epoch_offset'] == offered


@pytest.mark.parametrize('iterator,offered', [
    ('range(start, stop)', '0'), ('range(0, 1000, 2)', '1'),
    ('range(1000)', '01'), ('range(1000)', ' 0'), ('range(1000)', '０'),
    ('range(1000)', '2'), ('range(1000)', True), ('range(1000)', 1.0),
    ('range(1000)', -1), ('range(1000)', None), ('range(1000)', {}),
])
def test_author_epoch_offset_rejects_invalid_values_before_capture(tmp_path, iterator, offered):
    capture, packet, _ = contract_fixture(tmp_path, f'for epoch in {iterator}:\n    optimizer.step()')
    capture['completion'] = {'kind': 'author_epoch_counter', 'epoch_counter': 'epoch',
                             'epoch_offset': offered, 'updates_per_epoch': 1}
    with pytest.raises(ValueError, match=r'completion\.epoch_offset must be the JSON integer 0 or 1'):
        validate_capture(capture, packet, tmp_path)


@pytest.mark.parametrize('body,helpers', [
    ('for epoch in range(1000):\n    optimizer.step()\nreturn model', ''),
    ('''
        for epoch in range(1000):
            optimizer.step()
            for candidate in candidates:
                if candidate.valid:
                    break
        return model''', ''),
    ('''
        for warmup in range(10):
            scheduler.step()
            if warmup > 3:
                break
        for epoch in range(1000):
            optimizer.step()
        else:
            return model''', ''),
    ('''
        def unused():
            for epoch in range(1000):
                optimizer.step()
                return model
        for epoch in range(1000):
            optimizer.step()
        return model''', ''),
    ('for epoch in range(1000):\n    optimizer.step()\nreturn model', '''
def another_experiment():
    for epoch in range(1000):
        optimizer.step()
        break
'''),
])
def test_fixed_training_ignores_unrelated_exits_and_normal_return(tmp_path, body, helpers):
    capture, packet, _ = contract_fixture(tmp_path, textwrap.dedent(body), helpers=helpers)
    assert validate_capture(capture, packet, tmp_path)['completion'] == {'kind': 'fixed_steps'}


def test_module_repetition_scope_ignores_another_experiment(tmp_path):
    original = """
model = features = labels = idx_test = None
for other_epoch in range(100):
    optimizer.step()
    if other_epoch > patience:
        break
for repeat in range(2):
    best = 1e9
    for epoch in range(1000):
        optimizer.step()
        if val < best:
            best = val
            accuracy = test
"""
    capture, packet, _ = contract_fixture(tmp_path, 'pass')
    path = tmp_path / 'author.py'
    path.write_bytes(original.encode())
    packet['repository']['files']['author.py'].update(
        text=original, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    capture['scope'] = {'path': 'author.py', 'loop_counter': 'repeat',
                        'selection': {'validation_metric': 'val', 'comparison': 'lt',
                                      'best_metric': 'best', 'result': 'accuracy', 'result_unit': 'fraction'}}
    assert validate_capture(capture, packet, tmp_path)['completion'] == {'kind': 'fixed_steps'}


def test_completion_rejection_automatically_replans_without_changing_author_command(tmp_path):
    fixture = series_fixture(tmp_path)
    corrected = deepcopy(fixture['proposal'])
    invalid = deepcopy(corrected)
    invalid['capture']['completion'] = {'kind': 'fixed_steps'}
    llm = PlannedLLM(corrected, prefixes=[invalid])
    original = {path.name: path.read_bytes() for path in fixture['workspace'].iterdir() if path.is_file()}
    accepted = propose_plan(llm, fixture['packet'], fixture['workspace'])
    planning = [(prompt, options) for prompt, options in llm.calls
                if options['task'] == 'discovered_repository_plan']
    assert len(planning) == 2
    assert 'potentially early-stopping training loop' in planning[1][0]
    assert 'author_epoch_counter' in planning[1][0]
    assert accepted['capture']['completion'] == corrected['capture']['completion']
    assert accepted['capture']['expected_optimizer_steps'] == corrected['capture']['expected_optimizer_steps']
    assert [(step['argv'], step['cwd']) for step in accepted['steps']] == [
        (step['argv'], step['cwd']) for step in corrected['steps']]
    assert {path.name: path.read_bytes() for path in fixture['workspace'].iterdir() if path.is_file()} == original
    assert not (fixture['workspace'] / '_autorepro_capture').exists()
