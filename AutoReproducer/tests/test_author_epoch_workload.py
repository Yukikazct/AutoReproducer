from hashlib import sha256

import pytest

from src.assessment_report import assessment_lines
from src.resource_assessment import apply_probe, assess_resources, normalize_resource_request


SCRIPT = """import argparse
import torch.optim as optim
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=10000)
args = parser.parse_args()
optimizer = optim.Adam(model.parameters())
def train(epoch):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss
for epoch in range(args.epochs):
    if epoch - best >= patience:
        break
    loss = train(epoch)
    if loss < previous:
        best = epoch
"""


def freeze(tmp_path, text=SCRIPT, extras=None):
    files, inventory = {}, {}
    for path, content in {'entry.py': text, **(extras or {})}.items():
        raw = content.encode()
        tag = sha256(raw).hexdigest()
        (tmp_path / path).write_bytes(raw)
        inventory[path] = {'sha256': tag, 'bytes': len(raw)}
        files[path] = {**inventory[path], 'text': content}
    packet = {'repository': {'files': files}, 'file_inventory': inventory}
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'cwd': '.', 'argv': ['python', 'entry.py'],
                       'entrypoint': {'kind': 'script', 'target': 'entry.py', 'source_path': 'entry.py'}}],
            'capture': {'kind': 'author_process', 'device': 'cuda'}}
    return plan, packet


def assess(tmp_path, plan, packet):
    return assess_resources(normalize_resource_request({}), spec_sha256='test', plan=plan, packet=packet,
                            workspace=tmp_path, capacity={'gpus': []})


def test_verified_single_update_is_timed_even_when_full_workload_is_unknown(tmp_path):
    result = assess(tmp_path, *freeze(tmp_path))
    apply_probe(result, {'status': 'completed', 'measurement': {'update_seconds': [3, .03, .04, .05]}})
    source = result['workload']['updates_per_epoch']['source']
    assert (source['line'], source['train_call_line'], source['optimizer_step_line']) == (12, 15, 10)
    assert source['stop_guard_lines'] == [13] and source['epoch_limit_line'] == 4
    assert source['checked_sources'] == {'entry.py': sha256(SCRIPT.encode()).hexdigest()}
    outcome = result['estimate']
    assert outcome['steps_per_epoch'] == 1 and outcome['max_steps_per_run'] == 10000
    assert outcome['per_epoch_seconds'] == [.03, .06] and result['method'] == 'measured_prefix'
    assert all(outcome[key] is None for key in ('steps_per_run', 'per_run_seconds', 'total_seconds'))
    report = '\n'.join(assessment_lines({'resource_assessment': result}))
    assert '0.030–0.060 秒' in report and '声明的轮数上限' in report and 'entry.py:12' in report


def test_budget_uses_the_same_explicit_command_as_the_training_loop(tmp_path):
    script = SCRIPT.replace('args = parser.parse_args()', """parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()""")
    plan, packet = freeze(tmp_path, script)
    plan['steps'][0]['argv'] += ['--lr=.01', '--epochs', '40', '--seed=17']
    result = assess(tmp_path, plan, packet)
    assert result['estimate']['steps_per_epoch'] == 1
    assert result['estimate']['max_steps_per_run'] == 40
    assert result['estimate']['steps_per_run'] is None
    assert '命令指定 --epochs 40' in '\n'.join(assessment_lines({'resource_assessment': result}))
    plan['steps'][0]['argv'] += ['--epochs=25']
    assert assess(tmp_path, plan, packet)['estimate']['steps_per_epoch'] is None


@pytest.mark.parametrize(('old', 'new'), [
    ('    optimizer.step()', '    if epoch % 2:\n        optimizer.step()'),
    ('    optimizer.step()', '    optimizer.step()\n    optimizer.step()'),
    ('    optimizer.step()', '    if skip:\n        return loss\n    optimizer.step()'),
    ('    return loss', '    yield loss'),
    ('    loss = train(epoch)', '    if enabled:\n        loss = train(epoch)'),
    ('    loss = train(epoch)', '    train(epoch)\n    loss = train(epoch)'),
    ('    loss = train(epoch)', '    if skip:\n        continue\n    loss = train(epoch)'),
    ('    loss.backward()', '    adjust_optimizer(optimizer)\n    loss.backward()'),
    ('    loss.backward()', '    loss.item()'),
    ('    loss.backward()', '    loss.backward()\n    optimizer.zero_grad()'),
    ('optimizer = optim.Adam', 'args.epochs = get_epochs()\noptimizer = optim.Adam'),
    ('optimizer = optim.Adam', 'optimizer = unknown.Adam'),
    ('for epoch in range', 'train = replacement\nfor epoch in range'),
    ('for epoch in range', 'for epoch in custom_range'),
])
def test_unknown_cardinality_never_claims_an_epoch_or_run_cost(tmp_path, old, new):
    result = assess(tmp_path, *freeze(tmp_path, SCRIPT.replace(old, new)))
    assert result['estimate']['steps_per_epoch'] is None
    assert result['estimate']['max_steps_per_run'] is None
    assert result['estimate']['steps_per_run'] is None


@pytest.mark.parametrize('mismatch', ['changed_file', 'changed_packet', 'changed_inventory', 'missing_dep',
                                     'changed_dep', 'second_optimizer'])
def test_requires_unchanged_source_and_no_other_updates_in_local_dependencies(tmp_path, mismatch):
    dependency = 'def load():\n    pass\n'
    if mismatch == 'second_optimizer':
        dependency = 'def load():\n    other_optimizer.step()\n'
    plan, packet = freeze(tmp_path, 'from data import load\n' + SCRIPT, {'data.py': dependency})
    if mismatch == 'changed_file':
        (tmp_path / 'entry.py').write_text(SCRIPT)
    elif mismatch == 'changed_packet':
        packet['repository']['files']['entry.py']['text'] = SCRIPT
    elif mismatch == 'changed_inventory':
        packet['file_inventory']['entry.py']['sha256'] = 'b' * 64
    elif mismatch == 'missing_dep':
        packet['repository']['files'].pop('data.py')
    elif mismatch == 'changed_dep':
        (tmp_path / 'data.py').write_text('other()')
    assert assess(tmp_path, plan, packet)['estimate']['steps_per_epoch'] is None


def test_validated_series_multiplier_keeps_source_and_upper_bound(tmp_path):
    plan, packet = freeze(tmp_path)
    tag = packet['file_inventory']['entry.py']['sha256']
    plan['citations'] = [{'id': 'rule', 'source': 'repository', 'path': 'entry.py',
                          'sha256': tag, 'quote': '    optimizer.step()'}]
    plan['capture'] = {'kind': 'torch_classification_series', 'device': 'cpu', 'expected_runs': 3,
                       'expected_optimizer_steps': 10000, 'citations': ['rule'],
                       'completion': {'kind': 'author_epoch_counter', 'updates_per_epoch': 1}}
    result = assess(tmp_path, plan, packet)
    fact = result['workload']['updates_per_epoch']
    assert fact['value'] == 1 and fact['source']['sources'] == [
        {'path': 'entry.py', 'line': 10, 'sha256': tag, 'citation': 'rule'}]
    assert result['estimate']['steps_per_run'] is None and result['estimate']['max_steps_per_run'] == 10000
    (tmp_path / 'entry.py').write_text(SCRIPT + '\n')
    assert assess(tmp_path, plan, packet)['estimate']['steps_per_epoch'] is None


@pytest.mark.parametrize('change', ['revision', 'entrypoint', 'argv', 'other_unit'])
def test_only_selected_original_epoch_entrypoint_can_supply_the_count(tmp_path, change):
    plan, packet = freeze(tmp_path, SCRIPT.replace('epoch', 'batch') if change == 'other_unit' else SCRIPT)
    if change == 'revision':
        plan['repository'] = {'revision': 'other'}
    elif change == 'entrypoint':
        plan['steps'][0]['entrypoint']['target'] = 'some_other.py'
        plan['steps'][0]['argv'][1] = 'some_other.py'
    elif change == 'argv':
        plan['steps'][0]['argv'].append('--alter-training')
    assert assess(tmp_path, plan, packet)['estimate']['steps_per_epoch'] is None


def test_sample_and_batch_defaults_do_not_override_a_conditional_optimizer(tmp_path):
    text = SCRIPT.replace('args = parser.parse_args()', """parser.add_argument('--batch-size', type=int, default=4)
parser.add_argument('--train-size', type=int, default=40)
args = parser.parse_args()""").replace('    optimizer.step()', '    if epoch % 2:\n        optimizer.step()')
    result = assess(tmp_path, *freeze(tmp_path, text))
    assert result['workload']['training_samples']['value'] == 40
    assert result['estimate']['steps_per_epoch'] is None and result['estimate']['steps_per_run'] is None
