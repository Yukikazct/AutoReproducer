from pathlib import Path
import time
from unittest.mock import Mock

import pytest

from src.author_study_contract import author_study_contract
from src.author_resource_study import AuthorClassificationStudy, explore_author_repository
from src.discovered_repository_runtime import CAPTURE_DIR
from src.resource_assessment import normalize_resource_request
from src.method_adapters import digest, read_json, write_json
from src.repository_reproduction import spec_digest
from test_discovered_repository_service import cpu_dependency_cache, setup_service, use_preinstalled_cache


SCRIPT = """import argparse
import json
import torch
import torch.nn.functional as F
from author_model import SignalModel
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=40)
parser.add_argument('--seed', type=int, default=7)
parser.add_argument('--lr', type=float, default=0.01)
args = parser.parse_args()
torch.manual_seed(args.seed)
torch.set_num_threads(1)
with open('dataset.json', encoding='utf-8') as stream:
    records = json.load(stream)
features = torch.tensor(records['features'], dtype=torch.float32)
labels = torch.tensor(records['labels'])
idx_train = torch.arange(4)
idx_val = torch.arange(4, 8)
idx_test = torch.arange(8, 12)
model = SignalModel()
with torch.no_grad():
    model.linear.weight.copy_(torch.tensor([[0.62], [-0.62]]))
    model.linear.weight.add_(0.005 * torch.randn_like(model.linear.weight))
    model.linear.bias.zero_()
print('Seeded starting weight:', model.linear.weight[0, 0].item())
optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
def train(epoch):
    model.train()
    optimizer.zero_grad()
    output = model(features)
    loss = F.cross_entropy(output[idx_train], labels[idx_train])
    loss.backward()
    optimizer.step()
    model.eval()
    output = model(features)
    loss_val = F.cross_entropy(output[idx_val], labels[idx_val])
    return loss_val
def test():
    output = model(features)
    loss_test = F.cross_entropy(output[idx_test], labels[idx_test])
    return float((output[idx_test].argmax(1) == labels[idx_test]).float().mean())
best_val = 100.
for epoch in range(args.epochs):
    loss_val = train(epoch)
    if loss_val < best_val:
        best_val = loss_val
best_test = test()
print('Test Accuracy:', best_test)
"""


def fixture_plan(tmp_path, monkeypatch, source=SCRIPT, *, arguments=()):
    fixture, service, request, llm = setup_service(tmp_path, monkeypatch)
    root = fixture['workspace']
    command = ' '.join(['python', 'train.py', *arguments])
    readme = (root / 'README.md').read_text(encoding='utf-8').replace('python train.py --epochs 40 --seed 7 --cpu', command)
    for path, text, citation in [('train.py', source, 'script'), ('README.md', readme, 'readme')]:
        (root / path).write_bytes(text.encode())
        fixture['snapshot']['files'][path] = digest(root / path)
        next(ref for ref in llm.proposal['citations'] if ref['id'] == citation)['quote'] = text
    llm.proposal['steps'][0]['argv'] = ['python', 'train.py', *arguments]
    return fixture, service, request


def freeze(tmp_path, monkeypatch, source):
    fixture, _, _ = fixture_plan(tmp_path, monkeypatch, source)
    path = fixture['workspace']
    inventory = {name: {'sha256': tag} for name, tag in fixture['snapshot']['files'].items()}
    packet = {'repository': {'revision': 'a' * 40, 'files': {name: {**entry, 'text':
                (path / name).read_text(encoding='utf-8')} for name, entry in inventory.items()}},
              'file_inventory': inventory}
    plan = {'capture': {'kind': 'author_process'}, 'repository': {'revision': 'a' * 40},
            'steps': [{'kind': 'train', 'argv': ['python', 'train.py'], 'entrypoint': {
                'kind': 'script', 'source_path': 'train.py', 'target': 'train.py'}}]}
    return plan, packet, path


@pytest.mark.parametrize(('old', 'new'), [
    ('loss_val < best_val', 'best_test > best_val'),
    ('output[idx_val], labels[idx_val]', 'output[idx_test], labels[idx_test]'),
    ('lr=args.lr', 'lr=0.1'), ('torch.manual_seed(args.seed)', 'torch.manual_seed(7)'),
    ('parser = argparse.ArgumentParser()', 'float = lambda raw: 0.1\nparser = argparse.ArgumentParser()'),
    ('best_val = loss_val', 'best_val = best_test'),
    ('return loss_val', 'return'),
    ('    model.eval()\n    output = model(features)', '    model.eval()\n    output = model(-features)'),
    ('def test():\n    output = model(features)', 'def test():\n    output = model(-features)'),
    ('def test():\n    output = model(features)',
     'opposite = -features\ndef test():\n    features = opposite\n    output = model(features)'),
    ('    loss_test = F.cross_entropy', '    model(features)\n    loss_test = F.cross_entropy'),
    ('    return float((output[idx_test].argmax(1) == labels[idx_test]).float().mean())', '    return True'),
    ('        best_val = loss_val\nbest_test = test()', '        best_test = test()\n        best_val = loss_val'),
    ('    optimizer.step()', '    if epoch % 2:\n        optimizer.step()')
])
def test_ambiguous_or_test_selected_protocol_is_unavailable(tmp_path, monkeypatch, old, new):
    plan, packet, workspace = freeze(tmp_path, monkeypatch, SCRIPT.replace(old, new))
    assert author_study_contract(plan, packet, workspace) is None


def test_source_contract_requires_unchanged_files(tmp_path, monkeypatch):
    plan, packet, workspace = freeze(tmp_path, monkeypatch, SCRIPT)
    assert author_study_contract(plan, packet, workspace)['search_space'] == {'lr': [.005, .02]}
    (workspace / 'author_model.py').write_text('changed')
    assert author_study_contract(plan, packet, workspace) is None


@pytest.mark.parametrize('arguments', [
    ['--epochs', '0'], ['--max_epochs=25'], ['--lr', 'nan'], ['--lr=12.5'], ['--seed'],
    ['--ep=12'], ['--lr', '.02', '--lr=.025'], ['--seed', '3.5'], ['--config', 'other.json'],
])
def test_ambiguous_or_unbound_cli_options_do_not_start_a_study(tmp_path, monkeypatch, arguments):
    plan, packet, workspace = freeze(tmp_path, monkeypatch, SCRIPT)
    plan['steps'][0]['argv'].extend(arguments)
    assert author_study_contract(plan, packet, workspace) is None


def test_fixed_epoch_author_protocol_scores_the_last_update(tmp_path, monkeypatch):
    source = SCRIPT.replace('    return loss_val\n', '').replace(
        '    loss_val = train(epoch)\n    if loss_val < best_val:\n        best_val = loss_val', '    train(epoch)')
    plan, packet, workspace = freeze(tmp_path, monkeypatch, source)
    contract = author_study_contract(plan, packet, workspace)
    assert contract['epoch_selection'] == 'last' and contract['epoch_limit'] == 40
    assert contract['best_validation_loss'] is None
    plan['steps'][0]['argv'] += ['--lr=.04', '--epochs', '25', '--seed', '17']
    contract = author_study_contract(plan, packet, workspace)
    assert contract['epoch_limit'] == 25 and contract['original_seed'] == 17
    assert contract['search_space'] == {'lr': [.02, .08]}
    assert contract['trial_base_argv'] == ['python', 'train.py', '--epochs', '25']


@pytest.mark.parametrize('intervening', [
    'features.neg_()', 'with torch.no_grad():\n    model.linear.weight.neg_()',
    'swapped = idx_test.clone()', "print(features.neg_())", "print('changed', model.train())",
])
def test_post_training_side_effects_are_not_terminal_evaluation(tmp_path, monkeypatch, intervening):
    source = SCRIPT.replace('best_test = test()', intervening + '\nbest_test = test()')
    plan, packet, workspace = freeze(tmp_path, monkeypatch, source)
    assert author_study_contract(plan, packet, workspace) is None


def test_sealed_author_accuracy_is_only_checked_after_selection_and_must_match(tmp_path):
    plan = {'steps': []}
    contract = {'baseline_spec_sha256': spec_digest(plan)}
    study = AuthorClassificationStudy(None, plan, None, {}, {}, {}, tmp_path, contract,
                                      time.monotonic() + 300, None, None)
    label = 'candidate_1_2021'
    prediction_file = tmp_path / 'trials' / label / 'repo' / CAPTURE_DIR / 'heldout_predictions.json'
    prediction_file.parent.mkdir(parents=True)
    write_json(prediction_file, {'actual': [0, 1], 'predicted': [0, 1], 'author_accuracy': 0.})
    study.runs[label] = {'measurement': {'heldout_sha256': digest(prediction_file)}}
    with pytest.raises(TimeoutError, match='候选尚未冻结'):
        study.holdout(label)
    write_json(tmp_path / 'selection.json', {'study_sha256': study.contract_hash, 'selected_run': label})
    study.selection_closed = True
    with pytest.raises(ValueError, match='与作者末次测试值不一致'):
        study.holdout(label)
    assert not (tmp_path / 'trials' / label / 'holdout.json').exists()


@pytest.mark.parametrize('side_effect', [
    '    with torch.no_grad():\n        model.linear.bias.add_(torch.tensor([1., -1.]) * loss_test)',
    '    torch.manual_seed(int(loss_test.item() * 100))',
    '    features.copy_(features.flip(0))',
    "    optimizer.param_groups[0]['lr'] = float(loss_test.item())",
])
def test_inline_holdout_cannot_change_shared_training_state(tmp_path, monkeypatch, side_effect):
    text = SCRIPT.replace('        best_val = loss_val\nbest_test = test()',
                          '        best_test = test()\n        best_val = loss_val')
    text = text.replace('    return float((output', side_effect + '\n    return float((output')
    plan, packet, workspace = freeze(tmp_path, monkeypatch, text)
    assert author_study_contract(plan, packet, workspace) is None


@pytest.mark.parametrize(('override','wanted'), [
    ({'elapsed': None}, 'budget_unmeasured'), ({'elapsed': 99.}, 'budget_insufficient'),
    ({'verified': False}, 'unsupported'), ({'repair': 'succeeded'}, 'unsupported'),
    ({'recommendation': 'insufficient_memory'}, 'resource_unavailable')])
def test_insufficient_evidence_or_budget_keeps_completed_baseline(tmp_path, monkeypatch, override, wanted):
    plan, packet, workspace = freeze(tmp_path, monkeypatch, SCRIPT)
    plan['capture']['device'] = 'cpu'
    options = normalize_resource_request({'resource_options': {'mode':'explore','budget_seconds':15}})
    assessment = {'options': options, 'probe': {'status': 'not_requested'},
                  'recommendation': {'status': override.get('recommendation','unknown')}}
    execution = {'success': True, 'final': {'elapsed_s': override.get('elapsed', 2.)}}
    data = {'run_dir': str(tmp_path), 'execution': execution, 'repository_executed': True,
            'resource_assessment': assessment, 'source_repair': {'status':override.get('repair')},
            'dataset_provenance': {'verified':override.get('verified', True)}}
    service = Mock()
    result = explore_author_repository(service, data, plan, packet, workspace, {}, {}, Mock())
    assert result['status'] == wanted and result['optimized'] is False
    assert data['execution'] is execution and data['repository_executed'] and not (tmp_path / 'trials').exists()
    service.runner.run.assert_not_called()


def test_runtime_rejects_overlapping_validation_and_holdout_masks(tmp_path, monkeypatch, cpu_dependency_cache):
    fixture, runner, request = fixture_plan(tmp_path, monkeypatch, SCRIPT.replace('torch.arange(8, 12)', 'torch.arange(4, 8)'))
    use_preinstalled_cache(monkeypatch, runner, cpu_dependency_cache)
    result = runner.run({**request, 'resource_options': {'mode':'explore', 'budget_seconds':300, 'max_candidates':1}})
    data = result['data']
    assert result['state'] == 'COMPLETED' and data['repository_executed'] and data['execution']['success']
    assert data['optimization']['status'] == 'failed' and data['optimization']['optimized'] is False
    assert not (Path(data['run_dir']) / 'selection.json').exists()


def test_runtime_stops_indirect_holdout_callback_before_it_runs(tmp_path, monkeypatch, cpu_dependency_cache):
    # The author can invoke the test through a module reference. The observer sees the actual call frame.
    source = SCRIPT.replace('import argparse', 'import argparse\nimport sys').replace(
        '    model.train()', "    sys.modules['__main__'].test()\n    model.train()").replace(
        'def test():', "def test():\n    print('HOLDOUT_FUNCTION_STARTED')")
    _, runner, request = fixture_plan(tmp_path, monkeypatch, source)
    use_preinstalled_cache(monkeypatch, runner, cpu_dependency_cache)
    result = runner.run({**request, 'resource_options': {'mode': 'explore', 'budget_seconds': 300}})
    data = result['data']
    assert result['state'] == 'COMPLETED' and data['execution']['success']
    assert data['optimization']['status'] == 'failed'
    directory = Path(data['run_dir'])
    assert not (directory / 'selection.json').exists()
    original_log = next((directory / '.autorepro_repository_runs').glob('*/train.stdout.log'))
    assert 'HOLDOUT_FUNCTION_STARTED' in original_log.read_text(encoding='utf-8')
    trial_logs = directory / 'trials' / 'baseline_2021' / '.autorepro_repository_runs'
    assert 'HOLDOUT_FUNCTION_STARTED' not in next(trial_logs.glob('*/train.stdout.log')).read_text(encoding='utf-8')
    assert 'outside the frozen terminal call' in next(trial_logs.glob('*/train.stderr.log')).read_text(encoding='utf-8')


def test_runtime_requires_actual_terminal_classes_to_match_selected_predictions(tmp_path, monkeypatch, cpu_dependency_cache):
    # The final training callback changes the model after recording the validation logits. The author still exits normally.
    source = SCRIPT.replace('    return loss_val', '''    if epoch + 1 == args.epochs:
        with torch.no_grad():
            model.linear.weight.neg_()
    return loss_val''')
    _, runner, request = fixture_plan(tmp_path, monkeypatch, source)
    use_preinstalled_cache(monkeypatch, runner, cpu_dependency_cache)
    result = runner.run({**request, 'resource_options': {'mode': 'explore', 'budget_seconds': 300}})
    data = result['data']
    assert result['state'] == 'COMPLETED' and data['execution']['success']
    directory = Path(data['run_dir'])
    assert data['optimization']['status'] == 'failed' and not (directory / 'selection.json').exists()
    trial, = data['optimization']['trial_evidence']
    assert trial['status'] == 'failed' and 'measurement' not in trial
    logs = directory / 'trials' / trial['label'] / '.autorepro_repository_runs'
    assert 'Terminal author predictions or data differ' in next(logs.glob('*/train.stderr.log')).read_text(encoding='utf-8')


def test_cancelled_study_keeps_original_execution_and_verdict(tmp_path, monkeypatch, cpu_dependency_cache):
    _, runner, request = fixture_plan(tmp_path, monkeypatch)
    use_preinstalled_cache(monkeypatch, runner, cpu_dependency_cache)
    run = runner.runner.run
    def stop(workspace, *args, **kwargs):
        if Path(workspace).parent.parent.name == 'trials':
            interrupted = KeyboardInterrupt('cancelled trial')
            interrupted.execution = {'success': False, 'cancelled': True}
            raise interrupted
        return run(workspace, *args, **kwargs)
    monkeypatch.setattr(runner.runner, 'run', stop)
    with pytest.raises(KeyboardInterrupt):
        runner.run({**request, 'resource_options': {'mode':'explore'}})
    root = next((runner.root / 'runs').iterdir())
    data = read_json(root / 'result.json')['data']
    assert data['optimization']['status'] == 'interrupted' and data['interrupted'] is True
    assert data['optimization_execution']['cancelled'] is True
    assert data['execution']['success'] and data['validation']['execution_status'] == 'author_code_completed'
    trial, = data['optimization']['trial_evidence']
    assert trial['status'] == 'interrupted' and trial['label'] == 'baseline_2021'
    assert read_json(root / 'optimization.json') == data['optimization']


def test_ordinary_pdf_study_preserves_author_run_and_freezes_selection_before_holdout(tmp_path, monkeypatch,
                                                                                     cpu_dependency_cache):
    source = SCRIPT.replace('default=40', 'default=21').replace('default=0.01', 'default=0.003')
    arguments = ['--epochs=40', '--lr', '0.01', '--seed=17']
    fixture, runner, request = fixture_plan(tmp_path, monkeypatch, source, arguments=arguments)
    use_preinstalled_cache(monkeypatch, runner, cpu_dependency_cache)
    result = runner.run({**request, 'resource_options': {'mode':'explore', 'budget_seconds':300, 'max_candidates':2}})
    data = result['data']
    assert result['state'] == 'COMPLETED', result['error']
    root = Path(data['run_dir'])
    action = data['optimization']
    assert action['status'] == 'validated_gain', action
    assert data['repository_executed'] and data['grounded_repository_plan']['steps'][0]['argv'] == ['python', 'train.py', *arguments]
    assert action['baseline_run_id'] == root.name and read_json(root / 'optimization.json') == action
    assert action['study_contract']['validation_loss_line'] and len(action['trial_evidence']) == 5
    assert action['baseline_elapsed_s'] > 0
    assert [check['phase'] for check in action['budget_checks']] == [
        'candidate_training', 'candidate_training', 'confirmation_training']
    assert all(check['admitted'] for check in action['budget_checks'])
    assert action['selected_candidate']['value'] == .02
    selected = read_json(root / 'selection.json')
    assert selected['metric'] == 'accuracy' and 'heldout' not in selected
    assert all(x['pass'] for x in action['confirmation']) and [x['seed'] for x in action['confirmation']] == [2021, 2022]
    rows = [read_json(path) for path in (root / 'trials').glob('*/trial.json')]
    assert len(rows) == 5 and len({row['measurement']['split_sha256'] for row in rows}) == 1
    assert action['study_contract']['epoch_limit'] == 40 and action['study_contract']['original_seed'] == 17
    for row in rows:
        assert row['argv'] == ['python', 'train.py', '--epochs=40', '--seed', str(row['seed']),
                               '--lr', str(row['measurement']['effective_lr'])]
        assert row['measurement']['epochs'] == 40
    assert all(row['measurement']['effective_seed'] == row['seed'] for row in rows)
    assert all(len(row['measurement']['terminal_predictions_sha256']) == 64 for row in rows)
    for row in rows:
        assert 'author_accuracy' not in row['measurement'] and 'author_accuracy' not in row['metrics']
        holdout = root / 'trials' / row['label'] / 'holdout.json'
        if holdout.exists():
            saved = read_json(holdout)
            assert saved['accuracy'] == saved['author_accuracy']
    assert {row['measurement']['effective_lr'] for row in rows} == {.005, .01, .02}
    initial = {}
    for row in rows:
        log = next((root / 'trials' / row['label'] / '.autorepro_repository_runs').glob('*/train.stdout.log'))
        value = next(line for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('Seeded starting weight:'))
        initial.setdefault(row['seed'], set()).add(value)
    assert all(len(values) == 1 for values in initial.values()) and initial[2021] != initial[2022]
    assert not (root / 'trials' / 'candidate_1_2021' / 'holdout.json').exists()
    assert read_json(root / 'experiment_spec.json')['sha256'] == data['spec_sha256']
    assert digest(root/'repo'/'train.py') == fixture['snapshot']['files']['train.py']
    assert '算力感知调优' in (root / 'report.md').read_text(encoding='utf-8')
