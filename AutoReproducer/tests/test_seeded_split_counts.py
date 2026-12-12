"""Guarded CLI splits on invented sources, labels, seeds and native training only."""
from copy import deepcopy
import hashlib
import json
import subprocess
import sys
from textwrap import indent

import pytest

from src.discovered_repository_plan import (PlanEvidenceError, _effective_author_parameters, _planning_diagnostics,
                                            _planning_view, build_evidence_packet, validate_plan)
from src.discovered_repository_runtime import validate_capture, verify_capture, verify_series_receipts
from src.split_counts import CHOICE_BODY, CHOICE_MASK_BODY, compile_command_split, split_declaration
from test_discovered_repository_runtime import invoke, native_environment
from test_discovered_repository_series import run_series, series_fixture
from test_source_derived_split_counts import verify_strict_split_replay


SAMPLER = ('import numpy as np\nimport torch\ndef index_to_mask(index, size):\n'
           + indent(CHOICE_MASK_BODY, '    ')
           + '\ndef sample(data, num_classes, percls_trn, val_lb, seed=9):\n' + indent(CHOICE_BODY, '    '))

SCRIPT = '''import argparse
import json
from copy import deepcopy
import torch
import numpy as np
from author_model import SignalModel
from sampler import sample

class Bundle:
    def __init__(self, records):
        self.x = torch.tensor(records['features'])
        self.y = torch.tensor(records['labels'])
        self.num_nodes = len(self.y)

class Dataset:
    def __init__(self, records):
        self.num_classes = len(set(records['labels']))
        self.data = Bundle(records)

    def __getitem__(self, index):
        return self.data

def one_run(args, dataset, data, Net, percls_trn, val_lb):
    if args.full:
        data = sample(data, dataset.num_classes, percls_trn, val_lb, args.seed)
    elif args.semi_rnd:
        if args.dataset in ['Special']:
            data = fixed(data)
        else:
            data = sample(data, dataset.num_classes, percls_trn, val_lb, args.seed)
    torch.manual_seed(args.seed)
    model = Net()
    normalize = False
    inputs = [data.x, data.x * .5]
    optimizer = torch.optim.SGD(model.parameters(), lr=.25)
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        train = data.train_mask
        loss = torch.nn.functional.cross_entropy(model(inputs, normalize)[train], data.y[train])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        output = model(inputs, normalize)
        return (output[data.test_mask].argmax(1) == data.y[data.test_mask]).double().mean().item()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', type=bool, default=True)
    ap.add_argument('--semi_rnd', type=bool, default=False)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--dataset', type=str, default='Demo')
    ap.add_argument('--train_rate', type=float, default=.5)
    ap.add_argument('--val_rate', type=float, default=.125)
    args = ap.parse_args()
    seeds = [12, 18, 29]
    with open('dataset.json') as stream:
        records = json.load(stream)
    dataset = Dataset(records)
    data = dataset[0]
    Net = SignalModel
    if args.full:
        args.train_rate = args.train_rate
        args.val_rate = args.val_rate
    else:
        args.train_rate = .25
        args.val_rate = .1
    percls_trn = int(round(args.train_rate * len(data.y) / dataset.num_classes))
    val_lb = int(round(args.val_rate * len(data.y)))
    scores = []
    for i in range(args.runs):
        args.seed = seeds[i]
        accuracy = one_run(args, dataset, deepcopy(data), Net, percls_trn, val_lb)
        scores.append(accuracy)
    print('Test Accuracy:', np.mean(scores))
'''

RULE = {'kind': 'stratified_remainder', 'mode': 'full',
        'rate_source': {'path': 'train.py', 'function': '__main__'},
        'sampler_source': {'path': 'sampler.py', 'function': 'sample'}}
CAPTURE = {'expected_runs': 3, 'scope': {'path': 'train.py', 'function': 'one_run'},
           'labels': 'data.y', 'test_indices': 'data.test_mask'}


def compile_fixture(*args, script=SCRIPT, sampler=SAMPLER, mode='full', change=None, declaration=None):
    files = {name: {'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
             for name, text in (('train.py', script), ('sampler.py', sampler), ('author_model.py', 'pass'))}
    packet = {'repository': {'files': files, 'revision': 'fixture'}, 'file_inventory': files, 'pdf': {'pages': []}}
    step = {'argv': ['python', '-u', 'train.py', *args]}
    capture = deepcopy(CAPTURE)
    rule = {**deepcopy(RULE), 'mode': mode} if declaration is None else deepcopy(declaration)
    references = [{'source': 'repository', 'path': name, 'quote': item['text'], 'sha256': item['sha256']}
                  for name, item in files.items()]
    if change:
        change(rule, capture, references)
    return compile_command_split(rule, packet, step, None, capture, references)


@pytest.mark.parametrize('mode', ['full', 'semi_rnd'])
def test_replay_recovers_only_the_seeded_declaration(mode):
    script = SCRIPT.replace('type=bool, default=True', "action='store_true'").replace(
        'type=bool, default=False', "action='store_true'")
    compiled = compile_fixture('--' + mode, script=script, mode=mode)
    declaration = split_declaration(compiled)
    assert declaration == {**RULE, 'mode': mode}
    assert compile_fixture('--' + mode, script=script, declaration=declaration) == compiled
    declaration['sampler_source']['function'] = 'other'
    assert compiled['sampler_source']['function'] == 'sample'
    with pytest.raises(ValueError, match='command'):
        compile_fixture('--' + mode, script=script, declaration=compiled)
    with pytest.raises(ValueError, match='schema'):
        split_declaration({k: v for k, v in compiled.items() if k != 'seeds'})


def test_actual_cli_default_override_and_boolean_action_choose_the_source_rates():
    assert compile_fixture() == {**RULE, 'train_fraction': .5, 'validation_fraction': .125, 'seeds': [12, 18, 29]}
    # argparse's type=bool treats every nonempty argument as true.
    changed = compile_fixture('--full', 'False', '--train_rate=.375', '--runs', '3')
    assert changed['mode'] == 'full' and changed['train_fraction'] == .375
    action = SCRIPT.replace('type=bool, default=True', "action='store_true'").replace(
        'type=bool, default=False', "action='store_true'")
    assert compile_fixture('--semi_rnd', '--train_rate=.6', script=action, mode='semi_rnd')['train_fraction'] == .25
    with pytest.raises(ValueError, match='different original'):
        compile_fixture('--semi_rnd', '--dataset', 'Special', script=action, mode='semi_rnd')
    with pytest.raises(ValueError, match='does not use'):
        compile_fixture(script=action)
    with pytest.raises(ValueError, match='command'):
        compile_fixture('--full', 'False', mode='semi_rnd')


def test_counter_reuse_outside_the_repetition_scope_preserves_the_seed_binding():
    script = SCRIPT.replace('class Bundle:', '''def helper():
    for i in range(2):
        pass

class Bundle:''').replace('args.seed = seeds[i]', '''pairs = [i for i in range(2)]
        args.seed = seeds[i]''') + '''
    for i in range(args.runs):
        print(scores[i])
'''
    assert compile_fixture(script=script)['seeds'] == [12, 18, 29]


def test_direct_graph_and_device_transfer_after_sampling_are_supported():
    script = SCRIPT.replace('from copy import deepcopy', '').replace('deepcopy(data)', 'data')
    script = script.replace('model = Net()', 'model, data = Net(), data.to("cpu")')
    assert compile_fixture(script=script)['seeds'] == [12, 18, 29]


@pytest.mark.parametrize('before', [
    'data = dataset[1]', 'if args.seed: data, other = dataset[1], data',
    'from other import data', 'copies = [(data := dataset[1]) for _ in range(1)]',
    'def swap():\n        nonlocal data\n        data = dataset[1]\n    swap()',
])
def test_run_cannot_replace_the_graph_before_the_selected_sampler(before):
    script = SCRIPT.replace('    if args.full:', f'    {before}\n    if args.full:', 1)
    with pytest.raises(ValueError, match='data'):
        compile_fixture(script=script)


@pytest.mark.parametrize('old,new', [
    ('replace=False', 'replace=True'), ('< percls_trn', '<= percls_trn'),
    ('not in val_idx]', 'not in val_idx][:2]'), ('mask[index]', 'mask[index[:2]]'),
    ('np.random.RandomState(seed)', 'np.random.RandomState(7)'), ('import numpy as np', 'import other as np'),
    ('int(round(args.val_rate * len(data.y)))', 'int(args.val_rate * len(data.y))'),
    ('/ dataset.num_classes', '/ 2'), ('args.seed = seeds[i]', 'args.seed = seeds[0]'),
    ('args.seed = seeds[i]', 'if args.full: i = 0\n        args.seed = seeds[i]'),
    ('args.seed = seeds[i]', 'pairs = [(i := 0) for _ in range(2)]\n        args.seed = seeds[i]'),
    ('args.seed = seeds[i]', 'def reset():\n            global i\n            i = 0\n        reset()\n        args.seed = seeds[i]'),
    ('args.seed = seeds[i]', 'data = dataset[1]\n        args.seed = seeds[i]'),
    ('from copy import deepcopy', 'from other import deepcopy'),
    ('scores = []', 'deepcopy = lambda x: dataset[1]\n    scores = []'),
    ('args.seed = seeds[i]', 'args.seed = seeds[i]\n        args.seed = 55'),
    ('args = ap.parse_args()', 'args = ap.parse_args([])'),
    ('scores = []', 'scores = []\n    val_lb += 1'),
    ('from sampler import sample', 'from other import sample'),
    ('from sampler import sample', 'from sampler import sample\nfrom author_model import SignalModel as sample'),
    ('data = dataset[0]', 'data = dataset[1]'),
    ('val_lb, args.seed)', 'val_lb, 0)'), ('for i in range(args.runs)', 'for i in range(2)'),
])
def test_algorithm_or_binding_changes_fail_closed(old, new):
    assert old in SAMPLER or old in SCRIPT
    with pytest.raises(ValueError):
        compile_fixture(script=SCRIPT.replace(old, new), sampler=SAMPLER.replace(old, new))


@pytest.mark.parametrize('change', [
    lambda r, c, refs: r['rate_source'].update(path='other.py'),
    lambda r, c, refs: r['sampler_source'].update(function='other'),
    lambda r, c, refs: r.update(seeds=[1, 2, 3]),
    lambda r, c, refs: c.update(labels='data.x'),
    lambda r, c, refs: c.update(test_indices='data.val_mask'),
    lambda r, c, refs: c.update(expected_runs=2),
    lambda r, c, refs: c['scope'].update(function='other'),
    lambda r, c, refs: refs[0].update(quote='default=.5'),
    lambda r, c, refs: refs[1].update(quote=SAMPLER[SAMPLER.index('def sample'):]),
    lambda r, c, refs: refs[1].update(source='inventory'),
])
def test_location_citations_and_selectors_cannot_substitute_unrelated_evidence(change):
    with pytest.raises(ValueError):
        compile_fixture(change=change)


def seeded_fixture(fixture):
    proposal = fixture['proposal']
    data = {'features': [[-2.]] + [[2.]] * 11, 'labels': [0] + [1] * 11}
    for name, content in [('sampler.py', SAMPLER), ('train.py', SCRIPT), ('dataset.json', json.dumps(data))]:
        path = fixture['workspace'] / name
        path.write_text(content, encoding='utf-8')
        fixture['snapshot']['files'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    next(c for c in proposal['citations'] if c.get('path') == 'train.py')['quote'] = SCRIPT
    proposal['citations'].append({'id': 'sampler', 'source': 'repository', 'path': 'sampler.py', 'quote': SAMPLER})
    proposal['capture']['citations'].append('sampler')
    proposal['capture'].update(**deepcopy(CAPTURE), expected_test_samples=deepcopy(RULE))


def test_planner_offers_complete_proven_recipe_and_repairs_for_selected_command(tmp_path):
    fixture = series_fixture(tmp_path)
    seeded_fixture(fixture)
    packet = build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    wrong = deepcopy(fixture['proposal'])
    wrong['capture']['expected_test_samples'] = 3  # Cited repetition count, unrelated to test size.
    with pytest.raises(PlanEvidenceError, match='per-run seeds'):
        validate_plan(wrong, packet, fixture['workspace'])
    step = fixture['proposal']['steps'][0]
    packet['experiment_protocol'] = {'implementation': step,
        'effective_author_parameters': _effective_author_parameters(packet, step)}
    view = _planning_view(packet)
    hint = view['program_detected_seeded_split']
    assert hint['expected_test_samples'] == RULE
    assert {view['evidence_excerpts'][key]['path'] for key in hint['required_evidence_ids']} == {'train.py', 'sampler.py'}
    messages = _planning_diagnostics({'unsupported': 'no sizes'}, packet, fixture['workspace'], ValueError('no sizes'))
    assert 'stratified_remainder' in messages[-1] and 'required_evidence_ids' in messages[-1]


def test_strict_plan_replays_selected_seed_order_and_rejects_reordered_seeds(tmp_path):
    fixture = series_fixture(tmp_path)
    seeded_fixture(fixture)
    verify_strict_split_replay(fixture, compile_fixture(), lambda rule: rule['seeds'].reverse())


def test_training_and_fresh_replay_confirm_exact_sample_membership(tmp_path):
    fixture, plan, digest, execution = run_series(tmp_path, mutate=seeded_fixture)
    workspace = fixture['workspace']
    verified = verify_capture(plan, workspace, execution, digest)
    for key in ('capture', 'independent_metrics'):
        assert verified[key]['test_samples'] == [6] * 3
        assert [item['split_seed'] for item in verified[key]['runs']] == [12, 18, 29]
        assert all(r['split_masks_verified'] and r['split_census'] == [1, 11] for r in verified[key]['runs'])
    root = workspace / '_autorepro_capture'
    for mutation in ({'split_seed': 0}, {'split_census': [2, 10]}, {'split_masks_verified': False}):
        independent = deepcopy(verified['independent_metrics'])
        independent['runs'][0].update(mutation)
        with pytest.raises(ValueError, match='differs'):
            verify_series_receipts(plan['capture'], root, verified['capture'], independent)
    independent = deepcopy(verified['independent_metrics'])
    independent['runs'][0]['split_census'] = [True, 11]
    with pytest.raises(ValueError, match='label census'):
        verify_series_receipts(plan['capture'], root, verified['capture'], independent)
    altered = deepcopy(plan['capture'])
    altered['expected_test_samples']['seeds'].reverse()
    with pytest.raises(ValueError, match='seeds differ'):
        validate_capture(altered, fixture['packet'], workspace, selected_steps=plan['steps'],
                         selected_citations=plan['citations'])
    # Keep counts, receipts and hashes consistent, but swap a held-out node with
    # a validation node. Only actual seed-based membership replay catches this.
    env = native_environment()
    subprocess.run([sys.executable, '-c', '''
import hashlib, json, torch
from pathlib import Path
path = Path("run_000_tensors.pt")
values = torch.load(path, weights_only=True)
split = values['sampled_partition']
i = int(split['test_mask'].nonzero()[0, 0])
j = int(split['val_mask'].nonzero()[0, 0])
for key in ('test_mask', 'val_mask'):
    split[key][[i,j]] = split[key][[j,i]]
values['test_indices'] = split['test_mask']
torch.save(values, path)
file = Path('capture.json')
capture = json.loads(file.read_text())
for row in [capture, capture['runs'][0]]:
    row['files_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
file.write_text(json.dumps(capture))
'''], cwd=root, env=env, check=True, timeout=90)
    result = invoke(workspace, 'evaluate', env)
    assert result.returncode != 0 and 'Independent seeded partition differs' in result.stderr
