"""SGC numerical checks with a small, local Planetoid graph."""
import hashlib
import json
import pickle

import numpy as np
import pytest

sp = pytest.importorskip('scipy.sparse')
from src.experiments import sgc_verify


def _graph(tmp_path, monkeypatch, *, duplicate=False):
    # The test files are in descending id order. Leave out 15 nodes after
    # the first two, so the third test id cannot be obtained by slicing.
    prefix = 40 + 500
    nodes = prefix + 1015
    a, b, c = prefix, prefix + 1, prefix + 17
    graph = dict.fromkeys(range(nodes), [])
    graph[a], graph[b], graph[c] = [b, b], [c], [c]
    ids = [*range(nodes - 1, c - 1, -1), b, b if duplicate else a]
    train = sp.csr_matrix(np.eye(2).repeat(20, axis=0))
    allx = sp.vstack([train, sp.csr_matrix((500, 2))], format='csr')
    ally = np.eye(2, dtype=int)[np.arange(prefix) % 2]
    tx = np.tile([1., 0.], (1000, 1))
    tx[-3:] = [[0., 5.], [0., 0.], [2., 0.]]
    ty = np.tile([1, 0], (1000, 1))
    ty[-3] = [0, 1]
    values = (train, ally[:40], sp.csr_matrix(tx), ty, allx, ally, graph)
    blobs = [pickle.dumps(value) for value in values] + [''.join(f'{i}\n' for i in ids).encode()]
    digest = hashlib.sha256(b''.join(hashlib.sha256(item).digest() for item in blobs)).hexdigest()
    monkeypatch.setitem(sgc_verify._DATASETS, 'citeseer', (nodes, 2, 2, digest))
    (tmp_path / 'data').mkdir()
    blobs[-1] = blobs[-1].replace(b'\n', b'\r\n')
    for name, data in zip(sgc_verify._FILES, blobs, strict=True):
        (tmp_path / 'data' / f'ind.citeseer.{name}').write_bytes(data)


def test_two_hops_are_normalized_and_missing_nodes_are_not_scored(tmp_path, monkeypatch):
    _graph(tmp_path, monkeypatch)
    inputs, _, _ = sgc_verify._test_inputs(tmp_path, 'citeseer')
    k = 1 / np.sqrt(6)
    propagation = np.array([[1/2, k, 0], [k, 1/3, 1/3], [0, 1/3, 2/3]])
    expected = propagation @ propagation @ [[1, 0], [0, 0], [0, 1]]
    np.testing.assert_allclose(inputs[:3].toarray(), expected)

    checkpoints = [tmp_path / 'model.npz', tmp_path / 'biased.npz']
    for path, bias in zip(checkpoints, ([0, 0], [0, 2])):
        np.savez(path, **{'W.weight': np.eye(2, dtype=np.float32), 'W.bias': np.array(bias, np.float32)})
    first, second = sgc_verify.verify_trials(tmp_path, 'citeseer', checkpoints)
    labels = hashlib.sha256(np.array([0, 0, 1] + [0] * 997, dtype='<i8').tobytes()).hexdigest()
    assert first == {'correct': 1000, 'total': 1000, 'accuracy': 1.,
                     'predictions_sha256': labels, 'labels_sha256': labels}
    assert second == {'correct': 1, 'total': 1000, 'accuracy': 0.001, 'labels_sha256': labels,
                      'predictions_sha256': hashlib.sha256(np.ones(1000, dtype='<i8').tobytes()).hexdigest()}


def test_damaged_data_rejected_before_pickle(tmp_path, monkeypatch):
    _graph(tmp_path, monkeypatch)
    (tmp_path / 'data' / 'ind.citeseer.tx').write_bytes(b'changed')
    monkeypatch.setattr(pickle, 'loads', lambda *a, **k: pytest.fail('Unverified pickle'))
    with pytest.raises(ValueError, match='differs from pinned'):
        sgc_verify.verify_trials(tmp_path, 'citeseer', [tmp_path / 'model.npz'])


def test_duplicate_test_nodes_rejected(tmp_path, monkeypatch):
    _graph(tmp_path, monkeypatch, duplicate=True)
    with pytest.raises(ValueError, match='test split'):
        sgc_verify.verify_trials(tmp_path, 'citeseer', [tmp_path / 'model.npz'])


@pytest.mark.parametrize('invalid', [
    {'W.bias': np.array([0., np.nan], np.float32)},
    {'W.weight': np.ones((2, 3), np.float32)},
    {'W.weight': np.zeros((2, 2), np.int32)},
    {'labels': np.zeros(1000)},
])
def test_invalid_checkpoint_rejected(tmp_path, monkeypatch, invalid):
    _graph(tmp_path, monkeypatch)
    path = tmp_path / 'model.npz'
    params = {'W.weight': np.eye(2, dtype=np.float32), 'W.bias': np.zeros(2, np.float32)}
    np.savez(path, **{**params, **invalid})
    with pytest.raises(ValueError, match='SGC'):
        sgc_verify.verify_trials(tmp_path, 'citeseer', [path])


def test_cli_scores_in_spec_order_without_a_training_receipt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seeds = [88, 17]
    epochs = {'pubmed': 100, 'cora': 100, 'citeseer': 150}
    spec = {'spec_sha256': 'a' * 64, 'parameters': {'epochs': epochs, 'seeds': seeds,
                                                  'control_epochs': {'citeseer': 100}}}
    (tmp_path / 'experiment.json').write_text(json.dumps(spec), encoding='utf-8')
    artifacts = tmp_path / 'artifacts'
    artifacts.mkdir()
    monkeypatch.setattr(sgc_verify, '_test_inputs',
                        lambda *args: (sp.eye(2, format='csr'), np.array([0, 1]), 2))
    expected = []
    for prefix in [*epochs, 'citeseer_100']:
        for seed in seeds:
            checkpoint = artifacts / f'{prefix}_{seed}.npz'
            bias = np.array([seed, 0] if prefix == 'citeseer_100' else [0, 0], np.float32)
            np.savez(checkpoint, **{'W.weight': np.eye(2, dtype=np.float32), 'W.bias': bias})
            expected.append((prefix.split('_')[0], seed, hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    sgc_verify.main()
    report = json.loads((artifacts / 'evaluation.json').read_text(encoding='utf-8'))
    assert report['spec_sha256'] == spec['spec_sha256']
    assert [(row['dataset'], row['seed'], row['checkpoint_sha256'])
            for row in report['trials'] + report['controls']] == expected
    assert [row['correct'] for row in report['trials']] == [2] * 6
    assert [row['correct'] for row in report['controls']] == [1] * 2
