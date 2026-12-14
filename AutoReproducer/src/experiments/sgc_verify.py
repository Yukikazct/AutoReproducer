"""Independently score pinned SGC checkpoints from raw Planetoid inputs."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import pickle

import numpy as np
import scipy.sparse as sp


# Tiiiger/SGC 2c7a2727e82e462d8ef9d6e57f0b08888e16488f. Check the actual
# bytes before unpickling, even when the caller has already verified Git.
_FILES = ('x', 'y', 'tx', 'ty', 'allx', 'ally', 'graph', 'test.index')
# Node count, feature count, class count, digest of ordered file digests.
_DATASETS = {
    'cora': (2708, 1433, 7, 'f8bb3a8b5d1a043be99b2b7cb9d99903a2758e98521219a0dc9c5e0ffc709608'),
    'citeseer': (3327, 3703, 6, '85b6b7b36651a8942bcca5557145a3e7aa550feba16812575e6e039addde9be5'),
    'pubmed': (19717, 500, 3, '779c6bad7087927da1e1426c173e9be3a44faafe8ef79e214f1e9bd537afbf1e'),
}


def _test_inputs(repo, dataset):
    if dataset not in _DATASETS:
        raise ValueError('Unknown SGC citation dataset')
    nodes, features, classes, expected = _DATASETS[dataset]
    raw = [(repo / 'data' / f'ind.{dataset}.{name}').read_bytes() for name in _FILES]
    raw[-1] = raw[-1].replace(b'\r\n', b'\n')  # Git text checkout on Windows
    if hashlib.sha256(b''.join(hashlib.sha256(item).digest() for item in raw)).hexdigest() != expected:
        raise ValueError(f'{dataset} Planetoid data differs from pinned SGC files')
    x, y, tx, ty, allx, ally, graph = (pickle.loads(item, encoding='latin1') for item in raw[:-1])
    ids = np.array([int(line) for line in raw[-1].splitlines()], dtype=np.int64)
    test = np.sort(ids)
    train = 20 * classes
    prefix = allx.shape[0]
    if (x.shape != (train, features) or y.shape != (train, classes)
            or allx.shape != (prefix, features) or ally.shape != (prefix, classes)
            or (allx[:train] != x).nnz or not np.array_equal(ally[:train], y)
            or prefix < train + 500 or not np.all(y.sum(axis=0) == 20)):
        raise ValueError('Invalid Planetoid training or validation split')
    if (test.size != 1000 or np.unique(test).size != 1000
            or test[0] != prefix or test[-1] != nodes - 1
            or nodes - prefix - test.size != (15 if dataset == 'citeseer' else 0)
            or tx.shape != (test.size, features) or ty.shape != (test.size, classes)
            or not np.all(ty.sum(axis=1) == 1) or not np.all((ty == 0) | (ty == 1))):
        raise ValueError('Invalid Planetoid test split')

    # tx and ty follow the *file* order of test ids. Scatter directly onto
    # node ids, leaving the 15 missing Citeseer rows zero and out of the test.
    scatter = sp.csr_matrix((np.ones(ids.size), (ids - prefix, np.arange(ids.size))),
                            shape=(nodes - prefix, ids.size))
    inputs = sp.vstack([allx, scatter @ tx], format='csr')
    labels = ty[np.argsort(ids)].argmax(axis=1)
    sums = inputs.sum(axis=1).A1
    inputs = sp.diags(1 / np.where(sums == 0, 1, sums)) @ inputs

    # Undirected, unweighted simple graph. Collapse duplicate citations
    # before adding I, retaining the original self-edges in A.
    if set(graph) != set(range(nodes)):
        raise ValueError('Planetoid graph does not cover all nodes')
    rows, cols = zip(*((i, j) for i, neighbors in graph.items() for j in neighbors))
    adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nodes, nodes))
    adj.data.fill(1)
    adj = adj.maximum(adj.T) + sp.eye(nodes)
    scale = sp.diags(adj.sum(axis=1).A1 ** -0.5)
    s = scale @ adj @ scale
    return s[test] @ (s @ inputs), labels, classes


def _digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def verify_trials(repo: Path, dataset: str, checkpoints: list[Path | BytesIO]) -> list[dict]:
    """Evaluate all trials in order, using float64 propagation and no author code."""
    if not checkpoints:
        raise ValueError('No SGC checkpoint to verify')
    inputs, labels, classes = _test_inputs(repo, dataset)
    results = []
    for path in checkpoints:
        with np.load(path, allow_pickle=False) as state:
            if sorted(state.files) != ['W.bias', 'W.weight']:
                raise ValueError('Unexpected SGC state dictionary')
            weight, bias = state['W.weight'], state['W.bias']
        if (weight.shape != (classes, inputs.shape[1]) or bias.shape != (classes,)
                or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (weight, bias))):
            raise ValueError('Invalid SGC linear layer parameters')
        predictions = (inputs @ weight.T + bias).argmax(axis=1)
        correct = int(np.count_nonzero(predictions == labels))
        results.append({'correct': correct, 'total': len(labels), 'accuracy': correct / len(labels),
                        'predictions_sha256': _digest(predictions), 'labels_sha256': _digest(labels)})
    return results


def main():
    spec = json.loads(Path('experiment.json').read_text(encoding='utf-8'))
    parameters = spec['parameters']
    seeds = parameters['seeds']
    if (parameters['epochs'] != {'cora': 100, 'citeseer': 150, 'pubmed': 100}
            or parameters['control_epochs'] != {'citeseer': 100}
            or not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError('Invalid SGC citation experiment schedule')

    artifacts = Path('artifacts')
    report = {'spec_sha256': spec['spec_sha256'], 'trials': [], 'controls': []}
    for group, schedule in [('trials', parameters['epochs']), ('controls', parameters['control_epochs'])]:
        for dataset, epochs in schedule.items():
            prefix = dataset if group == 'trials' else f'{dataset}_{epochs}'
            print(f'Verifying SGC {group}: {dataset}, {epochs} epochs, {len(seeds)} seeds', flush=True)
            # Hash and score the same bytes, independently of the training receipt.
            states = [BytesIO((artifacts / f'{prefix}_{seed}.npz').read_bytes()) for seed in seeds]
            scores = verify_trials(Path.cwd(), dataset, states)
            for seed, state, score in zip(seeds, states, scores, strict=True):
                report[group].append({'dataset': dataset, 'seed': seed,
                                      'checkpoint_sha256': hashlib.sha256(state.getbuffer()).hexdigest(),
                                      **score})
                print(f"SGC {prefix} seed={seed} test={score['correct']}/{score['total']}", flush=True)
    (artifacts / 'evaluation.json').write_text(json.dumps(report, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
