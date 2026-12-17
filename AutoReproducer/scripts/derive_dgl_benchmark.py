"""Derive DGL 1.1.2 citation inputs independently from the pinned Planetoid Git blobs."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
from urllib.request import urlopen

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dgl_benchmark_reference import REFERENCE, REVISION


def derive(dataset, raw_dir=None):
    blobs = {}
    for part, expected in REFERENCE[dataset]['raw_sha256'].items():
        name = f'ind.{dataset}.{part}'
        if raw_dir is None:
            url = f'https://raw.githubusercontent.com/tkipf/gcn/{REVISION}/gcn/data/{name}'
            with urlopen(url, timeout=30) as response:
                data = response.read(64 * 1024**2 + 1)
        else:
            data = (raw_dir / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Pinned Git blob differs: {name}')
        blobs[part] = data
    # Decode only the exact upstream objects whose SHA-256 values were checked above.
    test_order = np.array([int(value) for value in blobs.pop('test.index').splitlines()])
    arrays = {part: pickle.loads(data, encoding='latin1') for part, data in blobs.items()}
    ordered = np.sort(test_order)
    tx, ty = arrays['tx'], arrays['ty']
    if dataset == 'citeseer':
        extent = ordered[-1] - ordered[0] + 1
        expanded = sparse.lil_matrix((extent, tx.shape[1]), dtype=np.float64)
        labels = np.zeros((extent, ty.shape[1]))
        expanded[ordered - ordered[0]] = tx
        labels[ordered - ordered[0]] = ty
        tx, ty = expanded, labels
    features = sparse.vstack((arrays['allx'], tx)).tolil()
    features[test_order] = features[ordered]
    sums = np.asarray(features.sum(axis=1)).ravel()
    reciprocal = np.zeros_like(sums)
    # DGL 1.1.2 uses power(-1) in the matrix dtype. A different reciprocal
    # instruction can change Pubmed's non-binary float32 features by one ULP.
    np.power(sums, -1, out=reciprocal, where=sums != 0)
    def feature_digest(scale):
        normalized = (sparse.diags(scale) @ features).toarray().astype('<f4')
        return hashlib.sha256(normalized.tobytes()).hexdigest()

    if dataset == 'cora':
        # All Cora entries are binary and every row has 1..30 nonzero entries.
        # For those integer sums NumPy 1.26.4's svml_z0_pow_s_la.s gives the
        # preceding float32 for exactly these denominators. Derive both full
        # matrix digests independently of the current host's CPU dispatch.
        reciprocal = (1.0 / sums.astype(np.float64)).astype('<f4')
        svml = reciprocal.copy()
        rounded_down = np.isin(sums, [7, 11, 13, 14, 15, 22, 26, 27, 28, 30])
        svml[rounded_down] = np.nextafter(svml[rounded_down], np.float32(0))
    labels = np.vstack((arrays['ally'], ty))
    labels[test_order] = labels[ordered]
    classes = labels.argmax(axis=1).astype('<i8')
    # Native default reverse_edge=True builds a simple bidirectional graph;
    # preserve self-loops once and remove duplicate raw neighbor entries.
    edges = {(int(i), int(j)) for i, neighbors in arrays['graph'].items() for j in neighbors}
    pairs = np.array(sorted(edges | {(j, i) for i, j in edges}), dtype='<i8')
    return {'num_features': features.shape[1], 'num_classes': labels.shape[1], 'num_edges': len(pairs),
            'feat_sha256': feature_digest(reciprocal),
            **({'feat_svml_sha256': feature_digest(svml)} if dataset == 'cora' else {}),
            'label_sha256': hashlib.sha256(classes.tobytes()).hexdigest(),
            'edge_index_sha256': hashlib.sha256(pairs.tobytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, help='Local copy of the pinned gcn/data directory')
    parser.add_argument('--dataset', choices=sorted(REFERENCE))
    args = parser.parse_args()
    print(json.dumps({name: derive(name, args.raw_dir) for name in ([args.dataset] if args.dataset else REFERENCE)},
                     indent=2))
