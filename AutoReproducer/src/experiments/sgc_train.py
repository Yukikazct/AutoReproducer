"""Observe the pinned SGC citation entry point in an isolated author workspace."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import metrics  # From the unmodified author checkout, alongside citation.py.


def _digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').reshape(-1).tobytes()).hexdigest()


def train_trial(dataset, seed, parameters, artifacts, *, control=False):
    argv = ['python', 'citation.py', '--dataset', dataset, '--tuned', '--no-cuda', '--seed', str(seed)]
    epochs = parameters['control_epochs' if control else 'epochs'][dataset]
    if epochs != 100:
        argv.extend(['--epochs', str(epochs)])
    decay = parameters['weight_decay'][dataset]
    updates = 0
    optimizer = None
    terminal = None
    accuracy = metrics.accuracy

    def after_step(current, args, kwargs):
        nonlocal optimizer, updates
        if (not isinstance(current, torch.optim.Adam) or len(current.param_groups) != 1
                or (optimizer is not None and current is not optimizer) or terminal is not None):
            raise ValueError('Unexpected SGC optimizer or update after test evaluation')
        group = current.param_groups[0]
        updates += 1
        if (group['lr'] != parameters['learning_rate'] or group['weight_decay'] != decay
                or any(p.grad is None or p.device.type != 'cpu' or current.state[p]['step'].item() != updates
                       for p in group['params'])):
            raise ValueError('SGC Adam settings or parameter updates differ from the trial')
        optimizer = current

    def observe_accuracy(output, labels):
        nonlocal terminal
        score = accuracy(output, labels)
        # The same function is called for 500 validation nodes before testing.
        if len(labels) == 1000:
            if terminal is not None or updates != epochs or not torch.isfinite(output).all():
                raise ValueError('Expected one finite SGC test evaluation after all updates')
            terminal = (output.detach().argmax(1), labels.detach().clone(), score)
        return score

    with (patch.object(sys, 'argv', argv[1:]), patch.object(metrics, 'accuracy', observe_accuracy),
          register_optimizer_step_post_hook(after_step)):
        result = runpy.run_path('citation.py', run_name='__main__')

    args, model = result['args'], result['model']
    if (not torch.isfinite(result['features']).all() or not torch.isfinite(result['acc_val'])
            or result['features'].dtype != torch.float32):
        raise ValueError('Invalid SGC propagated features or validation accuracy')
    if (args.dataset != dataset or args.seed != seed or torch.initial_seed() != seed
            or args.model != 'SGC' or args.cuda or not args.tuned or args.epochs != epochs
            or args.lr != parameters['learning_rate'] or args.weight_decay != decay
            or args.degree != parameters['degree'] or args.normalization != 'AugNormAdj'
            or model.training or optimizer is None or updates != epochs
            or list(map(id, optimizer.param_groups[0]['params'])) != list(map(id, model.parameters()))):
        raise ValueError('SGC author run differs from the frozen trial')
    if terminal is None or terminal[2] is not result['acc_test']:
        raise ValueError('Missing original SGC test score')
    predicted, labels, score = terminal
    if (predicted.shape != labels.shape or labels.shape != (1000,)
            or not torch.equal(labels, result['labels'][result['idx_test']])):
        raise ValueError('SGC test predictions or labels do not match the author split')
    correct = int((predicted == labels).sum())
    if correct / len(labels) != score.item():
        raise ValueError('SGC predictions disagree with the author test score')

    prefix = f'{dataset}_{epochs}' if control else dataset
    checkpoint = artifacts / f'{prefix}_{seed}.npz'
    np.savez(checkpoint, **{key: value.numpy() for key, value in model.state_dict().items()})
    return {'dataset': dataset, 'seed': seed, 'argv': argv, 'updates': updates,
            'correct': correct, 'total': len(labels), 'accuracy': score.item(),
            'predictions_sha256': _digest(predicted), 'labels_sha256': _digest(labels),
            'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'weight_decay': args.weight_decay, 'device': result['features'].device.type,
            'normalization': args.normalization, 'degree': args.degree,
            'feature_dtype': str(result['features'].dtype)}


def main():
    spec = json.loads(Path('experiment.json').read_text(encoding='utf-8'))
    parameters = spec['parameters']
    if parameters['device'] != 'cpu':
        raise ValueError('SGC citation trials require CPU execution')
    artifacts = Path('artifacts')
    artifacts.mkdir()
    trials = []
    for dataset in parameters['epochs']:
        for seed in parameters['seeds']:
            print(f'SGC {dataset} seed={seed}', flush=True)
            trials.append(train_trial(dataset, seed, parameters, artifacts))
    # Preserve the paper's 100-epoch Citeseer setting separately from the README command.
    controls = []
    for seed in parameters['seeds']:
        print(f'SGC citeseer control seed={seed}', flush=True)
        controls.append(train_trial('citeseer', seed, parameters, artifacts, control=True))
    (artifacts / 'training.json').write_text(json.dumps({
        'spec_sha256': spec['spec_sha256'], 'trials': trials, 'controls': controls
    }, allow_nan=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
