"""Capture validation-selected predictions during an isolated copy of the author command."""
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import torch
from method_telemetry import apply_cuda_allocator_limit


def main():
    runtime = Path(__file__).resolve().parent
    cfg = json.loads((runtime / 'study_config.json').read_text('utf-8'))
    contract = cfg['contract']
    target = (runtime.parent / contract['source']['path']).resolve()
    if cfg['device'] == 'cuda':
        apply_cuda_allocator_limit(torch.device('cuda'))
    best_loss = math.inf
    best = split_hash = None
    author_best = None
    epochs = 0
    heldout_called = False

    def inspect(frame, event, returned):
        nonlocal best_loss, best, split_hash, epochs, author_best, heldout_called
        code = frame.f_code
        if event == 'call' and code.co_name in {'test', contract['function']} and Path(code.co_filename).resolve() == target:
            if code.co_name == 'test':
                caller = frame.f_back
                if (heldout_called or not epochs or code.co_firstlineno != contract['test_function_line']
                        or caller.f_code.co_name != '<module>' or Path(caller.f_code.co_filename).resolve() != target
                        or caller.f_lineno != contract['terminal_test_line']):
                    raise ValueError('Held-out evaluation was invoked outside the frozen terminal call')
                heldout_called = True
            elif heldout_called:
                raise ValueError('Training resumed after the held-out set was consulted')
        if event != 'return' or code.co_name not in {contract['function'], '<module>'} or Path(code.co_filename).resolve() != target:
            return
        if code.co_name == '<module>':
            value = frame.f_globals.get(contract['best_validation_loss'])
            if value is not None:
                author_best = float(value.detach()) if torch.is_tensor(value) else float(value)
            return
        final_epoch = contract['epoch_selection'] == 'last'
        if code.co_firstlineno != contract['function_line'] or not final_epoch and returned is None:
            return
        local, glob = frame.f_locals, frame.f_globals
        rates = {group['lr'] for group in glob[contract['optimizer']].param_groups}
        if rates != {cfg['lr']} or torch.initial_seed() != cfg['seed']:
            raise ValueError('Effective optimizer learning rate or PyTorch seed differs from the trial')
        loss = local[contract['validation_loss']]
        if ((not final_epoch and returned is not loss) or not torch.is_tensor(loss) or loss.numel() != 1 or not math.isfinite(loss.item())
                or glob[contract['model']].training is not False):
            raise ValueError('Expected the source-bound scalar validation loss')
        epochs += 1
        # Only validation loss determines the selected epoch. No test metric is computed in this process.
        with torch.no_grad():
            logits = local[contract['logits']].detach()
            labels = glob[contract['labels']].detach().cpu()
            indices = [glob[name].detach().cpu() for name in ('idx_train', 'idx_val', 'idx_test')]
            if (logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != len(labels)
                    or not torch.isfinite(logits).all() or labels.dtype != torch.long
                    or labels.min() < 0 or labels.max() >= logits.size(1)):
                raise ValueError('Invalid source-bound classification tensors')
            rows = []
            for index in indices:
                if index.dtype == torch.bool and index.shape == labels.shape:
                    index = index.nonzero(as_tuple=False).flatten()
                if index.ndim != 1 or index.dtype != torch.long or not index.numel():
                    raise ValueError('Missing classification split indices')
                rows.append(index.tolist())
            combined = [i for row in rows for i in row]
            if len(combined) != len(set(combined)) or min(combined) < 0 or max(combined) >= len(labels):
                raise ValueError('Study requires disjoint nonempty train, validation and held-out sets')
            identity = hashlib.sha256(json.dumps([rows, labels.tolist()], separators=(',', ':')).encode()).hexdigest()
            if split_hash is not None and split_hash != identity:
                raise ValueError('Original labels or splits changed during training')
            split_hash = identity
            val, test = rows[1], rows[2]
            criterion = {'cross_entropy': torch.nn.functional.cross_entropy,
                         'nll_loss': torch.nn.functional.nll_loss}[contract['validation_loss_function']]
            observed_loss = criterion(logits[val], labels[val].to(logits.device))
            if not torch.isclose(observed_loss, loss.detach(), rtol=1e-5, atol=1e-7):
                raise ValueError('Returned validation loss differs from the frozen validation split')
            if (final_epoch and epochs != contract['epoch_limit'] or not final_epoch and observed_loss.item() >= best_loss):
                return
            predictions = logits.argmax(dim=1).cpu()
            best = {'validation_accuracy': (predictions[val] == labels[val]).double().mean().item(),
                    'selected_epoch': epochs, 'heldout': {'predicted': predictions[test].tolist(), 'actual': labels[test].tolist()}}
            best_loss = observed_loss.item()

    old = sys.getprofile()
    try:
        sys.setprofile(inspect)
        sys.argv = [str(runtime / 'observe_author.py'), cfg['step']]
        runpy.run_path(sys.argv[0], run_name='__main__')
    finally:
        sys.setprofile(old)
    matched = (epochs == contract['epoch_limit'] if contract['epoch_selection'] == 'last' else
               author_best is not None and math.isclose(author_best, best_loss, rel_tol=1e-5, abs_tol=1e-7))
    if not heldout_called or not best or not matched:
        raise ValueError('No validation-selected epoch was observed')
    heldout = best.pop('heldout')
    raw = json.dumps(heldout, separators=(',', ':'), allow_nan=False).encode()
    (runtime / 'heldout_predictions.json').write_bytes(raw)
    (runtime / 'study_measurement.json').write_text(json.dumps({
        **best, 'study_sha256': cfg['study_sha256'], 'trial_sha256': cfg['trial_sha256'],
        'effective_lr': cfg['lr'], 'effective_seed': cfg['seed'],
        'split_sha256': split_hash, 'epochs': epochs, 'heldout_sha256': hashlib.sha256(raw).hexdigest()
    }, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
