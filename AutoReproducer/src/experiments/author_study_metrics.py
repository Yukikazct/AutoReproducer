"""Capture validation-selected predictions during an isolated copy of the author command."""
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import runpy
import sys

import torch
from method_telemetry import apply_cuda_allocator_limit


def classification_split(glob, label_name, logits):
    labels = glob[label_name].detach().cpu()
    if (logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != len(labels) or not labels.numel()
            or not torch.isfinite(logits).all() or labels.dtype != torch.long
            or labels.min() < 0 or labels.max() >= logits.size(1)):
        raise ValueError('Invalid source-bound classification tensors')
    rows = []
    for name in ('idx_train', 'idx_val', 'idx_test'):
        index = glob[name].detach().cpu()
        if index.dtype == torch.bool and index.shape == labels.shape:
            index = index.nonzero(as_tuple=False).flatten()
        if index.ndim != 1 or index.dtype != torch.long or not index.numel():
            raise ValueError('Missing classification split indices')
        rows.append(index.tolist())
    combined = [i for row in rows for i in row]
    if len(combined) != len(set(combined)) or min(combined) < 0 or max(combined) >= len(labels):
        raise ValueError('Study requires disjoint nonempty train, validation and held-out sets')
    identity = hashlib.sha256(json.dumps([rows, labels.tolist()], separators=(',', ':')).encode()).hexdigest()
    return labels, rows, identity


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
    selected_predictions = heldout = None

    def inspect(frame, event, returned):
        nonlocal best_loss, best, split_hash, epochs, author_best, heldout_called
        nonlocal selected_predictions, heldout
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
        if event != 'return' or code.co_name not in {contract['function'], 'test', '<module>'} or Path(code.co_filename).resolve() != target:
            return
        if code.co_name == '<module>':
            value = frame.f_globals.get(contract['best_validation_loss'])
            if value is not None:
                author_best = float(value.detach()) if torch.is_tensor(value) else float(value)
            return
        if code.co_name == 'test':
            logits = frame.f_locals.get(contract['test_logits'])
            if not heldout_called or not torch.is_tensor(logits) or selected_predictions is None:
                raise ValueError('Terminal author evaluation did not produce the bound predictions')
            logits = logits.detach()
            labels, rows, identity = classification_split(frame.f_globals, contract['labels'], logits)
            predictions = logits.argmax(dim=1).cpu()
            if identity != split_hash or not torch.equal(predictions, selected_predictions):
                raise ValueError('Terminal author predictions or data differ from the validation-selected epoch')
            # The parent checks the author's scalar only after freezing a candidate. It is not a selection metric.
            binding = contract['terminal_accuracy']
            reported = returned if binding['source'] == 'return' else frame.f_locals.get(binding['name'])
            if torch.is_tensor(reported) and reported.numel() == 1:
                reported = reported.detach().item()
            heldout = {'predicted': predictions[rows[2]].tolist(), 'actual': labels[rows[2]].tolist(),
                       'author_accuracy': float(reported) if isinstance(reported, Real) and math.isfinite(reported) else None}
            best['terminal_predictions_sha256'] = hashlib.sha256(
                json.dumps(predictions.tolist(), separators=(',', ':')).encode()).hexdigest()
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
        # This observer selects epochs from validation loss. The unchanged author can print its own terminal metrics.
        with torch.no_grad():
            logits = local[contract['logits']].detach()
            labels, rows, identity = classification_split(glob, contract['labels'], logits)
            if split_hash is not None and split_hash != identity:
                raise ValueError('Original labels or splits changed during training')
            split_hash = identity
            val = rows[1]
            criterion = {'cross_entropy': torch.nn.functional.cross_entropy,
                         'nll_loss': torch.nn.functional.nll_loss}[contract['validation_loss_function']]
            observed_loss = criterion(logits[val], labels[val].to(logits.device))
            if not torch.isclose(observed_loss, loss.detach(), rtol=1e-5, atol=1e-7):
                raise ValueError('Returned validation loss differs from the frozen validation split')
            if (final_epoch and epochs != contract['epoch_limit'] or not final_epoch and observed_loss.item() >= best_loss):
                return
            selected_predictions = logits.argmax(dim=1).cpu()
            best = {'validation_accuracy': (selected_predictions[val] == labels[val]).double().mean().item(),
                    'selected_epoch': epochs}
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
    if heldout is None or not best or not matched:
        raise ValueError('No validation-selected epoch was observed')
    raw = json.dumps(heldout, separators=(',', ':'), allow_nan=False).encode()
    (runtime / 'heldout_predictions.json').write_bytes(raw)
    (runtime / 'study_measurement.json').write_text(json.dumps({
        **best, 'study_sha256': cfg['study_sha256'], 'trial_sha256': cfg['trial_sha256'],
        'effective_lr': cfg['lr'], 'effective_seed': cfg['seed'],
        'split_sha256': split_hash, 'epochs': epochs, 'heldout_sha256': hashlib.sha256(raw).hexdigest()
    }, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
