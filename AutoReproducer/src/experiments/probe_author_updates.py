"""Measure a bounded prefix of the original PyTorch command in a probe-only process."""
import json
from pathlib import Path
import runpy
import sys

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from method_telemetry import Measurements, apply_cuda_allocator_limit


class _PrefixComplete(BaseException):
    pass


def main():
    runtime = Path(__file__).resolve().parent
    config = json.loads((runtime / 'probe_config.json').read_text('utf-8'))
    device = torch.device(config['device'])
    if device.type == 'cuda':
        apply_cuda_allocator_limit(device)
    measurement = Measurements(device, sync_steps=True)
    measurement.start()

    def observe(optimizer, args, kwargs):
        devices = {p.device for group in optimizer.param_groups for p in group['params']
                   if p.grad is not None}
        if not devices:
            return
        expected = torch.device('cuda', torch.cuda.current_device()) if device.type == 'cuda' else device
        if devices != {expected}:
            raise ValueError('Optimizer parameters do not match the measured training device')
        measurement.step()
        if len(measurement.updates) >= config['steps']:
            raise _PrefixComplete()

    hook = register_optimizer_step_post_hook(observe)
    try:
        sys.argv = [str(runtime / 'observe_author.py'), config['step']]
        runpy.run_path(sys.argv[0], run_name='__main__')
    except _PrefixComplete:
        pass
    finally:
        hook.remove()
    measurement.save(runtime, config['spec_sha256'], probe=True)


if __name__ == '__main__':
    main()
