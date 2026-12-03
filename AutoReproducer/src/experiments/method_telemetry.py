"""Comparable measurements for the fixed method runs and their short probes."""
import json
import os
import sys
import time
from pathlib import Path

import torch


def apply_cuda_allocator_limit(device):
    limit = os.environ.get('AUTOREPRO_METHOD_VRAM_BYTES')
    if limit:
        index = device.index if device.index is not None else torch.cuda.current_device()
        total = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, int(limit) / total), index)


def peak_ram_bytes():
    if sys.platform == 'win32':
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [('size', ctypes.c_uint32), ('page_faults', ctypes.c_uint32),
                        ('peak_working_set', ctypes.c_size_t), ('working_set', ctypes.c_size_t),
                        ('quota_peak_paged', ctypes.c_size_t), ('quota_paged', ctypes.c_size_t),
                        ('quota_peak_nonpaged', ctypes.c_size_t), ('quota_nonpaged', ctypes.c_size_t),
                        ('pagefile', ctypes.c_size_t), ('peak_pagefile', ctypes.c_size_t)]

        counters = Counters(size=ctypes.sizeof(Counters))
        getter = ctypes.windll.psapi.GetProcessMemoryInfo
        getter.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32)
        if getter(ctypes.c_void_p(-1), ctypes.byref(counters), counters.size):
            return counters.peak_working_set
        return None
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024


class Measurements:
    def __init__(self, device, *, sync_steps=False):
        self.device = torch.device(device)
        self.sync_steps = sync_steps
        # Windows CPython 3.11/3.12 monotonic() can tick only every 15.6 ms.
        self.first = time.perf_counter()
        self.updates = []

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def start(self):
        self.sync()
        self.started = self.last = time.perf_counter()

    def step(self):
        if self.sync_steps:
            self.sync()
        now = time.perf_counter()
        self.updates.append(now - self.last)
        self.last = now

    def save(self, out, spec_sha256, *, probe):
        self.sync()
        cuda = self.device.type == 'cuda'
        values = {'spec_sha256': spec_sha256, 'probe': probe, 'device': self.device.type,
                  'setup_seconds': self.started - self.first, 'finish_seconds': time.perf_counter() - self.last,
                  'training_seconds': self.last - self.started, 'steps': len(self.updates),
                  'update_seconds': self.updates, 'peak_ram_bytes': peak_ram_bytes(),
                  'peak_vram_bytes': torch.cuda.max_memory_reserved(self.device) if cuda else None,
                  'peak_vram_allocated_bytes': torch.cuda.max_memory_allocated(self.device) if cuda else None,
                  'gpu_name': torch.cuda.get_device_name(self.device) if cuda else None}
        (Path(out) / 'resource_measurements.json').write_text(json.dumps(values, allow_nan=False), encoding='utf-8')
