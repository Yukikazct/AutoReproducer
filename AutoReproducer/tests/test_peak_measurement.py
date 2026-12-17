"""Peak sampling reports what it observed, and says so when it observed nothing."""
import os
import sys

from src.peak_measurement import PeakSampler, process_tree


def test_a_sampler_that_never_sampled_reports_unavailable_not_zero():
    receipt = PeakSampler(os.getpid(), interval_s=60).start().stop()
    assert receipt['status'] == 'unavailable'
    assert receipt['peak_ram_bytes'] is None and receipt['peak_vram_bytes'] is None
    assert receipt['samples'] == 0 and receipt['reason']


def test_the_tree_includes_the_pid_and_every_descendant():
    assert process_tree(1, {1: [2], 2: [3], 9: [10]}) == {1, 2, 3}
    assert process_tree(5, {}) == {5}


def test_one_sample_reads_this_process_memory():
    sampler = PeakSampler(os.getpid(), interval_s=60, vram=False)
    sampler.sample()
    receipt = sampler.receipt()
    assert receipt['status'] == 'measured'
    assert receipt['peak_ram_bytes'] > 0 and receipt['ram_samples'] == 1
    assert receipt['ram_method'] == 'process_tree_working_set'
    if sys.platform == 'win32':
        # Windows samples its own job tree through GetProcessMemoryInfo.
        assert receipt['vram_method'] in (None, 'nvidia_smi_compute_apps')
