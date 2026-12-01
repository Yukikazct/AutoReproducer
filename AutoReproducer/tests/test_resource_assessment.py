from copy import deepcopy
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from src.method_profiles import method_profile
from src.method_reproduction import MethodReproduction
from src.execution_host import probe_host_capacity
from src.resource_assessment import (apply_probe, assess_resources, normalize_resource_request,
                                     study_recommendation)


MiB = 1024**2
CPU = {'logical_cpus': 4, 'total_ram_bytes': 8192*MiB, 'available_ram_bytes': 4096*MiB,
       'gpu_status': 'none', 'gpus': []}
CUDA = {**CPU, 'gpu_status': 'visible', 'gpus': [
    {'name': 'test GPU', 'total_bytes': 8192*MiB, 'free_bytes': 4096*MiB}]}


def test_from_frozen_command_preserves_unknown_and_never_imports_source():
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', '--epochs=40'],
                       'entrypoint': {'source_path': 'train.py'}}], 'capture': {'device': 'cuda'}}
    packet = {'repository': {'files': {'train.py': {'sha256': 'source', 'text':
        "raise RuntimeError()\np.add_argument('--batch-size', default=16)\n"
        "p.add_argument('--train-size', default=640)\np.add_argument('--runs', default=dynamic())"}}}}
    result = assess_resources(normalize_resource_request({'resource_options': {'mode': 'assess', 'probe': True}}),
                              spec_sha256='plan', plan=plan, packet=packet, capacity=CPU)
    assert result['workload']['batch_size']['source']['line'] == 2
    assert result['estimate']['steps_per_run'] == 1600
    assert result['estimate']['repeat_count'] is None and result['estimate']['total_seconds'] is None
    assert result['recommendation']['status'] == 'unavailable'
    assert result['probe']['status'] == 'unsupported'
    plan['steps'][0]['argv'].extend(['--batch-size', 'AUTO'])
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan,
                              packet=packet, capacity=CUDA)
    assert 'batch_size' not in result['workload']


def measured_assessment(budget=245):
    profile = method_profile('siren_camera_quick')
    options = normalize_resource_request({'resource_options': {'mode': 'explore', 'budget_seconds': budget}})
    result = assess_resources(options, spec_sha256='frozen', profile=profile, capacity=CUDA)
    apply_probe(result, {'status': 'completed', 'elapsed_s': 8, 'evaluation_s': 3, 'measurement': {
        'update_seconds': [.5] + [.04] * 11, 'setup_seconds': 2, 'finish_seconds': 1,
        'peak_vram_bytes': 1200*MiB, 'peak_ram_bytes': 300*MiB}})
    return result, profile


def test_budget_shrinks_candidate_grid_and_preserves_confirmation():
    result, profile = measured_assessment()
    complete = study_recommendation(result, profile)
    assert complete['status'] == 'ready'
    assert complete['candidate_count'] == 2
    consumed = complete['baseline_s'] + complete['reserve_s'] + sum(x['estimate_s'] for x in complete['candidates'])
    assert consumed + 5 <= 245
    assert complete['reserve_s'] > complete['baseline_s'] * 2
    assert study_recommendation(result, profile, elapsed=125)['status'] == 'budget_insufficient'
    assert result['estimate']['peak_vram_bytes'] == [960*MiB, 1500*MiB]


def test_device_visibility_and_memory_ceiling():
    result, profile = measured_assessment()
    result['options']['vram_mib'] = 1100
    apply_probe(result, result['probe'])
    assert result['recommendation']['status'] == 'insufficient_memory'
    assert study_recommendation(result, profile)['status'] == 'resource_unavailable'
    assert result['recommendation']['available_vram_bytes'] == 1100*MiB


def test_host_capacity_reads_visible_device_and_preserves_gpu_memory_units(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-second')
    monkeypatch.setattr('src.execution_host.shutil.which', lambda _: 'nvidia-smi')
    rows = '0, GPU-first, Test A, 4096, 2048, 1.0\n1, GPU-second, Test B, 8192, 5120, 1.0\n'
    monkeypatch.setattr('src.execution_host.subprocess.run',
                        lambda *a, **k: SimpleNamespace(stdout=rows, stderr='', returncode=0))
    result = probe_host_capacity()
    assert result['gpu_status'] == 'visible'
    assert [(gpu['logical_index'], gpu['free_bytes'], gpu['total_bytes']) for gpu in result['gpus']] == [
        (0, 5120*MiB, 8192*MiB)]


def test_cuda_allocator_limit_uses_a_concrete_runtime_index(monkeypatch):
    calls = []
    cuda = SimpleNamespace(current_device=lambda: 2,
                           get_device_properties=lambda index: SimpleNamespace(total_memory=1024*MiB),
                           set_per_process_memory_fraction=lambda fraction, index: calls.append((fraction, index)))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    monkeypatch.setenv('AUTOREPRO_METHOD_VRAM_BYTES', str(256*MiB))
    runtime = Path(__file__).parents[1] / 'src/experiments/method_telemetry.py'
    runpy.run_path(str(runtime))['apply_cuda_allocator_limit'](SimpleNamespace(index=None))
    assert calls == [(.25, 2)]


def test_resource_only_preset_fetches_no_sources_data_or_environment(tmp_path, monkeypatch):
    from src.audit.audit_logger import AuditLogger

    def forbidden(*args, **kwargs):
        pytest.fail('A static assessment must not fetch data or run a command')

    monkeypatch.setattr('src.resource_assessment.probe_host_capacity', lambda: CPU)
    monkeypatch.setattr('src.repository_reproduction.export_repository', forbidden)
    service = MethodReproduction(tmp_path, AuditLogger(), runner=SimpleNamespace(run=forbidden))
    result = service.run({'experiment_profile': 'siren_camera_quick', 'resource_options': {
        'mode': 'assess', 'probe': True}})
    data = result['data']
    assert result['state'] == 'COMPLETED'
    assert data['resource_assessment']['probe']['status'] == 'skipped'
    assert data['execution']['executed'] is False
    assert not (Path(data['run_dir']) / 'repo').exists()


@pytest.mark.parametrize(('failure', 'expected'), [
    ({'exit_code': 1, 'stderr': 'CUDA out of memory'}, 'oom'),
    ({'exit_code': 124, 'timed_out': True}, 'timed_out'),
    ({'exit_code': 1, 'process_cleanup_confirmed': False}, 'cleanup_unconfirmed'),
    ({'exit_code': 130}, 'cancelled'),
])
def test_probe_failure_is_isolated_and_never_reports_completed(tmp_path, monkeypatch, failure, expected):
    from src.method_adapters import read_json
    from src.method_resource_probe import method_probe

    monkeypatch.setattr('src.repository_reproduction.export_repository', lambda *a, **k: None)
    adapter = SimpleNamespace(prepare_dataset=lambda *a, **k: None, materialize=lambda *a, **k: None,
                              steps=lambda *a, **k: [{'kind': 'train', 'env': {}, 'id': 'train'}])
    monkeypatch.setattr('src.method_resource_probe.get_adapter', lambda _: adapter)
    execution = {'success': False, 'final': failure}
    service = SimpleNamespace(root=tmp_path, runner=SimpleNamespace(run=lambda *a, **k: execution))
    result, profile = measured_assessment()
    before = deepcopy(result['estimate'])
    parent = tmp_path / 'probe'
    if expected == 'cancelled':
        with pytest.raises(KeyboardInterrupt):
            method_probe(service, profile, parent, {}, result, None)
    else:
        observation = method_probe(service, profile, parent, {}, result, None)
        apply_probe(result, observation)
    assert result['estimate'] == before
    assert read_json(parent / 'probe.json')['status'] == expected
    assert result['probe']['status'] == expected
