from copy import deepcopy
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from src.method_profiles import method_profile
from src.method_reproduction import MethodReproduction
from src.assessment_report import assessment_lines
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


def test_probe_reports_workload_throughput_without_extrapolating_unknown_run_length():
    measured, _ = measured_assessment()
    plan = {'steps': [{'id': 'train', 'kind': 'train',
                       'argv': ['python', 'entry.py', '--batch-size', '4', '--train-size', '40']}],
            'capture': {'device': 'cuda'}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet={}, capacity=CUDA)
    observation = {key: deepcopy(value) for key, value in measured['probe'].items() if key != 'update_throughput'}
    observation['measurement']['update_seconds'] = [.005, .125, .375]
    apply_probe(result, observation)
    assert 'update_throughput' not in observation
    assert result['estimate']['per_run_seconds'] is None
    assert result['estimate']['steps_per_epoch'] == 10 and result['estimate']['per_epoch_seconds'][0] > 0
    assert result['method'] == 'measured_prefix' and '前缀已测量' in result['recommendation']['reason']
    assert result['probe']['update_throughput'] == {
        'observed_updates': 2, 'average_updates_per_second': 4, 'fastest_updates_per_second': 8}
    lines = assessment_lines({'resource_assessment': result})
    assert any('跳过首步后共 2 步，平均 4 步/秒，最快单步折合 8 步/秒' in line for line in lines)


def test_multiple_gpus_use_the_fixed_method_device_only():
    host = deepcopy(CUDA)
    host['gpus'][0]['uuid'] = 'GPU-first'
    host['gpus'].append({'uuid': 'GPU-second', 'free_bytes': 20 * MiB})
    host['default_gpu_uuid'] = 'GPU-first'
    options = normalize_resource_request({})
    result = assess_resources(options, spec_sha256='siren', profile=method_profile('siren_camera_quick'),
                              capacity=host)
    assert result['recommendation']['available_vram_bytes'] == 4096 * MiB
    plan = {'steps': [], 'capture': {'device': 'cuda'}}
    generic = assess_resources(options, spec_sha256='author', plan=plan, packet={}, capacity=host)
    assert generic['recommendation']['available_vram_bytes'] is None
    host.pop('default_gpu_uuid')
    unspecified = assess_resources(options, spec_sha256='siren', profile=method_profile('siren_camera_quick'),
                                   capacity=host)
    assert unspecified['recommendation']['available_vram_bytes'] is None


def test_rezero_complete_workload_comes_from_frozen_profile():
    from src.repository_profiles import get_profile

    result = assess_resources(normalize_resource_request({}), spec_sha256='rezero',
                              profile=get_profile('rezero_cifar10_reference'), capacity=CUDA)
    assert result['estimate']['steps_per_epoch'] == 98
    assert result['estimate']['steps_per_run'] == 4410
    assert result['estimate']['repeat_count'] == 1
    assert result['workload']['training_samples']['source']['field'] == 'dataset.train_samples'


@pytest.mark.parametrize('completion', ['fixed_steps', 'author_epoch_counter'])
def test_frozen_native_series_distinguishes_exact_steps_from_stopping_limit(completion):
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', '--steps', '100']}],
            'capture': {'kind': 'torch_classification_series', 'device': 'cpu', 'expected_runs': 10,
                        'expected_optimizer_steps': 200, 'completion': {'kind': completion}, 'citations': ['code']}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet={}, capacity=CPU)
    estimate = result['estimate']
    assert estimate['repeat_count'] == 10
    assert estimate['steps_per_run'] == (200 if completion == 'fixed_steps' else None)
    assert estimate['max_steps_per_run'] == (None if completion == 'fixed_steps' else 200)
    fact = result['workload']['steps' if completion == 'fixed_steps' else 'max_steps']
    assert fact['source']['citations'] == ['code']


def test_host_capacity_reads_visible_device_and_preserves_gpu_memory_units(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-second')
    monkeypatch.setattr('src.execution_host.shutil.which', lambda _: 'nvidia-smi')
    rows = ('0, GPU-first, Test A, 4096, 2048, 1.0, 8.6, 1830\n'
            '1, GPU-second, Test B, 8192, 5120, 1.0, 8.9, 2200\n')
    monkeypatch.setattr('src.execution_host.subprocess.run',
                        lambda *a, **k: SimpleNamespace(stdout=rows, stderr='', returncode=0))
    result = probe_host_capacity()
    assert result['gpu_status'] == 'visible'
    assert result['default_gpu_uuid'] == 'GPU-second'
    assert [(gpu['logical_index'], gpu['free_bytes'], gpu['total_bytes']) for gpu in result['gpus']] == [
        (0, 5120*MiB, 8192*MiB)]
    assert result['gpus'][0]['cuda_compute_capability'] == '8.9'
    assert result['gpus'][0]['max_sm_clock_mhz'] == 2200
    assessment = assess_resources(normalize_resource_request({}), spec_sha256='siren',
                                  profile=method_profile('siren_camera_quick'), capacity=result)
    lines = assessment_lines({'resource_assessment': assessment})
    assert any('CUDA 计算能力版本 8.9，驱动报告的 SM 最高时钟 2200 MHz' in line for line in lines)


@pytest.mark.parametrize('reject_query', [True, False])
def test_driver_without_compute_limits_still_reports_memory(monkeypatch, reject_query):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr('src.execution_host.shutil.which', lambda _: 'nvidia-smi')
    calls = []
    def query(argv, **kwargs):
        fields = argv[1]
        calls.append(fields)
        limits = 'compute_cap' in fields
        if limits and reject_query:
            return SimpleNamespace(stdout='', stderr='Field is not a valid field', returncode=1)
        row = '0, GPU-first, Test A, 4096, 2048, 1.0' + (', [N/A], [N/A]' if limits else '')
        return SimpleNamespace(stdout=row, stderr='', returncode=0)

    monkeypatch.setattr('src.execution_host.subprocess.run', query)
    host = probe_host_capacity()
    assert len(calls) == (2 if reject_query else 1)
    assert host['gpu_status'] == 'visible'
    gpu, = host['gpus']
    assert gpu['free_bytes'] == 2048 * MiB
    assert 'cuda_compute_capability' not in gpu and 'max_sm_clock_mhz' not in gpu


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


def test_probe_measures_updates_shorter_than_a_windows_scheduler_tick(tmp_path, monkeypatch):
    import json

    runtime = Path(__file__).parents[1] / 'src/experiments/method_telemetry.py'
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(device=lambda _: SimpleNamespace(type='cpu')))
    measure = runpy.run_path(str(runtime))['Measurements']
    readings = iter([1., 1.001, 1.002, 1.003, 1.004])
    monkeypatch.setitem(measure.__init__.__globals__, 'time', SimpleNamespace(
        monotonic=lambda: 1., perf_counter=lambda: next(readings)))
    measurements = measure('cpu')
    measurements.start()
    measurements.step()
    measurements.step()
    measurements.save(tmp_path, 'frozen', probe=True)
    record = json.loads((tmp_path / 'resource_measurements.json').read_text(encoding='utf-8'))
    assert record['update_seconds'] == pytest.approx([.001, .001])
    assert record['setup_seconds'] == pytest.approx(.001)
    assert record['finish_seconds'] == pytest.approx(.001)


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
