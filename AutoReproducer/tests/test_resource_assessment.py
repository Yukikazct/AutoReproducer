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


@pytest.mark.parametrize(('argv', 'expected_cap', 'repeats'), [
    (['--max-steps', '20', '--runs=3'], 20, 3),
    (['--batch-size=4', '--train-size=40', '--max_epochs=5'], 50, None),
    (['--batch-size=4', '--train-size=40', '--max_epochs=5', '--max-steps=18'], 18, None),
    (['--steps=4', '--max-steps=100'], 4, None),
    (['--epochs=4', '--batch-size=4', '--train-size=40', '--max-steps=100'], 40, None),
])
def test_frozen_limits_calibrate_only_the_run_to_limit_scenario(argv, expected_cap, repeats):
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', *argv]}],
            'capture': {'device': 'cpu'}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet={}, capacity=CPU)
    estimate = result['estimate']
    assert estimate['max_steps_per_run'] == expected_cap and estimate.get('at_step_limit') is None
    assert estimate['steps_per_run'] is None
    apply_probe(result, {'status': 'completed', 'elapsed_s': 6, 'measurement': {
        'update_seconds': [2, 1, 1], 'setup_seconds': 1, 'finish_seconds': .5, 'peak_ram_bytes': 80 * MiB}})
    scenario = estimate['at_step_limit']
    assert scenario['steps_per_run'] == expected_cap
    # Two seconds outside the updates, plus one second of first-update overhead.
    assert scenario['per_run_seconds'] == [3 + .75 * expected_cap, 4.5 + 1.5 * expected_cap]
    assert scenario['total_seconds'] == ([value * repeats for value in scenario['per_run_seconds']] if repeats else None)
    assert estimate['per_run_seconds'] is estimate['total_seconds'] is None
    assert result['method'] == 'measured_prefix' and result['recommendation']['status'] == 'unknown'
    assert result['recommendation']['probe_capacity'] == {'ram_bytes': 100 * MiB, 'vram_bytes': None, 'headroom_fraction': .25}


@pytest.mark.parametrize(('declaration', 'argv', 'expected'), [
    ("p.add_argument('-s', '--steps', '--max-steps', default=100)", ['-s', '4'], {'steps': 4}),
    ("p.add_argument('--steps', '--max-steps', default=100)", ['--max-steps=4'], {'steps': 4}),
    ("p.add_argument('--max-epochs', '--epochs', default=100)", ['--epochs=4'], {'max_epochs': 4}),
    ("p.add_argument('--steps', '--max-steps', dest='max_steps', default=100)", [], {'max_steps': 100}),
    ("p.add_argument('--steps', default=100)\np.set_defaults(steps=8)", [], {}),
    ("p.add_argument('--steps', default=100)\np.set_defaults(steps=8)", ['--steps=4'], {'steps': 4}),
    ("p.add_argument('-b', '--batch-size', type=int, default=8)", ['-b64'], {'batch_size': 64}),
    ("p.add_argument('-b', '--batch-size', type=int, default=8)", ['-bAUTO'], {}),
    ("p.add_argument('-b', '--batch-size', type=int, default=8)\np.add_argument('-b64', action='store_true')",
     ['-b64'], {'batch_size': 8}),
    ("p.add_argument('--epochs', dest='iterations', type=int, default=5)\np.set_defaults(iterations=9)",
     [], {}),
    ("p.add_argument('--epochs', dest='iterations', type=int, default=5)\np.set_defaults(iterations=9)",
     ['--epochs', '12'], {'epochs': 12}),
    ("p.add_argument('--epochs', type=int, default=5)", ['--epo=9'], {'epochs': 9}),
    ("p.add_argument('-e', '--max-epochs', '--epochs', type=int, default=5)", ['--max-e', '9'], {'max_epochs': 9}),
    ("p.add_argument('--epochs', type=int, default=5)\np.add_argument('--epoch-record')\n"
     "p.add_argument('--runs', type=int, default=2)", ['--epo=9'], {'repetitions': 2}),
    ("p = argparse.ArgumentParser(allow_abbrev=False)\np.add_argument('--epochs', type=int, default=5)",
     ['--epo=9'], {}),
    ("p = argparse.ArgumentParser(**options)\np.add_argument('--epochs', type=int, default=5)", ['--epo=9'], {}),
    ("p.add_argument('--steps', default=50)\np.add_argument('--max-steps', default=100)", ['--steps=4'],
     {'steps': 4, 'max_steps': 100}),
    ("p.add_argument('--num-steps', default=100)\nargs, rest = p.parse_known_args()", ['--steps=8'], {}),
    ("p.add_argument('--lr', type=float)\nargs, rest = p.parse_known_args()", ['--steps=8'], {}),
    ("p.add_argument('--num-steps', default=100)\nargs, rest = p.parse_known_args()",
     ['--num-st=8'], {'steps': 8}),
    ("p.add_argument('--num-steps', default=100)\nargs, rest = p.parse_known_args()",
     ['--other=8'], {'steps': 100}),
])
def test_argparse_aliases_share_one_effective_value(declaration, argv, expected):
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', *argv],
                       'entrypoint': {'source_path': 'train.py'}}], 'capture': {'device': 'cpu'}}
    packet = {'repository': {'files': {'train.py': {'text': declaration}}}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet=packet, capacity=CPU)
    assert {key: item['value'] for key, item in result['workload'].items()} == expected
    if expected == {'steps': 4, 'max_steps': 100}:
        assert result['estimate']['max_steps_per_run'] == 4


@pytest.mark.parametrize(('declaration', 'argv', 'change'), [
    ("p.add_argument('--steps', default=100)", [], 'args.steps = load_count()'),
    ("p.add_argument('--max-steps', default=100)", ['--max-steps=50'], 'args.max_steps //= 2'),
    ("p.add_argument('--steps', dest='count', default=100)", ['--steps=50'], 'args.count = config.steps'),
    ("p.add_argument('--runs', dest='count', default=3)", [], 'del args.count'),
])
def test_overwritten_author_options_cannot_supply_time_estimates(declaration, argv, change):
    source = f"{declaration}\np.add_argument('--batch-size', default=16)\nargs = p.parse_args()\n{change}"
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', *argv],
                       'entrypoint': {'source_path': 'train.py'}}],
            'capture': {'kind': 'author_process', 'device': 'cpu'}}
    packet = {'repository': {'files': {'train.py': {'text': source}}}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet=packet, capacity=CPU)
    apply_probe(result, {'status': 'completed', 'elapsed_s': 6, 'measurement': {
        'update_seconds': [2, 1, 1], 'peak_ram_bytes': 80 * MiB}})
    assert set(result['workload']) == {'batch_size'}
    assert result['estimate']['per_run_seconds'] is None and 'at_step_limit' not in result['estimate']
    assert result['recommendation']['status'] == 'unknown'


@pytest.mark.parametrize(('statement', 'expected'), [
    ('args, rest = p.parse_known_args()', {'steps': 8, 'batch_size': 4}),
    ('args, rest = p.parse_known_args()\nargs.steps = 1000', {'batch_size': 4}),
    ('args = p.parse_known_args()[0]\nargs.steps = 1000', {'batch_size': 4}),
    ('args = p.parse_args([])', {}),
    ('sys.argv = ["train.py"]\nargs = p.parse_args()', {}),
    ('import sys as system\nsystem.argv[1:] = []\nargs = p.parse_args()', {}),
    ('sys.argv.pop()\nargs = p.parse_args()', {}),
    ('print(sys.argv[1:])\nargs = p.parse_args()', {'steps': 8, 'batch_size': 4}),
    ('args = p.parse_args()\nargs = argparse.Namespace(steps=1000)', {}),
    ('args = p.parse_args()\nconfig = vars(args)\nconfig.update(steps=1000)', {}),
    ('args = p.parse_args()\nconfig = vars(args)\nprint(config["steps"])', {'steps': 8, 'batch_size': 4}),
    ('args = p.parse_args()\nconfig = args.__dict__\nsettings = config\nsettings["steps"] = 1000',
     {'batch_size': 4}),
    ('args = p.parse_args(args=alternate)', {}),
    ('args, rest = p.parse_known_args(["--steps", "900"])', {}),
    ('args = p.parse_args()\nsetattr(args, "steps", 1000)', {'batch_size': 4}),
    ('args = p.parse_args()\nsetattr(args, name, 1000)', {}),
    ('args = p.parse_args()\nvars(args)["steps"] = 1000', {'batch_size': 4}),
    ('args = p.parse_args()\nargs.__dict__.update(config)', {}),
    ('args = p.parse_args()\noptions = args\noptions.steps = 1000', {'batch_size': 4}),
    ('args = p.parse_args()\nsetattr(unrelated, "steps", 10)', {'steps': 8, 'batch_size': 4}),
])
def test_probe_ignores_replaced_argv_and_namespace_mutations(statement, expected):
    source = "p.add_argument('-s', '--steps', type=int, default=80)\np.add_argument('--batch-size', default=4)\n" + statement
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', '-s8'],
                       'entrypoint': {'source_path': 'train.py'}}],
            'capture': {'kind': 'author_process', 'device': 'cpu'}}
    packet = {'repository': {'files': {'train.py': {'text': source}}}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet=packet, capacity=CPU)
    assert {key: item['value'] for key, item in result['workload'].items()} == expected
    apply_probe(result, {'status': 'completed', 'elapsed_s': 6, 'measurement': {
        'update_seconds': [2, 1, 1], 'peak_ram_bytes': 80 * MiB}})
    if 'steps' not in expected:
        assert result['estimate']['per_run_seconds'] is None
        assert result['recommendation']['status'] == 'unknown'


def test_replacing_a_probe_discards_only_projections_bound_to_its_receipt():
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', '--max-steps=20']}],
            'capture': {'device': 'cpu'}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet={}, capacity=CPU)
    probe = {'status': 'completed', 'elapsed_s': 6, 'measurement': {'update_seconds': [2, 1, 1], 'peak_ram_bytes': 80}}
    apply_probe(result, probe)
    assert result['estimate']['at_step_limit']['steps_per_run'] == 20 and result['recommendation']['probe_capacity']
    apply_probe(result, {'status': 'completed', 'measurement': {'update_seconds': [2, 1, 1]}})
    assert 'at_step_limit' not in result['estimate'] and 'probe_capacity' not in result['recommendation']
    assert result['estimate']['max_steps_per_run'] == 20
    apply_probe(result, probe)
    apply_probe(result, {'status': 'timed_out'})
    assert result['method'] == 'static' and result['probe'] == {'status': 'timed_out'}
    assert 'at_step_limit' not in result['estimate'] and 'probe_capacity' not in result['recommendation']


@pytest.mark.parametrize(('steps', 'observed', 'calibrated'), [
    (2, 8, False), (20, 3, False), (3, 3, True), (20, 8, True),
])
def test_probe_cannot_calibrate_an_inconsistent_run_length(steps, observed, calibrated):
    plan = {'steps': [{'id': 'train', 'kind': 'train',
                       'argv': ['python', 'train.py', f'--steps={steps}', '--runs=1']}],
            'capture': {'device': 'cpu', 'kind': 'author_process'}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet={}, capacity=CPU)
    apply_probe(result, {'status': 'completed', 'steps_requested': 8, 'elapsed_s': observed,
                         'measurement': {'update_seconds': [1] * observed, 'peak_ram_bytes': 80 * MiB}})
    assert result['probe']['update_throughput']['observed_updates'] == observed - 1
    assert result['recommendation']['probe_capacity']['ram_bytes'] == 100 * MiB
    assert (result['method'] == 'calibrated') is calibrated
    assert (result['estimate']['per_run_seconds'] is not None) is calibrated
    assert (result['estimate']['total_seconds'] is not None) is calibrated
    assert (result['recommendation']['status'] == 'likely_runnable') is calibrated
    if not calibrated:
        assert '暂不推算完整耗时' in '\n'.join(assessment_lines({'resource_assessment': result}))


def test_epoch_limit_without_update_cardinality_has_no_time_scenario():
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py'],
                       'entrypoint': {'source_path': 'train.py'}}],
            'capture': {'device': 'cuda', 'kind': 'author_process'}}
    packet = {'repository': {'files': {'train.py': {'text': "p.add_argument('--max-epochs', default=10)"}}}}
    result = assess_resources(normalize_resource_request({}), spec_sha256='plan', plan=plan, packet=packet, capacity=CUDA)
    assert result['workload']['max_epochs']['source']['kind'] == 'declared_default'
    apply_probe(result, {'status': 'completed', 'elapsed_s': 6, 'measurement': {
        'update_seconds': [2, 1, 1], 'peak_vram_bytes': 6000 * MiB, 'peak_ram_bytes': None}})
    estimate = result['estimate']
    assert estimate.get('at_step_limit') is estimate['steps_per_epoch'] is estimate['max_steps_per_run'] is None
    assert estimate['total_seconds'] is estimate['peak_vram_bytes'] is estimate['minimum_vram_bytes'] is None
    assert result['recommendation']['probe_capacity']['vram_bytes'] == 7500 * MiB
    assert result['recommendation']['probe_capacity']['ram_bytes'] is None
    assert result['recommendation']['status'] == 'insufficient_memory'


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
    if expected == 'cancelled':
        assert result['estimate'] == before  # interrupted before applying a new observation
    else:
        static = assess_resources(result['options'], spec_sha256='frozen', profile=profile, capacity=CUDA)
        assert result['method'] == 'static' and result['estimate'] == static['estimate']
        assert 'probe_capacity' not in result['recommendation']
    assert read_json(parent / 'probe.json')['status'] == expected
    assert result['probe']['status'] == expected
