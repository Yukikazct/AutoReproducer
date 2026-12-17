"""Exercise resource probing through ordinary PDF requests and real author processes."""
from pathlib import Path

import pytest

from src.discovered_repository_runtime import CAPTURE_DIR
from src.artifact_io import digest, read_json, write_json
from test_discovered_repository_service import cpu_dependency_cache, setup_service, use_preinstalled_cache


@pytest.mark.parametrize(('estimate', 'expected'), [
    ({'steps_per_run': 4, 'repeat_count': 3}, 4),
    ({'max_steps_per_run': 6}, 6),
    ({'steps_per_run': 40}, 8),
    ({}, 8),
])
def test_probe_requests_at_most_one_known_run_when_it_has_enough_updates(tmp_path, monkeypatch, estimate, expected):
    from src.repository_resource_probe import repository_probe

    def simulate(*args):
        args[-1].update(status='unobserved')

    monkeypatch.setattr('src.repository_resource_probe._measure_prefix', simulate)
    assessment = {'spec_sha256': 'frozen', 'options': {'budget_seconds': 30}, 'estimate': estimate}
    record = repository_probe(None, tmp_path, tmp_path / 'probe', {'steps': [{'id': 'train'}]},
                              {}, {}, {}, assessment, None)
    assert record['steps_requested'] == expected


@pytest.mark.parametrize('mode', ['assess', 'run'])
def test_pdf_probe_runs_isolated_optimizer_prefix(tmp_path, monkeypatch, cpu_dependency_cache, mode):
    fixture, service, request, llm = setup_service(tmp_path, monkeypatch)
    # Each invocation appends to a local file. A reused checkout would retain
    # the first eight entries and change the baseline's observable output.
    script = fixture['workspace'] / 'train.py'
    source = script.read_text(encoding='utf-8').replace(
        '    optimizer.step()',
        "    with open('epochs.txt', 'a', encoding='utf-8') as trace:\n"
        "        print(epoch, file=trace)\n"
        '    optimizer.step()',
    )
    script.write_bytes(source.encode('utf-8'))
    fixture['snapshot']['files']['train.py'] = digest(script)
    next(c for c in llm.proposal['citations'] if c['id'] == 'script')['quote'] = source
    use_preinstalled_cache(monkeypatch, service, cpu_dependency_cache)

    result = service.run({**request, 'resource_options': {'mode': mode, 'probe': True}})
    assert result['state'] == 'COMPLETED', result['error']
    data = result['data']
    run_dir = Path(data['run_dir'])
    baseline = run_dir / 'repo'
    probe_dir = run_dir / 'resource_probe'
    probe_repo = probe_dir / 'repo'
    observation = read_json(probe_dir / 'probe.json')
    measurement = read_json(probe_repo / CAPTURE_DIR / 'resource_measurements.json')
    assessment = read_json(run_dir / 'resource_assessment.json')
    assert assessment == data['resource_assessment']
    assert observation['status'] == 'completed'
    assert observation['execution']['process_cleanup_confirmed'] is True
    assert observation['execution']['exit_code'] == 0
    spec = data['spec_sha256']
    assert assessment['spec_sha256'] == observation['source_spec_sha256'] == measurement['spec_sha256'] == spec
    assert measurement == observation['measurement'] == assessment['probe']['measurement']
    assert measurement['probe'] is True and measurement['device'] == 'cpu'
    assert measurement['steps'] == len(measurement['update_seconds']) == 8
    assert all(seconds > 0 for seconds in measurement['update_seconds'])
    assert measurement['peak_ram_bytes'] > 0 and measurement['peak_vram_bytes'] is None
    assert (probe_repo / 'epochs.txt').read_text(encoding='utf-8').splitlines() == list(map(str, range(8)))
    assert not (probe_repo / CAPTURE_DIR / 'author_train.json').exists()
    assert not (baseline / CAPTURE_DIR / 'resource_measurements.json').exists()
    for name, sha in fixture['snapshot']['files'].items():
        assert digest(fixture['workspace'] / name) == digest(baseline / name) == digest(probe_repo / name) == sha

    throughput = assessment['probe']['update_throughput']
    assert throughput['observed_updates'] == 7
    assert throughput['average_updates_per_second'] == pytest.approx(7 / sum(measurement['update_seconds'][1:]))
    # This fixture's author plan supplies epochs without an update count per epoch.
    estimate = assessment['estimate']
    assert estimate['steps_per_run'] is estimate['per_run_seconds'] is estimate['total_seconds'] is None
    report = (run_dir / 'report.md').read_text(encoding='utf-8')
    assert report == data['report']
    assert f"短探针实测训练进程内存峰值 {measurement['peak_ram_bytes'] / 1024**2:.2f} MiB" in report
    assert f"{throughput['average_updates_per_second']:.3g} 步/秒" in report

    author_receipt = baseline / CAPTURE_DIR / 'author_train.json'
    assert data['validation']['is_reproduced'] is None
    if mode == 'assess':
        assert assessment['method'] == 'measured_prefix'
        assert estimate['peak_ram_bytes'] is None
        assert 'actual' not in assessment
        assert not (run_dir / 'resource_measurement.json').exists()
        assert data['execution']['executed'] is False and data['repository_executed'] is False
        assert data['validation']['status'] == 'prepared'
        assert not author_receipt.exists()
        assert not (baseline / 'epochs.txt').exists()
    else:
        assert data['repository_executed'] is True
        assert data['validation']['status'] == 'author_code_completed'
        training = data['execution']['steps'][0]
        assert training['id'] == 'train' and training['executed'] and training['exit_code'] == 0
        assert training['execution_id'] and observation['execution']['execution_id']
        assert training['execution_id'] != observation['execution']['execution_id']
        assert assessment['method'] == 'measured_run'
        assert read_json(run_dir / 'resource_measurement.json') == assessment
        actual = assessment['actual']
        assert actual['step_ids'] == [training['id']]
        assert actual['elapsed_s'] == training['elapsed_s'] > 0
        assert actual['measurement'] == training.get('measurement')
        assert actual['measurement'] != measurement
        # A platform without process counters must not reuse the probe's memory peaks.
        for field in ('peak_ram_bytes', 'peak_vram_bytes'):
            peak = (training.get('measurement') or {}).get(field)
            assert actual[field] == peak
            assert estimate[field] == ([peak, peak] if peak else None)
        assert f"本次完整运行实测耗时 {training['elapsed_s']:.2f} 秒" in report
        receipt = read_json(author_receipt)
        assert receipt['spec_sha256'] == data['spec_sha256']
        assert receipt['optimizer_steps'] == 40 and receipt['natural_return'] is True
        assert (baseline / 'epochs.txt').read_text(encoding='utf-8').splitlines() == list(map(str, range(40)))


@pytest.mark.parametrize('outcome,expected,reason', [
    ('timeout', 'timed_out', '15 秒预算内未完成'),
    ('oom', 'oom', '内存不足'),
    ('missing_measurement', 'unobserved', '缺少至少三次'),
    ('error', 'unavailable', '退出码 1'),
    ('cancel', 'cancelled', '短程探针已中断'),
    ('cleanup', 'cleanup_unconfirmed', '清理未确认'),
    ('raised_cleanup', 'cleanup_unconfirmed', '清理未确认'),
    ('cancel_during_cleanup', 'cleanup_unconfirmed', '清理未确认'),
])
def test_probe_failures_reach_receipts_and_report(tmp_path, monkeypatch, outcome, expected, reason):
    from src.agents import code_executor

    _, service, request, _ = setup_service(tmp_path, monkeypatch)
    # A simulated unresolved process produces a persistent gate for its own
    # dependency root, just like a real one. Keep that gate local to this case.
    monkeypatch.setattr(code_executor, 'DEPS_CACHE_ROOT', tmp_path / 'deps')
    calls = []
    events = []

    def finish_step(workspace, steps, environment, **kwargs):
        identifier = steps[0]['id']
        calls.append(identifier)
        if identifier == 'native_preflight':
            write_json(workspace / CAPTURE_DIR / 'preflight.json', {'native_probe_pass': True, 'device': 'cpu'})
            return {'success': True}
        assert identifier == 'resource_probe'
        final = {'id': identifier, 'execution_id': 'probe-1', 'executed': True,
                 'exit_code': 0, 'success': True, 'stdout': '', 'stderr': ''}
        result = {'success': True, 'executed': True, 'steps': [final], 'final': final}
        if outcome == 'raised_cleanup':
            error = RuntimeError('injected cleanup failure')
            error.execution = result
            error.cleanup_receipt = {'status': 'unconfirmed'}
            raise error
        if outcome in ('cancel', 'cancel_during_cleanup'):
            final.update(exit_code=130, cancelled=True, success=False)
            if outcome == 'cancel_during_cleanup':
                final['cleanup_receipt'] = {'process_cleanup_confirmed': False}
            error = KeyboardInterrupt('injected native interruption')
            error.execution = result
            raise error
        if outcome == 'cleanup':
            result['steps'] = [{**final, 'cleanup_receipt': {'process_cleanup_confirmed': False}}]
        elif outcome != 'missing_measurement':
            result['success'] = False
            final.update(success=False, exit_code=124 if outcome == 'timeout' else 1,
                         stderr='CUDA out of memory' if outcome == 'oom' else '')
        return result

    monkeypatch.setattr(service.runner, 'run', finish_step)
    mode = 'run' if expected in ('cancelled', 'cleanup_unconfirmed') else 'assess'
    request['resource_options'] = {'mode': mode, 'probe': True, 'budget_seconds': 15}
    if outcome in ('cancel', 'cancel_during_cleanup'):
        with pytest.raises(KeyboardInterrupt, match='injected native interruption'):
            service.run(request, on_event=events.append)
        run_dir, = (service.root / 'runs').glob('repository_*')
        result = read_json(run_dir / 'result.json')
    else:
        result = service.run(request, on_event=events.append)
        run_dir = Path(result['data']['run_dir'])

    assert calls == ['native_preflight', 'resource_probe']
    data = result['data']
    assessment = read_json(run_dir / 'resource_assessment.json')
    record = read_json(run_dir / 'resource_probe/probe.json')
    assert data['resource_assessment'] == assessment
    assert assessment['probe'] == record
    assert record['status'] == expected
    assert record['execution']['process_cleanup_confirmed'] == (expected != 'cleanup_unconfirmed')
    assert reason in record['reason'] and reason in data['report']
    assert data['report'] == (run_dir / 'report.md').read_text(encoding='utf-8')
    assert data['execution']['executed'] is False and not data['repository_executed']
    assert assessment['method'] == 'static'
    phases = [event['status'] for event in events if event.get('phase_id') == 'assess_resources']
    if mode == 'run':
        assert result['state'] == 'ERROR'
        assert phases[-1] == ('error' if outcome in ('cleanup', 'raised_cleanup') else 'interrupted')
        assert data['resource_probe_execution']['final']['execution_id'] == 'probe-1'
        if expected == 'cleanup_unconfirmed':
            assert data['environment_cleanup']['process_cleanup_confirmed'] is False
    else:
        assert result['state'] == 'COMPLETED'
        assert phases[-1] == 'skipped' and reason in data['validation']['reason']


@pytest.mark.parametrize('capacity', [
    {'gpu_status': 'none', 'gpus': [], 'logical_cpus': 4},
    {'gpu_status': 'visible', 'gpus': [{'name': 'Busy', 'free_bytes': 0, 'total_bytes': 4096 * 1024**2}]},
])
def test_unavailable_cuda_probe_finishes_static_assessment_without_preparing_dependencies(tmp_path, monkeypatch, capacity):
    _, service, request, llm = setup_service(tmp_path, monkeypatch)
    llm.proposal['capture']['device'] = 'cuda'
    monkeypatch.setattr('src.resource_assessment.probe_host_capacity', lambda: capacity)

    def forbidden(*args, **kwargs):
        pytest.fail('Cannot launch an unavailable CUDA probe')

    monkeypatch.setattr(service.runner, 'run', forbidden)
    result = service.run({**request, 'resource_options': {'mode': 'assess', 'probe': True}})
    assert result['state'] == 'COMPLETED', result['error']
    data = result['data']
    assessment = data['resource_assessment']
    assert assessment['device'] == 'cuda' and assessment['probe']['status'] == 'skipped'
    assert assessment['recommendation']['status'] == 'unavailable'
    assert assessment['probe']['reason'] in data['report']
    assert data['execution']['executed'] is False
    assert not (Path(data['run_dir']) / 'dataset.json').exists()


def test_failed_preparation_marks_requested_probe_unstarted(tmp_path, monkeypatch):
    _, service, request, _ = setup_service(tmp_path, monkeypatch)
    calls = []

    def fail_preflight(workspace, steps, environment, **kwargs):
        calls.append(steps[0]['id'])
        return {'success': False, 'reason': 'Simulated native environment failure'}

    monkeypatch.setattr(service.runner, 'run', fail_preflight)
    result = service.run({**request, 'resource_options': {'mode': 'assess', 'probe': True}})
    assert result['state'] == 'ERROR'
    data = result['data']
    directory = Path(data['run_dir'])
    assessment = read_json(directory / 'resource_assessment.json')
    assert calls == ['native_preflight']
    assert assessment == data['resource_assessment']
    assert assessment['probe']['status'] == 'skipped' and assessment['method'] == 'static'
    assert assessment['probe']['reason'] in data['report']
    assert not (directory / 'resource_probe').exists()
