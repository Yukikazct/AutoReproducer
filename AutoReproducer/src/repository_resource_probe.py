"""Run the first optimizer updates of a frozen author command in a separate checkout."""
import math
from pathlib import Path
import shutil
import time

from src.author_execution_plan import materialize_author_execution
from src.discovered_repository_runtime import CAPTURE_DIR
from src.execution_safety import cleanup_is_unconfirmed
from src.artifact_io import digest, read_json, write_json
from src.safety.paths import workspace_path


def _execution_receipt(execution):
    final = execution.get('final') or {}
    return {'execution_id': execution.get('execution_id') or final.get('execution_id'), 'exit_code': final.get('exit_code'),
            'process_cleanup_confirmed': (execution.get('process_cleanup_confirmed') is not False
                and not execution.get('cleanup_unconfirmed') and final.get('process_cleanup_confirmed') is not False
                and not final.get('cleanup_unconfirmed'))}


def supports_repository_probe(plan):
    steps = plan.get('steps') or []
    return (len(steps) == 1 and steps[0].get('kind') == 'train'
            and (steps[0].get('entrypoint') or {}).get('kind') in {'script', 'module'})


def _copy_probe_inputs(source, target, snapshot, dataset):
    files = dict(snapshot['files'])
    for record in dataset.get('sources', []):
        extras = dict(record.get('extracted_files', {}))
        if record.get('kind') == 'author_loader':
            extras.update(record['files'])
        if record.get('kind') == 'https':
            extras[record['target']] = record
        for name, item in extras.items():
            if name in files and files[name] != item['sha256']:
                raise ValueError('Probe data conflicts with the frozen repository: ' + name)
            files[name] = item['sha256']
    for name, expected in files.items():
        original = workspace_path(source, name, 'resource probe input', must_exist=True, forbid_git=True)
        copied = workspace_path(target, name, 'resource probe copy', forbid_git=True)
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, copied)
        if digest(copied) != expected:
            raise ValueError('Resource probe input differs from its frozen digest: ' + name)
    return files


def repository_probe(runner, workspace, directory, plan, snapshot, dataset, environment, assessment, emit):
    """Prepare from frozen bytes and use the runner's process ownership and deadline."""
    spec = assessment['spec_sha256']
    directory.mkdir(exist_ok=False)
    timeout = min(120, assessment['options']['budget_seconds'])
    # Avoid timing the next repetition's setup as an update of the first run.
    estimate = assessment.get('estimate', {})
    single_run = estimate.get('steps_per_run') or estimate.get('max_steps_per_run')
    requested = min(8, single_run) if single_run and single_run >= 3 else 8
    observation = {'status': 'running', 'source_spec_sha256': spec, 'step': plan['steps'][0]['id'],
                   'steps_requested': requested, 'deadline_seconds': timeout}
    assessment['probe'] = observation
    try:
        _measure_prefix(runner, workspace, directory, plan, snapshot, dataset, environment, assessment, emit, observation)
    except BaseException as exc:
        execution = getattr(exc, 'execution', None)
        if execution is not None:
            observation['execution'] = _execution_receipt(execution)
        cleanup = getattr(exc, 'cleanup_receipt', None)
        if getattr(exc, 'process_cleanup_confirmed', True) is False or cleanup_is_unconfirmed(
                {'execution': execution, 'cleanup_receipt': cleanup}):
            exc.process_cleanup_confirmed = False
            exc.cleanup_receipt = cleanup or (execution or {}).get('cleanup_receipt') or {}
            exc.cleanup_receipt.update(status='error', process_cleanup_confirmed=False)
            if 'execution' in observation:
                observation['execution']['process_cleanup_confirmed'] = False
            observation.update(status='cleanup_unconfirmed', reason='探针进程清理未确认，已停止后续执行。')
        elif isinstance(exc, (KeyboardInterrupt, SystemExit)):
            observation.update(status='cancelled', reason='短程探针已中断。')
        else:
            observation.update(status='unavailable', reason='短程探针准备或执行失败：' + (str(exc) or type(exc).__name__))
        try:
            write_json(directory / 'probe.json', observation)
        except OSError as error:
            exc.add_note('探针回执写入失败：' + str(error))
        raise
    write_json(directory / 'probe.json', observation)
    return observation


def _measure_prefix(runner, workspace, directory, plan, snapshot, dataset, environment, assessment, emit, observation):
    spec = observation['source_spec_sha256']
    target = directory / 'repo'
    target.mkdir()
    _copy_probe_inputs(workspace, target, snapshot, dataset)
    observer = materialize_author_execution(target, plan, spec, snapshot)
    runtime = target / CAPTURE_DIR
    for name in ('probe_author_updates.py', 'method_telemetry.py'):
        shutil.copyfile(Path(__file__).parent / 'experiments' / name, runtime / name)
    step = observer['steps'][0]
    limit = observation['steps_requested']
    write_json(runtime / 'probe_config.json', {'step': step['id'], 'steps': limit,
               'spec_sha256': spec, 'device': assessment['device']})
    timeout = observation['deadline_seconds']
    cap = assessment['recommendation'].get('available_vram_bytes')
    if assessment['device'] == 'cuda' and cap is not None:
        if cap <= 0:
            observation.update(status='unavailable', reason='未检测到可用于本次 CUDA 探针的显存。')
            return
        step['env']['AUTOREPRO_METHOD_VRAM_BYTES'] = str(cap)
    step.update(id='resource_probe', argv=['python', '-u', f'{CAPTURE_DIR}/probe_author_updates.py'],
                timeout_s=timeout, artifacts=[f'{CAPTURE_DIR}/resource_measurements.json'])
    started = time.monotonic()
    try:
        result = runner.run(target, [step], {**environment, 'auto_prepare': False, 'require_prepared': True,
                            'deadline_monotonic': started + timeout}, on_event=emit)
    finally:
        observation['elapsed_s'] = time.monotonic() - started
    receipt = _execution_receipt(result)
    observation['execution'] = receipt
    if result.get('cancelled') or receipt['exit_code'] == 130:
        interrupted = KeyboardInterrupt('短程探针已中断。')
        interrupted.execution = result
        raise interrupted
    if cleanup_is_unconfirmed(result):
        failure = RuntimeError('探针进程清理未确认，停止后续执行。')
        failure.execution = result
        raise failure
    if result.get('success') is not True:
        final = result.get('final') or {}
        output = (str(final.get('stderr', '')) + str(final.get('stdout', ''))).lower()
        if receipt['exit_code'] == 124 or final.get('timed_out'):
            observation.update(status='timed_out', reason=f'短程探针在 {timeout} 秒预算内未完成。')
        elif 'out of memory' in output or 'outofmemoryerror' in output:
            observation.update(status='oom', reason='短程探针因内存不足而退出。')
        else:
            observation.update(status='unavailable', reason=f"短程探针执行失败，退出码 {receipt['exit_code']}。")
    else:
        try:
            measurement = read_json(runtime / 'resource_measurements.json')
        except (OSError, ValueError):
            measurement = None
        updates = measurement.get('update_seconds') if isinstance(measurement, dict) else None
        if (not isinstance(updates, list) or measurement.get('spec_sha256') != spec or measurement.get('probe') is not True
                or measurement.get('device') != assessment['device']
                or not 3 <= len(updates) <= limit or measurement.get('steps') != len(updates)
                or any(type(measurement.get(key)) not in (int, float) or not math.isfinite(measurement[key])
                       or measurement[key] < 0 for key in ('setup_seconds', 'finish_seconds'))
                or any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in updates)):
            observation.update(status='unobserved', reason='缺少至少三次与冻结命令和设备一致的优化器更新。')
        else:
            observation.update(status='completed', measurement=measurement)
