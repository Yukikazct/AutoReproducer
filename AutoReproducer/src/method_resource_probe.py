"""Run bounded, measured prefixes of the two fixed method protocols."""
from copy import deepcopy
import math
import time

from src.method_adapters import read_json, write_json
from src.repository_adapters import get_adapter


def study_profile(profile):
    profile = deepcopy(profile)
    profile['parameters']['protocol'] = ('pixel_holdout' if profile['adapter_id'] == 'siren'
                                         else 'initial_condition_holdout')
    return profile


def _execution_receipt(execution):
    final = execution.get('final') or {}
    return {'execution_id': execution.get('execution_id') or final.get('execution_id'), 'exit_code': final.get('exit_code'),
            'process_cleanup_confirmed': (execution.get('process_cleanup_confirmed') is not False
                and not execution.get('cleanup_unconfirmed') and final.get('process_cleanup_confirmed') is not False
                and not final.get('cleanup_unconfirmed'))}


def method_probe(service, profile, parent, env, assessment, emit, *, deadline=None, study=False):
    from src.repository_reproduction import export_repository, spec_digest

    started = time.monotonic()
    maximum = started + 120
    cutoff = min(maximum, deadline) if deadline is not None else maximum
    requested_steps = 12 if profile['adapter_id'] == 'siren' else 30
    short = deepcopy(profile)
    short['parameters']['steps'] = min(requested_steps, short['parameters']['steps'])
    short['resource_probe'] = True
    probe_sha = spec_digest(short)
    parent.mkdir(parents=True, exist_ok=False)
    workspace = parent / 'repo'
    record = {'status': 'pending', 'spec_sha256': probe_sha, 'source_spec_sha256': spec_digest(profile),
              'steps_requested': short['parameters']['steps'], 'deadline_seconds': round(cutoff-started, 3)}
    try:
        if cutoff - started <= 5:
            record.update(status='budget_insufficient', reason='剩余时间不足以启动有界探针。')
            return record
        adapter = get_adapter(short)
        export_repository(service.root, short, workspace, offline=True)
        adapter.prepare_dataset(service.root, short, workspace, offline=True)
        adapter.materialize(workspace, short, probe_sha)
        steps = adapter.steps(short, split='validation' if study else None)
        selected = steps if study else [step for step in steps if step['kind'] != 'eval']
        limit = assessment['recommendation'].get('available_vram_bytes')
        if short['parameters']['device'] == 'cuda' and type(limit) is int and limit > 0:
            next(step for step in selected if step['kind'] == 'train')['env']['AUTOREPRO_METHOD_VRAM_BYTES'] = str(limit)
        runtime = {**env, 'offline': True, 'auto_prepare': False, 'require_prepared': True,
                   'cache_lock_timeout_s': min(15, max(1, cutoff - time.monotonic())), 'deadline_monotonic': cutoff}
        execution = service.runner.run(workspace, selected, runtime, on_event=emit)
        record['execution'] = receipt = _execution_receipt(execution)
        if not receipt['process_cleanup_confirmed']:
            record.update(status='cleanup_unconfirmed', reason='探针进程清理未确认。')
        elif execution.get('cancelled') or receipt['exit_code'] == 130:
            raise KeyboardInterrupt('资源探针已取消')
        elif receipt['exit_code'] == 124 or (execution.get('final') or {}).get('timed_out'):
            record.update(status='timed_out', reason='探针已到达时间预算。')
        elif execution.get('success') is not True:
            final = execution.get('final') or {}
            output = (final.get('stdout', '') + '\n' + final.get('stderr', '')).casefold()
            record.update(status='oom' if 'out of memory' in output or 'outofmemoryerror' in output else 'unavailable',
                          reason='短训练未完成，可查看独立探针的执行日志。')
        else:
            measurement = read_json(workspace / 'artifacts/resource_measurements.json')
            updates = measurement.get('update_seconds', [])
            if (measurement.get('spec_sha256') != probe_sha or measurement.get('probe') is not True
                    or measurement.get('steps') != short['parameters']['steps']
                    or len(updates) != short['parameters']['steps']
                    or any(type(value) not in (float, int) or not math.isfinite(value) or value <= 0 for value in updates)):
                record.update(status='unobserved', reason='缺少与冻结探针绑定的真实更新步观测。')
            else:
                evaluation = next((step for step in execution.get('steps', []) if step['id'] == 'evaluate'), {})
                record.update(status='completed', measurement=measurement, evaluation_s=evaluation.get('elapsed_s'))
    except (KeyboardInterrupt, SystemExit) as exc:
        execution = getattr(exc, 'execution', None)
        if isinstance(execution, dict):
            record['execution'] = _execution_receipt(execution)
        record.update(status=('cleanup_unconfirmed' if getattr(exc, 'process_cleanup_confirmed', True) is False
                              or record.get('execution', {}).get('process_cleanup_confirmed') is False
                              else 'cancelled'), reason='资源探针已中断。')
        raise
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        record.update(status=('cleanup_unconfirmed' if getattr(exc, 'process_cleanup_confirmed', True) is False
                              else 'unavailable'), reason='短训练工作区或观测文件无法准备。')
    finally:
        record['elapsed_s'] = time.monotonic() - started
        assessment['probe'] = record
        write_json(parent / 'probe.json', record)
    return record
