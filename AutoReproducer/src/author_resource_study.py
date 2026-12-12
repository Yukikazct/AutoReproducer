"""Execute a budgeted single-parameter study separately from an ordinary author baseline."""
from copy import deepcopy
import math
from pathlib import Path
import shutil
import time

from src.author_execution_plan import materialize_author_execution, verify_author_execution
from src.author_study_contract import author_study_contract
from src.discovered_repository_runtime import CAPTURE_DIR
from src.execution_safety import cleanup_is_unconfirmed, iter_execution_records
from src.method_adapters import digest, read_json, write_json
from src.method_optimization import check_execution, InsufficientBudget, validate_candidates
from src.method_resource_probe import _execution_receipt
from src.repository_reproduction import spec_digest
from src.repository_resource_probe import _copy_probe_inputs
from src.resource_assessment import budget_candidates


def _check_trial_cleanup(record, execution, error=None):
    if execution is not None:
        record['execution'] = _execution_receipt(execution)
    receipt = getattr(error, 'cleanup_receipt', None)
    evidence = {'execution': execution, 'cleanup_receipt': receipt}
    if getattr(error, 'process_cleanup_confirmed', True) is not False and not cleanup_is_unconfirmed(evidence):
        return
    original = next((item for item, is_receipt in iter_execution_records(evidence)
                     if is_receipt and cleanup_is_unconfirmed({'cleanup_receipt': item})), receipt or {})
    failure = RuntimeError('探索子进程清理未确认')
    failure.execution = execution
    failure.cleanup_receipt = {**original, 'status': 'error', 'process_cleanup_confirmed': False}
    failure.process_cleanup_confirmed = False
    record.setdefault('execution', {})['process_cleanup_confirmed'] = False
    record['cleanup_receipt'] = failure.cleanup_receipt
    raise failure from error


class AuthorClassificationStudy:
    metric, direction = 'accuracy', 1

    def __init__(self, service, plan, workspace, snapshot, dataset, env, parent, contract, deadline, emit, cap):
        self.service, self.plan, self.source, self.snapshot = service, plan, workspace, snapshot
        self.dataset, self.env, self.parent = dataset, env, parent
        self.contract, self.deadline, self.emit, self.cap = contract, deadline, emit, cap
        self.contract_hash = spec_digest(contract)
        self.selection_closed = False
        self.runs, self.split_hash = {}, None
        write_json(parent / 'optimization_spec.json', {'spec': contract, 'sha256': self.contract_hash})

    def remaining(self):
        return self.deadline - time.monotonic()

    def check_contract(self):
        saved = read_json(self.parent / 'optimization_spec.json')
        if (saved != {'spec': self.contract, 'sha256': self.contract_hash} or spec_digest(self.contract) != self.contract_hash
                or spec_digest(self.plan) != self.contract['baseline_spec_sha256']):
            raise ValueError('冻结调优协议或作者基线协议发生变化')

    def train(self, label, *, seed=2021, candidate=None, reserve_s=0):
        started = time.monotonic()
        self.check_contract()
        if self.remaining() <= reserve_s + 5:
            raise InsufficientBudget('剩余预算不足以启动候选并保留确认阶段。')
        directory = self.parent / 'trials' / label
        workspace = directory / 'repo'
        workspace.mkdir(parents=True, exist_ok=False)
        specification = deepcopy(self.plan)
        original = specification['steps'][0]
        if seed not in self.contract['seeds']:
            raise ValueError('种子不属于冻结调优协议')
        base_argv = self.contract.get('trial_base_argv', original['argv'])
        original['argv'] = [*base_argv, '--seed', str(seed)]
        if candidate and (candidate['parameter'] != 'lr' or candidate['value'] not in self.contract['search_space']['lr']):
            raise ValueError('学习率不属于冻结候选集合')
        if candidate or 'lr' in self.contract.get('command_overrides', {}):
            original['argv'] += ['--lr', str(candidate['value'] if candidate else self.contract['original_lr'])]
        tag = spec_digest(specification)
        record = {'label': label, 'seed': seed, 'candidate': candidate, 'spec_sha256': tag,
                  'study_sha256': self.contract_hash, 'argv': original['argv'], 'status': 'running'}
        write_json(directory / 'trial.json', record)
        try:
            inputs = _copy_probe_inputs(self.source, workspace, self.snapshot, self.dataset)
            steps = materialize_author_execution(workspace, specification, tag, self.snapshot)['steps']
            runtime = workspace / CAPTURE_DIR
            for name in self.contract['observer_sha256']:
                path = Path(__file__).parent / 'experiments' / name
                if digest(path) != self.contract['observer_sha256'][name]:
                    raise ValueError('调优观察器已变化')
                shutil.copyfile(path, runtime / name)
            write_json(runtime / 'study_config.json', {'step': original['id'], 'contract': self.contract,
                'study_sha256': self.contract_hash, 'trial_sha256': tag, 'device': self.plan['capture']['device'],
                'seed': seed, 'lr': candidate['value'] if candidate else self.contract['original_lr']})
            step = steps[0]
            step['argv'] = ['python', '-u', f'{CAPTURE_DIR}/author_study_metrics.py']
            step['env'].setdefault('PYTHONHASHSEED', '0')
            if self.cap is not None and self.plan['capture']['device'] == 'cuda':
                step['env']['AUTOREPRO_METHOD_VRAM_BYTES'] = str(self.cap)
            step['timeout_s'] = math.floor(self.remaining() - reserve_s)
            if step['timeout_s'] <= 0:
                raise TimeoutError('调优预算已耗尽')
            try:
                execution = self.service.runner.run(workspace, steps, {**self.env, 'auto_prepare': False,
                    'require_prepared': True, 'exclude_environment_preparation_from_deadline': False,
                    'deadline_monotonic': self.deadline - reserve_s}, on_event=self.emit)
            except BaseException as exc:
                _check_trial_cleanup(record, getattr(exc, 'execution', None), exc)
                raise
            _check_trial_cleanup(record, execution)
            check_execution(execution)
            validation = verify_author_execution(specification, workspace, execution, tag)
            measured = read_json(runtime / 'study_measurement.json')
            if (not validation['training_observed'] or validation['author_execution'][0]['optimizer_steps'] != measured['epochs']
                    or measured['study_sha256'] != self.contract_hash or measured['trial_sha256'] != tag
                    or measured['heldout_sha256'] != digest(runtime / 'heldout_predictions.json')
                    or self.split_hash and self.split_hash != measured['split_sha256']
                    or not 0 <= measured['validation_accuracy'] <= 1):
                raise ValueError('不能核实各试验使用相同数据和互斥划分')
            self.split_hash = measured['split_sha256']
            for path, expected in inputs.items():
                if digest(workspace / path) != expected:
                    raise ValueError('作者源码或输入在探索期间发生变化')
            record.update(status='completed', metrics={'accuracy': measured['validation_accuracy']},
                          measurement=measured, author_status=validation['status'])
            if self.remaining() < 0:
                raise TimeoutError('探索总预算已耗尽')
        except (KeyboardInterrupt, SystemExit):
            record.update(status='interrupted')
            raise
        except TimeoutError:
            record.update(status='timed_out')
            raise
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            record.update(status='failed', error=str(exc))
            if getattr(exc, 'process_cleanup_confirmed', True) is False:
                record['status'] = 'cleanup_unconfirmed'
                raise
        finally:
            record['elapsed_s'] = time.monotonic() - started
            self.runs[label] = record
            write_json(directory / 'trial.json', record)
        return record

    def holdout(self, label):
        if not self.selection_closed or self.remaining() <= 0:
            raise TimeoutError('候选尚未冻结或留出评估预算已耗尽')
        self.check_contract()
        selection = read_json(self.parent / 'selection.json')
        if selection['study_sha256'] != self.contract_hash or label not in (
                'baseline_2021', 'baseline_2022', selection['selected_run'], 'candidate_2022'):
            raise ValueError('留出评估只接受已冻结选择的候选与配对基线')
        record = self.runs[label]
        path = self.parent / 'trials' / label / 'repo' / CAPTURE_DIR / 'heldout_predictions.json'
        if digest(path) != record['measurement']['heldout_sha256']:
            raise ValueError('留出预测与训练时保存的摘要不一致。')
        obs = read_json(path)
        actual, predicted = obs['actual'], obs['predicted']
        if not actual or len(actual) != len(predicted):
            raise ValueError('完整留出预测缺失')
        value = sum(a == p for a, p in zip(actual, predicted)) / len(actual)
        author_accuracy = obs.get('author_accuracy')
        if type(author_accuracy) not in (int, float) or not math.isclose(value, author_accuracy, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError('冻结候选后的独立留出准确率与作者末次测试值不一致')
        write_json(path.parents[2] / 'holdout.json', {'study_sha256': self.contract_hash, 'accuracy': value,
            'author_accuracy': author_accuracy, 'samples': len(actual),
            'predictions_sha256': record['measurement']['heldout_sha256']})
        if self.remaining() <= 0:
            raise TimeoutError('留出评估预算已耗尽')
        return value


def explore_author_repository(service, data, plan, packet, workspace, snapshot, environment, emit):
    parent = Path(data['run_dir'])
    started = time.monotonic()
    assessment = data['resource_assessment']
    options = assessment['options']
    dataset = data['dataset_provenance']

    def skip(status, reason):
        result = {'mode': 'validate', 'requested': True, 'available': False, 'optimized': False,
                  'status': status, 'reason': reason, 'baseline_run_id': parent.name}
        data['optimization'] = result
        write_json(parent / 'optimization.json', result)
        return result

    if (not data['execution'].get('success') or not data.get('repository_executed') or dataset.get('verified') is not True
            or data.get('source_repair', {}).get('status') == 'succeeded'):
        return skip('unsupported', '本次探索需要已完成的原始作者命令和可冻结复制的数据。')
    contract = author_study_contract(plan, packet, workspace)
    if not contract:
        return skip('unsupported', '作者入口缺少可核实的学习率、随机种子、验证选择或独立留出划分。')
    elapsed = data['execution'].get('final', {}).get('elapsed_s')
    if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed <= 0:
        return skip('budget_unmeasured', '缺少原作者完整训练进程的实测耗时。')
    probe_status = assessment['probe'].get('status')
    if (assessment['recommendation']['status'] in ('unavailable', 'insufficient_memory')
            or options.get('probe') and probe_status != 'completed'):
        return skip('resource_unavailable', '设备容量或请求的短程测量未能支持本次探索。')
    cap = assessment['recommendation'].get('available_vram_bytes')
    if plan['capture']['device'] == 'cuda' and cap is not None and cap <= 0:
        return skip('resource_unavailable', '本机在请求的限制下没有可用显存。')
    profile = {'adapter_id': 'author_classification', 'search_space': contract['search_space'],
               'parameters': {'lr': contract['original_lr']}}
    budget = options['budget_seconds']
    # The immutable baseline completed on this host. Leave headroom for observing epochs in each copy.
    remaining = max(0., budget - (time.monotonic() - started))
    adaptive = budget_candidates(assessment, profile, elapsed * 1.5, remaining, {'available_budget_s': round(remaining, 3)})
    adaptive.update(cost_source='completed_author_process', observed_process_seconds=elapsed, vram_limit_bytes=cap)
    if adaptive['status'] != 'ready':
        result = skip(adaptive['status'], adaptive['reason'])
        result['resource_plan'] = adaptive
        write_json(parent / 'optimization.json', result)
        return result
    observers = Path(__file__).parent / 'experiments'
    contract.update(baseline_spec_sha256=data['spec_sha256'], budget_seconds=budget,
                    budget_scope='study_after_original_baseline', resource_plan=adaptive,
                    pythonhashseed=(plan.get('author_environment', {}).get('PYTHONHASHSEED') or {}).get('value', '0'),
                    repository=plan['repository'], dataset_sha256=dataset.get('sha256'),
                    observer_sha256={name: digest(observers / name) for name in ('author_study_metrics.py','method_telemetry.py')})
    study = AuthorClassificationStudy(service, plan, workspace, snapshot, dataset, environment, parent, contract,
                                      started + budget, emit, cap)
    try:
        return validate_candidates(service, profile, data, options, started, emit, adaptive=adaptive, study=study)
    finally:
        # The downloadable report retains the receipts even when cancellation or unconfirmed cleanup unwinds the study.
        result = data.get('optimization') or {}
        if result.get('study_sha256') == study.contract_hash:
            result['study_contract'] = contract
            fields = ('label', 'status', 'spec_sha256', 'argv', 'execution', 'measurement', 'cleanup_receipt', 'error')
            result['trial_evidence'] = [{key: trial[key] for key in fields if key in trial}
                                        for trial in study.runs.values()]
            write_json(parent / 'optimization.json', result)
