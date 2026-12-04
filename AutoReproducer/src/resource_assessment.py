"""Plan resource requirements before downloading inputs or training a model."""
import ast
from copy import deepcopy
import math
import re

from src.execution_host import probe_host_capacity


_OPTIONS = {'batch_size': ('batch_size', 'batchsize'), 'steps': ('steps', 'max_steps', 'num_steps'),
            'epochs': ('epochs', 'num_epochs', 'max_epochs'), 'repetitions': ('runs', 'repetitions', 'num_runs'),
            'training_samples': ('train_size', 'train_samples', 'num_train_samples')}
_METHODS = {'neural_ode', 'siren'}
MIN_STUDY_SECONDS = 15
MAX_STUDY_SECONDS = 7200


def normalize_resource_request(request):
    value = request.get('resource_options')
    if value is None:
        return {'mode': 'run', 'probe': False, 'budget_seconds': 900, 'max_candidates': 3, 'vram_mib': None}
    if not isinstance(value, dict) or set(value) - {'mode', 'probe', 'budget_seconds', 'max_candidates', 'vram_mib'}:
        raise ValueError('资源选项格式无效')
    options = normalize_resource_request({}) | value
    if options['mode'] not in ('run', 'assess', 'explore') or type(options['probe']) is not bool:
        raise ValueError('未知资源操作')
    if (type(options['budget_seconds']) is not int or not MIN_STUDY_SECONDS <= options['budget_seconds'] <= MAX_STUDY_SECONDS
            or type(options['max_candidates']) is not int or not 1 <= options['max_candidates'] <= 3
            or options['vram_mib'] is not None and (type(options['vram_mib']) is not int or options['vram_mib'] <= 0)):
        raise ValueError('资源预算无效。时间为 15–7200 秒，候选数为 1–3，显存上限为正整数 MiB')
    if (options['mode'] != 'run' or options['probe']) and (request.get('prepare_only') or request.get('prepare_environment')):
        raise ValueError('资源评估或调优需要单独选择操作')
    return options


def _fact(value, source):
    return {'value': value, 'source': source}


def _positive(value):
    return type(value) is int and value > 0


def _cli_numbers(argv, names):
    values = []
    for i, token in enumerate(argv):
        if not isinstance(token, str) or not token.startswith('--'):
            continue
        flag, delimiter, value = token[2:].partition('=')
        if flag.replace('-', '_') in names and (delimiter or i + 1 < len(argv)):
            value = value if delimiter else argv[i + 1]
            if isinstance(value, str) and re.fullmatch(r'[1-9]\d{0,11}', value):
                values.append(int(value))
            else:
                return []
    return values


def _literal_defaults(nodes, names):
    values = []
    for node in nodes:
        if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute)
                or node.func.attr != 'add_argument'):
            continue
        flags = {arg.value[2:].replace('-', '_') for arg in node.args if isinstance(arg, ast.Constant)
                 and isinstance(arg.value, str) and arg.value.startswith('--')}
        if flags.intersection(names):
            for keyword in node.keywords:
                if keyword.arg == 'default' and isinstance(keyword.value, ast.Constant) and _positive(keyword.value.value):
                    values.append((keyword.value.value, node.lineno))
    return values


def _check_reassigned_repetitions(facts, nodes, packet, step, workspace):
    """A parser default or explicit option can be replaced before the author's training loop."""
    namespaces = set()
    for node in nodes:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'parse_args'):
            namespaces.update(target.id for target in node.targets if isinstance(target, ast.Name))
    writes = {node.attr for node in nodes if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
              and node.value.id in namespaces and isinstance(node.ctx, (ast.Store, ast.Del))
              and node.attr in _OPTIONS['repetitions']}
    if not writes:
        return
    facts.pop('repetitions', None)
    if len(writes) != 1 or workspace is None:
        return
    from src.discovered_repository_plan import _effective_author_parameters
    try:
        parameters = _effective_author_parameters(packet, step, workspace)
    except (ValueError, KeyError, SyntaxError, OSError):
        # The source or tensor may be missing, ambiguous or outside the supported static grammar.
        return
    declaration = parameters.get(next(iter(writes))) or {}
    binding = declaration.get('tensor_shape_binding')
    if binding and _positive(declaration['value']):
        facts['repetitions'] = _fact(declaration['value'], {
            **declaration['source'], 'kind': 'frozen_tensor_shape', 'tensor_shape_binding': binding})


def _plan_workload(plan, packet, workspace):
    steps = [step for step in plan.get('steps', []) if step.get('kind') == 'train']
    if len(steps) != 1:
        return {}
    step = steps[0]
    path = (step.get('entrypoint') or {}).get('source_path')
    source = packet.get('repository', {}).get('files', {}).get(path) or {}
    try:
        nodes = list(ast.walk(ast.parse(source.get('text', ''))))
    except (SyntaxError, ValueError):
        nodes = []
    result = {}
    for key, names in _OPTIONS.items():
        values = _cli_numbers(step.get('argv', []), names)
        if len(values) == 1:
            result[key] = _fact(values[0], {'kind': 'frozen_argv', 'step': step['id']})
        elif not values and not any(isinstance(token, str) and token.startswith('--')
                                    and token[2:].partition('=')[0].replace('-', '_') in names
                                    for token in step.get('argv', [])):
            defaults = _literal_defaults(nodes, names)
            if len(defaults) == 1:
                value, line = defaults[0]
                result[key] = _fact(value, {'kind': 'declared_default', 'path': path, 'line': line,
                                            'sha256': source.get('sha256')})
    capture = plan.get('capture') or {}
    revision = (plan.get('repository') or {}).get('revision')
    same_revision = not revision or revision == (packet.get('repository') or {}).get('revision')
    if capture.get('kind') in ('torch_classification', 'torch_classification_series'):
        count = capture.get('expected_optimizer_steps')
        completion = capture.get('completion') or {}
        early_stop = completion.get('kind') == 'author_epoch_counter'
        if _positive(count):
            source = {'kind': 'frozen_capture', 'field': 'expected_optimizer_steps',
                      'citations': capture.get('citations', [])}
            result['max_steps' if early_stop else 'steps'] = _fact(count, source)
            if early_stop:
                result.pop('steps', None)
                per_epoch = completion.get('updates_per_epoch')
                if same_revision and _positive(per_epoch) and per_epoch <= count:
                    from src.author_epoch_workload import capture_epoch_source
                    binding = capture_epoch_source(plan, packet, workspace)
                    if binding:
                        result['updates_per_epoch'] = _fact(per_epoch, binding)
        repetitions = capture.get('expected_runs', 1)
        if _positive(repetitions):
            result['repetitions'] = _fact(repetitions, {'kind': 'frozen_capture',
                'field': 'expected_runs' if 'expected_runs' in capture else 'kind'})
    else:
        _check_reassigned_repetitions(result, nodes, packet, step, workspace)
        if same_revision and capture.get('kind') == 'author_process' and len(plan['steps']) == 1:
            from src.author_epoch_workload import author_epoch_workload
            bound = author_epoch_workload(step, packet, workspace)
            if bound:
                max_updates, source = bound
                result['updates_per_epoch'] = _fact(1, source)
                result['max_steps'] = _fact(max_updates, source)
                result.pop('steps', None)
    return result


def _profile_workload(profile):
    parameters = profile['parameters']
    facts = {key: _fact(parameters[field], {'kind': 'frozen_profile', 'field': field})
             for key, field in (('batch_size', 'batch_size'), ('steps', 'steps'), ('epochs', 'train_epochs'),
                                ('epochs', 'epochs'))
             if _positive(parameters.get(field))}
    if _positive(profile.get('dataset', {}).get('train_samples')):
        facts['training_samples'] = _fact(profile['dataset']['train_samples'],
            {'kind': 'frozen_profile', 'field': 'dataset.train_samples'})
    if profile.get('adapter_id') == 'siren':
        pixels = parameters['sidelength'] ** 2
        split = parameters.get('protocol') == 'pixel_holdout'
        facts['training_samples'] = facts['batch_size'] = _fact(int(pixels * .8) if split else pixels,
            {'kind': 'frozen_profile', 'field': 'sidelength', 'protocol': parameters.get('protocol')})
    if _positive(parameters.get('itr')):
        facts['repetitions'] = _fact(parameters['itr'], {'kind': 'frozen_profile', 'field': 'itr'})
    elif profile.get('adapter_id') in _METHODS | {'rezero'}:
        facts['repetitions'] = _fact(1, {'kind': 'frozen_profile', 'field': 'experiment'})
    return facts


def _estimate(facts, *, infer_batch_updates=True):
    values = {key: item['value'] for key, item in facts.items()}
    per_epoch = values.get('updates_per_epoch')
    if infer_batch_updates and per_epoch is None and {'training_samples', 'batch_size'} <= values.keys():
        per_epoch = math.ceil(values['training_samples'] / values['batch_size'])
    iterations = values.get('steps')
    if not iterations and not values.get('max_steps') and per_epoch and values.get('epochs'):
        iterations = per_epoch * values['epochs']
    return {'steps_per_epoch': per_epoch, 'steps_per_run': iterations, 'max_steps_per_run': values.get('max_steps'),
            'repeat_count': values.get('repetitions'), 'per_epoch_seconds': None, 'per_run_seconds': None,
            'total_seconds': None, 'peak_vram_bytes': None, 'peak_ram_bytes': None,
            'minimum_vram_bytes': None, 'minimum_ram_bytes': None}


def _static_model_minimum(profile, estimate):
    if profile.get('adapter_id') == 'siren':
        p = profile['parameters']
        hidden, layers = p['hidden_features'], p['hidden_layers']
        parameters = 3 * hidden + layers * (hidden + 1) * hidden + hidden + 1
        # This is the FP32 Adam parameter/gradient/state floor, excluding
        # activations, inputs, allocator overhead and the CUDA context.
        estimate['minimum_vram_bytes'] = 4 * 4 * parameters
    elif profile.get('adapter_id') == 'neural_ode':
        # At least the float32 time grid and the two-coordinate target tensor.
        estimate['minimum_ram_bytes'] = 3 * 4 * profile['parameters']['data_size']


def assess_resources(options, *, spec_sha256, plan=None, packet=None, workspace=None, profile=None, capacity=None):
    capacity = probe_host_capacity() if capacity is None else capacity
    facts = _profile_workload(profile) if profile else _plan_workload(plan, packet, workspace)
    capture = (plan or {}).get('capture') or {}
    # Sample counts describe batches. A plain author process can skip, accumulate or repeat optimizer updates.
    infer_batch_updates = capture.get('kind') != 'author_process' and (
        capture.get('completion') or {}).get('kind') != 'author_epoch_counter'
    estimate = _estimate(facts, infer_batch_updates=infer_batch_updates)
    if profile:
        _static_model_minimum(profile, estimate)
    device = profile['parameters']['device'] if profile else (plan.get('capture') or {}).get('device')
    result = {'version': 1, 'spec_sha256': spec_sha256, 'host': capacity, 'device': device,
              'profile_id': profile['id'] if profile and profile.get('adapter_id') in _METHODS else None,
              'workload': facts, 'estimate': estimate, 'method': 'static', 'options': deepcopy(options),
              'probe': {'status': 'not_requested'}, 'recommendation': {}}
    if options['probe'] and (not profile or profile.get('adapter_id') not in _METHODS):
        from src.repository_resource_probe import supports_repository_probe
        if plan and supports_repository_probe(plan):
            result['probe'] = {'status': 'pending', 'reason': '等待准备数据和环境后测量作者训练的前几个优化器更新。'}
        else:
            result['probe'] = {'status': 'unsupported', 'reason': '当前训练入口缺少可独立运行的有界探针，已保留静态评估。'}
    _recommend(result)
    return result


def _available_vram(result):
    gpus = result['host'].get('gpus', [])
    # Only the fixed CUDA presets execute probes and use the first visible GPU.
    # For an arbitrary command a sole visible GPU supplies an upper limit.
    known = gpus[0].get('free_bytes') if len(gpus) == 1 else None
    if len(gpus) > 1 and result.get('profile_id'):
        # A multi-GPU CUDA default need not follow nvidia-smi index order.
        uuid = result['host'].get('default_gpu_uuid')
        known = next((gpu['free_bytes'] for gpu in gpus if uuid and gpu.get('uuid') == uuid), None)
    cap = result['options'].get('vram_mib')
    if cap is not None:
        limit = cap * 1024**2
        return min(known, limit) if known is not None else limit
    return known


def _recommend(result):
    estimate, host = result['estimate'], result['host']
    memory = estimate['peak_vram_bytes']
    ram = estimate['peak_ram_bytes']
    available = _available_vram(result)
    available_ram = host.get('available_ram_bytes')
    result['recommendation']['available_vram_bytes'] = available
    if result['device'] == 'cuda' and not host.get('gpus') and host.get('gpu_status') == 'none':
        status, reason = 'unavailable', '当前进程未获分配可见的 NVIDIA GPU。'
    elif (available is not None and result['device'] == 'cuda'
          and (memory and memory[1] > available or (estimate['minimum_vram_bytes'] or 0) > available)):
        status, reason = 'insufficient_memory', '预估显存需求超过本机可用显存或指定上限。'
    elif available_ram is not None and (ram and ram[1] > available_ram or (estimate['minimum_ram_bytes'] or 0) > available_ram):
        status, reason = 'insufficient_memory', '预估内存需求超过本机可用内存。'
    elif result['method'] == 'calibrated' and ram and available_ram is not None and (
            result['device'] == 'cpu' or memory and available is not None):
        status, reason = 'likely_runnable', '短探针在当前可用资源内完成，完整运行仍受训练阶段和并发负载影响。'
    else:
        status, reason = 'unknown', '缺少实测耗时或峰值证据；资源可行性待确认。'
    if status == 'insufficient_memory' and result['workload'].get('batch_size'):
        strategy = '若作者入口支持，可另做单因素小批量试验并重测峰值。'
    elif result.get('profile_id'):
        strategy = '先用相同输入规模做短探针。预算有限时优先比较一项参数、一个相邻值，并预留留出确认。'
    else:
        strategy = '补齐完整训练步数、重复次数与单步实测后，可估算候选数量和总耗时。'
    result['recommendation'].update(status=status, reason=reason, strategy=strategy)


def apply_probe(result, observation):
    result['probe'] = observation
    if observation['status'] == 'oom':
        result['recommendation'].update(status='insufficient_memory', reason='短训练在当前设备内存限制下发生 OOM。')
    if observation['status'] != 'completed':
        return
    measurement = observation['measurement']
    estimate = result['estimate']
    update = measurement['update_seconds']
    count = estimate['steps_per_run']
    if len(update) < 3:
        return
    stable = sorted(update[1:])  # exclude the first update's one-off initialization
    mean = sum(stable) / len(stable)  # retains recurring inline evaluation
    result['probe'] = {**observation, 'update_throughput': {'observed_updates': len(stable),
                       'average_updates_per_second': 1 / mean, 'fastest_updates_per_second': 1 / stable[0]}}
    middle = stable[len(stable) // 2]
    tail = stable[math.floor((len(stable) - 1) * .85)]
    # Adaptive integration can use more function evaluations later in training.
    # Its early-step sample needs more headroom than fixed-shape tensor updates.
    upper = max(tail, mean) * (2.25 if result.get('profile_id') == 'neural_ode_spiral' else 1.5)
    if estimate['steps_per_epoch']:
        estimate['per_epoch_seconds'] = [round(rate * estimate['steps_per_epoch'], 3)
                                         for rate in (middle * .75, upper)]
    if not count:
        result['method'] = 'measured_prefix'
        if result['recommendation'].get('status') == 'unknown':
            result['recommendation'].update(reason='短训练前缀已测量，完整运行的更新次数或后续峰值仍待核对。',
                strategy='按实测更新速率估算候选成本前，先确认每次运行的完整更新次数和重复次数。')
        return
    remaining = estimate['repeat_count']
    cost = observation['elapsed_s'] - sum(update)
    cost = max(cost, measurement['setup_seconds'] + measurement['finish_seconds'])
    cost += max(0, update[0] - middle)
    per_run = [round(cost + middle * count * .75, 3), round(cost * 1.5 + upper * count, 3)]
    estimate['per_run_seconds'] = per_run
    if remaining:
        estimate['total_seconds'] = [round(value * remaining, 3) for value in per_run]
    for source, target in (('peak_vram_bytes', 'peak_vram_bytes'), ('peak_ram_bytes', 'peak_ram_bytes')):
        value = measurement.get(source)
        if _positive(value):
            estimate[target] = [math.floor(value * .8), math.ceil(value * 1.25)]
    result['method'] = 'calibrated'
    _recommend(result)


def study_recommendation(result, profile, *, elapsed=0):
    seconds = result['estimate']['per_run_seconds']
    budget = max(0, result['options']['budget_seconds'] - elapsed)
    outcome = {'available_budget_s': round(budget, 3), 'reserve_s': None, 'baseline_s': None,
               'candidates': [], 'candidate_count': 0, 'status': 'budget_unmeasured',
               'reason': '需要同一探索协议的短探针才能安排候选和留出确认。'}
    if result['recommendation']['status'] in ('unavailable', 'insufficient_memory'):
        outcome.update(status='resource_unavailable', reason=result['recommendation']['reason'])
        return outcome
    if not seconds or result['recommendation']['status'] != 'likely_runnable':
        return outcome
    return budget_candidates(result, profile, seconds[1], budget, outcome)


def budget_candidates(result, profile, baseline, budget, outcome):
    """Reserve paired second-seed training and held-out evaluations before admitting candidates."""
    evaluation = max(3, result['probe'].get('evaluation_s') or 0) * 2
    options = []
    for key, values in profile['search_space'].items():
        original = profile['parameters'][key]
        for value in values:
            if value != original:
                multiplier = max(1, value / original) if key == 'batch_time' else 1
                reserve = math.ceil(baseline * (1 + multiplier) + 4 * evaluation)
                options.append({'parameter': key, 'value': value, 'estimate_s': math.ceil(baseline * multiplier),
                                'reserve_s': reserve, 'distance': abs(math.log(value / original))})
    options.sort(key=lambda row: (row['estimate_s'], row['distance'], row['parameter'], row['value']))
    accepted, estimated, reserve = [], baseline, 0
    for row in options:
        proposed = max(reserve, row['reserve_s'])
        if estimated + row['estimate_s'] + proposed + 5 <= budget:
            accepted.append({key: row[key] for key in ('parameter', 'value', 'estimate_s')})
            estimated += row['estimate_s']
            reserve = proposed
            if len(accepted) == result['options']['max_candidates']:
                break
    outcome.update(baseline_s=baseline, reserve_s=reserve, candidates=accepted, candidate_count=len(accepted),
                   status='ready' if accepted else 'budget_insufficient',
                   reason='候选按预计用时和参数变动幅度排序，已预留第二种子训练及两种子的留出评估。'
                   if accepted else '预算无法同时容纳基线、一个候选和完整的留出确认。')
    return outcome
