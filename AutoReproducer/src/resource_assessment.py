"""Plan resource requirements before downloading inputs or training a model."""
import ast
from copy import deepcopy
import math
import re

from src.execution_host import probe_host_capacity


_OPTIONS = {'batch_size': ('batch_size', 'batchsize'), 'steps': ('steps', 'num_steps'), 'max_steps': ('max_steps',),
            'epochs': ('epochs', 'num_epochs'), 'max_epochs': ('max_epochs',),
            'repetitions': ('runs', 'repetitions', 'num_runs'),
            'training_samples': ('train_size', 'train_samples', 'num_train_samples')}
_METHODS = {'neural_ode', 'siren'}
MIN_STUDY_SECONDS = 15
MAX_STUDY_SECONDS = 7200
_MEMORY_HEADROOM = .25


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


def _option_spelling(flag):
    return '--' + flag[2:].replace('-', '_') if flag.startswith('--') else flag


def _parser_options(nodes):
    """Resolve all spellings of an argparse action before applying literal defaults."""
    known = {name: key for key, names in _OPTIONS.items() for name in names}
    flags = {'--' + name: key for name, key in known.items()}
    aliases, defaults = {}, {}
    spellings = set()
    destinations = {}
    allow_abbrev = True
    for node in nodes:
        if (isinstance(node, ast.Call) and
                (isinstance(node.func, ast.Attribute) and node.func.attr == 'ArgumentParser'
                 or isinstance(node.func, ast.Name) and node.func.id == 'ArgumentParser')
                and any(kw.arg is None for kw in node.keywords)):
            allow_abbrev = False
        if isinstance(node, ast.keyword) and node.arg == 'allow_abbrev' and not (
                isinstance(node.value, ast.Constant) and node.value.value is True):
            allow_abbrev = False
        if isinstance(node, ast.Attribute) and node.attr == 'allow_abbrev' and isinstance(node.ctx, ast.Store):
            allow_abbrev = False
        if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute)
                or node.func.attr != 'add_argument'):
            continue
        if any(not isinstance(arg, ast.Constant) or not isinstance(arg.value, str) for arg in node.args):
            allow_abbrev = False  # A dynamic spelling may also match a prefix.
        options = [arg.value for arg in node.args if isinstance(arg, ast.Constant)
                   and isinstance(arg.value, str) and arg.value.startswith('-')]
        if not options:
            continue
        spellings.update(options)
        keywords = {kw.arg: kw.value for kw in node.keywords}
        primary = next((flag for flag in options if flag.startswith('--')), options[0])
        dest = keywords.get('dest', ast.Constant(primary.lstrip('-').replace('-', '_')))
        key = known.get(dest.value) if isinstance(dest, ast.Constant) and isinstance(dest.value, str) else None
        if key is None:
            recognized = {flags.get(_option_spelling(option)) for option in options} - {None}
            key = next(iter(recognized)) if len(recognized) == 1 else None
        for option in options:
            aliases.setdefault(_option_spelling(option), set()).add(key)
        if key:
            if isinstance(dest, ast.Constant) and isinstance(dest.value, str):
                destinations.setdefault(dest.value, set()).add(key)
            default = keywords.get('default')
            value = default.value if isinstance(default, ast.Constant) else None
            defaults.setdefault(key, []).append((value, node.lineno))
    for flag, keys in aliases.items():
        flags[flag] = next(iter(keys)) if len(keys) == 1 else None
        if len(keys) > 1:
            for key in keys:
                defaults.pop(key, None)
    # Parser-level defaults may be conditional. Without resolving control flow,
    # only an explicit command option can establish an affected value.
    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'set_defaults':
            for kw in node.keywords:
                if kw.arg is None:
                    defaults.clear()
                else:
                    defaults.pop(known.get(kw.arg), None)
                    for key in destinations.get(kw.arg, ()):
                        defaults.pop(key, None)
    # A frozen command may supply a well-known flag whose declaration lives in an import.
    declared = {key for keys in destinations.values() for key in keys}
    for name, key in known.items():
        if key not in declared:
            destinations.setdefault(name, {key})
    return flags, defaults, spellings, allow_abbrev, destinations


def _argument_workload(nodes, step, path, source):
    flags, defaults, spellings, allow_abbrev, destinations = _parser_options(nodes)
    # parse_known_args leaves unrecognized options in the remainder. A familiar
    # spelling such as --steps does not override a declared --num-steps action.
    accepts_unknown = any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                          and node.func.attr in ('parse_known_args', 'parse_known_intermixed_args')
                          for node in nodes)
    specified = {}
    argv = step.get('argv', [])
    for i, token in enumerate(argv):
        if not isinstance(token, str):
            continue
        if token == '--':
            break
        flag, equals, value = token.partition('=')
        if flag not in spellings and flag.startswith('-') and len(flag) > 2:
            matches = [option for option in spellings if option.startswith(flag)]
            attached = not flag.startswith('--') and flag[:2] in spellings
            if attached:
                matches.append(flag[:2])
            if len(matches) > 1 or (matches and flag.startswith('--') and not allow_abbrev):
                # Neither a value nor the fallback default is justified for an ambiguous action.
                for option in matches:
                    key = flags.get(_option_spelling(option))
                    if key:
                        specified.setdefault(key, []).append(None)
                continue
            if matches:
                flag = matches[0]
                if attached:
                    equals, value = True, token[2:]
        key = flags.get(_option_spelling(flag))
        if key:
            if accepts_unknown and flag not in spellings:
                specified.setdefault(key, []).append(None)
                continue
            if not equals:
                value = argv[i + 1] if i + 1 < len(argv) else None
            specified.setdefault(key, []).append(value)

    result = {}
    for key, values in specified.items():
        if len(values) == 1 and isinstance(values[0], str) and re.fullmatch(r'[1-9]\d{0,11}', values[0]):
            result[key] = _fact(int(values[0]), {'kind': 'frozen_argv', 'step': step['id']})
    for key, declarations in defaults.items():
        if key not in specified and len(declarations) == 1:
            value, line = declarations[0]
            if _positive(value):
                result[key] = _fact(value, {'kind': 'declared_default', 'path': path, 'line': line,
                                            'sha256': source.get('sha256')})
    return result, destinations


def _discard_reassigned_options(facts, nodes, destinations):
    """A parser default or explicit option can be replaced before the author's training loop."""
    namespaces, aliases, writes = set(), {}, set()
    parsed_targets = set()
    system_modules = {'sys'} | {alias.asname for node in nodes if isinstance(node, ast.Import)
                               for alias in node.names if alias.name == 'sys' and alias.asname}

    def system_argv(value):
        return (isinstance(value, ast.Attribute) and value.attr == 'argv'
                and isinstance(value.value, ast.Name) and value.value.id in system_modules)

    def changes_argv(node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return system_argv(node.func.value) and node.func.attr in (
                'append', 'clear', 'extend', 'insert', 'pop', 'remove', 'reverse', 'sort')
        return (isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del))
                and system_argv(node.value if isinstance(node, ast.Subscript) else node))

    parsers = {'parse_args', 'parse_known_args', 'parse_intermixed_args', 'parse_known_intermixed_args'}
    for node in nodes:
        if changes_argv(node):
            facts.clear()
            return set()
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in parsers and (node.args or node.keywords)):
            # Parsing a replacement vector or a prepopulated namespace breaks
            # the link to the frozen command. Do not substitute option defaults.
            values = [*node.args, *(kw.value for kw in node.keywords)]
            if not all(isinstance(value, ast.Constant) and value.value is None for value in values):
                facts.clear()
                return set()
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if isinstance(value, ast.Name):
            aliases.setdefault(value.id, set()).update(t.id for t in targets if isinstance(t, ast.Name))
        first = (isinstance(value, ast.Subscript) and isinstance(value.slice, ast.Constant)
                 and value.slice.value == 0)
        if first:
            value = value.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr in parsers):
            continue
        for target in targets:
            if value.func.attr.startswith('parse_known_') and not first:
                if not isinstance(target, (ast.Tuple, ast.List)) or not target.elts:
                    facts.clear()
                    return set()
                target = target.elts[0]
            if isinstance(target, ast.Name):
                namespaces.add(target.id)
                parsed_targets.add(target)

    def expand_aliases(names):
        pending = list(names)
        while pending:
            extra = aliases.get(pending.pop(), set()) - names
            names.update(extra)
            pending.extend(extra)

    parsed_names = namespaces.copy()
    expand_aliases(namespaces)
    mappings = set()

    def namespace(value):
        return isinstance(value, ast.Name) and value.id in namespaces

    def attributes(value):
        return (isinstance(value, ast.Name) and value.id in mappings
                or isinstance(value, ast.Attribute) and value.attr == '__dict__' and namespace(value.value)
                or isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == 'vars' and len(value.args) == 1 and namespace(value.args[0]))

    for node in nodes:
        if (isinstance(node, ast.Name) and node.id in parsed_names and node not in parsed_targets
                and isinstance(node.ctx, (ast.Store, ast.Del))):
            facts.clear()
            return set()
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and attributes(node.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            mappings.update(t.id for t in targets if isinstance(t, ast.Name))
    expand_aliases(mappings)

    for node in nodes:
        if isinstance(node, ast.Attribute) and namespace(node.value) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.attr == '__dict__':
                facts.clear()
                return set()
            writes.add(node.attr)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in ('setattr', 'delattr') and len(node.args) >= 2 and namespace(node.args[0])):
            field = node.args[1]
            if not isinstance(field, ast.Constant) or not isinstance(field.value, str) or field.value == '__dict__':
                facts.clear()
                return set()
            writes.add(field.value)
        elif isinstance(node, ast.Subscript) and attributes(node.value) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if not isinstance(node.slice, ast.Constant) or not isinstance(node.slice.value, str):
                facts.clear()
                return set()
            writes.add(node.slice.value)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and attributes(node.func.value) and node.func.attr in ('update', 'clear', 'pop', 'popitem', 'setdefault')):
            facts.clear()
            return set()
    for name in writes:
        for key in destinations.get(name, ()):
            facts.pop(key, None)
    return {name for name in writes if 'repetitions' in destinations.get(name, ())}


def _restore_frozen_repetitions(facts, writes, packet, step, workspace):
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
    result, destinations = _argument_workload(nodes, step, path, source)
    repetition_writes = _discard_reassigned_options(result, nodes, destinations)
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
            # The validated completion contract supersedes generic parser or argv limits.
            result.pop('max_epochs', None)
            result.pop('max_steps', None)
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
        if same_revision:
            _restore_frozen_repetitions(result, repetition_writes, packet, step, workspace)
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
    limits = [values['max_steps']] if 'max_steps' in values else []
    if 'max_epochs' in values and per_epoch:
        limits.append(values['max_epochs'] * per_epoch)
    targets = [values['steps']] if 'steps' in values else []
    if per_epoch and values.get('epochs'):
        targets.append(per_epoch * values['epochs'])
    iterations = targets[0] if targets else None
    if limits or 'max_epochs' in values:
        # A run constrained by both a target and an independent stopping limit
        # cannot reach a larger bound by continuing past its planned workload.
        bound = facts.get('max_steps', {}).get('source', {}).get('kind')
        if bound not in ('frozen_capture', 'frozen_epoch_loop'):
            limits.extend(targets)
        iterations = None
    return {'steps_per_epoch': per_epoch, 'steps_per_run': iterations, 'max_steps_per_run': min(limits, default=None),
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
    measurement = (result['probe'].get('measurement') or {}) if result['method'] != 'static' else {}
    measured_ram = measurement.get('peak_ram_bytes')
    measured_vram = measurement.get('peak_vram_bytes')
    actual = result.get('actual') if isinstance(result.get('actual'), dict) else {}
    result['recommendation']['available_vram_bytes'] = available
    if result['device'] == 'cuda' and not host.get('gpus') and host.get('gpu_status') == 'none':
        status, reason = 'unavailable', '当前进程未获分配可见的 NVIDIA GPU。'
    elif result['device'] == 'cuda' and available == 0:
        status, reason = 'unavailable', '当前 CUDA 设备没有可用显存。'
    elif (available is not None and result['device'] == 'cuda' and _positive(measured_vram)
          and measured_vram > available):
        status, reason = 'insufficient_memory', '短探针实测的 PyTorch 保留显存峰值超过本机可用显存或指定上限。'
    elif available_ram is not None and _positive(measured_ram) and measured_ram > available_ram:
        status, reason = 'insufficient_memory', '短探针实测的训练进程内存峰值超过本机可用内存。'
    elif (available is not None and result['device'] == 'cuda'
          and _positive(actual.get('peak_vram_bytes')) and actual['peak_vram_bytes'] > available):
        status, reason = 'insufficient_memory', '本次实测显存峰值超过当前可用显存或指定上限。'
    elif (available_ram is not None and _positive(actual.get('peak_ram_bytes'))
          and actual['peak_ram_bytes'] > available_ram):
        status, reason = 'insufficient_memory', '本次实测内存峰值超过本机当前可用内存。'
    elif (available is not None and result['device'] == 'cuda'
          and (memory and memory[1] > available or (estimate['minimum_vram_bytes'] or 0) > available)):
        status, reason = 'insufficient_memory', '预估显存需求超过本机可用显存或指定上限。'
    elif available_ram is not None and (ram and ram[1] > available_ram or (estimate['minimum_ram_bytes'] or 0) > available_ram):
        status, reason = 'insufficient_memory', '预估内存需求超过本机可用内存。'
    elif result['method'] == 'measured_run':
        status, reason = 'likely_runnable', '本次作者训练已在当前设备完整运行，耗时与内存峰值均为实测。'
    elif result['method'] == 'calibrated' and ram and available_ram is not None and (
            result['device'] == 'cpu' or memory and available is not None):
        status, reason = 'likely_runnable', '短探针在当前可用资源内完成，完整运行仍受训练阶段和并发负载影响。'
    elif result['method'] == 'measured_prefix':
        status, reason = 'unknown', '短训练前缀已测量，完整运行的更新次数或后续峰值仍待核对。'
    else:
        status, reason = 'unknown', '缺少实测耗时或峰值证据；资源可行性待确认。'
    if status == 'insufficient_memory' and result['workload'].get('batch_size'):
        strategy = '若作者入口支持，可另做单因素小批量试验并重测峰值。'
    elif result['method'] == 'measured_run':
        strategy = '本次实测可作为同协议重跑的基准；更换数据集、批量大小或设备后需重新实测。'
    elif result['method'] == 'measured_prefix':
        strategy = '按实测更新速率估算候选成本前，先确认每次运行的完整更新次数和重复次数。'
    elif result.get('profile_id'):
        strategy = '先用相同输入规模做短探针。预算有限时优先比较一项参数、一个相邻值，并预留留出确认。'
    else:
        strategy = '补齐完整训练步数、重复次数与单步实测后，可估算候选数量和总耗时。'
    result['recommendation'].update(status=status, reason=reason, strategy=strategy)


def _project_time(observation, update_count, repeats, middle, upper):
    elapsed = observation.get('elapsed_s')
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        return None
    measurement = observation['measurement']
    update = measurement['update_seconds']
    overhead = max(0, elapsed - sum(update), measurement.get('setup_seconds', 0) + measurement.get('finish_seconds', 0))
    overhead += max(0, update[0] - middle)
    low = overhead + middle * .75 * update_count
    high = overhead * 1.5 + upper * update_count
    return {'per_run_seconds': [round(low, 3), round(high, 3)],
            'total_seconds': [round(low * repeats, 3), round(high * repeats, 3)] if repeats else None}


def apply_probe(result, observation):
    result['probe'] = observation
    estimate = result['estimate']
    # Every projection refers to the measurement in the current receipt.
    # A retry can fail, use another device, or lack a previous memory counter.
    result['method'] = 'static'
    for field in ('per_epoch_seconds', 'per_run_seconds', 'total_seconds', 'peak_vram_bytes', 'peak_ram_bytes'):
        estimate[field] = None
    estimate.pop('at_step_limit', None)
    result['recommendation'].pop('probe_capacity', None)
    if observation['status'] != 'completed':
        _recommend(result)
        if observation['status'] == 'oom':
            result['recommendation'].update(status='insufficient_memory', reason='短训练在当前设备内存限制下发生 OOM。')
        return
    measurement = observation['measurement']
    update = measurement['update_seconds']
    count = estimate['steps_per_run']
    if len(update) < 3:
        _recommend(result)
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
    # A short natural return or a prefix spanning runs cannot calibrate a single fixed run.
    requested = observation.get('steps_requested')
    inconsistent = count and (len(update) > count or _positive(requested) and len(update) < min(count, requested))
    if inconsistent:
        result['probe']['reason'] = '实测更新数与单次训练的预期步数不符，保留前缀测量，暂不推算完整耗时。'
    elif estimate['steps_per_epoch']:
        estimate['per_epoch_seconds'] = [round(rate * estimate['steps_per_epoch'], 3)
                                         for rate in (middle * .75, upper)]
    ram = measurement.get('peak_ram_bytes')
    vram = measurement.get('peak_vram_bytes') if result['device'] == 'cuda' else None
    # Same-device provisioning for the measured prefix. This is separate from
    # a mathematical floor or a prediction of peak usage in later phases.
    if _positive(ram) or _positive(vram):
        result['recommendation']['probe_capacity'] = {
            'ram_bytes': math.ceil(ram * (1 + _MEMORY_HEADROOM)) if _positive(ram) else None,
            'vram_bytes': math.ceil(vram * (1 + _MEMORY_HEADROOM)) if _positive(vram) else None,
            'headroom_fraction': _MEMORY_HEADROOM}
    limit = estimate.get('max_steps_per_run')
    if not count or inconsistent:
        # A prefix longer than one run's cap may already include another repetition.
        if limit and limit >= len(update):
            times = _project_time(observation, limit, estimate['repeat_count'], middle, upper)
            if times:
                estimate['at_step_limit'] = {'steps_per_run': limit, **times}
        result['method'] = 'measured_prefix'
        _recommend(result)
        return
    times = _project_time(observation, count, estimate['repeat_count'], middle, upper)
    if times:
        estimate.update(times)
    for source, target in (('peak_vram_bytes', 'peak_vram_bytes'), ('peak_ram_bytes', 'peak_ram_bytes')):
        value = measurement.get(source)
        if _positive(value):
            estimate[target] = [math.floor(value * .8), math.ceil(value * (1 + _MEMORY_HEADROOM))]
    result['method'] = 'calibrated'
    _recommend(result)


def apply_measured_execution(result, execution, *, plan=None):
    """Fold the author run's own receipts into the resource assessment.

    The repository runner measures every executed step, so wall time and memory
    peaks can be reported for the run that actually happened instead of being
    projected from the frozen plan. Nothing here invents a value: a step without a
    measurement leaves the field empty and the receipt says why.
    """
    if not isinstance(result, dict) or not isinstance(execution, dict):
        return result
    planned = {step.get('id') for step in (plan or {}).get('steps') or []
               if isinstance(step, dict) and step.get('kind') == 'train'}

    def trained_step(step):
        identifier = step.get('id')
        return (step.get('kind') == 'train'
                or (isinstance(identifier, str) and 'train' in identifier.casefold())
                or identifier in planned)

    trained = [step for step in execution.get('steps') or [] if isinstance(step, dict)
               and trained_step(step) and step.get('success') is True
               and type(step.get('elapsed_s')) in (int, float)
               and math.isfinite(step['elapsed_s']) and step['elapsed_s'] > 0]
    if not trained:
        return result
    elapsed = round(sum(step['elapsed_s'] for step in trained), 3)
    measurements = [step['measurement'] for step in trained
                    if isinstance(step.get('measurement'), dict)]
    ram = [item['peak_ram_bytes'] for item in measurements if _positive(item.get('peak_ram_bytes'))]
    vram = [item['peak_vram_bytes'] for item in measurements if _positive(item.get('peak_vram_bytes'))]
    estimate = result.get('estimate')
    if not isinstance(estimate, dict):
        estimate = {}
        result['estimate'] = estimate
    for field in ('per_epoch_seconds', 'per_run_seconds', 'total_seconds', 'peak_vram_bytes',
                  'peak_ram_bytes', 'minimum_vram_bytes', 'minimum_ram_bytes', 'repeat_count',
                  'steps_per_run', 'steps_per_epoch'):
        estimate.setdefault(field, None)
    repeats = estimate.get('repeat_count')
    # Several train steps are separate repetitions; a single step with a declared
    # count repeats inside the author's own loop.
    runs = len(trained) if len(trained) > 1 else (repeats if _positive(repeats) else 1)
    updates = (plan or {}).get('capture', {}).get('expected_optimizer_steps')
    result['actual'] = {
        'elapsed_s': elapsed,
        'per_run_seconds': round(elapsed / runs, 3),
        'runs': runs,
        'steps': updates if _positive(updates) else None,
        'step_ids': [step.get('id') for step in trained if step.get('id')],
        'peak_ram_bytes': max(ram) if ram else None,
        'peak_vram_bytes': max(vram) if vram else None,
        'measurement': measurements[0] if measurements else None,
        'evidence': 'execution.steps[].elapsed_s',
    }
    if ram:
        estimate['peak_ram_bytes'] = [min(ram), max(ram)]
    if vram:
        estimate['peak_vram_bytes'] = [min(vram), max(vram)]
    result['method'] = 'measured_run'
    if ('device' in result and all(isinstance(result.get(key), dict) for key in
                                   ('host', 'probe', 'options', 'workload', 'recommendation'))):
        _recommend(result)
    return result


def study_recommendation(result, profile, *, elapsed=0):
    seconds = result['estimate']['per_run_seconds']
    actual = result.get('actual') if isinstance(result.get('actual'), dict) else {}
    measured = actual.get('per_run_seconds')
    if type(measured) in (int, float) and math.isfinite(measured) and measured > 0:
        # A completed author run sizes the study better than any projection.
        seconds = [measured, measured]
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
                estimate = math.ceil(baseline * multiplier)
                reserve = math.ceil(baseline + estimate + 4 * evaluation)
                options.append({'parameter': key, 'value': value, 'estimate_s': estimate,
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
    outcome.update(baseline_s=baseline, reserve_s=reserve, confirmation_evaluation_s=4 * evaluation,
                   candidates=accepted, candidate_count=len(accepted),
                   status='ready' if accepted else 'budget_insufficient',
                   reason='候选按预计用时和参数变动幅度排序，已预留第二种子训练及两种子的留出评估。'
                   if accepted else '预算无法同时容纳基线、一个候选和完整的留出确认。')
    return outcome
