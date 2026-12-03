"""Read actual GPU placement and original CLI options without importing author code."""
import ast
from collections import Counter
import csv
import os
import re
import shutil
import subprocess


def probe_execution_host():
    executable = shutil.which('nvidia-smi')
    result = {'cpu_available': True, 'cuda_device_indices': [], 'gpu_probe_confirmed': False}
    if not executable:
        return result
    try:
        completed = subprocess.run([executable, '--query-gpu=index', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=10, check=False)
        rows = completed.stdout.strip().splitlines()
        if completed.returncode or not rows or any(not row.strip().isdigit() for row in rows):
            return result
        physical = [int(row.strip()) for row in rows]
        mask = os.environ.get('CUDA_VISIBLE_DEVICES')
        if mask is not None:
            selected = [value.strip() for value in mask.split(',') if value.strip()]
            if any(not value.isdigit() or int(value) not in physical for value in selected):
                return result  # UUID masks need an actual CUDA runtime probe; do not guess.
            physical = list(dict.fromkeys(int(value) for value in selected))
        result.update(cuda_device_indices=list(range(len(physical))), gpu_probe_confirmed=True)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return result


def _cuda_placement_call(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    if node.func.attr == 'cuda':
        return True
    if (node.func.attr in {'set_device', 'synchronize', 'current_device', 'init'}
            and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == 'cuda'):
        return True
    if node.func.attr not in {'to', 'device'}:
        return False
    values = [*node.args[:1], *(item.value for item in node.keywords if item.arg == 'device')]
    return any(isinstance(value, ast.Constant) and isinstance(value.value, str)
               and value.value.split(':', 1)[0] == 'cuda' for value in values)


def disabled_cuda_placement(source, arguments, *, inventory, source_path):
    """Identify direct CUDA placement guarded off by an original argparse boolean."""
    from src.author_cli_inference import infer_cli

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    nodes = list(ast.walk(tree))
    calls = [node for node in nodes if _cuda_placement_call(node)]
    if not calls:
        return []
    parsers = [node for node in tree.body if isinstance(node, ast.Assign) and len(node.targets) == 1
               and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call)
               and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'parse_args'
               and not node.value.args and not node.value.keywords]
    if len(parsers) != 1:
        return []
    namespace = parsers[0].targets[0].id
    parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
    for node in nodes:
        if isinstance(node, ast.arg) and node.arg == namespace:
            return []
        if not isinstance(node, ast.Name) or node.id != namespace or node is parsers[0].targets[0]:
            continue
        parent = parents[node]
        direct_read = (isinstance(parent, ast.Attribute) and isinstance(parent.ctx, ast.Load))
        print_read = (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name)
                      and parent.func.id == 'print' and node in parent.args)
        if not isinstance(node.ctx, ast.Load) or not (direct_read or print_read):
            return []
    cli = infer_cli(source, inventory=inventory, source_path=source_path)
    if not cli or not cli['complete'] or not any(
            item['line'] == parsers[0].value.lineno and item['quote'] == ast.get_source_segment(source, parsers[0].value)
            for item in cli['evidence'] if 'line' in item):
        return []
    tokens = arguments[:arguments.index('--')] if '--' in arguments else arguments
    switches = {}
    destinations = Counter(option['dest'] for option in cli['options'])
    defaults = {item['dest']: item['value'] for item in cli['defaults']}
    for option in cli['options']:
        if (option['action'] not in {'store_true', 'store_false'}
                or destinations[option['dest']] != 1):
            continue
        flags = option['flags']
        if any(token.startswith('--') and token not in flags and any(flag.startswith(token) for flag in flags)
               for token in tokens):
            continue
        supplied = next((token for token in tokens if token in flags), None)
        default = defaults.get(option['dest'])
        value = option['action'] == 'store_true' if supplied else default
        if type(value) is bool:
            switches[option['dest']] = {'option': supplied or flags[0], 'explicit': supplied is not None,
                'value': value, 'action': option['action'], 'line': option['line'], 'quote': option['quote']}
    evidence = []
    recorded_guards = set()
    for call in calls:
        child = call
        while child in parents:
            parent = parents[child]
            if isinstance(parent, ast.If) and child is not parent.test:
                guard = parent.test
                negated = isinstance(guard, ast.UnaryOp) and isinstance(guard.op, ast.Not)
                expression = guard.operand if negated else guard
                if (isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name)
                        and expression.value.id == namespace and expression.attr in switches):
                    switch = switches[expression.attr]
                    branch = (not switch['value']) if negated else switch['value']
                    if branch != (child in parent.body):
                        if len(evidence) < 8 and parent not in recorded_guards:
                            recorded_guards.add(parent)
                            evidence.append({**switch, 'guard_line': guard.lineno,
                                'guard': ast.get_source_segment(source, guard), 'placement_line': call.lineno})
                        break
            child = parent
        else:
            return []
    return evidence


def _memory_capacity():
    if os.name == 'nt':
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                        *((name, ctypes.c_uint64) for name in ('total', 'available', 'total_page',
                            'available_page', 'total_virtual', 'available_virtual', 'extended_virtual'))]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total, status.available
        return None, None
    try:
        page = os.sysconf('SC_PAGE_SIZE')
        total = page * os.sysconf('SC_PHYS_PAGES')
    except (AttributeError, OSError, ValueError):
        return None, None
    try:
        available = page * os.sysconf('SC_AVPHYS_PAGES')
    except (AttributeError, OSError, ValueError):
        available = None
    return total if total > 0 else None, available if available and available > 0 else None


def probe_host_capacity():
    """Report a point-in-time host snapshot without importing a training stack."""
    total, available = _memory_capacity()
    cpu_count = getattr(os, 'process_cpu_count', os.cpu_count)()
    result = {'logical_cpus': cpu_count, 'total_ram_bytes': total, 'available_ram_bytes': available,
              'gpu_status': 'unknown', 'gpus': [], 'source': 'host_os_and_nvidia_smi'}
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is not None and mask.strip() in ('', '-1'):
        return {**result, 'gpu_status': 'none'}
    executable = shutil.which('nvidia-smi')
    if not executable:
        return result
    try:
        fields = 'index,uuid,name,memory.total,memory.free,driver_version'
        # Some older drivers reject the entire query when compute_cap is unknown.
        for suffix in (',compute_cap,clocks.max.sm', ''):
            query = subprocess.run([executable, '--query-gpu=' + fields + suffix, '--format=csv,noheader,nounits'],
                                   capture_output=True, encoding='utf-8', errors='replace', timeout=5, check=False)
            if 'no devices were found' in (query.stdout + query.stderr).casefold():
                return {**result, 'gpu_status': 'none'}
            if not query.returncode:
                break
        else:
            return result
        physical = []
        rows = csv.reader(line for line in query.stdout.splitlines() if line.strip())
        for index, uuid, name, total_mib, free_mib, driver, *limits in rows:
            gpu = {'index': int(index), 'uuid': uuid.strip(), 'name': name.strip(),
                   'total_bytes': int(total_mib) * 1024**2, 'free_bytes': int(free_mib) * 1024**2,
                   'driver': driver.strip()}
            if len(limits) == 2:
                capability, sm_mhz = (field.strip() for field in limits)
                if re.fullmatch(r'[0-9]+\.[0-9]+', capability):
                    gpu['cuda_compute_capability'] = capability
                if sm_mhz.isascii() and sm_mhz.isdigit() and int(sm_mhz) > 0:
                    gpu['max_sm_clock_mhz'] = int(sm_mhz)
            physical.append(gpu)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return result
    if mask is not None:
        tokens = [token.strip() for token in mask.split(',')]
        if len(tokens) != len(set(tokens)):
            return result
        selected = []
        for token in tokens:
            matches = [gpu for gpu in physical if token in {str(gpu['index']), gpu['uuid']}]
            if len(matches) != 1:
                return result
            selected.append(matches[0])
        physical = selected
    result.update(gpu_status='visible' if physical else 'none',
                  gpus=[{**gpu, 'logical_index': i} for i, gpu in enumerate(physical)])
    if physical and mask is not None and mask.split(',')[0].strip() == physical[0]['uuid']:
        result['default_gpu_uuid'] = physical[0]['uuid']
    return result


def placement_options(packet, script):
    """Only integer CLI fields used exclusively by torch.cuda.set_device may vary."""
    source = packet['repository']['files'].get(script)
    if not source or not script.endswith('.py'):
        return {}
    tree = ast.parse(source['text'])
    nodes = list(ast.walk(tree))
    if (not any(isinstance(node, ast.Import) and any(alias.name == 'torch' and alias.asname is None for alias in node.names)
                for node in nodes)
            or any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == 'torch' for node in nodes)):
        return {}
    parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
    parsed = set()
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == 'parse_args'):
            parsed.add(node.targets[0].id)
    bindings = {}
    for node in nodes:
        if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name) or node.value.id not in parsed:
            continue
        parent = parents.get(node)
        if (not isinstance(parent, ast.Call) or parent.args != [node] or parent.keywords
                or ast.dump(parent.func) != ast.dump(ast.parse('torch.cuda.set_device', mode='eval').body)):
            bindings[(node.value.id, node.attr)] = None
        elif (node.value.id, node.attr) not in bindings:
            bindings[(node.value.id, node.attr)] = ast.get_source_segment(source['text'], parent)
    options = {}
    for node in nodes:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != 'add_argument':
            continue
        flags = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith('--')]
        keywords = {item.arg: item.value for item in node.keywords}
        if not flags or ast.dump(keywords.get('type', ast.Constant(None))) != ast.dump(ast.Name('int', ast.Load())):
            continue
        dest = keywords.get('dest', ast.Constant(flags[0][2:].replace('-', '_')))
        if not isinstance(dest, ast.Constant) or not isinstance(dest.value, str):
            continue
        statement = next((bindings[(name, dest.value)] for name in parsed if bindings.get((name, dest.value))), None)
        if statement:
            for flag in flags:
                options[flag] = {'path': script, 'dest': dest.value, 'statement': statement, 'source_sha256': source['sha256']}
    return options
