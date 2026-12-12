"""Recognize a fixed optimizer update in a frozen, single-script epoch loop."""
import ast
import math
from pathlib import PurePosixPath

from src.discovered_repository_plan import _author_imports, _read_source


def _single(items):
    items = list(items)
    return items[0] if len(items) == 1 else None


def _bindings(nodes, name):
    """Include imports, parameters and definitions as well as assignment targets."""
    return [node for node in nodes if
            isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
            or isinstance(node, ast.alias) and (node.asname or node.name.split('.')[0]) == name
            or isinstance(node, ast.arg) and node.arg == name
            or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name
            or isinstance(node, ast.ExceptHandler) and node.name == name]


def _assigned(tree, nodes, name):
    target = _single(_bindings(nodes, name))
    return next((stmt.value for stmt in tree.body
                 if isinstance(stmt, ast.Assign) and stmt.targets == [target]), None)


def _frozen_text(packet, workspace, path):
    item = packet.get('repository', {}).get('files', {}).get(path) or {}
    expected = (packet.get('file_inventory', {}).get(path) or {}).get('sha256')
    if workspace is None or not expected or item.get('sha256') != expected:
        return None
    try:
        actual = _read_source(workspace, path, expected)
    except (OSError, ValueError):
        return None
    return actual if actual['text'] == item.get('text') else None


def _checked_imports(packet, workspace, step):
    """A second optimizer or dynamic code in a local dependency invalidates the single-update proof."""
    entry = step['entrypoint']['source_path']
    try:
        sources = _author_imports(packet, step, include_sources=True)['sources']
        bound = {}
        for path in sources:
            source = _frozen_text(packet, workspace, path)
            if not source:
                return None
            nodes = ast.walk(ast.parse(source['text']))
            for node in nodes:
                if (isinstance(node, ast.Name) and node.id in {
                        'exec', 'eval', 'getattr', 'setattr', 'globals', 'locals', 'vars', '__import__'}
                        or isinstance(node, ast.Attribute) and node.attr in {'__dict__', 'argv', 'import_module'}
                        or path != entry and isinstance(node, ast.Attribute) and node.attr == 'step'):
                    return None
            bound[path] = source['sha256']
        return bound
    except (OSError, KeyError, ValueError, SyntaxError):
        return None


def capture_epoch_source(plan, packet, workspace):
    """Retain the existing validated contract and bind its cited repository text."""
    capture = plan['capture']
    ids = capture.get('citations', [])
    refs = [ref for ref in plan.get('citations', []) if ref['id'] in ids and ref.get('source') == 'repository']
    sources = []
    for ref in refs:
        source = _frozen_text(packet, workspace, ref['path'])
        if not source or source['sha256'] != ref.get('sha256'):
            return None
        quote = ref.get('quote')
        if not quote or source['text'].count(quote) != 1:
            return None
        line = source['text'].count('\n', 0, source['text'].index(quote)) + 1
        sources.append({'path': ref['path'], 'line': line, 'sha256': source['sha256'], 'citation': ref['id']})
    if sources:
        return {'kind': 'frozen_capture', 'field': 'completion.updates_per_epoch',
                'citations': ids, 'sources': sources}


def _optimizer_update(tree, nodes, parents):
    step = _single(node for node in nodes if isinstance(node, ast.Attribute) and node.attr == 'step')
    if not step or not isinstance(step.value, ast.Name):
        return None
    name = step.value.id
    constructor = _assigned(tree, nodes, name)
    if not isinstance(constructor, ast.Call) or not isinstance(constructor.func, ast.Attribute):
        return None
    modules = {alias.asname or alias.name.split('.')[0]: alias for node in tree.body
               if isinstance(node, ast.Import) for alias in node.names if alias.name in {'torch', 'torch.optim'}}
    owner = ast.unparse(constructor.func.value)
    module = owner.split('.')[0]
    alias = modules.get(module)
    if (not alias or _bindings(nodes, module) != [alias]
            or owner != (module if alias.name == 'torch.optim' and alias.asname else module + '.optim')
            or constructor.func.attr not in {'Adam', 'AdamW', 'SGD'}):
        return None
    # An optimizer passed to a second helper, aliased, or dynamically modified has unknown cardinality.
    for use in (n for n in nodes if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)):
        attr = parents[use]
        if not (isinstance(attr, ast.Attribute) and attr.attr in {'zero_grad', 'step'}
                and isinstance(parents[attr], ast.Call) and parents[attr].func is attr):
            return None
    call = parents[step]
    return call if not call.args and not call.keywords and isinstance(parents[call], ast.Expr) else None


def _scalar_option(tree, parser, flag, typ):
    calls = [stmt.value for stmt in tree.body if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
             and ast.unparse(stmt.value.func) == parser + '.add_argument' and len(stmt.value.args) == 1
             and isinstance(stmt.value.args[0], ast.Constant) and stmt.value.args[0].value == '--' + flag]
    call = _single(calls)
    if call:
        kw = {item.arg: item.value for item in call.keywords}
        value = kw.get('default')
        if (set(kw) <= {'type', 'default', 'help'} and isinstance(kw.get('type'), ast.Name)
                and kw['type'].id == typ.__name__ and isinstance(value, ast.Constant)
                and type(value.value) is typ and not _bindings(ast.walk(tree), typ.__name__)):
            return value.value, call.lineno


def _training_arguments(argv, epoch_flag, tree, parser):
    """Bind only the scalar options verified on the author's parser and training loop."""
    values = {}
    epoch_args = []
    index = 2
    while index < len(argv):
        start = index
        flag, equals, token = argv[index].partition('=')
        name = flag.removeprefix('--')
        if flag != '--' + name or name not in {'lr', 'seed', epoch_flag} or name in values:
            return None
        converter = float if name == 'lr' else int
        if name != epoch_flag and not _scalar_option(tree, parser, name, converter):
            return None
        if not equals:
            index += 1
            if index == len(argv):
                return None
            token = argv[index]
        try:
            values[name] = converter(token)
            if name == 'lr' and not math.isfinite(values[name]):
                return None
        except ValueError:
            return None
        index += 1
        if name == epoch_flag:
            epoch_args.extend(argv[start:index])
    return {'command_overrides': values, 'epoch_argv': epoch_args}


def _epoch_cap(tree, nodes, parents, loop, argv):
    iterator = loop.iter
    if (not isinstance(iterator, ast.Call) or ast.unparse(iterator.func) != 'range' or _bindings(nodes, 'range')
            or iterator.keywords or len(iterator.args) != 1):
        return None
    bound = iterator.args[0]
    if isinstance(bound, ast.Constant) and type(bound.value) is int and bound.value > 0:
        return (bound.value, bound.lineno, {}) if len(argv) == 2 else None
    if (not isinstance(bound, ast.Attribute) or bound.attr not in {'epochs', 'num_epochs', 'max_epochs'}
            or not isinstance(bound.value, ast.Name)):
        return None
    namespace = bound.value.id
    parse = _assigned(tree, nodes, namespace)
    if (not isinstance(parse, ast.Call) or not isinstance(parse.func, ast.Attribute)
            or parse.func.attr != 'parse_args' or parse.args or parse.keywords
            or not isinstance(parse.func.value, ast.Name)):
        return None
    parser = parse.func.value.id
    ctor = _assigned(tree, nodes, parser)
    if not isinstance(ctor, ast.Call) or ast.unparse(ctor.func) != 'argparse.ArgumentParser' or ctor.args or ctor.keywords:
        return None
    ap = _single(_bindings(nodes, 'argparse'))
    if not isinstance(ap, ast.alias) or ap.name != 'argparse' or not isinstance(parents[ap], ast.Import):
        return None
    option = '--' + bound.attr
    declarations = []
    for node in nodes:
        if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
            continue
        attr = parents[node]
        if node.id == namespace:
            if not isinstance(attr, ast.Attribute) or attr.attr == bound.attr and not isinstance(attr.ctx, ast.Load):
                return None
        if node.id != parser:
            continue
        if not isinstance(attr, ast.Attribute) or not isinstance(parents[attr], ast.Call):
            return None
        call = parents[attr]
        if call is parse:
            continue
        if attr.attr != 'add_argument' or any(kw.arg in {None, 'dest'} for kw in call.keywords):
            return None
        if any(isinstance(arg, ast.Constant) and arg.value == option for arg in call.args):
            declarations.append(call)
    declaration = _single(declarations)
    if (not declaration or parents[declaration] not in tree.body or len(declaration.args) != 1 or declaration.lineno >= parse.lineno
            or parse.lineno >= loop.lineno):
        return None
    kw = {item.arg: item.value for item in declaration.keywords}
    default = kw.get('default')
    if (set(kw) <= {'type', 'default', 'help'} and ast.unparse(kw.get('type', ast.Constant(None))) == 'int'
            and not _bindings(nodes, 'int') and isinstance(default, ast.Constant)
            and type(default.value) is int and default.value > 0):
        command = _training_arguments(argv, bound.attr, tree, parser)
        if command is None:
            return None
        count = command['command_overrides'].get(bound.attr, default.value)
        if count > 0:
            return count, declaration.lineno, command


def author_epoch_workload(step, packet, workspace):
    """Only one direct train call and one unconditional native optimizer step per entered epoch."""
    entry = step.get('entrypoint') or {}
    path = entry.get('source_path')
    target = entry.get('target')
    argv = step.get('argv')
    if (entry.get('kind') != 'script' or not isinstance(target, str)
            or not isinstance(argv, list) or argv[:2] != ['python', target]
            or not all(isinstance(token, str) for token in argv)
            or path != (PurePosixPath(step.get('cwd', '.')) / target).as_posix()):
        return None
    source = _frozen_text(packet, workspace, path)
    if not source:
        return None
    try:
        tree = ast.parse(source['text'])
    except (SyntaxError, ValueError):
        return None
    nodes = list(ast.walk(tree))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    if any(isinstance(n, ast.alias) and n.name == '*' for n in nodes):
        return None
    loop = _single(n for n in tree.body if isinstance(n, (ast.For, ast.While)))
    if (not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name)
            or loop.target.id not in {'epoch', 'epoch_idx', 'epoch_index'} or loop.orelse):
        return None
    update = _optimizer_update(tree, nodes, parents)
    if not update:
        return None
    statement = parents[update]
    helper = parents[statement]
    if (not isinstance(helper, ast.FunctionDef) or helper not in tree.body or helper.decorator_list
            or any(isinstance(node, (ast.Yield, ast.YieldFrom)) for node in ast.walk(helper))):
        return None
    # Every statement before step must fall through. A return, branch, loop or conditional step is ambiguous.
    prefix = helper.body[:helper.body.index(statement)]
    if any(not isinstance(stmt, (ast.Expr, ast.Assign)) for stmt in prefix):
        return None
    gradients = [node for stmt in prefix for node in ast.walk(stmt) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr in {'zero_grad', 'backward'}]
    if ([call.func.attr for call in gradients] != ['zero_grad', 'backward']
            or not all(isinstance(parents[call], ast.Expr) and parents[call] in prefix for call in gradients)
            or ast.unparse(gradients[0].func.value) != ast.unparse(update.func.value)):
        return None
    if _bindings(nodes, helper.name) != [helper]:
        return None
    use = _single(n for n in nodes if isinstance(n, ast.Name) and n.id == helper.name)
    if not use:
        return None
    call = parents[use]
    if not isinstance(call, ast.Call) or call.func is not use or call.keywords or len(call.args) != 1:
        return None
    invocation = parents[call]
    if (not isinstance(invocation, (ast.Assign, ast.Expr)) or invocation not in loop.body
            or not isinstance(call.args[0], ast.Name) or call.args[0].id != loop.target.id):
        return None
    prefix = loop.body[:loop.body.index(invocation)]
    if any(not isinstance(stmt, ast.If) or stmt.orelse or len(stmt.body) != 1
           or not isinstance(stmt.body[0], ast.Break) for stmt in prefix):
        return None
    cap = _epoch_cap(tree, nodes, parents, loop, argv)
    imports = _checked_imports(packet, workspace, step) if cap else None
    if imports:
        return cap[0], {'kind': 'frozen_epoch_loop', 'path': path, 'sha256': source['sha256'],
                        'line': loop.lineno, 'epoch_limit_line': cap[1], 'train_call_line': call.lineno,
                        'optimizer_step_line': update.lineno, 'stop_guard_lines': [s.lineno for s in prefix],
                        'checked_sources': imports, **cap[2]}
