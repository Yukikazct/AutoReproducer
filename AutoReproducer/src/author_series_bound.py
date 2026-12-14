"""Recognize a native CLI loop that records one validation-selected score per run."""
import ast

from src.native_loop import discover_native_selections, owned_nodes


def _name(node, value):
    return isinstance(node, ast.Name) and node.id == value


def _attribute(node, owner, member):
    return isinstance(node, ast.Attribute) and _name(node.value, owner) and node.attr == member


def _assignments(body, name):
    return [s for s in body if isinstance(s, ast.Assign) and len(s.targets) == 1
            and _name(s.targets[0], name)]


def _statement_nodes(statement):
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return (statement,)
    return owned_nodes(statement)


def _bindings(body, name):
    """Collect same-scope assignments, including conditional rebindings and imports."""
    return [n for s in body for n in _statement_nodes(s) if (
        _name(n, name) and isinstance(n.ctx, (ast.Store, ast.Del))
        or isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
        or isinstance(n, ast.alias) and (n.asname or n.name.split('.')[0]) == name)]


def _reviewed_imports(before, module_body):
    """A local star import may expose numpy or shadow the builtin range."""
    sources = [before]
    for s in before:
        if isinstance(s, ast.ImportFrom) and any(a.name == '*' for a in s.names):
            body = module_body(s.module)
            if body is None:
                return False
            if any(isinstance(n, ast.ImportFrom) and any(a.name == '*' for a in n.names) for n in body):
                return False
            if _bindings(body, '__all__') or any(_bindings(body, name) for name in ('range', 'tqdm', 'argparse', 'print')):
                return False
            sources.append(body)
    aliases = {n for body in sources for n in _bindings(body, 'np')}
    numpy_imports = {a for body in sources for s in body if isinstance(s, ast.Import)
                     for a in s.names if a.name == 'numpy' and a.asname == 'np'}
    return bool(aliases) and aliases == numpy_imports and not _bindings(before, 'print')


def _readonly_call(call, variable, entry, module_body):
    """Allow an author helper to read the CLI fields without handing the namespace onward."""
    if not isinstance(call.func, ast.Name) or call.keywords:
        return False
    positions = [i for i, arg in enumerate(call.args) if _name(arg, variable)]
    if len(positions) != 1:
        return False
    name = call.func.id
    functions = []
    accepted_bindings = []
    for statement in entry.body:
        if isinstance(statement, ast.FunctionDef) and statement.name == name:
            functions.append(statement)
            accepted_bindings.append(statement)
        if isinstance(statement, ast.ImportFrom) and any(
                a.name == '*' or a.name == name and not a.asname for a in statement.names):
            body = module_body(statement.module)
            if body is None:
                return False
            bindings = _bindings(body, name)
            if bindings and (len(bindings) != 1 or not isinstance(bindings[0], ast.FunctionDef)):
                return False
            functions.extend(bindings)
            accepted_bindings.extend(a for a in statement.names if a.name == name)
    if (len(functions) != 1 or set(_bindings(entry.body, name)) != set(accepted_bindings)
            or functions[0].decorator_list or positions[0] >= len(functions[0].args.args)):
        return False
    function = functions[0]
    parameter = function.args.args[positions[0]].arg
    parents = {child: n for n in ast.walk(function) for child in ast.iter_child_nodes(n)}
    for node, parent in parents.items():
        if _name(node, parameter) and not (isinstance(parent, ast.Attribute) and parent.value is node
                and isinstance(parent.ctx, ast.Load) and not parent.attr.startswith('_')
                and not (isinstance(parents.get(parent), ast.Call) and parents[parent].func is parent)):
            return False
    return True


def _namespace_bound(entry, before, expression, declaration, module_body):
    variable, field = expression.value.id, expression.attr
    parses = _assignments(before, variable)
    if len(parses) != 1 or len(_bindings(before, variable)) != 1:
        return False
    assignment = parses[0]
    parsed = assignment.value
    if not (isinstance(parsed, ast.Call) and not parsed.args and not parsed.keywords
            and isinstance(parsed.func, ast.Attribute) and parsed.func.attr == 'parse_args'
            and isinstance(parsed.func.value, ast.Name)):
        return False
    parser = parsed.func.value.id
    setups = before[:before.index(assignment)]
    constructors = _assignments(setups, parser)
    if (len(constructors) != 1 or len(_bindings(setups, parser)) != 1
            or not any(isinstance(s, ast.Import) and any(a.name == 'argparse' and not a.asname for a in s.names)
                       for s in setups) or len(_bindings(setups, 'argparse')) != 1
            or not isinstance(constructors[0].value, ast.Call)
            or not _attribute(constructors[0].value.func, 'argparse', 'ArgumentParser')):
        return False
    declared = ast.parse(declaration['source']['quote']).body[0]
    if not (isinstance(declared, ast.Expr) and isinstance(declared.value, ast.Call)
            and _attribute(declared.value.func, parser, 'add_argument')
            and sum(ast.dump(s) == ast.dump(declared) for s in setups) == 1):
        return False
    for s in setups[setups.index(constructors[0]) + 1:]:
        if any(_name(n, parser) for n in _statement_nodes(s)) and not (
                isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                and _attribute(s.value.func, parser, 'add_argument')):
            return False
    for s in before[before.index(assignment) + 1:]:
        parents = {child: node for node in _statement_nodes(s) for child in ast.iter_child_nodes(node)}
        for node, parent in parents.items():
            if not _name(node, variable):
                continue
            if isinstance(parent, ast.Attribute) and parent.value is node:
                if ((parent.attr == field and not isinstance(parent.ctx, ast.Load)) or parent.attr.startswith('_')
                        or isinstance(parents.get(parent), ast.Call) and parents[parent].func is parent):
                    return False
            elif not (isinstance(parent, ast.Call) and _readonly_call(parent, variable, entry, module_body)):
                return False
    return True


def _bound_expression(tree, loop):
    before = tree.body[:tree.body.index(loop)]
    iterator = loop.iter
    if isinstance(iterator, ast.Name):
        assigned = _assignments(before, iterator.id)
        if len(assigned) != 1 or len(_bindings(before, iterator.id)) != 1:
            return None
        if any(_name(n, iterator.id) for s in before[before.index(assigned[0]) + 1:] for n in _statement_nodes(s)):
            return None  # An iterator used before this loop may be partly consumed.
        before = before[:before.index(assigned[0])]
        iterator = assigned[0].value
    if isinstance(iterator, ast.Call) and _name(iterator.func, 'tqdm'):
        imports = [s for s in before if isinstance(s, ast.ImportFrom) and s.module == 'tqdm'
                   and any(a.name == 'tqdm' and not a.asname for a in s.names)]
        if len(imports) != 1 or len(_bindings(before, 'tqdm')) != 1 or len(iterator.args) != 1:
            return None
        iterator = iterator.args[0]
    if (not isinstance(iterator, ast.Call) or not _name(iterator.func, 'range') or iterator.keywords
            or len(iterator.args) != 1 or _bindings(before, 'range')):
        return None
    stop = iterator.args[0]
    if isinstance(stop, ast.Attribute) and isinstance(stop.value, ast.Name):
        return before, stop


def _published_series(tree, loop, selections, stop):
    """The final iteration statement fills its own slot with the inner selected score."""
    last = loop.body[-1]
    if not (isinstance(last, ast.Assign) and len(last.targets) == 1
            and isinstance(last.targets[0], ast.Subscript) and isinstance(last.targets[0].value, ast.Name)
            and _name(last.targets[0].slice, loop.target.id) and isinstance(last.value, ast.Name)):
        return False
    slot = last.targets[0].value.id
    before = tree.body[:tree.body.index(loop)]
    buffers = _assignments(before, slot)
    if len(buffers) != 1 or len(_bindings(before, slot)) != 1 or buffers[0].lineno >= stop.lineno:
        return False
    allocation = buffers[0].value
    if (not isinstance(allocation, ast.Call) or not _attribute(allocation.func, 'np', 'zeros')
            or len(allocation.args) != 1 or ast.dump(allocation.args[0]) != ast.dump(stop)
            or any(_name(n, slot) for s in before[before.index(buffers[0]) + 1:] + loop.body
                   for n in _statement_nodes(s) if n is not last.targets[0].value)):
        return False
    selected = [s for s in selections if s['loop_line'] == loop.lineno
                and s['scope']['selection']['result'] == last.value.id]
    if len(selected) != 1:
        return False
    start = selected[0]['selection_start']
    if not any(isinstance(s, ast.For) and s.lineno < start <= s.end_lineno for s in loop.body):
        return False
    # A later assignment to this result, an early exit, or another assignment
    # to the repetition counter would decouple the mean from the loop length.
    for s in loop.body:
        if _bindings([s], loop.target.id):
            return False
        for node in owned_nodes(s):
            if (_name(node, last.value.id) and isinstance(node.ctx, ast.Store) and node.lineno > start
                    or isinstance(node, (ast.Break, ast.Continue)) and not any(
                        isinstance(inner, (ast.For, ast.While)) and inner.lineno < node.lineno <= inner.end_lineno
                        for inner in loop.body)):
                return False
    after = tree.body[tree.body.index(loop) + 1:]
    if (not after or not isinstance(after[0], ast.Expr) or not isinstance(after[0].value, ast.Call)
            or not _name(after[0].value.func, 'print')):
        return False
    return any(isinstance(arg, ast.Call) and _attribute(arg.func, 'np', 'mean') and len(arg.args) == 1
               and _name(arg.args[0], slot) and not arg.keywords for arg in after[0].value.args)


def direct_series_bound(files, path, parameters):
    """Return only an evidenced argparse repetition count. Unsupported loops add no constraint."""
    if path not in files or not path.endswith('.py') or not any(d.get('type') == 'int' for d in parameters.values()):
        return None
    try:
        return _match_series(files, path, parameters)
    except (SyntaxError, RecursionError, ValueError):
        # Older Python syntax, excessively nested ASTs or a non-standalone
        # argparse excerpt cannot establish this optional source constraint.
        return None


def _match_series(files, path, parameters):
    tree = ast.parse(files[path]['text'])
    selections = None
    parsed_modules = {}

    def module_body(name):
        module_path = (name or '').replace('.', '/') + '.py'
        if module_path not in parsed_modules:
            source = files.get(module_path)
            parsed_modules[module_path] = ast.parse(source['text']).body if source else None
        return parsed_modules[module_path]

    matches = []
    for loop in tree.body:
        if not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name) or loop.orelse:
            continue
        bound = _bound_expression(tree, loop)
        if bound is None:
            continue
        before, stop = bound
        declaration = parameters.get(stop.attr) or {}
        if (declaration.get('type') != 'int' or type(declaration.get('value')) is not int
                or declaration.get('source', {}).get('path') != path):
            continue
        if selections is None:
            selections = [s for s in discover_native_selections({path: files[path]}) if 'loop_counter' in s['scope']
                          and 'function' not in s['scope']]
        through_loop = tree.body[:tree.body.index(loop) + 1]
        if (_published_series(tree, loop, selections, stop) and _namespace_bound(tree, before, stop, declaration, module_body)
                and _reviewed_imports(through_loop, module_body)):
            matches.append((stop.attr, declaration['value'], loop.lineno))
    if len(matches) == 1:
        return matches[0]
