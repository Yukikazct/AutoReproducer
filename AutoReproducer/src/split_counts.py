"""Source-bound test-count derivation for reviewed stratified split recipes."""
import ast
from copy import deepcopy
import math
from pathlib import PurePosixPath


# Match the entire original algorithms, not isolated numbers or code fragments.
RATE_BODY = '''
dense_split = DENSE
sparse_split = SPARSE
if split == "dense":
    u_split = dense_split
elif split == "sparse":
    u_split = sparse_split
else:
    raise NotImplementedError("split is dense or sparse")
percls_trn = int(round(u_split[0] * len(data.y) / data.num_classes))
val_lb = int(round(u_split[1] * len(data.y)))
train_mask, val_mask, test_mask = du.SAMPLER(data, data.num_classes, percls_trn, val_lb)
dev = data.x.device
mask = torch.empty((data.x.shape[0]), dtype=torch.int8, device=dev)
mask[train_mask] = 0
mask[val_mask] = 1
mask[test_mask] = 2
return mask
'''
SAMPLER_BODY = '''
indices = []
for i in range(num_classes):
    index = (data.y == i).nonzero().view(-1)
    index = index[torch.randperm(index.size(0), device=index.device)]
    indices.append(index)
train_index = torch.cat([i[:percls_trn] for i in indices], dim=0)
if Flag == 0:
    rest_index = torch.cat([i[percls_trn:] for i in indices], dim=0)
    rest_index = rest_index[torch.randperm(rest_index.size(0))]
    train_mask = index_to_mask(train_index, size=data.num_nodes)
    val_mask = index_to_mask(rest_index[:val_lb], size=data.num_nodes)
    test_mask = index_to_mask(rest_index[val_lb:], size=data.num_nodes)
else:
    val_index = torch.cat([i[percls_trn:percls_trn + val_lb] for i in indices], dim=0)
    rest_index = torch.cat([i[percls_trn + val_lb:] for i in indices], dim=0)
    rest_index = rest_index[torch.randperm(rest_index.size(0))]
    train_mask = index_to_mask(train_index, size=data.num_nodes)
    val_mask = index_to_mask(val_index, size=data.num_nodes)
    test_mask = index_to_mask(rest_index, size=data.num_nodes)
return train_mask, val_mask, test_mask
'''
MASK_BODY = '''
mask = torch.zeros(size, dtype=torch.bool, device=index.device)
mask[index] = 1
return mask
'''

MAIN_QUOTAS = '''
percls_trn = int(round(args.train_rate * len(data.y) / dataset.num_classes))
val_lb = int(round(args.val_rate * len(data.y)))
'''
CHOICE_BODY = '''
index = [i for i in range(0, data.y.shape[0])]
train_idx = []
rnd_state = np.random.RandomState(seed)
for c in range(num_classes):
    class_idx = np.where(data.y.cpu() == c)[0]
    if len(class_idx) < percls_trn:
        train_idx.extend(class_idx)
    else:
        train_idx.extend(rnd_state.choice(class_idx, percls_trn, replace=False))
rest_index = [i for i in index if i not in train_idx]
val_idx = rnd_state.choice(rest_index, val_lb, replace=False)
test_idx = [i for i in rest_index if i not in val_idx]
data.train_mask = index_to_mask(train_idx, size=data.num_nodes)
data.val_mask = index_to_mask(val_idx, size=data.num_nodes)
data.test_mask = index_to_mask(test_idx, size=data.num_nodes)
return data
'''
CHOICE_MASK_BODY = '''
mask = torch.zeros(size, dtype=torch.bool)
mask[index] = 1
return mask
'''


def _function(files, location):
    if (not isinstance(location, dict) or set(location) != {'path', 'function'}
            or location.get('path') not in files or not isinstance(location.get('function'), str)):
        raise ValueError('Split count needs a pinned source path and function')
    tree = ast.parse(files[location['path']]['text'])
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == location['function']]
    if (len(functions) != 1 or functions[0] not in tree.body
            or not isinstance(functions[0], ast.FunctionDef) or functions[0].decorator_list):
        raise ValueError('Split count source must be one undecorated top-level function')
    node = deepcopy(functions[0])
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
        if isinstance(node.body[0].value.value, str):
            node.body.pop(0)
    return node


def _body_dump(body):
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def _one(items, description):
    items = list(items)
    if len(items) != 1:
        raise ValueError('Seeded stratified split needs exactly one original ' + description)
    return items[0]


def _matches(node, expression):
    return ast.dump(node) == ast.dump(ast.parse(expression, mode='eval').body)


def _check_citations(files, references, path, nodes):
    """A function can span several overlapping selectable evidence excerpts."""
    file = files[path]
    source = file['text'].encode('utf-8')
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    covered = bytearray(len(source))
    for ref in references:
        if (ref.get('source') != 'repository' or ref.get('path') != path
                or ref.get('sha256') != file.get('sha256')):
            continue
        quote = ref['quote'].encode('utf-8')
        start = source.find(quote)
        if start >= 0 and source.find(quote, start + 1) < 0:
            covered[start:start + len(quote)] = b'1' * len(quote)
    for node in nodes:
        # CPython's AST columns are UTF-8 byte offsets. A copied snippet in a
        # comment or string elsewhere in the same file cannot cover this node.
        start = starts[node.lineno - 1] + node.col_offset
        end = starts[node.end_lineno - 1] + node.end_col_offset
        if not all(covered[start:end]):
            raise ValueError(f'Cite complete original split evidence at {path}:{node.lineno} '
                             'in capture.citations, including all overlapping repository excerpts')


def _signature(node, names, *, optional_seed=False):
    args = node.args
    if (args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or [item.arg for item in args.args] != names.split()
            or args.defaults and not (optional_seed and len(args.defaults) == 1
                and isinstance(args.defaults[0], ast.Constant) and type(args.defaults[0].value) is int)):
        raise ValueError('Unsupported original stratified split signature: ' + node.name)


def _check_sampler(files, references, location):
    path = location['path']
    sampler = _function(files, location)
    mask = _function(files, {'path': path, 'function': 'index_to_mask'})
    _signature(sampler, 'data num_classes percls_trn val_lb seed', optional_seed=True)
    _signature(mask, 'index size')
    if (_body_dump(sampler.body) != _body_dump(ast.parse(CHOICE_BODY).body)
            or _body_dump(mask.body) != _body_dump(ast.parse(CHOICE_MASK_BODY).body)):
        raise ValueError('Original sampler or mask differs from the complete RandomState.choice remainder recipe')
    tree = ast.parse(files[path]['text'])
    required = {'np': 'numpy', 'torch': 'torch'}
    protected = {*required, 'range', 'len', sampler.name, mask.name}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name
                if name in protected and required.pop(name, None) != alias.name:
                    raise ValueError('Original sampler import is shadowed')
        elif not isinstance(node, ast.FunctionDef) or node.name in protected - {sampler.name, mask.name}:
            raise ValueError('Unsupported bindings in the original sampler module')
    if required:
        raise ValueError('Original sampler requires direct NumPy and torch imports')
    _check_citations(files, references, path, [sampler, mask])


def _main_arguments(entry, source, main, parameters):
    """Bind every split option to the one parser actually invoked under __main__."""
    parser = main[0]
    if (not isinstance(parser, ast.Assign) or len(parser.targets) != 1
            or not isinstance(parser.targets[0], ast.Name)
            or not _matches(parser.value, 'argparse.ArgumentParser()')):
        raise ValueError('Original entrypoint needs a direct argparse parser')
    name = parser.targets[0].id
    parse = _one((s for s in main if isinstance(s, ast.Assign)
                  and _body_dump([s]) == _body_dump(ast.parse(f'args = {name}.parse_args()').body)),
                 'parse_args() call with unchanged argv')
    options = {}
    for statement in main[1:main.index(parse)]:
        call = getattr(statement, 'value', None)
        if (not isinstance(statement, ast.Expr) or not isinstance(call, ast.Call)
                or not _matches(call.func, name + '.add_argument') or len(call.args) != 1
                or not isinstance(call.args[0], ast.Constant) or type(call.args[0].value) is not str
                or not call.args[0].value.startswith('--')
                or any(k.arg not in {'help', 'choices', 'default', 'action', 'type', 'required'} for k in call.keywords)):
            raise ValueError('Split options require direct, unambiguous original argparse declarations')
        field = call.args[0].value[2:].replace('-', '_')
        definition = parameters.get(field, {})
        origin = definition.get('source', {})
        if (field in options or origin.get('path') != entry
                or origin.get('quote') != ast.get_source_segment(source, call)):
            raise ValueError('Split command is not bound to the actual parser: ' + field)
        options[field] = definition['value']
    if (any(type(options.get(field)) is not bool for field in ('full', 'semi_rnd'))
            or type(options.get('runs')) is not int or not 1 <= options['runs'] <= 100
            or type(options.get('dataset')) is not str):
        raise ValueError('Missing or ambiguous full/semi_rnd flags, dataset or repetition count')
    if not options['full'] and not options['semi_rnd']:
        raise ValueError('The selected author command does not use the random stratified split')
    return options, parse


def _rates(branch, options):
    if len(branch) != 2:
        raise ValueError('Original split mode must set both rates without extra statements')
    rates = []
    for statement, field in zip(branch, ('train_rate', 'val_rate')):
        if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                or ast.unparse(statement.targets[0]) != 'args.' + field):
            raise ValueError('Original train and validation rates must come from the selected branch')
        rate = (options.get(field) if _matches(statement.value, 'args.' + field)
                else ast.literal_eval(statement.value))
        if type(rate) not in (float, int) or not 0 < rate < 1:
            raise ValueError('Original rates must be finite positive fractions')
        rates.append(rate)
    if sum(rates) >= 1:
        raise ValueError('Split rates must leave a positive complete test remainder')
    return rates


def _guard_local_binding(body, name, allowed=None):
    """Protect a name only where it supplies the selected graph or repetition."""
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    named_bindings = (*definitions, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)

    def check(node):
        if node is allowed:
            return
        if (isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load)
                or isinstance(node, ast.alias) and (node.asname or node.name.split('.')[0]) == name
                or isinstance(node, named_bindings) and node.name == name
                or isinstance(node, ast.MatchMapping) and node.rest == name):
            raise ValueError('Original split binding is overwritten: ' + name)
        for child in ast.iter_child_nodes(node):
            # Comprehension targets are local, but := expressions in their
            # values and filters can still assign to the enclosing scope.
            if (isinstance(node, ast.comprehension) and child is node.target
                    or isinstance(node, definitions) and child in node.body
                    or isinstance(node, ast.Lambda) and child is node.body):
                continue
            check(child)

    for statement in body:
        check(statement)


def _sampler_dispatch(run, options):
    _signature(run, 'args dataset data Net percls_trn val_lb')
    choice = _one((s for s in run.body if isinstance(s, ast.If) and _matches(s.test, 'args.full')),
                  'random split dispatch in the captured function')
    _guard_local_binding(run.body[:run.body.index(choice)], 'data')
    if (len(choice.orelse) != 1 or not isinstance(choice.orelse[0], ast.If)
            or not _matches(choice.orelse[0].test, 'args.semi_rnd')):
        raise ValueError('Original split dispatch must use full then semi_rnd')
    selected = choice.body if options['full'] else choice.orelse[0].body
    if not options['full'] and len(selected) == 1 and isinstance(selected[0], ast.If):
        # Some datasets take a different, fixed-size citation split.
        guard = selected[0].test
        if (not isinstance(guard, ast.Compare) or len(guard.ops) != 1 or not isinstance(guard.ops[0], ast.In)
                or not _matches(guard.left, 'args.dataset') or not isinstance(guard.comparators[0], ast.List)):
            raise ValueError('Unsupported dataset-specific split dispatch')
        alternatives = ast.literal_eval(guard.comparators[0])
        if any(type(item) is not str for item in alternatives) or options['dataset'] in alternatives:
            raise ValueError('Selected dataset follows a different original split algorithm')
        selected = selected[0].orelse
    statement = _one(selected, 'selected sampler assignment')
    if (not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Call)
            or not isinstance(statement.value.func, ast.Name)):
        raise ValueError('The selected original split must be a direct sampler call')
    name = statement.value.func.id
    expected = f'data = {name}(data, dataset.num_classes, percls_trn, val_lb, args.seed)'
    if _body_dump(selected) != _body_dump(ast.parse(expected).body):
        raise ValueError('The selected sampler must receive the original dataset, quotas and run seed')
    return choice, name


def _repetitions(main, runs):
    loop = _one((s for s in main if isinstance(s, ast.For) and isinstance(s.target, ast.Name)
                 and any(_matches(s.iter, expr) for expr in ('range(args.runs)', 'tqdm(range(args.runs))'))
                 and any(isinstance(n, ast.Assign) and isinstance(n.value, ast.Subscript)
                         and ast.unparse(n.targets[0]) == 'args.seed' for n in s.body)),
                'ordered native repetition loop')
    _guard_local_binding(loop.body, loop.target.id)
    seed = _one((s for s in loop.body if isinstance(s, ast.Assign) and len(s.targets) == 1
                 and ast.unparse(s.targets[0]) == 'args.seed'), 'per-run seed')
    if (not isinstance(seed.value, ast.Subscript) or not isinstance(seed.value.value, ast.Name)
            or not _matches(seed.value.slice, loop.target.id)):
        raise ValueError('Original seeds must be indexed by the unchanged repetition counter')
    name = seed.value.value.id
    seeds = _one((s for s in main[:main.index(loop)] if isinstance(s, ast.Assign) and len(s.targets) == 1
                  and isinstance(s.targets[0], ast.Name) and s.targets[0].id == name), 'seed sequence')
    values = ast.literal_eval(seeds.value)
    if (type(values) not in (list, tuple) or not runs <= len(values) <= 100
            or any(type(value) is not int or not 0 <= value < 2**32 for value in values)):
        raise ValueError('Every original repetition needs its own source-backed RandomState seed')
    call = _one((s.value for s in loop.body[loop.body.index(seed) + 1:]
                 if isinstance(s, (ast.Assign, ast.Expr)) and isinstance(s.value, ast.Call)
                 and isinstance(s.value.func, ast.Name)
                 and any(_matches(s.value, f'{s.value.func.id}(args, dataset, {data}, Net, percls_trn, val_lb)')
                         for data in ('data', 'deepcopy(data)'))), 'seeded native run call with original quotas')
    if (any(isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(loop))
            or any(isinstance(n, ast.Name) and n.id == name and n not in (seeds.targets[0], seed.value.value)
                   for statement in main for n in ast.walk(statement))):
        raise ValueError('Original repetition order or literal seeds may have changed')
    return loop, seed, seeds, list(values[:runs]), call


def _guard_bindings(tree, guard, run, protected, allowed, scoped):
    # Reject additional assignments even in nested, conditionally executed blocks.
    parser = _one((a for n in tree.body[:tree.body.index(guard)] if isinstance(n, ast.Import)
                   for a in n.names if a.name == 'argparse' and a.asname is None), 'argparse import')
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and scoped.intersection(node.names):
            raise ValueError('Original split binding crosses scopes: ' + ', '.join(node.names))
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and not isinstance(node.ctx, ast.Load):
            root = node
            while isinstance(root, ast.Subscript):
                root = root.value
            if ast.unparse(root) in protected and node not in allowed:
                raise ValueError('Original split binding is overwritten: ' + ast.unparse(root))
        if isinstance(node, ast.alias) and (node.asname or node.name.split('.')[0]) in protected:
            if node is not parser and node not in allowed:
                raise ValueError('Original split import is shadowed: ' + node.name)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
                'setattr', 'delattr', 'exec', 'eval'}:
            raise ValueError('Dynamic entrypoint mutation cannot prove original split bindings')
        if isinstance(node, ast.Attribute) and ast.unparse(node) in ('sys.argv', 'sys.path'):
            raise ValueError('Original split command needs unchanged argv and imports')
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in protected - {run.name}:
            raise ValueError('Original split binding is shadowed: ' + node.name)


def _seeded_rule(files, entry, parameters, references):
    """Follow a guarded entrypoint through the selected run and its direct sampler."""
    source = files[entry]['text']
    tree = ast.parse(source)
    guard = _one((s for s in tree.body if isinstance(s, ast.If) and _matches(s.test, "__name__ == '__main__'")),
                 'top-level __main__ guard')
    main = guard.body
    options, parse = _main_arguments(entry, source, main, parameters)
    choice = _one((s for s in main if isinstance(s, ast.If) and _matches(s.test, 'args.full')),
                  'full/alternative rate branch')
    pos = main.index(choice)
    quotas = main[pos + 1:pos + 3]
    if _body_dump(quotas) != _body_dump(ast.parse(MAIN_QUOTAS).body):
        raise ValueError('Original split requires rounded per-class training and global validation quotas')
    rates = [_rates(branch, options) for branch in (choice.body, choice.orelse)]
    train, valid = rates[0 if options['full'] else 1]
    loop, seed, seeds, values, call = _repetitions(main, options['runs'])
    if not main.index(parse) < pos < main.index(loop):
        raise ValueError('Split quotas must be computed after parsing and before all repetitions')
    run = _function(files, {'path': entry, 'function': call.func.id})
    dispatch, name = _sampler_dispatch(run, options)
    dataset = _one((s for s in main[main.index(parse)+1:pos] if isinstance(s, ast.Assign)
                    and len(s.targets) == 1 and ast.unparse(s.targets[0]) == 'dataset'), 'original dataset')
    data = _one((s for s in main[main.index(dataset)+1:pos] if isinstance(s, ast.Assign)
                 and len(s.targets) == 1 and ast.unparse(s.targets[0]) == 'data'
                 and any(_matches(s.value, e) for e in ('dataset[0]', 'dataset[0].to(device)'))),
                'original full graph before computing split quotas')
    directive = _one((s for s in tree.body[:tree.body.index(guard)] if isinstance(s, ast.ImportFrom)
                      and not s.level and s.module and s.module.isidentifier()
                      and any(a.name == name and not a.asname for a in s.names)),
                     'direct sampler import from the entrypoint directory')
    path = (PurePosixPath(entry).parent / (directive.module + '.py')).as_posix()
    sampler = {'path': path, 'function': name}
    _check_sampler(files, references, sampler)
    protected = {'int', 'round', 'len', 'range', 'float', 'bool', 'argparse', 'args', 'args.seed',
                 'args.full', 'args.dataset', 'args.semi_rnd', 'args.train_rate', 'args.val_rate',
                 'args.runs', 'percls_trn', 'val_lb', 'dataset', 'dataset.num_classes', 'data.y',
                 'data.train_mask', 'data.val_mask', 'data.test_mask', run.name, name}
    alias = _one((a for a in directive.names if a.name == name), 'sampler import')
    allowed = {alias, parse.targets[0], seed.targets[0], dataset.targets[0],
               *(s.targets[0] for s in [*choice.body, *choice.orelse, *quotas])}
    _guard_local_binding(main, 'data', data.targets[0])
    scoped = {'data', loop.target.id}
    imports = [directive]
    if isinstance(call.args[2], ast.Call):
        copy_import, copier = _one(((s, a) for s in tree.body[:tree.body.index(guard)]
                                    if isinstance(s, ast.ImportFrom) and not s.level and s.module == 'copy'
                                    for a in s.names if a.name == 'deepcopy' and a.asname in (None, 'deepcopy')),
                                   'deepcopy import for the full graph')
        _guard_local_binding(tree.body, 'deepcopy', copier)
        scoped.add('deepcopy')
        imports.append(copy_import)
    _guard_bindings(tree, guard, run, protected, allowed, scoped)
    _check_citations(files, references, entry,
                     [*imports, *main[:main.index(parse)+1], dataset, data, choice, *quotas, seeds, loop, dispatch])
    rule = {'kind': 'stratified_remainder', 'mode': 'full' if options['full'] else 'semi_rnd',
            'rate_source': {'path': entry, 'function': '__main__'}, 'sampler_source': sampler}
    return rule, {'train_fraction': train, 'validation_fraction': valid, 'seeds': values}, run.name


def _entry(step):
    argv = step['argv']
    script = argv[2 if argv[1] == '-u' else 1]
    return (PurePosixPath(step.get('cwd', '.').replace('\\', '/')) / script.replace('\\', '/')).as_posix()


def seeded_split_hint(packet, excerpts=None, *, train=None, workspace=None):
    """Offer only a fully proven option for an already selected original command."""
    protocol = packet.get('experiment_protocol') or {}
    if not train and not protocol.get('effective_author_parameters'):
        return None
    files = packet['repository']['files']
    try:
        entry = _entry(train or protocol['implementation'])
        if 'percls_trn' not in files[entry]['text']:
            return None
        if train:
            from src.discovered_repository_plan import _effective_author_parameters
            parameters = _effective_author_parameters(packet, train, workspace)
        else:
            parameters = protocol['effective_author_parameters']
        if excerpts is None:
            from src.discovered_repository_plan import _planning_excerpts
            excerpts = _planning_excerpts(packet)
        refs = [{**ref, 'sha256': files[ref['path']]['sha256']} for ref in excerpts.values()
                if ref.get('source') == 'repository' and ref['path'].endswith('.py')]
        rule, derived, run = _seeded_rule(files, entry, parameters, refs)
    except (KeyError, ValueError, IndexError, TypeError, SyntaxError):
        return None
    return {'expected_test_samples': rule, 'expected_runs': len(derived['seeds']),
            'scope': {'path': entry, 'function': run}, 'labels': 'data.y', 'test_indices': 'data.test_mask',
            'required_evidence_ids': [key for key, ref in excerpts.items() if ref.get('source') == 'repository'
                                      and ref['path'] in (entry, rule['sampler_source']['path'])]}


_DECLARATION_FIELDS = ('kind', 'mode', 'rate_source', 'sampler_source')


def split_declaration(rule):
    """Recover the compiler input from a frozen rule, without trusting derived values.

    Replay must recompile this declaration against the pinned command and compare
    the result to the entire frozen rule. Keep proposal validation strict.
    """
    if (not isinstance(rule, dict) or rule.get('kind') != 'stratified_remainder'
            or rule.get('mode') not in ('dense', 'sparse', 'full', 'semi_rnd')):
        raise ValueError('Unsupported compiled stratified split rule')
    fields = {*_DECLARATION_FIELDS, 'train_fraction', 'validation_fraction'}
    if rule['mode'] in ('full', 'semi_rnd'):
        fields.add('seeds')
    if set(rule) != fields:
        raise ValueError('Compiled split fields differ from the selected stratified split schema')
    return {key: deepcopy(rule[key]) for key in _DECLARATION_FIELDS}


def compile_command_split(rule, packet, train, workspace, capture, references):
    """Recompile all derived values from the validated command, never from plan literals."""
    from src.discovered_repository_plan import _effective_author_parameters
    from src.author_values import selector_parts
    parameters = _effective_author_parameters(packet, train, workspace)
    files = packet['repository']['files']
    if rule.get('mode') not in ('full', 'semi_rnd'):
        return compile_split_rule(rule, files, selected_mode=parameters.get('split', {}).get('value'),
                                  references=references)
    entry = _entry(train)
    original, derived, run = _seeded_rule(files, entry, parameters, references)
    if rule != original:
        raise ValueError(f'Derived split must match the selected author command and import: {original}')
    scope = capture.get('scope') or {}
    if (not isinstance(scope, dict) or scope.get('function') != run or scope.get('path') != entry
            or 'loop_counter' in scope
            or capture.get('expected_runs') != len(derived['seeds'])):
        raise ValueError('Use every repetition of the original function ' + run + ' in ' + entry)
    for key, field in (('labels', 'y'), ('test_indices', 'test_mask')):
        selector = capture.get(key)
        if selector != 'data.' + field and selector_parts(selector) != ('data', [('attribute', field)]):
            raise ValueError('Original stratified split requires data.y and data.test_mask')
    return {**original, **derived}


def _cites_function(reference, path, wanted):
    if reference.get('path') != path:
        return False
    try:
        tree = ast.parse(reference['quote'])
    except (SyntaxError, KeyError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    body = body[1:]
            if _body_dump(body) == wanted:
                return True
    return False


def compile_split_rule(rule, files, *, selected_mode, references):
    if (not isinstance(rule, dict) or set(rule) != set(_DECLARATION_FIELDS)
            or rule.get('kind') != 'stratified_remainder'):
        raise ValueError('Derived test counts must use the source-bound stratified remainder schema')
    if rule['mode'] not in {'dense', 'sparse'} or selected_mode != rule['mode']:
        raise ValueError('Derived split mode must match the effective original author command')
    rate = _function(files, rule['rate_source'])
    sampler = _function(files, rule['sampler_source'])
    imports = ast.parse(files[rule['rate_source']['path']]['text']).body
    modules = [alias.name for node in imports if isinstance(node, ast.Import)
               for alias in node.names if alias.asname == 'du']
    if modules != [rule['sampler_source']['path'].removesuffix('.py').replace('/', '.')]:
        raise ValueError('Split sampler must be the actual source module imported by the rate function')
    mask = _function(files, {'path': rule['sampler_source']['path'], 'function': 'index_to_mask'})
    if [arg.arg for arg in mask.args.args] != ['index', 'size'] or _body_dump(mask.body) != _body_dump(ast.parse(MASK_BODY).body):
        raise ValueError('Original split mask helper does not preserve the complete author indices')
    for location, node in ((rule['rate_source'], rate), (rule['sampler_source'], sampler)):
        wanted = _body_dump(node.body)
        if not any(_cites_function(ref, location['path'], wanted) for ref in references):
            raise ValueError('Derived counts require citations containing each complete original split function')
    if [arg.arg for arg in rate.args.args] != ['data', 'split'] or rate.args.kwonlyargs or rate.args.vararg or rate.args.kwarg:
        raise ValueError('Unsupported split-rate signature')
    rates = {}
    for name in ('dense_split', 'sparse_split'):
        assignments = [node for node in rate.body if isinstance(node, ast.Assign)
                       and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name]
        if len(assignments) != 1:
            raise ValueError('Split rates must be literal original assignments')
        rates[name] = ast.literal_eval(assignments[0].value)
        if (not isinstance(rates[name], list) or len(rates[name]) != 2
                or any(type(value) not in (float, int) or not math.isfinite(value) or not 0 < value < 1
                       for value in rates[name]) or sum(rates[name]) >= 1):
            raise ValueError('Split rates must leave a positive complete test remainder')
    expected = RATE_BODY.replace('DENSE', repr(rates['dense_split'])).replace('SPARSE', repr(rates['sparse_split']))
    expected = expected.replace('SAMPLER', rule['sampler_source']['function'])
    if _body_dump(rate.body) != _body_dump(ast.parse(expected).body):
        raise ValueError('Author split-rate computation differs from the reviewed complete recipe')
    if ([arg.arg for arg in sampler.args.args] != ['data', 'num_classes', 'percls_trn', 'val_lb', 'Flag']
            or sampler.args.kwonlyargs or sampler.args.vararg or sampler.args.kwarg
            or not sampler.args.defaults or ast.literal_eval(sampler.args.defaults[-1]) != 0
            or _body_dump(sampler.body) != _body_dump(ast.parse(SAMPLER_BODY).body)):
        raise ValueError('Author stratified sampler differs from the reviewed complete remainder recipe')
    train, valid = rates[rule['mode'] + '_split']
    return {**deepcopy(rule), 'train_fraction': train, 'validation_fraction': valid}


def expected_from_census(rule, census):
    """Count from all original labels, independently of the selected test mask."""
    if (not isinstance(census, list) or not census or len(census) > 100000
            or any(type(count) is not int or not 0 < count <= 10000000 for count in census)):
        raise ValueError('Derived counts need a complete contiguous-class label census')
    total, classes = sum(census), len(census)
    per_class = round(rule['train_fraction'] * total / classes)
    validation = round(rule['validation_fraction'] * total)
    # Short classes exhaust their actual population, as the author's slices do.
    remaining = total - sum(min(count, per_class) for count in census)
    expected = max(0, remaining - validation)
    if not 0 < expected <= 10000000:
        raise ValueError('The source-derived split has no valid complete test set')
    return expected
