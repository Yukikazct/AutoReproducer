"""Bind a narrow full-graph classification study to the selected author's actual Python source."""
import ast

from src.author_epoch_workload import _bindings, _frozen_text, _single, author_epoch_workload


def _pure_accuracy_binding(tree, packet, workspace):
    declarations = [n for n in tree.body if isinstance(n, ast.ImportFrom)
                    and any(a.name == 'accuracy' and a.asname is None for a in n.names)]
    ref = _single(declarations)
    if not ref or not ref.module:
        return None
    path = ref.module.replace('.', '/') + '.py'
    source = _frozen_text(packet, workspace, path)
    if not source:
        return None
    helper = _single(n for n in ast.parse(source['text']).body if isinstance(n, ast.FunctionDef) and n.name == 'accuracy')
    if not helper or helper.decorator_list or len(helper.args.args) != 2:
        return None
    available = {a.arg for a in helper.args.args}
    for stmt in helper.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target = stmt.targets[0].id
        elif isinstance(stmt, ast.Return):
            target = None
        else:
            return None
        for node in ast.walk(stmt.value):
            if isinstance(node, ast.Name) and node.id not in available | {'len'}:
                return None
            if isinstance(node, ast.Call) and (
                    node.keywords or not (isinstance(node.func, ast.Attribute) and node.func.attr in
                    {'max','argmax','type_as','double','float','eq','sum','mean'} or ast.unparse(node.func) == 'len')):
                return None
            if not isinstance(node, (ast.Name, ast.Load, ast.Call, ast.Subscript, ast.Attribute, ast.Constant,
                                     ast.BinOp, ast.Div)):
                return None
        if target:
            available.add(target)
    return {'path': path, 'line': helper.lineno, 'sha256': source['sha256']}


def _loss(tree, index):
    matches = []
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            continue
        call = stmt.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr in {'nll_loss', 'cross_entropy'} and len(call.args) == 2 and not call.keywords):
            continue
        pred, labels = call.args
        if all(isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)
               and isinstance(arg.slice, ast.Name) and arg.slice.id == index for arg in (pred, labels)):
            matches.append((stmt.targets[0].id, pred.value.id, labels.value.id, stmt.lineno, call.func.attr))
    return _single(matches)


def _arg(tree, parser, flag, typ):
    calls = [stmt.value for stmt in tree.body if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
             and ast.unparse(stmt.value.func) == parser + '.add_argument' and len(stmt.value.args) == 1
             and isinstance(stmt.value.args[0], ast.Constant) and stmt.value.args[0].value == '--' + flag]
    call = _single(calls)
    if call:
        kw = {item.arg: item.value for item in call.keywords}
        value = kw.get('default')
        if (set(kw) <= {'type', 'default', 'help'} and isinstance(kw.get('type'), ast.Name)
                and kw['type'].id == typ.__name__ and isinstance(value, ast.Constant)
                and type(value.value) is typ):
            return value.value, call.lineno


def _terminal_evaluation(tree, loop, call, parents):
    """Only the bound test and simple final console summaries may follow training."""
    node = parents[call]
    direct = node
    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'print' and not node.keywords and all(
            arg is call or isinstance(arg, ast.Constant) for arg in node.args):
        direct = parents[node]
    tail = tree.body[tree.body.index(loop) + 1:]
    if direct not in tail or not isinstance(direct, (ast.Expr, ast.Assign)):
        return False
    result_name = None
    if isinstance(direct, ast.Assign):
        if direct.value is not call or len(direct.targets) != 1 or not isinstance(direct.targets[0], ast.Name):
            return False
        result_name = direct.targets[0].id
    nodes = list(ast.walk(tree))
    if _bindings(nodes, 'print'):
        return False
    # The public PyGCN command prints elapsed wall time between training and evaluation.
    timers = {s.targets[0].id for s in tree.body[:tree.body.index(loop)] if isinstance(s, ast.Assign)
              and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and ast.unparse(s.value) == 'time.time()'
              and _bindings(nodes, s.targets[0].id) == [s.targets[0]]}
    imported_time = _single(_bindings(nodes, 'time'))
    if not isinstance(imported_time, ast.alias) or imported_time.name != 'time' or not isinstance(parents[imported_time], ast.Import):
        timers.clear()
    for stmt in tail:
        if stmt is direct:
            continue
        if (not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call)
                or ast.unparse(stmt.value.func) != 'print' or stmt.value.keywords):
            return False
        for arg in stmt.value.args:
            if isinstance(arg, ast.Constant) or (
                    stmt.lineno > direct.end_lineno and isinstance(arg, ast.Name) and arg.id == result_name):
                continue
            if not (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == 'format'
                    and isinstance(arg.func.value, ast.Constant) and isinstance(arg.func.value.value, str)
                    and not arg.keywords and len(arg.args) == 1 and isinstance(arg.args[0], ast.BinOp)
                    and isinstance(arg.args[0].op, ast.Sub) and ast.unparse(arg.args[0].left) == 'time.time()'
                    and isinstance(arg.args[0].right, ast.Name) and arg.args[0].right.id in timers):
                return False
    return True


def author_study_contract(plan, packet, workspace):
    steps = plan.get('steps') or []
    if (len(steps) != 1 or steps[0].get('kind') != 'train' or (plan.get('capture') or {}).get('kind') != 'author_process'
            or plan['repository'].get('revision') != packet.get('repository', {}).get('revision')):
        return None
    workload = author_epoch_workload(steps[0], packet, workspace)
    if not workload:
        return None
    source = workload[1]
    frozen = _frozen_text(packet, workspace, source['path'])
    if not frozen:
        return None
    tree = ast.parse(frozen['text'])
    loop = next(stmt for stmt in tree.body if isinstance(stmt, ast.For) and stmt.lineno == source['line'])
    # The supported study uses the same validation-loss selection as the author.
    call_stmt = next(stmt for stmt in loop.body if stmt.lineno == source['train_call_line'])
    final_epoch = isinstance(call_stmt, ast.Expr) and loop.body == [call_stmt]
    if not final_epoch and not (isinstance(call_stmt, ast.Assign) and len(call_stmt.targets) == 1
                                and isinstance(call_stmt.targets[0], ast.Name)):
        return None
    helper = next(stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef) and stmt.name == call_stmt.value.func.id)
    train, val = _loss(helper, 'idx_train'), _loss(helper, 'idx_val')
    if not train or not val or train[1:3] != val[1:3]:
        return None
    returns = [stmt.value for stmt in ast.walk(helper) if isinstance(stmt, ast.Return)]
    if (final_epoch and returns or not final_epoch and (
            len(returns) != 1 or not isinstance(returns[0], ast.Name) or returns[0].id != val[0])):
        return None
    if not any(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
               and ast.unparse(stmt.value.func) == train[0] + '.backward' for stmt in helper.body):
        return None
    tail = loop.body[loop.body.index(call_stmt) + 1:]
    best = None
    if not final_epoch:
        if len(tail) != 1 or not isinstance(tail[0], ast.If) or tail[0].orelse:
            return None
        compare = tail[0].test
        if (not isinstance(compare, ast.Compare) or len(compare.ops) != 1 or not isinstance(compare.ops[0], ast.Lt)
                or ast.unparse(compare.left) != call_stmt.targets[0].id or not isinstance(compare.comparators[0], ast.Name)):
            return None
        best = compare.comparators[0].id
        if not any(isinstance(n, ast.Assign) and len(n.targets) == 1 and ast.unparse(n.targets[0]) == best
                   and ast.unparse(n.value) == call_stmt.targets[0].id for n in tail[0].body):
            return None
    # An author evaluation can mutate buffers, globals, the optimizer or RNG even if its return is only printed.
    # The study supports a direct terminal evaluation after training. Never run or replace an inline test call.
    test = _single(stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef) and stmt.name == 'test')
    test_loss = _loss(test, 'idx_test') if test else None
    if not test_loss or test.decorator_list or test_loss[2] != val[2] or any(
            isinstance(n, (ast.Global, ast.Nonlocal, ast.AugAssign, ast.Delete))
            or isinstance(n, ast.Assign) and any(not isinstance(t, ast.Name) for t in n.targets)
            for n in ast.walk(test)):
        return None
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    test_nodes = set(ast.walk(test))
    test_reads = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == 'idx_test'
                  and isinstance(n.ctx, ast.Load) and n not in test_nodes]
    for n in test_reads:
        attr = parents[n]
        call = parents.get(attr)
        dest = parents.get(call)
        if not (isinstance(attr, ast.Attribute) and attr.attr == 'cuda' and isinstance(call, ast.Call)
                and isinstance(dest, ast.Assign) and len(dest.targets) == 1 and ast.unparse(dest.targets[0]) == 'idx_test'):
            return None
    use = _single(n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == 'test')
    call = parents.get(use)
    if not isinstance(call, ast.Call) or call.func is not use or call.args or call.keywords:
        return None
    if not _terminal_evaluation(tree, loop, call, parents):
        return None
    # Bind all accesses to the label tensor inside training to the declared train or validation split.
    for n in ast.walk(helper):
        if isinstance(n, ast.Name) and n.id == train[2]:
            subscript = parents[n]
            if (not isinstance(subscript, ast.Subscript) or not isinstance(subscript.ctx, ast.Load)
                    or ast.unparse(subscript.slice) not in {'idx_train', 'idx_val'}):
                return None
    bound = loop.iter.args[0]
    if not isinstance(bound, ast.Attribute) or not isinstance(bound.value, ast.Name):
        return None
    namespace = bound.value.id
    parse = _single(stmt.value for stmt in tree.body if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and ast.unparse(stmt.targets[0]) == namespace and isinstance(stmt.value, ast.Call))
    if not parse or not isinstance(parse.func, ast.Attribute) or not isinstance(parse.func.value, ast.Name):
        return None
    lr = _arg(tree, parse.func.value.id, 'lr', float)
    seed = _arg(tree, parse.func.value.id, 'seed', int)
    if not lr or not 0 < lr[0] <= 1 or not seed:
        return None
    if any(isinstance(n, ast.Attribute) and ast.unparse(n.value) == namespace and n.attr in {'lr','seed'}
           and not isinstance(n.ctx, ast.Load) for n in ast.walk(tree)):
        return None
    rng = _single(n for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                  and ast.unparse(n.value) == f'torch.manual_seed({namespace}.seed)')
    setters = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr in {'manual_seed', 'manual_seed_all', 'set_rng_state'}]
    update = next(n for n in ast.walk(helper) if isinstance(n, ast.Call) and n.lineno == source['optimizer_step_line']
                  and isinstance(n.func, ast.Attribute) and n.func.attr == 'step')
    ctor = _single(s.value for s in tree.body if isinstance(s, ast.Assign) and len(s.targets) == 1
                   and ast.unparse(s.targets[0]) == ast.unparse(update.func.value) and isinstance(s.value, ast.Call))
    expected = {f'torch.manual_seed({namespace}.seed)', f'torch.cuda.manual_seed({namespace}.seed)',
                f'torch.cuda.manual_seed_all({namespace}.seed)'}
    if (not rng or any(ast.unparse(n) not in expected for n in setters) or not ctor
            or not any(k.arg == 'lr' and ast.unparse(k.value) == namespace + '.lr' for k in ctor.keywords)):
        return None
    parameters = ctor.args[0] if len(ctor.args) == 1 else None
    if not (isinstance(parameters, ast.Call) and isinstance(parameters.func, ast.Attribute)
            and parameters.func.attr == 'parameters' and isinstance(parameters.func.value, ast.Name)):
        return None
    model = parameters.func.value.id
    model_init = _single(n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                         and ast.unparse(n.targets[0]) == model)
    if not model_init or any(n.lineno >= model_init.lineno for n in setters) or model_init.lineno >= loop.lineno:
        return None
    def forwards(function, variable):
        assigns = [n for n in ast.walk(function) if isinstance(n, ast.Assign) and any(
            ast.unparse(t) == variable for t in n.targets)]
        if not assigns or any(not isinstance(n.value, ast.Call) or ast.unparse(n.value.func) != model
                              or not n.value.args or n.value.keywords or not all(isinstance(a, ast.Name)
                              for a in n.value.args) for n in assigns):
            return None
        return _single({tuple(a.id for a in n.value.args) for n in assigns})
    args = forwards(helper, val[1])
    test_forwards = [n for n in ast.walk(test) if isinstance(n, ast.Call) and ast.unparse(n.func) == model]
    if (not args or args != forwards(test, test_loss[1])
            or any(not isinstance(stmt, (ast.Assign, ast.Expr, ast.Return)) for stmt in test.body)
            or len(_bindings(ast.walk(test), test_loss[1])) != 1 or len(test_forwards) != 1
            or any(n.lineno > test_forwards[0].lineno for n in ast.walk(test) if isinstance(n, ast.Call)
                   and ast.unparse(n.func) == model + '.eval')):
        return None
    for function in (helper, test):
        nodes = list(ast.walk(function))
        if any(_bindings(nodes, name) for name in (model, *args, val[2], 'idx_train', 'idx_val', 'idx_test')):
            return None
    readonly = {'argmax', 'max', 'item', 'detach', 'cpu', 'float', 'double', 'mean', 'sum', 'eq', 'format'}
    accuracy = None
    for n in (n for n in ast.walk(test) if isinstance(n, ast.Call)):
        name = ast.unparse(n.func)
        if name in {model, model + '.eval', 'print', 'float', 'int', 'len'}:
            continue
        if name == 'accuracy':
            accuracy = _pure_accuracy_binding(tree, packet, workspace)
            if not accuracy:
                return None
            continue
        if not isinstance(n.func, ast.Attribute) or n.func.attr not in readonly | {test_loss[4]}:
            return None
        if n.keywords or n.func.attr == 'format' and not isinstance(n.func.value, ast.Constant):
            return None
    if any(isinstance(n, (ast.NamedExpr, ast.Lambda, ast.Yield, ast.YieldFrom, ast.ListComp, ast.DictComp,
                          ast.SetComp, ast.GeneratorExp)) for n in ast.walk(test)):
        return None
    # Keep the author's own terminal scalar sealed with the predictions for an independent check after selection.
    score_inputs = [test_loss[1] + '[idx_test]', val[2] + '[idx_test]']
    score = _single(n for n in test.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                    and ast.unparse(n.value.func) == 'accuracy' and not n.value.keywords
                    and [ast.unparse(a) for a in n.value.args] == score_inputs)
    score_name = None
    if score and len(score.targets) == 1 and len(_bindings(ast.walk(test), score.targets[0].id)) == 1:
        score_name = score.targets[0].id
    returns = [n for n in test.body if isinstance(n, ast.Return)]
    if returns:
        if len(returns) != 1 or returns[0] is not test.body[-1] or returns[0].value is None:
            return None
        expression = list(ast.walk(returns[0].value))
        reads = {ast.unparse(n) for n in expression if isinstance(n, (ast.Subscript, ast.Name))}
        if score_name not in reads and not set(score_inputs).issubset(reads):
            return None
        terminal_accuracy = {'source': 'return'}
    else:
        if not score_name:
            return None
        terminal_accuracy = {'source': 'local', 'name': score_name}
    return {'source': source, 'function': helper.name, 'function_line': helper.lineno, 'logits': val[1],
            'model': model, 'optimizer': ast.unparse(update.func.value), 'forward_inputs': list(args), 'labels': val[2],
            'validation_loss': val[0], 'best_validation_loss': best,
            'selection_line': loop.lineno if final_epoch else tail[0].lineno,
            'epoch_selection': 'last' if final_epoch else 'minimum_validation_loss', 'epoch_limit': workload[0],
            'test_function_line': test.lineno, 'terminal_test_line': call.lineno, 'test_logits': test_loss[1],
            'terminal_prediction_check': 'all_node_classes_match_selected_epoch', 'accuracy_helper': accuracy,
            'terminal_accuracy': terminal_accuracy,
            'train_loss_line': train[3], 'validation_loss_line': val[3], 'validation_loss_function': val[4],
            'test_loss_line': test_loss[3],
            'lr_line': lr[1], 'seed_line': seed[1], 'torch_seed_line': rng.lineno,
            'torch_seed_lines': [n.lineno for n in setters],
            'original_lr': lr[0], 'original_seed': seed[0], 'seeds': [2021, 2022],
            'search_space': {'lr': [lr[0] / 2, lr[0] * 2]}, 'parameter_policy': 'half_or_double_native_lr',
            'selection_split': 'idx_val', 'confirmation_split': 'idx_test', 'metric': 'accuracy',
            'heldout_access': 'original_terminal_test_in_each_trial',
            'confirmation_threshold': 'strictly_greater_on_both_seeds'}
