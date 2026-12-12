"""Detect affirmative label-restoration claims contradicted by a cited selection loop."""
import ast
from pathlib import PurePosixPath
import re

from src.author_series_bound import _bindings, _name
from src.native_loop import owned_nodes


_VAL = r'(?:validation|valid|val)[ -]+labels?\b'
_TRUE = r'(?:true|original|ground[ -]?truth|gold|saved|real)'
_RESTORED = re.compile(
    rf'\b(?:restor(?:e[sd]?|ing)|reinstat(?:e[sd]?|ing))\s+(?:the\s+)?(?:{_TRUE}\s+)?{_VAL}'
    rf'|\b{_VAL}\s+(?:(?:are|were|have been|then)\s+){{0,2}}(?:restored|reinstated)\b'
    r'|(?:恢复|还原)(?:了|为)?(?:原始|真实|真正的)?验证(?:集)?(?:的)?标签|验证(?:集)?标签(?:已|被)恢复', re.I)
_TRUE_SELECTION = re.compile(
    rf'\b(?:on|using|with|against|uses?)\s+(?:the\s+)?{_TRUE}\s+{_VAL}'
    r'|(?:使用|依据|基于|采用)(?:原始|真实)验证(?:集)?(?:的)?标签', re.I)
_LABEL_CONTEXT = re.compile(rf'\b{_VAL}|\bpseudo[ _-]?labels?\b|验证(?:集)?标签|伪标签', re.I)
_IMPLICIT_RESTORATION = re.compile(
    rf'\b(?:restor(?:e[sd]?|ing)|revert(?:s|ed|ing)?|reset(?:s|ting)?)\s+'
    rf'(?:back\s+)?(?:to\s+)?(?:the\s+)?{_TRUE}\s+labels?\b'
    r'|(?:恢复|还原|切换)(?:成|到|为|了)?(?:原始|真实|真正的)标签', re.I)
_UNCERTAIN = re.compile(
    r"\b(?:not|no|never|without|cannot|fails?|failed|attempts?|attempted|tries|tried|intended|would|may|might)\b"
    r"|n['’]t\b|未|没有|不|尝试|试图|无法|失败|可能|并非", re.I)


def _claims(text, criterion):
    label_context = _LABEL_CONTEXT.search(text)
    for clause in re.split(r'[;!?\n。；！？]|\.(?=\s|$)', text):
        if _UNCERTAIN.search(clause):
            continue
        if (_RESTORED.search(clause) or criterion and _TRUE_SELECTION.search(clause)
                or label_context and _IMPLICIT_RESTORATION.search(clause)):
            return True
    return False


def _target(stmt):
    return stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None


def _local_reader(tree, call, graph):
    """Accept a unique helper that reads the graph without forwarding or mutating it."""
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.keywords
            or not all(isinstance(a, ast.Name) for a in call.args)):
        return None
    bindings = _bindings(tree.body, call.func.id)
    if len(bindings) != 1 or not isinstance(bindings[0], ast.FunctionDef):
        return None
    fn = bindings[0]
    positions = [i for i, a in enumerate(call.args) if a.id == graph]
    if (fn.decorator_list or len(positions) != 1 or fn.args.posonlyargs or len(fn.args.args) != len(call.args)):
        return None
    local = fn.args.args[positions[0]].arg
    parents = {child: node for node in owned_nodes(fn) for child in ast.iter_child_nodes(node)}
    for node, parent in parents.items():
        if not _name(node, local):
            continue
        if not isinstance(parent, (ast.Subscript, ast.Attribute)) or not isinstance(parent.ctx, ast.Load):
            return None
        if isinstance(parent, ast.Attribute) and parent.attr == 'y':
            item = parents.get(parent)
            if not isinstance(item, ast.Subscript) or not isinstance(item.ctx, ast.Load):
                return None
            reader = parents.get(item)
            if (not isinstance(reader, ast.Call) or not isinstance(reader.func, ast.Attribute)
                    or reader.func.attr not in {'eq', 'nll_loss', 'cross_entropy'}):
                return None
    return fn, local


def _validation_loss(fn, graph, split):
    """Trace the selected split's mask, label read and loss in a returned metric map."""
    if not isinstance(fn.body[-1], ast.Return) or not isinstance(fn.body[-1].value, ast.Name):
        return None
    output = fn.body[-1].value.id
    for loop in fn.body:
        if (not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name)
                or not isinstance(loop.iter, (ast.List, ast.Tuple)) or len(loop.body) < 3
                or not any(isinstance(k, ast.Constant) and k.value == split for k in loop.iter.elts)):
            continue
        key = loop.target.id
        mask, loss = loop.body[:2]
        if not isinstance(_target(mask), ast.Name) or not isinstance(_target(loss), ast.Name):
            continue
        if ast.unparse(mask.value) != f"{graph}[f'{{{key}}}_mask']":
            continue
        wanted = f'{graph}.y[{_target(mask).id}]'
        call = loss.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == 'item' and not call.args and not call.keywords):
            call = call.func.value
        result = f"{output}[f'{{{key}}}_loss'] = {_target(loss).id}"
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr in {'nll_loss', 'cross_entropy'} and len(call.args) == 2
                and ast.unparse(call.args[1]) == wanted and not _bindings(loop.body[2:], _target(loss).id)
                and any(ast.unparse(s) == result for s in loop.body[2:])):
            return loss


def _mismatch(tree, runner, invocation, loop, saved):
    if (not isinstance(_target(saved), ast.Name) or not isinstance(saved.value, ast.Call)
            or not isinstance(saved.value.func, ast.Attribute) or saved.value.func.attr != 'clone'
            or saved.value.args or saved.value.keywords or len(loop.body) < 5):
        return None
    labels = saved.value.func.value
    if (not isinstance(labels, ast.Subscript) or not isinstance(labels.value, ast.Attribute)
            or labels.value.attr != 'y' or not isinstance(labels.value.value, ast.Name)
            or not isinstance(labels.slice, ast.Attribute) or labels.slice.attr not in {'val_mask', 'validation_mask'}):
        return None
    graph = labels.value.value.id
    split = labels.slice.attr.removesuffix('_mask')
    replace, train, restore, evaluate = loop.body[:4]
    wrong = _target(restore)
    parameters = [a.arg for a in runner.args.args]
    if (not _name(labels.slice.value, graph) or not isinstance(_target(replace), ast.Subscript)
            or ast.unparse(_target(replace)) != ast.unparse(labels) or not isinstance(replace.value, ast.Name)
            or replace.value.id not in parameters or replace.value.id == _target(saved).id
            or not isinstance(wrong, ast.Subscript) or not _name(wrong.value, graph)
            or ast.dump(wrong.slice) != ast.dump(labels.slice) or not _name(restore.value, _target(saved).id)
            or not isinstance(train, ast.Expr) or not isinstance(_target(evaluate), ast.Name)
            or not _local_reader(tree, train.value, graph)):
        return None
    replacement = replace.value.id
    if (not any(k.arg == replacement for k in invocation.keywords)
            and parameters.index(replacement) >= len(invocation.args)):
        return None
    # A local reassignment could reintroduce the original labels. Accept
    # only a direct conversion of the supplied argument into a device tensor.
    bindings = _bindings(runner.body, replacement)
    if bindings and not (len(bindings) == 1 and any(_target(s) is bindings[0] and re.fullmatch(
            rf'torch\.LongTensor\({re.escape(replacement)}\)\.to\(\w+\)', ast.unparse(s.value))
            for s in runner.body)):
        return None
    if any(_bindings(runner.body, call.func.id) or call.func.id in parameters
           for call in (train.value, evaluate.value) if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
        return None
    reader = _local_reader(tree, evaluate.value, graph)
    if not reader or not (loss := _validation_loss(*reader, split)):
        return None
    metric = f"{_target(evaluate).id}['{split}_loss']"
    selections = [s for s in loop.body[4:] if isinstance(s, ast.If) and isinstance(s.test, ast.Compare)
                  and len(s.test.ops) == 1 and isinstance(s.test.ops[0], (ast.Lt, ast.LtE))
                  and ast.unparse(s.test.left) == metric and isinstance(s.test.comparators[0], ast.Name)
                  and any(ast.unparse(item) == f'{s.test.comparators[0].id} = {metric}' for item in s.body)]
    if len(selections) == 1 and not _bindings(loop.body[4:loop.body.index(selections[0])], _target(evaluate).id):
        return replace, restore, evaluate, loss, selections[0].test


def _runners(files, entry, paths):
    """Resolve a direct entrypoint call or its uniquely imported local definition."""
    script = ast.parse(files[entry]['text'])
    statements = list(script.body)
    for guard in script.body:
        if isinstance(guard, ast.If) and ast.unparse(guard.test) == "__name__ == '__main__'":
            statements.extend(guard.body)
    calls = [s.value for s in statements if isinstance(s, (ast.Expr, ast.Assign))
             and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name)]
    for call in calls:
        name = call.func.id
        bindings = _bindings(script.body, name)
        if len(bindings) != 1 or bindings[0].lineno >= call.lineno:
            continue
        if isinstance(bindings[0], ast.FunctionDef) and bindings[0] in script.body:
            yield entry, script, bindings[0], call
            continue
        directive = next((s for s in script.body if isinstance(s, ast.ImportFrom) and bindings[0] in s.names), None)
        if not directive or directive.level or not directive.module:
            continue
        path = (PurePosixPath(entry).parent / (directive.module.replace('.', '/') + '.py')).as_posix()
        if path not in paths:
            continue
        tree = ast.parse(files[path]['text'])
        functions = _bindings(tree.body, bindings[0].name)
        if len(functions) == 1 and isinstance(functions[0], ast.FunctionDef) and functions[0] in tree.body:
            yield path, tree, functions[0], call


def _cited_loop(files, entry, refs):
    paths = {r['path'] for r in refs if r['source'] == 'repository'}
    if entry not in paths:
        return None
    matches = []
    for path, tree, runner, call in _runners(files, entry, paths):
        if runner.decorator_list or runner.args.posonlyargs:
            continue
        source = files[path]['text']
        quotes = [r['quote'] for r in refs if r.get('path') == path and r['source'] == 'repository']
        for outer in runner.body:
            if not isinstance(outer, ast.For):
                continue
            for saved, loop in zip(outer.body, outer.body[1:]):
                if not isinstance(loop, ast.For):
                    continue
                found = _mismatch(tree, runner, call, loop, saved)
                if found and all(any(ast.get_source_segment(source, n) in q for q in quotes) for n in (saved, *found)):
                    matches.append((path, *found))
    return matches[0] if len(matches) == 1 else None


def validation_label_conflict(payload, files, entry, citations):
    """Return a repairable diagnostic only for positively contradicted claims."""
    selection = payload['model_selection']
    if selection['policy'] != 'best_validation' or entry not in files:
        return None
    fields = (('dataset', 'split'), ('dataset', 'preprocessing'), ('training', 'description'),
              ('model_selection', 'criterion'), ('model_selection', 'evaluation_weights'))
    claims = [f'{section}.{field}' for section, field in fields
              if _claims(payload[section][field], field == 'criterion')]
    if not claims:
        return None
    refs = [citations[key] for field in ('dataset', 'training', 'model_selection', 'implementation')
            for key in payload[field]['citations']]
    try:
        found = _cited_loop(files, entry, refs)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not found:
        return None
    path, replace, restore, evaluate, loss, selection = found
    return (f"Correct {', '.join(claims)} against the selected author source {path}. "
            f"Line {replace.lineno} assigns {ast.unparse(replace)}. Line {restore.lineno} assigns "
            f"{ast.unparse(restore)} to a different target before evaluation at line {evaluate.lineno}. "
            f"The validation loss at line {loss.lineno} reads {ast.unparse(_target(replace).value)} for selection "
            f"at line {selection.lineno}. The saved labels were never written back to {ast.unparse(_target(replace))}. "
            "Describe how validation uses replacement labels (pseudo-labels where evidenced). Remove every claim "
            "of restored true labels from dataset.split, dataset.preprocessing, training and model_selection. "
            "Preserve the author code and use conflict or insufficient if paper alignment cannot be established.")
