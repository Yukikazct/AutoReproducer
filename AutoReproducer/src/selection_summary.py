"""Trace a native validation selection through a tensor mean to its printed unit."""
import ast
import re


def _assigned(body):
    for node in body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            yield target, node.value
        elif (isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple)
              and len(target.elts) == len(node.value.elts)):
            yield from zip(target.elts, node.value.elts)


def _called(expr, name, count):
    return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id == name and len(expr.args) == count and not expr.keywords)


def _printed_mean(tree, body, label):
    # Resolve a unique f-string field. No author code is imported or evaluated.
    if sum(isinstance(n, ast.Constant) and isinstance(n.value, str)
           and label in n.value for n in ast.walk(tree)) != 1:
        return None
    for stmt in body:
        if not isinstance(stmt, ast.Expr) or not _called(stmt.value, 'print', 1):
            continue
        text = stmt.value.args[0]
        if not isinstance(text, ast.JoinedStr):
            continue
        for prefix, field in zip(text.values, text.values[1:]):
            if not (isinstance(prefix, ast.Constant) and isinstance(prefix.value, str)
                    and re.search(re.escape(label) + r'\s*[:=]?\s*$', prefix.value)
                    and isinstance(field, ast.FormattedValue) and field.conversion == -1):
                continue
            if field.format_spec is not None and not (
                    len(field.format_spec.values) == 1 and isinstance(field.format_spec.values[0], ast.Constant)
                    and re.fullmatch(r'\.\d{1,2}f', field.format_spec.values[0].value)):
                return None
            expr = field.value
            scaled = (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult)
                      and isinstance(expr.right, ast.Constant) and expr.right.value == 100)
            if scaled:
                expr = expr.left
            if _called(expr, 'float', 1):
                expr = expr.args[0]
            if (isinstance(expr, ast.Call) and not expr.args and not expr.keywords
                    and isinstance(expr.func, ast.Attribute) and expr.func.attr == 'mean'
                    and isinstance(expr.func.value, ast.Name)):
                return expr.func.value, scaled, stmt
    return None


def selection_mean_unit(tree, container, binding, selection, label):
    """Establish the scale relative to the independently cross-checked per-run result."""
    loops = [n for n in container.body if isinstance(n, ast.For) and n.lineno == binding['loop_line']]
    if len(loops) != 1 or loops[0].orelse:
        return None
    loop = loops[0]
    i = container.body.index(loop)
    before, after = container.body[:i], container.body[i + 1:]
    found = _printed_mean(tree, after, label)
    if not found:
        return None
    operand, scaled, printer = found
    imports = [a for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == 'torch' and not n.level
               for a in n.names if a.name == 'tensor' and not a.asname]
    if len(imports) != 1:
        return None
    nodes = list(ast.walk(container))
    if any((isinstance(n, ast.Name) and n.id in ('tensor', 'float', 'print') and not isinstance(n.ctx, ast.Load))
           or (isinstance(n, ast.arg) and n.arg in ('tensor', 'float', 'print')) for n in ast.walk(tree)):
        return None
    reductions = [(t, expr.args[0]) for t, expr in _assigned(after[:after.index(printer)])
                  if isinstance(t, ast.Name) and t.id == operand.id and _called(expr, 'tensor', 1)
                  and isinstance(expr.args[0], ast.Name)]
    if len(reductions) != 1:
        return None
    target, collection = reductions[0]
    initial = [t for t, v in _assigned(before) if isinstance(t, ast.Name) and t.id == collection.id
               and isinstance(v, ast.List) and not v.elts]
    appends = [n.value for n in loop.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
               and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'append'
               and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == collection.id
               and not n.value.keywords and len(n.value.args) == 1 and isinstance(n.value.args[0], ast.Name)
               and n.value.args[0].id == selection['result'] and n.lineno > binding['selection_end']]
    if len(initial) != 1 or len(appends) != 1 or target.id == collection.id:
        return None
    allowed = {initial[0], appends[0].func.value, collection, target, operand}
    for n in nodes:
        if not isinstance(n, ast.Name):
            continue
        if (n.id == selection['result'] and not isinstance(n.ctx, ast.Load)
                and binding['selection_end'] < n.lineno <= appends[0].lineno):
            return None
        if n.id == collection.id and n not in allowed:
            return None
        if n.id == target.id and target.lineno <= n.lineno < printer.lineno and n not in allowed:
            return None
    if scaled:
        return 'percent' if selection['result_unit'] == 'fraction' else None
    return selection['result_unit']
