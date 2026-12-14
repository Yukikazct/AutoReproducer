"""Bind terminal metric rows to the author's print, reductions and observed samples."""
import ast
import math
import re
import statistics

from src.author_series_summary import _matches_precision, _numpy_operand, _printed_fields, author_output_end
from src.metric_keys import norm_metric_key
from src.native_loop import owned_nodes
from src.runtime_metrics import METRICS_MARKER


def _header(statement):
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
        return None
    args = statement.value.args
    if len(args) != 1 or not isinstance(args[0], ast.Call) or not isinstance(args[0].func, ast.Attribute):
        return None
    literal = args[0].func.value
    if isinstance(literal, ast.Constant) and isinstance(literal.value, str) and '\n' in literal.value:
        return literal.value.split('\n', 1)[0]
    return None


def _reduction(field, operation, definitions, aliases):
    # Multiplication by 100 on a bounded classification score expresses percent.
    if not isinstance(field, ast.BinOp) or not isinstance(field.op, ast.Mult):
        return None
    factor, variable = field.left, field.right
    if isinstance(variable, ast.Constant):
        factor, variable = variable, factor
    if not (isinstance(factor, ast.Constant) and factor.value == 100 and isinstance(variable, ast.Name)):
        return None
    value = definitions.get(variable.id)
    rounding = 0
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == 'round'
            and not value.keywords and len(value.args) == 2 and isinstance(value.args[1], ast.Constant)
            and type(value.args[1].value) is int and 0 <= value.args[1].value <= 15):
        rounding = .5 * 10 ** -value.args[1].value
        value = value.args[0]
    operand = _numpy_operand(value, operation, aliases)
    collection = _numpy_operand(definitions.get(operand.id), 'array', aliases) if operand else None
    return (collection.id, rounding) if collection else None


def _sample_print(scope, header, collections, arrays):
    candidates = []
    for loop in (n for n in owned_nodes(scope) if isinstance(n, ast.For)):
        for i, statement in enumerate(loop.body):
            if _header(statement) != header:
                continue
            template = _printed_fields(statement)
            if (not template or len(template[1]) != len(collections)
                    or not all(isinstance(field, ast.Name) for field in template[1])):
                continue
            appended = []
            targets = []
            for after in loop.body[i + 1:i + 1 + len(collections)]:
                call = after.value if isinstance(after, ast.Expr) else None
                if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                        or call.func.attr != 'append' or len(call.args) != 1 or call.keywords):
                    break
                target = call.func.value
                if isinstance(target, ast.Subscript):
                    target = target.value
                if isinstance(target, ast.Name):
                    appended.append((target.id, ast.dump(call.args[0])))
                    targets.append(target)
            if appended == list(zip(collections, map(ast.dump, template[1]))):
                candidates.append((template, statement.lineno, targets))
    if len(candidates) != 1:
        return None
    template, line, targets = candidates[0]
    initializers = {}
    for prior in scope.body:
        if not (isinstance(prior, ast.Assign) and len(prior.targets) == 1
                and isinstance(prior.targets[0], ast.Name) and prior.targets[0].id in collections):
            continue
        target, value = prior.targets[0], prior.value
        empty = value.elt if isinstance(value, ast.ListComp) else value
        if (not isinstance(empty, ast.List) or empty.elts or target.id in initializers
                or prior.lineno >= line):
            return None
        initializers[target.id] = target
    uses = {n for n in owned_nodes(scope) if isinstance(n, ast.Name) and n.id in collections}
    if set(initializers) != set(collections) or uses != {*targets, *arrays, *initializers.values()}:
        return None
    return template, line


def _bind(scope, index, header, names, lines, start, aliases, path, sha256):
    statement = scope.body[index]
    summary = _printed_fields(statement)
    if not summary or len(summary[1]) != 2 * len(names):
        return []
    block = '\n'.join(lines[start:start + 1 + len(names)])
    matched = summary[0].fullmatch(block)
    if not matched:
        return []
    definitions = {}
    for prior in reversed(scope.body[:index]):
        if not (isinstance(prior, ast.Assign) and len(prior.targets) == 1 and isinstance(prior.targets[0], ast.Name)):
            break
        name = prior.targets[0].id
        if name in definitions:
            return []
        definitions[name] = prior.value
    reductions = [_reduction(field, ('mean', 'std')[i % 2], definitions, aliases)
                  for i, field in enumerate(summary[1])]
    if any(item is None for item in reductions):
        return []
    collections = [item[0] for item in reductions[::2]]
    if collections != [item[0] for item in reductions[1::2]] or len(set(collections)) != len(names):
        return []
    arrays = [_numpy_operand(v, 'array', aliases) for v in definitions.values()]
    sample = _sample_print(scope, header, collections, [n for n in arrays if n is not None and n.id in collections])
    if not sample:
        return []
    (pattern, _, sample_specs), sample_line = sample
    if any(not re.fullmatch(r'\.\d{1,2}f', spec) for spec in [*summary[2], *sample_specs]):
        return []
    observations, observation_lines = [], []
    for i, line in enumerate(lines[:start]):
        if line != header:
            if pattern.fullmatch(header + '\n' + line) and (not i or lines[i - 1] != header):
                return []
            continue
        values = pattern.fullmatch('\n'.join(lines[i:i + 2]))
        if not values:
            return []
        row = list(map(float, values.groups()))
        if not all(0 <= value <= 1 and _matches_precision(value, text, spec)
                   for value, text, spec in zip(row, values.groups(), sample_specs)):
            return []
        observations.append(row)
        observation_lines.append(i + 2)
    if len(observations) < 2:
        return []
    records = []
    for i, name in enumerate(names):
        values = [row[i] for row in observations]
        offset = 2 * i
        pair = matched.groups()[offset:offset + 2]
        if not re.fullmatch(r'\s*' + re.escape(pair[0]) + r'\s*(?:-|±|\+/-)\s*' + re.escape(pair[1]) + r'\s*',
                            lines[start + 1 + i]):
            return []
        for j, (text, computed) in enumerate(zip(pair, [statistics.fmean(values), statistics.pstdev(values)])):
            # Both the per-run prints and an optional round before scaling lose precision.
            spec = summary[2][offset + j]
            tolerance = (reductions[offset + j][1] + .5 * 10 ** -int(sample_specs[i][1:-1])) * 100
            tolerance += .5 * 10 ** -int(spec[1:-1])
            if (not _matches_precision(float(text), text, spec)
                    or abs(float(text) - computed * 100) > tolerance + 8 * math.ulp(computed * 100)):
                return []
        mean, std = map(float, pair)
        if not 0 <= mean <= 100 or not 0 <= std <= 100:
            return []
        records.append({'name': name, 'value': mean, 'std': std, 'unit': 'percent', 'aggregation': 'mean',
                        'stage': 'final', 'split': '', 'source': f'stdout:{start + 2 + i}', 'source_quote': block,
                        'runs': len(values), 'runs_source': {'kind': 'observed_metric_rows',
                        'value': len(values), 'observation_lines': observation_lines},
                        'uncertainty_kind': 'standard_deviation', 'uncertainty_source': {
                            'kind': 'numpy_mean_and_population_std', 'path': path, 'sha256': sha256,
                            'observation_line': sample_line, 'reduction_print_line': statement.lineno}})
    return records


def terminal_metric_table(tree, aliases, lines, path, sha256, step_id):
    end = author_output_end(lines, step_id)
    if not aliases or any(METRICS_MARKER in line for line in lines):
        return []
    names_to_protect = {'print', 'round', *aliases}
    numpy_imports = {alias for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names
                     if alias.name == 'numpy' and (alias.asname or alias.name) not in {'print', 'round'}}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and node.id in names_to_protect
                or isinstance(node, ast.arg) and node.arg in names_to_protect
                or isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names_to_protect
                or isinstance(node, ast.alias) and (node.asname or node.name) in names_to_protect | {'*'}
                and node not in numpy_imports):
            return []
    allowed = {'accuracy', 'precision', 'recall', 'f1_score', 'f1_macro', 'f1_micro', 'f1_weighted', 'roc_auc'}
    candidates = []
    for start in range(max(0, end - 9), end - 2):
        header = lines[start]
        names = [norm_metric_key(part.strip()) for part in header.split('|')]
        if len(names) != end - start - 1 or len(set(names)) != len(names) or not set(names) <= allowed:
            continue
        block = '\n'.join(lines[start:end])
        printed = [_printed_fields(n) for n in ast.walk(tree) if _header(n) == header]
        if sum(bool(template and template[0].fullmatch(block)) for template in printed) != 1:
            continue
        for scope in [tree, *(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))]:
            for index, statement in enumerate(scope.body):
                if _header(statement) == header:
                    result = _bind(scope, index, header, names, lines, start, aliases, path, sha256)
                    if result:
                        candidates.append(result)
    return candidates[0] if len(candidates) == 1 else []
