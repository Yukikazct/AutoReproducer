"""Deterministic source evidence for otherwise unlabelled printed uncertainty and units."""
import ast
from copy import deepcopy
import math
import re
import statistics

from src.author_series_summary import _matches_precision, _printed_fields, author_output_end
from src.metric_keys import norm_metric_key
from src.runtime_metrics import (METRICS_MARKER, NUMBER_PATTERN, metric_number, _NAMED_SUMMARY_RE,
                                 parse_runtime_metrics)


def _module_nodes(node):
    yield node
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield from _module_nodes(child)


def _attribute(node):
    names = []
    while isinstance(node, ast.Attribute):
        names.insert(0, node.attr)
        node = node.value
    return [node.id, *names] if isinstance(node, ast.Name) else []


def _variable(node):
    if isinstance(node, ast.Name):
        return node.id
    if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)
            and isinstance(node.left, ast.Name) and isinstance(node.right, ast.Constant)
            and type(node.right.value) in (int, float)):
        return node.left.id
    return None


def _reduction_operand(node, operation, numpy_aliases):
    """Recognize reductions and explicit NumPy decimal rounding, without guessing."""
    if (isinstance(node, ast.Call) and _attribute(node.func) in
            [[alias, name] for alias in numpy_aliases for name in ('round', 'around')]
            and not node.keywords and 1 <= len(node.args) <= 2
            and (len(node.args) == 1 or isinstance(node.args[1], ast.Constant)
                 and type(node.args[1].value) is int and 0 <= node.args[1].value <= 15)):
        node = node.args[0]
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr != operation or node.keywords:
        return None
    if isinstance(node.func.value, ast.Name) and node.func.value.id in numpy_aliases:
        operand = node.args[0] if len(node.args) == 1 else None
    else:
        operand = node.func.value if not node.args else None
    return ast.dump(operand) if operand is not None else None


def _print_template(node, numpy_aliases):
    if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'print'
            or len(node.args) != 1 or not isinstance(node.args[0], (ast.JoinedStr, ast.Constant))):
        return None
    argument = node.args[0]
    if isinstance(argument, ast.Constant):
        if not isinstance(argument.value, str):
            return None
        values = [argument]
    else:
        values = argument.values
    parts, fields, literals = [], [], []
    literal = ''
    for part in values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            literal += part.value
            parts.append(''.join(r'\s*' if p.isspace() else re.escape(p)
                                 for p in re.split(r'(\s+)', part.value) if p))
        elif isinstance(part, ast.FormattedValue):
            index = len(fields)
            fields.append(part.value)
            literals.append(literal)
            literal = ''
            numeric = (_reduction_operand(part.value, 'mean', numpy_aliases) is not None
                       or _reduction_operand(part.value, 'std', numpy_aliases) is not None)
            # A textual field may itself contain a complete observed line.
            parts.append(f'(?P<v{index}>' + (NUMBER_PATTERN if numeric else r'[^\r\n]+?') + ')')
        else:
            return None
    if not parts:
        return None
    literals.append(literal)
    return re.compile(r'\s*' + ''.join(parts) + r'\s*'), fields, literals


def _summary_std_candidates(record, match, fields, literals, numpy_aliases):
    candidates = []
    for index in range(1, len(fields)):
        operand = _reduction_operand(fields[index - 1], 'mean', numpy_aliases)
        separator = literals[index].strip()
        supported_separator = (separator == ',' or separator == '('
                               and literals[index + 1].lstrip().startswith(')'))
        if (operand is None or operand != _reduction_operand(fields[index], 'std', numpy_aliases)
                or not supported_separator
                or metric_number(match[f'v{index - 1}']) != record['value']):
            continue
        # Tie the pair to this metric, including equal values on one line.
        label = re.search(r'((?:(?:macro|micro|weighted)[_\s-]?)?'
                          r'[A-Za-z_][A-Za-z0-9_-]*(?:\s+score)?)\s*[:=]\s*$',
                          record.get('source_quote', '')[:match.start(f'v{index - 1}')], re.I)
        std = metric_number(match[f'v{index}'])
        if (not label or norm_metric_key(label[1]) != record['name'] or std is None or std < 0
                or record.get('std', std) != std):
            continue
        candidates.append((std, fields[index - 1], fields[index]))
    return candidates


def _reduction_pair(statement, numpy_aliases):
    if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Tuple) and isinstance(statement.value, ast.Tuple)):
        return None
    targets, reductions = statement.targets[0].elts, statement.value.elts
    if (len(targets) != 2 or len(reductions) != 2 or not all(isinstance(t, ast.Name) for t in targets)
            or targets[0].id == targets[1].id or any(t.id in numpy_aliases for t in targets)):
        return None
    if not all(isinstance(call, ast.Call) and len(call.args) == 1 and not call.keywords
               and isinstance(call.args[0], ast.Name) and _attribute(call.func) in
               [[alias, op] for alias in numpy_aliases] for call, op in zip(reductions, ('mean', 'std'))):
        return None
    if reductions[0].args[0].id == reductions[1].args[0].id:
        return targets, reductions, statement.lineno
    return None


def _assigned_reductions(tree, numpy_aliases):
    """Track adjacent reduction pairs and side-effect-free summary prints in one block."""
    assigned = {}
    for block in ast.walk(tree):
        for _, statements in ast.iter_fields(block):
            if not isinstance(statements, list):
                continue
            pairs = {}
            for statement in statements:
                pair = _reduction_pair(statement, numpy_aliases)
                if pair:
                    names = tuple(t.id for t in pair[0])
                    pairs = {k: v for k, v in pairs.items() if set(k).isdisjoint(names)}
                    pairs[names] = pair
                    continue
                if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                    call = statement.value
                    if (_print_template(call, numpy_aliases) is not None and not call.keywords and
                            all(isinstance(n, (ast.JoinedStr, ast.FormattedValue, ast.Constant, ast.Name,
                                               ast.Load, ast.BinOp, ast.Mult)) for n in ast.walk(call.args[0]))):
                        assigned[call] = list(pairs.values())
                        continue
                pairs.clear()
    return assigned


def _assigned_summary_candidate(record, node, fields, literals, match, assignment):
    if len(fields) != 2 or not re.fullmatch(r'\s*%?\s*(?:\+/?-|±|\\pm)\s*', literals[1]):
        return None
    for part in node.args[0].values:
        if not isinstance(part, ast.FormattedValue):
            continue
        if part.conversion != -1:
            return None
        spec = part.format_spec
        if spec is not None and not (len(spec.values) == 1 and isinstance(spec.values[0], ast.Constant)
                                     and re.fullmatch(r'(?:\.\d{1,2})?[fFeEgG]', str(spec.values[0].value))):
            return None
    label = re.search(r'([A-Za-z][\w-]*)\s*[:=]\s*$', literals[0])
    if not label or norm_metric_key(label[1]) != norm_metric_key(record.get('output_label') or record['name']):
        return None
    targets, reductions, line = assignment
    scales = []
    for expression, target in zip(fields, targets):
        scale = 1
        if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Mult):
            factor = expression.right
            if not isinstance(factor, ast.Constant) or type(factor.value) not in (float, int) or factor.value != 100:
                return None
            expression, scale = expression.left, factor.value
        if not isinstance(expression, ast.Name) or expression.id != target.id:
            return None
        scales.append(scale)
    if scales[0] != scales[1] or metric_number(match['v0']) != record['value']:
        return None
    spread = metric_number(match['v1'])
    if spread is None or spread < 0 or record.get('reported_uncertainty') != spread:
        return None
    return spread, *reductions, line


def _annotate_summary_std(records, tree, numpy_aliases, path, source_sha256):
    assigned = (_assigned_reductions(tree, numpy_aliases) if
                any(r.get('uncertainty_kind') == 'unknown' for r in records) else {})
    templates = []
    for node in ast.walk(tree):
        template = _print_template(node, numpy_aliases)
        if template is not None:
            templates.append((node, *template))
    for record in records:
        kind = record.get('uncertainty_kind')
        if kind not in (None, 'unknown'):
            continue
        supported, ambiguous = [], False
        for node, pattern, fields, literals in templates:
            match = pattern.fullmatch(record.get('source_quote', ''))
            if not match:
                continue
            candidates = []
            if kind is None:
                candidates.extend((*candidate, None) for candidate in
                    _summary_std_candidates(record, match, fields, literals, numpy_aliases))
            elif node in assigned:
                for assignment in assigned[node]:
                    candidate = _assigned_summary_candidate(record, node, fields, literals, match, assignment)
                    if candidate:
                        candidates.append(candidate)
            if not candidates:
                # A different helper can print the exact same line using SEM
                # or an untyped value. Static source matching cannot identify
                # which helper ran, so this line establishes no SD provenance.
                ambiguous = True
                break
            supported.extend((node, *candidate) for candidate in candidates)
        if ambiguous or not supported or len({candidate[1] for candidate in supported}) != 1:
            continue
        node, std, mean_expression, std_expression, definition_line = supported[0]
        record.update(std=std, aggregation='mean', uncertainty_source={
            'path': path, 'source_sha256': source_sha256, 'print_line': node.lineno,
            'mean_expression': ast.unparse(mean_expression), 'std_expression': ast.unparse(std_expression)})
        if definition_line is not None:
            record.pop('uncertainty_kind', None)
            record.pop('reported_uncertainty', None)
            record['uncertainty_source']['definition_line'] = definition_line


_UNKNOWN = ('unknown', None)


def _merge_measurement(left, right):
    if left == right:
        return left
    if left[0] == right[0] == 'list' and None not in (left[1], right[1]):
        return right if left[1] == 'empty' else left if right[1] == 'empty' else _UNKNOWN
    if left[0] == right[0] == 'scalar':
        return right if left[1] == 'zero' else left if right[1] == 'zero' else _UNKNOWN
    return _UNKNOWN


def _named_source_states(tree):
    """Small unit/type interpreter; unknown calls and conflicting branches stay unknown.

    It follows homogeneous lists, literal 100 scaling, original boolean-count
    accuracy helpers and NumPy/Torch array constructors. It does not execute an
    author import or infer units from variable names or observed magnitudes.
    """
    libraries = {alias.asname or alias.name: alias.name for node in ast.walk(tree)
                 if isinstance(node, ast.Import) for alias in node.names
                 if alias.name in {'numpy', 'torch'}}
    rebound = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
               and isinstance(node.ctx, (ast.Store, ast.Del))}
    rebound.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    rebound.update(parts[0] for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                   and isinstance(node.ctx, (ast.Store, ast.Del)) and (parts := _attribute(node)))
    rebound.update(alias.asname or alias.name for node in ast.walk(tree)
                   if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names
                   if not isinstance(node, ast.Import) or alias.name not in {'numpy', 'torch'})
    shadowed = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    libraries = {alias: name for alias, name in libraries.items() if alias not in rebound | shadowed}
    definitions = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.setdefault(node.name, []).append(node)
    helpers = {}
    constructors = {(alias, method) for alias, name in libraries.items() for method in
                    (('array', 'asarray') if name == 'numpy' else ('Tensor', 'tensor', 'as_tensor'))}

    def boolean(node):
        if isinstance(node, ast.Compare):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {'eq', 'ne', 'gt', 'lt', 'ge', 'le'}:
                return len(node.args) == 1 and not node.keywords
            if node.func.attr in {'item', 'float', 'double', 'bool', 'int', 'long', 'cpu', 'detach'}:
                return not node.args and not node.keywords and boolean(node.func.value)
        return False

    def count(node):
        if not isinstance(node, ast.Call):
            return False
        if isinstance(node.func, ast.Name) and node.func.id == 'len':
            return len(node.args) == 1 and not node.keywords
        if isinstance(node.func, ast.Attribute) and not node.args and not node.keywords:
            return node.func.attr == 'sum' or node.func.attr in {'item', 'float', 'double'} and count(node.func.value)
        return False

    def infer(node, environment):
        if isinstance(node, ast.Name):
            return environment.get(node.id, _UNKNOWN)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and node.value == 0:
            return ('scalar', 'zero')
        if isinstance(node, (ast.List, ast.Tuple)):
            if not node.elts:
                return ('list', 'empty')
            values = [infer(item, environment) for item in node.elts]
            if all(item == values[0] and item[0] == 'scalar' for item in values):
                return ('list', values[0][1])
            # A helper can return (scores, predictions, losses). Preserve the
            # distinct columns for destructuring without typing a mixed array.
            return ('columns', tuple(values))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                for scalar, operand in ((node.left, node.right), (node.right, node.left)):
                    measured = infer(operand, environment)
                    if isinstance(scalar, ast.Constant) and type(scalar.value) in (int, float) and scalar.value == 100:
                        if measured[1] == 'fraction':
                            return (measured[0], 'percent')
                        if measured[0] == 'array':
                            return ('array', None)
            if isinstance(node.op, ast.Div) and count(node.right):
                numerator = node.left
                while (isinstance(numerator, ast.Call) and isinstance(numerator.func, ast.Attribute)
                       and numerator.func.attr in {'item', 'float', 'double'} and not numerator.args and not numerator.keywords):
                    numerator = numerator.func.value
                if (isinstance(numerator, ast.Call) and isinstance(numerator.func, ast.Attribute)
                        and numerator.func.attr == 'sum' and not numerator.args and not numerator.keywords
                        and boolean(numerator.func.value)):
                    return ('scalar', 'fraction')
        if isinstance(node, ast.Subscript):
            measured = infer(node.value, environment)
            return measured if measured[0] == 'array' else _UNKNOWN
        if isinstance(node, ast.Call):
            if tuple(_attribute(node.func)) in constructors and len(node.args) == 1:
                measured = infer(node.args[0], environment)
                return ('array', measured[1] if measured[0] in {'list', 'array'} and measured[1] != 'empty' else None)
            if isinstance(node.func, ast.Name) and node.func.id in helpers:
                return helpers[node.func.id]
            if isinstance(node.func, ast.Attribute) and not node.args and not node.keywords:
                measured = infer(node.func.value, environment)
                if node.func.attr in {'item', 'float', 'double', 'cpu', 'detach'}:
                    return measured
        return _UNKNOWN

    def assign(target, value, environment):
        if isinstance(target, ast.Name):
            environment[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            for index, item in enumerate(target.elts):
                element = _UNKNOWN
                if value[0] == 'columns' and len(value[1]) == len(target.elts):
                    element = value[1][index]
                elif value[0] == 'list':
                    element = ('scalar', value[1])
                assign(item, element, environment)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            base = target.value
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                environment[base.id] = _UNKNOWN

    def scan(body, initial, prints, returns):
        environment = dict(initial)
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = _UNKNOWN if isinstance(node, ast.AugAssign) else infer(node.value, environment)
                if (not isinstance(node, ast.AugAssign) and isinstance(node.value, ast.Name)
                        and value[0] in {'list', 'array', 'columns'}):
                    # Aliased mutable collections need a richer alias analysis;
                    # retain their observations without claiming static units.
                    environment[node.value.id] = value = _UNKNOWN
                for target in targets:
                    assign(target, value, environment)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Name) and call.func.id == 'print':
                    prints.append((call, dict(environment)))
                elif (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                      and call.func.attr == 'append' and len(call.args) == 1 and not call.keywords):
                    name = call.func.value.id
                    prior, appended = environment.get(name, _UNKNOWN), infer(call.args[0], environment)
                    if prior[0] == 'list' and appended[0] == 'scalar' and appended[1] in {'fraction', 'percent'}:
                        environment[name] = _merge_measurement(prior, ('list', appended[1]))
                    else:
                        environment[name] = _UNKNOWN
                else:
                    # An arbitrary mutator may change a tracked collection.
                    for argument in [*call.args, getattr(call.func, 'value', None)]:
                        if isinstance(argument, ast.Name) and environment.get(argument.id, _UNKNOWN)[0] in {'list', 'array'}:
                            environment[argument.id] = _UNKNOWN
            elif isinstance(node, ast.Return):
                returns.append(infer(node.value, environment))
            elif isinstance(node, (ast.If, ast.For, ast.While)):
                left = scan(node.body, environment, prints, returns)
                right = scan(node.orelse, environment, prints, returns)
                environment = {name: _merge_measurement(left.get(name, _UNKNOWN), right.get(name, _UNKNOWN))
                               for name in left.keys() | right.keys()}
            elif (isinstance(node, ast.With) and len(node.items) == 1 and node.items[0].optional_vars is None
                  and isinstance(context := node.items[0].context_expr, ast.Call)
                  and not context.args and not context.keywords and len(parts := _attribute(context.func)) == 2
                  and libraries.get(parts[0]) == 'torch' and parts[1] == 'no_grad'):
                environment = scan(node.body, environment, prints, returns)
            elif isinstance(node, (ast.With, ast.Try, ast.Global, ast.Nonlocal)):
                # These control-flow/alias effects are deliberately unsupported.
                environment = {name: _UNKNOWN for name in environment}
        return environment

    for _ in range(2):
        for name, nodes in definitions.items():
            if len(nodes) != 1 or name in rebound:
                continue
            function = nodes[0]
            if any(not (isinstance(decorator, ast.Call) and not decorator.args and not decorator.keywords
                        and len(parts := _attribute(decorator.func)) == 2
                        and libraries.get(parts[0]) == 'torch' and parts[1] == 'no_grad')
                   for decorator in function.decorator_list):
                continue
            returned = []
            scan(function.body, {}, [], returned)
            if returned and all(item == returned[0] for item in returned):
                helpers[name] = returned[0]
    prints = []
    scan(tree.body, {}, prints, [])
    for nodes in definitions.values():
        if len(nodes) == 1:
            scan(nodes[0].body, {}, prints, [])
    return prints, {alias for alias, name in libraries.items() if name == 'numpy'}, infer


def _annotate_named_summaries(records, tree, path, source_sha256):
    states, numpy_aliases, infer = _named_source_states(tree)
    for record in records:
        if record.get('uncertainty_kind') != 'unknown' or record.get('reported_uncertainty') is None:
            continue
        supported, ambiguous = [], False
        for node, environment in states:
            template = _print_template(node, numpy_aliases)
            if template is None:
                continue
            pattern, fields, literals = template
            match = pattern.fullmatch(record.get('source_quote', ''))
            if not match:
                continue
            candidates = []
            for index in range(1, len(fields)):
                operand = _reduction_operand(fields[index - 1], 'mean', numpy_aliases)
                if operand is None or operand != _reduction_operand(fields[index], 'std', numpy_aliases):
                    continue
                if literals[index].strip() not in {'±', '+/-', r'\pm'}:
                    continue
                if (metric_number(match[f'v{index - 1}']) != record['value']
                        or metric_number(match[f'v{index}']) != record['reported_uncertainty']):
                    continue
                named = next((item for item in _NAMED_SUMMARY_RE.finditer(record['source_quote'])
                    if item.start('value') == match.start(f'v{index - 1}')
                    and norm_metric_key(item['name']) == record['name']
                    and {'valid': 'validation', 'val': 'validation', 'training': 'train',
                         'eval': 'test', 'evaluation': 'test'}.get((item['split'] or '').lower(),
                        (item['split'] or '').lower()) == record.get('split', '')), None)
                if named is None or record.get('aggregation') != 'mean':
                    continue
                # Dynamic metric/split text and unknown numeric formatters
                # cannot supply a literal named summary or column identity.
                formatted = [part for part in node.args[0].values if isinstance(part, ast.FormattedValue)]
                if any(part.conversion != -1 or part.format_spec is not None and (
                        not all(isinstance(piece, ast.Constant) and isinstance(piece.value, str)
                                for piece in part.format_spec.values)
                        or not re.fullmatch(r'(?:\.\d{1,2})?[fFeEgGd]?', ''.join(piece.value for piece in part.format_spec.values)))
                       for part in formatted):
                    continue
                if any(not re.fullmatch(r'\d+', match[f'v{prior}']) for prior in range(index - 1)):
                    continue
                expression = fields[index - 1]
                # Obtain the actual common reduction operand, not a variable
                # with the same printed value or a different statistic column.
                measured = expression.func.value if not expression.args else expression.args[0]
                kind, unit = infer(measured, environment)
                if kind != 'array' or record.get('unit') not in ('', unit):
                    continue
                candidates.append((unit, fields[index - 1], fields[index]))
            if not candidates:
                ambiguous = True
                break
            supported.extend((node, *candidate) for candidate in candidates)
        if ambiguous or not supported or len({(item[1], ast.dump(item[2]), ast.dump(item[3])) for item in supported}) != 1:
            continue
        node, unit, mean_expression, std_expression = supported[0]
        record['std'] = record.pop('reported_uncertainty')
        record.pop('uncertainty_kind', None)
        record['uncertainty_source'] = {'path': path, 'source_sha256': source_sha256,
            'print_line': node.lineno, 'mean_expression': ast.unparse(mean_expression),
            'std_expression': ast.unparse(std_expression)}
        if unit in {'fraction', 'percent'}:
            record['unit'] = unit
            record['unit_source'] = dict(record['uncertainty_source'], kind='static_original_array_dataflow')
    return numpy_aliases, dict(states)


def _times_hundred(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for scalar, operand in ((node.left, node.right), (node.right, node.left)):
            if isinstance(scalar, ast.Constant) and type(scalar.value) in (int, float) and scalar.value == 100:
                return operand


def _scaled_column(statement, name, numpy_aliases):
    """Identify the exact column of a NumPy axis-0 mean scaled into percent."""
    if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
            or not isinstance(statement.targets[0], (ast.Tuple, ast.List))):
        return None
    fields = statement.targets[0].elts
    if not all(isinstance(item, ast.Name) for item in fields):
        return None
    names = [item.id for item in fields]
    call = _times_hundred(statement.value)
    if (names.count(name) != 1 or not isinstance(call, ast.Call)
            or _attribute(call.func) not in [[alias, 'mean'] for alias in numpy_aliases]
            or len(call.args) != 1 or not isinstance(call.args[0], ast.Name)):
        return None
    if (len(call.keywords) != 1 or call.keywords[0].arg != 'axis'
            or not isinstance(call.keywords[0].value, ast.Constant)
            or type(call.keywords[0].value.value) is not int or call.keywords[0].value.value != 0):
        return None
    return call.args[0].id, names.index(name), len(names)


def _is_run_ordinal(loop, ordinal, runs):
    iterator = loop.iter
    if isinstance(iterator, ast.Call) and _attribute(iterator.func) == ['tqdm'] and len(iterator.args) == 1:
        iterator = iterator.args[0]
    if (not isinstance(iterator, ast.Call) or _attribute(iterator.func) != ['range']
            or iterator.keywords or len(iterator.args) != 1
            or isinstance(iterator.args[0], ast.Constant) and iterator.args[0].value != runs):
        return False
    if (isinstance(ordinal, ast.Call) and _attribute(ordinal.func) == ['str']
            and len(ordinal.args) == 1 and not ordinal.keywords):
        ordinal = ordinal.args[0]
    return (isinstance(ordinal, ast.BinOp) and isinstance(ordinal.op, ast.Add)
            and _attribute(ordinal.left) == [loop.target.id] and isinstance(ordinal.right, ast.Constant)
            and type(ordinal.right.value) is int and ordinal.right.value == 1
            and not any(isinstance(n, (ast.Break, ast.Continue)) or isinstance(n, ast.Name)
                        and n.id == loop.target.id and n is not loop.target and not isinstance(n.ctx, ast.Load)
                        for n in ast.walk(loop)))


def _numbered_append(body, collection, column, width, states, runs):
    """Require one local empty list, one append and an adjacent print of that very scalar."""
    uses = [node for statement in body for node in ast.walk(statement)
            if isinstance(node, ast.Name) and node.id == collection]
    if len(uses) != 2:
        return None
    init, append = uses
    if not any(isinstance(stmt, ast.Assign) and stmt.targets == [init]
               and isinstance(stmt.value, ast.List) and not stmt.value.elts for stmt in body):
        return None
    for loop in body:
        if not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name) or loop.orelse:
            continue
        for before, after in zip(loop.body, loop.body[1:]):
            call = before.value if isinstance(before, ast.Expr) else None
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                    or call.func.value is not append or call.func.attr != 'append'
                    or len(call.args) != 1 or call.keywords):
                continue
            item = call.args[0]
            if not isinstance(item, (ast.List, ast.Tuple)) or len(item.elts) != width:
                return None
            item = item.elts[column]
            printed = _printed_fields(after)
            if (not printed or len(printed[1]) != 2 or printed[2][0] not in ('', 'd')
                    or not re.fullmatch(r'\.\d{1,2}f', printed[2][1])
                    or not isinstance(item, ast.Name) or _attribute(printed[1][1]) != [item.id]
                    or states.get(after.value, {}).get(item.id) != ('scalar', 'fraction')
                    or not _is_run_ordinal(loop, printed[1][0], runs)):
                return None
            return printed, before.lineno, after.value


def _observed_scaled_mean(record, numbered, lines, summary_spec):
    """Check the unrounded mean against the precision of both original formatters."""
    pattern, _, specs = numbered
    observations = []
    for line_number, line in enumerate(lines, 1):
        if not re.match(r'^\s*(?:run|trial|fold|repeat)[_\s-]+\d', line, re.I):
            continue
        match = pattern.fullmatch(line)
        run = len(observations) + 1
        if not match or match[1] != str(run):
            return None
        value = metric_number(match[2])
        if value is None or not _matches_precision(value, match[2], specs[1]):
            return None
        observations.append({'run': run, 'line': line_number, 'source_quote': line, 'value': value})
    if len(observations) != record['runs']:
        return None
    parsed, errors = parse_runtime_metrics(observations[0]['source_quote'], preserve_contexts=True)
    if (errors or len(parsed) != 1 or parsed[0].get('unit') or parsed[0]['value'] != observations[0]['value']
            or any(parsed[0].get(k) != record.get(k) for k in ('name', 'split'))):
        return None
    try:
        mean = 100 * statistics.fmean(sample['value'] for sample in observations)
    except OverflowError:
        return None
    # The mean can move by at most half one printed run unit, scaled by 100.
    sample_rounding = .5 * 10 ** -int(specs[1][1:-1])
    tolerance = 100 * sample_rounding + .5 * 10 ** -int(summary_spec[1:-1])
    if not math.isfinite(mean) or abs(mean - record['value']) > tolerance + 2 * math.ulp(mean):
        return None
    return dict(observations=observations, scaled_printed_mean=mean, rounding_tolerance=tolerance)


def _same_interval_column(body, variable, collection, column, aliases):
    """Check the array feeding bootstrap is exactly the same column as the printed mean."""
    uses = [node for statement in body for node in ast.walk(statement)
            if isinstance(node, ast.Name) and node.id == variable]
    if len(uses) != 1:
        return False
    array = next((stmt.value for stmt in body if isinstance(stmt, ast.Assign) and stmt.targets == uses), None)
    if not (isinstance(array, ast.Subscript) and isinstance(array.slice, ast.Tuple)
            and len(array.slice.elts) == 2 and isinstance(array.value, ast.Call)):
        return False
    rows, index = array.slice.elts
    call = array.value
    # Authors sometimes compute a separate, unused variance before the CI.
    # Other uses can mutate or alias the list after its mean was computed.
    nodes = [n for statement in body for n in ast.walk(statement)]
    reads = {n.args[0] for n in nodes if isinstance(n, ast.Call) and len(n.args) == 1
             and _attribute(n.func) in [[alias, 'var'] for alias in aliases]
             and all(k.arg == 'axis' and isinstance(k.value, ast.Constant) for k in n.keywords)}
    if any(isinstance(n, ast.Name) and n.id == collection and n not in reads and n not in call.args for n in nodes):
        return False
    return (isinstance(rows, ast.Slice) and not (rows.lower or rows.upper or rows.step)
            and isinstance(index, ast.Constant) and type(index.value) is int and index.value == column
            and _attribute(call.func) in [[alias, fn] for alias in aliases for fn in ('asarray', 'array')]
            and len(call.args) == 1 and _attribute(call.args[0]) == [collection]
            and (not call.keywords or len(call.keywords) == 1 and call.keywords[0].arg == 'dtype'
                 and _attribute(call.keywords[0].value) == ['object']))


def _unique_printers(tree, aliases, known, quotes):
    builtins = {'print', 'range', 'str'}
    for node in ast.walk(tree):
        if node in known:
            continue
        if (isinstance(node, ast.Name) and node.id in builtins and not isinstance(node.ctx, ast.Load)
                or isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in builtins
                or isinstance(node, ast.alias) and (node.asname or node.name) in builtins):
            return False
        template = _print_template(node, aliases)
        if template and any(template[0].fullmatch(quote) for quote in quotes):
            return False
    return True


def _scaled_interval_unit(record, tree, states, aliases, lines, step_id, printer, index, definition):
    """Bind the author summary to the exact numbered observations, never to a value range."""
    if (record.get('unit') or not record.get('split') or record.get('aggregation') != 'mean'
            or type(record.get('runs')) is not int or record['runs'] < 2
            or not step_id or not lines or any(METRICS_MARKER in line for line in lines)):
        return
    end = author_output_end(lines, step_id)
    if not end or record.get('source') != f'stdout:{end}' or lines[end - 1] != record['source_quote']:
        return
    block = next((stmt.body for stmt in ast.walk(tree) if isinstance(stmt, (ast.Module, ast.If))
                  and any(isinstance(s, ast.Expr) and s.value is printer for s in stmt.body)), None)
    if not block:
        return
    terminal = next(s for s in block if isinstance(s, ast.Expr) and s.value is printer)
    summary = _printed_fields(terminal)
    if not summary:
        return
    pattern, fields, specs = summary
    match = pattern.fullmatch(lines[end - 1])
    center, spread = fields[index - 1], _times_hundred(fields[index])
    if (not match or any(pattern.fullmatch(line) for line in lines[:end - 1])
            or not isinstance(center, ast.Name) or not isinstance(spread, ast.Name)
            or any(not re.fullmatch(r'\.\d{1,2}f', spec) or metric_number(value) is None
                   or not _matches_precision(float(value), value, spec)
                   for spec, value in zip(specs, match.groups()))):
        return
    # A second printed mean can equal this one. Bind the literal split and
    # metric immediately preceding this field, even when the numbers coincide.
    label = match.string[match.end(index - 1) if index > 1 else 0:match.end(index)]
    parsed, errors = parse_runtime_metrics(label, preserve_contexts=True)
    if errors or len(parsed) != 1 or any(parsed[0].get(k) != record.get(k) for k in ('name', 'split', 'value')):
        return
    body = block[:block.index(terminal)]
    writes = [node for stmt in body for node in ast.walk(stmt) if isinstance(node, ast.Name)
              and not isinstance(node.ctx, ast.Load)]
    centers = [node for node in writes if node.id == center.id]
    widths = [node for node in writes if node.id == spread.id]
    if len(centers) != 1 or len(widths) != 1 or widths[0].lineno != definition[1]:
        return
    assignment = next((s for s in body if s.lineno == centers[0].lineno), None)
    selected = _scaled_column(assignment, center.id, aliases)
    if not selected:
        return
    collection, column, width = selected
    before = body[:body.index(assignment)]
    numbered = _numbered_append(before, collection, column, width, states, record['runs'])
    if not numbered:
        return
    interval = [s for s in body if assignment.lineno < s.lineno < definition[1]]
    if not _same_interval_column(interval, definition[2], collection, column, aliases):
        return
    sample, append_line, sample_printer = numbered
    evidence = _observed_scaled_mean(record, sample, lines[:end - 1], specs[index - 1])
    if not evidence:
        return
    quotes = [record['source_quote'], *(r['source_quote'] for r in evidence['observations'])]
    if not _unique_printers(tree, aliases, (printer, sample_printer), quotes):
        return
    record['unit'] = 'percent'
    record['unit_source'] = dict(record['uncertainty_source'], kind='scaled_mean_of_printed_runs',
        append_line=append_line, observation_line=sample_printer.lineno, definition_line=assignment.lineno,
        column=column, mean_expression=ast.unparse(assignment.value), scale=100, run_unit='fraction', **evidence)


def _annotate_tensor_sd(records, tree, output_lines, path, source_sha256):
    """Bind separately printed scalar mean and SD to the same original variable."""
    from src.runtime_metrics import SCALAR_TENSOR

    def reduction(statement, name):
        call = statement.value if isinstance(statement, ast.Expr) else None
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != 'print' or len(call.args) != 2 or call.keywords):
            return None
        label, value = call.args
        if (isinstance(label, ast.Constant) and isinstance(label.value, str)
                and isinstance(value, ast.Call) and not value.args and not value.keywords
                and isinstance(value.func, ast.Attribute) and value.func.attr == name
                and isinstance(value.func.value, ast.Name)):
            return label.value.strip(), value.func.value.id

    for row in records:
        if row.get('aggregation') != 'mean' or 'tensor(' not in row.get('source_quote', ''):
            continue
        index = int(row['source'].split(':')[-1])
        if index >= len(output_lines):
            continue
        label, marker, mean = row['source_quote'].partition(':')
        sd_label, sd_marker, sd = output_lines[index].partition(':')
        if (not marker or not SCALAR_TENSOR.fullmatch(mean) or not sd_marker
                or sd_label.strip().casefold() not in {'std', 'stdev', 'standard deviation'}):
            continue
        match = SCALAR_TENSOR.fullmatch(sd)
        value = metric_number(match['value']) if match else None
        if value is None or value < 0:
            continue
        labels = {label.strip() + ':', sd_label.strip() + ':'}
        labelled_prints = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                           and isinstance(n.func, ast.Name) and n.func.id == 'print' and n.args
                           and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)
                           and n.args[0].value.strip() in labels]
        if len(labelled_prints) != 2:
            continue
        citations = []
        for first, second in zip(tree.body, tree.body[1:]):
            a, b = reduction(first, 'mean'), reduction(second, 'std')
            if a and b and a[0] == label.strip() + ':' and b[0] == sd_label.strip() + ':' and a[1] == b[1]:
                citations.append({'path': path, 'sha256': source_sha256, 'mean_line': first.lineno,
                                  'std_line': second.lineno})
        if len(citations) == 1:
            row.update(std=value, std_source={'source': f'stdout:{index + 1}',
                       'source_quote': output_lines[index].strip(), **citations[0]})


def _bootstrap_half_width(value, numpy_aliases, seaborn_aliases):
    """Recognize max(abs(ci(bootstrap(values), level) - values.mean())) on one operand."""
    if (not isinstance(value, ast.Call) or len(value.args) != 1 or value.keywords
            or _attribute(value.func) not in [[alias, 'max'] for alias in numpy_aliases]):
        return None
    absolute = value.args[0]
    numpy = _attribute(value.func)[0]
    if (not isinstance(absolute, ast.Call) or len(absolute.args) != 1 or absolute.keywords
            or _attribute(absolute.func) != [numpy, 'abs']):
        return None
    difference = absolute.args[0]
    if not isinstance(difference, ast.BinOp) or not isinstance(difference.op, ast.Sub):
        return None
    call, center = difference.left, difference.right
    if (not isinstance(center, ast.Call) or not isinstance(center.func, ast.Attribute)
            or center.func.attr != 'mean' or center.args or center.keywords
            or not isinstance(call, ast.Call) or call.keywords
            or _attribute(call.func) not in [[alias, 'utils', 'ci'] for alias in seaborn_aliases]
            or len(call.args) != 2 or not isinstance(call.args[1], ast.Constant)
            or type(call.args[1].value) not in (int, float) or not 0 < call.args[1].value < 100):
        return None
    bootstrap, level = call.args
    operand = center.func.value
    if (not isinstance(bootstrap, ast.Call) or len(bootstrap.args) != 1
            or _attribute(bootstrap.func) != [_attribute(call.func)[0], 'algorithms', 'bootstrap']
            or ast.dump(bootstrap.args[0]) != ast.dump(operand)):
        return None
    for option in bootstrap.keywords:
        if option.arg == 'func' and _attribute(option.value) == [numpy, 'mean']:
            continue
        if (option.arg == 'n_boot' and isinstance(option.value, ast.Constant)
                and type(option.value.value) is int and option.value.value > 0):
            continue
        return None
    if isinstance(operand, ast.Name):
        return level.value, operand
    if (isinstance(operand, ast.Call) and not operand.keywords and len(operand.args) == 1
            and isinstance(operand.args[0], ast.Name)
            and _attribute(operand.func) in ([numpy, 'array'], [numpy, 'asarray'])):
        return level.value, operand


def annotate_uncertainty(records, text, path, source_sha256, *, output_lines=(), step_id=None):
    """Keep observed values; CI half-widths must not masquerade as SD.

    Matching mean/std reductions on the same operand establish parenthesized
    or comma-separated SD, including explicit NumPy rounding and function
    scopes. CI half-widths separately require the
    original Seaborn ci(bootstrap(...), confidence) assignment. Unrelated
    keywords or model suggestions are insufficient for either rule.
    """
    result = deepcopy(records)
    tree = ast.parse(text)
    if output_lines:
        _annotate_tensor_sd(result, tree, output_lines, path, source_sha256)
    nodes = list(_module_nodes(tree))
    aliases = {alias.asname or alias.name for node in nodes if isinstance(node, ast.Import)
               for alias in node.names if alias.name == 'seaborn'}
    aliases -= {parts[0] for node in nodes if isinstance(node, (ast.Name, ast.Attribute))
                and not isinstance(node.ctx, ast.Load) and (parts := _attribute(node))}
    numpy_aliases, states = _annotate_named_summaries(result, tree, path, source_sha256)
    if output_lines and step_id:
        from src.author_metric_table import terminal_metric_table
        from src.author_series_summary import bind_terminal_series
        result = bind_terminal_series(result, tree, numpy_aliases, output_lines, path, source_sha256, step_id)
        result.extend(terminal_metric_table(tree, numpy_aliases, output_lines, path, source_sha256, step_id))
    _annotate_summary_std(result, tree, numpy_aliases, path, source_sha256)
    definitions = {}
    for node in nodes:
        if not isinstance(node, ast.Assign) or not all(isinstance(t, ast.Name) for t in node.targets):
            continue
        ci = _bootstrap_half_width(node.value, numpy_aliases, aliases)
        for target in node.targets:
            definitions[target.id] = (ci[0], node.lineno, ci[1]) if ci else None
    for node in nodes:
        if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'print'
                or len(node.args) != 1 or not isinstance(node.args[0], ast.JoinedStr)):
            continue
        parts, fields, spreads = [], [], []
        previous = ''
        for value in node.args[0].values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                previous = value.value
                parts.append(''.join(r'\s*' if part.isspace() else re.escape(part)
                                     for part in re.split(r'(\s+)', value.value) if part))
            elif isinstance(value, ast.FormattedValue):
                index = len(fields)
                fields.append(value.value)
                parts.append('(?P<v' + str(index) + '>' + NUMBER_PATTERN + ')')
                if previous.rstrip().endswith(('±', '+/-')):
                    spreads.append(index)
                previous = ''
            else:
                parts = []
                break
        if not parts or len(spreads) != 1 or spreads[0] < 1:
            continue
        index = spreads[0]
        definition = definitions.get(_variable(fields[index]))
        if not definition or definition[1] >= node.lineno:
            continue
        for record in result:
            if record.get('std') is None:
                continue
            match = re.fullmatch(r'\s*' + ''.join(parts) + r'\s*', record.get('source_quote', ''))
            if (match and metric_number(match['v' + str(index)]) == record['std']
                    and metric_number(match['v' + str(index - 1)]) == record['value']):
                record['reported_uncertainty'] = record.pop('std')
                record['uncertainty_kind'] = 'bootstrap_confidence_interval'
                record['confidence_level'] = definition[0]
                record['uncertainty_source'] = {'path': path, 'source_sha256': source_sha256,
                    'definition_line': definition[1], 'print_line': node.lineno}
                operand = definition[2]
                if isinstance(operand, ast.Name):
                    _scaled_interval_unit(record, tree, states, numpy_aliases, output_lines, step_id,
                                          node, index, (*definition[:2], operand.id))
                elif (step_id and output_lines and len(fields) == 2
                      and all(isinstance(_times_hundred(f), ast.Name) for f in fields)
                      and _unique_printers(tree, numpy_aliases, (node,), [record['source_quote']])):
                    from src.author_explicit_series import bind_explicit_series
                    bind_explicit_series(record, tree, states, output_lines, node, operand,
                                         _times_hundred(fields[0]).id)
    return result
