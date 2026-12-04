"""Bind a terminal NumPy reduction to its printed, numbered training results."""
import ast
import json
import math
import re
import statistics
import string

from src.runtime_metrics import (METRICS_MARKER, NUMBER_PATTERN, _NONOBSERVATION_RE, _REFERENCE_RE,
                                 metric_number, parse_runtime_metrics)


def _printed_fields(statement):
    """Return the literal output pattern, expressions and precision of a plain print."""
    call = statement.value if isinstance(statement, ast.Expr) else None
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'print'
            and len(call.args) == 1 and not call.keywords):
        return None
    value = call.args[0]
    parts, fields, specs = [], [], []
    if isinstance(value, ast.JoinedStr):
        for item in value.values:
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                parts.append(re.escape(item.value))
            elif isinstance(item, ast.FormattedValue) and item.conversion == -1:
                spec = item.format_spec
                if spec and not (len(spec.values) == 1 and isinstance(spec.values[0], ast.Constant)):
                    return None
                specs.append(spec.values[0].value if spec else '')
                fields.append(item.value)
                parts.append('(' + NUMBER_PATTERN + ')')
            else:
                return None
    elif (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == 'format'
          and isinstance(value.func.value, ast.Constant) and isinstance(value.func.value.value, str)
          and not value.keywords):
        try:
            for literal, key, spec, conversion in string.Formatter().parse(value.func.value.value):
                parts.append(re.escape(literal))
                if key is not None:
                    if key not in ('', str(len(fields))) or conversion or len(fields) >= len(value.args):
                        return None
                    fields.append(value.args[len(fields)])
                    specs.append(spec)
                    parts.append('(' + NUMBER_PATTERN + ')')
        except ValueError:
            return None
        if len(fields) != len(value.args):
            return None
    else:
        return None
    if not fields or any(not re.fullmatch(r'(?:d|\.\d{1,2}f)?', spec) for spec in specs):
        return None
    return re.compile(''.join(parts)), fields, specs


def _numpy_operand(expr, operation, aliases):
    if (isinstance(expr, ast.Call) and not expr.keywords and len(expr.args) == 1
            and isinstance(expr.func, ast.Attribute) and expr.func.attr == operation
            and isinstance(expr.func.value, ast.Name) and expr.func.value.id in aliases
            and isinstance(expr.args[0], ast.Name)):
        return expr.args[0]
    return None


def _series_prints(tree, numpy_aliases):
    if len(tree.body) < 3:
        return None
    loop, terminal = tree.body[-2:]
    summary = _printed_fields(terminal)
    if (not summary or len(summary[1]) != 2 or not isinstance(loop, ast.For)
            or not isinstance(loop.target, ast.Name) or loop.orelse or len(loop.body) < 3):
        return None
    mean = _numpy_operand(summary[1][0], 'mean', numpy_aliases)
    std = _numpy_operand(summary[1][1], 'std', numpy_aliases)
    if mean is None or std is None or mean.id != std.id:
        return None
    init = tree.body[-3]
    if not (isinstance(init, ast.Assign) and len(init.targets) == 1 and isinstance(init.targets[0], ast.Name)
            and init.targets[0].id == mean.id and isinstance(init.value, ast.List) and not init.value.elts):
        return None
    sample = _printed_fields(loop.body[-2])
    append = loop.body[-1].value if isinstance(loop.body[-1], ast.Expr) else None
    if (not sample or len(sample[1]) != 1 or not isinstance(sample[1][0], ast.Name)
            or not isinstance(append, ast.Call) or not isinstance(append.func, ast.Attribute)
            or append.func.attr != 'append' or not isinstance(append.func.value, ast.Name)
            or append.func.value.id != mean.id or append.keywords or len(append.args) != 1
            or not isinstance(append.args[0], ast.Name) or sample[1][0].id != append.args[0].id):
        return None
    # No alias, mutation, alternate initializer or extra append may touch this collection.
    collection_uses = {n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == mean.id}
    if collection_uses != {init.targets[0], append.func.value, mean, std}:
        return None
    if any((isinstance(node, ast.Name) and node.id == 'print' and not isinstance(node.ctx, ast.Load))
           or (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == 'print')
           or (isinstance(node, ast.alias) and (node.asname or node.name) in ('print', '*'))
           for node in ast.walk(tree)):
        return None
    headers = []
    for statement in loop.body[:-2]:
        header = _printed_fields(statement)
        if not header or len(header[1]) != 1 or header[2][0] not in ('', 'd'):
            continue
        index = header[1][0]
        if (isinstance(index, ast.BinOp) and isinstance(index.op, ast.Add) and isinstance(index.right, ast.Constant)
                and type(index.right.value) is int and index.right.value == 1):
            index = index.left
        if isinstance(index, ast.Name) and index.id == loop.target.id:
            headers.append((header, statement.lineno))
    if len(headers) != 1 or any(not re.fullmatch(r'\.\d{1,2}f', s) for s in sample[2] + summary[2]):
        return None
    return headers[0], sample, summary, [loop.body[-2].lineno, loop.body[-1].lineno, terminal.lineno]


def _matches_precision(value, text, spec):
    decimals = int(spec[1:-1])
    return math.isfinite(value) and format(value, spec) == text and decimals <= 15


def _observed_series(lines, header, sample):
    numbers, markers, observations = [], [], []
    for lineno, line in enumerate(lines, 1):
        marker = header.fullmatch(line)
        if marker:
            if (len(marker[1]) > 7 or not marker[1].isascii() or not marker[1].isdigit()
                    or len(markers) != len(numbers)):
                return None
            ordinal = int(marker[1])
            if (markers and ordinal != markers[-1][0] + 1) or (not markers and ordinal not in (0, 1)):
                return None
            if not re.search(r'\b(?:split|run|trial|fold|seed|repeat)\b', line, re.I):
                return None
            markers.append((ordinal, lineno))
        record = sample[0].fullmatch(line)
        if record:
            value = metric_number(record[1])
            if value is None or len(markers) != len(numbers) + 1 or not _matches_precision(value, record[1], sample[2][0]):
                return None
            numbers.append(value)
            observations.append(lineno)
    if len(numbers) < 2 or len(numbers) != len(markers):
        return None
    return numbers, observations, [line for _, line in markers]


def author_output_end(lines, step_id):
    """Ignore only the observer's own terminal completion receipt."""
    end = len(lines)
    if end and lines[-1].startswith('{'):
        try:
            receipt = json.loads(lines[-1])
        except ValueError:
            receipt = None
        if (isinstance(receipt, dict) and set(receipt) == {'author_command_finished', 'optimizer_steps'}
                and receipt['author_command_finished'] == step_id and type(receipt['optimizer_steps']) is int
                and receipt['optimizer_steps'] >= 0):
            end -= 1
    return end


def bind_terminal_series(records, tree, numpy_aliases, lines, path, sha256, step_id):
    evidence = _series_prints(tree, numpy_aliases)
    if not evidence or not step_id or not lines or any(METRICS_MARKER in line for line in lines):
        return records
    (header, header_line), sample, summary, source_lines = evidence
    end = author_output_end(lines, step_id)
    if not end or _REFERENCE_RE.search(lines[end - 1]) or _NONOBSERVATION_RE.search(lines[end - 1]):
        return records
    final = summary[0].fullmatch(lines[end - 1])
    if not final or sum(bool(summary[0].fullmatch(line)) for line in lines[:end]) != 1:
        return records
    observed = _observed_series(lines[:end - 1], header[0], sample)
    if not observed:
        return records
    values, observations, markers = observed
    row, errors = parse_runtime_metrics(lines[observations[-1] - 1], preserve_contexts=True)
    if errors or len(row) != 1 or row[0]['value'] != values[-1] or not row[0].get('split'):
        return records
    mean, std = (metric_number(value) for value in final.groups())
    if mean is None or std is None or std < 0:
        return records
    # Each printed observation may differ from its original by half a decimal unit.
    # Both the mean and population SD move at most that far under this perturbation.
    sample_rounding = .5 * 10 ** -int(sample[2][0][1:-1])
    for actual, reduction, displayed, spec in zip((mean, std), (statistics.fmean, statistics.pstdev),
                                                 final.groups(), summary[2]):
        if not _matches_precision(actual, displayed, spec):
            return records
        try:
            computed = reduction(values)
        except (OverflowError, statistics.StatisticsError):
            return records
        tolerance = sample_rounding + .5 * 10 ** -int(spec[1:-1]) + 2 * math.ulp(actual)
        if not math.isfinite(computed) or abs(computed - actual) > tolerance:
            return records
    final_source = f'stdout:{end}'
    for existing in records:
        if existing['source'] == final_source and (existing['name'] != row[0]['name']
                or existing['value'] != mean or existing.get('std', std) != std
                or existing.get('split') not in (None, '', row[0]['split'])
                or existing.get('runs', len(values)) != len(values)):
            return records
    bound = dict(row[0], value=mean, std=std, runs=len(values), aggregation='mean', source=final_source,
                 source_quote=lines[end - 1], uncertainty_kind='standard_deviation',
                 runs_source={'kind': 'observed_numbered_results', 'value': len(values),
                              'source': f'stdout:{end}', 'source_quote': lines[end - 1],
                              'marker_lines': markers, 'observation_lines': observations},
                 uncertainty_source={'kind': 'numpy_mean_and_population_std', 'path': path, 'sha256': sha256,
                                     'marker_line': header_line, 'observation_line': source_lines[0],
                                     'append_line': source_lines[1], 'reduction_line': source_lines[2]})
    replaced = {f'stdout:{line}' for line in observations}
    return [record for record in records if record['source'] != final_source and not (record['source'] in replaced
            and record['name'] == bound['name'] and record.get('split') == bound['split'])] + [bound]
