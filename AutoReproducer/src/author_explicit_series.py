"""Match an original, unrounded Python list to the author's scaled bootstrap summary."""
import ast
import math
import re
import statistics

from src.author_series_summary import _matches_precision, _printed_fields
from src.runtime_metrics import METRICS_MARKER, NUMBER_PATTERN, metric_number


def _list_fields(call):
    """Only literal, one-list-per-line prints; never evaluate a format expression."""
    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
            or call.func.id != 'print' or call.keywords or len(call.args) != 1):
        return ()
    value = call.args[0]
    if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == 'format'
            and isinstance(value.func.value, ast.Constant) and isinstance(value.func.value.value, str)
            and not value.keywords):
        templates = value.func.value.value.splitlines()
        fields = value.args
    elif (isinstance(value, ast.JoinedStr) and len(value.values) == 2
          and isinstance(value.values[0], ast.Constant) and isinstance(value.values[1], ast.FormattedValue)
          and value.values[1].conversion == -1 and value.values[1].format_spec is None):
        templates = [value.values[0].value + '{}']
        fields = [value.values[1].value]
    else:
        return ()
    if len(templates) != len(fields) or not all(isinstance(field, ast.Name) for field in fields):
        return ()
    if any(not re.fullmatch(r'[^{}\n]+?\s+list\s*[:=]\s*\{\}', t, re.I) for t in templates):
        return ()
    return [(t[:-2], field.id) for t, field in zip(templates, fields)]


def _literal_list(tree, label, name, lines):
    candidates = []
    for call in ast.walk(tree):
        fields = _list_fields(call)
        for index, (prefix, variable) in enumerate(fields):
            if re.fullmatch(re.escape(label) + r'\s+list\s*[:=]\s*', prefix, re.I):
                candidates.append((call, fields, index, variable))
    if len(candidates) != 1:
        return None
    call, fields, index, variable = candidates[0]
    prefix = fields[index][0]
    matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if name != variable or len(matches) != 1 or matches[0] < index:
        return None
    position = matches[0]
    block = lines[position - index:position - index + len(fields)]
    if len(block) != len(fields) or not all(line.startswith(p) for (p, _), line in zip(fields, block)):
        return None
    literal = lines[position][len(prefix):]
    if not (literal.startswith('[') and literal.endswith(']')):
        return None
    items = [item.strip() for item in literal[1:-1].split(',')]
    if len(items) < 2 or not all(re.fullmatch(NUMBER_PATTERN, item) for item in items):
        return None
    values = [metric_number(item) for item in items]
    if None in values:
        return None
    return call, position + 1, values


def _complete_loop(loop, lines, count):
    if not isinstance(loop.target, ast.Name) or loop.orelse:
        return False
    iterator = loop.iter
    if (isinstance(iterator, ast.Call) and isinstance(iterator.func, ast.Name)
            and iterator.func.id == 'tqdm' and len(iterator.args) == 1 and not iterator.keywords):
        iterator = iterator.args[0]
    if (not isinstance(iterator, ast.Call) or not isinstance(iterator.func, ast.Name)
            or iterator.func.id != 'range' or len(iterator.args) != 1 or iterator.keywords
            or any(isinstance(n, (ast.Continue, ast.Break)) or isinstance(n, ast.Name)
                   and n.id == loop.target.id and n is not loop.target and not isinstance(n.ctx, ast.Load)
                   for n in ast.walk(loop))):
        return False
    bound = iterator.args[0]
    if isinstance(bound, ast.Constant) and (type(bound.value) is not int or bound.value != count):
        return False
    if any(match[1] != str(count) for line in lines
           if (match := re.search(r'\bin (\d+) repeated experiments?\s*:\s*$', line, re.I))):
        return False
    # With a dynamic bound, corroborate list length with literal run indices.
    markers = []
    for stmt in loop.body:
        printed = _printed_fields(stmt)
        if (printed and len(printed[1]) == 1 and printed[2][0] in ('', 'd')
                and isinstance(printed[1][0], ast.Name) and printed[1][0].id == loop.target.id):
            markers.append(printed[0])
    if not markers:
        return isinstance(bound, ast.Constant)
    if len(markers) != 1:
        return False
    observed = [m[1] for line in lines if (m := markers[0].fullmatch(line))]
    return observed == [str(i) for i in range(count)]


def _verified_reads(body, name, lines, values):
    """An extra indexed diagnostic must agree in order, even for equal aggregate means."""
    reads = set()
    for loop in body:
        if not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name):
            continue
        for stmt in loop.body:
            printed = _printed_fields(stmt)
            if not printed or len(printed[1]) < 2 or any(printed[2][:2]):
                continue
            ordinal, item = printed[1][:2]
            if (not isinstance(ordinal, ast.Name) or ordinal.id != loop.target.id
                    or not isinstance(item, ast.Subscript) or not isinstance(item.value, ast.Name)
                    or item.value.id != name or not isinstance(item.slice, ast.Name) or item.slice.id != ordinal.id):
                continue
            observed = [(m[1], metric_number(m[2])) for line in lines if (m := printed[0].fullmatch(line))]
            if observed != [(str(i), value) for i, value in enumerate(values)]:
                return None
            reads.add(item.value)
    return reads


def _single_append(body, name, lines, values):
    reads = _verified_reads(body, name, lines, values)
    if reads is None:
        return None
    uses = [n for s in body for n in ast.walk(s) if isinstance(n, ast.Name) and n.id == name and n not in reads]
    if len(uses) != 2:
        return None
    init, append = uses
    if not any(isinstance(s, ast.Assign) and s.targets == [init]
               and isinstance(s.value, ast.List) and not s.value.elts for s in body):
        return None
    for loop in body:
        if not isinstance(loop, ast.For):
            continue
        for stmt in loop.body:
            call = stmt.value if isinstance(stmt, ast.Expr) else None
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.value is append and call.func.attr == 'append'
                    and len(call.args) == 1 and not call.keywords and isinstance(call.args[0], ast.Name)
                    and _complete_loop(loop, lines, len(values))):
                return stmt.lineno


def bind_explicit_series(record, tree, states, lines, printer, operand, mean_name):
    """Join an adjacent mean, CI and print with a uniquely labelled raw list."""
    if (record.get('unit') or not record.get('split') or record.get('aggregation') != 'mean'
            or any(METRICS_MARKER in line for line in lines)):
        return
    parents = {child: n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}
    terminal = parents[printer]
    body = getattr(parents.get(terminal), 'body', None)
    summary = _printed_fields(terminal)
    if not summary or not isinstance(body, list) or terminal not in body or body.index(terminal) < 2:
        return
    index = body.index(terminal)
    mean, ci = body[index - 2:index]
    if (not isinstance(mean, ast.Assign) or len(mean.targets) != 1 or not isinstance(mean.targets[0], ast.Name)
            or mean.targets[0].id != mean_name or not isinstance(mean.value, ast.Call) or mean.value.keywords
            or len(mean.value.args) != 1 or not isinstance(mean.value.func, ast.Attribute)
            or mean.value.func.attr != 'mean' or not isinstance(mean.value.func.value, ast.Name)
            or mean.value.func.value.id != operand.func.value.id
            or ast.dump(mean.value.args[0]) not in {ast.dump(operand), ast.dump(operand.args[0])}
            or not isinstance(ci, ast.Assign) or any(not isinstance(t, ast.Name) or t.id == mean_name for t in ci.targets)
            or ci.lineno != record['uncertainty_source']['definition_line']):
        return
    name = operand.args[0].id
    if states.get(printer, {}).get(name) != ('list', 'fraction'):
        return
    pattern, fields, specs = summary
    match = pattern.fullmatch(record['source_quote'])
    positions = [i for i, line in enumerate(lines, 1) if pattern.fullmatch(line)]
    if (not match or len(positions) != 1 or record.get('source') != f'stdout:{positions[0]}'
            or lines[positions[0] - 1] != match.string
            or any(not re.fullmatch(r'\.\d{1,2}f', spec) or not _matches_precision(number, literal, spec)
                   for spec, number, literal in zip(specs, (record['value'], record['reported_uncertainty']), match.groups()))):
        return
    label = re.fullmatch(r'([\w -]+?)\s+mean\s*[:=]\s*', match.string[:match.start(1)], re.I)
    printed = _literal_list(tree, label[1], name, lines) if label else None
    if not printed:
        return
    list_call, line, values = printed
    list_stmt = parents[list_call]
    if (line <= positions[0] or list_stmt not in body or body.index(list_stmt) <= index
            or states.get(list_call, {}).get(name) != ('list', 'fraction')
            or any(isinstance(n, ast.Name) and n.id == name for stmt in body[index + 1:body.index(list_stmt)]
                   for n in ast.walk(stmt)) or record.get('runs', len(values)) != len(values)):
        return
    append_line = _single_append(body[:index - 2], name, lines[:positions[0] - 1], values)
    if not append_line:
        return
    try:
        scaled = 100 * statistics.fmean(values)
    except OverflowError:
        return
    tolerance = .5 * 10 ** -int(specs[0][1:-1])
    if not math.isfinite(scaled) or abs(scaled - record['value']) > tolerance + 2 * math.ulp(scaled):
        return
    quote = lines[line - 1]
    observations = [{'run': run, 'line': line, 'source_quote': quote, 'value': value}
                    for run, value in enumerate(values, 1)]
    record.update(unit='percent', runs=len(values),
        runs_source={'kind': 'observed_explicit_list', 'value': len(values),
                     'source': f'stdout:{line}', 'source_quote': quote},
        unit_source=dict(record['uncertainty_source'], kind='scaled_mean_of_printed_runs',
            layout='explicit_list', append_line=append_line, observation_line=list_call.lineno,
            definition_line=mean.lineno, column=0, mean_expression=ast.unparse(mean.value),
            scale_expression=ast.unparse(fields[0]), scale=100, run_unit='fraction',
            observations=observations, scaled_printed_mean=scaled, rounding_tolerance=tolerance))
