"""Locate a training variant under its printed model and caption-defined metric."""
import re

from src.metric_keys import norm_metric_key
from src.runtime_metrics import metric_number


_ALIAS = re.compile(r'(?<!\w)(?P<metric>(?:(?:weighted|micro|macro)[ -]?F1|accuracy|precision|recall|ROC[ -]?AUC))'
                    r'\s*\(\s*(?P<label>[A-Z][A-Z0-9-]{0,12})\s*,\s*%\s*\)', re.I)
_TABLE = re.compile(r'(?im)^[ \t]*(Table|Figure|Section)\s+\d+[A-Za-z]?(?=[\s.:])')
_HEADER = re.compile(r'(?is)^\s*(?:models?|methods?)\s*training\s+(.+?)\s*$')
_VARIANT = re.compile(r'(?P<model>[A-Za-z][\w.+-]*?)?\s*(?P<mode>w/o|w/)\s+(?P<option>[A-Za-z][A-Za-z_-]*)'
                      r'\s*(?=\d)')
_CELL = re.compile(r'(?P<value>\d+(?:\.\d+)?)(?P<marks>[∗*]{1,3})?\s*±\s*(?P<std>\d+(?:\.\d+)?)')


def caption_metric_aliases(text):
    if not isinstance(text, str):
        return {}
    result = {}
    for match in _ALIAS.finditer(text):
        label, metric = match['label'], norm_metric_key(match['metric'])
        if label in result or metric in (item['name'] for item in result.values()):
            return {}
        result[label] = {'label': label, 'name': metric, 'quote': match.group()}
    return result


def _layout(header, aliases):
    heading = _HEADER.fullmatch(header)
    if not heading or not 2 <= len(aliases) <= 8:
        return None
    token = '(?:' + '|'.join(map(re.escape, sorted(aliases, key=len, reverse=True))) + ')'
    leaves = re.search('(' + token + r'(?:\s+' + token + r')+)$', heading[1])
    if not leaves:
        return None
    datasets = heading[1][:leaves.start()].split()
    labels = leaves[1].split()
    if (not 1 <= len(datasets) or len(labels) > 64 or len(set(datasets)) != len(datasets)
            or any(not re.fullmatch(r'[A-Za-z][\w.-]*', d) for d in datasets)
            or labels != list(aliases) * len(datasets)):
        return None
    return [(dataset, label) for dataset in datasets for label in aliases]


def _significance(caption, marks):
    """An asterisk qualifies a score only with an explicit local significance legend."""
    legend = re.search(r'([∗*]+\s*(?:and\s*[∗*]+\s*)?(?:represent|denote|indicate)s?'
                       r'[^.\n]{0,125}\bsigni(?:fi|ﬁ)can\w*\b[^\n]{0,120}?[pP]\s*[<≤]\s*0\.\d+[^.\n]*'
                       r'(?:\.\d+[^.\n]*)*)', caption)
    if not legend or marks not in re.findall(r'[∗*]+', legend[1]):
        return None
    return legend[1]


def _row(line, width, caption):
    prefix = _VARIANT.match(line)
    if prefix is None:
        return None
    cells, pos = [], prefix.end()
    for match in _CELL.finditer(line, pos):
        if line[pos:match.start()].strip() or (cells and match.start() == pos):
            return None
        marks = match['marks']
        legend = _significance(caption, marks) if marks else None
        if marks and legend is None:
            return None
        cells.append({'value': metric_number(match['value']), 'std': metric_number(match['std']),
                      'cell_span': list(match.span()), 'cell_quote': match[0], 'legend': legend})
        pos = match.end()
    if len(cells) != width or line[pos:].strip() or any(c['value'] is None or c['std'] is None for c in cells):
        return None
    return prefix, cells


def _model_method_value(reference, quote, header, page, row_span, header_span):
    """Resolve a separate model line and the numbered baseline directly below it."""
    # Only the dataset line contains individual scores. The last column is a
    # signed improvement or a dash, never another dataset or an accuracy.
    lines = header.strip().splitlines()
    if lines and lines[0].split() == ['Model', 'Method']:
        lines = lines[1:]
        heading = header_span[0]
    else:
        title = re.search(r'(?m)^Model[ \t]+Method[ \t]*\r?\n\Z', page[:header_span[0]])
        if not title:
            return None
        heading = title.start()
    if (len(lines) != 4 or not re.fullmatch(r'[\w-]+ graphs(?:\s+[\w-]+ graphs)+', lines[0].strip(), re.I)
            or lines[1].strip().lower() != 'overall' or lines[3].strip().lower() != 'improve'):
        return None
    def failed(message, status='unknown'):
        return {'status': status, 'reason': message}

    boundaries = list(_TABLE.finditer(page[:row_span[0]]))
    if not boundaries or boundaries[-1][1].lower() != 'table' or boundaries[-1].start() >= heading:
        return failed('Model and method rows require a single preceding table caption')
    caption = page[boundaries[-1].start():heading]
    if not re.search(r'\baccuracy\s*\(\s*%\s*\)', caption, re.I) or re.search(
            r'\b(?:F1|AUC|precision|recall|error)\b', caption, re.I):
        return failed('Model and method table needs an unambiguous accuracy caption')
    labels = lines[2].split()
    if (len(labels) < 2 or len({s.casefold() for s in labels}) != len(labels)
            or any(not re.fullmatch(r'[A-Za-z][\w.-]*', s) for s in labels)):
        return failed('Dataset headings are incomplete or repeated')
    dataset = reference.get('dataset')
    if dataset not in labels or reference.get('column_labels', [dataset]) != [dataset]:
        return failed('The exact dataset column is required')
    rows = quote.strip().splitlines()
    if len(rows) not in (1, 2):
        return failed('Expected one numbered result row with its adjacent model')
    preceding = page[header_span[1]:row_span[0]].splitlines()
    parent = rows[0].strip() if len(rows) == 2 else (preceding[-1].strip() if preceding else '')
    if not re.fullmatch(r'[A-Za-z][\w.+-]*', parent):
        return failed('No standalone model immediately above the method row')
    variant = re.match(r'^\s*(\(\d+\))\s+', rows[-1])
    if not variant:
        return failed('Only the initial numbered method under a model is supported')
    if ' '.join(str(reference.get('method') or '').split()).casefold() != (parent + ' ' + variant[1]).casefold():
        return failed('Selected model or numbered method differs from the physical row', 'rejected')
    if sum(line.strip().casefold() == parent.casefold() for line in page[header_span[1]:].splitlines()) != 1:
        return failed('Repeated parent names cannot identify a unique numbered method')
    index = labels.index(dataset)
    line = rows[-1]
    offset = quote.rfind(line)
    cells = list(_CELL.finditer(line, variant.end()))
    previous = variant.end()
    for cell in cells:
        if cell['marks'] or line[previous:cell.start()].strip() or (previous != variant.end() and previous == cell.start()):
            return failed('Unexpected annotations or missing separators in the method row')
        previous = cell.end()
    if len(cells) != len(labels) or not re.fullmatch(r'\s+(?:[—–-]|[+-]\d+(?:\.\d+)?)\s*', line[previous:]):
        return failed('Dataset columns and trailing improvement do not match the full row')
    cell = cells[index]
    value, std = metric_number(cell['value']), metric_number(cell['std'])
    if (value is None or std is None or value != metric_number(reference.get('value'))
            or reference.get('std') is not None and std != metric_number(reference['std'])):
        return failed('Selected dataset accuracy or uncertainty contradicts the original cell', 'rejected')
    return {'status': 'verified', 'reason': 'Adjacent model and numbered method with separate improvement column',
            'column_index': index, 'column_count': len(labels), 'column_labels': [dataset],
            'orientation': 'methods_in_rows', 'row_span': row_span, 'header_span': header_span,
            'basis': ['adjacent_model_numbered_method', 'explicit_dataset_columns'],
            'parent_model': parent, 'training_variant': variant[1], 'value': value, 'std': std,
            'cell_quote': cell[0], 'cell_span': [offset + n for n in cell.span()]}


def locate_variant_value(reference, quote, header, page, row_span, header_span):
    grouped = _model_method_value(reference, quote, header, page, row_span, header_span)
    if grouped is not None:
        return grouped
    if not _HEADER.fullmatch(header) or not _VARIANT.match(quote):
        return None
    # A header in this format declares two row axes. The generic one-axis
    # fallback must not treat a leaf such as "w/ RN" as a standalone model.
    def failed(reason, status='unknown'):
        return {'status': status, 'reason': reason}

    boundaries = list(_TABLE.finditer(page[:header_span[0]]))
    if not boundaries or boundaries[-1][1].casefold() != 'table':
        return failed('Training-variant columns need their original table caption')
    caption = page[boundaries[-1].start():header_span[0]]
    aliases = caption_metric_aliases(caption)
    paths = _layout(header, aliases)
    if not paths:
        return failed('Complete dataset columns and repeated caption-defined metrics are required')
    labels = reference.get('column_labels')
    if (not isinstance(labels, list) or len(labels) != 2 or tuple(labels) not in paths
            or labels[0] != reference.get('dataset')):
        return failed('Select both the original dataset and its literal metric column')
    index = paths.index(tuple(labels))
    previous, current_model, groups = None, None, set()
    for line in page[header_span[1]:row_span[1]].strip('\r\n').splitlines():
        parsed = _row(line, len(paths), caption)
        if parsed is None:
            return failed('Model/variant rows must share the complete declared metric layout')
        prefix, cells = parsed
        if prefix['model']:
            if prefix['model'] in groups:
                return failed('Repeated model groups cannot identify a unique variant')
            current_model = prefix['model']
            groups.add(current_model)
            previous = None
        elif previous != ('w/o', prefix['option']) or prefix['mode'] != 'w/':
            return failed('A continuation variant needs its adjacent source model and baseline')
        previous = (prefix['mode'], prefix['option'])
    if not current_model or '\n' in quote:
        return failed('An exact training variant row and its model group are required')
    method = ' '.join([current_model, *previous])
    if method.casefold() != ' '.join(str(reference.get('method') or '').split()).casefold():
        return failed('Selected parent model or training variant contradicts its quoted row', 'rejected')
    selected = cells[index]
    if (metric_number(reference.get('value')) != selected['value']
            or reference.get('std') is not None and metric_number(reference['std']) != selected['std']):
        return failed('Reference value or deviation does not belong to the quoted dataset/metric column', 'rejected')
    return {'status': 'verified', 'reason': 'Exact training row, parent model and caption-defined metric column',
            'column_index': index, 'column_count': len(paths), 'column_labels': list(paths[index]),
            'orientation': 'methods_in_rows', 'row_span': row_span, 'header_span': header_span,
            'basis': ['explicit_model_training_variants', 'repeated_caption_defined_metric_columns'],
            'parent_model': current_model, 'training_variant': ' '.join(previous),
            'metric_alias': aliases[labels[1]], **selected}
