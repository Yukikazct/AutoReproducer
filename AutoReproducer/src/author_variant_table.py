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


def locate_variant_value(reference, quote, header, page, row_span, header_span):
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
