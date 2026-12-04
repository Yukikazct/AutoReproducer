"""Conservative, source-only locations for quoted paper table values.

The caller validates PDF identity/hashes and passes unchanged same-page text.
Column selectors describe a requested position, never prove experiment settings.
"""
from __future__ import annotations

import re

from src.metric_keys import norm_metric_key
from src.runtime_metrics import NUMBER_PATTERN, metric_number

_ANCHORS = {'method', 'methods', 'model', 'models', 'dataset', 'datasets'}
_MAX_COLUMNS = 64
_MAX_LEVELS = 6
_MAX_QUOTE = 12000
_MAX_PAGE = 2 * 1024 * 1024
_MISSING = re.compile(r'(?:N/A|NA|nan|OOM|[-—–])(?=$|\s|[,|)])', re.I)
_SCALAR = re.compile(r'(?P<value>' + NUMBER_PATTERN + r')\s*(?P<percent>%)?'
                     r'(?:\s*(?:±|\+/-|\x06)\s*(?P<std>' + NUMBER_PATTERN + r')\s*(?P<std_percent>%)?)?'
                     r'(?P<footnote>[†‡*]+)?'
                     r'(?=$|\s|[,|)])', re.I)
_METRIC_LABEL = re.compile(r'(?:'
    r'(?:macro|micro|weighted)[_\s-]?f1(?:[_\s-]?score)?|'
    r'f1(?:[_\s-]?score)?(?:[_\s-](?:macro|micro|weighted))?|'
    r'roc[_\s-]?auc|auc|acc(?:uracy)?|precision|recall|mse|rmse|mae|loss)', re.I)
_METHOD_HEADER = re.compile(r'(?<![\w.+-])(?:methods?|models?)(?![\w.+-])', re.I)
_METADATA_PREFIX = re.compile(
    r'^\s*(?P<value>[^\W\d][\w./+-]*(?:[ \t]*,[ \t]*[^\W\d][\w./+-]*)*)[ \t]+')


def _label(value):
    """Fold typography, preserving punctuation that may distinguish variants."""
    return re.sub(r'\s+', ' ', str(value or '').strip()).casefold()


def _result(status, reason, **evidence):
    return {'status': status, 'reason': reason, **evidence}


def _span(text, quote):
    start = text.find(quote)
    if start < 0:
        return None, 'missing'
    if text.find(quote, start + 1) >= 0:
        return None, 'ambiguous'
    return [start, start + len(quote)], None


def _caption_scope(reference, text, row, header):
    """Resolve repetition only inside an exact, uniquely numbered table caption.

    Offsets stay relative to the complete original page. A model-proposed value
    never chooses a table, and another table/figure/section ends the scope.
    """
    caption = reference.get('metric_quote')
    if (not isinstance(caption, str) or len(caption) > _MAX_QUOTE
            or not re.match(r'^Table[ \t]+\d+[A-Za-z]?[ \t]*[:.][ \t]+\S', caption, re.I)):
        return None
    caption_span, error = _span(text, caption)
    if error or text[text.rfind('\n', 0, caption_span[0]) + 1:caption_span[0]].strip():
        return None
    boundary = re.search(r'(?im)^[ \t]*(?:Table|Figure|Fig\.|Section)[ \t]+\d+(?=[\s.:A-Za-z])',
                         text[caption_span[0] + 1:])
    end = caption_span[0] + 1 + boundary.start() if boundary else len(text)
    if caption_span[1] >= end:
        return None
    start = caption_span[1]
    scoped_row, row_error = _span(text[start:end], row)
    scoped_header, header_error = _span(text[start:end], header)
    if row_error or header_error:
        return None
    return ([offset + start for offset in scoped_row],
            [offset + start for offset in scoped_header],
            {'caption_quote': caption, 'caption_span': caption_span,
             'scope_span': [caption_span[0], end], 'basis': 'unique_original_table_caption'})


def _whole_lines(text, span):
    start, end = span
    return (not text[text.rfind('\n', 0, start) + 1:start].strip()
            and not text[end:text.find('\n', end) if '\n' in text[end:] else len(text)].strip())


def _markdown_separator_width(line):
    if '|' not in line:
        return None
    cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
    if len(cells) >= 2 and all(re.fullmatch(r':?-{3,}:?', cell) for cell in cells):
        return len(cells)
    return None


def _header_levels(header):
    levels = []
    for line in header.splitlines():
        line = line.strip()
        if not line:
            continue
        width = _markdown_separator_width(line)
        if width is not None:
            if not levels or width not in {len(levels[-1]), len(levels[-1]) + 1}:
                return None
            continue
        if '|' in line:
            columns = [part.strip() for part in line.strip('|').split('|')]
            if columns and not columns[0]:
                columns = columns[1:]  # Explicit empty method-header corner.
        elif '\t' in line or re.search(r'\S {2,}\S', line):
            columns = [part.strip() for part in re.split(r'\t+| {2,}', line)]
        else:
            columns = line.split()
        anchors = [i for i, word in enumerate(columns) if _label(word) in _ANCHORS]
        if anchors:
            columns = columns[anchors[-1] + 1:]
        if not columns:
            continue
        # Empty delimited cells, punctuation-only cells and prose are not
        # inferred as implicit spans or guessed dataset names.
        if (len(columns) > _MAX_COLUMNS or any(not part or not re.search(r'[\w]', part) for part in columns)
                or any(re.search(r'[.!?;:]$', part) for part in columns)):
            return None
        levels.append(columns)
    if not levels or len(levels) > _MAX_LEVELS:
        return None
    return levels


_INPUT_MARKS = re.compile(r'(?:[✓✔✗✘][ \t]+)+')


def _marked_task_header(header):
    """Read an explicit input-availability block before a task's dataset columns."""
    lines = header.strip().splitlines()
    if len(lines) != 2:
        return None
    heading = re.fullmatch(r'(?:algorithms?|methods?|models?)\s*training\s+(?:data|inputs?)\s+'
                           r'([\w-]+\s+tasks?)', lines[0].strip(), re.I)
    if not heading:
        return None
    columns = lines[1].split()
    count = 0
    while count < len(columns) and re.fullmatch('[A-Z]', columns[count]):
        count += 1
    flags, datasets = columns[:count], columns[count:]
    if (not flags or not datasets or len(columns) > _MAX_COLUMNS
            or len(set(flags)) != len(flags) or len(set(map(_label, datasets))) != len(datasets)
            or any(not re.fullmatch(r'[\w][\w.-]*', name) for name in datasets)):
        return None
    return {'name': heading[1], 'input_columns': flags, 'datasets': datasets}


def _marked_task_rows(text, group):
    """Only accept complete result rows; a second panel or prose terminates this scope."""
    if len(text) > 80000 or len(text.splitlines()) > 100:
        return False
    for line in text.splitlines():
        if not line.strip():
            continue
        marks = _INPUT_MARKS.search(line)
        if (not marks or marks.start() == 0 or not line[marks.start() - 1].isspace()
                or not re.fullmatch(r'[\w (][\w .()+/-]*', line[:marks.start()].strip())
                or len(marks[0].split()) > len(group['input_columns'])):
            return False
        cells, _ = _cells(line[marks.end():], allow_prefix=False)
        if cells is None or len(cells) != len(group['datasets']):
            return False
    return True


def _paths(levels):
    paths = [[label] for label in levels[0]]
    rules = ['original_header_order']
    for children in levels[1:]:
        previous = len(paths)
        if len(children) == previous:
            paths = [path + [child] for path, child in zip(paths, children)]
            rules.append('explicit_per_column_header')
            continue
        if len(children) < previous or len(children) % previous:
            return None, None
        width = len(children) // previous
        pattern = children[:width]
        # Only a fully repeated, nonduplicate child pattern establishes a
        # uniform subdivision in text. Omitted or uneven spans stay unknown.
        if (len({_label(x) for x in pattern}) != width
                or any([_label(x) for x in children[i:i+width]] != [_label(x) for x in pattern]
                       for i in range(0, len(children), width))):
            return None, None
        paths = [path + [children[i * width + j]]
                 for i, path in enumerate(paths) for j in range(width)]
        rules.append('complete_repeated_child_pattern')
    if len(paths) > _MAX_COLUMNS:
        return None, None
    return paths, rules


def _one_cell(text, start):
    missing = _MISSING.match(text, start)
    if missing:
        return {'missing': True, 'value': None, 'std': None,
                'span': [start, missing.end()]}, missing.end()
    match = _SCALAR.match(text, start)
    if match:
        value = metric_number(match['value'])
        std = metric_number(match['std'])
        if value is None or match['std'] is not None and (std is None or std < 0):
            return None, start
        return {'missing': False, 'value': value, 'std': std,
                'percent': bool(match['percent']), 'std_percent': bool(match['std_percent']),
                'footnote': match['footnote'],
                'span': [start, match.end()]}, match.end()
    if start < len(text) and text[start] == '(':
        end = text.find(')', start + 1)
        if end < 0 or '(' in text[start + 1:end]:
            return None, start
        pieces = text[start + 1:end].split(',')
        if len(pieces) < 2:
            return None, start  # (std), confidence intervals, etc. are ambiguous.
        parts, offset = [], start + 1
        for piece in pieces:
            leading = len(piece) - len(piece.lstrip())
            part, stop = _one_cell(text, offset + leading)
            if part is None or 'parts' in part or text[stop:offset + len(piece)].strip():
                return None, start
            parts.append(part)
            offset += len(piece) + 1
        return {'parts': parts, 'missing': False, 'span': [start, end + 1]}, end + 1
    return None, start


def _cells(text, *, allow_prefix=True):
    """Parse every result position; unknown text after the first cell is fatal."""
    delimited_width = None
    if '|' in text:
        parts = text.split('|')
        if not parts[0].strip():
            parts = parts[1:]  # The method-to-result separator is outside cells.
        if parts and not parts[-1].strip():
            parts = parts[:-1]  # Optional closing table delimiter.
        if not parts or any(not part.strip() for part in parts):
            return None, None  # Never discard an empty interior cell and shift.
        delimited_width = len(parts)
    cells, position = [], 0
    while position < len(text):
        while position < len(text) and (text[position].isspace() or text[position] == '|'):
            position += 1
        if position == len(text):
            break
        cell, stop = _one_cell(text, position)
        if cell is None:
            if cells or not allow_prefix:
                return None, None
            word = re.match(r'[^\s|()]+', text[position:])
            if (word is None or not re.fullmatch(r'[^\W\d][\w./+-]*', word.group())
                    or word.group().casefold() in {'inf', 'infinity', 'nan'}):
                return None, None
            position += len(word.group())
            continue
        if len(cells) >= _MAX_COLUMNS:
            return None, None
        cells.append(cell)
        position = stop
    if delimited_width is not None and len(cells) != delimited_width:
        return None, None
    return (cells, cells[0]['span'][0]) if cells else (None, None)


def _method_tail(method, row):
    method = str(method or '')
    if not method:
        return None
    # A model variant cannot be shortened to another row label. The method
    # must start the quoted row and end before whitespace or a cell delimiter.
    pattern = (r'^\s*\|?\s*' + r'\s+'.join(re.escape(x) for x in method.split())
               + r'(?:\s+\((?:ours|our method|this work)\))?(?=$|\s|\|)')
    match = re.match(pattern, row, re.I)
    if match and re.match(r'\s*\([A-Za-z]', row[match.end():]):
        return None  # An unselected named parenthetical variant is not metadata.
    return match.end() if match else None


def _leading_metadata_column(header):
    """Recognize one explicitly named field before a method-header anchor.

    This narrow text layout supports one identifier or comma-separated symbol
    list in that field. It does not discover a method by searching substrings
    inside arbitrary row prose or infer multiple omitted metadata columns.
    """
    matches = list(_METHOD_HEADER.finditer(header))
    if len(matches) != 1:
        return None
    anchor = matches[0]
    line_start = header.rfind('\n', 0, anchor.start()) + 1
    line_end = header.find('\n', anchor.end())
    line_end = len(header) if line_end < 0 else line_end
    prefix = header[line_start:anchor.start()]
    # Delimited/multiple metadata fields need their own complete cell layout;
    # this path only accepts the explicit single-field whitespace layout.
    label = prefix.strip()
    if (not label or len(label) > 100 or not header[anchor.end():line_end].strip()
            or re.search(r'[|\t\d.!?;:]', label)
            or not re.fullmatch(r'[^\W\d][\w /+-]*(?:[ \t]+[^\W\d][\w /+-]*)?', label)):
        return None
    leading = len(prefix) - len(prefix.lstrip())
    return {'header_quote': label,
            'header_prefix_span': [line_start + leading, anchor.start() - len(prefix) + len(prefix.rstrip())]}


def _metadata_method_tail(method, row, metadata):
    prefix = _METADATA_PREFIX.match(row)
    if metadata is None or prefix is None:
        return None, None
    method_start = prefix.end()
    tail = _method_tail(method, row[method_start:])
    if tail is None:
        return None, None
    end = method_start + tail
    return end, {**metadata, 'row_quote': prefix['value'],
                 'row_prefix_span': [prefix.start('value'), prefix.end('value')],
                 'method_quote': row[method_start:end], 'method_span': [method_start, end]}


def dataset_row_header(reference, row, header):
    """Recognize the other common orientation from explicit original labels.

    This establishes labels only. Full positional verification still requires
    the complete header, cells and their order in ``locate_table_value``.
    """
    if not isinstance(header, str) or not isinstance(row, str):
        return False
    method = reference.get('method')
    return bool(isinstance(method, str) and method.strip()
        and re.match(r'^\s*\|?\s*datasets?\b', header, re.I)
        and _method_tail(reference.get('dataset'), row) is not None
        and re.search(r'(?<![\w+.-])' + re.escape(method) + r'(?![\w+-]|\.[\w])', header, re.I))


def _metric_name(label):
    value = re.sub(r'\s*\((?:percent|percentage|%)\)\s*$', '', str(label), flags=re.I).strip()
    value = value.rstrip('%').strip()
    return norm_metric_key(value) if _METRIC_LABEL.fullmatch(value) else None


def _grouped_metric_header(header):
    """Read an explicit dataset/method corner and fully named metric columns.

    Some PDF extractors join adjacent labels and wrap inside ``Val. Acc.``.
    This bounded lexer consumes every character; neither row values nor the
    proposed metric determine the number or order of columns.
    """
    corner = re.match(r'^\s*datasets?\s+models?\s+', header, re.I)
    if corner is None:
        return None
    token = re.compile(
        r'(?:(?:train(?:ing)?|val(?:idation)?|test(?:ing)?)\.?\s*'
        r'(?:acc(?:uracy)?\.?|loss)|'
        r'(?:macro|micro|weighted)[_\s-]?f1(?:[_\s-]?score)?|'
        r'f1(?:[_\s-]?score)?|roc[_\s-]?auc|auc|acc(?:uracy)?\.?|'
        r'precision|recall|mse|rmse|mae|loss|'
        r'time(?:\s*\((?:seconds?|secs?|s)\))?|#(?:params|parameters))', re.I)
    labels, position = [], corner.end()
    while position < len(header):
        while position < len(header) and header[position].isspace():
            position += 1
        if position == len(header):
            break
        match = token.match(header, position)
        if match is None or len(labels) >= _MAX_COLUMNS:
            return None
        labels.append(header[position:match.end()])
        position = match.end()
    return labels if labels and any(metric_header_identity(x)[0] for x in labels) else None


def metric_header_identity(label):
    """Read one complete original metric label and its explicit split only."""
    if not isinstance(label, str):
        return None, None
    label = label.strip()
    match = re.match(r'^(train(?:ing)?|val(?:idation)?|test(?:ing)?)\.?\s*', label, re.I)
    split = None
    if match:
        prefix = match[1].casefold()
        split = 'train' if prefix.startswith('train') else 'validation' if prefix.startswith('val') else 'test'
        label = label[match.end():]
    return _metric_name(label.rstrip('.')), split


def _grouped_method_tail(reference, row):
    dataset = reference.get('dataset')
    if not isinstance(dataset, str) or not dataset.strip():
        return None
    match = re.match(r'^\s*' + re.escape(dataset) + r'\s*', row, re.I)
    if match is None:
        return None
    tail = _method_tail(reference.get('method'), row[match.end():])
    return match.end() + tail if tail is not None else None


def dataset_grouped_method(reference, row, header):
    """Recognize exact glued dataset/method labels; not a value verification."""
    return bool(isinstance(header, str) and isinstance(row, str)
                and _grouped_metric_header(header) and _grouped_method_tail(reference, row) is not None)


def _first_dataset_group(reference, quote, between, row_start, header_end):
    """Bind a first dataset label immediately adjacent to its first method.

    A later or wrapped group whose boundary cannot be reconstructed remains
    unknown. In particular a trailing dataset-name fragment after ``Other-``
    cannot become a new first group. A complete intervening numeric row could
    itself carry a glued new dataset label, so it cannot extend this scope.
    """
    dataset = str(reference.get('dataset') or '')
    if not dataset:
        return None
    nonempty = [(m.start(), m.group()) for m in re.finditer(r'[^\r\n]+', between) if m.group().strip()]
    if not nonempty:
        tail = _grouped_method_tail(reference, quote)
        if tail is None:
            return None
        leading = len(quote) - len(quote.lstrip())
        return tail, {'quote': quote[leading:leading + len(dataset)],
                      'span': [row_start + leading, row_start + leading + len(dataset)],
                      'basis': 'explicit_first_dataset_row_group'}
    offset, first = nonempty[0]
    # Only the immediately adjacent first method is certified. Complete rows
    # do not prove that an omitted/merged dataset boundary was not crossed.
    if len(nonempty) != 1 or _label(first) != _label(dataset):
        return None
    end = offset + len(first)
    tail = _method_tail(reference.get('method'), quote)
    if tail is None:
        return None
    leading = len(first) - len(first.lstrip())
    return tail, {'quote': first.strip(),
                  'span': [header_end + offset + leading, header_end + end - len(first) + len(first.rstrip())],
                  'basis': 'explicit_first_dataset_row_group'}


def _known_row_prefix(reference, prefix):
    """Only explicit dataset and evaluation-split labels are row metadata."""
    labels = {str(reference.get('dataset') or '')}
    selected = str(reference.get('split') or '').casefold()
    splits = {'test': ['test', 'testing'], 'train': ['train', 'training'],
              'validation': ['validation', 'valid', 'val']}
    labels.update(splits.get(selected, [label for group in splits.values() for label in group]))
    for label in sorted(filter(None, labels), key=len, reverse=True):
        prefix = re.sub(r'(?<![\w.-])' + re.escape(label) + r'(?![\w.-])', ' ', prefix, flags=re.I)
    return not prefix.strip(' \t\r\n|')


def _select(reference, paths, row_prefix):
    dataset = _label(reference.get('dataset'))
    selected_paths = [i for i, path in enumerate(paths) if any(_label(x) == dataset for x in path)]
    inline_dataset = bool(dataset and re.search(r'(?<![\w.-])' + re.escape(str(reference['dataset']))
                                               + r'(?![\w.-])', row_prefix, re.I))
    if not selected_paths:
        if not inline_dataset:
            return None, 'Dataset has no unique header or row label'
        metric = norm_metric_key(reference.get('name'))
        selected_paths = [i for i, path in enumerate(paths) if any(_metric_name(x) == metric for x in path)]
    else:
        metric_labels = {i: [_metric_name(x) for x in paths[i] if _label(x) != dataset]
                         for i in selected_paths}
        if any(any(names) for names in metric_labels.values()):
            metric = norm_metric_key(reference.get('name'))
            selected_paths = [i for i in selected_paths if metric in metric_labels[i]]
    labels = reference.get('column_labels')
    subgroup = reference.get('column_subgroup')
    if labels is not None:
        if (not isinstance(labels, list) or not labels or any(not isinstance(x, str) or not x.strip() for x in labels)):
            return None, 'column_labels must be a nonempty original header path'
        requested = [_label(x) for x in labels]
        # A single shared dataset-axis title adds no choice of metric, split
        # or variant. Retain that title in the verified original column path.
        if (requested == [dataset] and all(len(path) == 2 for path in paths)
                and len({_label(path[0]) for path in paths}) == 1
                and _label(paths[0][0]) in {'graph', 'graphs', 'dataset', 'datasets', 'benchmark', 'benchmarks'}):
            requested = [_label(paths[0][0]), dataset]
        selected_paths = [i for i in selected_paths if [_label(x) for x in paths[i]] == requested]
    if subgroup is not None:
        if not isinstance(subgroup, str) or not subgroup.strip():
            return None, 'column_subgroup must name an original header label'
        selected_paths = [i for i in selected_paths if any(_label(x) == _label(subgroup) for x in paths[i][1:])]
    if len(selected_paths) != 1:
        return None, 'Requested dataset/metric/header path is missing or ambiguous'
    return selected_paths[0], None


def _select_grouped(reference, paths):
    metric = norm_metric_key(reference.get('name'))
    split = str(reference.get('split') or '').casefold()
    candidates = []
    for index, path in enumerate(paths):
        name, label_split = metric_header_identity(path[-1])
        if name == metric and (label_split is None or split == label_split):
            candidates.append(index)
    labels = reference.get('column_labels')
    if labels is not None:
        if (not isinstance(labels, list) or not labels
                or any(not isinstance(x, str) or not x.strip() for x in labels)):
            return None, 'column_labels must be a nonempty original header path'
        candidates = [i for i in candidates if [_label(x) for x in paths[i]] == [_label(x) for x in labels]]
    subgroup = reference.get('column_subgroup')
    if subgroup is not None:
        if not isinstance(subgroup, str) or not subgroup.strip():
            return None, 'column_subgroup must name an original header label'
        candidates = [i for i in candidates if _label(subgroup) == _label(paths[i][-1])]
    if len(candidates) != 1:
        return None, 'Requested dataset/metric/header path is missing or ambiguous'
    return candidates[0], None


def _extraction_table_scope(text, header_span, row_span):
    """Locate one original numbered caption without inventing a quotation.

    This is used only to bound uninterpreted extraction noise between an
    otherwise complete header and result row. It does not supply a metric,
    uncertainty meaning, or any missing selected cell.
    """
    boundaries = list(re.finditer(
        r'(?im)^[ \t]*(?:Table|Figure|Fig\.|Section)[ \t]+\d+(?=[\s.:A-Za-z])', text))
    previous = [match for match in boundaries if match.start() < header_span[0]]
    if not previous:
        return None
    caption = previous[-1]
    if not re.match(r'Table[ \t]+\d+[A-Za-z]?[ \t]*[:.][ \t]+\S',
                    text[caption.start():].lstrip(), re.I):
        return None
    start = caption.start()
    quote = text[start:header_span[0]].rstrip()
    if not quote or len(quote) > 1600 or len(quote.splitlines()) > 6:
        return None
    first_line = quote.splitlines()[0]
    _, error = _span(text, first_line)
    if error:
        return None
    following = next((match for match in boundaries if match.start() > start), None)
    end = following.start() if following else len(text)
    if header_span[0] <= start + len(quote) - 1 or row_span[1] > end:
        return None
    return {'caption_quote': quote, 'caption_span': [start, start + len(quote)],
            'scope_span': [start, end], 'basis': 'unique_original_table_caption'}


def _body_layout(text, expected, *, extraction_noise=False):
    """Check intervening rows; return only unparsed, non-selected noise proof."""
    if len(text) > 80000 or len(text.splitlines()) > 100:
        return None
    noise, offset = [], 0
    for original in text.splitlines(keepends=True):
        line = original.rstrip('\r\n')
        line_start, offset = offset, offset + len(original)
        if not line.strip():
            continue
        if re.match(r'^\s*(?:table|figure|section)\b', line, re.I):
            return None
        width = _markdown_separator_width(line)
        if width is not None:
            if width != expected + 1:
                return None
            continue
        if '|' in line:
            columns = [column.strip() for column in line.strip().strip('|').split('|')]
            if len(columns) != expected + 1 or not re.search(r'[^\W\d]', columns[0]):
                return None
            if (columns[0].endswith(':') and not re.search(r'\d', columns[0])
                    and not any(columns[1:])
                    and not re.match(r'^(?:table|figure|section)\b', columns[0], re.I)):
                continue  # An explicit section row preserves the same columns.
            cells, _ = _cells('|'.join(columns[1:]), allow_prefix=False)
            if cells is None or len(cells) != expected:
                return None
            continue
        cells, prefix = _cells(line)
        if cells is not None and len(cells) == expected and prefix:
            continue
        if not extraction_noise:
            return None
        # These rows are never converted into measurements or used to select
        # columns. A complete selected mean/std row and a numbered caption are
        # separately required by the caller before enabling this path.
        kind = None
        numbers = r'(?:\d{1,3}(?:,\d{3})+|\d+)'
        if re.fullmatch(r'\s*#[A-Za-z][\w-]*\s+' + numbers
                        + (r'(?:\s+' + numbers + r')') * (expected - 1) + r'\s*', line):
            kind = 'count_metadata_row'
        elif re.fullmatch(r'\s*[A-Za-z]\([^\W\d_]\)' +
                          rf'(?:[ \t]+[+-]?\d+(?:\.\d+)?){{{expected}}}[ \t]*', line):
            # A symbol such as H(𝒢) can label one graph statistic per dataset.
            # Its aligned cells are never used as a method result.
            kind = 'numeric_metadata_row'
        elif (len(line.split()) == expected
              and all(part in {'±', '+/-', '\x06'} for part in line.split())):
            kind = 'detached_uncertainty_separators'
        elif (cells is not None and len(cells) == expected * 2 and prefix
              and re.fullmatch(r'\s*[^\W\d][\w./+-]*\s+', line[:prefix])
              and all(not cell.get('missing') and cell.get('std') is None
                      and not cell.get('footnote') and 'parts' not in cell for cell in cells)):
            kind = 'uninterpreted_doubled_numeric_row'
        elif expected > 1:
            # Some PDF extractors join a method, superscript footnote and the
            # first mean±SD without whitespace. Its first value is ambiguous.
            # Only recognize the shape of this neighboring row, never its data.
            glued = re.match(r'^\s*[A-Za-z][A-Za-z-]*\d+\.\d+\s*±\s*\d+(?:\.\d+)?(?=\s)', line)
            if glued:
                remaining, _ = _cells(line[glued.end():], allow_prefix=False)
                if remaining and len(remaining) == expected - 1 and all(
                        cell.get('std') is not None for cell in remaining):
                    kind = 'uninterpreted_joined_method_and_cell'
        if kind is None:
            return None
        noise.append({'kind': kind, 'quote': line, 'span': [line_start, line_start + len(line)],
                      'interpreted_as_values': False})
    return noise


def _between_rows(text, expected):
    return _body_layout(text, expected) is not None


def _percentage_columns(reference, header, page, header_span, row_span):
    """Recognize a numbered, single-dataset table with a percentage parameter axis."""
    match = re.fullmatch(r'(?P<axis>[A-Za-z][A-Za-z -]{0,70}\b(?:rate|ratio|probability|density|percentage))'
                         r'(?P<columns>(?:[ \t]+\d+(?:\.\d+)?%){2,64})', header, re.I)
    if not match:
        return None
    labels = match['columns'].split()
    requested = reference.get('column_labels')
    if (len(set(labels)) != len(labels) or not isinstance(requested, list)
            or len(requested) != 1 or requested[0] not in labels):
        return None
    scope = _extraction_table_scope(page, header_span, row_span)
    dataset = reference.get('dataset')
    if not scope or not isinstance(dataset, str) or not dataset.strip():
        return None
    caption = scope['caption_quote']
    if not re.search(r'\b(?:in|on|for)\s+(?:the\s+)?' + re.escape(dataset.strip())
                     + r'(?:\s+data\s*set)?[.]?\s*$', caption, re.I):
        return None
    between = page[header_span[1]:row_span[0]].strip().splitlines()
    if len(between) > 100 or len(caption.splitlines()) != 1:
        return None
    pending, block = [], None
    for line in between:
        line = line.strip()
        if not line:
            continue
        if re.match(r'(?:table|figure|section)\b', line, re.I) or re.search(r'\d%\s+\d', line):
            return None
        if re.fullmatch(r'[A-Za-z-]+(?: [A-Za-z-]+){0,2}', line):
            pending.append(line)
            if len(pending) > 3:
                return None
            continue
        if line.split() == ['|'] * len(labels):
            continue
        body = line.removeprefix('(%)').lstrip()
        cells, prefix = _cells(body)
        if cells is None or len(cells) != len(labels):
            return None
        if pending and prefix:
            # Some PDF extractors join the last group word and first method.
            # Keep the original text so readers can inspect that boundary.
            block = '\n'.join([*pending, body[:prefix].strip()])
        pending.clear()
    if pending:
        block = '\n'.join(pending)
    return {'caption_quote': caption, 'dataset': dataset, 'axis_quote': match['axis'],
            'labels': labels, 'index': labels.index(requested[0]), 'block_leading_text': block}


def _metadata_body_layout(text, expected):
    """Check complete neighboring logical rows under the same named field.

    PDF extraction may wrap a mean, uncertainty separator and deviation onto
    separate physical lines. Every logical row must retain its explicit leading
    field, textual method and exactly the full number of result columns. These
    nonselected rows never supply a value or change the selected row's bytes.
    """
    if len(text) > 80000 or len(text.splitlines()) > 100:
        return None
    groups, current, offset = [], None, 0
    for original in text.splitlines(keepends=True):
        line = original.rstrip('\r\n')
        start, offset = offset, offset + len(original)
        if not line.strip():
            continue
        if _METADATA_PREFIX.match(line):
            if current is not None:
                groups.append(current)
            current = [start, offset]
        elif current is not None and re.fullmatch(r'[\s\d.eE+%/±,|\-\x06]+', line):
            current[1] = offset
        else:
            return None
    if current is not None:
        groups.append(current)
    evidence = []
    for start, end in groups:
        quote = text[start:end].rstrip('\r\n')
        prefix = _METADATA_PREFIX.match(quote)
        candidates = []
        for match in re.finditer(r'(?<![\w.])' + NUMBER_PATTERN + r'(?![\w.])', quote[prefix.end():], re.I):
            position = prefix.end() + match.start()
            method = quote[prefix.end():position].strip()
            if not method or '\n' in method or not re.search(r'[^\W\d]', method):
                continue
            outside_citations = re.sub(r'\([^()]*\)', '', method)
            if (re.search(r'[()%±\x06]', outside_citations)
                    or re.search(r'(?<![\w./+-])' + NUMBER_PATTERN + r'(?![\w./+-])',
                                 outside_citations, re.I)):
                continue  # Never absorb an earlier result into a method label.
            cells, first = _cells(quote[position:], allow_prefix=False)
            if cells is not None and len(cells) == expected and first == 0:
                candidates.append(position)
        if len(candidates) != 1:
            return None
        evidence.append({'kind': 'explicit_metadata_result_row', 'quote': quote,
                         'span': [start, start + len(quote)], 'interpreted_as_values': False})
    return evidence


def _tuple_metric(reference, cells, page_text, header_start):
    caption = reference.get('metric_quote')
    if not isinstance(caption, str) or not caption.strip():
        return None, 'unknown', 'Tuple cells require an exact ordered metric caption'
    if len(caption) > _MAX_QUOTE or caption not in page_text:
        return None, 'rejected', 'Tuple metric caption is not exact same-page evidence'
    # A later table's caption or unrelated distant text cannot select a tuple
    # component in this table. The caller also validates the cited PDF hash.
    caption_span, caption_error = _span(page_text, caption)
    if (caption_error or caption_span[1] > header_start
            or page_text[caption_span[1]:header_start].strip()):
        return None, 'unknown', 'Tuple metric caption is not bound to this table'
    orders = []
    for group in re.findall(r'\(([^()]*)\)', caption):
        names = [_metric_name(x.strip()) for x in group.split(',')]
        if len(names) >= 2 and all(names) and len(set(names)) == len(names):
            orders.append(names)
    if not orders or any(order != orders[0] for order in orders):
        return None, 'unknown', 'Tuple metric order is absent or ambiguous'
    metric = norm_metric_key(reference.get('name'))
    if metric not in orders[0]:
        return None, 'unknown', 'Requested metric is absent from the tuple caption'
    widths = {len(cell['parts']) for cell in cells if 'parts' in cell}
    if widths != {len(orders[0])} or any('parts' not in cell and not cell.get('missing') for cell in cells):
        return None, 'unknown', 'Tuple width does not match the ordered metric caption'
    return orders[0].index(metric), None, None


def locate_table_value(reference, quote, header, *, page_text=None, layout_reader=None, page_number=None):
    """Locate a requested column in unchanged, already hash-validated PDF text.

    ``column_labels`` selects an original header path, e.g. ``['dataset', 'Fixed']``.
    A dataset leaf may omit a shared axis title such as "Graph".
    ``column_subgroup`` selects one explicit child.
    Neither the proposed number nor ``column_verified`` selects a position.
    ``verified`` certifies text position only, never independent reproduction.
    Every offset is zero-based; ``cell_span`` is relative to ``quote``.
    Unsupported/ambiguous structures return ``unknown``. Exact-location
    contradictions and selected missing cells return ``rejected``.
    """
    if not isinstance(reference, dict):
        return _result('rejected', 'Reference must be an object')
    if metric_number(reference.get('value')) is None:
        return _result('rejected', 'Reference value must be a finite number')
    if reference.get('std') is not None:
        deviation = metric_number(reference['std'])
        if deviation is None or deviation < 0:
            return _result('rejected', 'Reference standard deviation must be finite and nonnegative')
    if not all(isinstance(x, str) and x.strip() for x in (quote, header)):
        return _result('unknown', 'An exact complete row and header are required')
    if not isinstance(page_text, str) or not page_text:
        return _result('unknown', 'Same-page text is required to establish complete rows and headers')
    if len(quote) > _MAX_QUOTE or len(header) > _MAX_QUOTE or len(page_text) > _MAX_PAGE:
        return _result('unknown', 'Table evidence exceeds the bounded text budget')
    row_span, row_error = _span(page_text, quote)
    header_span, header_error = _span(page_text, header)
    table_scope = None
    if row_error == 'missing' or header_error == 'missing':
        return _result('rejected', 'Row/header is not exact same-page evidence')
    if row_error or header_error:
        scoped = _caption_scope(reference, page_text, quote, header)
        if scoped is None:
            return _result('unknown', 'Repeated row/header text cannot identify a unique table')
        row_span, header_span, table_scope = scoped
    if not _whole_lines(page_text, row_span) or not _whole_lines(page_text, header_span):
        return _result('unknown', 'A truncated physical row or header cannot establish column positions')
    if header_span[1] >= row_span[0]:
        return _result('unknown', 'The complete header must precede its method row')
    from src.author_annotated_table import locate_annotated_value
    annotated = locate_annotated_value(reference, quote, header, page_text, row_span, header_span)
    if annotated is not None:
        return annotated
    from src.author_variant_table import locate_variant_value
    variant = locate_variant_value(reference, quote, header, page_text, row_span, header_span)
    if variant is not None:
        return variant
    transposed = dataset_row_header(reference, quote, header)
    selected_reference = dict(reference)
    if transposed:
        selected_reference.update(method=reference['dataset'], dataset=reference['method'])
    grouped_labels = None if transposed else _grouped_metric_header(header)
    dataset_group = None
    between = page_text[header_span[1]:row_span[0]]
    group = (_first_dataset_group(reference, quote, between, row_span[0], header_span[1])
             if grouped_labels else None)
    start = _method_tail(selected_reference.get('method'), quote)
    if group is not None:
        start, dataset_group = group
    metadata = None if transposed else _leading_metadata_column(header)
    metadata_location = None
    if start is None:
        start, metadata_location = _metadata_method_tail(selected_reference.get('method'), quote, metadata)
    if start is None:
        return _result('rejected', 'Quoted method row does not match the requested method variant')
    marked_group = _marked_task_header(header) if not transposed else None
    if marked_group:
        while start < len(quote) and quote[start].isspace():
            start += 1
        marks = _INPUT_MARKS.match(quote, start)
        if not marks or len(marks[0].split()) > len(marked_group['input_columns']):
            return _result('unknown', 'Expected the declared training input marks before the result cells')
        start = marks.end()
    cells, first_cell = _cells(quote[start:])
    if cells is None:
        return _result('unknown', 'The complete result row contains unsupported or unparsed cells')
    if not _known_row_prefix(selected_reference, quote[start:start + first_cell]):
        return _result('unknown', 'Unparsed row labels may identify another method or dataset')
    for cell in cells:
        for part in [cell, *cell.get('parts', [])]:
            part['span'] = [x + start for x in part['span']]
    levels = _header_levels(header)
    paths, rules = _paths(levels) if levels else (None, None)
    parameter_axis = _percentage_columns(reference, header, page_text, header_span, row_span)
    if parameter_axis:
        paths = [[label] for label in parameter_axis['labels']]
        rules = ['single_dataset_caption_and_explicit_parameter_column']
    if marked_group:
        paths = [[dataset] for dataset in marked_group['datasets']]
        rules = ['explicit_task_dataset_columns_after_input_marks']
    if dataset_group is not None:
        paths = [[dataset_group['quote'], label] for label in grouped_labels]
        rules = ['complete_named_metric_header', dataset_group['basis']]
    positioned = None
    if ((paths is None or len(cells) != len(paths)) and layout_reader is not None
            and not (parameter_axis or marked_group or dataset_group or transposed)):
        from src.author_pdf_layout import positioned_table_columns
        positioned = positioned_table_columns(header, between, quote, cells,
                                              layout_reader(page_number), page_number, page_text, _one_cell)
        if positioned:
            paths = [[label] for label in positioned['labels']]
            rules = ['aligned_columns_in_frozen_pdf_layout']
    if paths is None or len(cells) != len(paths):
        return _result('unknown', 'Complete header/row widths do not establish a unique table layout')
    intervening = [] if dataset_group is not None or parameter_axis or positioned else _body_layout(between, len(paths))
    if marked_group:
        if not _marked_task_rows(between, marked_group):
            return _result('unknown', 'Selected task header is separated from its row by an incompatible panel')
        intervening = []
    if intervening is None and metadata_location is not None:
        intervening = _metadata_body_layout(between, len(paths))
    if intervening is None and all(cell.get('std') is not None and 'parts' not in cell for cell in cells):
        # Lost separators in another row cannot repair the selected row. Only
        # bound, non-selected table noise is tolerated; all selected cells were
        # parsed above from their unchanged complete physical row.
        scope = table_scope or _extraction_table_scope(page_text, header_span, row_span)
        if scope is not None:
            intervening = _body_layout(between, len(paths), extraction_noise=True)
            if intervening is not None:
                table_scope = scope
    if intervening is None:
        return _result('unknown', 'Header is incomplete or separated from the row by another table/prose')
    if parameter_axis:
        index, selection_error = parameter_axis['index'], None
    elif dataset_group is not None:
        index, selection_error = _select_grouped(reference, paths)
    else:
        index, selection_error = _select(selected_reference, paths, quote[start:start + first_cell])
    if index is None:
        return _result('unknown', selection_error)
    selected = cells[index]
    evidence = {'column_index': index, 'column_labels': paths[index], 'column_count': len(paths),
                'orientation': 'datasets_in_rows' if transposed else 'methods_in_rows',
                'row_span': row_span, 'header_span': header_span, 'basis': rules,
                'cell_span': selected['span'], 'cell_quote': quote[slice(*selected['span'])]}
    if positioned:
        evidence['positioned_table'] = positioned
    if metadata_location is not None:
        evidence['leading_metadata'] = metadata_location
        evidence['basis'].append('explicit_leading_metadata_column')
    if marked_group:
        evidence['task_group'] = marked_group
    if parameter_axis:
        evidence['parameter_axis'] = parameter_axis
    if dataset_group is not None:
        evidence['dataset_group'] = dataset_group
    if table_scope is not None:
        evidence['table_scope'] = table_scope
        evidence['basis'].append(table_scope['basis'])
    if intervening:
        evidence['intervening_layout'] = [{**item,
            'span': [offset + header_span[1] for offset in item['span']]} for item in intervening]
    if selected.get('footnote'):
        return _result('unknown', 'Selected value has a footnote requiring its original condition', **evidence)
    if selected.get('missing'):
        return _result('rejected', 'Quoted dataset/metric column has no reported value', **evidence)
    if 'parts' in selected:
        metric_index, status, reason = _tuple_metric(reference, cells, page_text, header_span[0])
        if metric_index is None:
            return _result(status, reason, **evidence)
        selected = selected['parts'][metric_index]
        evidence.update(metric_index=metric_index, metric_span=selected['span'],
                        metric_quote=quote[slice(*selected['span'])])
        evidence['basis'].append('exact_ordered_tuple_metric_caption')
        if selected.get('missing'):
            return _result('rejected', 'Quoted dataset/metric column has no reported value', **evidence)
    elif any('parts' in cell for cell in cells):
        return _result('unknown', 'Mixed scalar and tuple columns do not establish the metric position', **evidence)
    evidence.update(value=selected['value'], std=selected['std'])
    proposed = metric_number(reference.get('value'))
    if proposed is not None and proposed != selected['value']:
        return _result('rejected', 'Reference value does not belong to the quoted dataset/metric column', **evidence)
    if reference.get('std') is not None and metric_number(reference['std']) != selected['std']:
        return _result('rejected', 'Reference standard deviation does not belong to the quoted dataset/metric column', **evidence)
    return _result('verified', 'Complete same-page header and row identify one explicit value position', **evidence)
