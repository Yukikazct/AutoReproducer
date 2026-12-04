"""Read abbreviated dataset columns whose scores carry parenthesized conditions."""
import re

from src.runtime_metrics import metric_number


_HEADER = re.compile(r'(?:Methods?|Models?)[ \t]+((?:[A-Za-z][\w-]*\.?[ \t]+){2,32})Avg\.[ \t]+Rank', re.I)
_NAME = r'[A-Za-z][\w-]*'
_NAMES = re.compile(rf'\b(\d{{1,2}})\s+datasets?\s*:\s*({_NAME}(?:\s*,\s*{_NAME})*?'
                    rf'\s*,?\s+and\s+{_NAME})\.(?=\s|$)', re.I)
_VALUE = r'\d+(?:\.\d+)?'
_TERM = r'\d+(?:\s*[-–]\s*\d+)?'
_CELL = re.compile(rf'\s+({_VALUE})\s*±\s*({_VALUE})\s*'
                   rf'(\((?:N/A|{_TERM}(?:\s*,\s*{_TERM})*)\))')
_CAPTION = re.compile(r'(?im)^[ \t]*Table[ \t]+(\d+[A-Za-z]?)[ \t]*[:.][ \t]+[^\r\n]+')
_BOUNDARY = re.compile(r'(?im)^[ \t]*(?:Table|Figure|Fig\.|Section)[ \t]+\d+(?=[\s.:A-Za-z])')
_ROW_START = re.compile(rf'\S+[ \t]+(?:{_VALUE}(?=\s|±)|[-–—]+(?=\s)|N/A(?=\s))')
_UNCERTAIN = re.compile(r"\b(?:not|no|never|neither|nor|without|unless|if|may|might|except|excluding)\b"
                        r"|n['’]t\b", re.I)


def annotated_dataset_header(line):
    return isinstance(line, str) and _HEADER.fullmatch(line) is not None


def reports_percent_accuracy(caption):
    # A target accuracy used to measure time, or a gain in accuracy, has
    # different units from the score. Require the named absolute measure.
    return isinstance(caption, str) and re.fullmatch(
        r'Table\s+\d+[A-Za-z]?\s*[:.]\s+(?:(?:summary of|average|mean)\s+)?'
        r'(?:(?:fully?[- ]supervised|semi[- ]supervised|test|classification)\s+)*'
        r'accuracy\s*\(%\)\s*(?:±\s*(?:stdev|std\.?|standard deviation)\s*)?'
        r'(?:(?:over|across|on)\s+\d+\s+datasets?)?\s*\.?', caption, re.I) is not None


def _dataset_names(body, labels, number):
    # The list and the statement attributing the measurements to this table
    # must belong to the same passage, without an intervening table reference.
    matches = []
    for found in _NAMES.finditer(body):
        lead = re.split(r'[.!?]', body[max(0, found.start() - 320):found.start()])[-1]
        if (not re.search(r'\b(?:we\s+use|(?:evaluate|compare|test)\b[^.!?]{0,180}?\b(?:on|using))\s+$',
                          lead, re.I) or _UNCERTAIN.search(lead)):
            continue
        passage = re.split(r'\n[ \t]*\n|\n(?=\d+\.\d+\s)', body[found.end():found.end() + 1000], 1)[0]
        table = re.search(r'\bTable\s+(\d+[A-Za-z]?)(?!\w|\.\d)', passage, re.I)
        if not table or table[1].casefold() != number.casefold():
            continue
        statement = re.split(r'[.!?]', passage[:table.start()])[-1]
        if (not re.search(r'\b(?:we|and)\s+(?:report|present)\b[^.!?]{0,170}\bin\s*$', statement, re.I)
                or _UNCERTAIN.search(statement)):
            continue
        meaning = re.match(r'\.\s*(?:(?:We note that\s+)?(?:here\s+)?the\s+)?(?:numbers|values) in the\s+'
                           r'parentheses (?:again )?(?:correspond to|denote|indicate)\s+'
                           r'([^.!?()]{2,100}?)(?=\s*(?:[.]|\(e\.g\.))',
                           passage[table.end():], re.I)
        if not meaning:
            continue
        names = re.findall(_NAME, found[2])
        names = [name for name in names if name.casefold() != 'and']
        if int(found[1]) != len(names) or len(names) != len(labels):
            return None
        # Each abbreviation must independently match exactly one name, and
        # those matches must occur in the printed order for every column.
        for label, expected in zip(labels, names):
            candidates = [name for name in names if (
                name.casefold().startswith(label[:-1].casefold()) if label.endswith('.')
                else name.casefold() == label.casefold())]
            if candidates != [expected]:
                return None
        end = found.end() + table.end() + meaning.end()
        matches.append((names, body[found.start():end], meaning[1].strip()))
    return matches[0] if len(matches) == 1 else None


def _row(line, width):
    label = re.match(r'[^\s]+', line)
    if not label:
        return None
    cells, end = [], label.end()
    for _ in range(width):
        cell = _CELL.match(line, end)
        if not cell:
            return None
        cells.append(cell)
        end = cell.end()
    if re.fullmatch(rf'\s+{_VALUE}\s*', line[end:]):
        return label[0], cells


def locate_annotated_value(reference, quote, header, page, row_span, header_span):
    heading = _HEADER.fullmatch(header)
    if not heading or not _CELL.search(quote):
        return None
    unknown = {'status': 'unknown', 'reason': 'Annotated dataset columns require a unique ordered dataset list, '
               'complete score/condition rows and their original table legend'}
    labels = heading[1].split()
    captions = list(_CAPTION.finditer(page, 0, header_span[0]))
    if not captions:
        return unknown
    caption = captions[-1]
    if (page[caption.end():header_span[0]].strip()
            or (reference.get('metric_quote') and reference['metric_quote'] != caption[0].strip())):
        return unknown
    boundary = _BOUNDARY.search(page, header_span[1])
    body = page[header_span[1]:boundary.start() if boundary else len(page)]
    definitions = _dataset_names(body, labels, caption[1])
    if not definitions or len(set(name.casefold() for name in labels)) != len(labels):
        return unknown
    names, legend, meaning = definitions
    index = next((i for i, pair in enumerate(zip(labels, names))
                  if any(str(reference.get('dataset')).casefold() == value.casefold() for value in pair)), None)
    if (index is None or reference.get('column_subgroup') is not None
            or reference.get('column_labels') not in (None, [labels[index]])):
        return unknown
    # All adjacent score rows, including those following the selected row,
    # must have a score and a condition per dataset, followed by one rank.
    seen, selected, ended = set(), None, False
    for line in body.strip('\r\n').splitlines():
        if not _ROW_START.match(line):
            ended = True
            continue
        parsed = _row(line, len(labels))
        if ended and not parsed:
            continue
        if ended or not parsed or parsed[0].casefold() in seen:
            return unknown
        method, cells = parsed
        seen.add(method.casefold())
        if line == quote and method.casefold() == str(reference.get('method')).casefold():
            selected = cells[index]
    if selected is None or len(seen) < 2 or selected[3] == '(N/A)':
        return unknown
    value, std = map(float, selected.group(1, 2))
    match = (value == metric_number(reference.get('value')) and
             (reference.get('std') is None or std == metric_number(reference['std'])))
    return {'status': 'verified' if match else 'rejected',
            'reason': 'Original annotated dataset cell' if match else 'Different value in the quoted dataset/metric column',
            'value': value, 'std': std, 'row_span': row_span, 'header_span': header_span,
            'cell_span': [selected.start(1), selected.end()], 'cell_quote': quote[selected.start(1):selected.end()],
            'column_index': index, 'column_labels': [labels[index]], 'column_count': len(labels),
            'orientation': 'methods_in_rows', 'basis': ['ordered_dataset_names_and_annotated_cells'],
            'dataset_definition': {'label': labels[index], 'name': names[index], 'quote': legend},
            'condition': {'quote': selected[3], 'meaning': meaning},
            'caption_quote': caption[0].strip(), 'summary_column': 'Avg. Rank'}
