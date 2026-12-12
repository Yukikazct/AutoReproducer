"""Bind an explicitly selected paper table to a cited original row and dataset column."""
import hashlib
import re

from src.author_annotated_table import annotated_dataset_header, reports_percent_accuracy
from src.author_table_evidence import locate_table_value
from src.experiment_request import _NUMBER


_CAPTION = re.compile(rf'^[ \t]*Table[ \t]+({_NUMBER})[ \t]*[:.][ \t]+\S[^\r\n]*', re.I | re.M)
_BOUNDARY = re.compile(r'^[ \t]*(?:Table|Figure|Fig\.|Section)[ \t]+\d+(?=[\s.:A-Za-z])', re.I | re.M)
_MENTION = re.compile(rf'\bTable[ \t]+({_NUMBER})(?!\w|\.\d|[ \t]*[-–][ \t]*\d)', re.I)


def _cited_span(refs, page, start, end):
    """An excerpt repeated elsewhere cannot independently locate the selected row."""
    text = page['text']
    for ref in refs:
        if ref.get('source') != 'pdf' or ref.get('page') != page['page'] or ref.get('sha256') != page['sha256']:
            continue
        quote = ref['quote']
        offset = text.find(quote)
        if offset >= 0 and text.find(quote, offset + 1) < 0 and offset <= start and end <= offset + len(quote):
            return ref['id']


def _table_cell(metric, method, dataset, page, caption, refs):
    text = page['text']
    boundary = _BOUNDARY.search(text, caption.end())
    table = text[caption.end():boundary.start() if boundary else len(text)]
    lines = [line.strip() for line in table.splitlines() if line.strip()]
    if len(lines) > 120:
        raise ValueError('Requested table exceeds the supported single-page evidence window')
    row_label = re.compile(r'^\|?\s*(?:' + re.escape(method) + '|' + re.escape(dataset) + r')(?=[\s|])', re.I)
    column_label = re.compile(r'(?<![\w.+-])(?:' + re.escape(dataset) + '|' + re.escape(method)
                              + r')(?![\w.+-])', re.I)
    reference = {'method': method, 'dataset': dataset, 'name': metric['name'],
                 'value': metric['reference'], 'metric_quote': caption[0].strip()}
    cells = {}
    rows = [(index, row) for index, row in enumerate(lines) if row_label.match(row) and re.search(r'\d', row)]
    if len(rows) != 1:
        raise ValueError('Requested paper table needs one original method or dataset row')
    index, row = rows[0]
    for position, last_header_line in enumerate(lines[:index]):
        if not column_label.search(last_header_line) and not annotated_dataset_header(last_header_line):
            continue
        for start in range(position, max(-1, position - 3), -1):
            header = '\n'.join(lines[start:position + 1])
            located = locate_table_value(reference, row, header, page_text=text)
            # The proposed value must not choose between ambiguous column positions.
            if 'column_index' not in located or 'cell_span' not in located:
                continue
            row_start, row_end = located['row_span']
            if not (caption.end() <= located['header_span'][0] < row_start < row_end
                    <= (boundary.start() if boundary else len(text))):
                continue
            key = (row_start, tuple(located['cell_span']))
            cells.setdefault(key, located)
    if len(cells) != 1:
        raise ValueError('Requested paper table lacks one unambiguous original method/dataset cell')
    cell = next(iter(cells.values()))
    cited = _cited_span(refs, page, *cell['row_span'])
    if cell['status'] != 'verified' or not cited:
        raise ValueError('Requested paper table cell differs from the reference or is absent from its PDF citations')
    if cell.get('dataset_definition') and not (
            reports_percent_accuracy(cell['caption_quote']) and metric['name'] == 'accuracy'
            and metric.get('unit') == 'percent'):
        raise ValueError('Requested paper table metric or unit lacks an explicit matching annotated score caption')
    return {'metric': metric['name'], 'reference': cell['value'], 'row_span': cell['row_span'],
            'header_span': cell['header_span'], 'column_index': cell['column_index'],
            'cell_quote': cell['cell_quote'], 'citation': cited,
            **{key: cell[key] for key in ('condition', 'dataset_definition') if key in cell}}


def _matching_view(matches):
    """Use a generated Markdown view only when the original contains every same row."""
    from src.pdf_markdown import TABLE_VIEW_SEPARATOR
    if len(matches) != 2 or matches[0][0] is not matches[1][0]:
        return None
    page, original = matches[0]
    view = matches[1][1]
    text = page['text']
    if text.count(TABLE_VIEW_SEPARATOR) != 1 or original[0] != view[0]:
        return None
    split = text.index(TABLE_VIEW_SEPARATOR)
    if not original.start() < split < view.start():
        return None
    boundary = _BOUNDARY.search(text, view.end())
    block = text[view.start():boundary.start() if boundary else len(text)].strip()
    caption, _, grid = block.partition('\n\n')
    rows = grid.strip().splitlines()
    if len(rows) < 3 or not all(row.startswith('|') and row.endswith('|') for row in rows):
        return None
    cells = [[item.strip() for item in row[1:-1].split('|')] for row in rows]
    if (len(cells[0]) < 2 or any(len(row) != len(cells[0]) for row in cells)
            or not all(re.fullmatch(r':?-{3,}:?', item) for item in cells[1])
            or any(not item for row in cells[2:] for item in row)):
        return None
    # No cell, row or column is selected by the proposed score. Reject
    # shifted labels or conflicting views even when the target cell agrees.
    rendered = [*caption.splitlines(), ' '.join(cells[0]), *(' '.join(row) for row in cells[2:])]
    physical = text[original.start():split].splitlines()
    if len(physical) < len(rendered) or any(left.split() != right.split() for left, right in zip(physical, rendered)):
        return None
    return page, original, view


def _selected_caption(number, pdf, *, row_start=None):
    pages = (pdf or {}).get('pages', [])
    matches = [(page, match) for page in pages for match in _CAPTION.finditer(page['text'])
               if match[1].casefold() == number]
    if len(matches) == 2 and (same := _matching_view(matches)):
        page, original, view = same
        matches = [(page, view if row_start is None or row_start > view.end() else original)]
    if len(matches) != 1:
        raise ValueError('Requested paper table needs one uniquely numbered original PDF caption: Table ' + number)
    page, caption = matches[0]
    if hashlib.sha256(page['text'].encode('utf-8')).hexdigest() != page['sha256']:
        raise ValueError('Original PDF page for the requested table changed')
    return page, caption


def check_comparison_table(number, pdf, reference, refs):
    """The comparison's independently located original cell must belong to this caption."""
    cell = reference.get('column_evidence') or {}
    page, caption = _selected_caption(number, pdf, row_start=(cell.get('row_span') or [None])[0])
    if cell.get('status') != 'verified' or cell.get('page_sha256') != page['sha256'] or cell.get('page') != page['page']:
        raise ValueError('Comparison lacks a verified original cell on the requested table page')
    boundary = _BOUNDARY.search(page['text'], caption.end())
    row_start, row_end = cell['row_span']
    after_caption = (caption.end() <= cell['header_span'][0] < row_start < row_end
                     <= (boundary.start() if boundary else len(page['text'])))
    positioned_caption = (cell.get('positioned_table') or {}).get('caption_quote')
    if positioned_caption:
        belongs = (bool(pdf.get('sha256')) and cell.get('pdf_sha256') == pdf['sha256']
                   and cell['header_span'][0] < row_start < row_end <= caption.start()
                   and positioned_caption.splitlines()[0].strip() == caption[0].strip()
                   and page['text'][caption.start():].lstrip(' \t').startswith(positioned_caption))
    else:
        belongs = after_caption
    if not belongs or not _cited_span(refs, page, row_start, row_end):
        raise ValueError('Compared cell is outside the requested table or its cited original row')
    return {'table': number, 'page': page['page'], 'caption': caption[0].strip()}


def bind_requested_table(protocol, number, pdf):
    page, caption = _selected_caption(number, pdf)
    method, dataset = protocol['method']['name'], protocol['dataset']['name']
    citations = {ref['id']: ref for ref in protocol.get('citations', [])}
    cells = []
    for metric in protocol.get('metrics', []):
        mentions = {item.casefold() for item in _MENTION.findall(metric.get('table_context', ''))}
        if mentions != {number}:
            raise ValueError('Selected metric table_context must identify only requested Table ' + number)
        refs = [citations[key] for key in metric['citations'] if key in citations]
        cells.append(_table_cell(metric, method, dataset, page, caption, refs))
    if not cells:
        raise ValueError('Requested table selection needs a source-bound protocol metric')
    return {'table': number, 'page': page['page'], 'page_sha256': page['sha256'],
            'caption': caption[0].strip(), 'method': method, 'dataset': dataset, 'cells': cells}
