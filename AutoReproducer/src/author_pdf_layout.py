"""Recover physical table columns from the same frozen PDF as the quoted text."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

_LIGATURES = str.maketrans({'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl'})


def pdf_layout_reader(path, expected_hash):
    """Read only requested pages, sharing one verified byte snapshot per comparison."""
    @lru_cache(maxsize=1)
    def reader():
        from pypdf import PdfReader
        with Path(path).open('rb') as source:
            payload = source.read(30 * 1024 * 1024 + 1)
        if len(payload) <= 30 * 1024 * 1024 and sha256(payload).hexdigest() == expected_hash:
            return PdfReader(BytesIO(payload))

    @lru_cache(maxsize=4)
    def page(number):
        try:
            pdf = reader()
            if pdf is not None and 1 <= number <= len(pdf.pages):
                text = pdf.pages[number - 1].extract_text(extraction_mode='layout')
                if text and len(text) <= 2 * 1024 * 1024:
                    return text
        except Exception:
            # Damaged or unavailable optional layout must preserve the text-only verdict.
            pass
        return ''

    return page


def _compact(text):
    return ''.join(text.split())


def _canonical_fields(line, bounds):
    """Allow missing spaces inside one field, never a split of an original token."""
    words = iter(line.split())
    fields = []
    for bound in bounds:
        remaining = _compact(bound[0])
        parts = []
        while remaining:
            word = next(words, None)
            if word is None or not remaining.startswith(word):
                return None
            parts.append(word)
            remaining = remaining[len(word):]
        fields.append(' '.join(parts))
    return fields if next(words, None) is None else None


def _caption_before_header(lines, header_index, row_index, page_text, row, aligned_row):
    """Require the whole layout caption to occur uniquely in the canonical text."""
    preceding = lines[max(0, header_index - 6):header_index]
    starts = [i for i, line in enumerate(preceding) if re.match(r'^\s*Table\s+\d+[a-z]?\s*[:.]\s+', line, re.I)]
    if not starts:
        return None

    def normalized(value):
        return ' '.join(value.translate(_LIGATURES).split())

    layout_caption = normalized(' '.join(preceding[starts[-1]:]))
    # Canonical PDF text can put a bottom caption after the rows even when
    # the position extractor orders it above the header. Match both copies.
    captions = list(re.finditer(r'(?im)^[ \t]*Table[ \t]+\d+[a-z]?[ \t]*[:.][ \t]+', page_text))
    matches = []
    for match in captions:
        end = match.start()
        for line in page_text[match.start():match.start() + 1600].splitlines(keepends=True)[:12]:
            end += len(line)
            excerpt = page_text[match.start():end].strip()
            if normalized(excerpt) == layout_caption and excerpt.endswith('.'):
                matches.append(excerpt)
                break
    if len(matches) != 1:
        return None
    caption = matches[0]
    row_end = page_text.index(row) + len(row)
    caption_start = page_text.index(caption)
    if caption_start < row_end:
        return None
    # Everything between this row and its caption must remain at the same
    # location in both representations. A second caption/header breaks scope.
    tail = [s for s in page_text[row_end:caption_start].splitlines() if s.strip()]
    following = lines[row_index + 1:row_index + 1 + len(tail)]
    if (len(tail) > 64 or len(following) != len(tail)
            or not all(aligned_row(a, b) for a, b in zip(tail, following))):
        return None
    return caption


def positioned_table_columns(header, between, row, result_cells, layout, page_number, page_text, read_cell):
    """Bind every physical row to its verbatim text and aligned, separated cells."""
    width = len(result_cells)
    if ('\n' in header or not 1 < width <= 64 or len(between) > 80000 or not layout
            or page_text.count(header) != 1 or page_text.count(row) != 1
            or not re.match(r'^(?:models?|methods?)\s', header, flags=re.I)):
        return None
    lines = [line.rstrip() for line in layout.splitlines() if line.strip()]
    originals = [header, *[line for line in between.splitlines() if line.strip()], row]
    if len(originals) > 102:
        return None
    layout_lines = [_compact(line) for line in lines]
    if layout_lines.count(_compact(header)) != 1:
        return None
    header_index = layout_lines.index(_compact(header))
    block = lines[header_index:header_index + len(originals)]
    if len(block) != len(originals):
        return None
    # Runs of two or more layout spaces separate physical columns. A single
    # space can still occur inside a method, dataset name or an uncertainty.
    fields = re.compile(r'\S+(?: \S+)*')
    heads = list(fields.finditer(block[0]))
    if len(heads) != width + 1:
        return None
    centers = [(m.start() + m.end()) / 2 for m in heads]
    cuts = [(left + right) / 2 for left, right in zip(centers, centers[1:])]
    def aligned_row(original, physical):
        cells = list(fields.finditer(physical))
        # A printed page number can share a baseline outside the table.
        if (len(cells) == width + 2 and cells[-1][0] == str(page_number)
                and cells[-1].start() > heads[-1].end() + centers[-1] - centers[-2]):
            cells.pop()
        if (len(cells) != len(heads) or not re.search(r'[^\W\d_]', cells[0][0])
                or _canonical_fields(original, cells) is None):
            return False
        if original == row and any(_compact(row[slice(*parsed['span'])]) != _compact(bound[0])
                                   for parsed, bound in zip(result_cells, cells[1:])):
            return False
        for i, cell in enumerate(cells):
            center = (cell.start() + cell.end()) / 2
            if (i and center <= cuts[i - 1]) or (i < width and center >= cuts[i]):
                return False
            if i:
                value, end = read_cell(cell[0], 0)
                if (value is None or end != len(cell[0])) and not re.fullmatch(
                        r'[+-]?\d+(?:\.\d+)?×10[−+-]?\d+', _compact(cell[0])):
                    return False
        return True

    if not all(aligned_row(a, b) for a, b in zip(originals[1:], block[1:])):
        return None
    row_forms = {_compact(row), _compact(row) + str(page_number)}
    if sum(aligned_row(row, line) for line, compact in zip(lines, layout_lines) if compact in row_forms) != 1:
        return None
    # Use the exact canonical header labels, including their original spaces.
    labels = _canonical_fields(header, heads)
    if (not labels or labels[0].casefold() not in {'model', 'models', 'method', 'methods'}
            or len(set(label.casefold() for label in labels)) != len(labels)):
        return None
    evidence = {'labels': labels[1:], 'layout_header': block[0], 'layout_row': block[-1],
                'verified_body_rows': len(block) - 1}
    caption = _caption_before_header(lines, header_index, header_index + len(block) - 1, page_text, row, aligned_row)
    if caption:
        evidence['caption_quote'] = caption
    return evidence
