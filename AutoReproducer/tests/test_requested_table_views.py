"""The optional Markdown mirror must preserve one table, including all other cells."""
import hashlib

import pytest

from src.pdf_markdown import TABLE_VIEW_SEPARATOR
from src.requested_table import bind_requested_table, check_comparison_table


TITLE = 'Table 3: Classification accuracy (%) on\nour two datasets.'
ORIGINAL = TITLE + '\nLake Shore\nBase 72.5 63.1\nBase + Aux 74.8 61.5'
VIEW = TITLE + '\n\n|  | Lake | Shore |\n| --- | --- | --- |\n| Base | 72.5 | 63.1 |\n| Base + Aux | 74.8 | 61.5 |'


def table(text):
    page = {'page': 2, 'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    protocol = {'method': {'name': 'Base + Aux'}, 'dataset': {'name': 'Lake'},
                'metrics': [{'name': 'accuracy', 'unit': 'percent', 'reference': 74.8,
                             'table_context': 'Table 3', 'citations': ['PDF']}],
                'citations': [{'id': 'PDF', 'source': 'pdf', 'page': 2, 'sha256': page['sha256'], 'quote': text}]}
    return protocol, {'pages': [page]}


def test_exact_markdown_projection_is_one_cited_table():
    text = ORIGINAL + TABLE_VIEW_SEPARATOR + VIEW
    protocol, pdf = table(text)
    selected = bind_requested_table(protocol, '3', pdf)
    cell, = selected['cells']
    assert cell['column_index'] == 0 and cell['reference'] == 74.8
    assert text[slice(*cell['row_span'])] == '| Base + Aux | 74.8 | 61.5 |'
    for head, row in [('Lake Shore', 'Base + Aux 74.8 61.5'), ('|  | Lake | Shore |', '| Base + Aux | 74.8 | 61.5 |')]:
        evidence = {'status': 'verified', 'page': 2, 'page_sha256': pdf['pages'][0]['sha256'],
                    'row_span': [text.index(row), text.index(row) + len(row)],
                    'header_span': [text.index(head), text.index(head) + len(head)]}
        verified = check_comparison_table('3', pdf, {'column_evidence': evidence}, protocol['citations'])
        assert verified['page'] == 2


@pytest.mark.parametrize('text', [
    ORIGINAL + '\n' + VIEW,
    ORIGINAL + TABLE_VIEW_SEPARATOR + VIEW.replace('63.1', '63.2'),
    ORIGINAL + TABLE_VIEW_SEPARATOR + VIEW.replace('Lake | Shore', 'Shore | Lake'),
    ORIGINAL + TABLE_VIEW_SEPARATOR + VIEW.replace('Base + Aux', 'Base + X'),
    ORIGINAL + TABLE_VIEW_SEPARATOR + VIEW.replace('--- | ---', '--- | not a column'),
    ORIGINAL + '\n' + ORIGINAL + TABLE_VIEW_SEPARATOR + VIEW,
])
def test_repeated_or_inconsistent_captions_do_not_count_as_mirrors(text):
    protocol, pdf = table(text)
    with pytest.raises(ValueError, match='uniquely numbered'):
        bind_requested_table(protocol, '3', pdf)
