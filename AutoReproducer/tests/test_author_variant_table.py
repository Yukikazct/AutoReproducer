"""Paired model/training rows require complete local definitions and exact positions."""
import pytest

from src.author_table_evidence import locate_table_value
from src.author_variant_table import caption_metric_aliases


CAPTION = ('Table 1: Weighted-F1 (W-F,\n%), Macro-F1 (M-F, %) with standard deviation. '
           '∗ and∗∗ represent the result is significant in t-test with p<0.05 and p<0.01.')
HEADER = 'ModelTraining City CoastW-F M-F W-F M-F'
ROWS = ['One w/o Gain71.0±0.3 72.0±0.4 64.0±0.5 65.0±0.5',
        'w/ Gain 75.0∗∗±1.1 74.0±0.4 68.0±0.6 67.0±0.5',
        'Twow/o Gain70.0±1.0 72.0±1.0 64.0±1.1 65.0±1.1',
        'w/ Gain 77.0∗∗±1.1 76.0∗±1.2 69.0±0.5 68.0±1.7']


def locate(*, caption=CAPTION, header=HEADER, rows=ROWS, row=-1, **fields):
    ref = {'name': 'W-F', 'method': 'Two w/ Gain', 'dataset': 'City', 'value': 77.0,
           'std': 1.1, 'column_labels': ['City', 'W-F'], **fields}
    quote = rows[row]
    page = '\n'.join([caption, header, *rows])
    return locate_table_value(ref, quote, header, page_text=page)


def test_bound_parent_column_and_local_significance_legend():
    row = locate()
    assert row['status'] == 'verified'
    assert row['parent_model'] == 'Two' and row['training_variant'] == 'w/ Gain' and row['column_count'] == 4
    assert row['cell_quote'] == ROWS[-1][slice(*row['cell_span'])] == '77.0∗∗±1.1'
    assert row['metric_alias'] == {'label': 'W-F', 'name': 'f1_weighted', 'quote': 'Weighted-F1 (W-F,\n%)'}
    assert row['legend'] in CAPTION
    other = locate(name='M-F', dataset='Coast', column_labels=['Coast', 'M-F'], value=68.0, std=1.7)
    assert other['status'] == 'verified' and other['column_index'] == 3
    assert other['metric_alias']['name'] == 'f1_macro' and other['legend'] is None


@pytest.mark.parametrize('kwargs', [
    {'method': 'One w/ Gain'}, {'method': 'Two w/o Gain'}, {'method': 'Two'}, {'method': 'w/ Gain'},
    {'column_labels': ['City', 'M-F']}, {'column_labels': ['Coast', 'W-F']}, {'column_labels': ['City']},
    {'std': .2}, {'value': 76.0}, {'row': 1}, {'rows': [ROWS[-1]]},
    {'rows': [ROWS[0], ROWS[1], ROWS[-1]]}, {'rows': [ROWS[0], ROWS[1], ROWS[0], ROWS[-1]]},
    {'rows': [ROWS[0], ROWS[1], 'Figure 3. results', ROWS[2], ROWS[-1]]},
    {'rows': [*ROWS[:-1], ROWS[-1].replace('76.0∗±1.2 ', '')]},
    {'rows': [*ROWS[:-1], ROWS[-1].replace('77.0∗∗', '77.0†')]},
    {'caption': CAPTION.split(' ∗')[0]}, {'caption': CAPTION.replace('represent', 'sample')},
    {'caption': CAPTION.replace('p<0.05 and p<0.01', 'batch size')},
    {'caption': CAPTION + '\nTable 2: Different table.'},
    {'caption': CAPTION.replace('Macro-F1 (M-F', 'Macro-F1 (W-F')},
    {'header': HEADER.replace('Coast', 'City')}, {'header': HEADER.replace('W-F M-F W-F M-F', 'W-F M-F M-F W-F')},
])
def test_rejects_unbound_parent_legend_header_or_wrong_numeric_position(kwargs):
    assert locate(**kwargs)['status'] != 'verified'


def test_duplicate_metric_or_alias_definitions_remain_unknown():
    assert not caption_metric_aliases(CAPTION + ' Weighted-F1 (W, %)')
    assert not caption_metric_aliases(CAPTION + ' precision (W-F, %)')
