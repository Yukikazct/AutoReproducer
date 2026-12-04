import hashlib

import pytest

from src.author_table_evidence import locate_table_value
from src.requested_table import bind_requested_table


CAPTION = 'Table 3: Mean accuracy (%) over 4 datasets.'
HEADER = 'Method Alpha Tex. Wisc. Avg. Rank'
BASE = 'Base 70.0±1.0 (0) 80.0±2.0 (0-2) 81.0±2.0 (0-2) 2.0'
ROW = 'Model-s 75.0±1.0 (0) 82.95±4.59 (0, 4-5) 85.47±3.88 (0, 4-5) 1.0'
LEGEND = ('We evaluate using 3 datasets: Alpha, Texas, and Wisconsin. We report the mean accuracy '
          'with the standard deviation in Table 3. The numbers in the parentheses denote neighborhood layers.')
PAGE = '\n'.join([CAPTION, HEADER, BASE, ROW, LEGEND])


def locate(page=PAGE, row=ROW, header=HEADER, **changes):
    ref = {'method': 'Model-s', 'dataset': 'Wisconsin', 'name': 'accuracy', 'value': 85.47, 'std': 3.88,
           'metric_quote': CAPTION, **changes}
    return locate_table_value(ref, row, header, page_text=page)


@pytest.mark.parametrize('dataset', ['Wisconsin', 'Wisc.'])
def test_resolves_the_complete_ordered_axis_and_preserves_condition(dataset):
    cell = locate(dataset=dataset, column_labels=['Wisc.'])
    assert cell['status'] == 'verified' and cell['column_index'] == 2
    assert cell['column_labels'] == ['Wisc.'] and cell['column_count'] == 3
    assert cell['dataset_definition']['name'] == 'Wisconsin'
    assert cell['dataset_definition']['quote'] in PAGE
    assert cell['condition'] == {'quote': '(0, 4-5)', 'meaning': 'neighborhood layers'}
    assert ROW[slice(*cell['cell_span'])] == cell['cell_quote'] == '85.47±3.88 (0, 4-5)'


@pytest.mark.parametrize(('old', 'new'), [
    ('3 datasets:', '4 datasets:'), ('Texas, and Wisconsin', 'Wisconsin, and Texas'),
    ('Alpha, Texas', 'WisconsinX, Texas'), (' in Table 3.', ' in Table 4.'),
    ('The numbers in the parentheses denote', 'The markers could denote'),
    ('We report', 'We do not report'), ('We report the mean', 'We report no mean'),
    ('We evaluate using', 'We excluded'), ('We evaluate using', 'We do not evaluate using'),
    ('We report', 'See Table 9. We report'), ('We report', '\n\nWe report'),
    ('We evaluate', 'Figure 4: External legend.\nWe evaluate'),
    ('Base 70.0±1.0 (0)', 'Base 70.0±1.0'), ('(0-2) 2.0', '(0-2)'),
    ('82.95±4.59 (0, 4-5) 85', '82.95±4.59 (0, 4-5)85'),
    (LEGEND, LEGEND + '\n' + LEGEND), (LEGEND, BASE.replace('Base ', 'Other ').replace(' (0)', '') + '\n' + LEGEND),
    (LEGEND, 'Other - - - 3\n' + ROW.replace('85.47', '61.22') + '\n' + LEGEND),
    ('3.88 (0, 4-5)', '3.88 (N/A)'), (BASE, BASE.replace('Base ', 'Model-s ')),
])
def test_rejects_incomplete_ambiguous_or_foreign_evidence(old, new):
    assert locate(PAGE.replace(old, new), ROW.replace(old, new))['status'] != 'verified'


@pytest.mark.parametrize('changes', [
    {'method': 'Model'}, {'dataset': 'Wisc'}, {'dataset': 'Avg. Rank'}, {'value': 82.95},
    {'std': 4.59}, {'column_labels': ['Tex.']}, {'column_subgroup': 'zero'},
    {'metric_quote': 'Table 4: Mean accuracy.'},
])
def test_selected_value_and_context_cannot_override_the_column(changes):
    assert locate(**changes)['status'] != 'verified'


def test_requested_table_binds_full_name_to_exact_cited_cell():
    sha = hashlib.sha256(PAGE.encode()).hexdigest()
    page = {'text': PAGE, 'page': 2, 'sha256': sha}
    ref = {'id': 'r', 'source': 'pdf', 'page': 2, 'sha256': sha, 'quote': ROW}
    protocol = {'method': {'name': 'Model-s'}, 'dataset': {'name': 'Wisconsin'}, 'citations': [ref],
                'metrics': [{'name': 'accuracy', 'unit': 'percent', 'reference': 85.47,
                             'table_context': 'Table 3', 'citations': ['r']}]}
    cell, = bind_requested_table(protocol, '3', {'pages': [page]})['cells']
    assert cell['condition']['quote'] == '(0, 4-5)' and cell['cell_quote'] in ROW
    ref['quote'] = HEADER
    with pytest.raises(ValueError, match='PDF citations'):
        bind_requested_table(protocol, '3', {'pages': [page]})


@pytest.mark.parametrize('caption', ['Table 3: Time to reach mean accuracy (%) over 4 datasets.',
                                     'Table 3: Mean accuracy (%) gain over 4 datasets.',
                                     'Table 3: Cross entropy over 4 datasets.'])
def test_annotated_score_cannot_take_metric_from_the_model_or_a_threshold(caption):
    from src.author_claim_comparison import _selected_paper_metric
    page = PAGE.replace(CAPTION, caption)
    cell = locate(page, metric_quote=caption)
    assert cell['status'] == 'verified'
    ref = {'name': 'accuracy', 'value_quote': ROW, 'column_quote': HEADER, 'metric_quote': caption,
           'column_evidence': cell}
    result = _selected_paper_metric(ref, [{'page': 1, 'quote': page}], {1: page})
    assert result['status'] == 'unknown' and result['requires_metric_binding']
