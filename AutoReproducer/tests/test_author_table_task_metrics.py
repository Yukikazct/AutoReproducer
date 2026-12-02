"""Separate task metrics and input indicators in a grouped paper table."""
import pytest

from src.author_claim_comparison import _selected_paper_metric
from src.author_table_evidence import locate_table_value


CAPTION = ('Table 4: Classification accuracies (with standard deviation) in percent on '
           'closed tasks and micro-averaged F1 scores on\nopen tasks.')
CLOSED = 'AlgorithmTraining data Closed tasks\nX Y Alpha Beta'
OPEN = 'Method Training inputs Open tasks\nX Y Delta Gamma'
FIRST = 'Signal ✓ 70.0±0.2 77.0±0.3'
SECOND = 'Signal ✓ ✓ 77.0±0.1 72.0±0.4'
PAGE = '\n'.join([CAPTION, CLOSED, 'Baseline ✓ 69.0 68.0', FIRST, OPEN, SECOND])


def assess(header, row, dataset, value, std, *, name='accuracy', page=PAGE, caption=CAPTION):
    ref = {'name': name, 'value': value, 'std': std, 'method': 'Signal',
           'dataset': dataset, 'column_labels': [dataset], 'value_quote': row,
           'column_quote': header, 'metric_quote': caption}
    col = locate_table_value(ref, row, header, page_text=page)
    return col, _selected_paper_metric({**ref, 'column_evidence': col}, [{'page': 1, 'quote': page}], {1: page})


def test_same_value_in_two_task_panels_has_distinct_source_bound_metrics():
    location, metric = assess(CLOSED, FIRST, 'Beta', 77, 0.3)
    assert location['status'] == 'verified' and location['column_index'] == 1
    assert location['task_group']['input_columns'] == ['X', 'Y']
    assert metric['status'] == 'verified' and metric['value'] == 'accuracy'
    location, metric = assess(OPEN, SECOND, 'Delta', 77, 0.1)
    assert location['status'] == 'verified' and location['column_index'] == 0
    assert metric['status'] == 'contradicted' and metric['value'] == 'f1_micro'


@pytest.mark.parametrize('change', ['flags', 'missing_cell', 'foreign_panel', 'missing_output_header'])
def test_incomplete_or_misaligned_task_panel_cannot_borrow_the_first_caption_metric(change):
    header, row, page = CLOSED, FIRST, PAGE
    if change == 'flags':
        row = row.replace('✓', '✓ ✓ ✓')
        page = page.replace(FIRST, row)
    elif change == 'missing_cell':
        row = row.split(' ')[0] + ' ✓ 77.0±0.3'
        page = page.replace(FIRST, row)
    elif change == 'foreign_panel':
        page = page.replace('Baseline ✓', OPEN + '\nBaseline ✓')
    else:
        header = 'Method Closed tasks\nAlpha Beta'
        page = page.replace(CLOSED, header)
    col, metric = assess(header, row, 'Beta', 77, 0.3, page=page,
                         caption=CAPTION.split(' and micro')[0])
    assert col['status'] != 'verified'
    assert metric['status'] == 'unknown' and metric['requires_metric_binding']
