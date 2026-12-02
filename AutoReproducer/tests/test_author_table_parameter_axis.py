import pytest

from src.author_table_evidence import locate_table_value


HEADER = 'Setting Drop rate 5% 20%'
ROW = 'MethodA 74.8 61.4'
CAPTION = 'Table 2: Classification accuracy on Example.'
PAGE = '\n'.join((CAPTION, HEADER, 'Uniform', 'Baseline 72.1 59.5',
                  'MethodA 75.4 62.0', 'Structured', 'MissingBaseline 71.2 58.9', ROW))


def locate(page=PAGE, row=ROW, label='20%', value=61.4):
    reference = {'name': 'accuracy', 'dataset': 'Example', 'method': 'MethodA',
                 'value': value, 'column_labels': [label]}
    return locate_table_value(reference, row, HEADER, page_text=page)


def test_percentage_axis_keeps_the_dataset_caption_column_and_physical_group():
    ev = locate()
    assert ev['status'] == 'verified' and ev['column_index'] == 1 and ev['cell_quote'] == '61.4'
    assert ev['parameter_axis']['caption_quote'] == CAPTION
    assert ev['parameter_axis']['block_leading_text'] == 'Structured\nMissingBaseline'
    assert PAGE[slice(*ev['row_span'])] == ROW
    assert locate(label='5%')['status'] == 'rejected'


@pytest.mark.parametrize('page', [
    PAGE.replace('on Example.', 'on Something Else.'),
    PAGE.replace('on Example.', 'on Other and Example.'),
    PAGE.replace('Structured', 'Figure 2: Another experiment\nStructured'),
    PAGE.replace('Structured', 'Rate 5% 30%\nStructured'),
    PAGE.replace('MissingBaseline 71.2 58.9', 'MissingBaseline 71.2'),
    PAGE + '\n' + ROW,
])
def test_other_datasets_boundaries_and_incomplete_rows_do_not_verify(page):
    assert locate(page)['status'] != 'verified'
