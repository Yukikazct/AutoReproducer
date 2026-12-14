"""Real failed-table evidence and adversarial positional table checks."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.author_table_evidence import locate_table_value


def table(reference=None, *, header='Method Alpha Beta', row='Signal 81.5 ± 0.6 79.4 ± 1.9',
          prefix='', between='', suffix=''):
    reference = {'dataset': 'Alpha', 'method': 'Signal', 'name': 'accuracy',
                 'value': 81.5, 'std': 0.6, **(reference or {})}
    page = prefix + header + '\n' + between + row + suffix
    return reference, row, header, page


def locate(case):
    ref, row, header, page = case
    return locate_table_value(ref, row, header, page_text=page)


LAYOUT = ('Model         Alpha      TwoWord\n'
          'Base          65.0       OOM\n'
          'Signal        81.5±0.6   79.4±1.9')


def locate_positioned(layout, **overrides):
    ref, row, header, page = table(overrides, header='Model Alpha Two Word',
                                   between='Base 65.0 OOM\n', row='Signal 81.5±0.6 79.4±1.9')
    return locate_table_value(ref, row, header, page_text=page, layout_reader=lambda _: layout, page_number=7)


def test_pdf_layout_recovers_both_columns_and_preserves_original_spans():
    first = locate_positioned(LAYOUT)
    assert first['status'] == 'verified'
    assert first['positioned_table']['labels'] == ['Alpha', 'Two Word']
    assert first['positioned_table']['verified_body_rows'] == 2
    second = locate_positioned(LAYOUT, dataset='Two Word', value=79.4, std=1.9)
    assert second['column_index'] == 1
    assert second['cell_quote'] == '79.4±1.9'
    assert locate_positioned(LAYOUT, dataset='Two Word')['status'] == 'rejected'
    assert locate_positioned(LAYOUT.replace('       OOM', '       OOM' + ' ' * 30 + '7'))['status'] == 'verified'
    assert locate_positioned(LAYOUT + ' ' * 30 + '7')['status'] == 'verified'


@pytest.mark.parametrize('layout', [
    '', LAYOUT + '\n' + LAYOUT, LAYOUT.replace('65.0', '65.1'),
    LAYOUT.replace('Base', 'Other'), LAYOUT.replace('OOM', 'OOM  8'),
    LAYOUT.replace('Alpha      TwoWord', 'AlphaTwo      Word'),
    LAYOUT.replace('Base          ', 'Base' + ' ' * 30),
    LAYOUT.replace('Base          ', 'Other text\nBase          '),
    LAYOUT.replace('81.5±0.6', '81.5±0.5'),
    LAYOUT.replace('81.5±0.6   79.4±1.9', '81.5±0.67  9.4±1.9'),
])
def test_pdf_layout_cannot_override_changed_ambiguous_or_misaligned_originals(layout):
    result = locate_positioned(layout)
    assert result['status'] == 'unknown'


def test_positioned_caption_must_match_both_extractors_and_the_unbroken_table():
    import hashlib
    from src.author_claim_comparison import _selected_paper_metric
    from src.requested_table import check_comparison_table
    caption = 'Table 2: Average accuracy across splits.'
    ref, row, header, page = table(header='Model Alpha Two Word', between='Base 65.0 OOM\n',
                                   row='Signal 81.5±0.6 79.4±1.9', suffix='\nNext 12 32\n' + caption)
    layout = caption + '\n' + LAYOUT + '\nNext          12         32'
    page = 'Table 1: Earlier results.\nDataset Accuracy\nOld 100\n' + page
    page_hash = hashlib.sha256(page.encode()).hexdigest()
    pdf = {'sha256': '1' * 64, 'pages': [{'page': 1, 'text': page, 'sha256': page_hash}]}
    refs = [{'page': 1, 'quote': page, 'source': 'pdf', 'sha256': page_hash, 'id': 'paper'}]
    for physical, expected in [(layout, 'verified'), (layout.replace('accuracy', 'loss'), 'unknown'),
                               (layout.replace('12         32', '12         42'), 'unknown')]:
        column = locate_table_value(ref, row, header, page_text=page, layout_reader=lambda _: physical, page_number=1)
        assert column['status'] == 'verified'
        reference = {**ref, 'value_quote': row, 'column_quote': header, 'column_evidence': column}
        column.update(page=1, page_sha256=page_hash, pdf_sha256=pdf['sha256'])
        metric = _selected_paper_metric(reference, [{'page': 1, 'quote': page}], {1: page})
        assert metric['status'] == expected
        if expected == 'unknown':
            assert metric['requires_metric_binding'] is True
        if expected == 'verified':
            assert metric['value'] == 'accuracy' and metric['quote'] == caption
            assert check_comparison_table('2', pdf, reference, refs)['table'] == '2'
            with pytest.raises(ValueError, match='outside'):
                check_comparison_table('1', pdf, reference, refs)


def test_positioned_caption_mentioning_target_accuracy_does_not_label_training_time():
    from src.author_claim_comparison import _selected_paper_metric
    caption = 'Table 2: Training time in seconds to reach a target accuracy.'
    ref, row, header, page = table(header='Model Alpha Two Word', between='Base 65.0 OOM\n',
                                   row='Signal 81.5±0.6 79.4±1.9', suffix='\n' + caption)
    column = locate_table_value(ref, row, header, page_text=page,
                                layout_reader=lambda _: caption + '\n' + LAYOUT, page_number=1)
    reference = {**ref, 'value_quote': row, 'column_quote': header, 'column_evidence': column}
    assert column['positioned_table']['caption_quote'] == caption
    metric = _selected_paper_metric(reference, [{'page': 1, 'quote': page}], {1: page})
    assert metric['status'] == 'unknown' and metric['requires_metric_binding'] is True


def test_positioned_value_cannot_absorb_a_numeric_method_suffix():
    ref, row, header, page = table({'method': 'Signal 2'}, header='Model Alpha Two Word',
                                   row='Signal 2 81.5±0.6 79.4±1.9')
    layout = 'Model         Alpha       TwoWord\nSignal        281.5±0.6   79.4±1.9'
    result = locate_table_value(ref, row, header, page_text=page, layout_reader=lambda _: layout, page_number=1)
    assert result['status'] == 'unknown'


def test_layout_reader_requires_matching_pdf_bytes_and_keeps_snapshot(tmp_path):
    import hashlib
    from discovered_fixtures import write_pdf
    from src.author_pdf_layout import pdf_layout_reader

    source = tmp_path / 'layout.pdf'
    write_pdf(source, [['First page'], ['Second page']])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert pdf_layout_reader(source, '0' * 64)(1) == ''
    read_page = pdf_layout_reader(source, digest)
    assert 'First page' in read_page(1)
    source.write_bytes(b'changed')
    assert 'Second page' in read_page(2)
    assert read_page(3) == ''


def test_dataset_leaf_under_shared_graph_heading_keeps_complete_source_path():
    case = table({'column_labels': ['Beta'], 'dataset': 'Beta', 'value': 79.4, 'std': 1.9},
                 header='Method\nGraph\nAlpha Beta', between='Other 55 62\n')
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['column_labels'] == ['Graph', 'Beta']
    assert result['column_index'] == 1
    assert result['cell_quote'] == '79.4 ± 1.9'
    wrong = {**case[0], 'value': 81.5, 'std': 0.6}
    assert locate((wrong, *case[1:]))['status'] == 'rejected'


@pytest.mark.parametrize('header', [
    'Method\nTest\nAlpha Beta', 'Method\nGraphs Benchmarks\nAlpha Beta',
    'Method\nGraph\nAlpha Alpha', 'Method\nGraph\nAlpha Beta\nFixed Fixed',
])
def test_dataset_leaf_cannot_omit_conditions_or_select_ambiguous_column(header):
    assert locate(table({'column_labels': ['Alpha']}, header=header))['status'] == 'unknown'


def pyg_case():
    path = Path(__file__).resolve().parents[1] / 'docs/evidence/pyg_execution_20261019_regression_05.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    comparison = record['author_claim_comparison']
    reference = deepcopy(comparison['comparisons'][0]['reference'])
    page = next(c['quote'] for c in comparison['citations'] if c['source'] == 'pdf')
    header = 'Cora CiteSeer PubMed\nMethod\nFixed Random Fixed Random Fixed Random'
    return reference, reference['value_quote'], header, page


def test_real_pyg_repeated_child_columns_are_resolved_from_original_full_header():
    ref, row, header, page = pyg_case()
    ref['column_labels'] = ['Cora', 'Fixed']
    result = locate_table_value(ref, row, header, page_text=page)
    assert result['status'] == 'verified'
    assert result['column_index'] == 0 and result['column_labels'] == ['Cora', 'Fixed']
    assert result['value'] == 81.5 and result['std'] == 0.6


def test_real_pyg_dataset_header_alone_does_not_prove_the_subcolumn():
    ref, row, _, page = pyg_case()
    ref.update(column_verified=True, column_labels=['Cora', 'Fixed'])
    result = locate_table_value(ref, row, 'Cora CiteSeer PubMed', page_text=page)
    assert result['status'] == 'unknown'


def test_real_pyg_correct_value_without_subcolumn_selector_stays_unknown():
    ref, row, header, page = pyg_case()
    result = locate_table_value(ref, row, header, page_text=page)
    assert result['status'] == 'unknown'


def test_flat_table_returns_exact_cell_offsets_and_preserves_inputs():
    case = table()
    before = deepcopy(case)
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['column_index'] == 0 and result['column_labels'] == ['Alpha']
    assert result['value'] == 81.5 and result['std'] == 0.6
    assert case == before
    assert case[1][result['cell_span'][0]:result['cell_span'][1]] == result['cell_quote']
    assert case[3][result['row_span'][0]:result['row_span'][1]] == case[1]
    assert result['basis']


@pytest.mark.parametrize('header,row,prefix,value,std,label,index', [
    ('Dataset Model Train.\nAcc.Val.\nAcc.F1 Time\n(seconds)#Params',
     'AlphaSignal 100.0 97.63 97.6 222 459040', '', 97.63, None, 'Val.\nAcc.', 1),
    ('Dataset Model Train. Acc. Val. Acc. F1 Time (seconds) #Parameters',
     'AlphaSignal 100.0 97.63 97.6 222 459040', '', 97.63, None, 'Val. Acc.', 1),
    ('Dataset Model Train. Acc. Val. Acc. F1 Time\n(secs)',
     'Signal 100.00 ± 0.00 97.55 ± 0.03 97.51 ± 0.03 231', 'Alpha\n', 97.55, 0.03, 'Val. Acc.', 1),
    ('Dataset Model Train. Acc. Val. Acc. F1 Time\n(secs)',
     'Signal 100.00 ± 0.00 97.55 ± 0.03 97.51 ± 0.03 231', 'Alpha\n', 97.51, 0.03, 'F1', 2),
])
def test_explicit_first_dataset_group_binds_wrapped_complete_metric_columns(header, row, prefix, value, std, label, index):
    case = table({'dataset': 'Alpha', 'method': 'Signal', 'name': 'f1_score' if label == 'F1' else 'accuracy',
                  'split': 'validation', 'value': value, 'std': std, 'column_labels': ['Alpha', label]},
                 header=header, row=row, between=prefix)
    original = deepcopy(case)
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['column_index'] == index and result['value'] == value and result['std'] == std
    group = result['dataset_group']
    assert case[3][slice(*group['span'])] == group['quote'] == 'Alpha'
    assert case[1][slice(*result['cell_span'])] == result['cell_quote']
    assert result['column_count'] == (5 if '#' in header else 4)
    assert case == original


def grouped_case(**changes):
    return table({'dataset': 'Alpha', 'method': 'Signal', 'name': 'accuracy', 'split': 'validation',
                  'value': 97.55, 'std': 0.03, 'column_labels': ['Alpha', 'Val. Acc.'], **changes},
                 header='Dataset Model Train. Acc. Val. Acc. F1 Time (secs)',
                 row='Signal 100.00 ± 0.00 97.55 ± 0.03 97.51 ± 0.03 231', between='Alpha\n')


@pytest.mark.parametrize('changes', [
    {'value': 100.0}, {'std': 0.0}, {'dataset': 'Other-Alpha'},
    {'split': 'train'}, {'column_labels': ['Alpha', 'Train. Acc.']},
    {'column_labels': ['Other', 'Val. Acc.']}, {'column_labels': ['Val. Acc.']},
])
def test_grouped_metric_selection_never_uses_proposed_number_or_wrong_split(changes):
    assert locate(grouped_case(**changes))['status'] != 'verified'


@pytest.mark.parametrize('between', [
    'Other-\nAlpha\n', 'Alpha\nOther-\nAlpha\n',
    'Alpha\nBaseline 90 90 90 100\nOther\n',
    'Alpha\nBaseline 90 90 90 100\nOtherAlt 90 90 90 100\n',
    'Alpha\nOther-AlphaAlt 90 90 90 100\n',
    'Alpha\nBaseline 90 90 90\n', 'Alpha\nUnrelated prose\n',
    'Table 2. Another table\nAlpha\n', 'Alpha\nAlpha\n',
])
def test_dataset_group_cannot_cross_wrapped_or_second_group_prose_or_incomplete_rows(between):
    ref, row, header, _ = grouped_case()
    assert locate_table_value(ref, row, header, page_text=header+'\n'+between+row)['status'] != 'verified'


def test_even_complete_preceding_method_rows_cannot_prove_no_glued_group_boundary():
    ref, row, header, _ = grouped_case()
    page = header+'\nAlpha\nBaseline 90 90 90 100\n'+row
    assert locate_table_value(ref, row, header, page_text=page)['status'] != 'verified'
    for replacement in ('Baseline 90 90 90 100 10', 'Baseline 90 90 90'):
        assert locate_table_value(ref, row, header, page_text=page.replace('Baseline 90 90 90 100', replacement))['status'] != 'verified'


@pytest.mark.parametrize('header', [
    'Dataset Model Train. Acc. Val. Acc. F1 Time (secs) Unknown',
    'Dataset Model Train. Acc. Val. Acc. F1 Time (secs) #Params',
    'Dataset Model Train. Acc. Val. Acc. Val. Acc. Time (secs)',
])
def test_grouped_header_must_be_complete_unambiguous_and_match_all_cells(header):
    ref, row, _, _ = grouped_case()
    assert locate_table_value(ref, row, header, page_text=header+'\nAlpha\n'+row)['status'] != 'verified'


def test_dataset_rows_select_method_columns_by_label_not_value():
    case = table({'column_labels': ['Signal']}, header='Datasets Baseline Signal',
                 row='Alpha 79.4 ± 1.9 81.5 ± 0.6')
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['orientation'] == 'datasets_in_rows'
    assert result['column_index'] == 1 and result['value'] == 81.5
    case[0]['value'] = 79.4
    assert locate(case)['status'] == 'rejected'


@pytest.mark.parametrize('header,row', [
    ('Datasets Baseline Signal+', 'Alpha 79.4 ± 1.9 81.5 ± 0.6'),
    ('Datasets Baseline Signal', 'Alpha-v2 79.4 ± 1.9 81.5 ± 0.6'),
    ('Datasets Signal Signal', 'Alpha 81.5 ± 0.6 81.5 ± 0.6'),
])
def test_transposed_variants_and_duplicate_headers_cannot_borrow_values(header, row):
    assert locate(table(header=header, row=row))['status'] != 'verified'


@pytest.mark.parametrize('separator', ['±', '+/-', '\x06'])
def test_uncertainty_separators_preserve_the_same_column(separator):
    result = locate(table(row=f'Signal 81.5 {separator} 0.6 79.4 {separator} 1.9'))
    assert result['status'] == 'verified' and result['std'] == 0.6


def test_wrong_column_mean_is_rejected_after_location_not_selected_by_value():
    result = locate(table({'value': 79.4, 'std': 1.9}))
    assert result['status'] == 'rejected'
    assert result['value'] == 81.5 and result['column_index'] == 0


def test_wrong_column_standard_deviation_is_rejected():
    result = locate(table({'std': 1.9}))
    assert result['status'] == 'rejected' and result['std'] == 0.6


def test_equal_neighboring_values_still_need_a_unique_label_path():
    case = table({'column_verified': True}, header='Method Alpha Alpha',
                 row='Signal 81.5 ±0.6 81.5 ±0.6')
    assert locate(case)['status'] == 'unknown'


@pytest.mark.parametrize('missing', ['-', '—', '–', 'N/A', 'NA', 'nan'])
def test_selected_missing_cell_is_rejected_instead_of_borrowing_its_neighbor(missing):
    assert locate(table(row=f'Signal {missing} 81.5 ±0.6'))['status'] == 'rejected'


@pytest.mark.parametrize('missing', ['-', '—', 'N/A'])
def test_missing_previous_cell_does_not_shift_a_later_dataset(missing):
    result = locate(table({'dataset': 'Beta'}, row=f'Signal {missing} 81.5 ±0.6'))
    assert result['status'] == 'verified' and result['column_index'] == 1


def test_multi_level_selector_uses_a_label_from_the_bound_header_only():
    header = 'Alpha Beta\nFixed Random Fixed Random'
    row = 'Signal 81.5 ±0.6 79.4 ±1.9 70.1 ±0.2 69.8 ±0.3'
    result = locate(table({'column_subgroup': 'Random', 'value': 79.4, 'std': 1.9}, header=header, row=row))
    assert result['status'] == 'verified' and result['column_index'] == 1
    assert result['column_labels'] == ['Alpha', 'Random']


def test_equal_values_in_repeated_dataset_children_do_not_choose_a_child():
    case = table(header='Alpha Beta\nFixed Random Fixed Random',
                 row='Signal 81.5 ±0.6 81.5 ±0.6 70.1 ±0.2 69.8 ±0.3')
    assert locate(case)['status'] == 'unknown'


def test_unrelated_page_selector_words_cannot_prove_a_missing_header_level():
    case = table({'column_labels': ['Alpha', 'Fixed']}, prefix='Our training split is Fixed.\n')
    assert locate(case)['status'] == 'unknown'


@pytest.mark.parametrize('header', ['Alpha Beta\nFixed Random',
                                    'Alpha Beta\nFixed Random Extra Fixed Random',
                                    'Alpha Beta\nFixed Fixed Fixed Fixed'])
def test_nonuniform_or_duplicate_child_structure_stays_unknown(header):
    case = table({'column_subgroup': 'Fixed'}, header=header,
                 row='Signal 81.5 ±0.6 79.4 ±1.9 70.1 ±0.2 69.8 ±0.3')
    assert locate(case)['status'] == 'unknown'


def test_three_header_levels_map_all_dimensions_in_reading_order():
    header = 'Alpha Beta\nFixed Random Fixed Random\nAUC F1 AUC F1 AUC F1 AUC F1'
    case = table({'dataset': 'Beta', 'name': 'f1_score',
                  'column_labels': ['Beta', 'Random', 'F1'], 'value': 8, 'std': None},
                 header=header, row='Signal 1 2 3 4 5 6 7 8')
    result = locate(case)
    assert result['status'] == 'verified' and result['column_index'] == 7


def test_explicit_repeated_dataset_header_has_unique_child_paths():
    case = table({'column_labels': ['Alpha', 'Random'], 'value': 79.4, 'std': 1.9},
                 header='Method Alpha Alpha Beta Beta\nFixed Random Fixed Random',
                 row='Signal 81.5 ±0.6 79.4 ±1.9 70.1 ±0.2 69.8 ±0.3')
    result = locate(case)
    assert result['status'] == 'verified' and result['column_index'] == 1


def test_truncated_row_even_with_matching_partial_header_is_unknown():
    ref, row, header, page = table()
    result = locate_table_value(ref, 'Signal 81.5 ± 0.6', 'Method Alpha', page_text=page)
    assert result['status'] == 'unknown'


def test_quote_spanning_another_method_row_is_not_one_complete_row():
    ref, row, header, page = table(suffix='\nOther 83.1 ±0.4 80.2 ±0.1')
    result = locate_table_value(ref, row + '\nOther 83.1 ±0.4 80.2 ±0.1', header, page_text=page)
    assert result['status'] == 'unknown'


def test_multiple_identical_method_rows_on_the_page_are_ambiguous():
    ref, row, header, page = table()
    assert locate_table_value(ref, row, header, page_text=page + '\n' + page)['status'] == 'unknown'


def test_a_header_from_a_different_table_cannot_ground_the_row():
    ref, row, header, page = table(between='Different table\nMethod Gamma Delta\n')
    assert locate_table_value(ref, row, header, page_text=page)['status'] == 'unknown'


def test_neighboring_complete_method_rows_do_not_block_header_binding():
    case = table(between='Baseline 50 ±1 40 ±2\n')
    assert locate(case)['status'] == 'verified'


def extracted_table_case(*, between='', row='Signal 81.5 ±0.6 79.4 ±1.9', caption=True):
    prefix = 'Table 7: Test accuracy on the benchmark datasets.\n' if caption else ''
    return table(prefix=prefix, between=between, row=row)


@pytest.mark.parametrize('between', [
    '#Nodes 1,234 5,678\n', '#Edges 26,752 198,493\n', '#Classes 5 7\n',
    'Baseline 50.0 1.0 40.0 2.0\n', '± ±\n', '+/- +/-\n',
    'BASE181.9±0.4 71.2±0.5\nCCA-BASE184.0±0.4 73.1±0.3\n',
    '#Nodes 1,234 5,678\n#Classes 5 7\nBaseline 50.0 1.0 40.0 2.0\n± ±\n',
])
def test_captioned_table_keeps_complete_selected_columns_across_uninterpreted_extraction_noise(between):
    case = extracted_table_case(between=between)
    before = deepcopy(case)
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['column_index'] == 0 and result['value'] == 81.5 and result['std'] == 0.6
    assert result['table_scope']['basis'] == 'unique_original_table_caption'
    assert result['intervening_layout']
    assert all(item['interpreted_as_values'] is False for item in result['intervening_layout'])
    assert all(case[3][slice(*item['span'])] == item['quote'] for item in result['intervening_layout'])
    assert case[3][slice(*result['row_span'])] == case[1]
    assert case[1][slice(*result['cell_span'])] == result['cell_quote']
    assert case == before


@pytest.mark.parametrize('between', ['#Nodes 1,234 5,678\n', 'Baseline 50 1 40 2\n', '± ±\n'])
def test_extraction_noise_without_a_numbered_table_caption_stays_unknown(between):
    assert locate(extracted_table_case(between=between, caption=False))['status'] == 'unknown'


@pytest.mark.parametrize('between', [
    'Table 8: A separate experiment.\nBaseline 50 1 40 2\n',
    'Figure 8: Separate results.\n± ±\n',
    'Section 8: Separate results.\n#Nodes 1,234 5,678\n',
    'We observe 50 1 40 2\n', 'Baseline 50 1 40\n', 'Baseline 50 1 40 2 30 3\n',
    '±\n', '± ± ±\n', '± ±\n± ± ±\n', '#Nodes 1,234 5,678 9,012\n',
    '#Nodes 1,23 5,678\n', '#Nodes 1,234 unknown\n',
])
def test_caption_does_not_authorize_cross_table_prose_or_wrong_width_noise(between):
    assert locate(extracted_table_case(between=between))['status'] == 'unknown'


def test_extraction_noise_never_repairs_the_selected_row_or_disambiguates_its_footnote():
    between = 'Baseline 50 1 40 2\n± ±\n'
    assert locate(extracted_table_case(between=between, row='Signal 81.5 0.6 79.4 1.9'))['status'] == 'unknown'
    assert locate(extracted_table_case(between=between, row='Signal 81.5 ±0.6† 79.4 ±1.9'))['status'] == 'unknown'


def test_captioned_noise_keeps_wrong_selected_mean_and_standard_deviation_rejected():
    ref, row, header, page = extracted_table_case(between='Baseline 50 1 40 2\n± ±\n')
    for field, value in [('value', 79.4), ('std', 1.9)]:
        result = locate_table_value({**ref, field: value}, row, header, page_text=page)
        assert result['status'] == 'rejected'
        assert result['value'] == 81.5 and result['std'] == 0.6


def test_captioned_noise_does_not_resolve_duplicate_caption_or_truncated_header():
    ref, row, header, page = extracted_table_case(between='Baseline 50 1 40 2\n± ±\n')
    assert locate_table_value(ref, row, header, page_text=page+'\n'+page.splitlines()[0])['status'] == 'unknown'
    assert locate_table_value(ref, row, 'Method Alpha', page_text=page)['status'] == 'unknown'


@pytest.mark.parametrize('between', ['BASE181.9±0.4 71.2±0.5 32.1±0.3\n',
                                     'BASE181.9±0.4 71.2±0.5 further description\n',
                                     'BASE181.9±0.4 71.2\n'])
def test_joined_neighbor_requires_the_complete_shape_of_a_statistical_row(between):
    assert locate(extracted_table_case(between=between))['status'] == 'unknown'
    assert locate(extracted_table_case(between='BASE181.9±0.4 71.2±0.5\n', caption=False))['status'] == 'unknown'


def test_without_page_context_completeness_cannot_be_claimed():
    ref, row, header, _ = table()
    assert locate_table_value(ref, row, header)['status'] == 'unknown'


def test_fabricated_header_is_rejected_even_if_labels_exist_elsewhere():
    ref, row, header, page = table(prefix='Gamma Alpha and Beta\n')
    assert locate_table_value(ref, row, 'Method Alpha Gamma', page_text=page)['status'] == 'rejected'


def test_tuple_metric_and_dataset_are_both_located():
    caption = 'Test results (AUC, Macro-F1) in percent.\n'
    case = table({'name': 'f1_macro', 'value': 68.9, 'std': 0.8, 'metric_quote': caption.strip()},
                 prefix=caption, row='Signal (87.5 ±0.9, 68.9 ±0.8) (90.2 ±0.4, 70.1 ±1.2)')
    result = locate(case)
    assert result['status'] == 'verified' and result['metric_index'] == 1
    assert result['value'] == 68.9 and result['std'] == 0.8


@pytest.mark.parametrize('metric_quote', [None, 'Results (Macro-F1, AUC).'])
def test_tuple_metric_order_cannot_come_from_a_missing_or_fabricated_caption(metric_quote):
    case = table({'name': 'f1_macro', 'value': 68.9, 'std': 0.8, 'metric_quote': metric_quote},
                 prefix='Test results (AUC, Macro-F1) in percent.\n',
                 row='Signal (87.5 ±0.9, 68.9 ±0.8) (90.2 ±0.4, 70.1 ±1.2)')
    assert locate(case)['status'] in {'unknown', 'rejected'}


def test_tuple_missing_metric_is_not_replaced_by_another_component():
    caption = 'Results (AUC, Macro-F1).'
    case = table({'name': 'f1_macro', 'metric_quote': caption}, prefix=caption+'\n',
                 row='Signal (81.5 ±0.6, —) (79.4 ±1.9, 70.1 ±1.2)')
    assert locate(case)['status'] == 'rejected'


def test_tuple_wrong_component_is_rejected_even_when_present_in_same_dataset():
    caption = 'Results (AUC, Macro-F1).'
    case = table({'name': 'f1_macro', 'metric_quote': caption}, prefix=caption+'\n',
                 row='Signal (81.5 ±0.6, 68.9 ±0.8) (79.4 ±1.9, 70.1 ±1.2)')
    assert locate(case)['status'] == 'rejected'


def test_metadata_placeholders_and_real_method_typography_keep_offsets():
    case = table({'method': 'SIG NAL LIN EAR'},
                 header='Type Model Non-linearity PDE-solver Input-G Alpha Beta',
                 row='SIG NAL LIN EAR - - - 81.5 ±0.6 79.4 ±1.9')
    result = locate(case)
    assert result['status'] == 'verified' and result['column_index'] == 3


def test_method_variant_cannot_be_selected_by_substring():
    assert locate(table(row='Signal-PPR 81.5 ±0.6 79.4 ±1.9'))['status'] == 'rejected'


@pytest.mark.parametrize('metadata', ['Variant', 'OtherDataset', 'Variant test'])
def test_arbitrary_row_prefix_cannot_be_discarded_as_if_it_were_known_metadata(metadata):
    assert locate(table(row=f'Signal {metadata} 81.5 ±0.6 79.4 ±1.9'))['status'] == 'unknown'


def test_delimited_multiword_dataset_labels_preserve_cell_positions():
    case = table({'dataset': 'Alpha Set'}, header='Method | Alpha Set | Beta Set',
                 row='Signal | 81.5 ±0.6 | 79.4 ±1.9')
    result = locate(case)
    assert result['status'] == 'verified' and result['column_index'] == 0


@pytest.mark.parametrize('row', ['Signal 81.5 ±0.6 noise 79.4 ±1.9',
                                'Signal 81.5 ±0.6 79.4 ±1.9 100',
                                'Signal 81.5(0.6) 79.4(1.9)'])
def test_unparsed_or_extra_cells_cannot_silently_shift_positions(row):
    assert locate(table(row=row))['status'] == 'unknown'


def test_numeric_substrings_in_header_are_not_targets_or_paper_specific_rules():
    case = table({'dataset': 'Graph-42', 'method': 'Model-2027'},
                 header='Method Graph-42 Graph-108', row='Model-2027 81.5 ±0.6 79.4 ±1.9')
    assert locate(case)['status'] == 'verified'


def test_inline_dataset_with_multiple_metrics_needs_the_exact_metric_header():
    ref, row, _, page = table({'dataset': 'ToyGrid', 'method': 'Estimator', 'std': None, 'value': 90},
                             header='Accuracy(percent) Recall(percent)', row='Estimator ToyGrid test 80.0 90.0')
    assert locate_table_value(ref, row, None, page_text=page)['status'] == 'unknown'


def test_inline_dataset_wrong_metric_value_is_rejected():
    case = table({'dataset': 'ToyGrid', 'method': 'Estimator', 'std': None, 'value': 90},
                 header='Accuracy(percent) Recall(percent)', row='Estimator ToyGrid test 80.0 90.0')
    result = locate(case)
    assert result['status'] == 'rejected' and result['value'] == 80
    assert result['column_index'] == 0


def test_inline_dataset_can_select_an_explicit_matching_metric_header():
    case = table({'dataset': 'ToyGrid', 'method': 'Estimator', 'std': None, 'value': 90, 'name': 'recall'},
                 header='Accuracy(percent) Recall(percent)', row='Estimator ToyGrid test 80.0 90.0')
    result = locate(case)
    assert result['status'] == 'verified' and result['value'] == 90
    assert result['column_index'] == 1


def test_a_metric_leaf_header_cannot_be_overridden_by_a_different_metric_name():
    case = table({'column_labels': ['Alpha', 'Recall']},
                 header='Alpha Beta\nAccuracy Recall Accuracy Recall',
                 row='Signal 79.4 ±1.9 81.5 ±0.6 70.1 ±0.2 69.8 ±0.3')
    assert locate(case)['status'] in {'unknown', 'rejected'}


def test_tuple_caption_from_a_previous_table_cannot_select_a_component():
    caption = 'Results (AUC, Macro-F1).'
    previous = caption + '\nMethod Gamma Delta\nOther (1, 2) (3, 4)\n'
    case = table({'name': 'f1_macro', 'value': 68.9, 'std': 0.8, 'metric_quote': caption},
                 prefix=previous+'Results (Macro-F1, AUC).\n',
                 row='Signal (87.5 ±0.9, 68.9 ±0.8) (90.2 ±0.4, 70.1 ±1.2)')
    assert locate(case)['status'] == 'unknown'


def test_empty_delimited_cells_cannot_shift_values_into_a_missing_dataset():
    case = table(header='Method | Alpha | Beta | Gamma',
                 row='Signal | | 81.5 ±0.6 | 79.4 ±1.9 | 70.1 ±0.2')
    assert locate(case)['status'] == 'unknown'


def test_multiple_values_in_one_delimited_cell_do_not_become_extra_columns():
    case = table(header='Method | Alpha | Beta | Gamma',
                 row='Signal | 81.5 ±0.6 79.4 ±1.9 | 70.1 ±0.2')
    assert locate(case)['status'] == 'unknown'


@pytest.mark.parametrize('unparsed', ['inf', '-infinity', '81.5*'])
def test_an_invalid_numeric_first_cell_cannot_be_skipped_as_row_metadata(unparsed):
    case = table(header='Method Alpha Beta Gamma',
                 row=f'Signal {unparsed} 81.5 ±0.6 79.4 ±1.9 70.1 ±0.2')
    assert locate(case)['status'] == 'unknown'


@pytest.mark.parametrize('field,value', [('value', True), ('std', False), ('std', float('inf'))])
def test_invalid_proposed_numbers_are_not_certified(field, value):
    assert locate(table({field: value}))['status'] == 'rejected'


def test_identical_values_in_distinct_columns_still_have_explicit_positions():
    case = table({'dataset': 'Beta'}, row='Signal 81.5 ±0.6 81.5 ±0.6')
    result = locate(case)
    assert result['status'] == 'verified' and result['column_index'] == 1


def caption_case(*, duplicate_row=False):
    caption = 'Table 2: Mean accuracy on the node classification task.'
    ref, row, header, _ = table({'metric_quote': caption})
    second = row if duplicate_row else 'Ablated 70.0 ±0.5 65.0 ±0.8'
    page = ('Paper page heading\n' + caption + ' Additional caption text.\n' + header + '\n'
            + row + '\nTable 3: Ablation results.\n' + header + '\n' + second + '\n')
    return ref, row, header, page


@pytest.mark.parametrize('duplicate_row', [False, True])
def test_unique_numbered_caption_binds_repeated_headers_with_original_page_offsets(duplicate_row):
    case = caption_case(duplicate_row=duplicate_row)
    before = deepcopy(case)
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['value'] == 81.5 and result['column_index'] == 0
    assert case == before
    for field, quoted in [('row_span', case[1]), ('header_span', case[2])]:
        assert case[3][slice(*result[field])] == quoted
    scope = result['table_scope']
    assert case[3][slice(*scope['caption_span'])] == case[0]['metric_quote']
    assert scope['scope_span'][1] == case[3].index('Table 3:')
    assert 'unique_original_table_caption' in result['basis']


@pytest.mark.parametrize('caption', [None, 'Mean accuracy on the node classification task.',
    'Table 3: Ablation results.', 'Table 9: Missing caption.'])
def test_repeated_headers_need_a_unique_exact_caption_containing_the_row(caption):
    ref, row, header, page = caption_case()
    ref['metric_quote'] = caption
    assert locate_table_value(ref, row, header, page_text=page)['status'] == 'unknown'


@pytest.mark.parametrize('mutation', ['duplicate_caption', 'inline_caption', 'duplicate_header',
                                    'duplicate_row', 'next_figure'])
def test_caption_scope_does_not_resolve_remaining_ambiguity_or_cross_boundaries(mutation):
    ref, row, header, page = caption_case()
    caption = ref['metric_quote']
    if mutation == 'duplicate_caption':
        page += caption + '\n'
    elif mutation == 'inline_caption':
        page = page.replace(caption, 'See ' + caption)
    elif mutation == 'duplicate_header':
        page = page.replace(row, header + '\n' + row)
    elif mutation == 'duplicate_row':
        page = page.replace(row, row + '\n' + row)
    else:
        page = page.replace(header, 'Figure 4: Unrelated content.\n' + header, 1)
    assert locate_table_value(ref, row, header, page_text=page)['status'] == 'unknown'


def test_scoped_table_still_rejects_wrong_column_value_and_method_variant():
    ref, row, header, page = caption_case()
    ref['value'] = 79.4
    assert locate_table_value(ref, row, header, page_text=page)['status'] == 'rejected'
    ref.update(value=81.5, method='Signal-v2')
    assert locate_table_value(ref, row, header, page_text=page)['status'] == 'rejected'


@pytest.mark.parametrize('dataset_index,child_index', [(i, j) for i in range(4) for j in range(3)])
def test_arbitrary_names_and_reordered_protocol_labels_use_positions_not_values(dataset_index, child_index):
    datasets = ['Network-27', 'Network-3', 'Network-90', 'Network-6']
    children = ['Protocol-Z', 'Protocol-C', 'Protocol-A']
    header = ' '.join(datasets) + '\n' + ' '.join(children * len(datasets))
    row = 'Method-2028 ' + ' '.join('7.25 ±0.125' for _ in range(12))
    case = table({'dataset': datasets[dataset_index], 'method': 'Method-2028',
                  'column_labels': [datasets[dataset_index], children[child_index]], 'value': 7.25, 'std': 0.125},
                 header=header, row=row)
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['column_index'] == dataset_index * len(children) + child_index


def test_explicit_leading_metadata_field_preserves_complete_original_positions():
    case = table(header='Input symbols Method Alpha Beta', row='U, V Signal 81.5 ±0.6 79.4 ±1.9')
    before = deepcopy(case)
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['column_labels'] == ['Alpha'] and result['column_index'] == 0
    metadata = result['leading_metadata']
    assert metadata['header_quote'] == 'Input symbols'
    assert metadata['row_quote'] == 'U, V'
    assert case[2][slice(*metadata['header_prefix_span'])] == metadata['header_quote']
    assert case[1][slice(*metadata['row_prefix_span'])] == metadata['row_quote']
    assert case[1][slice(*metadata['method_span'])] == 'Signal'
    assert case[1][slice(*result['cell_span'])] == '81.5 ±0.6'
    assert case[3][slice(*result['header_span'])] == case[2]
    assert case[3][slice(*result['row_span'])] == case[1]
    assert 'explicit_leading_metadata_column' in result['basis']
    assert case == before


@pytest.mark.parametrize('row', [
    'U, V Signal-v2 81.5 ±0.6 79.4 ±1.9',
    'U, V Signal (ablation) 81.5 ±0.6 79.4 ±1.9',
    'Arbitrary row prose Signal 81.5 ±0.6 79.4 ±1.9',
    '81.5 Signal 81.5 ±0.6 79.4 ±1.9',
    'U V Signal 81.5 ±0.6 79.4 ±1.9',
])
def test_metadata_field_never_locates_a_method_by_arbitrary_substring(row):
    assert locate(table(header='Input symbols Method Alpha Beta', row=row))['status'] != 'verified'


@pytest.mark.parametrize('header', [
    'Method Alpha Beta', 'Input | Flags | Method | Alpha | Beta',
    'Input Method Model Alpha Beta', '2027 Method Alpha Beta',
])
def test_leading_values_require_one_explicit_named_metadata_column(header):
    assert locate(table(header=header, row='U, V Signal 81.5 ±0.6 79.4 ±1.9'))['status'] != 'verified'


def test_real_metadata_table_with_wrapped_uncertainties_preserves_group_path():
    header = 'Transductive\nAvailable data Method Cora Citeseer Pubmed'
    row = 'X, A DGI (ours) 82.3\n±\n0.6% 71.8\n±\n0.7% 76.8\n±\n0.6%'
    between = ('X Raw features 47.9\n±\n0.4% 49.3\n±\n0.2% 69.1\n±\n0.3%\n'
               'A, Y LP (Zhu et al., 2003) 68.0% 45.3% 63.0%\n'
               'A DeepWalk (Perozzi et al., 2014) 67.2% 43.2% 65.3%\n'
               'X, A DeepWalk + features 70.7\n±\n0.6% 51.4\n±\n0.5% 74.3\n±\n0.9%\n'
               'X, A Random-Init (ours) 69.3\n±\n1.4% 61.9\n±\n1.6% 69.6\n±\n1.9%\n')
    case = table({'dataset': 'Cora', 'method': 'DGI (ours)', 'value': 82.3, 'std': .6,
                  'column_labels': ['Transductive', 'Cora']},
                 header=header, row=row, between=between)
    result = locate(case)
    assert result['status'] == 'verified'
    assert result['column_labels'] == ['Transductive', 'Cora']
    assert result['value'] == 82.3 and result['std'] == .6
    assert len(result['intervening_layout']) == 5
    for item in result['intervening_layout']:
        assert case[3][slice(*item['span'])] == item['quote']
        assert item['interpreted_as_values'] is False
    # The full original parent/leaf path remains required even after locating
    # the metadata field; a matching number cannot substitute for that path.
    case[0]['column_labels'] = ['Cora']
    assert locate(case)['status'] == 'unknown'


@pytest.mark.parametrize('between', [
    'U, V Other 80 ±0.3\n',  # Missing a result column.
    'U, V Other 80 ±0.3 70 ±0.4 60 ±0.1\n',  # Extra result column.
    'U, V Other 80 70 60\n',  # A bare result cannot become part of the method.
    'U, V Other 80 ±0.3\nUnrelated prose.\n70 ±0.4\n',
    'Unparsed metadata row\n',
    'Table 3: Different table.\nU, V Other 80 ±0.3 70 ±0.4\n',
])
def test_metadata_layout_cannot_skip_unknown_rows_or_cross_table_boundaries(between):
    case = table(header='Input symbols Method Alpha Beta', row='U, V Signal 81.5 ±0.6 79.4 ±1.9',
                 between=between)
    assert locate(case)['status'] != 'verified'
