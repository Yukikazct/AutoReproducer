"""Only source-bound, internally consistent terminal tables supply measurements."""
import hashlib

import pytest

from src.author_claim_comparison import collect_author_metrics
from src.author_metric_context import annotate_uncertainty
from src.runtime_metrics import METRICS_MARKER


SOURCE = r'''import numpy as np
def train():
    weights = [[] for _ in range(2)]
    macros = [[] for _ in range(2)]
    for split in range(2):
        for seed in range(2):
            w, m = evaluate(split, seed)
            print("Weighted_F1 | Macro_F1 \n {:.4f};{:.4f}".format(w, m))
            weights[split].append(w)
            macros[split].append(m)
    wa = np.array(weights)
    wm = round(np.mean(wa), 4)
    ws = round(np.std(wa), 4)
    ma = np.array(macros)
    mm = round(np.mean(ma), 4)
    ms = round(np.std(ma), 4)
    print("Weighted_F1 | Macro_F1 \n{:.1f}-{:.1f}\n{:.1f}-{:.1f}".format(100*wm, 100*ws, 100*mm, 100*ms))
'''
HEADER = 'Weighted_F1 | Macro_F1 '
OUTPUT = [HEADER, ' 0.8000;0.7000', HEADER, ' 0.8200;0.7400',
          HEADER, ' 0.8000;0.7000', HEADER, ' 0.8200;0.7400',
          'overall', HEADER, '81.0-1.0', '72.0-2.0']
RECEIPT = '{"author_command_finished":"train","optimizer_steps":124}'


def annotated(source=SOURCE, lines=OUTPUT):
    return annotate_uncertainty([], source, 'train.py', 'a' * 64, output_lines=lines, step_id='train')


@pytest.mark.parametrize('receipt', [[], [RECEIPT]])
def test_observed_rows_match_original_reductions_and_named_column_order(receipt):
    rows = annotated(lines=OUTPUT + receipt)
    assert [(r['name'], r['value'], r['std'], r['runs']) for r in rows] == [
        ('f1_weighted', 81, 1, 4), ('f1_macro', 72, 2, 4)]
    assert [r['source'] for r in rows] == ['stdout:11', 'stdout:12']
    for row in rows:
        assert (row['unit'], row['aggregation'], row['split']) == ('percent', 'mean', '')
        assert row['runs_source']['observation_lines'] == [2, 4, 6, 8]
        assert row['uncertainty_source']['sha256'] == 'a' * 64
        assert row['source_quote'] == '\n'.join(OUTPUT[-3:])


@pytest.mark.parametrize(('old', 'new'), [
    ('np.std(wa)', 'np.max(wa)'),
    ('np.std(wa)', 'np.std(wa, ddof=1)'),
    ('np.std(wa)', 'np.std(ma)'),
    ('100*wm', '10*wm'),
    ('append(m)', 'append(w)'),
    ('macros[split].append(m)', 'macros[split].append(m)\n            weights[split].clear()'),
    ('import numpy as np', 'import numpy as np\nfrom utils import round'),
    ('import numpy as np', 'import numpy as np\nfrom utils import library as np'),
    ('def train():', 'def train(print):'),
    ('    for split in range(2):', '    def unrelated():\n        pass\n    for split in range(2):'),
])
def test_rejects_other_reductions_or_source_rebinding(old, new):
    source = SOURCE.replace(old, new)
    if 'def unrelated' in new:
        start, end = source.index('    for split'), source.index('    wa =')
        source = source[:start] + ''.join('    ' + s for s in source[start:end].splitlines(True)) + source[end:]
    assert not annotated(source)


@pytest.mark.parametrize('lines', [
    OUTPUT + ['trailing text'], OUTPUT + [RECEIPT.replace('train', 'other')],
    OUTPUT[:-1] + ['72.0-0.1'], OUTPUT[:-2] + ['82.0-1.0', OUTPUT[-1]],
    OUTPUT[:3] + OUTPUT[4:], [' 0.8200;0.7400'] + OUTPUT,
    [METRICS_MARKER] + OUTPUT, OUTPUT[:8] + OUTPUT[-3:] + OUTPUT[-3:],
    [HEADER, ' .8000;0.7000'] + OUTPUT[2:],
    OUTPUT[:-2] + ['81.00-1.0', OUTPUT[-1]],
])
def test_mismatching_or_ambiguous_stdout_stays_unbound(lines):
    assert not annotated(lines=lines)


@pytest.mark.parametrize('label', ['???', 'Weighted_F1'])
def test_unknown_or_duplicate_header_is_not_a_numeric_identity(label):
    assert not annotated(SOURCE.replace('Macro_F1', label), [s.replace('Macro_F1', label) for s in OUTPUT])


def test_rejects_reordered_pair_geometry_and_duplicate_prints():
    print_line = SOURCE.splitlines()[-1]
    assert not annotated(SOURCE + '\ndef unrelated(wm, ws, mm, ms):\n' + print_line + '\n')
    assert not annotated(SOURCE.replace('{:.1f}-{:.1f}', '{:.1f} to {:.1f}'),
                         OUTPUT[:-2] + ['81.0 to 1.0', '72.0 to 2.0'])


def test_collection_binds_to_frozen_source_identity(tmp_path):
    source = tmp_path / 'train.py'
    source.write_text(SOURCE, encoding='utf-8')
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    execution = {'steps': [{'id': 'train', 'success': True, 'exit_code': 0, 'stdout': '\n'.join(OUTPUT + [RECEIPT])}]}
    plan = {'steps': [{'id': 'train', 'entrypoint': {'source_path': 'train.py'}}]}
    def collect():
        return collect_author_metrics(execution, workspace=tmp_path, plan=plan, sources={'train.py': original})
    rows, errors = collect()
    assert len(rows) == 2 and not errors and all(row['runs'] == 4 for row in rows)
    source.write_text(SOURCE + '\n# changed\n', encoding='utf-8')
    rows, errors = collect()
    assert errors and not rows
