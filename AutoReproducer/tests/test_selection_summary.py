import ast

import pytest

from src.selection_summary import selection_mean_unit


SOURCE = """from torch import tensor
def run():
    losses, scores = [], []
    for i in range(10):
        for epoch in range(100):
            if loss < previous:
                best = test
        scores.append(best)
    loss, score = tensor(losses), tensor(scores)
    print(f'Loss: {loss.mean():.4f}, Test Accuracy: {float(score.mean()):.3f} ± {score.std():.3f}')
"""


def unit(source, result='fraction'):
    tree = ast.parse(source)
    return selection_mean_unit(tree, tree.body[1], {'loop_line': 4, 'selection_end': 7},
                               {'result': 'best', 'result_unit': result}, 'Test Accuracy:')


def test_summary_keeps_result_scale_until_explicitly_converted():
    assert unit(SOURCE) == 'fraction'
    assert unit(SOURCE, 'percent') == 'percent'
    assert unit(SOURCE.replace('float(score.mean())', 'score.mean() * 100')) == 'percent'


@pytest.mark.parametrize('old,new', [
    ('scores.append(best)', 'scores.append(test)'),
    ('scores.append(best)', 'scores.append(best * 100)'),
    ('scores.append(best)', 'best = test\n        scores.append(best)'),
    ('scores.append(best)', 'scores.append(best)\n        scores.reverse()'),
    ('tensor(scores)', 'tensor(losses)'),
    ('float(score.mean())', 'float(loss.mean())'),
    ('Test Accuracy:', 'Train Accuracy:'),
    ('from torch', 'from other'),
    ('print(f', 'score *= 100\n    print(f'),
    ('print(f', 'print("Test Accuracy:")\n    print(f'),
    ('.3f}', '.3%}'),
])
def test_ambiguous_or_different_summary_is_not_reinterpreted(old, new):
    assert unit(SOURCE.replace(old, new)) is None


def test_plan_review_and_replay_use_source_unit_and_keep_the_proposal_intact(tmp_path):
    import hashlib
    from src.discovered_repository_plan import build_evidence_packet, propose_plan
    from src.discovered_repository_runtime import validate_capture
    from discovered_fixtures import PlannedLLM
    from test_discovered_module_loop import SOURCE as training, series_fixture, use_module_loop

    fixture = series_fixture(tmp_path)
    use_module_loop(fixture)
    workspace, proposal = fixture['workspace'], fixture['proposal']
    script = 'from torch import tensor\n' + training.replace(
        "print('Test Accuracy:', np.mean(results))",
        "values = tensor(results)\nprint(f'Test Accuracy: {float(values.mean()):.3f}')")
    (workspace / 'train.py').write_bytes(script.encode())
    fixture['snapshot']['files']['train.py'] = hashlib.sha256(script.encode()).hexdigest()
    next(c for c in proposal['citations'] if c.get('path') == 'train.py')['quote'] = script
    proposal['capture']['reported_metric'] = {'label': 'Test Accuracy:', 'unit': 'percent'}
    packet = build_evidence_packet(fixture['pdf'], workspace, fixture['snapshot'])
    plan = propose_plan(PlannedLLM(proposal), packet, workspace)
    assert proposal['capture']['reported_metric']['unit'] == 'percent'
    assert plan['capture']['reported_metric']['unit'] == 'fraction'
    assert validate_capture(plan['capture'], packet, workspace) == plan['capture']
