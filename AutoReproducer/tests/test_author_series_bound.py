import ast
import hashlib
from textwrap import indent

import pytest

from src.author_series_bound import direct_series_bound


ENTRY = """import argparse
import numpy as np
from tqdm import tqdm
from setup import prepare
parser = argparse.ArgumentParser()
parser.add_argument('--trials', dest='samples', type=int, default=12)
parser.add_argument('--epochs', type=int, default=60)
parser.add_argument('--folds', type=int, default=3)
args = parser.parse_args()
prepare(args)
scores = np.zeros(args.samples, dtype=float)
progress = tqdm(range(args.samples), unit='run')
for i in progress:
    split = splits[i % args.folds]
    model = Model()
    best_loss = float('inf')
    for epoch in range(args.epochs):
        train(model, split)
        metrics = evaluate(model, split)
        if metrics['loss'] < best_loss:
            best_loss = metrics['loss']
            test_score = metrics['accuracy']
    scores[i] = test_score
print('mean:', np.mean(scores))
"""
HELPER = """def prepare(options):
    record_split_count(options.folds)
"""


def bound(entry=ENTRY, helper=HELPER, effective=12):
    files = {'main.py': {'text': entry, 'sha256': '1' * 64}, 'setup.py': {'text': helper}}
    parameters = {}
    for node in ast.parse(ENTRY).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and getattr(node.value.func, 'attr', '') == 'add_argument':
            options = {kw.arg: kw.value for kw in node.value.keywords}
            name = options['dest'].value if 'dest' in options else node.value.args[0].value[2:]
            parameters[name] = {'type': 'int', 'value': effective if name == 'samples' else options['default'].value,
                                'source': {'path': 'main.py', 'quote': ast.get_source_segment(ENTRY, node)}}
    return direct_series_bound(files, 'main.py', parameters)


@pytest.mark.parametrize('effective', [12, 27])
def test_binds_only_the_outer_published_score_count(effective):
    field, value, line = bound(effective=effective)
    assert (field, value) == ('samples', effective)
    assert ENTRY.splitlines()[line - 1] == 'for i in progress:'


def test_direct_range_and_unrelated_local_rebinding():
    entry = ENTRY.replace("progress = tqdm(range(args.samples), unit='run')\nfor i in progress:",
                          "def unrelated():\n    args = None\n    range = None\nfor i in range(args.samples):")
    assert bound(entry)[:2] == ('samples', 12)


@pytest.mark.parametrize(('before', 'after'), [
    ('prepare(args)', 'args.samples = args.folds'),
    ('prepare(args)', 'args = other.parse_args()'),
    ('args = parser.parse_args()', 'args = other.parse_args()'),
    ("parser.add_argument('--trials'", "unrelated.add_argument('--trials'"),
    ('parser = argparse.ArgumentParser()', 'parser = unrelated.ArgumentParser()'),
    ('import argparse', 'import something_else as argparse'),
    ('import numpy as np', 'import other_arrays as np'),
    ('import numpy as np', 'from other_arrays import numpy as np'),
    ('prepare(args)', 'prepare = other_function\nprepare(args)'),
    ('args = parser.parse_args()', 'configure_defaults(parser)\nargs = parser.parse_args()'),
    ('args = parser.parse_args()', 'parser.set_defaults(samples=3)\nargs = parser.parse_args()'),
    ('prepare(args)', 'setattr(args, "samples", 3)'),
    ('prepare(args)', 'alias = args\nalias.samples = 3'),
    ('for i in progress:', 'next(progress)\nfor i in progress:'),
    ('for i in progress:', 'progress = range(3)\nfor i in progress:'),
    ('progress = tqdm', 'range = other_range\nprogress = tqdm'),
    ('progress = tqdm', 'tqdm = other_progress\nprogress = tqdm'),
    ('for i in progress:', 'for i in range(args.epochs):'),
    ('scores = np.zeros(args.samples', 'scores = np.zeros(args.folds'),
    ('scores[i] = test_score', 'if i == 2:\n        break\n    scores[i] = test_score'),
    ('scores[i] = test_score', 'scores[0] = test_score'),
    ('scores[i] = test_score', 'test_score = 1\n    scores[i] = test_score'),
    ('np.mean(scores)', 'np.mean(other_scores)'),
])
def test_no_binding_for_other_object_count_or_aggregation(before, after):
    assert bound(ENTRY.replace(before, after)) is None


def test_opaque_or_mutating_preparation_cannot_establish_effective_count():
    for helper in ("def prepare(options):\n    options.samples = 3\n",
                   "def prepare(options):\n    mutate(options)\n",
                   "def prepare(options):\n    change(options.__dict__)\n"):
        assert bound(helper=helper) is None


def test_star_import_cannot_replace_the_builtin_range():
    assert bound(ENTRY.replace('from setup import prepare', 'from setup import *'), HELPER + '\nrange = other_range\n') is None


def test_optional_inference_skips_unsupported_source_syntax_and_depth():
    legacy = "print 'Python 2 source'\n"
    assert bound(legacy) is None
    assert bound(ENTRY.replace('from setup import prepare', 'from setup import *'), legacy) is None
    assert bound(ENTRY + '\ndeep = ' + '-' * 4000 + '1\n') is None


def test_strict_protocol_distinguishes_documented_split_count_from_total_runs(tmp_path):
    from discovered_fixtures import fixture_protocol, make_experiment, write_pdf
    from src.agents.experiment_protocol import validate_experiment_protocol
    from src.discovered_repository_plan import build_evidence_packet, _planning_view, PlanEvidenceError

    fixture = make_experiment(tmp_path)
    workspace, proposal = fixture['workspace'], fixture['proposal']
    citations = {c['id']: c for c in proposal['citations']}
    repetition = 'We report a mean over 12 training runs cycling through 3 fixed splits.'
    metrics = citations['paper_results']['quote'].splitlines()
    metrics[-2] = repetition
    introduction = ['Separating Signed Signals', 'Abstract', 'Our source code is available at ' + fixture['snapshot']['url'],
                    citations['paper_protocol']['quote']]
    write_pdf(fixture['pdf'], [introduction, ['Methods'], metrics])
    citations['paper_results']['quote'] = '\n'.join(metrics)
    readme = citations['readme']['quote'].replace('This command executes a single run, without averaging repeated experiments.', repetition)
    script = citations['script']['quote'].replace('import json', 'import numpy as np\nimport json').replace(
        'args = parser.parse_args()', "parser.add_argument('--trials', type=int, default=12)\nargs = parser.parse_args()")
    setup, training = script.split('model = SignalModel()\n')
    training, _ = training.split('model.eval()')
    training = 'model = SignalModel()\nbest_loss = float("inf")\n' + training + (
        '    with torch.no_grad():\n'
        '        logits = model(features)\n'
        '        metrics = {"loss": torch.nn.functional.cross_entropy(logits[6:8], labels[6:8]).item()}\n'
        '        if metrics["loss"] < best_loss:\n'
        '            best_loss = metrics["loss"]\n'
        '            test_score = (logits[idx_test].argmax(1) == labels[idx_test]).float().mean().item()\n'
        'scores[i] = test_score\n')
    setup += 'scores = np.zeros(args.trials)\nfor i in range(args.trials):\n'
    script = setup + '    idx_test = torch.tensor([8 + i % 3, 11])\n' + indent(training, '    ') + 'print(np.mean(scores))\n'
    for name, source in [('README.md', readme), ('train.py', script)]:
        raw = source.encode()
        (workspace / name).write_bytes(raw)
        fixture['snapshot']['files'][name] = hashlib.sha256(raw).hexdigest()
    citations['readme']['quote'] = readme
    citations['script']['quote'] = "parser.add_argument('--trials', type=int, default=12)"
    proposal['capture']['expected_runs'] = 12
    packet = build_evidence_packet(fixture['pdf'], workspace, fixture['snapshot'])
    raw_protocol = fixture_protocol(proposal, _planning_view(packet))
    accepted = validate_experiment_protocol(raw_protocol, packet, workspace)
    assert accepted['repetitions']['count'] == accepted['effective_author_parameters']['trials']['value'] == 12
    raw_protocol['repetitions']['count'] = 3
    with pytest.raises(PlanEvidenceError, match='Paper repetition count 3 conflicts.*trials=12'):
        validate_experiment_protocol(raw_protocol, packet, workspace)
