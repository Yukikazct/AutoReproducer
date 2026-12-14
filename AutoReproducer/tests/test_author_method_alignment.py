"""Static composition evidence never grants a numerical or strict verdict."""
from copy import deepcopy
import hashlib
import json

import pytest

from src.author_method_alignment import (align_method_components, align_numbered_baseline,
                                         align_requested_implementation)


@pytest.mark.parametrize('change', [None, 'model_option', 'unrequested', 'other_row', 'default', 'revision',
                                    'rewritten', 'ambiguous', 'changed_source', 'step', 'split', 'column'])
def test_requested_implementation_only_links_the_explicit_cli_identifier(tmp_path, change):
    option = '--model' if change == 'model_option' else '--net'
    script = f"parser.add_argument('{option}', type=str, default='Code_A')\nargs = parser.parse_args()\n"
    if change == 'rewritten':
        script += "args.net = 'Code_B'\n"
    (tmp_path / 'main.py').write_bytes(script.encode())
    sha = hashlib.sha256(script.encode()).hexdigest()
    packet = {'repository': {'files': {'main.py': sha}, 'revision': 'a' * 40}}
    argv = ['python', 'main.py', option, 'Code_A']
    if change == 'ambiguous':
        argv += ['--model=Code_B']
    if change == 'changed_source':
        (tmp_path / 'main.py').write_bytes(b'changed')
    plan = {'repository': {'revision': ('b' if change == 'revision' else 'a') * 40},
            'steps': [{'id': 'train', 'cwd': '.', 'argv': argv[:2] if change == 'default' else argv,
                       'entrypoint': {'kind': 'script', 'target': 'main.py', 'source_path': 'main.py'}}]}
    record = {'id': 'other:stdout:1' if change == 'step' else 'train:stdout:1', 'step_id': 'train',
              'split': 'validation' if change == 'split' else 'test'}
    ref = {'method': 'Other' if change == 'other_row' else 'Paper(A)',
           'column_evidence': {'status': 'unknown' if change == 'column' else 'verified'}}
    requested = {'method': 'Paper(A)' if change == 'unrequested' else 'Paper(A) (Code_A)'}
    result = align_requested_implementation(ref, {'method': 'Code_A'}, packet, plan, tmp_path, record, requested)
    if change in (None, 'model_option'):
        assert result['requested_label'] == requested['method']
        assert result['max_comparison_status'] == 'reference_only'
        assert result['binding']['source_sha256'] == {'main.py': sha}
        assert not result['effective_runtime_verified'] and not result['independently_verified']
    else:
        assert result is None


@pytest.mark.parametrize('change', [None, 'model', 'mode', 'source', 'loss', 'number', 'page', 'split',
                                    'ambiguous', 'different_request', 'unverified_column'])
def test_static_numbered_baseline_needs_matching_model_loss_command_and_paper(tmp_path, change):
    code = '''import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--net', type=str, choices=['Small', 'Large'])
parser.add_argument('--loss', type=str, choices=['CE', 'other'])
args = parser.parse_args()
network = args.net
if network == 'Small':
    Net = SmallClassifier
if args.loss == 'CE':
    loss = F.cross_entropy(output, y)
train(Net)
'''
    command = 'python main.py --net Small --loss CE'
    readme = '* Traditional model\n\n' + chr(96) * 3 + '\n' + command + '\n' + chr(96) * 3
    readme += "\nChoose traditional models (loss='CE')."
    if change == 'ambiguous':
        code += 'network = other\n'
    if change == 'loss':
        code = code.replace('cross_entropy', 'mse_loss')
    files = {}
    for name, text in [('main.py', code), ('README.md', readme)]:
        (tmp_path / name).write_bytes(text.encode())
        files[name] = {'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    if change == 'source':
        (tmp_path / 'main.py').write_text('modified', encoding='utf-8')
    page = 'We apply the traditional learning method in (7).'
    sha = hashlib.sha256(page.encode()).hexdigest()
    packet = {'pdf': {'pages': [{'page': 4, 'text': page, 'sha256': sha}]},
              'repository': {'files': files, 'revision': 'a' * 40}}
    argv = command.split()
    if change == 'mode':
        argv[-1] = 'other'
    plan = {'repository': {'revision': 'a' * 40}, 'steps': [{'id': 'train', 'argv': argv, 'cwd': '.',
            'entrypoint': {'kind': 'script', 'source_path': 'main.py'}}]}
    record = {'id': 'train:stdout:0', 'step_id': 'train', 'split': 'validation' if change == 'split' else 'test',
              'name': 'accuracy'}
    ref = {'method': 'Small (7)', 'column_evidence': {'page': 4, 'page_sha256': '' if change == 'page' else sha,
           'basis': ['adjacent_model_numbered_method'], 'parent_model': 'Small',
           'training_variant': '(8)' if change == 'number' else '(7)',
           'status': 'unknown' if change == 'unverified_column' else 'verified'}}
    request = {'method': 'Small (7) traditional cross-entropy baseline, CE'}
    if change == 'different_request':
        request['method'] += ' with smoothing'
    actual = {'method': 'AnotherClassifier' if change == 'model' else 'SmallClassifier'}
    aligned = align_numbered_baseline(ref, actual, packet, plan, tmp_path, record, request)
    if change:
        assert aligned is None
    else:
        assert aligned['status'] == 'source_bound_static'
        assert aligned['max_comparison_status'] == 'reference_only' and not aligned['independently_verified']


ENTRY = '''import argparse
from models import Gate_Classifier

def train(args):
    model = Gate_Classifier(args.base)
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=str, default='Beta')
    args = parser.parse_args()
    train(args)
'''

MODELS = '''from library import AlphaConv, BetaConv

class Gate:
    def __init__(self, component):
        self.component = component

    def forward(self, x):
        gated = self.component(x)
        return gated

class Gate_Classifier:
    def __init__(self, base):
        if base == 'Alpha':
            self.conv = AlphaConv()
        elif base == 'Beta':
            self.conv = BetaConv()
        self.gate = Gate(self.conv)

    def forward(self, x):
        transformed = self.conv(x)
        rate = self.gate(x)
        result = transformed * rate
        return result
'''


def make_alignment_sources(tmp_path, *, entry=ENTRY, models=MODELS,
                           paper='Our Gate (applied to Alpha, i.e., Gate-Alpha) method.',
                           implementation='Gate_Classifier', label='Gate-Alpha', base='Alpha'):
    """Reusable integration fixture: arguments match align_method_components."""
    workspace = tmp_path / 'author'
    workspace.mkdir(parents=True, exist_ok=True)
    files = {}
    for path, text in [('train.py', entry), ('models.py', models)]:
        (workspace / path).write_bytes(text.encode('utf-8'))
        files[path] = {'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    pdf_hash = 'a' * 64
    packet = {'repository': {'url': 'https://github.com/example/official', 'revision': 'b' * 40, 'files': files},
              'pdf': {'sha256': pdf_hash, 'pages': [{'page': 1, 'text': paper,
                      'sha256': hashlib.sha256(paper.encode()).hexdigest()}]}}
    step = {'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', '--base', base], 'cwd': '.',
            'entrypoint': {'kind': 'script', 'target': 'train.py', 'source_path': 'train.py'}}
    plan = {'steps': [step]}
    record = {'id': 'train:stdout:1', 'step_id': 'train', 'name': 'accuracy', 'value': 0.8,
              'split': 'test', 'source': 'train:stdout:1', 'source_quote': 'Test accuracy: 0.8'}
    reference = {'method': label, 'dataset': 'Example', 'split': 'test'}
    actual = {'method': implementation, 'dataset': 'Example', 'split': 'test'}
    return reference, actual, packet, plan, workspace, record


def test_explicit_composition_is_scoped_static_evidence_only(tmp_path):
    args = make_alignment_sources(tmp_path)
    before = deepcopy(args[:4])
    evidence = align_method_components(*args)
    assert evidence['status'] == 'source_bound_static', evidence
    assert evidence['reference_label'] == 'Gate-Alpha'
    assert evidence['actual_label'] == 'Gate_Classifier'
    assert evidence['max_comparison_status'] == 'reference_only'
    assert evidence['independently_verified'] is False
    assert evidence['effective_runtime_verified'] is False
    assert evidence['binding']['metric_id'] == args[-1]['id']
    assert evidence['binding']['argv'] == args[3]['steps'][0]['argv']
    assert evidence['binding']['source_sha256'] == {path: value['sha256'] for path, value in args[2]['repository']['files'].items()}
    assert evidence['components']['base'] == 'Alpha'
    assert evidence['components']['base_constructor'] == 'AlphaConv'
    assert args[:4] == before
    assert all(item['quote'] for item in evidence['source_evidence'])


@pytest.mark.parametrize('change', [
    lambda r, a, p, plan, w, m: plan['steps'][0]['argv'].__setitem__(-1, 'Beta'),
    lambda r, a, p, plan, w, m: plan['steps'][0]['argv'].extend(['--base', 'Beta']),
    lambda r, a, p, plan, w, m: plan['steps'][0]['argv'].extend(['--bas', 'Beta']),
    lambda r, a, p, plan, w, m: plan['steps'][0]['argv'].__setitem__(2, '--bas'),
    lambda r, a, p, plan, w, m: m.update(step_id='another'),
    lambda r, a, p, plan, w, m: a.update(id='train:stdout:2'),
    lambda r, a, p, plan, w, m: a.update(step_id='another'),
    lambda r, a, p, plan, w, m: m.update(repository_revision='c' * 40),
    lambda r, a, p, plan, w, m: m.update(interpretation_citations=[{'source': 'repository', 'revision': 'c' * 40}]),
    lambda r, a, p, plan, w, m: r.update(pdf_sha256='d' * 64),
    lambda r, a, p, plan, w, m: plan['steps'][0]['entrypoint'].update(source_path='other.py'),
    lambda r, a, p, plan, w, m: p['repository']['files']['models.py'].update(sha256='0' * 64),
    lambda r, a, p, plan, w, m: p['repository']['files']['models.py'].update(text=MODELS + '\n# changed'),
    lambda r, a, p, plan, w, m: p['pdf']['pages'][0].update(text='Gate (applied to Beta, i.e., Gate-Alpha)'),
    lambda r, a, p, plan, w, m: m.update(summary_source={'path': 'other.py', 'source_sha256': 'f' * 64}),
])
def test_another_branch_scope_or_hash_cannot_reuse_a_bridge(tmp_path, change):
    args = make_alignment_sources(tmp_path)
    change(*args)
    assert align_method_components(*args)['status'] == 'unknown'


@pytest.mark.parametrize('paper,label', [
    ('We compare Gate, Alpha and Gate-Alpha.', 'Gate-Alpha'),
    ('Gate (applied to Alpha, i.e., Gate-Alpha+)', 'Gate-Alpha+'),
    ('Gate (applied to Alpha, i.e., Gate-Alpha (PPR))', 'Gate-Alpha (PPR)'),
    ('Gate (applied to Alpha, i.e., Gate-Beta)', 'Gate-Beta'),
    ('Gate (applied to Alpha, i.e., Gate-Alpha)\nGate (applied to Alpha, i.e., Gate-Alpha)', 'Gate-Alpha'),
])
def test_cooccurrence_invented_names_and_distinct_variants_stay_unknown(tmp_path, paper, label):
    args = make_alignment_sources(tmp_path, paper=paper, label=label)
    assert align_method_components(*args)['status'] == 'unknown'


@pytest.mark.parametrize('entry', [
    ENTRY.replace('    train(args)', "    args.base = 'Beta'\n    train(args)"),
    ENTRY.replace('    train(args)', "    setattr(args, 'base', 'Beta')\n    train(args)"),
    ENTRY.replace('    train(args)', "    args.__dict__['base'] = 'Beta'\n    train(args)"),
    ENTRY.replace('    train(args)', '    configure(args)\n    train(args)'),
    ENTRY.replace('    train(args)', '    train(other_args)'),
    ENTRY.replace("    parser.add_argument('--base'", "    parser.set_defaults(base='Beta')\n    parser.add_argument('--base'"),
    ENTRY.replace("type=str", "type=convert"),
    ENTRY.replace("default='Beta'", "default='Beta', action='append'"),
    ENTRY + '\nGate_Classifier = Other\n',
])
def test_overrides_opaque_conversion_and_argument_escape_stay_unknown(tmp_path, entry):
    args = make_alignment_sources(tmp_path, entry=entry)
    assert align_method_components(*args)['status'] == 'unknown'


@pytest.mark.parametrize('models', [
    MODELS.replace('transformed = self.conv(x)', 'transformed = x'),
    MODELS.replace('rate = self.gate(x)', 'rate = x'),
    MODELS.replace('return result', 'result = x\n        return result'),
    MODELS.replace('gated = self.component(x)', 'gated = x'),
    MODELS.replace('self.gate = Gate(self.conv)', 'self.gate = Gate(other)'),
    MODELS.replace('self.gate = Gate(self.conv)', 'self.conv = BetaConv()\n        self.gate = Gate(self.conv)'),
    MODELS.replace('self.component = component', 'self.component = component\n        self.component = Other()'),
    MODELS.replace("        if base == 'Alpha':", "        base = 'Beta'\n        if base == 'Alpha':"),
    MODELS.replace('class Gate_Classifier:', '@decorate\nclass Gate_Classifier:'),
])
def test_unused_or_overwritten_component_cannot_prove_the_method(tmp_path, models):
    args = make_alignment_sources(tmp_path, models=models)
    assert align_method_components(*args)['status'] == 'unknown'


def test_default_selector_is_not_substituted_for_explicit_current_argv(tmp_path):
    args = make_alignment_sources(tmp_path, entry=ENTRY.replace("default='Beta'", "default='Alpha'"))
    args[3]['steps'][0]['argv'] = ['python', 'train.py']
    assert align_method_components(*args)['status'] == 'unknown'


def test_equivalent_equals_option_is_explicit_and_auditable(tmp_path):
    args = make_alignment_sources(tmp_path)
    args[3]['steps'][0]['argv'] = ['python', 'train.py', '--base=Alpha']
    evidence = align_method_components(*args)
    assert evidence['status'] == 'source_bound_static', evidence
    assert evidence['components']['explicit_tokens'] == ['--base=Alpha']


def test_paper_pages_are_never_joined_to_invent_a_relation(tmp_path):
    args = make_alignment_sources(tmp_path)
    pages = ['Our Gate (applied to Alpha,', 'i.e., Gate-Alpha) method.']
    args[2]['pdf']['pages'] = [{'page': i + 1, 'text': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
                             for i, text in enumerate(pages)]
    assert align_method_components(*args)['status'] == 'unknown'
