"""Source-bound output preparation must not evaluate author expressions."""
from copy import deepcopy
import hashlib

import pytest

from src.author_outputs import output_directories
from src.discovered_repository_plan import build_evidence_packet, propose_plan
from src.discovered_repository_runtime import verify_capture
from discovered_fixtures import PlannedLLM
from test_discovered_repository_series import run_series


def test_symbolic_checkpoint_and_joined_log_parents_are_source_bound():
    source = """import torch, os
checkpoint = 'pretrained/' + '{}_{}'.format(args.dataset, stamp) + '.pt'
torch.save(model.state_dict(), checkpoint)
with open(os.path.join('logs', f'{args.dataset}_results.txt'), 'w') as stream:
    stream.write('complete')
with open('data/input.json', 'r') as stream:
    pass
"""
    outputs = output_directories(source)
    assert [item['directory'] for item in outputs] == ['pretrained', 'logs']
    assert all(item['statement'] in source for item in outputs)


@pytest.mark.parametrize('source', [
    "torch.save(model.state_dict(), directory + '/weights.pt')",
    "checkpoint = 'pretrained/weights.pt'\ncheckpoint = user_path\ntorch.save(model.state_dict(), checkpoint)",
    "torch.save(model.state_dict(), make_path())",
])
def test_dynamic_or_ambiguous_output_directory_is_not_guessed(source):
    assert output_directories(source) == []


@pytest.mark.parametrize('expression,directory', [
    ("'checkpoint/{}_best_mlp'.format(args.dataset)", 'checkpoint'),
    ("'logs/{dataset}_results.txt'.format(dataset=args.dataset)", 'logs'),
    ("'checkpoint/{{fold}}/{}_best.pt'.format(args.dataset)", 'checkpoint/{fold}'),
    ("'checkpoint/{{}}_best.pt'.format(unused())", 'checkpoint'),
    ("'checkpoint/model.pt'.format(unused())", 'checkpoint'),
    ("r'checkpoint\\{}_best_mlp'.format(args.dataset)", 'checkpoint'),
    ("'checkpoint/{dataset!r:>{width}}_best_mlp'.format(**options)", 'checkpoint'),
    ("'checkpoint/{}_best_mlp'.format(*values, **options)", 'checkpoint'),
    ("'checkpoint/{}/nested/model.pt'.format(args.run)", 'checkpoint'),
    ("os.path.join('artifacts', '{}_best.pt'.format(args.dataset))", 'artifacts'),
])
def test_literal_format_output_prefix_stops_before_replacement(expression, directory):
    source = 'torch.save(model.state_dict(), ' + expression + ')'
    assert output_directories(source) == [
        {'directory': directory, 'line': 1, 'statement': source}]


def test_formatted_global_checkpoint_and_write_mode_keep_source_binding():
    source = """checkpoint = 'checkpoint/{}_best_mlp'.format(args.dataset)
torch.save(model.state_dict(), checkpoint)
with open('logs/{dataset}_results.txt'.format(dataset=args.dataset), mode='w') as stream:
    stream.write('complete')
with open('input/{dataset}.json'.format(dataset=args.dataset), 'r') as stream:
    pass
"""
    outputs = output_directories(source)
    assert [item['directory'] for item in outputs] == ['checkpoint', 'logs']
    assert [item['line'] for item in outputs] == [2, 3]
    assert all(item['statement'] in source for item in outputs)


@pytest.mark.parametrize('expression', [
    "'{}/checkpoint/model.pt'.format(args.directory)",
    "'checkpoint_{}/model.pt'.format(args.directory)",
    "'{}_model.pt'.format('checkpoint/')",
    "template.format(args.dataset)",
    "make_template().format(args.dataset)",
    "b'checkpoint/{}_best_mlp'.format(args.dataset)",
    "'checkpoint/{dataset}_best_mlp'.format_map(options)",
])
def test_format_does_not_infer_a_dynamic_directory_or_evaluate_arguments(expression):
    source = "template = 'checkpoint/{}_best_mlp'\n"
    source += 'torch.save(model.state_dict(), ' + expression + ')'
    assert output_directories(source) == []


@pytest.mark.parametrize('template', [
    'checkpoint/{', 'checkpoint/}', 'checkpoint/{}_bad{',
    'checkpoint/{name!rr}', 'checkpoint/{name!}', 'checkpoint/{name',
])
def test_malformed_literal_format_does_not_crash_output_planning(template):
    source = 'torch.save(model.state_dict(), ' + repr(template) + '.format(value))'
    assert output_directories(source) == []


def test_format_argument_side_effects_are_never_executed(tmp_path):
    marker = tmp_path / 'format_argument_executed'
    source = ("torch.save(model.state_dict(), 'checkpoint/{}_best.pt'.format("
              "__import__('pathlib').Path(" + repr(str(marker)) + ").write_text('executed')))" )
    assert [item['directory'] for item in output_directories(source)] == ['checkpoint']
    assert not marker.exists()


def use_formatted_checkpoint(fixture, directory='checkpoint'):
    use_checkpoint_directory(fixture)
    path = fixture['workspace'] / 'train.py'
    text = path.read_text('utf-8').replace("'pretrained/' + str(run) + '.pt'",
        repr(directory + '/{}_best_mlp') + '.format(run)')
    path.write_text(text, encoding='utf-8')
    fixture['snapshot']['files'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    next(item for item in fixture['proposal']['citations'] if item.get('path') == path.name)['quote'] = text
    fixture['packet'] = build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])


def test_formatted_output_parent_is_pinned_to_author_source_before_execution(tmp_path):
    from test_discovered_repository_series import series_fixture
    fixture = series_fixture(tmp_path)
    use_formatted_checkpoint(fixture)
    plan = propose_plan(PlannedLLM(fixture['proposal']), fixture['packet'], fixture['workspace'])
    output, = plan['steps'][0]['output_directories']
    assert output['path'] == 'checkpoint'
    assert output['source_path'] == 'train.py'
    assert output['source_sha256'] == fixture['snapshot']['files']['train.py']
    assert "'checkpoint/{}_best_mlp'.format(run)" in output['statement']
    assert not (fixture['workspace'] / 'checkpoint').exists()


@pytest.mark.parametrize('directory', [
    '../outside', '/absolute', 'C:/outside', r'\\server\share', '.git/objects',
    'nested/../../outside', 'con/weights',
])
def test_formatted_output_parent_retains_workspace_and_git_guards(tmp_path, directory):
    from test_discovered_repository_series import series_fixture
    fixture = series_fixture(tmp_path)
    use_formatted_checkpoint(fixture, directory)
    with pytest.raises(ValueError):
        propose_plan(PlannedLLM(fixture['proposal']), fixture['packet'], fixture['workspace'])


def test_formatted_output_parent_cannot_replace_existing_file(tmp_path):
    from test_discovered_repository_series import series_fixture
    fixture = series_fixture(tmp_path)
    use_formatted_checkpoint(fixture)
    (fixture['workspace'] / 'checkpoint').write_text('existing author data', encoding='utf-8')
    with pytest.raises(ValueError, match='existing file'):
        propose_plan(PlannedLLM(fixture['proposal']), fixture['packet'], fixture['workspace'])


def use_checkpoint_directory(fixture):
    path = fixture['workspace'] / 'train.py'
    text = path.read_text('utf-8').replace('    model.train()\n    return accuracy, model',
        "    torch.save(model.state_dict(), 'pretrained/' + str(run) + '.pt')\n"
        '    model.train()\n    return accuracy, model')
    path.write_text(text, encoding='utf-8')
    fixture['snapshot']['files'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    next(item for item in fixture['proposal']['citations'] if item.get('path') == path.name)['quote'] = text


def test_native_checkpoint_parents_exist_before_complete_author_series(tmp_path):
    fixture, plan, digest, execution = run_series(tmp_path, 'cpu', use_checkpoint_directory)
    directories = plan['steps'][0]['output_directories']
    assert [item['path'] for item in directories] == ['pretrained']
    assert directories[0]['source_sha256'] == fixture['snapshot']['files']['train.py']
    assert len(list((fixture['workspace'] / 'pretrained').glob('*.pt'))) == 3
    result = verify_capture(plan, fixture['workspace'], execution, digest)
    assert result['protocol_pass'] and result['independent_metrics_pass']


@pytest.mark.parametrize('directory', ['../outside', '/absolute', '.git/objects'])
def test_output_directory_cannot_escape_workspace_or_write_git(tmp_path, directory):
    from test_discovered_repository_series import series_fixture
    fixture = series_fixture(tmp_path)
    use_checkpoint_directory(fixture)
    path = fixture['workspace'] / 'train.py'
    text = path.read_text('utf-8').replace("'pretrained/'", repr(directory + '/'))
    path.write_text(text, encoding='utf-8')
    fixture['snapshot']['files'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    proposal = deepcopy(fixture['proposal'])
    next(item for item in proposal['citations'] if item.get('path') == path.name)['quote'] = text
    packet = build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    with pytest.raises(ValueError):
        propose_plan(PlannedLLM(proposal), packet, fixture['workspace'])
