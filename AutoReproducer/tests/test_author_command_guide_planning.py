"""Following an author guide must preserve its full native invocation."""
import pytest

from src.author_execution_plan import propose_author_execution_plan
from src.discovered_repository_plan import PlanEvidenceError
from test_author_command_inference import TRAIN, packet_for


def guide_packet(tmp_path, guide):
    packet = packet_for(tmp_path, {
        'README.md': '[Original experiment instructions](docs/experiment.md)',
        'docs/experiment.md': guide,
        'experiments/node/classification.py': TRAIN,
    })
    packet['repository']['files'] = {'README.md': packet['repository']['files']['README.md']}
    return packet


def test_linked_guide_literal_settings_take_precedence_over_native_defaults(tmp_path):
    packet = guide_packet(tmp_path, 'Our experiment uses the complete Cora input.\n'
        '```sh\npython experiments/node/classification.py --epochs 500 --seed 9\n```')
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'experiments/node/classification.py', '--epochs', '500', '--seed', '9']
    assert plan['steps'][0]['cwd'] == '.'
    assert plan['command_source']['path'] == 'docs/experiment.md'
    assert plan['command_source']['sha256'] == packet['file_inventory']['docs/experiment.md']['sha256']


def test_linked_guide_prose_directory_keeps_original_invocation(tmp_path):
    packet = guide_packet(tmp_path, 'Navigate into `experiments/node` before training.\n'
        '```sh\npython classification.py --epochs 500 --seed 9\n```')
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['cwd'] == 'experiments/node'
    assert plan['steps'][0]['argv'] == ['python', 'classification.py', '--epochs', '500', '--seed', '9']


@pytest.mark.parametrize('invocation', ['classification.py', '-u classification.py', '-m classification'])
def test_nested_readme_resolves_document_relative_entrypoint(tmp_path, invocation):
    packet = packet_for(tmp_path, {
        'README.md': 'Each benchmark is run in its own task directory.',
        'experiments/node/README.md': f'Train with:\n```sh\npython {invocation} --epochs 500 --seed 9\n```',
        'experiments/node/classification.py': TRAIN,
    })
    plan = propose_author_execution_plan(None, packet, tmp_path)
    step = plan['steps'][0]
    assert step['cwd'] == 'experiments/node'
    assert step['argv'] == ['python', *invocation.split(), '--epochs', '500', '--seed', '9']
    assert plan['command_source']['path'] == 'experiments/node/README.md'
    assert plan['command_source']['cwd_evidence'] == 'document_relative_entrypoint'


def test_nested_tool_command_does_not_block_training_inference(tmp_path):
    packet = packet_for(tmp_path, {
        'README.md': 'Training is implemented in `train.py`.',
        'docs/README.md': 'Build documentation:\n```sh\npython build.py\n```',
        'docs/build.py': 'print("docs")\n',
        'train.py': TRAIN,
    })
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'train.py']
    assert plan['command_source']['kind'] == 'source_inference'


@pytest.mark.parametrize('directory_hint', ['', 'cd .\n'])
def test_nested_readme_needs_explicit_cwd_when_both_entrypoints_exist(tmp_path, directory_hint):
    packet = packet_for(tmp_path, {
        'benchmark/README.md': f'```sh\n{directory_hint}python train.py --epochs 500\n```',
        'benchmark/train.py': TRAIN,
        'train.py': TRAIN,
    })
    if not directory_hint:
        with pytest.raises(PlanEvidenceError, match='explicit working directory is required'):
            propose_author_execution_plan(None, packet, tmp_path)
        return
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['cwd'] == '.'
    assert plan['steps'][0]['entrypoint']['source_path'] == 'train.py'
    assert plan['command_source']['cwd_quote'] == 'cd .'


def test_incomplete_guide_literal_must_not_silently_revert_to_defaults(tmp_path):
    packet = guide_packet(tmp_path, '```sh\npython experiments/node/classification.py --epochs <author-value>\n```')
    with pytest.raises(PlanEvidenceError):
        propose_author_execution_plan(None, packet, tmp_path)


def test_unlinked_document_is_not_a_literal_command_source(tmp_path):
    packet = guide_packet(tmp_path, 'Our experiment is implemented in `experiments/node/classification.py`.')
    extra = packet_for(tmp_path, {'docs/unrelated.md': 'python experiments/node/classification.py --seed 999'})
    packet['file_inventory'].update(extra['file_inventory'])
    packet['repository']['files'].update(extra['repository']['files'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'classification.py']
    assert plan['steps'][0]['cwd'] == 'experiments/node'
    assert plan['command_source']['kind'] == 'source_inference'


@pytest.mark.parametrize('installation', ['python setup.py install', 'python -u setup.py develop', 'python -m setup install'])
def test_guide_installation_never_replaces_the_following_training_command(tmp_path, installation):
    packet = guide_packet(tmp_path, 'First install the package:\n' + installation + '\n'
        'Then train:\npython experiments/node/classification.py --epochs 500 --seed 9\n')
    extra = packet_for(tmp_path, {'setup.py': "print('setup only')\n"})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'experiments/node/classification.py', '--epochs', '500', '--seed', '9']


def test_installation_only_literal_does_not_block_descriptive_training_defaults(tmp_path):
    packet = guide_packet(tmp_path, 'First install:\npython setup.py install\n'
        'The native training defaults live in `experiments/node/classification.py`.')
    extra = packet_for(tmp_path, {'setup.py': "print('setup only')\n"})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'classification.py']
    assert plan['command_source']['kind'] == 'source_inference'


@pytest.mark.parametrize('tool', ['python -m pytest', 'python3 -u -m unittest', 'python -m sphinx.cmd.build docs build'])
def test_external_test_and_documentation_tools_do_not_block_training_inference(tmp_path, tool):
    packet = guide_packet(tmp_path, 'Run the optional tests or documentation:\n' + tool + '\n'
        'The native training defaults live in `experiments/node/classification.py`.')
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'classification.py']
    assert plan['command_source']['kind'] == 'source_inference'


@pytest.mark.parametrize('name', ['docs/tools.py', 'docs/train_helper.py'])
def test_local_documentation_tools_and_uncalled_training_helpers_do_not_replace_training(tmp_path, name):
    packet = guide_packet(tmp_path, 'Generate the documentation:\npython ' + name + '\n'
        'The native training defaults live in `experiments/node/classification.py`.')
    extra = packet_for(tmp_path, {name: 'def train():\n    loss.backward()\n'
        'def build_docs():\n    print("documentation")\n'
        'if __name__ == "__main__":\n    build_docs()\n'})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'classification.py']
    assert plan['command_source']['kind'] == 'source_inference'


def test_documentation_tool_does_not_replace_following_literal_training_settings(tmp_path):
    packet = guide_packet(tmp_path, 'Generate documentation:\npython docs/tools.py\n'
        'Then train:\npython experiments/node/classification.py --epochs 500 --seed 9')
    extra = packet_for(tmp_path, {'docs/tools.py': 'print("documentation")\n'})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'experiments/node/classification.py', '--epochs', '500', '--seed', '9']
    assert plan['command_source']['path'] == 'docs/experiment.md'


def test_tooling_does_not_hide_an_incomplete_true_training_invocation(tmp_path):
    packet = guide_packet(tmp_path, 'Run tests:\npython -m pytest\n'
        'Then train:\npython experiments/node/classification.py --epochs <author-value>')
    with pytest.raises(PlanEvidenceError):
        propose_author_execution_plan(None, packet, tmp_path)


def test_pinned_repository_module_named_pytest_keeps_its_training_invocation(tmp_path):
    packet = guide_packet(tmp_path, 'Then train:\npython -m pytest --epochs 500 --seed 9')
    extra = packet_for(tmp_path, {'pytest.py': TRAIN})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', '-m', 'pytest', '--epochs', '500', '--seed', '9']
    assert plan['steps'][0]['entrypoint']['source_path'] == 'pytest.py'


@pytest.mark.parametrize('directory', ['.', 'docs'])
@pytest.mark.parametrize('module,package', [('pytest', 'pytest/__init__.py'),
                                           ('sphinx.cmd.build', 'sphinx/__init__.py')])
def test_pinned_tool_package_without_main_still_blocks_unrelated_default_inference(tmp_path, directory, module, package):
    guide = 'The native training defaults live in `experiments/node/classification.py`.\n'
    if directory != '.':
        guide += 'Navigate into `docs`.\n'
    packet = guide_packet(tmp_path, guide + 'Run tests:\npython -m ' + module)
    path = package if directory == '.' else 'docs/' + package
    extra = packet_for(tmp_path, {path: TRAIN})
    packet['file_inventory'].update(extra['file_inventory'])
    with pytest.raises(PlanEvidenceError):
        propose_author_execution_plan(None, packet, tmp_path)


def test_local_documentation_command_after_cd_does_not_block_training_inference(tmp_path):
    packet = guide_packet(tmp_path, 'The native training defaults live in `experiments/node/classification.py`.\n'
        'Generate documentation:\ncd docs\npython tools.py')
    extra = packet_for(tmp_path, {'docs/tools.py': 'print("documentation")\n'})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'classification.py']
    assert plan['command_source']['kind'] == 'source_inference'


def test_tool_prose_does_not_hide_a_cli_activated_training_branch(tmp_path):
    source = TRAIN.replace('args = parser.parse_args()',
        "parser.add_argument('--train', action='store_true')\nargs = parser.parse_args()")
    source = source.replace("if __name__ == '__main__':\n    train(args)",
        "if __name__ == '__main__':\n    if args.train:\n        train(args)")
    packet = guide_packet(tmp_path, 'For documentation testing:\npython docs/tools.py --train --epochs 500 --seed 9')
    extra = packet_for(tmp_path, {'docs/tools.py': source})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'docs/tools.py', '--train', '--epochs', '500', '--seed', '9']


def test_tool_prose_does_not_hide_an_imported_training_route(tmp_path):
    packet = guide_packet(tmp_path, 'For documentation testing:\npython docs/tools.py')
    extra = packet_for(tmp_path, {'docs/tools.py': 'from engine import execute\nexecute()\n',
                                'docs/engine.py': 'def execute():\n    estimator.fit(records)\n'})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'docs/tools.py']


@pytest.mark.parametrize('source', [
    'class Documentation:\n    estimator.fit(records)\nprint("docs")\n',
    'def build_docs(result=estimator.fit(records)):\n    pass\nprint("docs")\n',
    '@train\ndef build_docs():\n    pass\nprint("docs")\n',
    'def build_docs(value: estimator.fit(records)):\n    pass\nprint("docs")\n',
    'def helper():\n    loss.backward()\nprint = helper\nprint()\n',
])
def test_tool_prose_keeps_opaque_definition_and_builtin_binding_side_effects(tmp_path, source):
    packet = guide_packet(tmp_path, 'Generate documentation:\npython docs/tools.py')
    extra = packet_for(tmp_path, {'docs/tools.py': source})
    packet['file_inventory'].update(extra['file_inventory'])
    plan = propose_author_execution_plan(None, packet, tmp_path)
    assert plan['steps'][0]['argv'] == ['python', 'docs/tools.py']


def test_truncated_tool_script_prefix_does_not_hide_an_unsupported_command(tmp_path):
    packet = guide_packet(tmp_path, 'Generate documentation:\npython docs/tools.py.bak\n'
        'The native training defaults live in `experiments/node/classification.py`.')
    extra = packet_for(tmp_path, {'docs/tools.py': 'print("documentation")\n'})
    packet['file_inventory'].update(extra['file_inventory'])
    with pytest.raises(PlanEvidenceError):
        propose_author_execution_plan(None, packet, tmp_path)
