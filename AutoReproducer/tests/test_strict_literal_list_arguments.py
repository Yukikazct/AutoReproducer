"""Strict experiment commands with list options stay bound to the frozen launch line."""
import hashlib
import shlex

import pytest

from src import discovered_repository_plan as planner


WISCONSIN = "python main.py --dataset='Wisconsin' --epochs=500 --agg='sum' --layers 4 5"
WEIGHTED = "python main.py --dataset='Wisconsin' --epochs=500 --agg='weighted_sum' --layers 3 4 5"


def freeze(tmp_path, command, declaration="nargs='+', type=int", launcher='run.sh'):
    source = (
        "import argparse\nparser = argparse.ArgumentParser()\n"
        "parser.add_argument('--dataset', default='Cora')\n"
        "parser.add_argument('--epochs', default=500, type=int)\n"
        "parser.add_argument('--agg', default='sum')\n"
        f"parser.add_argument('-l', '--layers', {declaration})\nargs = parser.parse_args()\n"
    )
    files = {}
    for name, content in [('main.py', source), (launcher, command)]:
        raw = content.encode()
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(raw)
        files[name] = {'text': content, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    return {'repository': {'files': files, 'revision': 'a' * 40}, 'file_inventory': files, 'pdf': {'pages': []}}


def compile_command(tmp_path, packet, argv, quotes, launcher='run.sh'):
    refs = [{'id': f'q{i}', 'source': 'repository', 'path': launcher, 'quote': quote}
            for i, quote in enumerate(quotes)]
    citations = planner._citations({'citations': refs}, packet, tmp_path)
    step, = planner._steps([{'id': 'train', 'kind': 'train', 'argv': argv, 'cwd': '.', 'timeout_s': 7200,
                            'citations': list(citations)}], citations, packet, tmp_path)
    return step, planner._effective_author_parameters(packet, step, tmp_path)


@pytest.mark.parametrize(('command', 'declaration', 'expected'), [
    (WISCONSIN, "nargs='+', type=int", [4, 5]),
    ("python main.py -l -1.5 -.25 --agg='sum'", "nargs=2, type=float", [-1.5, -.25]),
    ('python main.py --layers="one label"', "nargs=1", ['one label']),
    ('python main.py --layers "two words" last', "nargs='+'", ['two words', 'last']),
    ('python main.py --agg=sum', "nargs='+', type=int, default=['1', '2']", ['1', '2']),
])
def test_complete_cited_command_retains_original_atoms_and_parser_types(tmp_path, command, declaration, expected):
    packet = freeze(tmp_path, 'echo start\n  ' + command + '\n' + WEIGHTED + '\n', declaration)
    argv = shlex.split(command)
    step, parameters = compile_command(tmp_path, packet, argv, [command])
    assert step['argv'] == argv
    assert parameters['layers']['value'] == expected
    assert [type(value) for value in parameters['layers']['value']] == [type(value) for value in expected]
    assert parameters['layers']['source']['sha256'] == packet['file_inventory']['main.py']['sha256']


@pytest.mark.parametrize('argv', [
    shlex.split(WISCONSIN)[:-1],
    shlex.split(WISCONSIN)[:-3],
    shlex.split(WISCONSIN.replace('4 5', '5 4')),
    shlex.split(WISCONSIN.replace('4 5', '3 4 5')),
    shlex.split(WISCONSIN.replace('python ', 'python3 ')),
    [*shlex.split(WISCONSIN)[:-2], '4 5'],
])
def test_truncated_reordered_mixed_or_retokenized_command_rejected(tmp_path, argv):
    packet = freeze(tmp_path, WISCONSIN + '\n' + WEIGHTED)
    with pytest.raises(planner.PlanEvidenceError):
        compile_command(tmp_path, packet, argv, [WISCONSIN, WEIGHTED])


def test_citation_cannot_stitch_fragments_or_borrow_another_occurrence(tmp_path):
    source = 'echo first\n' + WISCONSIN + ' --agg=weighted_sum\n' + WISCONSIN
    packet = freeze(tmp_path, source)
    head, tail = WISCONSIN.split(' --layers')
    for refs in [['echo first\n' + WISCONSIN], [head, '--layers' + tail]]:
        with pytest.raises(planner.PlanEvidenceError):
            compile_command(tmp_path, packet, shlex.split(WISCONSIN), refs)


def test_citation_rechecks_frozen_bytes_and_working_directory(tmp_path):
    launcher = 'sibling/run.sh'
    packet = freeze(tmp_path, WISCONSIN, launcher=launcher)
    with pytest.raises(planner.PlanEvidenceError):
        compile_command(tmp_path, packet, shlex.split(WISCONSIN), [WISCONSIN], launcher)
    (tmp_path / launcher).write_bytes(WEIGHTED.encode())
    with pytest.raises(planner.PlanEvidenceError, match='changed after snapshot'):
        compile_command(tmp_path, packet, shlex.split(WISCONSIN), [WISCONSIN], launcher)


@pytest.mark.parametrize(('options', 'declaration'), [
    ('--layers', "nargs='+'"),
    ('--layers 4', 'nargs=2'),
    ('--layers 4 5 6', 'nargs=2'),
    ('--layers=4 5', "nargs='+', type=int"),
    ('--layers=4', 'nargs=2'),
    ('--layers 4 wrong', "nargs='+', type=int"),
    ('--layers 4 nan', "nargs='+', type=float"),
    ('--layers 4 5', "nargs='+', type=int, choices=[4]"),
    ('--layers 4 5', "nargs='+', action='append'"),
    ('--layers 4 5', "nargs=count, type=int"),
    ('--layers 4 5', "nargs='+', type=custom"),
])
def test_frozen_command_still_has_to_match_the_original_parser(tmp_path, options, declaration):
    command = 'python main.py ' + options
    packet = freeze(tmp_path, command, declaration)
    with pytest.raises(planner.PlanEvidenceError):
        compile_command(tmp_path, packet, shlex.split(command), [command])
