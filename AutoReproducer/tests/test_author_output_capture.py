import builtins
import hashlib
from pathlib import Path

import pytest

from src.experiments.author_output_capture import AppendOutputCapture
from src.author_output_metrics import read_output_metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe(tmp_path, monkeypatch, script, *, initial=b'test_acc\n0.99\n', tracked=True, inputs=()):
    source = tmp_path / 'train.py'
    source.write_text(script, encoding='utf-8')
    log = tmp_path / 'log.txt'
    if initial is not None:
        log.write_bytes(initial)
    sources = {'train.py': digest(source)}
    if tracked and log.exists():
        sources['log.txt'] = digest(log)
    monkeypatch.chdir(tmp_path)
    capture = AppendOutputCapture(tmp_path, tmp_path / '_autorepro_capture', sources, 'train', inputs)
    original_open = builtins.open
    try:
        capture.install()
        exec(compile(script, str(source), 'exec'), {'__name__': '__main__'})
        outputs = capture.finish()
    finally:
        capture.close()
    assert builtins.open is original_open
    return outputs, sources, log


def test_new_csv_metrics_are_captured_without_reading_historical_example(tmp_path, monkeypatch):
    original = b'tau,lr,test_acc\n2,0.01,0.99\n'
    outputs, sources, log = observe(tmp_path, monkeypatch,
        "with open('log.txt', encoding='utf-8', mode='a+') as out:\n"
        "    print('tau,lr,data,test_acc', file=out)\n"
        "    print('2,0.01,cora,0.81', file=out)\n", initial=original)
    assert log.read_bytes() == original
    assert len(outputs) == 1 and outputs[0]['redirected'] is True
    rows, errors = read_output_metrics([{'step': {'id': 'train'}, 'natural_return': True,
                                       'output_files': outputs}], tmp_path, sources)
    assert errors == [] and len(rows) == 1
    assert rows[0]['value'] == .81 and rows[0]['name'] == 'accuracy'
    assert rows[0]['split'] == 'test'
    assert rows[0]['source_quote'] == 'tau,lr,data,test_acc\n2,0.01,cora,0.81'
    assert ':file:log.txt@bytes' in rows[0]['source']


def test_deep_workspace_keeps_long_capture_paths_and_original_prefix(tmp_path, monkeypatch):
    # Ordinary Windows source paths still fit, but per-attempt output paths
    # exceed MAX_PATH. Capture and the subsequent reader must both support it.
    root = tmp_path / ('nested_' + 'x' * max(1, 190 - len(str(tmp_path))))
    root.mkdir()
    outputs, sources, log = observe(root, monkeypatch,
        "with open('log.txt', 'a', encoding='utf-8') as out:\n    print('Test Accuracy: 0.81', file=out)\n")
    assert log.read_bytes() == b'test_acc\n0.99\n'
    assert len(outputs) == 1
    assert len(str(root / outputs[0]['captured_path'])) > 260
    rows, errors = read_output_metrics([{'step': {'id': 'train'}, 'natural_return': True,
                                        'output_files': outputs}], root, sources)
    assert not errors and len(rows) == 1 and rows[0]['value'] == .81


def test_untracked_outputs_keep_their_original_path_and_file_exists_behavior(tmp_path, monkeypatch):
    outputs, sources, log = observe(tmp_path, monkeypatch,
        "import os\nwith open('log.txt', 'a') as out:\n    print('Test Accuracy: 0.82', file=out)\n"
        "assert os.path.exists('log.txt')\n", initial=None, tracked=False)
    assert log.read_text().strip() == 'Test Accuracy: 0.82'
    rows, errors = read_output_metrics([{'step': {'id': 'train'}, 'natural_return': True,
                                       'output_files': outputs}], tmp_path, sources)
    assert not errors and rows[0]['value'] == .82
    assert outputs[0]['redirected'] is False


def test_input_files_are_never_redirected_or_reported_as_metrics(tmp_path, monkeypatch):
    outputs, _, log = observe(tmp_path, monkeypatch,
        "with open('log.txt', 'a') as out:\n    print('Test Accuracy: 0.81', file=out)\n",
        inputs=['log.txt'])
    assert outputs == [] and '.81' in log.read_text()


def test_non_author_writes_do_not_create_captures(tmp_path):
    capture = AppendOutputCapture(tmp_path, tmp_path / '_autorepro_capture', {}, 'train')
    try:
        capture.install()
        with open(tmp_path / 'log.txt', 'a') as out:
            out.write('Test Accuracy: 0.91')
        assert capture.finish() == []
    finally:
        capture.close()


def test_truncated_or_rewritten_prefix_is_not_accepted(tmp_path, monkeypatch):
    outputs, _, log = observe(tmp_path, monkeypatch,
        "with open('log.txt', 'a+') as out:\n    out.truncate(0)\n    out.write('Test Accuracy: 0.81')\n")
    assert outputs == [] and log.read_bytes() == b'test_acc\n0.99\n'


def test_separate_attempts_cannot_mix_failed_and_successful_log_suffixes(tmp_path, monkeypatch):
    code = "with open('log.txt', 'a') as out:\n    print('Test Accuracy: 0.81', file=out)\n"
    first, _, _ = observe(tmp_path, monkeypatch, code)
    second, _, _ = observe(tmp_path, monkeypatch, code)
    assert first[0]['captured_path'] != second[0]['captured_path']
    for output in (first[0], second[0]):
        assert (tmp_path / output['captured_path']).read_text().count('Test Accuracy: 0.81') == 1


@pytest.mark.parametrize('mutate', [
    lambda row: row.update(step_id='other'),
    lambda row: row.update(captured_sha256='0' * 64),
    lambda row: row.update(original_bytes=-1),
    lambda row: row.update(source_sha256='0' * 64),
    lambda row: row.update(captured_path='../outside.txt'),
    lambda row: row.update(captured_path='_autorepro_capture/output_logs/other/log.txt'),
])
def test_changed_or_unbound_output_cannot_supply_metrics(tmp_path, monkeypatch, mutate):
    outputs, sources, _ = observe(tmp_path, monkeypatch,
        "with open('log.txt', 'a') as out:\n    print('Test Accuracy: 0.81', file=out)\n")
    mutate(outputs[0])
    rows, errors = read_output_metrics([{'step': {'id': 'train'}, 'natural_return': True,
                                       'output_files': outputs}], tmp_path, sources)
    assert rows == [] and errors


def test_failed_run_and_changed_bytes_cannot_supply_metrics(tmp_path, monkeypatch):
    outputs, sources, _ = observe(tmp_path, monkeypatch,
        "with open('log.txt', 'a') as out:\n    print('Test Accuracy: 0.81', file=out)\n")
    receipt = {'step': {'id': 'train'}, 'natural_return': False, 'output_files': outputs}
    assert read_output_metrics([receipt], tmp_path, sources)[0] == []
    receipt['natural_return'] = True
    (tmp_path / outputs[0]['captured_path']).write_text('Test Accuracy: 0.99')
    rows, errors = read_output_metrics([receipt], tmp_path, sources)
    assert rows == [] and errors


def test_stream_metrics_survive_a_malformed_optional_file_receipt(tmp_path):
    from src.author_claim_comparison import collect_author_metrics
    execution = {'success': True, 'steps': [{'id': 'train', 'success': True, 'exit_code': 0,
                  'stdout': 'Test Accuracy: 0.81'}], 'author_output_receipts': [None, {'step': {}, 'output_files': [None]}]}
    rows, errors = collect_author_metrics(execution, workspace=tmp_path, sources={})
    assert rows[0]['value'] == .81 and errors


def test_output_metrics_join_the_production_metric_collection(tmp_path, monkeypatch):
    from src.author_claim_comparison import collect_author_metrics
    outputs, sources, _ = observe(tmp_path, monkeypatch,
        "with open('log.txt', 'a') as out:\n    print('Test Accuracy: 0.81', file=out)\n")
    execution = {'success': True, 'steps': [{'id': 'train', 'success': True, 'exit_code': 0, 'stdout': ''}],
        'author_output_receipts': [{'step': {'id': 'train'}, 'natural_return': True, 'output_files': outputs}]}
    rows, errors = collect_author_metrics(execution, workspace=tmp_path, sources=sources)
    assert not errors and len(rows) == 1 and rows[0]['value'] == .81
    assert rows[0]['id'] == 'train:file:0'


def observe_json(tmp_path, monkeypatch, script, *, inputs=(), terminal=True):
    original = b'{"accuracy": 0.99}'
    example = tmp_path / 'scores.json'
    example.write_bytes(original)
    source = tmp_path / 'train.py'
    source.write_text(script, encoding='utf-8')
    sources = {p.name: digest(p) for p in (example, source)}
    monkeypatch.chdir(tmp_path)
    capture = AppendOutputCapture(tmp_path, tmp_path / '_autorepro_capture', sources, 'train', inputs,
                                  terminal_json=terminal)
    try:
        capture.install()
        exec(compile(script, str(source), 'exec'), {'__name__': '__main__'})
        outputs = capture.finish()
    finally:
        capture.close()
    return outputs, sources, example


JSON_WRITER = (
    "import json, os\n"
    "output_dir = '.'\n"
    "with open(os.path.join(output_dir, 'scores.json'), 'w', encoding='utf-8') as stream:\n"
    "    json.dump({'rows': [{'accuracy': .81}]}, stream)\n"
)


def test_tracked_json_dump_preserves_original_and_exposes_only_verified_new_artifact(tmp_path, monkeypatch):
    code = JSON_WRITER + (
        "from pathlib import Path\n"
        "assert json.loads(Path('scores.json').read_bytes())['rows'][0]['accuracy'] == .81\n"
        "with open('scores.json') as reader: assert json.load(reader)['rows'][0]['accuracy'] == .81\n"
    )
    outputs, sources, original = observe_json(tmp_path, monkeypatch, code)
    assert digest(original) == sources[original.name]
    assert len(outputs) == 1
    evidence = outputs[0]
    assert evidence['kind'] == 'json_replacement'
    assert evidence['original_sha256'] == digest(original)
    assert evidence['source_sha256'] == sources['train.py']
    assert evidence['source_line'] == 3 and evidence['redirected'] is True
    mirror = tmp_path / evidence['captured_path']
    assert digest(mirror) == evidence['captured_sha256'] != digest(original)
    receipt = {'step': {'id': 'train'}, 'natural_return': True, 'output_files': outputs}
    assert read_output_metrics([receipt], tmp_path, sources) == ([], [])
    mirror.write_text('{"accuracy": 1}', encoding='utf-8')
    rows, errors = read_output_metrics([receipt], tmp_path, sources)
    assert not rows and errors


@pytest.mark.parametrize('prefix,inputs,terminal', [
    ("from pathlib import Path\nold = Path('scores.json').read_bytes()\n", (), True),
    ("with open('scores.json') as stream: old = stream.read()\n", (), True),
    ("import os\nfd = os.open('scores.json', os.O_RDONLY)\nos.close(fd)\n", (), True),
    ('', ('scores.json',), True),
    ('', (), False),
])
def test_declared_or_read_json_inputs_and_multi_step_rewrites_reach_frozen_check(
        tmp_path, monkeypatch, prefix, inputs, terminal):
    from src.discovered_repository_reproduction import verify_snapshot
    outputs, sources, example = observe_json(tmp_path, monkeypatch, prefix + JSON_WRITER,
                                             inputs=inputs, terminal=terminal)
    assert not outputs and digest(example) != sources[example.name]
    with pytest.raises(ValueError, match='scores.json'):
        verify_snapshot(tmp_path, {'files': sources}, {})


@pytest.mark.parametrize('script', [
    "with open('scores.json', 'w') as stream:\n    stream.write('{}')\n",
    JSON_WRITER.replace("os.path.join(output_dir, 'scores.json')", "'scores.json'"),
    JSON_WRITER.replace("output_dir", "config_dir"),
])
def test_arbitrary_json_edit_is_not_accepted_as_an_output_dump(tmp_path, monkeypatch, script):
    outputs, sources, example = observe_json(tmp_path, monkeypatch, script)
    assert not outputs and digest(example) != sources[example.name]
