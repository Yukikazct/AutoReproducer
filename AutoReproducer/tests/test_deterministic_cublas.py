from copy import deepcopy
import hashlib
from unittest.mock import Mock

import pytest

from src.author_runtime_dependencies import run_with_dependency_repair
from src.author_self_repair import cublas_workspace_repair
from src.discovered_repository_plan import build_evidence_packet, validate_plan
from src.discovered_repository_runtime import materialize_capture
from src.method_adapters import read_json
from test_discovered_repository_series import series_fixture


KEY = 'CUBLAS_WORKSPACE_CONFIG'
ERROR = ('RuntimeError: Deterministic behavior was enabled with either `torch.use_deterministic_algorithms(True)` '
         'or `at::Context::setDeterministicAlgorithms(true)`, but this operation is not deterministic because it '
         'uses CuBLAS and you have CUDA >= 10.2. To enable deterministic behavior in this case, you must set an '
         'environment variable before running your PyTorch application: CUBLAS_WORKSPACE_CONFIG=:4096:8 or '
         'CUBLAS_WORKSPACE_CONFIG=:16:8.')


@pytest.fixture
def failed(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    source = tmp_path / 'train.py'
    source.write_text('loss.backward()\n', encoding='utf-8')
    original = {'id': 'train', 'kind': 'train', 'argv': ['python', 'train.py', '--runs', '10'],
                'entrypoint': {'kind': 'script', 'source_path': 'train.py'}}
    plan = {'steps': [original], 'capture': {'device': 'cuda'}, 'requirements': {}}
    selected = {'steps': [{'id': 'train', 'argv': ['python', 'observer.py'], 'env': {'OMP_NUM_THREADS': '2'}},
                          {'id': 'independent_evaluation', 'env': {'CUDA_VISIBLE_DEVICES': ''}}]}
    packet = {'file_inventory': {'train.py': {'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}}}
    record = {'kind': 'train', 'id': 'train', 'executed': True, 'exit_code': 1,
              'stderr': f'Traceback (most recent call last):\n  File "{source}", line 1, in train\n    loss.backward()\n{ERROR}\n'}
    return {'final': record, 'run_dir': 'first', 'success': False}, plan, selected, packet


@pytest.mark.parametrize('as_plan', [True, False])
def test_repair_only_failed_cuda_author_child_and_retain_frozen_inputs(tmp_path, failed, as_plan):
    error, plan, selected, packet = failed
    if not as_plan:
        selected = selected['steps']
    original = deepcopy(selected)
    runner = Mock()
    runner.run.side_effect = [error, {'success': True, 'run_dir': 'second', 'executed': True,
                                      'final': {'id': 'train', 'kind': 'train', 'executed': True, 'exit_code': 0}}]
    verify, analysis = Mock(), Mock(side_effect=AssertionError('unexpected model analysis'))
    data = {}
    result = run_with_dependency_repair(runner, tmp_path, selected, {}, plan, packet, tmp_path, data,
                                       lambda event: None, verify, analyze_failure=analysis)
    assert result['success'] and verify.call_count == 2 and selected == original
    first, second = [call.args[1] for call in runner.run.call_args_list]
    assert first == original
    expected = deepcopy(original)
    (expected['steps'] if as_plan else expected)[0]['env'][KEY] = ':4096:8'
    assert second == expected
    repairs = read_json(tmp_path / 'cublas_workspace_repairs.json')
    assert repairs == result['cublas_workspace_repairs']
    assert repairs[0]['failed_execution_dir'] == 'first'
    assert repairs[0]['source_sha256'] == packet['file_inventory']['train.py']['sha256']
    assert data['self_repair']['attempts'][0]['verification_execution_dir'] == 'second'
    assert data['self_repair']['status'] == 'resolved'
    analysis.assert_not_called()


@pytest.mark.parametrize('condition', ['cpu', 'host', 'step', 'author', 'other_error', 'no_traceback',
                                       'unrelated_frame', 'source_changed', 'not_executed', 'independent_eval'])
def test_decline_unproven_or_explicitly_configured_workspace(tmp_path, monkeypatch, failed, condition):
    result, plan, selected, packet = failed
    final = result['final']
    if condition == 'cpu':
        plan['capture']['device'] = 'cpu'
    elif condition == 'host':
        monkeypatch.setenv(KEY, ':16:8')
    elif condition == 'step':
        selected['steps'][0]['env'][KEY] = ''
    elif condition == 'author':
        plan['author_environment'] = {KEY: {'value': ':16:8'}}
    elif condition == 'other_error':
        final['stderr'] += '\nTraceback (most recent call last):\nValueError: unrelated\n'
    elif condition == 'no_traceback':
        final['stderr'] = ERROR
    elif condition == 'unrelated_frame':
        final['stderr'] = final['stderr'].replace('train.py', 'other.py')
    elif condition == 'source_changed':
        (tmp_path / 'train.py').write_bytes(b'changed')
    elif condition == 'not_executed':
        final['executed'] = False
    else:
        final['id'] = 'independent_evaluation'
    assert cublas_workspace_repair(result, tmp_path, plan, selected, packet) is None


def test_strict_cuda_plan_preserves_author_declared_workspace(tmp_path):
    fixture = series_fixture(tmp_path, device='cuda')
    workspace, snapshot = fixture['workspace'], fixture['snapshot']
    readme = workspace / 'README.md'
    readme.write_text(readme.read_text('utf-8') + '\nexport CUBLAS_WORKSPACE_CONFIG=:16:8\n', encoding='utf-8')
    snapshot['files']['README.md'] = hashlib.sha256(readme.read_bytes()).hexdigest()
    packet = build_evidence_packet(fixture['pdf'], workspace, snapshot)
    plan = validate_plan(fixture['proposal'], packet, workspace)
    assert plan['author_environment'][KEY]['source_sha256'] == snapshot['files']['README.md']
    materialized = materialize_capture(workspace, plan, 'a' * 64, snapshot=snapshot)
    train, evaluate = materialized['steps']
    assert train['env'][KEY] == ':16:8' and KEY not in evaluate['env']
