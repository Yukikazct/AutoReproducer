"""The ordinary author study follows the final baseline and owns every trial process."""
from copy import deepcopy
from pathlib import Path
import time
from unittest.mock import Mock

import pytest

from src import author_resource_study, outcome_recovery, outcome_recovery_runtime
from src.author_resource_study import AuthorClassificationStudy
from src.discovered_repository_runtime import CAPTURE_DIR
from src.artifact_io import read_json, write_json
from src.repository_sources import spec_digest
from src.report_view_model import build_report_view_model
from src.result_conclusion import build_reproduction_conclusion
from test_author_claim_comparison_service import comparison_service


@pytest.mark.parametrize('flag', ['cancelled', 'timed_out'])
@pytest.mark.parametrize('runner_raises', [False, True])
def test_trial_cleanup_failure_precedes_cancellation_or_timeout(tmp_path, monkeypatch, flag, runner_raises):
    plan = {'steps': [{'id': 'train', 'argv': ['python', 'train.py']}], 'capture': {'device': 'cpu'}}
    contract = {'baseline_spec_sha256': spec_digest(plan), 'seeds': [2021], 'original_lr': 0.01,
                'observer_sha256': {}}
    raw_receipt = {'confirmed': False, 'processes_alive': [42], 'reason': 'trial cleanup is pending'}
    execution = {'final': {flag: True}, 'steps': [{'attempts': [{'cleanup_receipt': raw_receipt}]}]}
    service = Mock()
    if runner_raises:
        error = KeyboardInterrupt() if flag == 'cancelled' else TimeoutError()
        error.execution = execution
        service.runner.run.side_effect = error
    else:
        service.runner.run.return_value = execution

    def materialize(workspace, *args):
        (workspace / CAPTURE_DIR).mkdir()
        return {'steps': [{'env': {}}]}
    monkeypatch.setattr(author_resource_study, 'materialize_author_execution', materialize)
    trial = AuthorClassificationStudy(service, plan, tmp_path, {'files': {}}, {}, {}, tmp_path,
                                      contract, time.monotonic() + 120, None, None)
    with pytest.raises(RuntimeError) as raised:
        trial.train('baseline_2021')
    assert raised.value.process_cleanup_confirmed is False
    assert raised.value.execution is execution
    saved = read_json(tmp_path / 'trials/baseline_2021/trial.json')
    assert saved['status'] == 'cleanup_unconfirmed'
    assert saved['execution']['process_cleanup_confirmed'] is False
    assert saved['cleanup_receipt'] == raised.value.cleanup_receipt
    assert saved['cleanup_receipt']['processes_alive'] == [42]


def test_outcome_correction_reserves_one_study_against_the_final_baseline(tmp_path, monkeypatch):
    from src import discovered_repository_reproduction as repository
    _, service, request = comparison_service(tmp_path, monkeypatch)
    monkeypatch.setattr(outcome_recovery_runtime, 'export_repository', repository.export_repository)

    def correction(plan, packet, *args):
        packet['correction_fixture'] = True
        corrected = deepcopy(plan)
        corrected['evidence_sha256'] = spec_digest(packet)
        return {'status': 'proposed', 'reason': 'Exercise a separately frozen author correction',
                'plan': corrected, 'packet': packet}
    monkeypatch.setattr(outcome_recovery, 'prepare_outcome_recovery', correction)

    studied = []
    def observe_study(service, data, plan, packet, workspace, snapshot, env, emit):
        assert packet.get('correction_fixture') is True
        assert workspace == Path(data['active_attempt_dir']) / 'repo'
        assert plan == data['grounded_repository_plan'] and snapshot == data['repository']
        assert data['resource_assessment']['spec_sha256'] == spec_digest(plan)
        studied.append(data['spec_sha256'])
        data['optimization'] = {'status': 'tested_no_gain', 'reason': 'Completed fixture study',
                                'baseline_spec_sha256': data['spec_sha256']}
        write_json(Path(data['run_dir']) / 'optimization.json', data['optimization'])
        return data['optimization']
    monkeypatch.setattr(author_resource_study, 'explore_author_repository', observe_study)

    result = service.run({**request, 'resource_options': {'mode': 'explore', 'budget_seconds': 30}})
    assert result['state'] == 'COMPLETED', result['error']
    data = result['data']
    assert data['outcome_recovery']['attempts'][0]['status'] == 'completed'
    assert studied == [data['spec_sha256']]
    root = Path(data['run_dir'])
    assert read_json(root / 'experiment_spec.json')['sha256'] != studied[0]
    assert read_json(root / 'optimization.json') == data['optimization']


def test_cancelled_study_keeps_completed_baseline_report_and_score(tmp_path, monkeypatch):
    _, service, request = comparison_service(tmp_path, monkeypatch, stdout='Test Accuracy: 1.0')
    runtime = service.runner.run
    baseline = {}

    def run_with_final_receipt(*args, **kwargs):
        result = runtime(*args, **kwargs)
        if result.get('steps'):
            result['final'] = dict(result['steps'][-1], stage='full', elapsed_s=5)
        return result

    def cancel_study(service, data, *args):
        assert build_reproduction_conclusion(data)['status'] == 'reproduced'
        baseline['score'] = build_report_view_model(data)['reproducibility_analysis']['score']
        raise KeyboardInterrupt('cancel parameter study')

    monkeypatch.setattr(service.runner, 'run', run_with_final_receipt)
    monkeypatch.setattr(author_resource_study, 'explore_author_repository', cancel_study)
    events = []
    with pytest.raises(KeyboardInterrupt, match='cancel parameter study'):
        service.run({**request, 'resource_options': {'mode': 'explore'}}, on_event=events.append)
    checkpoint = next(event['result'] for event in events if event['type'] == 'result_checkpoint')
    root = Path(checkpoint['data']['run_dir'])
    saved = read_json(root / 'result.json')
    for result in (checkpoint, saved):
        data = result['data']
        assert result['state'] == 'ERROR' and data['interrupted'] is True
        assert data['optimization']['status'] == 'interrupted'
        assert data['optimization']['optimized'] is False
        conclusion = build_reproduction_conclusion(data)
        assert conclusion['status'] == 'reproduced'
        assert baseline['score']['coverage'] > 0
        assert data['report_view_model']['reproducibility_analysis']['score'] == baseline['score']
        assert conclusion['summary'] in data['report']
        assert data['optimization']['reason'] in data['report']
    assert (root / 'report.md').read_text('utf-8') == saved['data']['report']
    cancelled = deepcopy(saved['data'])
    cancelled['execution']['cancelled'] = True
    assert build_reproduction_conclusion(cancelled)['status'] == 'interrupted'
