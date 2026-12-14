"""SGC receipt pairing and comparison tests without a model runtime or network."""
import hashlib

import pytest

from src.agents.report_generator import ReportGeneratorAgent
from src.method_adapters import digest, write_json
from src.report_view_model import ReportViewModel
from src.repository_reproduction import spec_digest
from src.sgc_adapter import SGCAdapter, _summaries
from src.sgc_profile import REPOSITORY, REVISION, sgc_profile


@pytest.fixture
def receipts():
    """Construct distinct checkpoint fingerprints and fixed per-dataset test labels."""
    profile = sgc_profile()
    training, evaluation = (dict(spec_sha256=spec_digest(profile), trials=[], controls=[]) for _ in range(2))
    hashes = {}
    for prefix, epochs, correct in [('cora', 100, 809), ('citeseer', 150, 720),
                                    ('pubmed', 100, 786), ('citeseer_100', 100, 690)]:
        dataset = prefix.split('_')[0]
        group = 'trials' if prefix == dataset else 'controls'
        for seed in range(42, 52):
            name = f'artifacts/{prefix}_{seed}.npz'
            hashes[name] = hashlib.sha256(name.encode()).hexdigest()
            count = correct + (4 if dataset == 'cora' and seed % 2 else 0)
            row = dict(dataset=dataset, seed=seed, correct=count, total=1000, accuracy=count / 1000,
                       checkpoint_sha256=hashes[name], labels_sha256=hashlib.sha256(dataset.encode()).hexdigest(),
                       predictions_sha256=hashlib.sha256(f'{dataset}-{count}'.encode()).hexdigest())
            argv = ['python', 'citation.py', '--dataset', dataset, '--tuned', '--no-cuda', '--seed', str(seed)]
            if epochs == 150:
                argv.extend(['--epochs', '150'])
            evaluation[group].append(row)
            training[group].append(dict(row, updates=epochs, argv=argv, device='cpu', feature_dtype='torch.float32',
                                        normalization='AugNormAdj', degree=2,
                                        weight_decay=profile['parameters']['weight_decay'][dataset]))
    return profile, training, evaluation, hashes


def _run(tmp_path, receipts):
    profile, training, evaluation, hashes = receipts
    adapter = SGCAdapter()
    spec = spec_digest(profile)
    manifest = adapter.materialize(tmp_path, profile, spec)
    (tmp_path / 'citation.py').write_text('# fixture', encoding='utf-8')
    snapshot = dict(url=REPOSITORY, resolved_sha=REVISION, files={'citation.py': digest(tmp_path / 'citation.py')})
    (tmp_path / 'artifacts').mkdir()
    for name in hashes:
        (tmp_path / name).write_bytes(name.encode())
    write_json(tmp_path / 'artifacts/training.json', training)
    write_json(tmp_path / 'artifacts/evaluation.json', evaluation)
    steps = adapter.steps(profile)
    for step in steps:
        groups = []
        for pattern in step['artifacts']:
            files = [{'path': file.relative_to(tmp_path).as_posix(), 'sha256': digest(file)}
                     for file in tmp_path.glob(pattern)]
            groups.append({'path': pattern, 'files': files})
        step.update(success=True, executed=True, exit_code=0, artifacts=groups)
    execution = dict(mode='repository', success=True, executed=True, steps=steps,
                     final={'success': True, 'exit_code': 0})
    return profile, execution, tmp_path, snapshot, manifest, spec


def test_one_comparison_per_dataset_and_separate_control(tmp_path, receipts):
    run = _run(tmp_path, receipts)
    profile, execution = run[:2]
    validation = SGCAdapter().validate_results(*run)
    assert validation['is_reproduced'] is True
    assert execution['protocol_verification']['optimizer_steps'] == 4500
    assert [row['actual'] for row in validation['comparisons']] == [81.1, 72.0, 78.6]
    assert validation['comparisons'][0]['sample_std'] == pytest.approx((.4 / 9) ** .5)
    assert [(row['dataset'], row['actual'], row['epochs']) for row in validation['controls']] == [
        ('Citeseer', 69.0, 100)]
    data = dict(experiment_spec=profile, paper_info=profile['paper'], execution=execution, validation=validation)
    metrics = ReportViewModel.from_data(data).metrics
    assert [row['metric'] for row in metrics] == ['Cora accuracy', 'Citeseer accuracy', 'Pubmed accuracy']
    assert all(row['actual_runs'] == row['reference_runs'] == 10 for row in metrics)
    assert [row['difference'] for row in metrics] == [0.1, 0.1, -0.3]
    report = ReportGeneratorAgent.build_report(data, report_path=tmp_path / 'report.md')
    # The separate evidence table cites the evaluator once per metric.
    comparison_table = report.split('## 指标与参考比较', 1)[1].split('###', 1)[0]
    for row in metrics:
        assert comparison_table.count(f"| {row['metric']} |") == 1
    assert report.count('| Citeseer（对照） | 100 |') == 1
    assert report.count('| Citeseer | 150 |') == 1


@pytest.mark.parametrize('field,value', [('updates', 99), ('accuracy', 0.0), ('device', 'cuda'),
                                         ('feature_dtype', 'torch.float16'), ('seed', 45)])
def test_edited_history_cannot_score_repetitions(tmp_path, receipts, field, value):
    from src.reproducibility_analysis import _strict_rows
    run = _run(tmp_path, receipts)
    validation = SGCAdapter().validate_results(*run)
    data = dict(experiment_spec=run[0], execution=run[1], spec_sha256=run[-1])
    row = _strict_rows(data, validation)[0]
    assert row['repetitions']['count'] == 10
    assert row['actual']['setting_evidence']['seed']['value'] == '42–51'
    run[1]['protocol_verification']['training']['trials'][0][field] = value
    assert _strict_rows(data, validation)[0]['status'] == 'reference_only'


@pytest.mark.parametrize('file', ['citation.py', 'sgc_verify.py', 'experiment.json',
                                  'artifacts/cora_42.npz', 'artifacts/evaluation.json'])
def test_changed_inputs_or_outputs_rejected(tmp_path, receipts, file):
    run = _run(tmp_path, receipts)
    (tmp_path / file).write_bytes(b'altered')
    with pytest.raises(ValueError, match='SGC'):
        SGCAdapter().validate_results(*run)


@pytest.mark.parametrize('field', ['labels_sha256', 'predictions_sha256', 'checkpoint_sha256'])
def test_matching_accuracies_do_not_replace_exact_pairing(receipts, field):
    receipts[2]['trials'][3][field] = '0' * 64
    with pytest.raises(ValueError):
        _summaries(*receipts)


@pytest.mark.parametrize('field,value', [('updates', 100), ('weight_decay', 0), ('argv', ['python', 'citation.py'])])
def test_citeseer_main_trials_must_follow_author_configuration(receipts, field, value):
    receipts[1]['trials'][10][field] = value
    with pytest.raises(ValueError):
        _summaries(*receipts)


def test_evaluation_from_another_spec_rejected_even_with_matching_artifact_hashes(tmp_path, receipts):
    receipts[2]['spec_sha256'] = '0' * 64
    run = _run(tmp_path, receipts)
    with pytest.raises(ValueError, match='SGC'):
        SGCAdapter().validate_results(*run)


def test_artifact_must_come_from_the_correct_step(tmp_path, receipts):
    run = _run(tmp_path, receipts)
    train, evaluate = run[1]['steps']
    first, second = train['artifacts'][0], evaluate['artifacts'][0]
    first['files'], second['files'] = second['files'], first['files']
    with pytest.raises(ValueError, match='SGC'):
        SGCAdapter().validate_results(*run)


@pytest.mark.parametrize('receipt,group', [(1, 'trials'), (2, 'controls')])
def test_missing_trials_rejected(receipts, receipt, group):
    receipts[receipt][group].pop()
    with pytest.raises(ValueError):
        _summaries(*receipts)


def test_swapped_runs_with_identical_counts_rejected(receipts):
    rows = receipts[2]['trials']
    rows[10], rows[11] = rows[11], rows[10]
    with pytest.raises(ValueError):
        _summaries(*receipts)


def test_missing_checkpoint_rejected(receipts):
    del receipts[3]['artifacts/pubmed_42.npz']
    with pytest.raises(ValueError):
        _summaries(*receipts)


def test_checkpoint_reused_for_control_rejected_even_if_both_receipts_agree(receipts):
    _, training, evaluation, hashes = receipts
    reused = hashes['artifacts/citeseer_42.npz']
    hashes['artifacts/citeseer_100_42.npz'] = reused
    for report in (training, evaluation):
        report['controls'][0]['checkpoint_sha256'] = reused
    with pytest.raises(ValueError):
        _summaries(*receipts)


@pytest.mark.parametrize('fields', [
    dict(correct=809.0), dict(correct=1001, accuracy=1.001), dict(correct=0, accuracy=False),
    dict(total=999), dict(total=1000.0), dict(seed=42.0), dict(accuracy=float('inf')), dict(accuracy=0.805),
    dict(labels_sha256='e' * 64),
])
def test_identical_invalid_receipts_rejected(receipts, fields):
    for report in receipts[1:3]:
        report['trials'][0].update(fields)
    with pytest.raises(ValueError):
        _summaries(*receipts)


@pytest.mark.parametrize('correct', [769, 851])
def test_complete_run_outside_relative_tolerance_does_not_pass(tmp_path, receipts, correct):
    for report in receipts[1:3]:
        for row in report['trials'][:10]:
            row.update(correct=correct, accuracy=correct / 1000)
    validation = SGCAdapter().validate_results(*_run(tmp_path, receipts))
    assert validation['status'] == 'reference_not_met'
    assert validation['is_reproduced'] is False
    assert validation['independent_metrics_pass'] is True
    assert [row['pass'] for row in validation['comparisons']] == [False, True, True]
