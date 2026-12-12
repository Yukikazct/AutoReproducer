"""A claim about restored labels must track the actual tensor used for selection."""
from copy import deepcopy
import hashlib
import json

import pytest

from discovered_fixtures import fixture_protocol, make_experiment
from src import discovered_repository_plan as planner
from src.agents.experiment_protocol import ExperimentProtocolAgent, validate_experiment_protocol
from src.protocol_validation_labels import validation_label_conflict


ENTRY = '''from epochs import fit as optimise
pseudo = load_predictions()
optimise(model, optimizer, records, replacement=pseudo)
'''
SOURCE = '''def fit(net, opt, graph, replacement):
    for trial in range(2):
        best = float("inf")
        original = graph.y[graph.val_mask].clone()
        for step in range(20):
            graph.y[graph.val_mask] = replacement
            update(net, opt, graph)
            graph[graph.val_mask] = original
            scores = evaluate(net, graph)
            scores["step"] = step
            if scores["val_loss"] < best:
                best = scores["val_loss"]
                selected = scores["test_acc"]
    return selected

def update(net, opt, batch):
    error = F.cross_entropy(net(batch.x), batch.y[batch.train_mask])
    error.backward()
    opt.step()

def evaluate(net, sample):
    predictions = net(sample.x)
    metrics = {}
    for part in ["train", "val", "test"]:
        rows = sample[f"{part}_mask"]
        loss = F.cross_entropy(predictions[rows], sample.y[rows]).item()
        metrics[f"{part}_loss"] = loss
        metrics[f"{part}_acc"] = predictions[rows].argmax(1).eq(sample.y[rows]).float().mean()
    return metrics
'''
DESCRIPTION = 'Train on validation pseudo-labels, then restore the true validation labels before evaluation.'
CRITERION = 'Lowest validation loss on the true validation labels, after restoring true val labels.'


def conflict(source=SOURCE, entry=ENTRY, description=DESCRIPTION, criterion=CRITERION, **dataset):
    files = {'nested/train.py': {'text': entry}, 'nested/epochs.py': {'text': source}}
    refs = {k: {'source': 'repository', 'path': k, 'quote': v['text']} for k, v in files.items()}
    protocol = {'dataset': {'split': 'public', 'preprocessing': 'normalize', 'citations': ['nested/train.py'], **dataset},
                'model_selection': {'criterion': criterion, 'policy': 'best_validation', 'evaluation_weights': 'selected',
                                    'citations': ['nested/epochs.py']},
                'training': {'description': description, 'citations': ['nested/epochs.py']},
                'implementation': {'citations': ['nested/train.py']}}
    return validation_label_conflict(protocol, files, 'nested/train.py', refs)


@pytest.mark.parametrize('field', ['split', 'preprocessing'])
@pytest.mark.parametrize('text', [
    'Fixed split; validation labels overwritten by pseudo_label_list/labels.pt during training, restored to true labels for evaluation.',
    'Validation labels replaced by the bundled pseudo-label list during training, restored to true labels for evaluation',
    'Use pseudo-labels for training; revert to the original labels at validation.',
    '训练时替换验证集标签，评估时恢复为真实标签。',
])
def test_dataset_clause_alone_cannot_claim_restoration(field, text):
    result = conflict(description='Train on pseudo-labels.', criterion='Minimum validation loss.', **{field: text})
    assert f'Correct dataset.{field} against' in result
    assert 'never written back to graph.y[graph.val_mask]' in result


@pytest.mark.parametrize('text', [
    'Validation labels overwritten during training, never restored to true labels for evaluation.',
    'Uses pseudo-labels during training and validation. Restores the selected model weights.',
    'Validation labels are overwritten by pseudo-labels from teacher.pt during training.',
    '使用伪标签，评估前未恢复为真实标签。',
])
def test_dataset_clause_without_an_affirmative_restoration_claim_stays_valid(text):
    assert conflict(description='Train normally.', criterion='Minimum validation loss.', split=text) is None


@pytest.mark.parametrize('description,criterion,field', [
    (DESCRIPTION, 'Lowest validation loss.', 'training.description'),
    ('Use replacement labels.', CRITERION, 'model_selection.criterion'),
    ('Validation labels are restored for evaluation.', 'Lowest val loss.', 'training.description'),
    ('Use pseudo-labels.', 'The best epoch uses true validation labels.', 'model_selection.criterion'),
    ('每轮训练后恢复真实验证集标签。', '最低验证损失。', 'training.description'),
    ('训练时使用伪标签。', '基于真实验证标签选择模型。', 'model_selection.criterion'),
])
def test_diagnostic_names_only_the_contradicted_protocol_field(description, criterion, field):
    message = conflict(description=description, criterion=criterion)
    assert field in message and 'nested/epochs.py' in message
    assert ('training.description' in message) != ('model_selection.criterion' in message)
    assert 'graph.y[graph.val_mask] = replacement' in message and 'graph[graph.val_mask] = original' in message


@pytest.mark.parametrize('description,criterion', [
    ('Train on training and validation masks (val labels replaced by pseudo-labels).',
     'Best validation loss over epochs, recording validation and test accuracy at that epoch.'),
    ('The saved validation labels are not restored.', 'Loss uses replacement labels.'),
    ('Tries to restore true validation labels by writing to a different target.', 'Lowest validation loss.'),
    ('Validation labels stay replaced.', 'Evaluation proceeds without restoring true val labels.'),
    ('Restore the best validation checkpoint.', 'Validation loss on pseudo-labels.'),
    ('The original labels are saved.', 'The model never uses true validation labels to select weights.'),
    ('未恢复真实验证集标签。', '并非基于真实验证标签。'),
])
def test_no_claim_of_restoration_or_true_label_selection_does_not_block(description, criterion):
    assert conflict(description=description, criterion=criterion) is None


@pytest.mark.parametrize('old,new', [
    ('graph[graph.val_mask] = original', 'graph.y[graph.val_mask] = original'),
    ('scores = evaluate', 'graph.y[graph.val_mask] = original\n            scores = evaluate'),
    ('scores = evaluate', 'if should_restore:\n                graph.y[graph.val_mask] = original\n            scores = evaluate'),
    ('scores = evaluate', 'restore_labels(graph)\n            scores = evaluate'),
    ('predictions = net', 'sample.y[sample.val_mask] = truth\n    predictions = net'),
    ('predictions = net', 'restore(sample)\n    predictions = net'),
    ('error.backward()', 'batch.y[batch.val_mask] = truth\n    error.backward()'),
    ('graph[graph.val_mask] = original', 'graph[graph.test_mask] = original'),
    ('graph[graph.val_mask] = original', 'other[graph.val_mask] = original'),
    ('scores = evaluate(net, graph)', 'scores = evaluate(net, another_graph)'),
    ('sample.y[rows]', 'heldout.y[rows]'),
    ('"val_loss"', '"train_loss"'),
    ('for trial in range(2):', 'replacement = get_true_labels()\n    for trial in range(2):'),
    ('def evaluate(net, sample):', '@indirect\ndef evaluate(net, sample):'),
    ('def fit(', 'def unrelated('),
])
def test_real_restoration_or_unproven_control_flow_does_not_trigger(old, new):
    assert old in SOURCE
    assert conflict(source=SOURCE.replace(old, new)) is None


def test_an_uncalled_helper_or_a_shadowed_import_does_not_select_the_wrong_workflow():
    assert conflict(entry=ENTRY.replace('optimise(model', 'other(model')) is None
    assert conflict(entry=ENTRY.replace('optimise(model', 'optimise = other\noptimise(model')) is None
    assert conflict(entry=ENTRY.replace('optimise(model', 'if disabled:\n    optimise(model')) is None


def test_protocol_retries_only_the_inaccurate_description_without_modifying_the_sources(tmp_path):
    fixture = make_experiment(tmp_path)
    workspace = fixture['workspace']
    script = (workspace / 'train.py').read_text(encoding='utf-8') + ENTRY
    for name, source in [('train.py', script), ('epochs.py', SOURCE)]:
        (workspace / name).write_bytes(source.encode())
        fixture['snapshot']['files'][name] = hashlib.sha256(source.encode()).hexdigest()
    packet = planner.build_evidence_packet(fixture['pdf'], workspace, fixture['snapshot'])
    view = planner._planning_view(packet)
    raw = fixture_protocol(fixture['proposal'], view)
    helper = next(k for k, r in view['evidence_excerpts'].items() if r.get('path') == 'epochs.py')
    raw['training']['citations'].append(helper)
    raw['training']['description'] = DESCRIPTION
    raw['model_selection'].update(policy='best_validation', criterion=CRITERION, citations=[helper],
                                   evaluation_weights='Evaluate at the selected validation epoch.')
    with pytest.raises(planner.PlanEvidenceError) as error:
        validate_experiment_protocol(raw, packet, workspace)
    assert not getattr(error.value, 'planning_evidence', None)
    revised = deepcopy(raw)
    revised['training']['description'] = 'The validation mask uses supplied pseudo-labels during training.'
    revised['model_selection']['criterion'] = 'Lowest validation loss on the replacement labels.'

    class Repair:
        prompts = []

        def chat(self, prompt, **kwargs):
            self.prompts.append(prompt)
            return json.dumps(raw if len(self.prompts) == 1 else revised)

    client = Repair()
    agent = ExperimentProtocolAgent(client)
    accepted = agent.run(packet, workspace)
    assert [a['status'] for a in agent.attempts] == ['validation_failed', 'accepted']
    assert 'training.description, model_selection.criterion' in client.prompts[1]
    assert 'graph[graph.val_mask] = original' in client.prompts[1]
    assert accepted['model_selection'] == revised['model_selection']
    assert accepted['training'] == revised['training']
    assert (workspace / 'epochs.py').read_bytes() == SOURCE.encode()
    assert (workspace / 'train.py').read_bytes() == script.encode()
