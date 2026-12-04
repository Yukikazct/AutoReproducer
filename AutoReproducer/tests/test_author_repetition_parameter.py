"""Synthetic frozen tensor archives exercise the planner without importing or running author code."""
import hashlib
import struct
import zipfile

import pytest

from src.author_repetition_parameter import bind_repetition_parameters, check_capture_partition
from src.frozen_tensor_shape import frozen_tensor_evidence


def literal(value):
    raw = value.encode()
    return b'X' + struct.pack('<I', len(raw)) + raw


def number(value):
    return b'J' + struct.pack('<i', value)


def write_archive(path, masks, *, shape=(3, 2), stride=(2, 1), storage_count=None):
    # Emit torch.save's protocol-2 dense tensor dictionary layout. Tests never unpickle it.
    metadata = b'\x80\x02}('
    with zipfile.ZipFile(path, 'w') as archive:
        for i, (key, raw) in enumerate(masks.items()):
            storage = (b'(' + literal('storage') + b'ctorch\nBoolStorage\n' + literal(str(i)) + literal('cpu')
                       + number(len(raw) if storage_count is None else storage_count) + b'tQ')
            pair = lambda v: number(v[0]) + number(v[1]) + b'\x86'
            metadata += (literal(key) + b'ctorch._utils\n_rebuild_tensor_v2\n(' + storage + number(0)
                         + pair(shape) + pair(stride) + b'\x89ccollections\nOrderedDict\n)RtR')
            archive.writestr('archive/data/' + str(i), raw)
        archive.writestr('archive/data.pkl', metadata + b'u.')


SCRIPT = """\
import argparse
import torch

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='example')
    parser.add_argument('--runs', default=5, type=int)
    args = parser.parse_args()
    tensors = torch.load('./' + args.dataset + '.pt')
    args.runs = tensors['train_mask'].shape[1]
    for run in range(args.runs):
        data.train_mask, data.val_mask, data.test_mask = tensors['train_mask'][:,run], tensors['valid'][:,run], tensors['held'][:,run]
"""


def setup_inputs(tmp_path, script=SCRIPT, masks=None):
    path = tmp_path / 'example.pt'
    if masks is None:
        masks = {'train_mask': bytes([1,0,0,1,0,0]), 'valid': bytes([0,0,1,0,0,1]),
                 'held': bytes([0,1,0,0,1,0])}
    write_archive(path, masks)
    entry = tmp_path / 'train.py'
    entry.write_bytes(script.encode('utf8'))
    def record(p):
        return {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size}
    source = record(entry)
    packet = {'repository': {'revision': 'c'*40, 'files': {'train.py': {**source,'text':script}}},
              'file_inventory': {'train.py': source, path.name: record(path)}}
    parameters = {'runs': {'value': 5, 'source': {'quote': 'parser default 5'}},
                  'dataset': {'value': 'example'}}
    return packet, parameters, path


def bind(packet, params, tmp_path):
    bind_repetition_parameters(packet, tmp_path, 'train.py', {'cwd':'.'}, params)
    return params['runs']


@pytest.mark.parametrize('case, expected', [
    ('frozen_mask', 2), ('explicit_runs_overwritten', 2), ('changed_archive', None),
    ('dynamic_runs', None), ('no_workspace', None), ('plain_default', 5), ('plain_flag', 7),
])
def test_resource_only_author_run_count(tmp_path, case, expected):
    from src.assessment_report import assessment_lines
    from src.resource_assessment import assess_resources, normalize_resource_request

    overwrite = "    args.runs = tensors['train_mask'].shape[1]\n"
    script = SCRIPT
    if case == 'dynamic_runs':
        script = script.replace(overwrite, "    args.runs = get_run_count()\n")
    elif case.startswith('plain_'):
        script = script.replace(overwrite, '')
    packet, _, archive = setup_inputs(tmp_path, script)
    if case == 'changed_archive':
        archive.write_bytes(b'changed')
    argv = ['python', 'train.py']
    if case in ('explicit_runs_overwritten', 'plain_flag'):
        argv.extend(['--runs', '7'])
    plan = {'steps': [{'id': 'train', 'kind': 'train', 'argv': argv,
                       'entrypoint': {'kind': 'script', 'source_path': 'train.py'}}],
            'capture': {'kind': 'author_process', 'device': 'cpu'}}
    report = assess_resources(normalize_resource_request({'resource_options': {'mode': 'assess'}}),
                              spec_sha256='frozen', plan=plan, packet=packet, capacity={},
                              workspace=None if case == 'no_workspace' else tmp_path)
    assert report['estimate']['repeat_count'] == expected
    if expected == 2:
        source = report['workload']['repetitions']['source']
        assert source['quote'] == overwrite.strip()
        binding = source['tensor_shape_binding']
        assert binding['path'] == archive.name and binding['sha256'] == packet['file_inventory'][archive.name]['sha256']
        assert binding['shape'] == [3, 2] and binding['axis'] == 1
        assert any(archive.name in line and '重复次数 2' in line for line in assessment_lines({'resource_assessment': report}))


def test_effective_run_bound_and_complete_partition_from_only_the_selected_archive(tmp_path):
    packet, params, path = setup_inputs(tmp_path)
    result = bind(packet,params,tmp_path)
    assert result['value'] == 2 and result['source']['quote'] == "args.runs = tensors['train_mask'].shape[1]"
    binding = result['tensor_shape_binding']
    assert binding['sha256'] == packet['file_inventory'][path.name]['sha256'] and binding['axis'] == 1
    assert binding['shape'] == [3, 2] and binding['argparse_source']['quote'] == 'parser default 5'
    part = binding['partition']
    assert part['complete_disjoint'] and part['counts'] == {'train':[1,1], 'validation':[1,1], 'test':[1,1]}
    capture = {'kind':'torch_classification_series','test_indices':'data.test_mask',
               'expected_runs':2,'expected_test_samples':2}
    ref = {**result['source'],'quote':part['assignment']}
    datasets = [{'kind':'bundled','paths':[path.name]}]
    with pytest.raises(ValueError,match='test samples=1, validation samples=1'):
        check_capture_partition(capture,params,[ref],datasets)
    check_capture_partition({**capture,'expected_test_samples':1},params,[ref],datasets)
    check_capture_partition(capture,params,[],datasets)
    check_capture_partition(capture,params,[ref],[])
    check_capture_partition({**capture,'test_indices':'data.val_mask'},params,[ref],datasets)


@pytest.mark.parametrize('replacement', [
    "if args.dataset:\n        args.runs = tensors['train_mask'].shape[1]",
    "args.runs = read_runs()",
    "alias = tensors\n    args.runs = tensors['train_mask'].shape[1]",
    "other = args\n    args.runs = tensors['train_mask'].shape[1]",
    "args.runs = 7\n    args.runs = tensors['train_mask'].shape[1]",
    "args.runs = tensors['train_mask'].shape[2]",
    "args.runs = tensors['missing'].shape[1]",
])
def test_unproven_overwrite_cannot_fall_back_to_parser_default(tmp_path, replacement):
    script = SCRIPT.replace("args.runs = tensors['train_mask'].shape[1]", replacement)
    packet, params, _ = setup_inputs(tmp_path, script)
    with pytest.raises(ValueError,match='overwritten after argparse'):
        bind(packet,params,tmp_path)


@pytest.mark.parametrize('missing', ['no_workspace','no_file','no_record','changed_archive','changed_source'])
def test_no_claim_when_pins_or_bytes_are_unavailable(tmp_path, missing):
    packet, params, path = setup_inputs(tmp_path)
    if missing == 'no_file':
        path.unlink()
    elif missing == 'no_record':
        del packet['file_inventory'][path.name]
    elif missing == 'changed_archive':
        path.write_bytes(path.read_bytes()[:-1] + b'x')
    elif missing == 'changed_source':
        (tmp_path/'train.py').write_text(SCRIPT+'# changed',encoding='utf8')
    with pytest.raises(ValueError,match='overwritten after argparse'):
        bind(packet,params,None if missing=='no_workspace' else tmp_path)


@pytest.mark.parametrize('test_bytes', [bytes([1,1,0,0,0,0]), bytes([0,1,0,0,0,0]), bytes([2,1,0,0,1,0])])
def test_mask_overlap_gaps_and_nonboolean_storage_bytes_never_imply_coverage(tmp_path,test_bytes):
    packet, params, _ = setup_inputs(tmp_path, masks={'train_mask':bytes([1,0,0,1,0,0]),
        'valid':bytes([0,0,1,0,0,1]),'held':test_bytes})
    result = bind(packet,params,tmp_path)
    assert result['value'] == 2 and 'partition' not in result['tensor_shape_binding']


def test_tampered_storage_size_and_tensor_geometry_are_rejected(tmp_path):
    path = tmp_path/'bad.pt'
    for options in [{'storage_count':99}, {'stride':(10,1)}]:
        write_archive(path,{'train_mask':bytes(6)},**options)
        record={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
        with pytest.raises(ValueError,match='storage'):
            frozen_tensor_evidence(tmp_path,path.name,record,'train_mask',1)


def test_shadowed_tensor_loader_cannot_prove_an_archive_bound(tmp_path):
    packet, params, _ = setup_inputs(tmp_path, SCRIPT.replace("    tensors = torch.load", "    torch = other_loader\n    tensors = torch.load"))
    with pytest.raises(ValueError, match='original torch import'):
        bind(packet, params, tmp_path)


def test_later_mask_reassignment_cannot_supply_test_counts(tmp_path):
    script = SCRIPT + "        data.test_mask = data.val_mask\n"
    packet, params, _ = setup_inputs(tmp_path, script)
    result = bind(packet, params, tmp_path)
    assert result['value'] == 2 and 'partition' not in result['tensor_shape_binding']
