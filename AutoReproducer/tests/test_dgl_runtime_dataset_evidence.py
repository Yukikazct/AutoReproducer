"""Original DGL constructors retain their data paths and complete input evidence."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from src.runtime_dataset_evidence import audit_runtime_datasets, compile_runtime_dataset, discover_runtime_constructors, verify_runtime_datasets
from src.experiments.observe_dgl_datasets import DGL_S3_REPO
from test_runtime_dataset_evidence import setup


def dgl_source(tmp_path, source):
    workspace, packet, item, citations = setup(tmp_path)
    path = workspace / 'data_loader.py'
    path.write_bytes(source.encode())
    packet['repository']['files'][path.name].update(text=source, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    citations['loader']['quote'] = source
    item.update(dataset_class='CoraGraphDataset', dataset_name='cora')
    return workspace, packet, item, citations


@pytest.mark.parametrize('imports,constructor', [
    ('from dgl.data import CoraGraphDataset', 'CoraGraphDataset'),
    ('from dgl import data as native', 'native.CoraGraphDataset'),
    ('import dgl.data as native', 'native.CoraGraphDataset'),
    ('import dgl', 'dgl.data.CoraGraphDataset'),
])
def test_original_dgl_constructor_imports_are_catalogued_and_source_bound(tmp_path, imports, constructor):
    source = f'{imports}\ndef get_dataset(path):\n    return {constructor}(raw_dir=path)\n'
    workspace, packet, item, citations = dgl_source(tmp_path, source)
    options = discover_runtime_constructors(packet['repository']['files'])
    assert any(row['dataset_class'] == 'CoraGraphDataset' and row['function'] == 'get_dataset' for row in options)
    compiled = compile_runtime_dataset(item, packet, workspace, citations)
    assert compiled['framework'] == 'dgl.data'
    assert compiled['framework_version'] == '1.1.2'
    assert compiled['framework_dataset_name'] == 'cora_v2'
    assert compiled['source_sha256'] == hashlib.sha256((workspace / 'data_loader.py').read_bytes()).hexdigest()
    assert compiled['constructor_quotes'] == [f'{constructor}(raw_dir=path)']
    (workspace / 'data_loader.py').write_bytes((source + '# changed\n').encode())
    with pytest.raises(ValueError, match='changed'):
        compile_runtime_dataset(item, packet, workspace, citations)


def test_dgl_loader_wrapper_is_not_the_original_constructor_scope(tmp_path):
    source = '''from dgl.data import CoraGraphDataset
def actual_loader(path):
    return CoraGraphDataset(raw_dir=path)
def get_dataset(path):
    return actual_loader(path)
'''
    workspace, packet, item, citations = dgl_source(tmp_path, source)
    with pytest.raises(ValueError, match='actual constructor scopes: actual_loader'):
        compile_runtime_dataset(item, packet, workspace, citations)


@pytest.mark.parametrize('name', ['citeseer', 'pubmed'])
def test_cora_class_cannot_establish_a_different_dgl_dataset(tmp_path, name):
    source = 'from dgl.data import CoraGraphDataset\n# citeseer pubmed\ndef get_dataset(path):\n    return CoraGraphDataset(raw_dir=path)\n'
    workspace, packet, item, citations = dgl_source(tmp_path, source)
    item['dataset_name'] = name
    with pytest.raises(ValueError, match='identity|dataset'):
        compile_runtime_dataset(item, packet, workspace, citations)


def test_author_execution_plan_retains_a_verified_original_dgl_constructor(tmp_path):
    from discovered_fixtures import make_experiment
    from src.discovered_repository_plan import build_evidence_packet
    from src.author_execution_plan import validate_author_execution_plan
    fixture = make_experiment(tmp_path)
    script = fixture['workspace'] / 'train.py'
    source = ('from dgl.data import CoraGraphDataset\n'
              'def original_loader(path):\n    return CoraGraphDataset(raw_dir=path)\n' + script.read_text('utf-8'))
    script.write_bytes(source.encode())
    fixture['snapshot']['files']['train.py'] = hashlib.sha256(script.read_bytes()).hexdigest()
    next(c for c in fixture['proposal']['citations'] if c['id'] == 'script')['quote'] = source
    packet = build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    packet['author_execution_only'] = True
    proposal = deepcopy(fixture['proposal'])
    proposal.update(scope='author_code_execution', device='cpu', datasets=[{
        'kind': 'author_runtime', 'path': 'train.py', 'function': 'original_loader',
        'dataset_class': 'CoraGraphDataset', 'dataset_name': 'cora', 'citations': ['script']}])
    plan = validate_author_execution_plan(proposal, packet, fixture['workspace'])
    assert len(plan['datasets']) == 1 and plan['datasets'][0]['framework'] == 'dgl.data'
    assert plan['datasets'][0]['framework_dataset_name'] == 'cora_v2'
    assert plan['steps'][0]['argv'] == proposal['steps'][0]['argv']


@pytest.fixture(scope='module')
def native_cora(tmp_path_factory):
    deps, executable = os.environ.get('AUTOREPRO_TEST_DGL_DEPS'), os.environ.get('AUTOREPRO_TEST_DGL_PYTHON')
    if not deps or not executable:
        pytest.skip('Native DGL evidence requires dedicated reviewed DGL1.1.2 / CPython3.11 test runtime')
    deps, executable = Path(deps).resolve(), Path(executable).resolve()
    assert (deps / '.ready').is_file() and executable.is_file()
    assert not deps.is_relative_to(Path.cwd() / 'data')
    root = tmp_path_factory.mktemp('native_dgl_input')
    source = '''from dgl.data import CoraGraphDataset
def get_dataset(path):
    return CoraGraphDataset(raw_dir=path, verbose=False)
dataset = get_dataset(DATA_ROOT)
'''
    workspace, packet, item, citations = dgl_source(root, source)
    declaration = compile_runtime_dataset(item, packet, workspace, citations)
    program = '''import hashlib,json,runpy,sys
from pathlib import Path
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import torch,dgl
from dgl.data import CoraGraphDataset
from src.experiments.observe_datasets import DatasetObserver
workspace,data=Path(sys.argv[3]),Path(sys.argv[4])
declaration=json.loads(sys.argv[5])
baseline=CoraGraphDataset(raw_dir=data,verbose=False)
initial={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in data.rglob('*') if p.is_file()}
original_init,original_getitem=CoraGraphDataset.__init__,CoraGraphDataset.__getitem__
def no_extra_item(self,index):
    raise AssertionError('observer must not fetch an extra item or execute author transforms')
CoraGraphDataset.__getitem__=no_extra_item
observer=DatasetObserver([declaration],workspace,lambda:0)
try:
    namespace=runpy.run_path(str(workspace/'data_loader.py'),init_globals={'DATA_ROOT':data})
    records=observer.finish()
finally:
    observer.close()
    CoraGraphDataset.__getitem__=original_getitem
assert CoraGraphDataset.__init__ is original_init
actual=namespace['dataset']
assert all(torch.equal(baseline._g.ndata[key],actual._g.ndata[key]) for key in baseline._g.ndata)
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in initial.items())
print('DGL_RECEIPT='+json.dumps({'records':records,'framework_version':dgl.__version__,
    'original_source_unchanged':True,'framework_files_unchanged':True,'all_native_tensor_values_unchanged':True}))
'''
    result = subprocess.run([str(executable), '-I', '-X', 'utf8', '-c', program, str(deps), str(Path.cwd()),
        str(workspace), str(root / 'actual_cora'), json.dumps(declaration)],
        env={**os.environ, 'DGLBACKEND': 'pytorch', 'DGL_REPO': DGL_S3_REPO},
        capture_output=True, text=True, encoding='utf-8', timeout=180)
    assert result.returncode == 0, result.stderr
    output = json.loads(next(line for line in result.stdout.splitlines() if line.startswith('DGL_RECEIPT=')).split('=', 1)[1])
    assert output['framework_version'] == '1.1.2'
    assert (workspace / 'data_loader.py').read_bytes() == source.encode()
    return workspace, declaration, output


def test_actual_native_dgl_cora_binds_all_files_and_split_metadata(native_cora):
    workspace, declaration, output = native_cora
    record = output['records'][0]
    assert record['framework_dataset_name'] == 'cora_v2'
    assert record['num_nodes'] == 2708 and record['num_edges'] == 10556
    assert record['num_features'] == 1433 and record['num_classes'] == 7
    assert record['mask_counts'] == {'train': 140, 'validation': 500, 'test': 1000}
    assert len([f for f in record['files'].values() if f['role'] == 'raw']) == 8
    assert len([f for f in record['files'].values() if f['role'] == 'processed']) == 2
    assert record['source_url'] == DGL_S3_REPO + 'dataset/cora_v2.zip'
    result = audit_runtime_datasets({'datasets': [declaration]}, [{'native_datasets': output['records']}], workspace)
    assert result['verified'], result['errors']
    benchmark = result['sources'][0]['benchmark_reference_audit']
    assert result['benchmark_inputs_verified'], json.dumps(benchmark, indent=2)
    assert benchmark['processed_tensors_match'] is True and benchmark['topology_match'] is True


def test_old_native_receipt_preserves_partial_evidence_and_transforms_are_explained():
    from src.runtime_dataset_reference import audit_dgl_benchmark
    from src.agents.report_generator import _runtime_dataset_lines

    record = json.loads((Path(__file__).parents[1] / 'docs/evidence/dgl_cora_observation_20261016.json')
                        .read_text(encoding='utf-8'))['observation']
    source = {'kind': 'author_runtime', 'verified': True, 'loader': record['declaration'], 'observations': [record]}
    source['benchmark_reference_audit'] = check = audit_dgl_benchmark(source)
    assert check['status'] == 'partial' and check['topology_match'] is None
    assert check['raw_files_match'] and check['public_masks_match'] and check['processed_tensors_match']
    record['native_options'] = {'reverse_edge': False, 'reorder': False, 'getitem_transform': True}
    report = '\n'.join(_runtime_dataset_lines({'sources': [source]}))
    assert '固定基准逐边拓扑**: 未知' in report and '取样时执行的变换' in report and '边方向' in report


def test_cora_accepts_only_pinned_feature_matrices_and_checks_shape_and_dtype():
    from src.runtime_dataset_reference import audit_dgl_benchmark, REFERENCE

    record = json.loads((Path(__file__).parents[1] / 'docs/evidence/dgl_cora_observation_20261016.json')
                        .read_text(encoding='utf-8'))['observation']
    source = {'kind': 'author_runtime', 'verified': True, 'loader': record['declaration'], 'observations': [record]}
    tensor = record['tensor_evidence']['feat']
    digest = REFERENCE['cora']['feat_svml_sha256']
    assert tensor['sha256'] != digest
    tensor['sha256'] = digest
    assert audit_dgl_benchmark(source)['processed_tensors_match'] is True
    for change in ({'sha256': '0' + digest[1:]}, {'dtype': 'torch.float64'}, {'shape': [1433, 2708]}):
        record['tensor_evidence']['feat'] = {**tensor, **change}
        result = audit_dgl_benchmark(source)
        assert result['status'] == 'mismatch'
        assert result['processed_tensors_match'] is False
        assert result['processed_mismatches'][0]['field'] == 'feat'


def test_native_cache_with_altered_training_inputs_preserves_the_source_but_fails_benchmark(tmp_path, native_cora):
    import shutil

    workspace, declaration, output = native_cora
    root = tmp_path / 'altered'
    shutil.copytree(output['records'][0]['root'], root)
    program = '''import json,runpy,sys
from pathlib import Path
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import dgl
from src.experiments.observe_datasets import DatasetObserver
workspace,root=map(Path,sys.argv[3:5])
path,=root.rglob('*.bin')
graphs,metadata=dgl.load_graphs(str(path))
original,=graphs
src,dst=original.edges()
dst[0]=(int(dst[0])+1)%original.num_nodes()
changed=dgl.graph((src,dst),num_nodes=original.num_nodes())
changed.ndata.update(dict(original.ndata))
changed.ndata['feat'][0,0]+=1
changed.ndata['label'][0]=(int(changed.ndata['label'][0])+1)%7
dgl.save_graphs(str(path),[changed],metadata)
observer=DatasetObserver([json.loads(sys.argv[5])],workspace,lambda:0)
try:
    runpy.run_path(str(workspace/'data_loader.py'),init_globals={'DATA_ROOT':root})
    print('RECORDS='+json.dumps(observer.finish()))
finally:
    observer.close()
'''
    completed = subprocess.run([os.environ['AUTOREPRO_TEST_DGL_PYTHON'], '-I', '-X', 'utf8', '-c', program,
        os.environ['AUTOREPRO_TEST_DGL_DEPS'], str(Path.cwd()), str(workspace), str(root), json.dumps(declaration)],
        env={**os.environ, 'DGLBACKEND': 'pytorch', 'DGL_REPO': DGL_S3_REPO},
        capture_output=True, text=True, encoding='utf-8', timeout=120, check=True)
    records = json.loads(next(line[8:] for line in completed.stdout.splitlines() if line.startswith('RECORDS=')))
    assert records[0]['num_edges'] == output['records'][0]['num_edges']
    result = audit_runtime_datasets({'datasets': [declaration]}, [{'native_datasets': records}], workspace)
    assert result['verified'] and not result['benchmark_inputs_verified']
    check = result['sources'][0]['benchmark_reference_audit']
    assert check['status'] == 'mismatch' and check['raw_files_match'] and check['public_masks_match']
    assert check['processed_tensors_match'] is False and check['topology_match'] is False
    assert {item['field'] for item in check['processed_mismatches']} == {'feat', 'label', 'edge_index'}


def test_public_split_check_rejects_a_different_mask_with_the_same_size(native_cora):
    from src.runtime_dataset_reference import audit_dgl_benchmark
    from src.agents.report_generator import _runtime_dataset_lines
    workspace, declaration, output = native_cora
    source, = verify_runtime_datasets({'datasets': [declaration]}, [{'native_datasets': output['records']}], workspace)
    source = deepcopy(source)
    later = deepcopy(source['observations'][0])
    later['tensor_evidence']['test_mask']['sha256'] = 'e' * 64
    source['observations'].append(later)
    comparison = audit_dgl_benchmark(source)
    assert comparison['status'] == 'mismatch' and comparison['raw_files_match'] is True
    assert comparison['mask_mismatches'] == [{'observation_index': 1, 'mask': 'test_mask'}]
    assert comparison['public_masks_match'] is False
    source['benchmark_reference_audit'] = comparison
    report = '\n'.join(_runtime_dataset_lines({'sources': [source]}))
    assert '固定 GCN 基准 raw 文件**: 一致' in report
    assert '固定 GCN 基准公开划分 mask**: 存在差异' in report


@pytest.mark.parametrize('damage', ['missing_raw', 'native_identity', 'version', 'mask_count'])
def test_dgl_parent_rejects_incomplete_or_changed_native_evidence(native_cora, damage):
    workspace, declaration, output = native_cora
    records = deepcopy(output['records'])
    record = records[0]
    if damage == 'missing_raw':
        record['files'].pop(next(name for name, value in record['files'].items() if value['role'] == 'raw'))
    elif damage == 'native_identity':
        record['framework_dataset_name'] = 'pubmed'
    elif damage == 'version':
        record['framework_version'] = '0.0'
    else:
        record['mask_counts']['test'] = record['num_nodes'] + 1
    with pytest.raises(ValueError, match='DGL|dataset|Native'):
        verify_runtime_datasets({'datasets': [declaration]}, [{'native_datasets': records}], workspace)


def test_materialized_author_runtime_keeps_dgl_evidence_through_real_updates(native_cora):
    from src.author_execution_plan import materialize_author_execution, verify_author_execution
    from src.discovered_repository_runtime import CAPTURE_DIR
    workspace, _, output = native_cora
    root = output['records'][0]['root']
    source = f'''from dgl.data import CoraGraphDataset
import torch
dataset = CoraGraphDataset(raw_dir={root!r}, verbose=False)
data = dataset[0]
model = torch.nn.Linear(data.ndata['feat'].shape[1], dataset.num_classes)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
for epoch in range(10):
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(data.ndata['feat'])[data.ndata['train_mask']], data.ndata['label'][data.ndata['train_mask']])
    loss.backward()
    optimizer.step()
print('DGL_AUTHOR_COMPLETED')
'''
    path = workspace / 'native_train.py'
    path.write_bytes(source.encode())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    packet = {'author_execution_only': True, 'repository': {'files': {
        path.name: {'text': source, 'sha256': sha}}}}
    declaration = compile_runtime_dataset({'kind': 'author_runtime', 'path': path.name,
        'function': '<module>', 'dataset_class': 'CoraGraphDataset', 'dataset_name': 'cora',
        'citations': ['loader']}, packet, workspace, {'loader': {
        'source': 'repository', 'path': path.name, 'quote': source}})
    step = {'id': 'train', 'kind': 'train', 'argv': ['python', path.name], 'cwd': '.',
        'entrypoint': {'kind': 'script', 'target': path.name, 'source_path': path.name},
        'timeout_s': None, 'required': True, 'depends_on': [], 'citations': []}
    plan = {'scope': 'author_code_execution', 'capture': {'device': 'cpu'}, 'steps': [step],
            'datasets': [declaration], 'requirements': {'compatibility': ['torch==2.5.1+cpu', 'dgl==1.1.2']}}
    materialized = materialize_author_execution(workspace, plan, 'a' * 64, {'files': {path.name: sha}})
    runtime = workspace / CAPTURE_DIR
    assert (runtime / 'observe_dgl_datasets.py').is_file()
    program = '''import runpy,sys
from pathlib import Path
runtime=Path(sys.argv[1])
sys.path[:0]=[str(runtime),sys.argv[2],sys.argv[3]]
sys.argv=[str(runtime/'observe_author.py'),'train']
runpy.run_path(str(runtime/'observe_author.py'),run_name='__main__')
'''
    result = subprocess.run([os.environ['AUTOREPRO_TEST_DGL_PYTHON'], '-I', '-X', 'utf8', '-c', program,
        str(runtime), os.environ['AUTOREPRO_TEST_DGL_DEPS'], str(Path.cwd())], cwd=workspace,
        env={**os.environ, 'DGLBACKEND': 'pytorch', 'DGL_REPO': DGL_S3_REPO,
             'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'},
        capture_output=True, text=True, encoding='utf-8', timeout=120)
    assert result.returncode == 0, result.stderr
    assert 'DGL_AUTHOR_COMPLETED' in result.stdout
    receipt = json.loads((runtime / 'author_train.json').read_text('utf-8'))
    assert receipt['optimizer_steps'] == 10 and receipt['natural_return'] is True
    assert receipt['native_datasets'][0]['loaded_before_training'] is True
    execution = {'success': True, 'steps': [{'id': 'train', 'executed': True, 'success': True,
                  'exit_code': 0, 'stdout': result.stdout, 'stderr': result.stderr}]}
    verified = verify_author_execution(plan, workspace, execution, 'a' * 64)
    audit = audit_runtime_datasets(plan, verified['author_execution'], workspace, compare_canonical_source=True)
    assert audit['verified'], audit['errors']
    dataset = audit['sources'][0]
    assert audit['benchmark_inputs_verified'], json.dumps(dataset['benchmark_reference_audit'], indent=2)
    assert audit['canonical_source_match_verified'], dataset['canonical_reference_audit']
    assert not audit['paper_protocol_verified']
    assert verified['paper_metrics_verified'] is False and verified['is_reproduced'] is None
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    assert materialized['files'][f'{CAPTURE_DIR}/observe_dgl_datasets.py']
