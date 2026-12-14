"""Dumoulin & Visin, arXiv:1603.07285v2. Exact comparisons, no fitted model."""
from collections import Counter
import hashlib
from itertools import product
import shutil

from src.method_adapters import RUNTIMES, digest, read_json, write_json

PROFILE = 'conv_arithmetic_reference'
LABEL = '卷积算术 · 15 条公式与 19 组图例（CPU）'
PDF_SHA256 = 'dc1709c30722e8d02f0e3dc02984105362a3fcc8772a36618a3f38fd35e0339d'
URL = 'https://github.com/vdumoulin/conv_arithmetic'
REVISION = 'af6f818b0bb396c26da79899554682a8a499101d'
SOURCE = 'https://arxiv.org/pdf/1603.07285v2'
FILES = ['README.md', 'bin/generate_makefile', 'bin/produce_figure', 'templates/unit.txt',
         'templates/arithmetic_figure.txt', 'templates/numerical_figure.txt']

# Figures 2.1–2.7 and 4.1–4.7. Original input, kernel, padding, stride, output.
GEOMETRY = {
    'no_padding_no_strides': (4, 3, 0, 1, 2),
    'arbitrary_padding_no_strides': (5, 4, 2, 1, 6),
    'same_padding_no_strides': (5, 3, 1, 1, 5),
    'full_padding_no_strides': (5, 3, 2, 1, 7),
    'no_padding_strides': (5, 3, 0, 2, 2),
    'padding_strides': (5, 3, 1, 2, 3),
    'padding_strides_odd': (6, 3, 1, 2, 3),
}
# Transcribed from pages 7 and 11 in image order, including Figure 1.5's rounding.
NUMERICAL = {
    'numerical_no_padding_no_strides': ('1.1', [[12, 12, 17], [10, 17, 19], [9, 6, 14]]),
    'numerical_padding_strides': ('1.2', [[6, 17, 3], [8, 17, 13], [6, 4, 4]]),
    'numerical_average_pooling': ('1.5', [[1.7, 1.7, 1.7], [1.0, 1.2, 1.8], [1.1, 0.8, 1.3]]),
    'numerical_max_pooling': ('1.6', [[3, 3, 3], [3, 3, 3], [3, 2, 3]]),
}


def _examples():
    for n, (name, (i, k, p, s, o)) in enumerate(GEOMETRY.items(), 1):
        yield name, f'2.{n}', o
        yield name + '_transposed', f'4.{n}', i
    yield 'dilation', '5.1', 3
    for name, (figure, matrix) in NUMERICAL.items():
        yield name, figure, len(matrix)


def profile():
    metrics = {f'图 {figure} 输出边长': size for _, figure, size in _examples()}
    return {
        'id': PROFILE, 'label': LABEL, 'version': 1, 'adapter_id': 'conv_arithmetic',
        'repository': {'url': URL, 'revision': REVISION},
        'paper': {'title': 'A guide to convolution arithmetic for deep learning',
                  'method': 'Convolution arithmetic', 'dataset': '文中卷积与池化示例',
                  'url': 'https://arxiv.org/abs/1603.07285v2', 'pdf_sha256': PDF_SHA256,
                  'reference_source': SOURCE, 'metrics': metrics, 'required_metrics': list(metrics)},
        'dataset': {'name': '论文图例与作者模板', 'kind': 'generated', 'url': URL + '/tree/' + REVISION},
        'parameters': {'device': 'cpu', 'seed': 1234, 'input_size_range': [1, 12],
                       'kernel_size_range': [1, 5], 'stride_range': [1, 4], 'dilation_range': [1, 3]},
        'environment': {'device': 'cpu', 'requirements_txt': 'numpy==1.26.4\nsix==1.17.0\n'},
        'validation': {'scope': 'selected_paper_experiment', 'level': 'reference',
                       'independent_evaluation': True, 'relative_tolerance': 0,
                       'note': '与论文输出网格和数值逐项比较。平均池化按原图保留一位小数。'},
        'budget': {'total_s': 300}, 'optimization_modes': ['off'],
    }


def _windows(i, k, p, s, d=1):
    """Enumerate valid kernel placements without using the paper's size formula."""
    return range(0, i + 2 * p - (k - 1) * d, s)


def _check_relationships(params):
    counts = Counter()

    def check(number, equation, observed):
        if equation != observed:
            raise ValueError(f'公式 {number} 在 i={i}, k={k}, p={p}, s={s}, d={d} 下与实际窗口不符')
        counts[str(number)] += 1

    def span(key):
        low, high = params[key + '_range']
        return range(low, high + 1)

    for i, k, s, d in product(*map(span, ('input_size', 'kernel_size', 'stride', 'dilation'))):
        for p in range(k):
            positions = _windows(i, k, p, s, d)
            o = len(positions)
            if not o:
                continue
            check(15, (i + 2*p - k - (k-1)*(d-1)) // s + 1, o)
            if d != 1:
                continue
            # The transpose places kernels on the same lattice. Count the
            # unused border pixels beyond the final receptive field.
            a = i + 2*p - (positions[-1] + k)
            check(6, (i + 2*p - k) // s + 1, o)
            check(14, s*(o-1) + a + k - 2*p, i)
            if not a:
                check(13, s*(o-1) + k - 2*p, i)
            if p == 0:
                check(5, (i-k) // s + 1, o)
                check(7, (i-k) // s + 1, o)
                if not a:
                    check(12, s*(o-1) + k, i)
            if s != 1:
                continue
            check(2, i + 2*p - k + 1, o)
            check(9, o + k - 1 - 2*p, i)
            if p == 0:
                check(1, i - k + 1, o)
                check(8, o + k - 1, i)
            if 2*p == k-1:
                check(3, i, o)
                check(10, o, i)
            if p == k-1:
                check(4, i + k - 1, o)
                check(11, o - k + 1, i)
    return {str(n): counts[str(n)] for n in range(1, 16)}


def _matrix(name):
    # Read from the printed input and kernel, independently of the NumPy RNG.
    image = [[3, 3, 2, 1, 0], [0, 0, 1, 3, 1], [3, 1, 2, 2, 3],
             [2, 0, 0, 2, 2], [2, 0, 0, 0, 1]]
    kernel = [[0, 1, 2], [2, 2, 0], [0, 1, 2]]
    padded = name == 'numerical_padding_strides'
    offsets = range(-1, 4, 2) if padded else range(3)

    def cell(y, x):
        window = [(image[y+r][x+c] if 0 <= y+r < 5 and 0 <= x+c < 5 else 0, kernel[r][c])
                  for r, c in product(range(3), repeat=2)]
        if name == 'numerical_max_pooling':
            return max(v for v, _ in window)
        if name == 'numerical_average_pooling':
            return round(sum(v for v, _ in window) / 9, 1)
        return sum(v*w for v, w in window)

    return [[cell(y, x) for x in offsets] for y in offsets]


def verify(cases, params):
    rows, matrices = [], {}
    for (name, figure, expected), case in zip(_examples(), cases, strict=True):
        if case['name'] != name or case['frames'] != expected**2 or case['size'] != expected:
            raise ValueError(f'图 {figure} 的输出尺寸或帧数与论文不符')
        if name in NUMERICAL:
            actual = _matrix(name)
            if actual != NUMERICAL[name][1] or actual != case['matrix']:
                raise ValueError(f'图 {figure} 的输出与论文或独立复算不符')
            matrices[figure] = actual
        elif name == 'dilation':
            if len(_windows(7, 3, 0, 1, 2)) != case['size']:
                raise ValueError('图 5.1 的空洞卷积输出尺寸不符')
        else:
            i, k, p, s, o = GEOMETRY[name.removesuffix('_transposed')]
            # For the transpose, insert zeros between samples and account for
            # the additional bottom/right border of Figure 4.7.
            if name.endswith('_transposed'):
                extra = (i + 2*p - k) % s
                size = len(_windows((o-1)*s + 1 + extra, k, k-1-p, 1))
            else:
                size = len(_windows(i, k, p, s))
            if size != case['size']:
                raise ValueError(f'图 {figure} 与独立复算的输出尺寸不符')
        rows.append({'name': f'图 {figure} 输出边长', 'reference': expected, 'actual': case['size'],
                     'unit': '格', 'split': '图例', 'actual_runs': 1, 'reference_runs': 1,
                     'difference': case['size'] - expected, 'pass': True,
                     'citations': [SOURCE + f'#page={7 if figure in ("1.1", "1.2") else 11}' if name in NUMERICAL else SOURCE]})
    counts = _check_relationships(params)
    if not all(counts.values()):
        raise ValueError('存在未经核对的公式')
    return rows, matrices, counts

class ConvArithmeticAdapter:
    def required_files(self, profile):
        return FILES

    def prepare_dataset(self, root, profile, workspace, *, offline=False):
        return profile['dataset']

    def public_sources(self, workspace, profile):
        return [{'source_id': 'author_readme', 'url': f'{URL}/blob/{REVISION}/README.md',
                 'content': (workspace / 'README.md').read_text(encoding='utf-8')}]

    def materialize(self, workspace, profile, spec_hash):
        script = 'conv_arithmetic.py'
        shutil.copyfile(RUNTIMES / script, workspace / script)
        manifest = {'files': {script: digest(workspace / script)}, 'source': SOURCE, 'spec_sha256': spec_hash}
        write_json(workspace / 'adapter_manifest.json', manifest)
        return manifest

    def steps(self, profile, *, train=True):
        return [{'id': 'generate_figures', 'kind': 'run', 'argv': ['python', '-u', 'conv_arithmetic.py'],
                 'artifacts': ['artifacts/author.json', 'artifacts/frames/*.tex']}]

    def validate_results(self, profile, execution, workspace, snapshot, manifest, spec_hash):
        step, = execution['steps']
        record, frames = step['artifacts']
        receipt = workspace / 'artifacts/author.json'
        if (snapshot['resolved_sha'] != REVISION or step['id'] != 'generate_figures'
                or digest(receipt) != record['files'][0]['sha256']):
            raise ValueError('作者输入或运行记录不一致')
        cases = read_json(receipt)['cases']
        rows, matrices, counts = verify(cases, profile['parameters'])
        names = {f"artifacts/frames/{case['name']}_{n:02d}.tex" for case in cases for n in range(case['frames'])}
        if {f['path'] for f in frames['files']} != names:
            raise ValueError('生成的 TeX 帧不完整')
        frame_hash = hashlib.sha256()
        for item in sorted(frames['files'], key=lambda f: f['path']):
            frame_hash.update(bytes.fromhex(item['sha256']))
        execution['protocol_verification'] = {'pass': True, 'spec_sha256': spec_hash, 'cases': len(cases),
                                              'frames': len(names), 'frames_sha256': frame_hash.hexdigest()}
        actual = {row['name']: row['actual'] for row in rows}
        execution['independent_metrics'] = {'pass': True, 'metrics': actual, 'matrices': matrices,
                                            'checks_per_relationship': counts, 'spec_sha256': spec_hash}
        return {'status': 'reproduced', 'is_reproduced': True, 'result_level': 'reproduced',
                'scope': 'selected_paper_experiment', 'training_observed': False, 'protocol_pass': True,
                'independent_metrics_pass': True, 'paper_metrics_verified': True, 'comparisons': rows,
                'matrices': matrices, 'checks_per_relationship': counts,
                'metrics_comparison': {'paper': profile['paper']['metrics'], 'actual': actual},
                'reason': f'19 组示例的输出边长与 36 个数值全部吻合，已生成 {len(names)} 帧 TeX。'
                          f'论文 15 条公式在指定范围内共通过 {sum(counts.values())} 次核对。'}


def report_lines(validation):
    lines = ['', '### 卷积与池化的数值结果', '',
             '下表按原图从上到下逐行列出输出。平均池化按图 1.5 保留一位小数。', '',
             '| 图号 | 第一行 | 第二行 | 第三行 |', '|---|---|---|---|']
    for figure, matrix in sorted(validation['matrices'].items()):
        lines.append('| ' + figure + ' | ' + ' | '.join(', '.join(map(str, r)) for r in matrix) + ' |')
    return [*lines, '', '图 4.7 的图注文字写了 2×2。按同一图注的参数 i′=3、图示和作者程序，'
            '转置卷积的输入为 3×3，额外补边 a=1，得到 6×6 输出。', '',
            '作者程序生成图例的 TeX 源文件。独立核验枚举卷积窗口，并用原图中的输入和卷积核重算四个矩阵。'
            '公式核对覆盖输入边长 1–12、核边长 1–5、步幅 1–4、膨胀率 1–3 以及小于核边长的非负填充，'
            '只计入满足相应公式前提且有有效输出的组合。', '']
