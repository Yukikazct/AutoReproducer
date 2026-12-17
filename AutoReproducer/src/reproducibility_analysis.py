"""Score published claims using the evidence retained by a reproduction run."""
from copy import deepcopy
import math
import re
import statistics


DEFAULT_WEIGHTS = {'environment': 30, 'metrics': 40, 'code': 30}
DEFAULT_TOLERANCE = {'relative': .05, 'zero_reference_absolute': 0.0}
FACTORS = {'split': '数据划分', 'preprocessing': '预处理', 'seed': '随机种子',
           'runs': '重复次数', 'device': '运行设备', 'precision': '数值精度'}
_SIGNALS = {
    'seed': r'\b(?:random\s+seeds?|seeds?)\s*(?:[:=]\s*|(?:of|to|is|was)\s+)?(\d+)\b',
    'device': r'\b(?:CPU|CUDA(?::\d+)?|NVIDIA\s+(?:GeForce\s+|Tesla\s+|RTX\s+)?[A-Z]*\d+[A-Z]*|GPU)\b',
    'precision': r'\b(?:bf16|bfloat16|fp16|float16|fp32|float32|fp64|float64|mixed precision|single precision|double precision)\b',
    'preprocessing': r'\b(?:preprocess\w*|normali[sz]\w*|standardi[sz]\w*|resiz\w*|tokeniz\w*|augment\w*|resampl\w*)\b',
}
_SEED_LIST = re.compile(_SIGNALS['seed'] + r'(?:\s*(?:,\s*(?:(?:and|or)\s+)?|'
                        r'(?:and|or|to|through)\s+|[-–—/])\s*(?:seeds?\s+)?\d+\b)+', re.I)


def _map(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


SPLIT_LABELS = {'test': '测试集', 'validation': '验证集', 'val': '验证集', 'dev': '验证集',
                'train': '训练集', 'training': '训练集'}


def metric_scope(node):
    """Name the dataset, split or step a metric belongs to.

    Rows from the same metric on different data are otherwise indistinguishable
    in the report, and a raw stdout split name must not leak into the prose.
    """
    node = _map(node)
    dataset = node.get('dataset')
    split = node.get('split')
    split = SPLIT_LABELS.get(str(split).casefold(), str(split)) if split not in (None, '') else ''
    if dataset not in (None, '') and split:
        return f'{dataset} · {split}'
    if split or dataset not in (None, ''):
        return split or str(dataset)
    step = node.get('step')
    return str(step) if step not in (None, '') else ''


def metric_label(row):
    """Disambiguate repeated metric names with the scope they were measured on."""
    return f"{row['metric']}（{row['scope']}）" if row.get('scope') else str(row['metric'])


def analysis_config(weights=None):
    weights = DEFAULT_WEIGHTS if weights is None else weights
    if (not isinstance(weights, dict) or weights.keys() != DEFAULT_WEIGHTS.keys()
            or any(not _finite(value) or not 0 <= value <= 100 for value in weights.values())
            or not math.isclose(sum(weights.values()), 100, abs_tol=1e-9)):
        raise ValueError('环境、指标和代码三个权重必须在 0–100 之间，且合计为 100')
    return {'version': 1, 'weights': dict(weights), 'tolerance': dict(DEFAULT_TOLERANCE)}


def within_relative_tolerance(relative, tolerance):
    """Count decimal boundary values such as 0.80 → 0.76 as exactly 5% apart."""
    return relative is not None and (abs(relative) <= tolerance
                                     or math.isclose(abs(relative), tolerance, rel_tol=1e-12))


def _literal_factor(field, quote):
    matches = re.findall(_SIGNALS[field], quote, re.IGNORECASE)
    if not matches:
        return None
    if field == 'preprocessing':
        return ' '.join(quote.split())
    if field == 'seed':
        return int(matches[0]) if len(set(matches)) == 1 else None
    values = {value.casefold() for value in matches}
    if field == 'device':
        # Preserve concrete hardware models when available. A GPU mention alone
        # says nothing about the selected device of this run.
        if 'cpu' in values and len(values) > 1:
            return None
        models = {value for value in values if value.startswith('nvidia ')}
        values = models or {value.split(':')[0] for value in values if value != 'gpu'} or values
    else:
        aliases = {'float16': 'fp16', 'float32': 'fp32', 'float64': 'fp64', 'bfloat16': 'bf16',
                   'single precision': 'fp32', 'double precision': 'fp64'}
        values = {aliases.get(value, value) for value in values}
    return next(iter(values)) if len(values) == 1 else None


def setting_evidence(proposal, refs):
    """Optional context can add evidence, never invalidate a sound metric row."""
    evidence = {}
    for field in _SIGNALS:
        quote = _map(proposal).get(field)
        if not isinstance(quote, str) or not 3 <= len(quote) <= 500:
            continue
        # A truncated seed or precision token can still be an exact substring.
        # Keep token boundaries from the original cited passage.
        pattern = ((r'(?<!\w)' if quote[0].isalnum() else '') + re.escape(quote)
                   + (r'(?!\w)' if quote[-1].isalnum() else ''))
        ref = next((row for row in refs if re.search(pattern, row['quote'])), None)
        if ref and field == 'seed':
            cited = ref['quote']
            selected = list(re.finditer(pattern, cited))
            lists = {seq[0] for seq in _SEED_LIST.finditer(cited) if any(
                seq.start() < hit.end() and hit.start() < seq.end() for hit in selected)}
            if lists:
                if len(lists) == 1:
                    sequence = lists.pop()
                    evidence[field] = {'value': sequence, 'quote': sequence, 'source': ref['id'],
                                       'basis': 'published' if ref['source'] == 'pdf' else 'declared_in_code'}
                continue
        value = _literal_factor(field, quote) if ref else None
        if value is not None:
            evidence[field] = {'value': value, 'quote': quote, 'source': ref['id'],
                               'basis': 'published' if ref['source'] == 'pdf' else 'declared_in_code'}
    return evidence


def _observed_settings(data, record):
    # A requested device or an argparse default does not attest to runtime.
    observed = {}
    for receipt in _rows(_map(data.get('validation')).get('author_execution')):
        step = _map(receipt.get('step')).get('id')
        if not step or receipt.get('natural_return') is not True or step != record.get('step_id'):
            continue
        runtime = _map(receipt.get('runtime_settings'))
        source = 'validation.author_execution:' + str(step)
        for key in ('device', 'precision', 'seed'):
            if runtime.get(key) not in (None, ''):
                observed[key] = {'value': runtime[key], 'basis': 'observed', 'source': source}
        # Optimizer parameters can be FP32 while individual operations use AMP or TF32.
        dtypes = receipt.get('parameter_dtypes')
        if isinstance(dtypes, list) and dtypes and all(isinstance(value, str) for value in dtypes):
            observed['parameter_dtypes'] = dtypes
        seed = runtime.get('torch_cpu_seed')
        if type(seed) is int or seed == 'multiple':
            observed['torch_cpu_seed'] = seed
    return observed


def _factor(row, field, observed):
    sides = []
    for side in ('reference', 'actual'):
        node = _map(row.get(side))
        if field in ('split', 'runs'):
            proof = _map(_map(node.get('field_evidence')).get(field))
            value = proof.get('value')
            sides.append({'value': value, 'quote': proof.get('quote'), 'source': proof.get('source')}
                         if proof.get('status') == 'verified' and value not in (None, '', 'unknown') else {})
        else:
            declared = _map(_map(node.get('setting_evidence')).get(field))
            if field == 'seed' and isinstance(declared.get('quote'), str):
                sequence = _SEED_LIST.search(declared['quote'])
                if sequence:
                    declared = {**declared, 'value': sequence[0]}  # Also correct legacy scalar summaries.
            sides.append(observed.get(field, declared) if side == 'actual' else declared)
    paper, actual = sides
    status = ('unknown' if not paper and not actual else 'paper_undocumented' if not paper else
              'run_unknown' if not actual else 'matched' if paper['value'] == actual['value'] else 'different')
    if field == 'seed' and any(isinstance(side.get('value'), str) and _SEED_LIST.search(side['value'])
                               for side in sides):
        status = 'context_only'
    if status in ('matched', 'different'):
        if field == 'preprocessing' or actual.get('basis') == 'declared_in_code':
            status = 'context_only'
        elif field == 'device':
            devices = (paper['value'], actual['value'])
            # A CPU contradicts an explicit GPU training requirement, but CUDA
            # alone cannot attest to a particular GPU model.
            if 'cpu' not in devices and any(v == 'gpu' or str(v).startswith('nvidia ') for v in devices):
                status = 'context_only'
    return {'field': field, 'status': status, 'paper': paper, 'actual': actual}


def _comparison_conflicts(row, record, factors):
    """A cross-dataset or cross-split delta cannot measure a paper's overstatement."""
    from src.author_claim_comparison import _context, _method_context

    reference, actual = _map(row.get('reference')), _map(row.get('actual'))
    conflicts = [FACTORS[f['field']] for f in factors if f['status'] == 'different']
    for field, label, normalize in (('dataset', '数据集', _context), ('method', '方法', _method_context),
                                    ('split', '数据划分', _context), ('aggregation', '统计方式', _context)):
        left = normalize(reference.get(field))
        right = normalize(actual.get(field) or record.get(field))
        if left and right and 'unknown' not in (left, right) and left != right:
            conflicts.append(label)
    if reference.get('split') == 'test' and record.get('stage') in ('train', 'validation'):
        conflicts.append('数据划分')
    if _map(row.get('settings')).get('status') == 'different':
        conflicts.append('实验设置')
    return list(dict.fromkeys(conflicts))


def _printed_accuracy_series(data, record):
    """Keep the spread of rounded author logs distinct from reloaded predictions."""
    from src.runtime_metrics import metric_number, parse_runtime_metrics

    source = _map(record.get('unit_source'))
    observations = source.get('observations')
    if (source.get('kind') != 'scaled_mean_of_printed_runs' or source.get('scale') != 100
            or source.get('run_unit') != 'fraction' or record.get('unit') != 'percent'
            or record.get('name') != 'accuracy' or record.get('aggregation') != 'mean'
            or not isinstance(observations, list) or not 2 <= len(observations) <= 10000
            or type(record.get('runs')) is not int or len(observations) != record['runs']
            or not source.get('source_sha256') or not isinstance(source.get('path'), str)
            or _map(_map(data.get('repository')).get('files')).get(source.get('path')) != source['source_sha256']):
        return None
    steps = [step for step in _rows(_map(data.get('execution')).get('steps'))
             if step.get('id') == record.get('step_id')]
    if len(steps) != 1 or steps[0].get('success') is not True or not isinstance(steps[0].get('stdout'), str):
        return None
    lines = steps[0]['stdout'].splitlines()
    values, previous, literals = [], 0, []
    single_line = source.get('layout') == 'explicit_list'
    for index, item in enumerate(observations, 1):
        line, value = _map(item).get('line'), _map(item).get('value')
        if (type(line) is not int or not 1 <= line <= len(lines) or not _finite(value) or not 0 <= value <= 1
                or (line != previous if single_line and previous else line <= previous)
                or item.get('run') != index or lines[line - 1] != item.get('source_quote')):
            return None
        if single_line:
            if index == 1:
                match = re.fullmatch(r'[^\[\]]+?\s+list\s*[:=]\s*\[([^\[\]]+)\]', lines[line - 1], re.I)
                literals = match[1].split(',') if match else []
                if len(literals) != len(observations):
                    return None
            if metric_number(literals[index - 1].strip()) != value:
                return None
        else:
            parsed, errors = parse_runtime_metrics(lines[line - 1], preserve_contexts=True)
            if (errors or len(parsed) != 1 or parsed[0]['value'] != value or parsed[0]['name'] != 'accuracy'
                    or record.get('split') and parsed[0].get('split') != record['split']):
                return None
        values.append(100 * value)
        previous = line
    mean, tolerance = source.get('scaled_printed_mean'), source.get('rounding_tolerance')
    if (not _finite(mean) or not _finite(record.get('value')) or not _finite(tolerance)
            or not math.isclose(statistics.fmean(values), mean, rel_tol=1e-12, abs_tol=1e-12)
            or abs(mean - record['value']) > tolerance + 2 * math.ulp(mean)):
        return None
    return {'count': len(values), 'range_percent': [min(values), max(values)],
            'sample_std_pp': statistics.stdev(values), 'source': record.get('source'),
            'observation_lines': sorted({obs['line'] for obs in observations})}


def _reported_variation(row, record, difference, difference_unit, comparable_run):
    """Keep author summary statistics and paper uncertainties on their observed scales."""
    details = {}
    for side in ('reference', 'actual'):
        node = _map(row.get(side))
        fields = _map(node.get('field_evidence'))
        unit_proof = _map(fields.get('unit'))
        verified_unit = unit_proof.get('value') if unit_proof.get('status') == 'verified' else None
        source = node if side == 'reference' else record
        unit = verified_unit if side == 'reference' else record.get('unit') or verified_unit
        if not unit or unit == 'unknown' or (verified_unit and unit != verified_unit):
            continue
        evidence = node.get('citations') if side == 'reference' else record.get('source')
        if not evidence:
            continue
        kind = source.get('uncertainty_kind')
        width = source.get('reported_uncertainty')
        if kind in (None, 'standard_deviation') and _finite(source.get('std')):
            width = source['std']
            # Older summaries can store a bare ± quantity under "std". A
            # labelled stdout line or cited caption distinguishes SD from CI/SEM.
            quotes = [source.get('source_quote', ''), source.get('value_quote', '')]
            quotes.extend(p['quote'] for p in fields.values() if isinstance(p, dict)
                          and p.get('status') == 'verified' and isinstance(p.get('quote'), str))
            explicit_sd = any(re.search(r'\b(?:std(?:dev)?|stdev|standard\s+deviations?)\b', q, re.I)
                              for q in quotes if isinstance(q, str))
            other_label = any(re.search(r'\b(?:ci|sem|stderr|confidence\s+interval|(?:standard|std)\s+error)\b',
                                        q, re.I) for q in quotes if isinstance(q, str))
            if kind or not other_label and (explicit_sd or side == 'actual' and source.get('uncertainty_source')):
                kind = 'standard_deviation'
        if not _finite(width) or width < 0:
            continue
        if kind not in ('standard_deviation', 'standard_error', 'confidence_interval', 'bootstrap_confidence_interval'):
            kind = 'unspecified'
        scaled = width * (100 if unit == 'fraction' else 1)
        if not _finite(scaled):
            continue
        item = {'kind': kind, 'value': scaled, 'reported_unit': unit,
                'unit': 'percentage_points' if unit in ('percent', 'fraction') else unit,
                'source': deepcopy(evidence)}
        level = source.get('confidence_level')
        if kind in ('confidence_interval', 'bootstrap_confidence_interval') and _finite(level) and 0 < level < 100:
            item['confidence_level'] = level
        details[side] = item

    actual = details.get('actual', {})
    paper = _map(row.get('reference'))
    paper_fields = _map(paper.get('field_evidence'))
    paper_unit = _map(paper_fields.get('unit'))
    paper_mean = _map(paper_fields.get('aggregation'))
    paper_difference_unit = ('percentage_points' if paper_unit.get('value') in ('percent', 'fraction')
                             else paper_unit.get('value'))
    runs = record.get('runs')
    paper_runs = _map(paper_fields.get('runs'))
    if (comparable_run and row.get('status') in ('comparable', 'reference_only') and _finite(difference)
            and actual.get('kind') == 'standard_deviation' and actual['value'] > 0
            and actual['unit'] == difference_unit == paper_difference_unit and type(runs) is int and runs >= 2
            and record.get('aggregation') == 'mean' and paper_mean.get('status') == 'verified'
            and paper_mean.get('value') == 'mean' and paper_unit.get('status') == 'verified'
            and paper_runs.get('status') == 'verified' and paper_runs.get('value') == runs
            and _finite(record.get('value')) and _finite(paper.get('value'))):
        actual_mean = record['value'] * (100 if actual['reported_unit'] == 'fraction' else 1)
        paper_mean_value = paper['value'] * (100 if paper_unit.get('value') == 'fraction' else 1)
        if math.isclose(actual_mean - paper_mean_value, difference, rel_tol=1e-9, abs_tol=1e-12):
            ratio = abs(difference) / actual['value']
            if math.isfinite(ratio):
                details.update(gap_in_observed_sd=ratio, observed_runs=runs)
    return details


def _metric(row, record, data, tolerance, eligible):
    status = row['status'] if row.get('status') in ('comparable', 'reference_only', 'not_comparable') else 'not_comparable'
    delta, relative = row.get('difference'), row.get('relative_difference')
    unit = row.get('difference_unit') or ''
    if _finite(delta) and unit == 'fraction':
        delta, unit = delta * 100, 'percentage_points'
    if not _finite(delta) or status == 'not_comparable':
        delta, relative = None, None
    if not _finite(relative) or not _map(row.get('reference')).get('value'):
        relative = None
    direction = row.get('direction')
    observed = _observed_settings(data, record)
    factors = [_factor(row, key, observed) for key in FACTORS]
    conflicts = _comparison_conflicts(row, record, factors)
    comparable_run = eligible and not conflicts and not row.get('evidence_issue')
    shortfall = (max(0.0, delta if direction == 'lower' else -delta)
                 if comparable_run and delta is not None and direction in ('higher', 'lower') else None)
    score = None
    if status == 'comparable' and shortfall is not None:
        if relative is not None:
            score = 100 if within_relative_tolerance(relative, tolerance['relative']) else 0
        elif _map(row.get('reference')).get('value') == 0:
            score = 100 if abs(delta) <= tolerance['zero_reference_absolute'] else 0
    actual = _map(row.get('actual'))
    dataset = actual.get('dataset') or _map(record).get('dataset')
    scope = metric_scope({'dataset': dataset, 'split': actual.get('split') or _map(record).get('split'),
                          'step': _map(record).get('step_id')})
    return {'metric': row.get('metric') or record.get('name') or '论文指标',
            'record_id': record.get('id'), 'paper_value': _map(row.get('reference')).get('value'),
            'actual_value': actual.get('value', record.get('value')),
            'dataset': dataset, 'scope': scope,
            'runtime_context': {key: observed[key] for key in ('torch_cpu_seed', 'parameter_dtypes') if key in observed},
            'difference': delta, 'relative_difference': relative, 'difference_unit': unit,
            'reported_variation': _reported_variation(row, record, delta, unit, comparable_run),
            'printed_accuracy_series': _printed_accuracy_series(data, record) if eligible else None,
            'direction': direction, 'shortfall': shortfall if status == 'comparable' else None,
            'reference_shortfall': shortfall if status == 'reference_only' else None,
            'comparability': status, 'score': score, 'evidence_issue': row.get('evidence_issue'),
            'factors': factors, 'conflicts': conflicts, 'limitations': deepcopy(row.get('limitations') or []),
            'evidence': {'paper': _map(row.get('reference')).get('citations') or [],
                         'actual': _map(row.get('actual')).get('source') or record.get('source')}}


def _code_checks(data, execution_status):
    plan, snapshot = _map(data.get('grounded_repository_plan')), _map(data.get('repository'))
    files = _map(snapshot.get('files'))
    paths = sorted({entry['source_path'] for row in _rows(plan.get('steps'))
                    if isinstance((entry := _map(row.get('entrypoint'))).get('source_path'), str)})
    profile = _map(data.get('experiment_spec'))
    original_ran = data.get('repository_executed') is True
    if not plan and profile.get('id'):
        paths = list(profile.get('required_files') or _map(profile.get('repository_map')).values())
        if profile['id'] in ('dlinear_etth1_reference', 'dlinear_etth1_smoke'):
            train = next((step for step in _rows(profile.get('steps')) if step.get('kind') == 'train'), {})
            argv = train.get('argv') or []
            if len(argv) >= 3 and argv[:2] == ['python', '-u']:
                paths.append(argv[2])
                original_ran = any(step.get('id') == train.get('id') and step.get('executed') is True
                                   and step.get('exit_code') == 0 and (step.get('argv') or [])[1:] == argv[1:]
                                   for step in _rows(_map(data.get('execution')).get('steps')))
    preserved = [path for path in paths if files.get(path)]
    return [
        {'label': '固定提交与训练入口文件', 'score': (100 if preserved == paths else 0)
         if snapshot.get('resolved_sha') and paths and files else None, 'evidence': preserved},
        {'label': '原始作者命令完整退出', 'score': 100 if execution_status == 'completed'
         and original_ran and _map(data.get('source_repair')).get('status') != 'succeeded'
         else 0 if execution_status == 'failed' or _map(data.get('source_repair')).get('status') == 'succeeded'
         else None, 'evidence': ['execution', 'validation.author_execution']},
    ]


def _score(checks, weights):
    subtotal, coverage = 0.0, 0.0
    dimensions = {}
    for key, rows in checks.items():
        weight = weights[key] / max(1, len(rows))
        weighed = [{**row, 'weight': weight} for row in rows]
        known = [row for row in weighed if row['score'] is not None]
        earned = sum(row['score'] * weight / 100 for row in known)
        measured = len(known) * weight
        coverage += measured
        subtotal += earned
        dimensions[key] = {'weight': weights[key], 'coverage': measured,
                           'earned': earned, 'checks': weighed}
    complete = math.isclose(coverage, 100, abs_tol=1e-9)
    return {'value': round(subtotal, 2) if complete else None, 'coverage': round(coverage, 2),
            'range': [round(subtotal, 2), round(min(100, subtotal + 100 - coverage), 2)],
            'dimensions': dimensions}


def _training_matches_evaluation(contract, capture, measured, summary, runs):
    """Check retained training details where available, including older compact receipts."""
    count = len(runs)
    if (contract.get('expected_runs', count) != count or capture.get('parameters_changed', True) is not True
            or (count > 1 and capture.get('aggregation', 'mean') != 'mean')):
        return False
    training = capture.get('runs', [{} for _ in runs])
    if not isinstance(training, list) or len(training) != count:
        return False
    sample_counts = []
    for record, field in ((contract, 'expected_test_samples'), (summary, 'test_samples'),
                          (capture, 'test_samples'), (measured, 'test_samples')):
        if field not in record:
            continue
        samples = record[field]
        if field == 'expected_test_samples' and isinstance(samples, dict):
            continue  # A derived split has a source rule instead of a fixed count.
        if type(samples) is int:
            samples = [samples] * count
        if not isinstance(samples, list) or len(samples) != count:
            return False
        sample_counts.append(samples)
    for index, (trained, evaluated) in enumerate(zip(training, runs)):
        if (not isinstance(trained, dict) or type(trained.get('index', index)) is not int
                or trained.get('index', index) != index or trained.get('parameters_changed', True) is not True
                or trained.get('native_loop_completed', trained.get('natural_return', True)) is not True):
            return False
        samples = [values[index] for values in sample_counts]
        samples.extend(row['test_samples'] for row in (trained, evaluated) if 'test_samples' in row)
        if any(type(n) is not int or n <= 0 or n != samples[0] for n in samples):
            return False
        selection = _map(trained.get('validation_selection'))
        if 'accuracy' in selection and 'accuracy' in evaluated:
            selected, actual = selection['accuracy'], evaluated['accuracy']
            if (not _finite(selected) or not _finite(actual)
                    or not math.isclose(selected, actual, rel_tol=1e-10, abs_tol=1e-8)):
                return False
    return True


def _strict_measurements(data, validation):
    """Use only the training and evaluation receipts for this frozen selection."""
    from src.repository_sources import spec_digest

    plan = _map(data.get('grounded_repository_plan'))
    protocol = _map(plan.get('experiment_protocol'))
    receipt = _map(validation.get('strict_plan_verification'))
    capture = _map(validation.get('capture'))
    measured = _map(validation.get('independent_metrics'))
    summary = _map(validation.get('training_summary'))
    count = _map(protocol.get('repetitions')).get('count')
    if (receipt.get('status') != 'verified' or not plan.get('plan_sha256')
            or plan['plan_sha256'] != receipt.get('plan_sha256')
            or not protocol.get('protocol_sha256') or protocol['protocol_sha256'] != receipt.get('protocol_sha256')
            or type(count) is not int or count < 1 or summary.get('complete') is not True
            or count != summary.get('runs_completed') or count != summary.get('runs_required')):
        return None
    digest = data.get('spec_sha256')
    if not digest or spec_digest(plan) != digest or any(
            record.get('spec_sha256') != digest or record.get('pass') is not True for record in (capture, measured)):
        return None
    if any(key in measured and measured[key] is not True for key in ('predictions_match', 'numpy_torch_crosscheck')):
        return None
    if capture.get('kind') == 'torch_classification_series':
        runs = measured.get('runs')
        if (not isinstance(runs, list) or len(runs) != count or measured.get('aggregation') != 'mean'
                or any(not isinstance(row, dict) or type(row.get('index')) is not int or row['index'] != i
                       for i, row in enumerate(runs))):
            return None
    elif count == 1 and 'runs' not in measured:
        runs = [measured]
    else:
        return None
    if any(row.get('predictions_match') is not True or row.get('numpy_torch_crosscheck') is not True
           for row in runs):
        return None
    if not _training_matches_evaluation(_map(plan.get('capture')), capture, measured, summary, runs):
        return None
    return plan, capture, measured, runs


def _series_details(series, source):
    plan, capture, measured, runs = series
    protocol = plan['experiment_protocol']
    name, unit = source.get('name'), source.get('unit')
    if not isinstance(name, str) or source.get('direction') not in ('maximize', 'minimize'):
        return None
    for declarations in (protocol, plan) if 'metrics' in plan else (protocol,):
        if not any(all(metric.get(k) == source.get(k) for k in ('name', 'reference', 'unit'))
                   and metric.get('direction', source['direction']) == source['direction']
                   for metric in _rows(declarations.get('metrics'))):
            return None
    values = [run.get(name) for run in runs]
    if any(not _finite(v) or v < 0 or (name == 'accuracy' and v > 1) for v in values):
        return None
    if name in measured and (not _finite(measured[name]) or not math.isclose(
            statistics.fmean(values), measured[name], rel_tol=1e-12, abs_tol=1e-12)):
        return None
    # Independent accuracy is always a fraction. Keep the range in the paper's
    # units and the dispersion in the same units as the displayed difference.
    if unit == 'percent':
        values = [value * 100 for value in values]
    if not math.isclose(statistics.fmean(values), source['actual'], rel_tol=1e-12, abs_tol=1e-12):
        return None
    dataset = _map(protocol.get('dataset'))
    details = {'count': len(values), 'unit': unit, 'training_device': capture.get('training_device'),
               'dataset': dataset.get('name'), 'split_description': dataset.get('split'),
               'preprocessing': dataset.get('preprocessing'), 'evidence': 'validation.independent_metrics'}
    if capture.get('kind') == 'torch_classification_series':
        details['evidence'] += '.runs'
    if len(values) > 1:
        sign = 1 if source['direction'] == 'maximize' else -1
        worse = sum(sign * (value - source['reference']) < 0
                    and not math.isclose(value, source['reference'], rel_tol=1e-12) for value in values)
        details.update(range=[min(values), max(values)], below_reference_count=worse,
                       sample_std=statistics.stdev(values) * (100 if unit == 'fraction' else 1))
    return details


def _strict_rows(data, validation):
    if not (validation.get('paper_metrics_verified') is True and validation.get('protocol_pass') is True
            and validation.get('independent_metrics_pass') is True):
        return []
    rows = []
    checks = _map(validation.get('completion_checks'))
    # Missing historical fields are distinct from a failed check. A numerical
    # miss (paper_reference_met=False) still provides a measurable gap.
    failed = any(checks.get(key, True) is not True for key in (
        'required_processes_exited', 'full_training_and_test_capture', 'all_native_runs_evaluated',
        'fresh_model_predictions_verified', 'author_metric_reconciled'))
    series = None if failed else _strict_measurements(data, validation)
    for index, source in enumerate(_rows(validation.get('comparisons'))):
        paper, measured = source.get('reference'), source.get('actual')
        if not (_finite(paper) and _finite(measured)):
            continue
        identifier = f'independent:{index}'
        row = {'status': 'comparable', 'metric': source.get('name'), 'difference': measured - paper,
               'relative_difference': (measured - paper) / abs(paper) if paper else None,
               'difference_unit': 'percentage_points' if source.get('unit') == 'percent' else source.get('unit'),
               'direction': {'maximize': 'higher', 'minimize': 'lower'}.get(source.get('direction')),
               'reference': {'value': paper, 'citations': source.get('citations') or []},
               'actual': {'id': identifier, 'value': measured, 'source': 'validation.comparisons:' + str(index)}}
        if series and (details := _series_details(series, source)):
            row['repetitions'] = details
            row['actual'].update(dataset=details['dataset'], split='test')
            for side, path in (('reference', 'experiment_protocol.repetitions'),
                               ('actual', details['evidence'])):
                row[side]['field_evidence'] = {
                    'runs': {'status': 'verified', 'value': details['count'], 'source': path}}
            if details['training_device'] in ('cpu', 'cuda'):
                row['actual']['setting_evidence'] = {'device': {
                    'basis': 'observed', 'value': details['training_device'], 'source': 'validation.capture.training_device'}}
        elif failed or any(key in validation for key in ('strict_plan_verification', 'capture', 'independent_metrics')):
            # Legacy summaries may have no detailed receipts. When receipts are
            # present, never fall back to scoring a summary they cannot support.
            row['status'] = 'reference_only'
            row['evidence_issue'] = '冻结协议、训练记录和独立复算结果未能相互核实，仅保留汇总数值。'
        rows.append(row)
    return rows


def _preset_records(data, validation):
    """Read the fixed profile's measured outputs and its matching published reference."""
    profile = _map(data.get('experiment_spec'))
    spec_hash = data.get('spec_sha256')
    if not spec_hash or not profile.get('id'):
        return {}, []
    from src.repository_sources import spec_digest
    if spec_digest(profile) != spec_hash:
        return {}, []
    paper = _map(profile.get('paper'))
    records, rows = {}, []
    for index, record in enumerate(_rows(validation.get('metric_records'))):
        if record.get('spec_sha256') != spec_hash or not _finite(record.get('value')):
            continue
        identifier = record.get('id') or f'profile:{index}'
        records[identifier] = {**record, 'id': identifier, 'dataset': paper.get('dataset')}
        name = record.get('name')
        reference = _map(paper.get('metrics')).get(name)
        # The DLinear parser binds both scalar metrics to this run's final test block.
        # Its author-only execution does not independently verify the paper protocol.
        if (profile['id'] == 'dlinear_etth1_reference' and name in ('mse', 'mae')
                and record.get('split') == 'test' and record.get('unit') == 'scalar'
                and paper.get('reference_source') and _finite(reference)):
            delta = record['value'] - reference
            rows.append({'metric': name, 'status': 'reference_only', 'direction': 'lower',
                         'reference': {'value': reference, 'citations': [paper['reference_source']]},
                         'actual': records[identifier], 'difference': delta, 'difference_unit': 'scalar',
                         'relative_difference': delta / abs(reference) if reference else None,
                         'limitations': ['已核对固定预设的最终测试输出，论文协议和独立复算待核验。']})
    return records, rows


def paired_factor_effect(optimization):
    if not isinstance(optimization, dict) or not optimization.get('study_sha256'):
        return None
    selected = _map(optimization.get('selected_candidate'))
    trials = _rows(optimization.get('confirmation'))
    if not selected.get('parameter') or len(trials) != 2 or {row.get('seed') for row in trials} != {2021, 2022}:
        return None
    if any(row.get('status') != 'completed' or not _finite(row.get('baseline')) or not _finite(row.get('candidate'))
           for row in trials):
        return None
    metric = trials[0].get('metric')
    if not isinstance(metric, str) or not metric or trials[1].get('metric') != metric:
        return None
    return {'parameter': selected['parameter'], 'value': selected.get('value'), 'metric': metric,
            'scope': '留出集，固定种子 2021 和 2022', 'status': optimization.get('status'),
            'evidence': 'optimization.confirmation', 'study_sha256': optimization['study_sha256'],
            'pairs': [{**row, 'difference': row['candidate'] - row['baseline']} for row in trials]}


def _repeated_runs(metrics):
    """Summarize the independent repetitions this run actually executed."""
    rows = []
    for row in metrics:
        series = row.get('repetitions')
        if (not isinstance(series, dict) or type(series.get('count')) is not int
                or series['count'] < 2 or not isinstance(series.get('range'), list)
                or len(series['range']) != 2
                or any(not _finite(value) for value in series['range'])):
            continue
        rows.append({'metric': row.get('metric'), 'count': series['count'],
                     'range': list(series['range']), 'unit': series.get('unit'),
                     'sample_std': series.get('sample_std') if _finite(series.get('sample_std')) else None,
                     'below_reference_count': series.get('below_reference_count'),
                     'evidence': series.get('evidence')})
    return rows


def _generalization(metrics, effect):
    result = {'status': 'not_evaluated', 'tested_settings': sorted({
        row['dataset'] for row in metrics if isinstance(row.get('dataset'), str)})}
    repeated = _repeated_runs(metrics)
    if repeated:
        # The frozen protocol really trained and re-evaluated these runs, so the
        # spread below is observed output rather than a projection.
        result['status'] = 'repeated_runs_measured'
        result['repeated_runs'] = {'count': max(row['count'] for row in repeated),
                                   'metrics': repeated}
    if not effect or any(type(pair.get('pass')) is not bool for pair in effect['pairs']):
        return result
    seeds_below_threshold = sorted(pair['seed'] for pair in effect['pairs'] if not pair['pass'])
    if effect['status'] != ('tested_no_gain' if seeds_below_threshold else 'validated_gain'):
        return result
    result['status'] = 'holdout_evaluated'
    result['holdout_confirmation'] = {
        'status': 'threshold_not_met' if seeds_below_threshold else 'threshold_met',
        'seeds_below_threshold': seeds_below_threshold,
        **{key: effect[key] for key in ('parameter', 'value', 'metric', 'scope', 'evidence', 'study_sha256')},
    }
    # Compare the two real holdouts within each configuration. Pooling the four
    # values would confound the parameter change with between-seed variation.
    first, second = effect['pairs']
    result['holdout_confirmation']['seed_spread'] = {
        field: abs(first[field] - second[field]) for field in ('baseline', 'candidate')}
    result['holdout_confirmation']['effect_reversed'] = (
        first['difference'] < 0 < second['difference'] or second['difference'] < 0 < first['difference'])
    return result


def build_analysis(data, conclusion):
    config = data.get('reproducibility_analysis_config')
    if not isinstance(config, dict) or config.get('version') != 1:
        return {}
    validation = _map(data.get('validation'))
    comparison = _map(validation.get('author_claim_comparison'))
    records = {row['id']: row for row in _rows(comparison.get('metric_records') or validation.get('metric_records'))
               if isinstance(row.get('id'), str)}
    status = _map(conclusion.get('execution')).get('status')
    eligible = (status == 'completed' and comparison.get('source_modified') is not True
                and validation.get('source_modified') is not True
                and _map(data.get('source_repair')).get('status') != 'succeeded'
                and data.get('execution_source') != 'patched_author_repository')
    metrics, used = [], set()
    rows = _rows(comparison.get('comparisons'))
    citations = comparison.get('citations')
    if not rows:
        rows = _strict_rows(data, validation)
        if rows:
            citations = _map(data.get('grounded_repository_plan')).get('citations')
    if not rows and not comparison:
        preset_records, rows = _preset_records(data, validation)
        records.update(preset_records)
    for row in rows:
        identifier = _map(row.get('actual')).get('id')
        if isinstance(identifier, str) and identifier not in used:
            used.add(identifier)
            metric = _metric(row, records.get(identifier, {'id': identifier}), data, config['tolerance'], eligible)
            if eligible and not comparison.get('comparisons') and row.get('repetitions'):
                metric['repetitions'] = row['repetitions']
            metrics.append(metric)
    for identifier, record in records.items():
        if identifier not in used:
            metrics.append(_metric({}, record, data, config['tolerance'], False))
    if not metrics:
        metrics.append(_metric({}, {}, data, config['tolerance'], False))
    environment = []
    for name in ('device', 'precision'):
        relevant = [item for row in metrics for item in row['factors'] if item['field'] == name]
        states = {item['status'] for item in relevant}
        score = 0 if eligible and 'different' in states else 100 if eligible and states == {'matched'} else None
        environment.append({'label': FACTORS[name], 'score': score,
                            'evidence': [item for item in relevant if item['paper'] or item['actual']]})
    effect = paired_factor_effect(data.get('optimization'))
    return {'version': 1, 'config': deepcopy(config), 'metrics': metrics,
            'citations': {row['id']: {key: row[key] for key in ('page', 'path') if key in row}
                          for row in _rows(citations) if isinstance(row.get('id'), str)},
            'factor_effects': [effect] if effect else [], 'generalization': _generalization(metrics, effect if eligible else None),
            'score': _score({'environment': environment,
                             'metrics': [{'label': metric_label(row), 'score': row['score'], 'evidence': row['evidence']}
                                         for row in metrics],
                             'code': _code_checks(data, status)}, config['weights'])}
