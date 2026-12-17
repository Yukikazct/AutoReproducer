"""Native panels for the five post-run assessments.

The panels are rendered from the same ``ReportViewModel`` the downloadable
Markdown report uses, so the page and the report can never disagree. Missing
observations stay "待核对"/"暂无评分证据"; a missing check is never presented
as a zero score.
"""
import math

from src.assessment_reasons import (check_reason, coverage_gap, factor_reason,
                                    labelled, paired_display, scope_label)
from src.reproducibility_analysis import SPLIT_LABELS, metric_label

COMPARABILITY = {'comparable': '可比较', 'reference_only': '仅参考差值',
                 'not_comparable': '指标不对应'}
DIMENSIONS = {'environment': '环境匹配度', 'metrics': '指标偏差率', 'code': '代码完整性'}
METHODS = {'static': '静态粗预估', 'calibrated': '静态配置与实测训练步校准',
           'measured_prefix': '已测训练前缀，完整步数待核对',
           'measured_run': '本次作者训练完整运行实测'}
FEASIBILITY = {'unavailable': '当前不可运行', 'insufficient_memory': '资源不足',
               'likely_runnable': '可以尝试完整运行', 'unknown': '待确认'}
FACTOR_STATES = {'different': '有差异', 'paper_undocumented': '未核实论文设置',
                 'run_unknown': '本次运行待核对', 'unknown': '双方待核对'}
_UNITS = {'percentage_points': ' 个百分点', 'fraction': '（比例）', 'percent': '%',
          'scalar': ''}


def report_view(result):
    """Reuse the saved view model, else rebuild the identical presentation view."""
    data = (result or {}).get('data') or {}
    if not isinstance(data, dict):
        return {}
    saved = data.get('report_view_model')
    if isinstance(saved, dict) and saved.get('version') == 6:
        return saved
    from src.report_view_model import build_report_view_model
    try:
        return build_report_view_model(data)
    except Exception:  # A broken saved run must not take the whole page down.
        return {}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _value(value, unit=None, digits=6):
    if value is None:
        return '待核对'
    if isinstance(value, bool):
        return str(value)
    if _number(value):
        return f'{value:.{digits}g}' + _UNITS.get(unit, '')
    return str(value)


def _range(values, divisor=1, unit='', digits=2):
    if isinstance(values, list) and len(values) == 2 and all(_number(item) for item in values):
        return f'{values[0] / divisor:.{digits}f}–{values[1] / divisor:.{digits}f}{unit}'
    return '待估'


def _map(value):
    return value if isinstance(value, dict) else {}


def _observed_device(analysis):
    """Return the device a scored metric actually recorded, else None."""
    for metric in (analysis or {}).get('metrics') or []:
        if not isinstance(metric, dict):
            continue
        for factor in metric.get('factors') or []:
            if not isinstance(factor, dict) or factor.get('field') != 'device':
                continue
            value = _map(factor.get('actual')).get('value')
            if isinstance(value, str) and value:
                return value.casefold()
    return None


# The panels and the Markdown report explain the same gaps; the wording lives
# in src/assessment_reasons.py so the two renderers cannot drift apart.
_factor_reason = factor_reason
_check_reason, _coverage_gap = check_reason, coverage_gap


def _workload_note(resources):
    """Name the workload facts the static parse really obtained."""
    facts = resources.get('workload')
    labels = {'batch_size': '批大小', 'steps': '每次运行步数', 'max_steps': '步数上限',
              'epochs': 'epoch 数', 'max_epochs': 'epoch 上限', 'repetitions': '重复次数',
              'training_samples': '训练样本数', 'updates_per_epoch': '每 epoch 更新数'}
    shown = [f"{labels.get(key, key)} {_value(_map(fact).get('value'))}"
             for key, fact in (facts.items() if isinstance(facts, dict) else [])
             if _number(_map(fact).get('value'))]
    if not shown:
        return '静态解析未取得批大小、每次运行步数或重复次数，因此无法由协议参数换算耗时。'
    return '静态解析取得的运行量：' + '、'.join(shown) + '。'


def _side(value, unit, split):
    """Show the observed scope beside a value; never guess a split."""
    if value is None:
        return '未取得'
    split = SPLIT_LABELS.get(str(split).casefold(), str(split)) if split else ''
    return _value(value, unit) + (f'（{split}）' if split else '')


def _comparison(view):
    """Paper claim vs. this run's actual output, one row per recorded metric."""
    rows = [row for row in view.get('metrics') or [] if isinstance(row, dict)]
    if not rows:
        return None
    table, paired = [], 0
    for row in rows:
        difference = row.get('difference')
        paired += row.get('reference') is not None and row.get('actual') is not None
        table.append([row.get('metric') or '未记录',
                      _side(row.get('reference'), row.get('reference_unit'), row.get('reference_split')),
                      _side(row.get('actual'), row.get('actual_unit'), row.get('actual_split')),
                      _value(difference, row.get('difference_unit')) if difference is not None else '不计算',
                      COMPARABILITY.get(row.get('comparability'), '待核对'),
                      row.get('reason') or ''])
    return {'id': 'comparison', 'title': '1 · 论文报告指标 vs 真实可复现指标',
            'caption': f'{len(rows)} 个指标，其中 {paired} 个已与论文参考配对；'
                       '差值只在两侧记录一致时计算（“仅参考差值”表示设置或统计尚未核对）。',
            'metrics': [('指标数', str(len(rows))), ('已配对', str(paired)),
                        ('可比较', str(sum(row.get('comparability') == 'comparable'
                                          for row in rows)))],
            'table': {'columns': ['指标', '论文宣称', '本次实测', '实测 − 论文', '可比性', '说明'],
                      'rows': table}}


def _gap_notes(analysis):
    """List each unverified setting with its scope and the side actually missing."""
    notes, seen = [], set()
    for row in analysis.get('metrics') or []:
        if not isinstance(row, dict):
            continue
        name = scope_label(row)
        for factor in row.get('factors') or []:
            reason = _factor_reason(factor)
            if not reason or factor.get('status') not in FACTOR_STATES:
                continue  # 一致或仅有描述时由报告正文承载。
            note = f'{name} · {reason}'
            if note not in seen:
                seen.add(note)
                notes.append(note)
        for conflict in row.get('conflicts') or []:
            note = f'{name} · {conflict}的记录不一致，仅保留数值对照'
            if note not in seen:
                seen.add(note)
                notes.append(note)
    return notes


def _generalization_note(generalization):
    """Quote the repetitions that ran, and say why no second dataset was run."""
    holdout = generalization.get('holdout_confirmation') or {}
    repeated = generalization.get('repeated_runs') or {}
    tested = [str(item) for item in generalization.get('tested_settings') or []]
    if holdout:
        return '已在固定种子的留出集上验证，' + str(holdout.get('status') or '状态待核对')
    metrics = repeated.get('metrics') or []
    if not metrics:
        return ('本次没有完成的多轮独立复算，也没有第二数据集的运行记录'
                + ('；本次对比覆盖 ' + '、'.join(tested) + '。' if tested else '。'))
    row = metrics[0]
    text = (f"已在 {row['count']} 次独立复算上实测 {row.get('metric')} "
            f"{row['range'][0]:.6g}–{row['range'][1]:.6g}")
    return text + ('；跨数据集未实跑：本次只运行了一个数据集。' if len(tested) <= 1
                   else '；跨数据集覆盖 ' + '、'.join(tested) + '。')


def _gap(analysis):
    """Paper overstatement, omitted settings and generalization status."""
    if not analysis:
        return None
    table, overstated = [], 0
    for row in analysis.get('metrics') or []:
        if not isinstance(row, dict):
            continue
        if row.get('paper_value') is None and row.get('actual_value') is None:
            continue  # 没有证据时不生成指标行。
        unit = row.get('difference_unit')
        shortfall = row.get('shortfall') if row.get('comparability') == 'comparable' else None
        reference = row.get('reference_shortfall')
        if shortfall or reference:
            overstated += 1
        claim = ('待核对' if shortfall is None and reference is None else
                 _value(shortfall if shortfall is not None else reference, unit)
                 + ('（仅参考）' if shortfall is None else ''))
        difference = row.get('difference')
        paper_value, actual_value = paired_display(row)
        table.append([row.get('metric') + (f"（{row['scope']}）" if row.get('scope') else ''),
                      paper_value, actual_value,
                      _value(difference, unit) if difference is not None else '不计算',
                      claim, COMPARABILITY.get(row.get('comparability'), '待核对')])
    generalization = analysis.get('generalization') or {}
    holdout = generalization.get('holdout_confirmation') or {}
    repeated = generalization.get('repeated_runs') or {}
    notes = _gap_notes(analysis)
    notes.append('泛化性：' + _generalization_note(generalization))
    return {'id': 'gap', 'title': '2 · 隐性实验缺口（论文高估多少 / 省略了哪些设置）',
            'caption': '只列出本次实际记录到的证据；设置未记录即显示“待核对”，不推断论文是否省略。',
            'metrics': [('论文高估项', str(overstated)),
                        ('缺口条目', str(len(notes))),
                        ('留出验证', '已完成' if holdout else
                         '已实跑重复复算' if repeated.get('metrics') else '无留出与多轮复算记录')],
            'table': {'columns': ['指标', '论文', '本次', '实测 − 论文', '论文高估', '可比性'],
                      'rows': table} if table else None,
            'notes': notes}


def _tuning(adaptive, resources, view=None):
    """Budget versus search space: what this host may still attempt."""
    if adaptive:
        plan = adaptive.get('plan') or {}
        candidates = [row for row in plan.get('candidates') or [] if isinstance(row, dict)]
        baseline = adaptive.get('baseline_elapsed_s')
        notes = [str(adaptive['reason'])] if adaptive.get('reason') else []
        for check in adaptive.get('budget_checks') or []:
            if not isinstance(check, dict):
                continue
            action = (f"候选 {check.get('candidate')} 预计 {check.get('estimate_s')} 秒"
                      if check.get('phase') == 'candidate_training' else '配对确认')
            notes.append(f"{action}，剩余 {_value(check.get('remaining_s'))} 秒，"
                         f"需预留 {_value(check.get('reserve_s'))} 秒，"
                         + ('可启动' if check.get('admitted') else '预算不足，跳过'))
        return {'id': 'tuning', 'title': '3 · 算力感知的自适应调优（预算约束）',
                'caption': '候选按预计用时与参数变动幅度排序，已预留第二种子训练与留出评估。',
                'metrics': [('调优状态', {'ready': '已按预算排定候选',
                                        'budget_insufficient': '预算不足',
                                        'budget_unmeasured': '缺少实测耗时',
                                        'resource_unavailable': '资源不可用'}.get(
                                            adaptive.get('status'), adaptive.get('status') or '待核对')),
                            ('候选数', str(plan.get('candidate_count') or 0)),
                            ('探索基线', f'{baseline:.2f} 秒' if _number(baseline) else '待估')],
                'table': {'columns': ['参数', '取值', '预计耗时（秒）'],
                          'rows': [[row.get('parameter'), row.get('value'),
                                    _value(row.get('estimate_s'))] for row in candidates]}
                if candidates else None,
                'notes': notes}
    if not resources:
        return None
    estimate = resources.get('estimate') or {}
    options = resources.get('options') or {}
    recommendation = resources.get('recommendation') or {}
    notes = ['本次执行冻结的作者命令，不做参数搜索；以下是本机预算下的可行性结论。']
    notes += [str(text) for text in (recommendation.get('reason'),
                                     recommendation.get('strategy')) if text]
    budget = options.get('budget_seconds')
    execution = _map(_map(view).get('conclusion')).get('execution') or {}
    label = execution.get('label') if isinstance(execution, dict) else None
    if label:
        # A budget verdict about further tuning is not a verdict about this run.
        notes.append(f"本机可行性针对预算内是否还值得追加调优实验；本次执行记录为“{label}”，两者不互相替代。")
    seconds = estimate.get('per_run_seconds')
    actual = resources.get('actual') if isinstance(resources.get('actual'), dict) else {}
    measured = actual.get('per_run_seconds') or actual.get('elapsed_s')
    if budget and _number(measured) and measured > 0:
        notes.append(f"本次运行实测单次约 {measured:.2f} 秒，预算 {budget} 秒折合约 {budget / measured:.1f} 次运行；"
                     '一次“基线 + 候选 + 两个种子的留出确认”至少需要四次运行量级。')
    elif (budget and isinstance(seconds, list) and len(seconds) == 2
            and all(_number(item) and item > 0 for item in seconds)):
        notes.append(f"预算 {budget} 秒折合完整运行 {budget / seconds[1]:.1f}–{budget / seconds[0]:.1f} 次；"
                     '一次“基线 + 候选 + 两个种子的留出确认”至少需要四次运行量级，'
                     '容纳不下时只登记可行性，不排候选。')
    else:
        # Every executed step is sampled now, so a missing receipt is a run fact,
        # not a missing option.
        notes.append('“预计单次耗时”没有实测来源：'
                     + ('本次仅评估资源、未运行训练，' if options.get('mode') == 'assess'
                        else '本次没有成功的训练步骤回执，')
                     + '因此不换算单次与总耗时，也不推算候选数量。')
    return {'id': 'tuning', 'title': '3 · 算力感知的自适应调优（预算约束）',
            'caption': '冻结协议不做网格搜索；预算只决定能否运行、是否裁剪重复次数与搜索轮次。',
            'metrics': [('本机可行性', FEASIBILITY.get(recommendation.get('status'), '待核对')),
                        ('时间预算', f'{budget} 秒' if budget else '未记录'),
                        ('预计单次耗时', f'{measured:.2f} 秒（本次实测）' if _number(measured)
                         else _range(estimate.get('per_run_seconds'), unit=' 秒')),
                        ('本次执行', label or '未记录')],
            'notes': notes}


def _score(analysis):
    """0-100 reproducibility score with per-dimension coverage, never a fake zero."""
    score = (analysis or {}).get('score') or {}
    if not score:
        return None
    coverage = score.get('coverage') or 0
    value = score.get('value')
    shown = (f'{value:g} / 100' if _number(value) else
             _range(score.get('range')) + ' / 100（区间）' if coverage else '待核对')
    rows = {metric_label(row): row for row in (analysis or {}).get('metrics') or []
            if isinstance(row, dict) and row.get('metric')}
    bars, checks, empty, unknown = [], [], [], []
    for key, dimension in (score.get('dimensions') or {}).items():
        if not isinstance(dimension, dict):
            continue
        weight, earned = dimension.get('weight') or 0, dimension.get('earned') or 0
        label = DIMENSIONS.get(key, key)
        if dimension.get('coverage'):
            bars.append({'label': f'{label}　已得 {earned:g}/{weight:g} 分',
                         'ratio': min(1.0, max(0.0, earned / weight)) if weight else 0.0})
        reasons = []
        for check in dimension.get('checks') or []:
            if not isinstance(check, dict):
                continue
            scored = check.get('score') is not None
            result = '待核对' if not scored else '通过' if check.get('score') else '未通过'
            # An unscored check states which side of the record is missing and why.
            reason = '' if scored else _check_reason(check, rows)
            checks.append([label, check.get('label'), result, _value(check.get('weight')), reason])
            if scored:
                continue
            unknown.append((key, check))
            if reason:
                reasons.append(labelled(check, reason))
        if not dimension.get('coverage'):
            # One dimension holds several checks, so every reason is named.
            details = ''.join(f'{text}。' for text in dict.fromkeys(reasons))
            empty.append(f'{label}：本维度暂无评分证据（权重 {weight:g}）。' + details)
    notes = ['规则版本 v1：可比指标按相对偏差 5% 判定，论文参考值为零时按绝对差判定（容差为 0）。']
    if not coverage:
        notes.insert(0, '尚无可评分证据（覆盖率 0%），本次不给分数或区间。')
    elif unknown:
        notes.append(f'证据覆盖率 {coverage:g}% 对应 {len(unknown)} 个待核对检查项；'
                     + '；'.join(_coverage_gap(unknown)) + '。')
    notes += empty
    return {'id': 'score', 'title': '4 · 量化评价指标（可复现性得分 0–100）',
            'caption': f'证据覆盖率 {coverage:g}%；未覆盖的检查项以 0–100 的可能区间计入。',
            'metrics': [('可复现性得分', shown), ('证据覆盖率', f'{coverage:g}%'),
                        ('评分项', str(len(checks)))],
            'bars': bars,
            'table': {'columns': ['维度', '检查项', '结果', '权重', '未计分原因'], 'rows': checks}
            if checks else None,
            'notes': notes}


def _resource(resources, analysis=None):
    """Static estimate plus optional probe: minimum resources, time, local advice."""
    if not resources:
        return None
    estimate = resources.get('estimate') or {}
    host = resources.get('host') or {}
    recommendation = resources.get('recommendation') or {}
    probe = resources.get('probe') or {}
    capacity = recommendation.get('probe_capacity') or {}
    device = str(resources.get('device') or _observed_device(analysis) or '').casefold()
    repeats = estimate.get('repeat_count')
    repeats = repeats if type(repeats) is int and repeats > 0 else None
    per_run = _range(estimate.get('per_run_seconds'), unit=' 秒')
    total = _range(estimate.get('total_seconds'), unit=' 秒')
    actual = resources.get('actual') if isinstance(resources.get('actual'), dict) else {}
    if actual.get('elapsed_s'):
        # This run's own receipts outrank any projection of the same protocol.
        per_run = f"{actual.get('per_run_seconds') or actual['elapsed_s']:.2f} 秒（本次实测）"
        total = f"{actual['elapsed_s']:.2f} 秒（本次实测"
        total += (f"，覆盖 {actual['runs']} 次重复）" if actual.get('runs', 1) > 1 else '）')
    elif total == '待估' and per_run != '待估' and repeats:
        # Name the workload facts that are already recorded for this protocol.
        total = f'待估（单次 {per_run} × 重复 {repeats} 次）'
    elif total == '待估' and repeats:
        total = f'待估（重复次数 {repeats} 次已记录）'
    if device == 'cpu' and not (estimate.get('peak_vram_bytes') or actual.get('peak_vram_bytes')):
        vram = '不适用（作者入口记录为 CPU 执行）'
    elif actual.get('peak_vram_bytes'):
        vram = f"{actual['peak_vram_bytes'] / 1024 ** 2:.2f} MiB（本次实测）"
    else:
        vram = _range(estimate.get('peak_vram_bytes'), 1024 ** 2, ' MiB')
    ram = (f"{actual['peak_ram_bytes'] / 1024 ** 2:.2f} MiB（本次实测）"
           if actual.get('peak_ram_bytes')
           else _range(estimate.get('peak_ram_bytes'), 1024 ** 2, ' MiB'))
    metrics = [('可行性结论', FEASIBILITY.get(recommendation.get('status'), '待核对'))]
    if device:
        metrics.append(('设备要求', device))
    metrics += [('单次运行耗时', per_run),
                ('原协议总耗时', total),
                ('峰值显存', vram),
                ('峰值进程内存', ram),
                ('估算方式', METHODS.get(resources.get('method'), '冻结配置静态估算'))]
    notes = [str(text) for text in (recommendation.get('reason'),
                                    recommendation.get('strategy')) if text]
    gpus = []
    for gpu in host.get('gpus') or []:
        if isinstance(gpu, dict) and gpu.get('name'):
            gpus.append(f"{gpu['name']}（总量 {gpu.get('total_bytes', 0) / 1024 ** 2:.0f} MiB，"
                        f"可用 {gpu.get('free_bytes', 0) / 1024 ** 2:.0f} MiB）")
    notes.append('本机 CPU 逻辑核数 ' + _value(host.get('logical_cpus'))
                 + (f"；内存 {host['total_ram_bytes'] / 1024 ** 3:.1f} GiB"
                    if _number(host.get('total_ram_bytes')) else '')
                 + (f"，可用 {host['available_ram_bytes'] / 1024 ** 3:.1f} GiB"
                    if _number(host.get('available_ram_bytes')) else '')
                 + ('；GPU ' + '、'.join(gpus) if gpus else
                    '；GPU 当前无可见设备' if host.get('gpu_status') == 'none'
                    else '；GPU 状态待核对'))
    if device == 'cpu' and not (estimate.get('peak_vram_bytes') or actual.get('peak_vram_bytes')):
        notes.append('本次记录的执行设备为 CPU，因此显存需求不适用；'
                     + ('耗时与内存峰值已在本次运行中实测。' if actual.get('elapsed_s')
                        else '同一协议的耗时与内存峰值会在下一次成功运行时自动实测。'))
    if (resources.get('options') or {}).get('mode') == 'assess':
        notes.append('本次仅评估资源，未运行训练；预估来自源码、数据集与查表经验。')
    notes.append(_workload_note(resources))
    if actual.get('elapsed_s'):
        notes.append('上面的耗时与峰值直接取自本次运行回执（execution.steps 逐步计时 + 进程树内存采样），不是外推值。')
    else:
        missing = []
        if not (estimate.get('steps_per_run') or estimate.get('max_steps_per_run')):
            missing.append('每次运行的完整步数')
        if not repeats:
            missing.append('重复次数')
        if not _map(probe.get('measurement')).get('update_seconds'):
            missing.append('一次成功的训练步骤回执')
        if missing:
            notes.append('静态粗预估升级为可核对耗时只差 ' + '、'.join(missing)
                         + '；到齐之前单次与总耗时只标为待估，不据此推算候选数量。')
    limit = estimate.get('at_step_limit')
    if limit:
        notes.append(f"按短探针速度跑满每次 {limit.get('steps_per_run')} 步上限时，"
                     f"单次约 {_range(limit.get('per_run_seconds'), unit=' 秒')}，"
                     f"全部重复约 {_range(limit.get('total_seconds'), unit=' 秒')}。")
    reserves = [f'{label} {capacity[key] / 1024 ** 2:.2f} MiB'
                for key, label in (('ram_bytes', '训练进程内存'), ('vram_bytes', 'PyTorch 保留显存'))
                if capacity.get(key)]
    if reserves:
        notes.append(f"建议按探针峰值加 {capacity.get('headroom_fraction', 0):.0%} 余量预留"
                     + '、'.join(reserves) + '。')
    for field, label in (('minimum_vram_bytes', '显存'), ('minimum_ram_bytes', '内存')):
        if _number(estimate.get(field)):
            notes.append(f'{label}静态下界 {estimate[field] / 1024 ** 2:.3f} MiB（只计已知对象）。')
    if actual.get('elapsed_s'):
        pass  # This run already supplied the measurement the probe would estimate.
    elif probe.get('reason'):
        notes.append('短探针 ' + str(probe['reason']))
    else:
        notes.append('本次没有成功的训练步骤回执（步骤未执行、失败或用时不足一次采样），'
                     '因此没有逐步耗时与峰值收据；重跑同一冻结命令后，'
                     '单次耗时与内存峰值会直接取自 execution.steps 与进程树采样。')
    return {'id': 'resource', 'title': '5 · 资源评估体系（静态粗预估 + 本次运行实测）',
            'caption': '冻结命令运行后，单次耗时与内存峰值直接取本次回执；'
                       '未运行时只给最少算力参考与本机推荐策略。',
            'metrics': metrics, 'notes': notes}


def assessment_sections(view):
    """Return the five sections for a view model, omitting what has no evidence."""
    view = view if isinstance(view, dict) else {}
    analysis = view.get('reproducibility_analysis') or {}
    resources = view.get('resource_assessment') or {}
    sections = [section for section in (
        _comparison(view), _gap(analysis),
        _tuning(view.get('adaptive_optimization') or {}, resources, view),
        _score(analysis), _resource(resources, analysis)) if section]
    if not analysis and view.get('metrics'):
        sections.insert(1, {'id': 'gap',
                            'title': '2 · 隐性实验缺口（论文高估多少 / 省略了哪些设置）',
                            'caption': '本次结果没有写入冻结评分配置（reproducibility_analysis_config），'
                                       '因此缺口、高估与评分未生成；重新运行后会随本次改动自动生成。',
                            'metrics': [], 'notes': []})
    return sections


def _metric_rows(st_module, metrics):
    for start in range(0, len(metrics), 4):
        columns = st_module.columns(min(4, len(metrics) - start))
        for column, (label, value) in zip(columns, metrics[start:start + 4]):
            column.metric(label, value)


def render_assessment_panels(result, *, st_module=None):
    """Render the five assessments above the Markdown report; no new verdicts."""
    if st_module is None:
        import streamlit as st_module
    from frontend.display_text import display_text
    sections = assessment_sections(report_view(result))
    for section in sections:
        st_module.markdown(f"#### {section['title']}")
        if section.get('caption'):
            st_module.caption(section['caption'])
        if section.get('metrics'):
            _metric_rows(st_module, section['metrics'])
        for bar in section.get('bars') or []:
            st_module.caption(bar['label'])
            st_module.progress(bar['ratio'])
        table = section.get('table')
        if table and table.get('rows'):
            st_module.dataframe([dict(zip(table['columns'], row)) for row in table['rows']],
                                use_container_width=True, hide_index=True)
        for note in section.get('notes') or []:
            st_module.caption(display_text(note).strip())
    return sections
