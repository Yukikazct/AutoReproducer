"""Render the saved resource and reproduction assessments."""
import re

from src.assessment_reasons import (check_reason, coverage_gap, detail,
                                    paired_display)
from src.reproducibility_analysis import FACTORS, metric_label


ASSESSMENT_START = '<!-- autoreproducer-assessment:start -->'
ASSESSMENT_END = '<!-- autoreproducer-assessment:end -->'


def _text(value):
    line = ' '.join(str(value if value is not None else '待核对').split())
    return re.sub(r'([\\*_|<>#\[\]\x60])', r'\\\1', line)[:600]


def _range(values, divisor=1, unit='', digits=2):
    if isinstance(values, list) and len(values) == 2:
        return f'{values[0] / divisor:.{digits}f}–{values[1] / divisor:.{digits}f}{unit}'
    return '待估'


def _requested_line(assessment):
    """Echo only the options this request actually asked for, never the defaults."""
    options = assessment.get('options') or {}
    mode = options.get('mode')
    if mode not in ('run', 'assess', 'explore'):
        return ''
    explore = mode == 'explore'
    requested = {'run': [], 'assess': ['仅评估资源'], 'explore': ['按预算验证候选']}[mode]
    if explore and options.get('budget_seconds'):
        requested.append(f"时间预算 {_text(options['budget_seconds'])} 秒")
    if explore and options.get('max_candidates'):
        requested.append(f"候选上限 {_text(options['max_candidates'])} 个")
    if options.get('probe'):
        requested.append('运行短程资源探针')
    if options.get('vram_mib'):
        requested.append(f"显存上限 {_text(options['vram_mib'])} MiB")
    return '- 本次请求 ' + '，'.join(requested) if requested else ''


def _time_lines(assessment):
    """Quote the run's own measurements first, then any remaining projection."""
    estimate = assessment.get('estimate') or {}
    actual = assessment.get('actual') if isinstance(assessment.get('actual'), dict) else {}
    projection = ('- 原协议每轮 ' + _range(estimate.get('per_epoch_seconds'), unit=' 秒', digits=3) +
                  '，单次 ' + _range(estimate.get('per_run_seconds'), unit=' 秒') + '，总耗时 ' +
                  _range(estimate.get('total_seconds'), unit=' 秒'))
    lines = []
    if any(estimate.get(key) for key in ('per_epoch_seconds', 'per_run_seconds', 'total_seconds', 'at_step_limit')):
        lines.append(projection)
    if actual.get('elapsed_s'):
        detail = f"，共 {actual['steps']} 步" if actual.get('steps') else ''
        if actual.get('runs', 1) > 1:
            detail += f"，覆盖 {actual['runs']} 次重复，单次约 {actual['per_run_seconds']:.2f} 秒"
        if actual.get('step_ids'):
            detail += '，实测步骤 ' + '、'.join(map(str, actual['step_ids']))
        lines.append(f"- 本次完整运行实测耗时 {actual['elapsed_s']:.2f} 秒{detail}"
                      '（逐步计时来自 execution.steps）')
    elif not lines:
        lines.append(projection)
    if actual.get('peak_ram_bytes') or actual.get('peak_vram_bytes'):
        peaks = []
        if actual.get('peak_ram_bytes'):
            peaks.append(f"进程峰值内存 {actual['peak_ram_bytes'] / 1024**2:.2f} MiB")
        if actual.get('peak_vram_bytes'):
            peaks.append(f"峰值显存 {actual['peak_vram_bytes'] / 1024**2:.2f} MiB")
        missing = [label for field, label in (('peak_ram_bytes', '内存'), ('peak_vram_bytes', '显存'))
                   if not actual.get(field)]
        notes = []
        if missing and str(assessment.get('device') or '').casefold() == 'cpu' and '显存' in missing:
            missing.remove('显存')
            notes.append('本次在 CPU 上执行，显存不适用')
        if missing:
            notes.append('、'.join(missing) + '未采到读数')
        lines.append('- 本次实测' + '，'.join(peaks) + '（按秒采样训练进程树取最大值）'
                     + ('；' + '；'.join(notes) if notes else ''))
    else:
        measurement = actual.get('measurement') if isinstance(actual.get('measurement'), dict) else {}
        if actual:
            reason = measurement.get('reason') or measurement.get('vram_reason') or '采样未取得读数'
            lines.append('- 本次运行未采到内存峰值读数：' + _text(reason))
        else:
            lines.append('- 峰值显存 ' + _range(estimate.get('peak_vram_bytes'), 1024**2, ' MiB') +
                         '，峰值进程内存 ' + _range(estimate.get('peak_ram_bytes'), 1024**2, ' MiB'))
    return lines


def _resource_lines(assessment):
    estimate = assessment['estimate']
    host = assessment['host']
    probe = assessment['probe']
    recommendation = assessment['recommendation']
    gpus = []
    for gpu in host.get('gpus', []):
        details = [f"显存总量 {gpu['total_bytes'] / 1024**2:.0f} MiB，可用 {gpu['free_bytes'] / 1024**2:.0f} MiB"]
        if gpu.get('cuda_compute_capability'):
            details.append('CUDA 计算能力版本 ' + _text(gpu['cuda_compute_capability']))
        if gpu.get('max_sm_clock_mhz'):
            details.append(f"驱动报告的 SM 最高时钟 {gpu['max_sm_clock_mhz']} MHz")
        gpus.append(f"{_text(gpu['name'])}（{'，'.join(details)}）")
    lines = ['## 资源评估', '']
    requested = _requested_line(assessment)
    if requested:
        lines.append(requested)
    lines += ['- 设备要求 ' + _text(assessment.get('device')),
             '- 本机 CPU 逻辑核数 ' + _text(host.get('logical_cpus')) +
             (f"，可用内存 {host['available_ram_bytes'] / 1024**3:.1f} GiB" if host.get('available_ram_bytes') else ''),
             '- NVIDIA GPU ' + ('、'.join(gpus) or ('当前无可见设备' if host.get('gpu_status') == 'none' else '状态待核对')),
             '- 估算方式 ' + {'calibrated': '静态配置与实测训练步校准',
                            'measured_prefix': '已测训练前缀，完整步数待核对',
                            'measured_run': '本次作者训练完整运行实测'}.get(
                                 assessment['method'], '冻结配置静态估算')]
    lines += _time_lines(assessment)
    lines.append('- ' + _text(recommendation.get('reason')))
    throughput = probe.get('update_throughput')
    if throughput:
        lines.append(f"- 本次短探针跳过首步后共 {throughput['observed_updates']} 步，平均 "
                     f"{throughput['average_updates_per_second']:.3g} 步/秒，最快单步折合 "
                     f"{throughput['fastest_updates_per_second']:.3g} 步/秒。")
        measurement = probe.get('measurement') or {}
        if measurement.get('steps') and probe.get('elapsed_s') is not None:
            lines.append(f"- 短探针执行耗时 {probe['elapsed_s']:.2f} 秒，包含 {measurement['steps']} 次实际更新。")
        for field, label in (('peak_ram_bytes', '训练进程内存'), ('peak_vram_bytes', 'PyTorch 保留显存'),
                             ('peak_vram_allocated_bytes', 'PyTorch 已分配显存')):
            value = measurement.get(field)
            if type(value) is int and value > 0:
                lines.append(f"- 短探针实测{label}峰值 {value / 1024**2:.2f} MiB")
    if assessment['method'] == 'calibrated':
        lines.append('- 耗时区间包含训练进程启动及收尾。显存按 PyTorch 分配器保留量计，内存按训练进程峰值计。')
    limit = estimate.get('at_step_limit')
    if limit:
        budget = f"单次约 {_range(limit['per_run_seconds'], unit=' 秒')}"
        if limit.get('total_seconds'):
            budget += f"，全部重复实验约 {_range(limit['total_seconds'], unit=' 秒')}"
        lines.append(f"- 按短探针速度跑满每次 {limit['steps_per_run']} 步上限时，{budget}。"
                     "实际耗时取决于停止条件和后续训练速度。")
    capacity = recommendation.get('probe_capacity')
    if capacity:
        reserves = [f"{label} {capacity[key] / 1024**2:.2f} MiB"
                    for key, label in (('ram_bytes', '训练进程内存'), ('vram_bytes', 'PyTorch 保留显存'))
                    if capacity.get(key)]
        lines.append(f"- 按探针峰值加 {capacity['headroom_fraction']:.0%} 余量，建议为相同训练阶段预留"
                     + '、'.join(reserves) + "。其他进程、CUDA 上下文及后续训练阶段的额外需求须另计。")
    for field, label in (('minimum_vram_bytes', '显存'), ('minimum_ram_bytes', '内存')):
        if estimate.get(field):
            lines.append(f'- {label}静态下界 {estimate[field] / 1024**2:.3f} MiB（只计已知对象）')
    labels = {'batch_size': '批量', 'steps': '训练步数', 'max_steps': '每次训练步数上限',
              'updates_per_epoch': '每个已执行轮次的优化器更新数',
              'epochs': '轮数', 'max_epochs': '每次训练轮数上限', 'repetitions': '重复次数',
              'training_samples': '训练样本数'}
    loop_source = (assessment.get('workload', {}).get('updates_per_epoch') or {}).get('source') or {}
    if loop_source.get('stop_guard_lines'):
        labels['epochs'] = '声明的轮数上限'
        actual = assessment.get('actual') or {}
        if actual.get('elapsed_s'):
            lines.append('- 作者循环在每次训练前检查停止条件；本次已按冻结命令实跑到自然结束，'
                         f"整次训练实测耗时 {actual['elapsed_s']:.2f} 秒。")
        else:
            lines.append('- 作者循环在每次训练前检查停止条件；本次没有训练执行回执，未测实际轮数与耗时。')
    for key, fact in assessment.get('workload', {}).items():
        source = fact.get('source') or {}
        if source.get('kind') == 'frozen_tensor_shape':
            bound = source['tensor_shape_binding']
            locator = f"{source['path']}，{bound['path']} 中 {bound['tensor_key']}.shape[{bound['axis']}]"
        elif source.get('kind') == 'frozen_epoch_loop':
            locator = (f"{source['path']}:{source['line']}，轮数上限见第 {source['epoch_limit_line']} 行，"
                       f"训练调用见第 {source['train_call_line']} 行，更新见第 {source['optimizer_step_line']} 行")
            if source.get('epoch_argv'):
                locator += '，命令指定 ' + ' '.join(source['epoch_argv'])
        elif source.get('kind') == 'frozen_capture':
            locator = f"冻结捕获协议 {source['field']}"
            if source.get('sources'):
                locator += '，' + '、'.join(f"{item['path']}:{item['line']}" for item in source['sources'])
        elif source.get('path'):
            locator = f"{source['path']}:{source['line']}（声明默认值）"
        elif source.get('step'):
            locator = f"冻结命令 {source['step']}"
        else:
            locator = '冻结预设'
        lines.append(f"- {labels.get(key, key)} {fact['value']}，依据 {_text(locator)}")
    if estimate.get('steps_per_epoch') and estimate.get('steps_per_run'):
        lines.append(f"- 按冻结配置估算，每轮 {estimate['steps_per_epoch']} 步，单次运行 {estimate['steps_per_run']} 步。")
    if probe.get('reason'):
        lines.append('- 短探针 ' + _text(probe['reason']))
    if recommendation.get('strategy'):
        lines.append('- 建议 ' + _text(recommendation['strategy']))
    if assessment.get('actual'):
        actual = assessment['actual']
        lines.append(f"- 完整基线实测 {actual['elapsed_s']:.2f} 秒 / {actual['steps']} 步")
    return [*lines, '']


def _location(source, refs):
    if not isinstance(source, str) or not source:
        return ''
    ref = refs.get(source, {})
    return '论文第 ' + str(ref['page']) + ' 页' if ref.get('page') else ref.get('path') or source


def _value(node, refs):
    if not node:
        return '待核对'
    location = _location(node.get('source'), refs)
    value = _text(node.get('value'))
    return value + ('（' + _text(location) + '）' if location else '')


def _paired_values(row):
    """Quote both values, noting when an output was recorded on another scale."""
    return tuple(_text(part) for part in paired_display(row))


def _series_lines(details):
    lines = []
    if details.get('range'):
        low, high = details['range']
        suffix = '%' if details['unit'] == 'percent' else ''
        unit = ' 个百分点' if details['unit'] in ('percent', 'fraction') else ''
        lines.append(f"  - {details['count']} 次独立复算的范围为 {low:.6g}{suffix}–{high:.6g}{suffix}，"
                     f"样本标准差为 {details['sample_std']:.4g}{unit}。"
                     f"其中 {details['below_reference_count']} 次表现低于论文参考值，达标判定采用协议规定的均值。")
    for key, label in (('split_description', '划分'), ('preprocessing', '预处理')):
        if details.get(key):
            lines.append(f"  - 冻结协议中的{label}说明　{_text(details[key])}")
    return lines


def _cross_setting_lines(tested, *, repeats=False):
    """Say which datasets were really run, and why a second one was not."""
    if len(tested) > 1:
        return ['- 跨数据集已实测：本次运行覆盖 ' + '、'.join(map(_text, tested)) + '。']
    scope = ('只声明并运行了 ' + _text(tested[0]) + ' 一个数据集') if tested else '只运行了一个数据集'
    tail = ('同数据集内的重复复算已按冻结协议实际执行。' if repeats
            else '本次只核对了单一数据集上的结果。')
    return ['- 跨数据集泛化未实跑：本次仓库与论文' + scope + '，没有第二数据集可重跑；' + tail]


def _generalization_lines(generalization):
    """Quote the repetitions that actually ran instead of promising an assessment."""
    repeated = generalization.get('repeated_runs') or {}
    tested = generalization.get('tested_settings') or []
    lines = []
    for row in repeated.get('metrics') or []:
        unit = ' 个百分点' if row.get('unit') in ('percent', 'fraction') else ''
        spread = (f"，样本标准差 {row['sample_std']:.4g}{unit}"
                  if row.get('sample_std') is not None else '')
        lines.append(f"- 泛化性实测：{_text(row.get('metric'))} 在 {row['count']} 次独立复算上为 "
                     f"{row['range'][0]:.6g}–{row['range'][1]:.6g}{unit}{spread}，数值来自本次真实运行的逐次输出。")
    if repeated:
        return lines + _cross_setting_lines(tested, repeats=True)
    if generalization.get('holdout_confirmation'):
        # The paired holdout already re-ran both seeds on the same dataset.
        return _cross_setting_lines(tested, repeats=True)
    return ['- 泛化性未展开：本次没有完成的多轮独立复算，也没有第二数据集的运行记录。'
            + ('本次对比覆盖 ' + '、'.join(map(_text, tested)) + '。' if tested else '')]


def _analysis_lines(analysis):
    lines = ['## 实验差距与设置缺口', '']
    status_labels = {'matched': '一致', 'different': '有差异', 'context_only': '已有描述，等价性待核对',
                     'unknown': '双方待核对', 'run_unknown': '本次运行待核对',
                     'paper_undocumented': '未核实论文设置'}
    for row in analysis['metrics']:
        if row['paper_value'] is None and row['actual_value'] is None:
            continue  # 没有任何证据时不生成指标行，避免占位文字被读成论文指标。
        scope = f"（{_text(row['scope'])}）" if row.get('scope') else ''
        paper_value, actual_value = _paired_values(row)
        lines.append(f"- **{_text(row['metric'])}**{scope}　论文 {paper_value} / 本次 {actual_value}")
        evidence = row.get('evidence') or {}
        locations = dict.fromkeys(_location(source, analysis['citations']) for source in evidence.get('paper', []))
        if paper_sources := '、'.join(_text(location) for location in locations if location):
            lines.append('  - 论文依据 ' + paper_sources)
        if actual_source := evidence.get('actual'):
            lines.append('  - 实测依据 ' + _text(actual_source))
        delta = row['difference']
        unit = ' 个百分点' if row['difference_unit'] == 'percentage_points' else ''
        if delta is not None:
            relative = (f"，相对偏差 {row['relative_difference']:+.2%}" if row['relative_difference'] is not None else '')
            qualifier = '（参考差值）' if row['comparability'] == 'reference_only' else ''
            lines.append(f'  - 实测减论文 {delta:+.6g}{unit}{relative}{qualifier}')
            if row.get('evidence_issue'):
                lines.append('  - ' + _text(row['evidence_issue']))
            elif row.get('conflicts'):
                lines.append('  - ' + '、'.join(row['conflicts']) + '的记录不一致，仅保留数值对照。')
            elif row.get('reference_shortfall'):
                lines.append(f"  - 论文相对高估 {row['reference_shortfall']:.6g}{unit}（设置或统计尚未核对，仅作参考）")
            elif row['shortfall']:
                lines.append(f"  - 论文相对高估 {row['shortfall']:.6g}{unit}（按指标方向判定）")
        series = row.get('repetitions')
        if series:
            lines += _series_lines(series)
        printed = row.get('printed_accuracy_series')
        if printed:
            low, high = printed['range_percent']
            lines.append(f"  - 作者逐次打印的 {printed['count']} 个准确率为 {low:.6g}%–{high:.6g}%，"
                         f"按这些舍入值计算的样本标准差约为 {printed['sample_std_pp']:.4g} 个百分点。"
                         "该统计来自训练日志，未独立重载模型。")
        variation = row.get('reported_variation') or {}
        for key, label in (('reference', '论文'), ('actual', '本次作者输出')):
            item = variation.get(key)
            if item:
                kind = {'standard_deviation': '标准差', 'standard_error': '标准误',
                        'bootstrap_confidence_interval': 'bootstrap 置信区间的 ± 幅度',
                        'confidence_interval': '置信区间的 ± 幅度',
                        'unspecified': '± 幅度（统计口径待核对）'}[item['kind']]
                level = f"{item['confidence_level']:g}% " if 'confidence_level' in item else ''
                spread_unit = ' 个百分点' if item['unit'] == 'percentage_points' else (
                    '' if item['unit'] == 'scalar' else ' ' + _text(item['unit']))
                lines.append(f"  - {label}的{level}{kind}为 {item['value']:.5g}{spread_unit}。")
        if 'gap_in_observed_sd' in variation:
            lines.append(f"  - 两个均值的绝对差相当于本次 {variation['observed_runs']} 次运行标准差的 "
                         f"{variation['gap_in_observed_sd']:.4g} 倍。")
        context = row.get('runtime_context') or {}
        if 'torch_cpu_seed' in context:
            seed = context['torch_cpu_seed']
            value = '观测到多个值' if seed == 'multiple' else str(seed)
            lines.append(f'  - 优化器更新时的 PyTorch CPU 默认生成器种子　{value}。其他随机源待核对。')
        if context.get('parameter_dtypes'):
            lines.append('  - 优化器参数类型　' + '、'.join(map(_text, context['parameter_dtypes']))
                         + '。混合精度和实际运算精度须另行核对。')
        for factor in row['factors']:
            if series and factor['field'] in ('preprocessing', 'split') and series.get(
                    'split_description' if factor['field'] == 'split' else 'preprocessing'):
                continue
            if series and factor['field'] == 'runs':
                lines.append(f"  - 重复次数 · 一致。冻结协议与独立复算均为 {series['count']} 次。")
                continue
            lines.append(f"  - {FACTORS[factor['field']]} · {status_labels[factor['status']]}。"
                         f"论文 {_value(factor['paper'], analysis['citations'])} / "
                         f"本次 {_value(factor['actual'], analysis['citations'])}")
    generalization = analysis['generalization']
    holdout = generalization.get('holdout_confirmation')
    if holdout:
        candidate = f"{_text(holdout['parameter'])} = {_text(holdout['value'])}"
        metric = _text(holdout['metric'])
        if holdout['status'] == 'threshold_met':
            lines.append(f'- 验证集候选 {candidate} 的 {metric} 提升在两个固定种子的留出集上均达到预设门槛。')
        else:
            seeds = '、'.join(map(str, holdout['seeds_below_threshold']))
            lines.append(f'- 验证集候选 {candidate} 的 {metric} 提升在种子 {seeds} 的留出集上未达到预设门槛。')
        spread = holdout.get('seed_spread')
        if spread:
            factor, unit = (100, ' 个百分点') if holdout['metric'] == 'accuracy' else (1, '')
            lines.append(f"- 两个种子间的留出 {metric} 绝对差，基线为 {spread['baseline'] * factor:.5g}{unit}，"
                         f"候选为 {spread['candidate'] * factor:.5g}{unit}。")
            if holdout.get('effect_reversed'):
                lines.append('- 这次参数调整在两个种子上的效果方向相反，提升未能稳定复现。')
    lines += _generalization_lines(generalization)
    score = analysis['score']
    lines += ['', '## 可复现性评分', '']
    if not score['coverage']:
        lines.append('- 尚无可评分证据（覆盖率 0%），本次不给分数或区间。')
    else:
        value = f"{score['value']:g}" if score['value'] is not None else _range(score['range'])
        lines.append(f"- {value} / 100，证据覆盖率 {score['coverage']:g}%")
    lines += ['- 规则版本 v1。可比指标按绝对相对偏差 5% 判定，论文参考值为零时按绝对差判定（容差为 0）。',
              '- 证据不足的评分项以 0–100 的可能范围计入区间。']
    labels = {'environment': '环境匹配', 'metrics': '指标偏差', 'code': '代码完整性'}
    rows = {metric_label(row): row for row in analysis.get('metrics') or []
            if isinstance(row, dict) and row.get('metric')}
    unknown, notes = [], []
    for key, dimension in score['dimensions'].items():
        if dimension['coverage']:
            lines.append(f"- {labels[key]}　权重 {dimension['weight']:g}，已得 {dimension['earned']:g} 分")
        else:  # 缺证据不等于判零，也不能隐藏各检查项的待核对状态。
            lines.append(f"- {labels[key]}　权重 {dimension['weight']:g}，本维度暂无评分证据")
        for check in dimension['checks']:
            if check['score'] is not None:
                result = '通过' if check['score'] else '未通过'
                lines.append(f"  - {_text(check['label'])} · {result}（权重 {check['weight']:g}）")
                continue
            unknown.append((key, check))
            # 每个待核对检查项都说明缺哪一侧，而不是只留一个占位词。
            reason = check_reason(check, rows)
            lines.append(f"  - {_text(check['label'])} · 待核对（权重 {check['weight']:g}）"
                         + (f"：{_text(detail(check, reason))}" if reason else ''))
    if score['coverage'] and unknown:
        notes.append(f"- 证据覆盖率 {score['coverage']:g}% 对应 {len(unknown)} 个待核对检查项；"
                     + '；'.join(coverage_gap(unknown)) + '。')
    return [*lines, *notes, '']


def assessment_lines(view):
    resources = view.get('resource_assessment') or {}
    analysis = view.get('reproducibility_analysis') or {}
    optimization = view.get('adaptive_optimization') or {}
    if not (resources or analysis or optimization):
        return []
    lines = [ASSESSMENT_START]
    if resources:
        lines += _resource_lines(resources)
    if analysis:
        lines += _analysis_lines(analysis)
    if optimization:
        plan = optimization.get('plan') or {}
        lines += ['## 算力感知调优', '', '- ' + _text(optimization.get('reason'))]
        if plan:
            lines.append(f"- 预算内候选 {plan['candidate_count']} 个，确认阶段预留 "
                         + (f"{plan['reserve_s']} 秒" if plan.get('reserve_s') is not None else '待估'))
            if plan.get('candidate_count') and plan.get('confirmation_evaluation_s') is not None:
                lines.append(f"- 上述预留按候选清单中耗时最长的一项估算，包含四次留出评估合计 "
                             f"{plan['confirmation_evaluation_s']:g} 秒。实际入选后按其训练成本重新核算。")
            for candidate in plan.get('candidates', []):
                lines.append(f"- {_text(candidate['parameter'])} = {_text(candidate['value'])}，"
                             f"预计 {candidate['estimate_s']} 秒")
        if optimization.get('baseline_elapsed_s') is not None:
            lines.append(f"- 探索基线实测 {optimization['baseline_elapsed_s']:.2f} 秒。")
        for check in optimization.get('budget_checks', []):
            if check['phase'] == 'candidate_training':
                action = f"候选 {check['candidate']} 预计 {check['estimate_s']} 秒"
            else:
                action = '配对确认'
            decision = '可启动' if check['admitted'] else '预算不足，跳过'
            lines.append(f"- {action}，剩余 {check['remaining_s']:.2f} 秒，"
                         f"确认需预留 {check['reserve_s']} 秒，{decision}。")
        for effect in analysis.get('factor_effects', []):
            lines.append(f"- 单因素变更 {_text(effect['parameter'])} = {_text(effect['value'])}。"
                         f"指标 {_text(effect['metric'])}，范围 {_text(effect['scope'])}。")
            for pair in effect['pairs']:
                lines.append(f"  - 种子 {pair['seed']}，候选减基线 {pair['difference']:+.6g}")
        lines.append('')
    return [*lines, ASSESSMENT_END, '']
