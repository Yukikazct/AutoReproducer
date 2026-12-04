"""Render the saved resource and reproduction assessments."""
import re

from src.reproducibility_analysis import FACTORS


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
                            'measured_prefix': '已测训练前缀，完整步数待核对'}.get(assessment['method'], '冻结配置静态估算'),
             '- 原协议每轮 ' + _range(estimate.get('per_epoch_seconds'), unit=' 秒', digits=3) +
             '，单次 ' + _range(estimate.get('per_run_seconds'), unit=' 秒') + '，总耗时 ' +
             _range(estimate.get('total_seconds'), unit=' 秒'),
             '- 峰值显存 ' + _range(estimate.get('peak_vram_bytes'), 1024**2, ' MiB') +
             '，峰值进程内存 ' + _range(estimate.get('peak_ram_bytes'), 1024**2, ' MiB'),
             '- ' + _text(recommendation.get('reason'))]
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
    for field, label in (('minimum_vram_bytes', '显存'), ('minimum_ram_bytes', '内存')):
        if estimate.get(field):
            lines.append(f'- {label}静态下界 {estimate[field] / 1024**2:.3f} MiB（只计已知对象）')
    labels = {'batch_size': '批量', 'steps': '训练步数', 'max_steps': '每次训练步数上限',
              'updates_per_epoch': '每个已执行轮次的优化器更新数',
              'epochs': '轮数', 'repetitions': '重复次数',
              'training_samples': '训练样本数'}
    loop_source = (assessment.get('workload', {}).get('updates_per_epoch') or {}).get('source') or {}
    if loop_source.get('stop_guard_lines'):
        labels['epochs'] = '声明的轮数上限'
        lines.append('- 作者循环在每次训练前检查停止条件，实际轮数与整次耗时待定。')
    for key, fact in assessment.get('workload', {}).items():
        source = fact.get('source') or {}
        if source.get('kind') == 'frozen_tensor_shape':
            bound = source['tensor_shape_binding']
            locator = f"{source['path']}，{bound['path']} 中 {bound['tensor_key']}.shape[{bound['axis']}]"
        elif source.get('kind') == 'frozen_epoch_loop':
            locator = (f"{source['path']}:{source['line']}，轮数上限见第 {source['epoch_limit_line']} 行，"
                       f"训练调用见第 {source['train_call_line']} 行，更新见第 {source['optimizer_step_line']} 行")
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


def _analysis_lines(analysis):
    lines = ['## 实验差距与设置缺口', '']
    status_labels = {'matched': '一致', 'different': '有差异', 'context_only': '已有描述，等价性待核对',
                     'unknown': '双方待核对', 'run_unknown': '本次运行待核对',
                     'paper_undocumented': '所引论文材料未交代'}
    for row in analysis['metrics']:
        if row['paper_value'] is None and row['actual_value'] is None:
            continue  # 没有任何证据时不生成指标行，避免占位文字被读成论文指标。
        scope = f"（{_text(row['scope'])}）" if row.get('scope') else ''
        lines.append(f"- **{_text(row['metric'])}**{scope}　论文 {_text(row['paper_value'])} / 本次 {_text(row['actual_value'])}")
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
            if row['comparability'] == 'reference_only':
                overstate = -delta if row['direction'] == 'higher' else delta if row['direction'] == 'lower' else 0
                if overstate > 0:
                    lines.append(f'  - 论文相对高估 {overstate:.6g}{unit}（设置或统计尚未核对，仅作参考）')
            elif row['shortfall']:
                lines.append(f"  - 论文相对高估 {row['shortfall']:.6g}{unit}（按指标方向判定）")
        for factor in row['factors']:
            lines.append(f"  - {FACTORS[factor['field']]} · {status_labels[factor['status']]}。"
                         f"论文 {_value(factor['paper'], analysis['citations'])} / "
                         f"本次 {_value(factor['actual'], analysis['citations'])}")
    generalization = analysis['generalization']
    holdout = generalization.get('holdout_confirmation')
    tested = generalization['tested_settings']
    if holdout:
        candidate = f"{_text(holdout['parameter'])} = {_text(holdout['value'])}"
        metric = _text(holdout['metric'])
        if holdout['status'] == 'threshold_met':
            lines.append(f'- 验证集候选 {candidate} 的 {metric} 提升在两个固定种子的留出集上均达到预设门槛。')
        else:
            seeds = '、'.join(map(str, holdout['seeds_below_threshold']))
            lines.append(f'- 验证集候选 {candidate} 的 {metric} 提升在种子 {seeds} 的留出集上未达到预设门槛。')
        lines.append('- 跨数据集泛化性待评估。')
    else:
        lines.append('- 泛化性待评估。' + ('本次对比覆盖 ' + '、'.join(map(_text, tested)) + '。' if tested else ''))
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
    for key, dimension in score['dimensions'].items():
        if dimension['coverage']:
            lines.append(f"- {labels[key]}　权重 {dimension['weight']:g}，已得 {dimension['earned']:g} 分")
        else:  # 缺证据不等于判零，也不能隐藏各检查项的待核对状态。
            lines.append(f"- {labels[key]}　权重 {dimension['weight']:g}，本维度暂无评分证据")
        for check in dimension['checks']:
            result = '待核对' if check['score'] is None else '通过' if check['score'] else '未通过'
            lines.append(f"  - {_text(check['label'])} · {result}（权重 {check['weight']:g}）")
    return [*lines, '']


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
            for candidate in plan.get('candidates', []):
                lines.append(f"- {_text(candidate['parameter'])} = {_text(candidate['value'])}，"
                             f"预计 {candidate['estimate_s']} 秒")
        for effect in analysis.get('factor_effects', []):
            lines.append(f"- 单因素变更 {_text(effect['parameter'])} = {_text(effect['value'])}。"
                         f"指标 {_text(effect['metric'])}，范围 {_text(effect['scope'])}。")
            for pair in effect['pairs']:
                lines.append(f"  - 种子 {pair['seed']}，候选减基线 {pair['difference']:+.6g}")
        lines.append('')
    return [*lines, ASSESSMENT_END, '']
