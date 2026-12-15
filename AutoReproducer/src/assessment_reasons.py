"""Explain why one recorded check or setting is still unscored.

The on-page panels and the downloadable Markdown report quote the same
reasoning, so it lives here instead of in either renderer. Missing evidence is
always named as missing; nothing here turns an absent record into a value.
"""
import math

from src.reproducibility_analysis import FACTORS, within_relative_tolerance

UNITS = {'percentage_points': ' 个百分点', 'fraction': '（比例）', 'percent': '%',
         'scalar': ''}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _plain(value):
    """Quote a stored value as recorded; an absent side stays visibly absent."""
    return '待核对' if value is None else str(value)


def recorded(value, unit=None, digits=6):
    """Format one recorded value; an absent value stays visibly absent."""
    if value is None:
        return '待核对'
    if isinstance(value, bool):
        return str(value)
    if _number(value):
        return f'{value:.{digits}g}' + UNITS.get(unit, '')
    return str(value)


def paired_display(row):
    """Keep the paper's scale beside an output recorded on another scale.

    ``81.0`` against ``0.81`` reads like a 100× error until the record's own
    unit is quoted, so a fraction-scale output is converted alongside it.
    """
    row = row if isinstance(row, dict) else {}
    paper, actual = row.get('paper_value'), row.get('actual_value')
    if (_number(paper) and _number(actual) and row.get('difference_unit') == 'percentage_points'
            and abs(paper) > 1 and 0 < abs(actual) <= 1):
        return _plain(paper), f'{_plain(actual)}（按小数记录，折合 {actual * 100:.4g}%）'
    return _plain(paper), _plain(actual)


def _field(factor, side):
    value = factor.get(side)
    return value if isinstance(value, dict) else {}


def _setting(factor, side):
    """Quote one recorded setting and keep an absent side visibly absent."""
    value = _field(factor, side).get('value')
    return str(value) if value not in (None, '') else '未记录'


def factor_reason(factor):
    """Say which side is missing for one setting instead of a bare 待核对."""
    factor = factor if isinstance(factor, dict) else {}
    field = FACTORS.get(factor.get('field'), factor.get('field'))
    paper, actual, state = _setting(factor, 'paper'), _setting(factor, 'actual'), factor.get('status')
    if state == 'paper_undocumented':
        return f'{field}：论文未记录，本次为 {actual}，无法配对'
    if state == 'run_unknown':
        return f'{field}：论文为 {paper}，本次运行未记录取值'
    if state == 'unknown':
        return f'{field}：论文与本次运行都未记录取值'
    if state == 'different':
        return f'{field}：论文 {paper} ≠ 本次 {actual}'
    if state == 'context_only':
        return f'{field}：两侧为 {paper} / 本次 {actual}，仅作背景对照'
    if state == 'matched':
        return f'{field}：两侧一致（{actual}），本项可记分'
    return ''


def _paired_blockers(metric):
    """Name the records the 5% rule still needs before it can be applied."""
    missing = []
    if metric.get('direction') not in ('higher', 'lower'):
        missing.append('指标方向（更高/更低）')
    if not _number(metric.get('relative_difference')) and metric.get('paper_value') not in (0, None):
        missing.append('相对偏差')
    return missing


def metric_reason(metric):
    """Explain an unscored metric, including the verdict its numbers would give."""
    metric = metric if isinstance(metric, dict) else {}
    unit, difference = metric.get('difference_unit'), metric.get('difference')
    relative = metric.get('relative_difference')
    if metric.get('comparability') == 'reference_only':
        text = (f'已记录差值 {recorded(difference, unit)}' if difference is not None
                else '差值未记录')
        if _number(relative):
            outcome = '会通过' if within_relative_tolerance(relative, .05) else '不会通过'
            return (text + f'、相对偏差 {relative:+.2%}；按 5% 容差直接判定{outcome}，'
                    '但可比性为“仅参考差值”，故不计分')
        return text + '；相对偏差未记录，无法按 5% 容差判定'
    if metric.get('comparability') == 'not_comparable':
        if metric.get('evidence_issue'):
            return str(metric['evidence_issue'])
        if metric.get('paper_value') is None and metric.get('actual_value') is None:
            return '论文与本次运行都未记录该指标取值'
        return '指标名称或统计口径不对应，不做数值判定'
    if metric.get('comparability') != 'comparable':
        return str(metric['evidence_issue']) if metric.get('evidence_issue') else ''
    if metric.get('evidence_issue'):
        return str(metric['evidence_issue'])
    if missing := _paired_blockers(metric):
        return '两侧已配对，但缺少' + '与'.join(missing) + '，无法套用 5% 容差'
    if metric.get('shortfall') is None:
        return ('两侧已配对，但本次运行未通过计分前置校验'
                '（执行完成、源码未改、设置与统计方式无冲突）')
    return '两侧已配对且偏差已记录，但本次未落出容差判定结果'


def _receipt_names(check):
    """Name the record fields a code check reads; their emptiness is the reason."""
    evidence = (check or {}).get('evidence')
    if isinstance(evidence, list) and evidence and all(
            isinstance(item, str) and item.split('.')[0] in ('execution', 'validation',
                                                            'repository', 'optimization')
            for item in evidence):
        return '、'.join(evidence)
    return ''


def check_reason(check, rows):
    """Prefer the metric row a metrics check was built from, else its settings."""
    check = check if isinstance(check, dict) else {}
    row = (rows or {}).get(check.get('label'))
    if row is not None:
        return (metric_reason(row) or
                f"{check.get('label')}：指标行未记录可比性判定，无法说明未计分原因")
    reasons = [note for note in dict.fromkeys(
        factor_reason(item) for item in check.get('evidence') or []
        if isinstance(item, dict) and item.get('field')) if note]
    if reasons:
        return '；'.join(reasons)
    label = str(check.get('label') or '')
    # An environment check keeps only settings with at least one recorded side,
    # so an empty evidence list means neither side was ever recorded.
    if not check.get('evidence') and label in FACTORS.values():
        return f'{label}：论文与本次运行都未记录取值'
    if receipt := _receipt_names(check):
        return f'本次运行未在这些记录里留下可判定的结论（{receipt}）'
    return ''


def detail(check, reason):
    """Drop a repeated check name from a reason that already opens with it."""
    label, text = str((check or {}).get('label') or ''), str(reason or '')
    return text[len(label) + 1:] if label and text.startswith(label + '：') else text


def labelled(check, reason):
    """Name the check a reason belongs to; one note often lists several."""
    label = str((check or {}).get('label') or '')
    if not label or not reason or str(reason).startswith(label):
        return reason
    return f'{label}：{reason}'


def coverage_gap(unknown):
    """Name the records that would turn unknown checks into scored ones."""
    needed = []
    for dimension, check in unknown:
        if dimension == 'environment':
            text = f"补齐{(check or {}).get('label')}的论文取值或本次运行记录"
        elif dimension == 'metrics':
            text = '补齐指标的方向、参考值与统计方式核验，使“仅参考差值”的行转为可比较'
        else:
            text = f"补齐{(check or {}).get('label')}的收据"
        if text not in needed:
            needed.append(text)
    return needed


def scope_label(row):
    """`accuracy（cora · 测试集）`: the metric plus the scope it was recorded in."""
    name = (row or {}).get('metric') or '论文指标'
    scope = (row or {}).get('scope')
    return f'{name}（{scope}）' if scope else str(name)
