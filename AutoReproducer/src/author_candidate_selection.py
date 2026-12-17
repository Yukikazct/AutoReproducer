"""Select author-script candidates on validation data and confirm on two held-out seeds."""
from copy import deepcopy
import math
import time
from pathlib import Path

from filelock import FileLock

from src.artifact_io import write_json
from src.process_lifecycle import termination_signals


_TRAINING_START_MARGIN_S = 5


class InsufficientBudget(ValueError):
    """A stage cannot start while preserving the frozen reserve; no timeout occurred."""


def check_execution(execution):
    final = execution.get("final") or {}
    if any(row.get('cleanup_unconfirmed') or row.get('process_cleanup_confirmed') is False
           for row in (execution, final)):
        error = RuntimeError('探索实验的进程清理未确认')
        error.process_cleanup_confirmed = False
        error.execution = execution
        raise error
    if execution.get("cancelled") or final.get("cancelled"):
        interruption = KeyboardInterrupt("实验执行已取消")
        interruption.execution = execution
        raise interruption
    if final.get("timed_out") or final.get("exit_code") == 124:
        raise TimeoutError("实验执行达到时间预算")


def _measured_training_budget(plan, baseline_elapsed, candidate, winner):
    """Keep the frozen evaluation allowance and raise training costs when full trials are slower."""
    baseline_cost = plan['baseline_s']
    scale = max(1., baseline_elapsed / baseline_cost)
    candidate_cost = math.ceil(candidate['estimate_s'] * scale)
    winner_cost = winner['elapsed_s'] if winner else 0
    if 'confirmation_evaluation_s' in plan:
        if winner:
            winner_cost = max(winner_cost, math.ceil(winner['candidate']['estimate_s'] * scale))
        # A validation candidate can replace the current winner. Only one of
        # them needs a second-seed run, followed by all four frozen evaluations.
        reserve = (max(baseline_cost, baseline_elapsed) + max(candidate_cost, winner_cost)
                   + plan['confirmation_evaluation_s'])
        return candidate_cost, math.ceil(reserve)
    # Older frozen plans retained only the combined worst-case reserve.
    planned_max = max(option['estimate_s'] for option in plan['candidates'])
    extra_baseline = max(0., baseline_elapsed - baseline_cost)
    extra_candidate = max(0., max(candidate_cost, winner_cost) - planned_max)
    reserve = plan['reserve_s'] + math.ceil(extra_baseline + extra_candidate)
    return candidate_cost, reserve


@termination_signals()
def validate_candidates(data, request, started, adaptive, study):
    with FileLock(str(Path(data["run_dir"]) / ".optimization.lock"), timeout=0):
        return _validate_candidates(data, request, started, adaptive, study)


def _validate_candidates(data, request, started, adaptive, study):
    max_candidates, budget = request['max_candidates'], request['budget_seconds']
    reserve = adaptive['reserve_s']
    if adaptive.get('candidates') and 'confirmation_evaluation_s' in adaptive:
        cheapest = min(adaptive['candidates'], key=lambda item: item['estimate_s'])
        _, reserve = _measured_training_budget(adaptive, adaptive['baseline_s'], cheapest, None)
    result = {"mode": "validate", "optimized": False, "available": True, "requested": True,
              "status": "running", "trials": [], "suggestions": [], "confirmation": [], "confirmation_training": [],
              "study_sha256": study.contract_hash, "baseline_run_id": Path(data["run_dir"]).name,
              "budget_seconds": budget, "max_candidates": max_candidates, "reason": "优化实验进行中，尚未完成候选确认"}
    result['resource_plan'] = deepcopy(adaptive)
    # The caller retains the same object even when cancellation unwinds this stack.
    data["optimization"] = result
    def checkpoint(phase=None, label=None):
        if phase is not None:
            result.update(active_phase=phase, active_trial=label)
        result["budget_used_s"] = time.monotonic()-started
        write_json(Path(data["run_dir"]) / "optimization.json",result)
    def finish(status, reason):
        if status == "budget_insufficient":
            reason = (f"{reason}；剩余预算 {max(0, study.remaining()) / 60:.1f} 分钟，"
                      f"当前验证流程为确认阶段预留 {reserve / 60:g} 分钟。"
                      "已完成的基线结果已保留；候选尚未完成全部验证，不宣称已验证提升。")
        result.update(status=status,reason=reason)
        if status != "validated_gain":
            result["optimized"] = False
        for group in ("trials", "confirmation_training", "confirmation"):
            for row in result[group]:
                if row.get("status") == "running":
                    row["status"] = "timed_out" if status == "budget_exhausted" else status
        checkpoint()
        return result
    checkpoint("baseline", "baseline_2021")
    try:
        if study.remaining() <= 0:
            raise TimeoutError("优化总时间预算耗尽")
        if study.remaining() <= reserve:
            raise InsufficientBudget("剩余预算不足以预留确认阶段")
        baseline = study.train("baseline_2021", reserve_s=reserve)
        if baseline["status"] != "completed":
            return finish("failed","独立优化协议的实测基线失败")
        result["baseline"] = baseline["metrics"]
        checkpoint("advice")
        advice = {'status': 'suggested', 'source': 'measured_resource_budget',
                  'suggestions': deepcopy(adaptive['candidates'])}
        write_json(Path(data["run_dir"]) / "advice.json", advice)
        result["advice_path"] = "advice.json"
        result["suggestions"] = advice["suggestions"]
        checkpoint()
        best = None
        baseline_score = baseline["metrics"][study.metric]
        measured_plan = adaptive.get('baseline_s')
        if measured_plan:
            result['baseline_elapsed_s'] = baseline['elapsed_s']
            result['budget_checks'] = []
        for index, candidate in enumerate(result["suggestions"][:max_candidates],1):
            if study.remaining() <= 0:
                raise TimeoutError("优化总时间预算耗尽")
            estimate = candidate['estimate_s']
            remaining = study.remaining()
            if measured_plan:
                estimate, reserve = _measured_training_budget(adaptive, baseline['elapsed_s'], candidate, best)
            # Prune before starting one so an earlier winner can still be confirmed.
            estimate = max(estimate, _TRAINING_START_MARGIN_S)
            if measured_plan:
                result['budget_checks'].append({'phase': 'candidate_training', 'candidate': index,
                    'estimate_s': estimate, 'reserve_s': reserve, 'remaining_s': remaining,
                    'admitted': remaining > estimate + reserve})
            if remaining <= estimate + reserve:
                break
            # Every attempted candidate counts, including failures.
            label = f"candidate_{index}_2021"
            summary = {"candidate": index, "parameter": candidate["parameter"], "value": candidate["value"],
                       "run": f"trials/{label}", "status": "running"}
            result["trials"].append(summary)
            checkpoint("candidate_training", label)
            trial = study.train(label,candidate=candidate,reserve_s=reserve)
            candidate["status"] = "tested" if trial["status"] == "completed" else "failed"
            summary.update(status=trial["status"], metrics=trial.get("metrics"),
                           elapsed_s=trial["elapsed_s"], error=trial.get("error",""))
            if trial["status"] == "completed":
                score = trial["metrics"][study.metric]
                if study.direction*(score-baseline_score)>0 and (best is None or study.direction*(score-best["metrics"][study.metric])>0):
                    best = trial
            checkpoint()
        if best is None:
            if measured_plan and not result['trials'] and result['budget_checks']:
                raise InsufficientBudget("按本次基线实测耗时，剩余时间不足以同时完成候选训练和配对确认")
            completed = any(t["status"] == "completed" for t in result["trials"])
            return finish("tested_no_gain" if completed else "budget_insufficient" if not result["trials"] else "failed",
                          "没有候选在固定验证集超过实测基线，未使用留出集选优" if completed else "没有完成有效候选比较；保留失败记录")
        study.selection_closed = True
        result["selected_candidate"] = best["candidate"]
        write_json(Path(data["run_dir"]) / "selection.json", {"study_sha256": study.contract_hash,
                   "selected_run": best["label"], "metric": study.metric, "validation_value": best["metrics"][study.metric]})
        if measured_plan:
            _, reserve = _measured_training_budget(adaptive, baseline['elapsed_s'], best['candidate'], best)
            remaining = study.remaining()
            result['budget_checks'].append({'phase': 'confirmation_training', 'selected_run': best['label'],
                'reserve_s': reserve, 'remaining_s': remaining, 'admitted': remaining >= reserve})
            if remaining < reserve:
                raise InsufficientBudget("按已完成的基线和入选候选实测耗时，剩余时间不足以完成配对确认")
        for label,candidate in [("baseline_2022",None),("candidate_2022",best["candidate"])]:
            summary = {"label": label, "status": "running"}
            result["confirmation_training"].append(summary)
            checkpoint("confirmation_training", label)
            trained = study.train(label,seed=2022,candidate=candidate)
            summary.update(status=trained["status"], metrics=trained.get("metrics"))
            checkpoint()
            if trained["status"] != "completed":
                return finish("confirmation_failed","第二种子完整训练失败；没有已验证提升")
        for seed,base_label,best_label in [(2021,"baseline_2021",best["label"]),(2022,"baseline_2022","candidate_2022")]:
            confirmation = {"seed": seed,"metric": study.metric,"status": "running"}
            result["confirmation"].append(confirmation)
            checkpoint("holdout", base_label)
            base_value = study.holdout(base_label)
            confirmation["baseline"] = base_value
            checkpoint("holdout", best_label)
            candidate_value = study.holdout(best_label)
            passed = 0 <= base_value < candidate_value <= 1
            confirmation.update(status="completed", candidate=candidate_value, **{"pass": passed})
            checkpoint()
        result["optimized"] = all(row["pass"] for row in result["confirmation"])
        if result["optimized"]:
            best["candidate"]["status"] = "validated_gain"
        return finish("validated_gain" if result["optimized"] else "tested_no_gain",
                      "两种子留出结果均达到事前门槛" if result["optimized"] else "验证集候选未在两种子留出确认中达到事前门槛")
    except (KeyboardInterrupt, SystemExit):
        for group in ("trials", "confirmation_training", "confirmation"):
            for row in result[group]:
                if row.get("status") == "running":
                    row["status"] = "interrupted"
        finish("interrupted","实验已中断，保留已完成候选及确认记录，不宣称已验证提升")
        raise
    except InsufficientBudget as exc:
        return finish("budget_insufficient",str(exc))
    except TimeoutError:
        for group in ("trials", "confirmation_training", "confirmation"):
            for row in result[group]:
                if row.get("status") == "running":
                    row["status"] = "timed_out"
        return finish("budget_exhausted","预算耗尽，保留已完成记录，不宣称已验证提升")
    except RuntimeError as exc:
        if getattr(exc, 'process_cleanup_confirmed', True) is False:
            finish('cleanup_unconfirmed', '探索子进程清理未确认；已保存完成的记录。')
            raise
        return finish('failed', str(exc))
    except (ValueError, OSError, KeyError) as exc:
        return finish("failed",str(exc))
