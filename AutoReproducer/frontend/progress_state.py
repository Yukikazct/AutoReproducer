"""Progress state and explicit completion gates (stdlib only)."""
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROGRESS_VIEW_VERSION = 6
INSTALLATION_HISTORY_LIMIT = 40
INSTALLATION_LIMIT = 10


COMPLETION_RULES = {
    "prepare_runtime": "兼容解释器与应用依赖检查通过，交接结果已返回",
    "prepare_repository": "固定源码、数据及执行计划已准备并完成完整性校验",
    "assess_resources": "已记录静态估算，以及所选短程探针的测量结果或跳过原因",
    "adaptive_optimization": "参数探索和留出确认已结束，或已记录无法完成的原因",
    "prepare_environment": "依赖安装返回结果，准备进程已退出并清理",
    "prepare_dependencies": "隔离依赖安装返回结果，安装进程已退出并清理",
    "execute_repository": "本轮全部必需步骤返回结果，执行进程已退出并清理",
    "finish_execution": "作者命令已返回退出状态，全部所属执行进程已退出并清理",
    "execute_code": "本轮执行及修复步骤返回结果，执行进程已退出并清理",
    "verify_protocol": "本轮协议、产物与独立指标核验返回结果",
    "compare_author_claims": "作者输出与论文宣称对比已返回结果，或明确记录无法配对的原因",
    "assess_reproduction": "AI 已结合实际指标、论文结果和合理误差给出判断，或明确记录无法判断的原因",
    "method_advice": "建议、候选训练和所需确认返回最终结果，全部所属执行已退出并清理",
    "generate_report": "报告内容已生成，生成结果已返回",
}


def completion_rule(identifier):
    if identifier.startswith(("review_", "analyze_", "verify_")):
        return COMPLETION_RULES.get(identifier, "本阶段分析或核验已返回明确结果")
    return COMPLETION_RULES.get(identifier, "负责人已返回本阶段结果，全部所属执行已退出并清理")


def task_duration_seconds(snapshot):
    """Measure across worker boundaries, including preparation and final cleanup."""
    try:
        start = datetime.fromisoformat(snapshot["started_at"])
        end = (datetime.now(start.tzinfo) if snapshot["running"]
               else datetime.fromisoformat(snapshot["finished_at"]))
        return round((end - start).total_seconds(), 1) if end >= start else None
    except (KeyError, TypeError, ValueError):
        return None


def read_progress_snapshot(path: str, *, include_pending_result: bool = False) -> Dict[str, Any]:
    """读取并聚合进度文件为前端渲染视图（不可用时返回空视图）。"""
    p = Path(path)
    view: Dict[str, Any] = {
        "state": "INIT", "agent_status": {}, "logs": [],
        "result": None, "done": False, "error": None,
        "running": True, "started_at": "", "finished_at": "", "updated_at": "",
        "execution_output": "", "repository_step": "",
        "execution_context": {}, "repository_step_label": "",
        "active_executions": [],
        "pipeline_stages": [],
        "environment_preparation": {},
        "active_runs": [], "finalization_pending": False,
        "active_workers": [],
        "completion_blockers": [],
        "title_resolution": {},
        "pdf_resolution": {},
        "activities": [],
        "dependency_installations": [],
        "agent_messages": [],
    }
    stages: Dict[str, Dict[str, Any]] = {}
    stage_order: List[str] = []
    legacy_latest: Dict[tuple, str] = {}
    has_plan = False
    legacy_repository = False
    execution_numbers: Dict[str, int] = {}
    executions: Dict[tuple, Dict[str, Any]] = {}
    runs: Dict[str, Dict[str, Any]] = {}
    workers: Dict[str, Dict[str, Any]] = {}
    installations: Dict[str, Dict[str, Any]] = {}
    run_end_order = {}
    worker_end_order = {}
    step_end_order = {}
    event_sequence = 0
    terminal_request = None
    result_checkpoint = None
    output_key = None
    labeled_output = False

    def installation_history(row, event):
        entry = {key: row.get(key, "") for key in ("status", "phase", "package", "source_domain", "message")}
        history = row.setdefault("history", [])
        if not history or any(history[-1].get(key) != value for key, value in entry.items()):
            history.append({"at": event.get("at", ""), **entry})
            del history[:-INSTALLATION_HISTORY_LIMIT]

    def update_installation(event):
        identifier, status = event.get("installation_id"), event.get("status")
        if (not view["running"] or not isinstance(identifier, str) or not identifier
                or len(identifier) > 128 or status not in {"running", "success", "error", "cancelled"}):
            return
        previous = installations.get(identifier, {})
        execution_id = event.get("execution_id", previous.get("execution_id", ""))
        execution_id = execution_id if isinstance(execution_id, str) else ""
        if (previous.get("status") not in {None, "running"}
                or runs.get(execution_id, {}).get("status") in {"success", "error", "interrupted"}):
            return  # A delayed pulse cannot reopen an installation or its owner.
        row = {**previous, "installation_id": identifier, "execution_id": execution_id,
               "status": status, "at": event.get("at", "")}
        for key in ("phase", "package", "source_domain", "message"):
            if key in event:
                value = event[key]
                row[key] = value[:1000 if key == "message" else 200] if isinstance(value, str) else ""
        for key in ("downloaded_bytes", "total_bytes", "download_speed_bps", "elapsed_s", "timeout_s", "last_activity_at"):
            if key in event:
                value = event[key]
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
                if key in {"downloaded_bytes", "total_bytes"}:
                    valid = valid and type(value) is int
                row[key] = value if valid else None
        installation_history(row, event)
        installations[identifier] = row
        while len(installations) > INSTALLATION_LIMIT:
            installations.pop(next(iter(installations)))

    def finish_installations(event, execution_id=None, *, failed=False):
        for row in installations.values():
            if row["status"] != "running" or (execution_id is not None and row["execution_id"] != execution_id):
                continue
            # Owner termination ends live display, but does not prove that an
            # installer whose final event is missing succeeded or itself failed.
            row.update(status="interrupted" if failed else "unconfirmed", at=event.get("at", ""),
                       message="所属任务已结束，未收到安装完成结果")
            installation_history(row, event)

    def execution_context(event: Dict[str, Any]) -> Dict[str, Any]:
        identifier = event.get("execution_id")
        identifier = identifier if isinstance(identifier, str) else ""
        index = event.get("step_index")
        index = index if type(index) is int and index > 0 else None
        previous = executions.get((identifier, index if identifier else None), {})
        step_id = event.get("step_id", previous.get("step_id", ""))
        step_id = step_id if isinstance(step_id, str) else ""
        count = event.get("step_count", previous.get("step_count"))
        count = count if type(count) is int and count > 0 and (index is None or count >= index) else None
        number = None
        label = "代码执行"
        if identifier:
            number = execution_numbers.setdefault(identifier, len(execution_numbers) + 1)
            label += f" · 第 {number} 轮"
            if index is not None:
                label += f" · 步骤 {index}" + (f"/{count}" if count is not None else "")
        elif step_id:
            label += " · " + step_id
        return {"execution_id": identifier, "round_number": number, "step_id": step_id,
                "step_index": index, "step_count": count, "label": label,
                "phase_id": event.get("phase_id", previous.get(
                    "phase_id", runs.get(identifier, {}).get("phase_id", ""))),
                "status": event.get("status", previous.get("status", ""))}

    def output_boundary(context: Dict[str, Any]) -> None:
        nonlocal output_key, labeled_output
        identifier = context["execution_id"]
        key = (identifier, context["step_index"] if identifier else context["step_id"])
        # Pure legacy streams keep their original text. A mixed stream gets
        # an explicit anonymous boundary instead of borrowing a newer ID.
        if key != output_key and (identifier or labeled_output):
            view["execution_output"] = (view["execution_output"] + f"\n── {context['label']} ──\n")[-16000:]
        output_key = key
        labeled_output = labeled_output or bool(identifier)

    def apply_stage(identifier: str, event: Dict[str, Any]) -> bool:
        if identifier not in stages:
            stages[identifier] = {"id": identifier, "agent": event.get("agent", ""),
                                  "title": event.get("title", event.get("agent", identifier)),
                                  "description": event.get("description", ""), "status": "waiting"}
            stage_order.append(identifier)
        row = stages[identifier]
        status = event.get("status", "waiting")
        attempt, previous_attempt = event.get("attempt"), row.get("attempt", 1)
        newer_attempt = (type(attempt) is int and type(previous_attempt) is int
                         and attempt > previous_attempt)
        if (type(attempt) is int and type(previous_attempt) is int
                and attempt < previous_attempt):
            return False
        if row.get("_end_sequence") is not None:
            if status == row["status"] and not newer_attempt:
                return False
            if status == "running" and not newer_attempt:
                return False
            if (row["status"] in {"error", "interrupted"} and status == "success"
                    and not newer_attempt):
                return False
        if status == "running":
            # A bounded correction starts a fresh attempt on the same row.
            row.pop("reason", None)
            row.pop("outcome", None)
            if row.get("status") != "running" or newer_attempt:
                row["started_at"] = event.get("at", "")
                row.pop("finished_at", None)
        elif status in {"success", "error", "interrupted", "skipped", "blocked"}:
            row["finished_at"] = event.get("at", "")
        row["status"] = status
        row["_end_sequence"] = (event_sequence if status in {
            "success", "error", "interrupted", "skipped", "blocked"} else None)
        for key in ("agent", "state", "attempt", "calls", "reason", "outcome"):
            if key in event:
                row[key] = event[key]
        return True

    def activity(event, *, phase_id="", agent="", message="", status=""):
        if not message:
            return
        if not phase_id:
            phase_id = next((identifier for identifier in reversed(stage_order)
                             if stages[identifier].get("status") == "running"
                             and (not agent or stages[identifier].get("agent", "").endswith(agent))), "")
        if not phase_id:
            phase_id = next((identifier for identifier in reversed(stage_order)
                             if stages[identifier].get("status") == "running"), "")
        view["activities"].append({"at": event.get("at", ""), "phase_id": phase_id,
                                   "agent": agent, "status": status,
                                   "message": str(message)[-4000:]})
        del view["activities"][:-500]

    def record_scope(scopes, identifier, event, **fields):
        """A closed scope stays closed; failed outcomes cannot become success."""
        previous = scopes.get(identifier, {})
        status = event["status"]
        if previous.get("status") in {"success", "error", "interrupted"}:
            if (status in {"running", "success"}
                    or previous["status"] in {"error", "interrupted"}):
                return False
        previous_outcome = previous.get("reported_status", previous.get("status"))
        if status == "success" and previous_outcome in {"error", "interrupted"}:
            status = previous_outcome
        confirmed = (event.get("cleanup_confirmed", True) is not False
                     or previous.get("status") in {"success", "error", "interrupted"})
        scopes[identifier] = {**previous, **fields,
                              "status": "running" if status != "running" and not confirmed else status}
        if status != "running" and not confirmed:
            scopes[identifier]["reported_status"] = status
        elif status != "running":
            scopes[identifier].pop("reported_status", None)
        return True

    def finish_pending(reason: str, failed: bool) -> None:
        known_failure = any(row["status"] == "error" for row in stages.values())
        for row in stages.values():
            if row["status"] == "waiting":
                row.update(status="blocked", reason=reason)
            elif row["status"] == "running":
                # A pipeline-level failure cannot identify a second failed
                # phase when an explicit phase error is already available.
                # Running also means it started, so never label it unexecuted.
                row.update(status="error" if failed and not known_failure else "blocked",
                           reason="流水线已终止，本阶段未正常结束，未收到完成结果")
                agent = row.get("agent", "")
                if agent and view["agent_status"].get(agent) == "running":
                    view["agent_status"][agent] = row["status"]

    def blockers():
        # An invocation stays open between steps and while its owner cleans up.
        # Empty active-step lists cannot confirm completion of that invocation.
        return ([f"execution:{identifier}" for identifier, run in runs.items()
                 if run["status"] == "running"] +
                [f"worker:{identifier}" for identifier, worker in workers.items()
                 if worker["status"] == "running"] +
                [f"step:{identifier}:{index}" for (identifier, index), context in executions.items()
                 if context["status"] == "running" and runs.get(identifier, {}).get("status") == "running"])

    def finalize(event):
        nonlocal legacy_repository
        if event["type"] == "done":
            view["done"] = True
            view["result"] = event.get("result")
            failed_workers = [worker for worker in workers.values()
                              if worker["status"] in {"error", "interrupted"}]
            if failed_workers and (view["result"] or {}).get("state") != "ERROR":
                message = "后台工作进程未正常结束，不能确认流水线成功"
                view["result"] = {**(view["result"] or {}), "state": "ERROR", "error": message}
            legacy_repository = legacy_repository or bool(
                ((view["result"] or {}).get("data") or {}).get("experiment_spec"))
            view["state"] = (view["result"] or {}).get("state", view["state"]) or view["state"]
            failed = view["state"] == "ERROR"
            if failed:
                view["error"] = (view["result"] or {}).get("error", view["error"])
            finish_pending("上游阶段失败，本阶段未执行" if failed else
                           "流水线已结束，本阶段未执行", failed)
        else:
            view["error"] = event.get("error")
            view["state"] = "ERROR"
            if view["result"] is not None:
                view["result"] = {**view["result"], "state": "ERROR", "error": view["error"]}
            finish_pending("流水线异常终止，本阶段未执行", True)
        view["running"] = False
        view["finalization_pending"] = False
        finish_installations(event, failed=view["state"] == "ERROR")

    if not p.exists():
        return view
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return view
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if not view["started_at"]:
            view["started_at"] = ev.get("at", "")
        event_sequence += 1
        if etype == "agent_message":
            message = ev.get('message')
            if not isinstance(message, dict) or not all(
                    isinstance(message.get(key), str) and 0 < len(message[key]) <= 160
                    for key in ('id', 'sender', 'recipient', 'kind')):
                continue
            if not any(item['id'] == message['id'] for item in view['agent_messages']):
                # The producer already bounds and redacts messages. Keep this
                # display path bounded even when reading malformed JSONL.
                encoded = json.dumps(message, ensure_ascii=False)
                if len(encoded) <= 16384:
                    view['agent_messages'].append(message)
                    del view['agent_messages'][:-80]
        elif etype == "pipeline_plan":
            planned = ev.get("stages")
            if not isinstance(planned, list):
                continue
            has_plan = True
            planned_order = []
            for stage in planned:
                if not isinstance(stage, dict) or not isinstance(stage.get("id"), str):
                    continue
                identifier = stage["id"]
                if identifier in planned_order:
                    continue
                # select_experiment may already have finished before this
                # profile-specific plan is available; keep observed state.
                observed = stages.get(identifier, {})
                stages[identifier] = {**stage, **observed}
                stages[identifier].setdefault("status", "waiting")
                if not observed and stages[identifier]["status"] in {"success", "error", "interrupted", "blocked"}:
                    # A plan describes intended work; only its owner can report
                    # that work has returned. Explicit skips need no execution.
                    stages[identifier]["status"] = "waiting"
                for key in ("agent", "title", "description"):
                    if key in stage:
                        stages[identifier][key] = stage[key]
                planned_order.append(identifier)
            if "prepare_runtime" in stage_order and "prepare_runtime" not in planned_order:
                planned_order.insert(0, "prepare_runtime")
            stage_order = planned_order + [identifier for identifier in stage_order
                                           if identifier not in planned_order]
        elif etype == "state":
            if not view["running"]:
                continue
            agent = ev.get("agent", "")
            identifier = ev.get("phase_id")
            if identifier:
                if not apply_stage(identifier, ev):
                    continue
            elif agent and not has_plan and ev.get("status") != "waiting":
                # Historical files have no phase IDs. Preserve event
                # order and each running-after-terminal occurrence,
                # rather than pretending that role cards are stages.
                pair = (ev.get("state", ""), agent)
                identifier = legacy_latest.get(pair)
                previous = stages.get(identifier, {}) if identifier else {}
                if not identifier or (ev.get("status") == "running" and
                                      previous.get("status") in {"success", "error", "skipped", "blocked"}):
                    identifier = f"legacy_{len(stages) + 1}"
                    legacy_latest[pair] = identifier
                    title = {"READ_PAPER": "论文解析", "FIND_RESOURCES": "资源准备",
                             "BUILD_ENV": "环境分析与准备", "EXECUTE_CODE": "代码执行",
                             "VALIDATE": "结果验证", "GENERATE_REPORT": "报告生成"}.get(pair[0], pair[0] or agent)
                    if agent.endswith("Optimizer"):
                        title = "智能优化（未启用）" if ev.get("status") == "skipped" else "智能优化"
                    elif agent.endswith("Verifier"):
                        title += "质量核验"
                    elif agent.endswith("SourceLoader"):
                        title = "加载公开证据"
                        legacy_repository = True
                    apply_stage(identifier, {**ev, "title": title,
                        "description": "依据历史进度事件的真实出现顺序恢复"})
                else:
                    apply_stage(identifier, ev)
            view["state"] = ev.get("state", view["state"])
            if agent:
                view["agent_status"][agent] = ev.get("status", "waiting")
            if identifier:
                activity(ev, phase_id=identifier, agent=agent, status=ev.get("status", ""),
                         message=ev.get("reason") or stages[identifier].get("title", identifier))
        elif etype == "log":
            lg = ev.get("log")
            if isinstance(lg, dict):
                view["logs"].append(lg)
                activity(ev, phase_id=lg.get("phase_id") or (lg.get("action") if lg.get("action") in stages else ev.get("phase_id", "")),
                         agent=lg.get("agent", ""), status=lg.get("status", ""), message=lg.get("detail", ""))
        elif etype == "runtime_preparation":
            activity(ev, phase_id="prepare_runtime", agent="EnvBuilder",
                     status=ev.get("status", "running"), message=ev.get("message") or ev.get("reason") or ev.get("step", ""))
        elif etype == "repository_environment":
            view["environment_preparation"] = ev.get("environment", {})
            activity(ev, phase_id=ev.get("phase_id", ""), agent="EnvBuilder",
                     status=ev.get("status", ""), message=ev.get("reason") or "准备运行依赖")
        elif etype == "dependency_install_progress":
            update_installation(ev)
        elif etype == "title_resolution":
            view["title_resolution"] = {key: ev[key] for key in ("requested_title", "profile", "source", "scope") if key in ev}
        elif etype == "pdf_resolution":
            view["pdf_resolution"] = {key: ev[key] for key in (
                "sha256", "title", "source", "profile", "scope", "pages", "bytes") if key in ev}
        elif etype == "pipeline_worker":
            if not view["running"]:
                continue
            identifier, status = ev.get("worker_id"), ev.get("status")
            if (not isinstance(identifier, str) or not identifier
                    or status not in {"running", "success", "error", "interrupted"}):
                continue
            previous = workers.get(identifier, {})
            if record_scope(workers, identifier, ev, worker_id=identifier,
                            phase_id=ev.get("phase_id", previous.get("phase_id", ""))):
                if workers[identifier]["status"] != "running":
                    worker_end_order[identifier] = event_sequence
        elif etype == "execution_run":
            if not view["running"]:
                continue
            identifier = ev.get("execution_id")
            if not isinstance(identifier, str) or not identifier:
                continue
            status = ev.get("status")
            if status not in {"running", "success", "error", "interrupted"}:
                continue
            previous = runs.get(identifier, {})
            context = execution_context(ev)
            if not record_scope(runs, identifier, ev, execution_id=identifier,
                                phase_id=ev.get("phase_id", previous.get("phase_id", "")),
                                label=context["label"]):
                continue
            status = runs[identifier]["status"]
            if status != "running":
                run_end_order[identifier] = event_sequence
                finish_installations(ev, identifier, failed=status != "success")
                for step_context in executions.values():
                    if step_context["execution_id"] == identifier and step_context["status"] == "running":
                        # A scope end confirms cleanup, but cannot invent a lost
                        # per-step result. Keep that absence visible in history.
                        step_context["status"] = "unconfirmed" if status == "success" else "interrupted"
        elif etype in {"repository_step", "execution_step"}:
            if not view["running"]:
                continue  # A delayed worker cannot reopen a terminal pipeline.
            context = execution_context(ev)
            key = (context["execution_id"], context["step_index"] if context["execution_id"] else None)
            previous = executions.get(key, {})
            if (context["execution_id"] and context["status"] != "running"
                    and context["status"] == previous.get("status")):
                continue
            if context["execution_id"] and context["status"] == "running" and (
                    runs.get(context["execution_id"], {}).get("status") in {"success", "error", "interrupted"}
                    or previous.get("status") in {"success", "error", "interrupted", "unconfirmed", "skipped"}):
                continue
            if previous.get("status") in {"error", "interrupted"} and context["status"] == "success":
                continue
            view["repository_step"] = ev.get("step_id", "")
            executions[key] = context
            if context["status"] != "running":
                step_end_order[key] = event_sequence
            else:
                step_end_order.pop(key, None)
            if context["status"] == "running":
                output_boundary(context)
            view["execution_context"] = context
            view["repository_step_label"] = context["label"]
            legacy_repository = legacy_repository or etype == "repository_step"
        elif etype in {"repository_output", "execution_output"}:
            # A bounded live viewport; complete streams remain in run logs/report.
            context = execution_context(ev)
            text = ev.get("text", "")
            if text:
                output_boundary(context)
                view["execution_output"] = (view["execution_output"] + text)[-16000:]
        elif etype == "result_checkpoint":
            candidate = ev.get("result")
            data = candidate.get("data") if isinstance(candidate, dict) else None
            if (view["running"] and isinstance(data, dict) and candidate.get("state") == "ERROR"
                    and data.get("interrupted") is True and isinstance(data.get("run_dir"), str)
                    and data["run_dir"]):
                # Evidence for the owner, never a terminal request or a signal
                # that the worker, descendants or cleanup have finished.
                result_checkpoint = candidate
        elif etype in {"done", "error"}:
            if (not view["running"] and view["state"] == "ERROR" and etype == "done"
                    and (ev.get("result") or {}).get("state") != "ERROR"):
                continue
            if blockers():
                # A later success request cannot erase an already reported error.
                failed_request = (terminal_request is not None and (
                    terminal_request["type"] == "error"
                    or (terminal_request.get("result") or {}).get("state") == "ERROR"))
                if not failed_request or etype == "error" or (ev.get("result") or {}).get("state") == "ERROR":
                    terminal_request = ev
                view["finalization_pending"] = True
                if etype == "error":
                    view["error"] = ev.get("error")
            else:
                finalize(ev)
        if terminal_request is not None and not blockers():
            finalize(terminal_request)
            terminal_request = None
        view["updated_at"] = ev.get("at", view["updated_at"])
        if not view["running"] and not view["finished_at"]:
            view["finished_at"] = view["updated_at"]
    view["pipeline_stages"] = [stages[identifier] for identifier in stage_order]
    view["dependency_installations"] = list(installations.values())
    if not view["running"]:
        for context in executions.values():
            if context["status"] == "running":
                context["status"] = "interrupted"
    view["active_executions"] = [context for context in executions.values() if context["status"] == "running"]
    view["active_runs"] = [run for run in runs.values() if run["status"] == "running"]
    view["active_workers"] = [worker for worker in workers.values() if worker["status"] == "running"]
    view["completion_blockers"] = blockers() if view["finalization_pending"] else []
    if include_pending_result:
        # Only the supervisor uses this unpublished result while its worker
        # scope still blocks completion and final receipts are being saved.
        view["pending_result"] = (terminal_request.get("result")
                                  if terminal_request is not None
                                  and terminal_request["type"] == "done" else None)
        view["result_checkpoint"] = result_checkpoint
    for row in view["pipeline_stages"]:
        reported = row["status"]
        end_sequence = row.pop("_end_sequence", None)
        row["completion_rule"] = row.get("completion_rule") or completion_rule(row["id"])
        owned_runs = [run for run in view["active_runs"] if run["phase_id"] == row["id"]]
        owned_steps = [context for context in view["active_executions"] if context["phase_id"] == row["id"]]
        owned_workers = [worker for worker in view["active_workers"] if worker["phase_id"] == row["id"]]
        row["completion_pending"] = reported in {"success", "error", "blocked", "interrupted", "skipped"} and bool(owned_runs or owned_steps or owned_workers)
        row["completion_confirmed"] = (reported in {"success", "error", "interrupted", "skipped"}
                                       and (end_sequence is not None or reported == "skipped")
                                       and not row["completion_pending"])
        if row["completion_pending"]:
            row.update(status="running", reported_status=reported,
                       completion_reason="已收到阶段结果，等待所属执行退出并清理")
            if row.get("agent"):
                view["agent_status"][row["agent"]] = row["status"]
        elif reported == "success" and end_sequence is not None:
            failed_after_end = any(run["phase_id"] == row["id"] and run["status"] in {"error", "interrupted"}
                                   and run_end_order.get(identifier, 0) > end_sequence
                                   for identifier, run in runs.items())
            failed_after_end = failed_after_end or any(context["phase_id"] == row["id"] and context["status"] in {"error", "interrupted"}
                                   and step_end_order.get(key, 0) > end_sequence
                                   for key, context in executions.items())
            failed_after_end = failed_after_end or any(worker["phase_id"] == row["id"] and worker["status"] in {"error", "interrupted"}
                                   and worker_end_order.get(identifier, 0) > end_sequence
                                   for identifier, worker in workers.items())
            if failed_after_end:
                row.update(status="error", completion_confirmed=False,
                           completion_reason="所属执行在阶段结果之后失败，不能确认本阶段成功")
                if row.get("agent"):
                    view["agent_status"][row["agent"]] = row["status"]
                if not view["running"] and view["state"] != "ERROR":
                    message = "流水线结束事件与所属执行结果冲突，未确认成功"
                    view.update(state="ERROR", error=message)
                    if view["result"]:
                        view["result"] = {**view["result"], "state": "ERROR", "error": message}
    if not has_plan and legacy_repository:
        for row in view["pipeline_stages"]:
            if row.get("agent", "").endswith("Verifier"):
                if row.get("state") == "BUILD_ENV":
                    row["title"] = "训练前证据预审"
                elif row.get("state") == "VALIDATE":
                    row["title"] = "训练后核验"
    return view
