"""Run author method adapters with preparation separate from timed execution."""
import time
import uuid
import os
import json
from copy import deepcopy
from pathlib import Path

from filelock import FileLock
from src.method_adapters import write_json, read_json, digest
from src.method_budget import MAX_OPTIMIZATION_SECONDS, optimization_budget_error
from src.execution_plan import build_plan, plan_step_ids
from src.repository_adapters import get_adapter
from src.repository_profiles import get_profile
from src.repository_runner import RepositoryRunner
from src.dependency_cache import AUTO_PREPARATION_LOCK_TIMEOUT
from src.process_lifecycle import termination_signals
from src.optimization_recovery import recover_interrupted_optimizations, persist_interrupted_run
from src.environment_lifecycle import bind_environment_run, release_run_environment
from src.resource_assessment import apply_probe, assess_resources, normalize_resource_request, study_recommendation


def method_review_project_sources(workspace, manifest, *, environment_verified=False):
    """Read only the generated, hash-verified adapter files, never an uploaded PDF."""
    root, sources = Path(workspace), []
    for name, identifier in (("run_experiment.py", "project_training_adapter"),
                             ("evaluate.py", "project_independent_evaluator"),
                             ("experiment.json", "project_materialized_parameters")):
        expected = manifest.get("files", {}).get(name)
        if not expected:
            continue
        path = root / name
        if digest(path) != expected:
            raise ValueError(f"在线审核适配证据校验失败: {name}")
        sources.append({"source_id": identifier, "origin": "project_adapter",
                        "url": f"project://{name}", "locator": name, "sha256": expected,
                        "content": path.read_text(encoding="utf-8")})
    imported_path = root / "import_provenance.json"
    if environment_verified and imported_path.is_file():
        imported = read_json(imported_path)
        evidence = {"status": "native_import_and_device_checks_passed", "training_started": False,
                    "frozen_import_paths_verified": True,
                    "module_names": sorted(imported.get("modules", {})),
                    **{key: imported[key] for key in ("torch", "torchvision", "cuda") if key in imported}}
        if "author_package" in imported:
            evidence["author_package_matches_pinned_workspace"] = True
        sources.append({"source_id": "project_environment_preflight", "origin": "project_adapter",
                        "evidence_kind": "measured_environment_preflight",
                        "url": "project://import_provenance.json", "locator": "import_provenance.json (sanitized)",
                        "content": json.dumps(evidence, ensure_ascii=False, indent=2)})
    return sources


class MethodReproduction:
    def __init__(self, root, logger, runner=None, llm=None):
        self.root, self.logger = Path(root), logger
        self.runner, self.llm = runner or RepositoryRunner(logger=logger), llm

    @termination_signals()
    @release_run_environment
    def run(self, request, on_event=None):
        from src.run_lifecycle import cancellation_signals
        request = {**request, "use_llm_review": False, "optimization_mode": "off", "enable_optimization": False}
        request['resource_options'] = normalize_resource_request(request)
        from src.reproducibility_analysis import analysis_config
        request['reproducibility_analysis_config'] = analysis_config(request.get('reproducibility_weights'))
        # Reject impossible requests and recover abandoned studies before this run
        # claims any record, so a refused request leaves no run directory behind.
        prepare_only, prepare_env = bool(request.get("prepare_only")), bool(request.get("prepare_environment"))
        if prepare_only and prepare_env:
            raise ValueError("仅准备源码与准备完整环境不能同时选择")
        mode = request.get("optimization_mode") or ("validate" if request.get("enable_optimization") else "off")
        if mode not in {"off", "suggest", "validate"}:
            raise ValueError("未知优化模式")
        profile = get_profile(request["experiment_profile"])
        if request['resource_options']['mode'] == 'explore' and profile['adapter_id'] not in ('siren', 'neural_ode'):
            raise ValueError('自动调优目前支持 Neural ODE 和 SIREN 预设')
        if mode not in profile.get("optimization_modes", ("off", "suggest", "validate")):
            raise ValueError("本论文实验只允许冻结协议运行（optimization_mode=off）")
        budget = request.get("budget_seconds", MAX_OPTIMIZATION_SECONDS)
        if mode == "validate" and not (prepare_only or prepare_env):
            budget_error = optimization_budget_error(budget)
            if budget_error:
                raise ValueError(budget_error)
        if request.get("use_docker"):
            raise ValueError("方法预设需要本地执行")
        recover_interrupted_optimizations(self.root / "runs")
        run_dir = self.root / "runs" / f"repository_{uuid.uuid4().hex}"
        run_dir.mkdir(parents=True)
        bind_environment_run(run_dir)
        status = {"status": "running", "pid": os.getpid(), "started_at": time.time()}
        with FileLock(str(run_dir / ".run.lock")), cancellation_signals():
            write_json(run_dir / "run_status.json", status)
            try:
                result = self._run(request, on_event, run_dir)
                status.update(status="interrupted" if result["data"].get("interrupted") else
                              "failed" if result.get("error") else "completed")
                return result
            except KeyboardInterrupt:
                status.update(status="interrupted", reason="实验已中断")
                raise
            except Exception:
                status.update(status="failed", reason="运行未能正常生成报告")
                raise
            finally:
                status["finished_at"] = time.time()
                write_json(run_dir / "run_status.json", status)

    def _run(self, request, on_event, run_dir):
        from src.repository_reproduction import export_repository, spec_digest
        from src.agents.report_generator import ReportGeneratorAgent
        started = time.monotonic()
        emit = on_event or (lambda e: None)
        profile = get_profile(request["experiment_profile"])
        adapter = get_adapter(profile)
        # run() validated this request and created the run directory before _run.
        prepare_only, prepare_env = bool(request.get("prepare_only")), bool(request.get("prepare_environment"))
        mode = request.get("optimization_mode") or ("validate" if request.get("enable_optimization") else "off")
        budget = request.get("budget_seconds", MAX_OPTIMIZATION_SECONDS)
        workspace = run_dir / "repo"
        spec_hash = spec_digest(profile)
        options = request['resource_options']
        assessment = assess_resources(options, spec_sha256=spec_hash, profile=profile)
        resource_only = options['mode'] == 'assess'
        exploring = options['mode'] == 'explore'
        data = {"run_dir": str(run_dir.resolve()), "report_path": str((run_dir / "report.md").resolve()),
                "paper_info": profile["paper"], "paper_title": profile["paper"]["title"],
                "experiment_spec": profile, "spec_sha256": spec_hash, "verifications": [], "fix_records": [],
                "optimization": {"optimized": False, "status": "disabled",
                                 "available": any(value != "off" for value in profile.get(
                                     "optimization_modes", ("off", "suggest", "validate"))), "mode": mode},
                "analysis_status": "frozen_protocol", "total_llm_calls": 0}
        data['resource_assessment'] = assessment
        if not (resource_only or prepare_only or prepare_env):
            data['reproducibility_analysis_config'] = request['reproducibility_analysis_config']
        write_json(run_dir / 'resource_assessment.json', assessment)
        if request.get("title_resolution"):
            data["title_resolution"] = deepcopy(request["title_resolution"])
        if request.get("pdf_resolution"):
            data["pdf_resolution"] = deepcopy(request["pdf_resolution"])
        before_calls = self.llm.get_call_count() if self.llm else 0
        stages = [("prepare_repository", "FIND_RESOURCES", "ResourceFinder", "准备源码与数据"),
                  ("prepare_environment", "BUILD_ENV", "EnvBuilder", "安装运行依赖"),
                  ("resource_probe", "BUILD_ENV", "CodeExecutor", "运行短程训练探针"),
                  ("execute_repository", "EXECUTE_CODE", "CodeExecutor", "运行作者实验"),
                  ("finish_execution", "EXECUTE_CODE", "CodeExecutor", "记录命令退出与进程结束"),
                  ("adaptive_optimization", "OPTIMIZING", "Optimizer", "在资源预算内验证候选"),
                  ("generate_report", "GENERATE_REPORT", "ReportGenerator", "生成运行报告")]
        emit({"type": "pipeline_plan", "pipeline": "repository", "stages": [
            {"id": i, "agent": a, "title": title, "description": title,
             "status": "skipped" if (((prepare_only or prepare_env or resource_only)
                                      and i in {"execute_repository", "finish_execution"})
                                     or (i == 'resource_probe' and not options['probe'])
                                     or (i == 'adaptive_optimization' and not exploring))
                           else "waiting"}
            for i, s, a, title in stages]})
        def event(identifier, status, reason=""):
            _, state, agent, title = next(s for s in stages if s[0] == identifier)
            self.logger.log(agent,identifier,status.upper(),reason or title)
            if status == "running":
                self.logger.begin_plan(identifier)
            else:
                self.logger.end_plan(identifier)
            emit({"type": "state", "state": state, "agent": agent, "phase_id": identifier,
                  "status": status, "reason": reason})
        phase, error = "prepare_repository", None
        execution_started = None
        write_json(run_dir / "experiment_spec.json", {"spec": profile, "sha256": spec_hash})

        def prepared_assessment():
            reason = '资源评估已保存，完整作者实验尚未执行。'
            data["execution"] = {"mode": "repository", "executed": False, "not_runnable": True, "reason": reason}
            data["validation"] = {"status": "prepared", "result_level": "prepared", "is_reproduced": None, "reason": reason}

        def run_probe(current, estimate, path, *, deadline=None, study=False):
            from src.method_resource_probe import method_probe
            try:
                observation = method_probe(self, current, run_dir / path, env, estimate,
                    lambda item: emit({**item, 'phase_id': phase}), deadline=deadline, study=study)
                apply_probe(estimate, observation)
                if observation['status'] == 'cleanup_unconfirmed':
                    error = RuntimeError(observation['reason'])
                    error.process_cleanup_confirmed = False
                    raise error
            finally:
                write_json(run_dir / (path + '_assessment.json' if study else 'resource_assessment.json'), estimate)

        probe_allowed = (options['probe'] and assessment['probe']['status'] != 'unsupported'
                         and assessment['recommendation']['status'] not in ('unavailable', 'insufficient_memory'))
        if options['probe'] and not probe_allowed and assessment['probe']['status'] != 'unsupported':
            assessment['probe'] = {'status': 'skipped', 'reason': assessment['recommendation']['reason']}
            write_json(run_dir / 'resource_assessment.json', assessment)

        def finalize():
            data["total_llm_calls"] = (self.llm.get_call_count() if self.llm else 0) - before_calls
            self.logger.add_llm_calls(data["total_llm_calls"])
            data["audit_stats"] = self.logger.get_stats()
            data["run_elapsed_s"] = time.monotonic() - started
            data["execution_elapsed_s"] = data.get('baseline_elapsed_s', 0)
            data["quick_target"] = {"limit_s": profile["budget"]["total_s"], "validated_on_this_run": False,
                                    "scope": "prepared_environment_to_report", "elapsed_s": data["execution_elapsed_s"]}
            event("generate_report", "running")
            report_error = None
            try:
                data.update(ReportGeneratorAgent(self.logger).run(data, report_path=data["report_path"]))
                (run_dir / "report.md").write_text(data["report"], encoding="utf-8")
            except Exception as exc:
                report_error = f'报告生成失败（{type(exc).__name__}）'
                data['report_error'] = {'phase': 'generate_report', 'reason': report_error}
            data["run_elapsed_s"] = time.monotonic() - started
            terminal_error = error or report_error
            state = "ERROR" if terminal_error else "COMPLETED"
            write_json(run_dir / "result.json", {"data": data, "error": terminal_error})
            event("generate_report", "error" if report_error else "success", report_error or "")
            self.logger.log_experiment("FINISH", "固定协议实验完成", outputs={"title": data["paper_title"]},
                                       result={"state": state, "run_dir": str(run_dir),
                                               "duration_sec": data["run_elapsed_s"], "llm_calls": data["total_llm_calls"]})
            return {"state": state, "data": data, "error": terminal_error}

        if resource_only and not probe_allowed:
            prepared_assessment()
            for identifier in ('prepare_repository', 'prepare_environment', 'resource_probe'):
                event(identifier, 'skipped', assessment['recommendation']['reason'])
            return finalize()

        try:
            # Reviewed presets fetch and prepare automatically unless the user
            # explicitly requests offline operation. Preparation has its own
            # bounds and does not consume the frozen training/optimization budget.
            offline = bool(request.get("offline"))
            event(phase, "running")
            self.logger.log("ResourceFinder", phase, "RUNNING", "正在获取作者仓库的固定版本：" + profile["repository"]["url"])
            snapshot = export_repository(self.root, profile, workspace, offline=offline)
            self.logger.log("ResourceFinder", phase, "RUNNING", "源码已就绪；正在准备数据集：" + profile["dataset"].get("name", ""))
            dataset = adapter.prepare_dataset(self.root, profile, workspace, offline=offline)
            self.logger.log("ResourceFinder", phase, "RUNNING", "数据已就绪；正在整理运行入口与公开实验配置")
            manifest = adapter.materialize(workspace, profile, spec_hash)
            sources = adapter.public_sources(workspace, profile)
            data.update(repository=snapshot, dataset_provenance=dataset, adapter_manifest=manifest,
                        resources={"code_repo_url": snapshot["url"], "dataset_url": dataset.get("url", ""), "confidence": 1.0},
                        method_sources=sources, env_config=profile["environment"])
            pdf_resolution = data.get("pdf_resolution") or {}
            if pdf_resolution.get("source") == "pdf_author_code_repository":
                if (pdf_resolution.get("profile") != profile["id"]
                        or pdf_resolution.get("training_repository_url") != snapshot["url"]):
                    raise ValueError("PDF 仓库发现结果与本次冻结训练仓库不一致")
                evidence = deepcopy(pdf_resolution.get("evidence") or {})
                data["pdf_input"] = {key: deepcopy(pdf_resolution[key]) for key in
                                     ("sha256", "pages", "bytes") if key in pdf_resolution}
                data["resources"].update(
                    discovery_repository_url=pdf_resolution["discovery_repository_url"],
                    training_repository_url=snapshot["url"], selection_evidence=evidence,
                    repository_relationship=deepcopy(pdf_resolution.get("repository_relationship") or {}),
                    repository_identity={
                        "source": "pdf_author_code_repository", "verified": True,
                        "reason": "PDF 原文作者代码声明匹配论文主仓库；经审阅的作者链接对应本次固定训练仓库。",
                        "evidence": deepcopy(evidence)},
                    extracted_urls=[link["url"] for link in pdf_resolution.get("repository_links", [])
                                    if isinstance(link, dict) and link.get("url")])
            for name, value in (("repository", snapshot), ("dataset", dataset), ("public_sources", sources)):
                write_json(run_dir / f"{name}.json", value)
            event(phase, "success")
            phase = "prepare_environment"; event(phase, "running")
            authored = adapter.steps(profile, train=True)
            independent_evaluation = profile["validation"].get("independent_evaluation") is True
            if independent_evaluation:
                # A numerical preset owns both its training and independent evaluation commands.
                steps = authored
                data["optimization"]["reason"] = "按固定实验协议执行"
            else:
                steps = [{**step, 'depends_on': [], 'timeout_s': None} for step in authored
                         if step.get('kind') == 'train']
            env = {**profile["environment"], "cache_lock_timeout_s": AUTO_PREPARATION_LOCK_TIMEOUT,
                   "dependency_health_check": True, "auto_prepare": True, "offline": offline}
            data["env_config"] = deepcopy(env)
            plan = build_plan(mode="repository", profile=profile["id"], spec_sha256=spec_hash,
                              workspace=snapshot["path"],
                              repository={"url": snapshot.get("url", ""),
                                          "revision": snapshot.get("resolved_sha", "")},
                              dataset={"name": profile["dataset"].get("name", ""),
                                       "sha256": profile["dataset"].get("sha256", "")},
                              limits={}, steps=steps)
            data["execution_plan"] = plan
            write_json(run_dir / "execution_plan.json", plan)
            # What lands on disk must describe exactly the steps about to run, so a
            # failed or rewritten plan file cannot change the executed experiment.
            stored = read_json(run_dir / "execution_plan.json")
            if plan_step_ids(stored.get("steps")) != plan_step_ids(plan["steps"]):
                raise RuntimeError("落盘执行计划与本次执行步骤不一致")
            if prepare_only:
                data["execution"] = {"mode": "repository", "executed": False, "not_runnable": True}
                data["validation"] = {"status": "prepared", "result_level": "prepared", "is_reproduced": None,
                                      "reason": "已准备源码、数据与命令；未安装依赖或训练"}
                event(phase, "success")
            else:
                # Prepare imports, native packages and the requested device first.
                # This retains genuine failure
                # evidence while preventing a failed setup from launching training.
                preparation_steps = [{'id': 'prepare_dependencies', 'kind': 'check', 'depends_on': [],
                    'argv': ['python', '-c', "print('environment ready')"], 'timeout_s': 60}]
                preparation_plan = {**plan, "steps": deepcopy(preparation_steps)}
                data["environment_preparation_plan"] = preparation_plan
                write_json(run_dir / "environment_preparation_plan.json", preparation_plan)
                preparation = self.runner.run(workspace, preparation_steps, env,
                    on_event=lambda execution_event: emit({**execution_event, "phase_id": "prepare_environment"}))
                data["environment_preparation_execution"] = preparation
                data["execution"] = preparation
                data["env_config"] = deepcopy(preparation.get("effective_env_config", env))
                for name in ("dependency_install_attempts", "dependency_health_attempts", "dependency_cache_repairs"):
                    data["env_config"][name] = deepcopy(preparation.get("environment", {}).get(name, []))
                write_json(run_dir / "environment_preparation_execution.json", preparation)
                if not preparation["success"]:
                    raise RuntimeError((preparation.get("final") or {}).get("stderr", "实验环境准备失败")[-1800:])
                for name in ("dependency_install_attempts", "dependency_health_attempts", "dependency_cache_repairs"):
                    env[name] = deepcopy(preparation.get("environment", {}).get(name, []))
                data["preparation_elapsed_s"] = time.monotonic() - started
                event(phase, "success")
                if probe_allowed:
                    phase = 'resource_probe'; event(phase, 'running')
                    run_probe(profile, assessment, 'resource_probe')
                    event(phase, 'success' if assessment['probe']['status'] == 'completed' else 'skipped',
                          assessment['recommendation']['reason'])
                if resource_only:
                    prepared_assessment()
                    return finalize()
                if not prepare_env:
                    execution_started = time.monotonic()
                    env.update(require_prepared=True, deadline_monotonic=None)
                    phase = "execute_repository"; event(phase, "running")
                    execution = self.runner.run(workspace, steps, env,
                        on_event=lambda execution_event, phase_id=phase: emit({**execution_event, "phase_id": phase_id}))
                    preparation_elapsed = execution.get("environment", {}).get("preparation_elapsed_s", 0)
                    execution_started += preparation_elapsed
                else:
                    execution = preparation
                data["execution"] = execution
                data["env_config"] = deepcopy(execution.get("effective_env_config", env))
                for name in ("dependency_install_attempts", "dependency_health_attempts", "dependency_cache_repairs"):
                    data["env_config"][name] = deepcopy(execution.get("environment", {}).get(name, env.get(name, [])))
                # Only this run's generated artifacts qualify as experiment evidence.
                execution["artifacts"] = [a for a in execution.get("artifacts", []) if a["name"].startswith("artifacts/")]
                execution.setdefault("final", {})["artifacts"] = execution["artifacts"]
                if not execution["success"]:
                    raise RuntimeError((execution.get("final") or {}).get("stderr", "实验执行失败")[-1800:])
                if prepare_env:
                    data["validation"] = {"status": "environment_prepared", "result_level": "prepared",
                                          "is_reproduced": None,
                                          "reason": "源码、数据与依赖健康检查完成；尚未训练，所选设备能力未单独核验"}
                else:
                    event(phase, "success")
                    phase = "finish_execution"; event(phase, "running")
                    from src.execution_completion import completed_execution
                    data["validation"] = completed_execution(execution)
                    data["baseline_elapsed_s"] = time.monotonic() - execution_started
                    observations = workspace / 'artifacts' / 'resource_measurements.json'
                    if observations.is_file():
                        measurement = read_json(observations)
                        if measurement.get('spec_sha256') == spec_hash and measurement.get('probe') is False:
                            assessment['actual'] = {**measurement, 'elapsed_s': data["baseline_elapsed_s"]}
                            write_json(run_dir / 'resource_assessment.json', assessment)
                    if independent_evaluation:
                        verified = adapter.validate_results(profile, execution, workspace, snapshot, manifest, spec_hash)
                        data["validation"] = {**verified, "completion_checks": data["validation"]["completion_checks"]}
                        data["repository_executed"] = True
                        assessment["actual"] = {"elapsed_s": data["baseline_elapsed_s"],
                                                "steps": execution["protocol_verification"]["optimizer_steps"]}
                        write_json(run_dir / "resource_assessment.json", assessment)
                        write_json(run_dir / "protocol_verification.json", execution["protocol_verification"])
                        write_json(run_dir / "independent_metrics.json", execution["independent_metrics"])
                    else:
                        from src.author_claim_comparison import collect_author_metrics
                        try:
                            data['validation']['metric_records'], data['metric_parse_errors'] = collect_author_metrics(execution)
                        except Exception as exc:
                            data['metric_parse_errors'] = [str(exc)]
                    write_json(run_dir / "validation.json", data["validation"])
                    event(phase, "success")
                    if exploring:
                        phase = 'adaptive_optimization'; event(phase, 'running')
                        from src.method_optimization import validate_candidates
                        from src.method_resource_probe import study_profile
                        study_started = time.monotonic()
                        study = study_profile(profile)
                        study_estimate = assess_resources(options, spec_sha256=spec_digest(study), profile=study)
                        data['study_resource_assessment'] = study_estimate
                        if study_estimate['recommendation']['status'] not in ('unavailable', 'insufficient_memory'):
                            run_probe(study, study_estimate, 'study_probe', deadline=study_started + options['budget_seconds'],
                                      study=True)
                        recommendation = study_recommendation(study_estimate, profile, elapsed=time.monotonic()-study_started)
                        recommendation['vram_limit_bytes'] = study_estimate['recommendation']['available_vram_bytes']
                        study_estimate['study'] = recommendation
                        write_json(run_dir / 'study_probe_assessment.json', study_estimate)
                        if recommendation['status'] == 'ready':
                            data['optimization'] = validate_candidates(self, profile, data, options, study_started,
                                lambda item: emit({**item, 'phase_id': phase}), adaptive=recommendation)
                        else:
                            data['optimization'] = {'mode': 'validate', 'available': True, 'optimized': False,
                                'status': recommendation['status'], 'reason': recommendation['reason']}
                            write_json(run_dir / 'optimization.json', data['optimization'])
                        event(phase, 'success', data['optimization']['reason'])
        except (KeyboardInterrupt, SystemExit) as exc:
            # Preserve a verified baseline and the study's partial evidence,
            # while keeping the whole run explicitly incomplete.
            # run_status.json / recover_run classify an interrupted run from this flag.
            data["interrupted"] = True
            if phase in ('resource_probe', 'adaptive_optimization') and (
                    getattr(exc, 'process_cleanup_confirmed', True) is False
                    or assessment['probe']['status'] == 'cleanup_unconfirmed'
                    or data.get('study_resource_assessment', {}).get('probe', {}).get('status') == 'cleanup_unconfirmed'):
                data['cleanup_unconfirmed'] = True
            optimization_path = run_dir / "optimization.json"
            if optimization_path.is_file():
                data["optimization"] = read_json(optimization_path)
            elif mode != "off" and not (prepare_only or prepare_env):
                data["optimization"].update(status="interrupted", requested=True,
                                            reason="运行已中断，尚未完成建议或优化确认")
                write_json(optimization_path, data["optimization"])
            if getattr(exc, "execution", None) is not None and phase not in (
                    "method_advice", "resource_probe", "adaptive_optimization"):
                data["execution"] = exc.execution
                if phase == "prepare_environment":
                    data["environment_preparation_execution"] = exc.execution
                    write_json(run_dir / "environment_preparation_execution.json", exc.execution)
            data.setdefault("validation", {"status": "interrupted", "result_level": "failed",
                            "is_reproduced": None, "optimization_eligible": False, "reason": "实验已中断"})
            data["run_elapsed_s"] = time.monotonic() - started
            data["total_llm_calls"] = (self.llm.get_call_count() if self.llm else 0) - before_calls
            persist_interrupted_run(run_dir, "实验已中断，已有记录已保存", data=data)
            event(phase, "error", "实验已中断，已有记录已保存")
            raise
        except Exception as exc:
            error = str(exc)
            if getattr(exc, 'process_cleanup_confirmed', True) is False:
                data['cleanup_unconfirmed'] = True
            analysis = getattr(exc, "analysis", None)
            if isinstance(analysis, dict):
                data["method_analysis"] = analysis
                data["analysis_status"] = "public_readiness_rejected"
                write_json(run_dir / "method_analysis.json", analysis)
            if phase != 'adaptive_optimization':
                data["validation"] = {"status": "execution_failed",
                                  "failure_phase": phase, "result_level": "failed", "is_reproduced": None,
                                  "optimization_eligible": False, "reason": error}
            data.setdefault("execution", {"mode": "repository", "executed": False, "success": False})
            event(phase, "error", error)
        return finalize()
