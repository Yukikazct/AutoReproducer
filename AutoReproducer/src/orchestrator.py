"""Orchestrator - 编排器核心，管理 Agent 的状态机流转。

职责（对齐方案 4.1 / 4.4）：
1. 任务分解与流程控制：INIT -> READ_PAPER -> FIND_RESOURCES -> BUILD_ENV
   -> EXECUTE_CODE -> GENERATE_REPORT
   -> COMPLETED / ERROR；
3. 预算统计：汇总 LLM 调用次数，纳入审计统计与报告。
"""
from typing import Any, Dict, Optional
from pathlib import Path
from functools import wraps
from src.audit.audit_logger import AuditLogger
from src.llm.llm_client import LLMClient
from src.agents.paper_reader import PaperReaderAgent
from src.agents.resource_finder import ResourceFinderAgent
from src.agents.env_builder import EnvBuilderAgent
from src.agents.code_executor import CodeExecutorAgent
from src.agents.report_generator import ReportGeneratorAgent
from src.agents.optimizer import OptimizerAgent
from src.resource_manager import ResourceManager
from src.environment_lifecycle import release_run_environment
from src.agent_collaboration import collaborative_run, current_collaboration
from src.intelligent_recovery import investigating_run, current_investigation
from src.stage_recovery import run_stage, StageEvidenceError
from src.paper_reading import PaperReadingError

# EnvBuilder 真实构建时使用的镜像名；成功构建后通过 env_config.image_tag
# 透传给 CodeExecutor，让复现代码在本镜像内运行（含论文依赖）
DEFAULT_IMAGE_TAG = "autorepro-env"

_MAIN_PHASE_IDS = {"READ_PAPER": "generate_reader", "FIND_RESOURCES": "find_resources",
                   "BUILD_ENV": "build_environment", "EXECUTE_CODE": "execute_code"}


def _preserve_recovery_interruption(function):
    @wraps(function)
    def run(self, *args, **kwargs):
        try:
            return function(self, *args, **kwargs)
        except (KeyboardInterrupt, SystemExit):
            session = current_investigation()
            if session:
                session.stop('run_interrupted')
                try:
                    self.data['interrupted'] = True
                    self._fail(self.state, '任务已取消；保留已取得的证据，未确认的步骤不计为完成')
                    self.get_result()
                except Exception as exc:
                    self.logger.log('Orchestrator', 'persist_interruption', 'ERROR', str(exc))
            raise
    return run



class Orchestrator:
    """编排复现、验证与报告；优化参数保留供未来实现。"""

    # 状态定义
    STATES = [
        "INIT", "READ_PAPER", "FIND_RESOURCES", "BUILD_ENV",
        "EXECUTE_CODE", "OPTIMIZING", "OPTIMIZED",
        "GENERATE_REPORT", "COMPLETED", "ERROR",
    ]

    def __init__(self, llm_client: Optional[LLMClient] = None,
                 mock_mode: bool = True, logger: Optional[AuditLogger] = None,
                 max_trials: int = 10, use_docker: bool = False,
                 workspace_dir: Optional[str] = None,
                 resource_manager: Optional[ResourceManager] = None,
                 enable_optimization: bool = False):
        self.state = "INIT"
        self.mock_mode = mock_mode
        self.on_event = None
        self.logger = logger or AuditLogger()
        self.llm = llm_client or LLMClient(mock_mode=mock_mode)
        # P1-⑫ 用量计量：把 LLM 调用的 token/耗时通过 hook 归入当前 plan
        # （AuditLogger 按流水线阶段的 begin_plan/end_plan 界定 plan 边界）
        # 兼容外部注入的 mock/脚本 LLM（无 usage_hook 属性时静默跳过）。
        if hasattr(self.llm, "usage_hook"):
            self.llm.usage_hook = self.logger.record_llm_usage
        self.max_trials = max_trials
        self.use_docker = use_docker
        # 预留未来优化接口；当前版本即使请求启用也不执行优化。
        self.enable_optimization = enable_optimization is True
        self.workspace_dir = workspace_dir
        # L0 热缓存资源管理（三层存储）：FIND_RESOURCES 后按需懒加载，
        # COMPLETED 前落盘 manifest 与统计；可注入以隔离数据根（测试）。
        self.resource_manager = resource_manager or ResourceManager(
            logger=self.logger)

        # 初始化所有 Agent
        self.agents: Dict[str, Any] = {
            "reader": PaperReaderAgent(self.llm, self.logger),
            "finder": ResourceFinderAgent(self.llm, self.logger,
                                          offline=mock_mode),
            "builder": EnvBuilderAgent(self.llm, self.logger),
            "executor": CodeExecutorAgent(self.llm, self.logger,
                                          use_docker=use_docker,
                                          mock_mode=mock_mode),
            "optimizer": OptimizerAgent(self.llm, self.logger,
                                        max_trials=self.max_trials),
            "reporter": ReportGeneratorAgent(self.logger),
        }
        self.agents["executor"].on_event = self._emit_execution_event
        self.data: Dict[str, Any] = {}
        self.error: Optional[str] = None

    @collaborative_run
    @release_run_environment
    @investigating_run
    @_preserve_recovery_interruption
    def run(self, input_data: dict, on_event=None) -> dict:
        """执行复现、验证与报告；智能优化接口当前尚未开放。

        input_data 支持:
          - "paper_title": 论文标题（字符串输入方式）
          - "pdf_path": 论文 PDF 路径（上传/本地文件）
          - "code": 可选，外部提供的真实复现代码
          - "corpus_paper": 可选，PaperGuru-Benchmark 论文 id（语料对照层）
          - "enable_optimization": 可选布尔值，缺省 False；True 也记录为未开放并跳过
        """
        self.on_event = on_event
        self.state, self.error = "INIT", None
        self.data = {key: input_data.get(key, '') for key in ('pdf_path', 'paper_title')}
        investigation = current_investigation()
        if investigation:
            investigation.attach(self.data)
            investigation.freeze_goal({key: input_data.get(key) for key in (
                'experiment_request', 'pdf_path', 'paper_title', 'preferred_repo_url',
                'code_repo_url', 'strict_validation', 'experiment_profile')})
        from src.strict_validation import normalize_strict_validation_request
        try:
            input_data = normalize_strict_validation_request(input_data)
        except ValueError as exc:
            self.data = {}
            self._fail('INIT', str(exc))
            return self.get_result()
        from src.pdf_input import PDFInputError, resolve_pdf_request
        try:
            if investigation and input_data.get('pdf_path'):
                import hashlib
                try:
                    frozen_pdf = hashlib.sha256(Path(input_data['pdf_path']).read_bytes()).hexdigest()
                except OSError:
                    frozen_pdf = None  # The canonical parser supplies the missing-file diagnosis.
                if frozen_pdf:
                    investigation.freeze_goal({'pdf_sha256': frozen_pdf})
            input_data = resolve_pdf_request({**input_data, "mock_mode": self.mock_mode})
            if investigation and input_data.get('pdf_path'):
                from src.pdf_input import extract_pdf_input
                document = extract_pdf_input(input_data['pdf_path'])
                if document.sha256 != investigation.state['goals'].get('pdf_sha256'):
                    raise PDFInputError('原始 PDF 在论文识别期间发生变化，已停止本次任务')
                input_data = {**input_data, 'pdf_input': {'sha256': document.sha256,
                    'pages': document.page_count, 'bytes': document.byte_size,
                    'readable': True, 'extraction': document.extraction}}
        except PDFInputError as exc:
            self.data = {"pdf_path": input_data.get("pdf_path", ""),
                         "paper_title": input_data.get("paper_title", ""),
                         "pdf_input": {"readable": False, "reason": str(exc)}}
            self._emit_state("READ_PAPER", "PaperReader", "error",
                             phase_id="generate_reader", reason=str(exc), outcome="invalid_pdf")
            self._fail("READ_PAPER", str(exc))
            return self.get_result()
        from src.title_routing import resolve_title_request
        if input_data['strict_validation'] and not input_data.get('pdf_path'):
            # Strict title discovery still needs the original PDF, even when
            # the title happens to match a separately registered preset.
            input_data = {**input_data, 'mock_mode': self.mock_mode}
        else:
            input_data = resolve_title_request({**input_data, "mock_mode": self.mock_mode})
        try:
            input_data = normalize_strict_validation_request(input_data)
        except ValueError as exc:
            self.data = {}
            self._fail('INIT', str(exc))
            return self.get_result()
        if input_data.get("experiment_profile"):
            if self.mock_mode:
                self.data = {}
                self._fail("INIT", "官方仓库预设需要关闭Mock模式；不会用模拟结果冒充真实实验")
            else:
                from src.repository_reproduction import RepositoryReproduction
                result = RepositoryReproduction(
                    self.resource_manager.data_root, self.logger, self.use_docker,
                    llm=self.llm).run(
                        ({**input_data, "enable_optimization": self.enable_optimization}
                         if "enable_optimization" not in input_data and self.enable_optimization
                         else input_data), on_event=on_event)
                self.state, self.data, self.error = result["state"], result["data"], result["error"]
                if input_data.get("title_resolution"):
                    self.data["title_resolution"] = input_data["title_resolution"]
                if input_data.get("pdf_resolution"):
                    self.data["pdf_resolution"] = input_data["pdf_resolution"]
            self._emit_state(self.state, "", "error" if self.error else "success")
            return self.get_result()
        self.logger.log("Orchestrator", "start_pipeline", "START",
                        "开始自动复现流水线", input_data)
        author_request = (not self.mock_mode and not input_data.get("code")
                          and not input_data.get("corpus_paper"))

        # 透传用户输入（修复：此前 paper_title/pdf_path 未进入数据上下文）
        self.data = {
            "paper_title": input_data.get("paper_title", "") or "",
            "pdf_path": input_data.get("pdf_path", "") or "",
            "pdf_input": input_data.get('pdf_input') or {},
            "code": input_data.get("code", "") or "",
            "corpus_paper": input_data.get("corpus_paper"),
            "preferred_repo_url": input_data.get("preferred_repo_url", ""),
            "experiment_request": input_data.get("experiment_request", {}),
            "author_execution_only": input_data.get("author_execution_only") is True,
            "strict_validation": input_data['strict_validation'],
            "code_repo_url": input_data.get("code_repo_url", ""),
            "reproduction_scope": "user_supplied_code" if input_data.get("code") else (
                "mock_demo" if self.mock_mode else
                "author_code_execution" if author_request else "generated_reconstruction"),
            "execution_source": "user_supplied_code" if input_data.get("code") else (
                "mock_demo" if self.mock_mode else
                "author_repository" if author_request else "llm_generated"),
            "repository_executed": False,
            "reading_purpose": "repository_discovery" if author_request else "experiment",
            "verifications": [],
            "fix_records": [],
            "optimization": self._reserved_optimization(input_data),
        }
        if investigation:
            investigation.attach(self.data)

        # 论文稳定 ID（三层存储索引）：corpus 语料键 / sha1(title) 前 12 位
        paper_id = self.resource_manager.paper_id_for(
            self.data.get("paper_title", ""),
            corpus_key=self.data.get("corpus_paper") or "")
        self.data["paper_id"] = paper_id
        self.data["storage"] = {"paper_id": paper_id,
                                "repro_level": input_data.get(
                                    "repro_level", "smoke") or "smoke"}

        # 复现阶段状态机流转
        pipeline = [
            ("READ_PAPER", self.agents["reader"]),
            ("FIND_RESOURCES", self.agents["finder"]),
            ("BUILD_ENV", self.agents["builder"]),
            ("EXECUTE_CODE", self.agents["executor"]),
        ]
        if self.on_event:
            planned = self._generic_plan(pipeline)
            if author_request:
                planned = planned[:2]
                if not self.data.get("pdf_path"):
                    planned += [{"id": "require_paper_source", "agent": "ResourceFinder",
                                 "title": "补充论文正文", "status": "waiting"},
                                self._generic_plan(pipeline)[-1]]
            self.on_event({"type": "pipeline_plan", "pipeline": "generic",
                           "stages": planned})

        for state_name, agent in pipeline:
            self.state = state_name
            self._emit_state(state_name, agent.name, "running", phase_id=_MAIN_PHASE_IDS[state_name], attempt=1)
            main_completed = False
            # P1-⑫ 用量计量：阶段级 plan（enter/exit 界定，失败也出栈）
            self.logger.begin_plan(state_name)
            self.logger.log("Orchestrator", f"enter_{state_name}", "RUNNING",
                            f"进入阶段: {state_name}")
            try:
                result = run_stage(agent, state_name, self.data)
                self._merge_result(state_name, result)
                self._handoff_result(state_name)
                self._accumulate_llm_calls(result)

                # Docker 真实模式：BUILD_ENV 产出配置后即真实构建镜像，
                # 成功把 image_tag 透传给 EXECUTE_CODE；失败不阻断（slim 降级）
                if state_name == "BUILD_ENV" and self.use_docker:
                    build_res = self.agents["builder"].build_image(
                        self.data.get("env_config", {}), tag=DEFAULT_IMAGE_TAG)
                    if build_res.get("success"):
                        self.data.setdefault("env_config", {})[
                            "image_tag"] = build_res.get("tag", DEFAULT_IMAGE_TAG)
                        self.logger.log("Orchestrator", "build_image", "SUCCESS",
                                        f"镜像就绪: {build_res.get('tag')}")
                    else:
                        self.logger.log(
                            "Orchestrator", "build_image", "WARNING",
                            "镜像构建失败,降级为 python:3.11-slim + 注入依赖",
                            {"error": build_res.get("error") or
                                      (build_res.get("stderr") or "")[-300:]})

                self._emit_agent_completion(state_name, agent, result, attempt=1)
                main_completed = True
                if state_name == "EXECUTE_CODE":
                    from src.execution_completion import completed_execution
                    self.data['validation'] = completed_execution(result, mock_mode=self.mock_mode)

                if state_name == "FIND_RESOURCES":
                    if author_request:
                        if self.data.get("pdf_path"):
                            self.logger.end_plan(state_name)
                            return self._run_discovered_repository(input_data)
                        self._request_paper_source()
                        self.logger.end_plan(state_name)
                        break
                    self._fetch_resources()

                self.logger.log("Orchestrator", f"exit_{state_name}", "SUCCESS",
                                f"完成阶段: {state_name}")
                self.logger.end_plan(state_name)
            except Exception as e:
                self.logger.end_plan(state_name)
                if isinstance(e, (StageEvidenceError, PaperReadingError)):
                    self._merge_result(state_name, e.result)
                if state_name == "EXECUTE_CODE":
                    self.data["validation"] = {
                        "status": "execution_failed", "result_level": "failed",
                        "is_reproduced": None, "reviews_removed": True,
                        "reason": str(e), "failure_phase": "execute_code",
                    }
                if not main_completed:
                    self._emit_state(state_name, agent.name, "error", phase_id=_MAIN_PHASE_IDS[state_name],
                                     attempt=1, reason=str(e), outcome="exception")
                self._fail(state_name, str(e))
                break

        # 优化仅保留未来参数接口：成功、失败或显式请求均不启动优化。
        pipeline_failed = self.state == "ERROR"
        if not pipeline_failed:
            self.logger.log("Orchestrator", "skip_OPTIMIZING", "SKIP",
                            self.data["optimization"]["reason"], self.data["optimization"])
            self._emit_state(self.state, "Optimizer", "skipped", phase_id="reserve_optimization",
                             reason=self.data["optimization"]["reason"], outcome="not_implemented")

        # 报告生成（合并复现 + 优化）
        if (not pipeline_failed or self.data.get("execution") or self.data.get("source_request")
                or self.data.get('intelligent_recovery')
                or (self.data.get('validation') or {}).get('status') == 'analysis_failed'):
            self.state = "GENERATE_REPORT"
            self._emit_state(self.state, "ReportGenerator", "running", phase_id="generate_report", attempt=1)
            self.logger.begin_plan("GENERATE_REPORT")
            self.data["audit_stats"] = self.logger.get_stats()
            if current_collaboration():
                current_collaboration().attach(self.data)
            try:
                self.data.update(self.agents["reporter"].run(self.data))
                self.logger.end_plan("GENERATE_REPORT")
                self._emit_state(self.state, "ReportGenerator", "success", phase_id="generate_report", attempt=1)
            except Exception as e:
                self.logger.end_plan("GENERATE_REPORT")
                self.data['report'] = ''
                self._emit_state(self.state, "ReportGenerator", "error", phase_id="generate_report", attempt=1, reason=str(e))
                self._fail("GENERATE_REPORT", str(e))
            if pipeline_failed:
                self.state = "ERROR"

        if self.state != "ERROR":
            # 三层存储：COMPLETED 前落盘资源 manifest 与存储统计
            self._finalize_storage()
            self.state = "COMPLETED"
            self.data["audit_stats"] = self.logger.get_stats()
            self.logger.log("Orchestrator", "finish_pipeline", "SUCCESS",
                            "流水线完成", self.data.get("audit_stats"))

        self._emit_state(self.state, "", "error" if self.error else "success")
        return self.get_result()

    def _emit_execution_event(self, event):
        if self.on_event and event.get("type") in {"execution_step", "execution_output", "execution_run", "dependency_install_progress"}:
            self.on_event({**event, "phase_id": _MAIN_PHASE_IDS["EXECUTE_CODE"]})

    def _emit_state(self, state, agent, status, *, phase_id=None, attempt=None, reason=None, outcome=None):
        if self.on_event:
            event = {"type": "state", "state": state, "agent": agent, "status": status}
            event.update({key: value for key, value in {"phase_id": phase_id, "attempt": attempt,
                          "reason": reason, "outcome": outcome}.items() if value is not None})
            self.on_event(event)

    # ---------------- 内部流程 ----------------

    def _request_paper_source(self):
        """Keep title discovery useful without inventing a paper or replacement code."""
        from src.repository_evidence import normalize_repository_url
        resources = self.data.get("resources") or {}
        selected = normalize_repository_url(
            self.data.get("preferred_repo_url") or
            (resources.get("repo_discovery") or {}).get("selected_repo") or
            resources.get("code_repo_url") or resources.get("selected_repo") or "")
        reason = (("已定位候选仓库 " + selected + "，") if selected else "标题检索尚未确认作者仓库，") + (
            "当前缺少原始论文正文。请切换到“上传PDF”并上传这篇论文；"
            "系统将依据论文与固定源码规划作者命令。")
        self.data["source_request"] = {
            "status": "needs_pdf", "requested_title": self.data.get("paper_title", ""),
            "selected_repository": selected, "required_input": "pdf_path",
            "next_action": "切换到“上传PDF”并上传原始论文；如自动定位失败，可补充上述候选仓库。",
            "reason": reason,
        }
        self.data["execution"] = {"mode": "repository", "executed": False,
                                  "not_runnable": True, "reason": reason}
        self.data["validation"] = {
            "status": "needs_pdf", "result_level": "not_run", "execution_status": "not_run",
            "is_reproduced": None, "paper_metrics_verified": False,
            "reviews_removed": True, "reason": reason,
        }
        self._emit_state("FIND_RESOURCES", "ResourceFinder", "error",
                         phase_id="require_paper_source", reason=reason, outcome="needs_pdf")
        self._fail("FIND_RESOURCES", reason)

    def _run_discovered_repository(self, input_data):
        from src.discovered_repository_reproduction import DiscoveredRepositoryReproduction
        previous = self.data

        def emit(event):
            if not self.on_event:
                return
            if event.get("type") == "pipeline_plan":
                # Retain observed parsing/discovery rows, remove the obsolete
                # generated-code stages from this request's remaining plan.
                initial = self._generic_plan([
                    ("READ_PAPER", self.agents["reader"]),
                    ("FIND_RESOURCES", self.agents["finder"]),
                ])[:2]
                event = {**event, "stages": initial + event.get("stages", [])}
            self.on_event(event)

        result = DiscoveredRepositoryReproduction(
            self.resource_manager.data_root, self.logger, self.use_docker,
            llm=self.llm).run({**input_data, **previous, "mock_mode": False}, on_event=emit)
        self.state, self.error = result["state"], result.get("error")
        self.data = {**previous, **result["data"]}
        for key in ("verifications", "fix_records"):
            self.data[key] = result["data"].get(key, previous.get(key, []))
        self.data["total_llm_calls"] = (previous.get("total_llm_calls", 0)
                                        + result["data"].get("total_llm_calls", 0))
        self._emit_state(self.state, "", "error" if self.error else "success")
        return self.get_result()

    def _generic_plan(self, pipeline):
        titles = {"READ_PAPER": "论文解析", "FIND_RESOURCES": "资源定位",
                  "BUILD_ENV": "环境分析与配置", "EXECUTE_CODE": "代码执行"}
        stages = []
        for state, agent in pipeline:
            stages.append({"id": _MAIN_PHASE_IDS[state], "agent": agent.name, "title": titles[state],
                           "description": "执行本阶段工作并记录实际结果。", "status": "waiting"})
        stages += [{"id": "reserve_optimization", "agent": "Optimizer", "title": "智能优化（预留接口）",
                    "description": "当前版本尚未开放。", "status": "skipped"},
                   {"id": "generate_report", "agent": "ReportGenerator", "title": "报告生成",
                    "description": "汇总真实命令、输出和退出状态。", "status": "waiting"}]
        return stages

    def _emit_agent_completion(self, state_name, agent, result, attempt):
        status, reason, outcome = "success", None, "completed"
        if state_name == 'READ_PAPER' and (result.get('reading_coverage') or {}).get('complete') is False:
            status, reason, outcome = 'error', '论文全文阅读未完成', 'reading_incomplete'
        elif state_name == "EXECUTE_CODE":
            final = (result or {}).get("final") or {}
            if (result.get("success") is False or result.get("not_runnable")
                    or final.get("success") is False or final.get("timed_out") or final.get("cancelled")
                    or final.get("exit_code") not in (None, 0)):
                status, outcome = "error", "execution_failed"
                reason = result.get("reason") or final.get("reason") or final.get("stderr") or "执行输出表明本阶段未成功。"
        self._emit_state(state_name, agent.name, status, phase_id=_MAIN_PHASE_IDS[state_name],
                         attempt=attempt, reason=str(reason)[:600] if reason else None, outcome=outcome)

    def _reserved_optimization(self, input_data: dict) -> dict:
        requested = input_data.get("enable_optimization", self.enable_optimization) is True
        return {"optimized": False, "requested": requested, "available": False,
                "status": "not_implemented" if requested else "disabled",
                "reason": ("智能优化接口已预留，当前版本尚未开放。" if requested
                           else "智能优化未启用；当前版本仅保留未来接口。")}

    def _handoff_result(self, state_name):
        """Deliver the preceding role's actual result to the next role's prompt."""
        session = current_collaboration()
        if session is None:
            return
        if state_name == 'READ_PAPER':
            paper = self.data.get('paper_info') or {}
            session.send('PaperReader', 'ResourceFinder', 'handoff', {
                'paper': {key: paper.get(key) for key in ('title', 'method', 'dataset', 'dependencies')},
                'reading_coverage': self.data.get('reading_coverage', {}),
                'objective': 'Locate the original implementation using paper evidence.'})
        elif state_name == 'FIND_RESOURCES':
            resources = self.data.get('resources') or {}
            session.send('ResourceFinder', 'EnvBuilder', 'handoff', {
                key: resources.get(key) for key in
                ('code_repo_url', 'selected_repo', 'selection_evidence', 'repository_identity')})
        elif state_name == 'BUILD_ENV':
            environment = self.data.get('env_config') or {}
            session.send('EnvBuilder', 'CodeExecutor', 'handoff', {
                key: environment.get(key) for key in ('required_packages', 'python_version', 'requirements_txt')})
        elif state_name == 'EXECUTE_CODE':
            execution = self.data.get('execution') or {}
            session.send('CodeExecutor', 'ReportGenerator', 'result', {
                key: execution.get(key) for key in ('success', 'executed', 'exit_code', 'cancelled', 'timed_out')})
        session.attach(self.data)

    def _merge_result(self, state_name: str, result: dict) -> None:
        """将 Agent 输出合并进数据上下文。"""
        if state_name == "READ_PAPER":
            self.data["paper_info"] = result.get("paper_info", {})
            self.data["raw_text"] = result.get("raw_text", "")
            for key in ('reading_context', 'reading_coverage', 'reading_batches', 'reading_originals'):
                if key in result:
                    self.data[key] = result[key]
            self.data["extracted_code_urls"] = result.get("extracted_code_urls", [])
            self.data["extracted_repository_links"] = result.get("extracted_repository_links", [])
            if result.get("pdf_input"):
                self.data["pdf_input"] = result["pdf_input"]
        elif state_name == "FIND_RESOURCES":
            self.data["resources"] = result.get("resources", {})
        elif state_name == "BUILD_ENV":
            self.data["env_config"] = result.get("env_config", {})
        elif state_name == "EXECUTE_CODE":
            self.data["execution"] = result
            for key in ("reproduction_scope", "execution_source", "repository_executed"):
                if key in result:
                    self.data[key] = result[key]
            if result.get("effective_env_config"):
                self.data["env_config"] = result["effective_env_config"]

    def _optimization_skip_reason(self) -> str:
        """优化未触发的原因（区分"复现失败"/"压根没跑起来"/"跑了但信息不足"）。"""
        validation = self.data.get("validation", {}) or {}
        if validation.get("status") == "not_runnable":
            return f"代码未能运行，无法优化（{validation.get('reason', '未运行')}）"
        if validation.get("status") == "best_effort":
            return "代码为尽力而为的占位实现（论文信息不足），无法作为优化基线"
        if validation.get("status") == "no_reference_metrics":
            return "论文未声明参考指标数值，无法确认复现基线，跳过优化"
        if validation.get("status") in {"execution_failed", "execution_incomplete", "invalid_metrics"}:
            return f"执行或指标证据未通过核验，跳过优化（{validation.get('reason', '证据无效')}）"
        if validation.get("status") == "smoke_passed":
            return "仅冒烟通过，尚无完整实验基线，跳过优化"
        return "复现未成功,跳过优化"

    # ---------------- 三层存储：懒加载与 manifest ----------------

    def _fetch_resources(self) -> None:
        """FIND_RESOURCES 后按需懒加载代码/数据集/权重到 L0。

        只拉当前任务最小集；占位引用归一化为空。显式固定版本获取失败
        必须停止后续执行，其余可选资源的下载失败只记录 WARNING。
        """
        rm = self.resource_manager
        resources = self.data.get("resources", {}) or {}
        paper_id = self.data.get("paper_id", "")
        # P1-⑨: 确定性发现链选中的仓库为权威主线，LLM 猜测仅兜底
        discovery = resources.get("repo_discovery") or {}
        code_url = self._clean_ref(
            discovery.get("selected_repo")
            or resources.get("code_repo_url", ""))
        # Mock demonstrations must remain offline even for curated known titles.
        if self.mock_mode:
            code_url = ""
        pinned_revision = discovery.get("pinned_revision") or ""
        dataset_name = self._clean_ref(resources.get("dataset_url", ""))
        weights_ref = self._clean_ref(
            resources.get("weights_url") or resources.get("weights_ref", ""))
        # 复现模式: ResourceFinder 的决策优先（考虑显式 full/内存），
        # 无决策时回退 storage.repro_level（默认 smoke）
        repro_mode = resources.get("repro_mode") or {}
        level = (repro_mode.get("effective_mode")
                 or (self.data.get("storage") or {}).get(
                     "repro_level", "smoke")) or "smoke"
        try:
            code = rm.fetch_code(paper_id, code_url, revision=pinned_revision)
        except Exception as exc:
            if code_url and pinned_revision:
                raise RuntimeError(f"固定仓库版本获取失败，停止执行：{str(exc)[-200:]}") from exc
            self.logger.log("Orchestrator", "fetch_resources", "WARNING",
                            f"资源拉取失败，不阻断流水线: {str(exc)[-200:]}")
            return
        self.data.setdefault("storage", {})["fetched"] = {"code": code}
        if code_url and pinned_revision and (not code.get("path") or not code.get("resolved_sha")):
            raise RuntimeError("固定仓库版本获取失败，停止执行：" + code.get("detail", code.get("state", "")))
        if code.get("resolved_sha") and code.get("path"):
            self.data["repository"] = dict(code)
        try:
            fetched = {
                "code": code,
                "dataset": rm.fetch_dataset(paper_id, dataset_name,
                                            level=level),
                "weights": rm.fetch_weights(paper_id, weights_ref),
            }
            self.data["storage"]["fetched"] = fetched
        except Exception as exc:
            self.logger.log("Orchestrator", "fetch_resources", "WARNING",
                            f"资源拉取失败，不阻断流水线: {str(exc)[-200:]}")

    def _finalize_storage(self) -> None:
        """COMPLETED 前落盘资源 manifest 与存储统计。

        依赖 ResourceManager 的存量兼容格式（paper_id / created_at /
        resources / paper_title / code_url / dataset_name）；失败仅告警，
        不影响报告生成。
        """
        rm = self.resource_manager
        resources = self.data.get("resources", {}) or {}
        paper_id = self.data.get("paper_id", "")
        try:
            manifest = rm.build_manifest(
                paper_id=paper_id,
                paper_title=self.data.get("paper_title", ""),
                code_url=self._clean_ref(
                    resources.get("code_repo_url", "")),
                dataset_name=self._clean_ref(
                    resources.get("dataset_url", "")),
                weights_ref=self._clean_ref(
                    resources.get("weights_url") or
                    resources.get("weights_ref", "")),
                code_snapshot=(self.data.get("storage", {}).get("fetched") or {}).get("code"))
            path = rm.save_manifest(manifest)
            stats = rm.stats()
            storage = self.data.setdefault("storage", {})
            storage["manifest"] = manifest
            storage["manifest_path"] = path
            storage["stats"] = stats
            self.logger.log("Orchestrator", "finalize_storage", "SUCCESS",
                            f"资源清单已落盘: {path}")
        except Exception as exc:
            self.logger.log("Orchestrator", "finalize_storage", "WARNING",
                            f"资源清单落盘失败: {str(exc)[-200:]}")

    @staticmethod
    def _clean_ref(ref: str) -> str:
        """'未找到' 等占位文本归一化为空引用。"""
        if not ref:
            return ""
        if ref.strip().lower() in ("未找到", "未知", "无", "none", "n/a",
                                   "null", "nan"):
            return ""
        return ref.strip()

    def _materialize_workspace(self, code: str) -> None:
        """把复现代码写入优化工作区（run.py），供真实优化闭环使用。"""
        if not code or not code.strip() or not self.workspace_dir:
            self.logger.log("Orchestrator", "materialize_workspace", "WARNING",
                            "无可用代码或未配置工作区,不落盘")
            return
        ws = Path(self.workspace_dir)
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "run.py").write_text(code, encoding="utf-8")
        self.logger.log("Orchestrator", "materialize_workspace", "SUCCESS",
                        f"复现代码已物化到工作区: {ws / 'run.py'}")

    def _fail(self, stage: str, message: str) -> None:
        """进入 ERROR 状态并记录日志。"""
        self.state = "ERROR"
        self.error = message
        if (stage in {"READ_PAPER", "FIND_RESOURCES"} and self.data.get("pdf_path")
                and self.data.get("repository_executed") is False
                and not self.data.get("execution") and not self.data.get("validation")):
            self.data["validation"] = {"status": "analysis_failed", "failure_phase": stage,
                                       "reason": message, "paper_metrics_verified": False,
                                       "is_reproduced": None}
            if self.data.get("strict_validation") is True:
                self.data["strict_validation"] = {"requested": True, "status": "unavailable",
                                                  "reason": message}
        investigation = current_investigation()
        if investigation:
            # Parsing/discovery failures precede the repository service's run
            # directory. Give those failures the same durable evidence/report
            # lifecycle rather than losing them before repository execution.
            if not self.data.get('run_dir'):
                import uuid
                from src.environment_lifecycle import bind_environment_run
                directory = Path(self.resource_manager.data_root) / 'runs' / ('task_' + uuid.uuid4().hex)
                directory.mkdir(parents=True, exist_ok=False)
                self.data.update(run_dir=str(directory.resolve()),
                                 report_path=str((directory / 'report.md').resolve()))
                bind_environment_run(directory)
            investigation.attach(self.data, self.data['run_dir'])
            investigation.record_issue(message, evidence={'stage': stage}, role='Coordinator')
        if stage == "FIND_RESOURCES" and self.data.get("pdf_path") and not self.mock_mode:
            self.data["repository_fallback"] = {"available": True,
                "pdf_sha256": (self.data.get("pdf_input") or {}).get("sha256"),
                "reason": message, "action": "用户可补充 GitHub 仓库地址后重试"}
        self.logger.log("Orchestrator", stage, "ERROR", f"阶段失败: {message}")

    def _accumulate_llm_calls(self, result: dict) -> None:
        """将 Agent 输出的 llm_calls 增量累计进全局预算统计。"""
        calls = int((result or {}).get("llm_calls", 0) or 0)
        if calls:
            self.data["total_llm_calls"] = (
                self.data.get("total_llm_calls", 0) + calls)
            self.logger.add_llm_calls(calls)

    def get_result(self) -> dict:
        """获取最终结果。"""
        investigation = current_investigation()
        if investigation:
            investigation.attach(self.data, self.data.get('run_dir'))
            if self.error and 'report' not in self.data:
                self.data['audit_stats'] = self.logger.get_stats()
                try:
                    self.data.update(self.agents['reporter'].run(self.data))
                except Exception as exc:
                    self.data['report'] = ''
                    self.logger.log('ReportGenerator', 'early_failure_report', 'ERROR', str(exc))
        result = {
            "state": self.state,
            "error": self.error,
            "data": self.data,
            "audit_logs": self.logger.get_summary(),
            "audit_stats": self.logger.get_stats(),
        }
        if investigation and self.data.get('run_dir'):
            from src.method_adapters import write_json
            directory = Path(self.data['run_dir'])
            write_json(directory / 'result.json', result)
            if self.data.get('report'):
                (directory / 'report.md').write_text(self.data['report'], encoding='utf-8')
        return result

    def get_state_machine(self) -> list:
        """返回状态机定义。"""
        return [{"state": s, "transitions": self._get_transitions(s)}
                for s in self.STATES]

    def _get_transitions(self, state: str) -> list:
        """获取状态的合法转移。"""
        transitions = {
            "INIT": ["READ_PAPER"],
            "READ_PAPER": ["FIND_RESOURCES", "ERROR"],
            "FIND_RESOURCES": ["BUILD_ENV", "ERROR"],
            "BUILD_ENV": ["EXECUTE_CODE", "ERROR"],
            "EXECUTE_CODE": ["GENERATE_REPORT", "ERROR"],
            "OPTIMIZING": ["OPTIMIZED", "ERROR"],
            "OPTIMIZED": ["GENERATE_REPORT"],
            "GENERATE_REPORT": ["COMPLETED", "ERROR"],
            "COMPLETED": [],
            "ERROR": ["INIT"],
        }
        return transitions.get(state, [])
