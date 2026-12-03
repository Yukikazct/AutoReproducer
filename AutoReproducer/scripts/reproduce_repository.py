"""Run a fixed real-paper experiment, without paper review gates."""
import argparse
import getpass
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.repository_profiles import PROFILE_LABELS
from src.llm.llm_client import LLMClient
from frontend.llm_config import resolve_llm_config
from src.process_lifecycle import termination_signals, watch_parent_session


def Orchestrator(*args, **kwargs):
    # A bare compatible Python can bootstrap before importing app dependencies.
    from src.orchestrator import Orchestrator as implementation
    return implementation(*args, **kwargs)


@watch_parent_session()
@termination_signals()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=list(PROFILE_LABELS), default="dlinear_etth1_reference")
    parser.add_argument("--prepare-only", action="store_true", help="只校验代码、数据并保存计划，不安装依赖、不训练")
    parser.add_argument("--prepare-environment", action="store_true", help="方法预设：准备代码、数据、依赖和设备，不训练")
    parser.add_argument("--optimization", choices=["off", "suggest", "validate"], default="off")
    parser.add_argument("--max-candidates", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--budget-seconds", type=int, default=7200,
                        help="旧版参数，仅保留调用兼容；不限制作者代码运行时间")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--assess-resources", action="store_true", help="评估资源，跳过完整训练")
    actions.add_argument("--explore", action="store_true", help="完成原作者基线后，按资源预算尝试验证候选")
    parser.add_argument("--resource-probe", action="store_true", help="采样实际训练步校准资源估算")
    parser.add_argument("--resource-budget-seconds", type=int, default=900, help="探索总时间预算（15–7200 秒）")
    parser.add_argument("--vram-mib", type=int, help="探针和探索的 PyTorch 显存分配限额（MiB）")
    parser.add_argument("--offline", action="store_true", help="准备时只复用经版本/哈希校验的本地代码与数据；缺失即失败")
    parser.add_argument("--llm-review", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--analysis-mode", choices=["multi_agent", "public_protocol"], default="multi_agent", help=argparse.SUPPRESS)
    parser.add_argument("--result-review", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.prepare_only and args.prepare_environment:
        parser.error("--prepare-only and --prepare-environment are mutually exclusive")
    if args.prepare_environment and args.profile.startswith("dlinear"):
        parser.error("--prepare-environment is available for method experiment profiles")
    resource_options = None
    if args.assess_resources or args.resource_probe or args.explore or args.vram_mib is not None:
        from src.resource_assessment import normalize_resource_request
        if args.explore and args.profile not in ('neural_ode_spiral', 'siren_camera_quick'):
            parser.error('按预算验证候选目前支持 Neural ODE 与 SIREN 预设')
        try:
            resource_options = normalize_resource_request({
                'prepare_only': args.prepare_only, 'prepare_environment': args.prepare_environment,
                'resource_options': {'mode': 'assess' if args.assess_resources else 'explore' if args.explore else 'run',
                    'probe': args.resource_probe, 'budget_seconds': args.resource_budget_seconds,
                    'max_candidates': args.max_candidates, 'vram_mib': args.vram_mib}})
        except ValueError as exc:
            parser.error(str(exc))


    # Resolve hidden input before handing control to a noninteractive worker.
    # Python older than 3.11 can still bootstrap without tomllib.
    try:
        from src.local_llm_settings import load_local_llm_settings
    except ModuleNotFoundError as exc:
        if exc.name != "tomllib":
            raise
    else:
        load_local_llm_settings()
    use_llm_review = False  # Legacy CLI review flags cannot enable deleted stages.
    needs_llm = False
    args.optimization = "off"
    token = ""
    if needs_llm:
        token = os.environ.get("LLM_API_KEY") or (getpass.getpass("API Key (hidden): ") if sys.stdin.isatty() else "")

    from src.runtime_preparation import (
        runtime_requirement, prepare_runtime, run_owned_process, safe_runtime_diagnostic,
        release_worker_environment,
    )
    reason = runtime_requirement()
    if reason:
        print(reason, flush=True)
        prepared = prepare_runtime(Path(__file__).resolve().parents[1], offline=args.offline,
            progress_callback=lambda event: print(event.get("message", ""), flush=True))
        forwarded = list(argv) if argv is not None else sys.argv[1:]
        worker_env = os.environ.copy()
        if token:
            worker_env["LLM_API_KEY"] = token
        print("安全运行环境已就绪，正在执行预设；结束后输出完整结果。", flush=True)
        worker_cleaned, failure, cleanup = False, None, None
        def confirmed_cleanup():
            nonlocal worker_cleaned
            worker_cleaned = True
        try:
            completed = run_owned_process(
                [prepared.executable, "-X", "utf8", str(Path(__file__).resolve()), *forwarded],
                cwd=Path(__file__).resolve().parents[1], timeout_s=None, env=worker_env,
                on_cleanup=confirmed_cleanup,
            )
            worker_cleaned = True
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if worker_cleaned:
                try:
                    cleanup = release_worker_environment(prepared)
                except Exception as exc:
                    cleanup = {"status": "error", "errors": [{"reason": safe_runtime_diagnostic(exc)}]}
                if cleanup.get("errors") and failure is not None:
                    failure.add_note("工作进程环境自动释放失败：" + str(cleanup["errors"]))
        def private_output(value):
            for name in ("LLM_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "AUTOREPRO_GITHUB_TOKEN"):
                if worker_env.get(name):
                    value = value.replace(worker_env[name], "[REDACTED]")
            return value
        if completed.stdout:
            print(private_output(completed.stdout), end="", flush=True)
        if completed.stderr:
            print(safe_runtime_diagnostic(private_output(completed.stderr)), end="", file=sys.stderr, flush=True)
        if cleanup and cleanup.get("errors"):
            print("工作进程环境自动释放失败：" + str(cleanup["errors"]), file=sys.stderr, flush=True)
            return 1
        return completed.returncode

    def progress(event):
        if event.get("type") == "state":
            print(f"[{event['state']}] {event.get('agent', '')}: {event.get('status', '')}", flush=True)
        elif event.get("type") == "repository_output":
            print(event.get("text", ""), end="", flush=True)

    llm = None
    if needs_llm:
        cfg = resolve_llm_config(api_key=token)
        llm = LLMClient(**cfg, mock_mode=False, timeout=120, max_tokens=8192)
        del token, cfg
    result = Orchestrator(mock_mode=False, llm_client=llm).run({"experiment_profile": args.profile,
        "prepare_only": args.prepare_only, "offline": args.offline,
        **({"resource_options": resource_options} if resource_options is not None else {}),
        **({"prepare_environment": args.prepare_environment, "optimization_mode": args.optimization,
            "max_candidates": args.max_candidates, "budget_seconds": args.budget_seconds}
           if not args.profile.startswith("dlinear") else {}),
        "use_llm_review": use_llm_review, "analysis_mode": args.analysis_mode,
        "allow_result_summary_review": args.result_review and use_llm_review}, on_event=progress)
    data = result["data"]
    print(json.dumps({"state": result["state"], "error": result.get("error"),
                      "validation": data.get("validation"), "run_dir": data.get("run_dir"),
                      **({"resource_method": (data.get('resource_assessment') or {}).get('method'),
                          "resource_estimate": (data.get('resource_assessment') or {}).get('estimate'),
                          "optimization_status": (data.get('optimization') or {}).get('status')} if resource_options else {})},
                     ensure_ascii=False, indent=2))
    return 0 if result["state"] == "COMPLETED" and (
        data.get("validation") or {}).get("result_level") != "failed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("实验已中断，已有记录已保存。", file=sys.stderr, flush=True)
        raise SystemExit(130)
