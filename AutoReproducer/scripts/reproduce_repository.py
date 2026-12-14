"""Run a fixed real-paper experiment, without paper review gates."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.repository_profiles import PROFILE_LABELS
from src.process_lifecycle import termination_signals, watch_parent_session


def Orchestrator(*args, **kwargs):
    # A bare compatible Python can bootstrap before importing app dependencies.
    from src.orchestrator import Orchestrator as implementation
    return implementation(*args, **kwargs)


@watch_parent_session()
@termination_signals()
def main(argv=None):
    # Neither the local preset nor its bootstrap worker needs provider credentials.
    # The shared orchestrator otherwise reads these from the process environment.
    names = ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "AUTOREPRO_GITHUB_TOKEN")
    credentials = {name: os.environ.pop(name) for name in names if name in os.environ}
    try:
        return _run(argv, credentials.values())
    finally:
        os.environ.update(credentials)


def _run(argv, private_values):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=list(PROFILE_LABELS), default="dlinear_etth1_reference")
    parser.add_argument("--prepare-only", action="store_true", help="只校验代码、数据并保存计划，不安装依赖、不训练")
    parser.add_argument("--prepare-environment", action="store_true", help="方法预设：准备代码、数据、依赖和设备，不训练")
    # Accept obsolete options for existing invocations without advertising or applying them.
    parser.add_argument("--optimization", choices=["off", "suggest", "validate"], help=argparse.SUPPRESS)
    parser.add_argument("--budget-seconds", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--max-candidates", type=int, choices=[1, 2, 3], help=argparse.SUPPRESS)
    parser.add_argument("--offline", action="store_true", help="准备时只复用经版本/哈希校验的本地代码与数据；缺失即失败")
    parser.add_argument("--llm-review", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--analysis-mode", choices=["multi_agent", "public_protocol"], default="multi_agent", help=argparse.SUPPRESS)
    parser.add_argument("--result-review", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.prepare_only and args.prepare_environment:
        parser.error("--prepare-only and --prepare-environment are mutually exclusive")
    if args.prepare_environment and args.profile.startswith("dlinear"):
        parser.error("--prepare-environment is available for method experiment profiles")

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
        print("安全运行环境已就绪，正在执行预设；结束后输出完整结果。", flush=True)
        worker_cleaned, failure, cleanup = False, None, None
        def confirmed_cleanup():
            nonlocal worker_cleaned
            worker_cleaned = True
        try:
            completed = run_owned_process(
                [prepared.executable, "-X", "utf8", str(Path(__file__).resolve()), *forwarded],
                cwd=Path(__file__).resolve().parents[1], timeout_s=None, env=os.environ.copy(),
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
            for secret in private_values:
                if secret:
                    value = value.replace(secret, "[REDACTED]")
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

    request = {"experiment_profile": args.profile, "prepare_only": args.prepare_only, "offline": args.offline}
    if not args.profile.startswith("dlinear"):
        request["prepare_environment"] = args.prepare_environment
    result = Orchestrator(mock_mode=False).run(request, on_event=progress)
    data = result["data"]
    print(json.dumps({"state": result["state"], "error": result.get("error"),
                      "validation": data.get("validation"), "run_dir": data.get("run_dir")},
                     ensure_ascii=False, indent=2))
    return 0 if result["state"] == "COMPLETED" and (
        data.get("validation") or {}).get("result_level") != "failed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("实验已中断，已有记录已保存。", file=sys.stderr, flush=True)
        raise SystemExit(130)
