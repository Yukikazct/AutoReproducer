"""Run a fixed repository command plan without rewriting its source files.

This is a local, trusted-repository runner. Docker plans are rejected explicitly;
the existing single-script Docker executor is not a repository sandbox.
"""
import codecs
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from src.agents.code_executor import CodeExecutorAgent, DEPS_CACHE_ROOT, reqs_digest
from src.execution_artifacts import collect_images
from src.execution_plan import declared_paths, plan_steps
from src.safety.paths import filesystem_path, is_link, relative_path, workspace_path
from src.dependency_cache import DependencyCacheBusy
from src.process_lifecycle import CREATE_SUSPENDED, ProcessJob, termination_signals, validate_windows_venv
from src.posix_process_scope import managed_process_options
from src.peak_measurement import PeakSampler
from src.runtime_platform import runtime_fingerprint

# Evidence can be a model checkpoint; the report image budget is far too small.
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024


def _mark_cleanup_unconfirmed(record, errors):
    """Keep failed process cleanup machine-readable without claiming exit proof."""
    record.update(success=False, cleanup_unconfirmed=True, process_cleanup_confirmed=False,
                  cleanup_errors=list(dict.fromkeys(errors)))
    record['cleanup_receipt'] = {'status': 'error', 'process_cleanup_confirmed': False,
                                'errors': list(record['cleanup_errors'])}


class RepositoryRunner:
    def __init__(self, logger=None, executor=None):
        # Dependency and environment helpers do not call the LLM.
        self.executor = executor or CodeExecutorAgent(None, logger=logger)
        self.logger = logger or self.executor.logger

    def run_with_repairs(self, workspace, steps, env_config, *, llm, editable,
                         max_rounds=2, on_event=None, initial_execution=None,
                         verify_candidate=None, validate_patches=None, select_sources=None,
                         compatibility_source_files=None, execute_candidate=None):
        """Explicit compatibility-repair mode for a caller-owned isolated tree.

        Ordinary run() never rewrites author sources. This separate entry point
        requires a whitelist and retains each proposal, diff and real retry.
        """
        from src.repository_repairer import RepositoryRepairer
        from src.safety.patch_policy import PatchPolicy
        if compatibility_source_files and (validate_patches is None or verify_candidate is None):
            raise ValueError('Compatibility filename scope requires proposal and execution validators')
        repairer = RepositoryRepairer(self, llm, PatchPolicy(editable=editable,
            compatibility_source_files=compatibility_source_files), max_rounds=max_rounds)
        return repairer.run(workspace, steps, env_config, on_event=on_event,
                            initial_execution=initial_execution, verify_candidate=verify_candidate,
                            validate_patches=validate_patches, select_sources=select_sources,
                            execute_candidate=execute_candidate)

    @staticmethod
    def cached_environment(env_config):
        runtime = runtime_fingerprint(env_config.get('python_executable'))
        return DEPS_CACHE_ROOT / "repository" / runtime / reqs_digest(env_config["requirements_txt"])

    @staticmethod
    def _contained(root, relative, kind):
        return workspace_path(root, relative, kind, must_exist=True)

    @staticmethod
    def _check_tree(root):
        for directory, dirs, files in os.walk(root, followlinks=False):
            for name in dirs + files:
                path = Path(directory) / name
                if is_link(path):
                    raise ValueError(f"repository symlinks are unsupported: {path.relative_to(root)}")

    def _plan(self, root, steps):
        if not isinstance(steps, list) or not steps:
            raise ValueError("repository plan requires at least one step")
        planned, identifiers = [], set()
        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("each repository step must be an object")
            identifier = step.get("id", "")
            if (not isinstance(identifier, str)
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier)
                    or identifier in identifiers):
                raise ValueError("step ids must be unique safe file names")
            identifiers.add(identifier)
            argv = step.get("argv")
            if (not isinstance(argv, list) or not argv
                    or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in argv)):
                raise ValueError(f"invalid argv for step {identifier}")
            argv = list(argv)
            selected_python = str((getattr(self.executor, 'env_config', None) or {}).get('python_executable') or sys.executable)
            python = argv[0] in {"python", "python3", sys.executable, selected_python}
            if python:
                argv[0] = selected_python
            cwd = self._contained(root, step.get("cwd", "."), "cwd")
            if not cwd.is_dir():
                raise ValueError(f"cwd is not a directory: {cwd}")
            if python:
                # -c/-m are supported for import checks. Ordinary script paths
                # must resolve inside the same repository, including nested cwd.
                for arg in argv[1:]:
                    if arg in {"-c", "-m"}:
                        break
                    if not arg.startswith("-"):
                        script = self._contained(root, cwd.relative_to(root) / relative_path(arg, "script"), "script")
                        if not script.is_file():
                            raise ValueError(f"script is not a file: {arg}")
                        break
            else:
                executable = relative_path(argv[0], "executable")
                if "/" in argv[0] or "\\" in argv[0]:
                    self._contained(root, cwd.relative_to(root) / executable, "executable")
            timeout = step.get("timeout_s")
            if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                       or not math.isfinite(timeout) or timeout <= 0):
                raise ValueError(f"invalid timeout_s for step {identifier}")
            extra_env = step.get("env", {})
            if (not isinstance(extra_env, dict)
                    or any(not isinstance(k, str) or not k or "=" in k or "\x00" in k
                           or not isinstance(v, str) or "\x00" in v
                           for k, v in extra_env.items())):
                raise ValueError(f"invalid environment for step {identifier}")
            dependencies = step.get("depends_on", [])
            if (not isinstance(dependencies, list)
                    or any(not isinstance(dep, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", dep)
                           for dep in dependencies) or len(set(dependencies)) != len(dependencies)
                    or identifier in dependencies or not set(dependencies) <= identifiers):
                raise ValueError(f"invalid depends_on for step {identifier}")
            planned.append({"id": identifier, "argv": argv, "cwd": str(cwd),
                            "timeout_s": None if timeout is None else float(timeout), "env": dict(extra_env),
                            "kind": step.get("kind", "run"), "depends_on": list(dependencies),
                            "requires": declared_paths(step.get("requires"), identifier,
                                                       "requires", allow_glob=False),
                            "artifacts": declared_paths(step.get("artifacts"), identifier,
                                                        "artifacts", allow_glob=True),
                            "required": step.get("required", True) is not False})
        return planned

    def _capture(self, root, run_dir, step, emit):
        """Copy declared evidence into the run directory, hashing what was found.

        Collection failures never change a step's verdict: one mistyped glob must not
        turn an experiment that genuinely ran into a reported failure.
        """
        captured = []
        for declared in step["artifacts"]:
            entry = {"path": declared["path"], "matched": False}
            try:
                pattern = relative_path(declared["path"], "artifact")
                matches = sorted(path for path in root.glob(str(pattern)) if path.is_file())
                # A matched file is only evidence if every directory above it is real.
                matches = [path for path in matches
                           if not any(is_link(root / part) for part in
                                      path.parent.relative_to(root).parts)]
                if not matches:
                    entry["reason"] = "not found"
                elif sum(path.stat().st_size for path in matches) > MAX_ARTIFACT_BYTES:
                    entry["reason"] = "too large to copy"
                else:
                    entry["files"] = []
                    for path in matches:
                        relative = path.relative_to(root).as_posix()
                        raw = path.read_bytes()
                        destination = (run_dir / "artifacts" / step["id"] / relative)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(raw)
                        entry["files"].append({"path": relative, "bytes": len(raw),
                                               "sha256": hashlib.sha256(raw).hexdigest(),
                                               "captured_to": str(destination)})
                    entry.update(matched=True,
                                 bytes=sum(item["bytes"] for item in entry["files"]))
                    emit({"type": "repository_artifact", "step_id": step["id"],
                          "path": declared["path"], "files": entry["files"]})
            except (OSError, ValueError) as exc:
                entry["reason"] = str(exc)
            captured.append(entry)
        return captured

    def _unmet_requirement(self, root, step):
        """The first prerequisite path a step needs that no earlier step produced."""
        for declared in step["requires"]:
            try:
                path = workspace_path(root, declared["path"], "requirement")
            except ValueError as exc:
                return f"{declared['path']} ({exc})"
            if not path.is_file() or not path.stat().st_size:
                return declared["path"]
        return None

    @staticmethod
    def _kill_group(process):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                # macOS can reject a group whose leader has already exited.
                # Timeout termination happens while the supervisor is alive.
                if process.poll() is None:
                    process.kill()
                    return "process-group cleanup was denied; only the direct process was terminated"
                return "process-group cleanup was denied; descendant termination is unconfirmed"
        elif process.poll() is None:
            # Windows does not expose killpg. taskkill /T terminates the
            # supervisor's complete descendant tree, while it is still alive.
            try:
                killed = subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=5, shell=False)
                if killed.returncode != 0 and process.poll() is None:
                    process.kill()
                    return "process-tree cleanup failed: " + (killed.stderr or killed.stdout).strip()
            except (OSError, subprocess.SubprocessError) as exc:
                if process.poll() is None:
                    process.kill()
                return f"process-tree cleanup failed: {exc}"
        return None

    def _execute(self, root, step, run_dir, emit):
        started = time.monotonic()
        stdout_path = run_dir / f"{step['id']}.stdout.log"
        stderr_path = run_dir / f"{step['id']}.stderr.log"
        record = {k: step[k] for k in ("id", "argv", "cwd", "timeout_s", "kind", "required")}
        identity = {"execution_id": run_dir.name,
                    "step_index": step["step_index"], "step_count": step["step_count"]}
        record.update(identity)
        record.update(stage="full", executed=False, stdout_path=str(stdout_path),
                      stderr_path=str(stderr_path))
        process, timed_out, group_killed = None, False, False
        interrupted, cleanup_failure, job = None, None, None
        sampler = None
        exit_code, diagnostic, cleanup_errors = -2, "", []

        def stop_sampler():
            """Stop the peak sampler once and keep only a meaningful receipt."""
            nonlocal sampler
            if sampler is None:
                return
            try:
                receipt = sampler.stop()
            finally:
                sampler = None
            # A step that ends before the first sample says nothing about memory;
            # keep the receipt only when it measured or when the silence matters.
            if receipt.get('status') == 'measured' or time.monotonic() - started >= 2:
                record['measurement'] = receipt
        # Plot helpers live beside the logs, not inside the author repository.
        environment = self.executor._exec_env(str(run_dir))
        prepared_pythonpath = environment.get('PYTHONPATH', '')
        environment.update(step["env"])
        import_roots = []
        for relative in (self.executor.env_config or {}).get('repository_pythonpath', []):
            directory = workspace_path(root, relative, 'repaired repository import root', must_exist=True)
            if not directory.is_dir():
                raise ValueError('repository import root is not a directory: ' + relative)
            import_roots.append(str(directory))
        # Entry points under examples/ or scripts/ still need the repository's
        # top-level packages, rather than an unrelated installed namesake.
        environment["PYTHONPATH"] = os.pathsep.join(
            dict.fromkeys(part for part in (str(root), *import_roots,
                environment.get("PYTHONPATH", ""), prepared_pythonpath) if part))
        environment["PYTHONUNBUFFERED"] = "1"
        environment["AUTOREPRO_PARENT_PID"] = str(os.getpid())
        supervisor = Path(__file__).with_name("sandbox_timeout.py")
        limit = step["timeout_s"]
        command = [sys.executable, "-S", str(supervisor), "execution",
                   "none" if limit is None else str(limit + 1.0), *step["argv"]]
        gate = run_dir / f"{step['id']}.start"
        if os.name == "nt":
            command = command[:5] + ["--start-gate", str(gate)] + command[5:]
        try:
            emit({"type": "repository_step", "step_id": step["id"],
                  "status": "running", **record})
            self._check_tree(root)
            # Recheck cwd/script after earlier steps may have created files. Only the
            # on-disk fields are revalidated: depends_on names ids from the full list,
            # and handed one step alone those ids are legitimately absent.
            recheck = {key: value for key, value in step.items() if key != "depends_on"}
            self._plan(root, [{**recheck, "cwd": str(Path(step["cwd"]).relative_to(root))}])
            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                job = ProcessJob()
                process = subprocess.Popen(command, cwd=step["cwd"], env=environment,
                                           stdout=out, stderr=err, shell=False,
                                           **managed_process_options(),
                                           # Suspend first so the job object claims the
                                           # supervisor before it can spawn descendants;
                                           # NEW_PROCESS_GROUP isolates console Ctrl+C so
                                           # only the driver cancels first, while the
                                           # supervisor stays alive for tree cleanup.
                                           creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED) if os.name == "nt" else 0)
                job.assign(process)
                job.resume(process)
                if os.name == "nt":
                    gate.touch()
                record["executed"] = True
                # Measure this real run instead of projecting its cost from the
                # static plan. Sampling only observes; it never touches argv.
                try:
                    sampler = PeakSampler(process.pid).start()
                except Exception:  # Observation must never break the run it measures.
                    sampler = None
                with stdout_path.open("rb") as out_tail, stderr_path.open("rb") as err_tail:
                    tails = {"stdout": out_tail, "stderr": err_tail}
                    decoders = {key: codecs.getincrementaldecoder("utf-8")("replace")
                                for key in tails}

                    def output(final=False):
                        for stream, reader in tails.items():
                            chunk = reader.read() if final else reader.read(65536)
                            text = decoders[stream].decode(chunk, final=final)
                            if text:
                                emit({"type": "repository_output", "step_id": step["id"],
                                      "stream": stream, "text": text, **identity})

                    # The host owns the process group and acts before the
                    # standalone supervisor's fallback deadline, while the
                    # group leader is still alive (required on macOS).
                    deadline = None if limit is None else time.monotonic() + limit
                    while process.poll() is None:
                        output()
                        if deadline is not None and time.monotonic() >= deadline:
                            timed_out = True
                            job.close()
                            cleanup = self._kill_group(process)
                            if cleanup:
                                cleanup_errors.append(cleanup)
                            group_killed = True
                            break
                        time.sleep(0.1)
                    process.wait(timeout=5)
                    stop_sampler()
                    # The supervisor kills the immediate child on timeout;
                    # killing the process group also removes its descendants.
                    if not group_killed:
                        cleanup = self._kill_group(process)
                        if cleanup:
                            cleanup_errors.append(cleanup)
                    output(final=True)
                    exit_code = process.returncode
        except (KeyboardInterrupt, SystemExit) as exc:
            interrupted = exc
            diagnostic = f"repository step {step['id']} interrupted"
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            diagnostic = str(exc)
        finally:
            try:
                stop_sampler()
            except BaseException as exc:
                if record.get('executed'):
                    record['measurement'] = {'status': 'unavailable',
                                             'reason': f'采样器停止失败：{exc}'}
            try:
                if process is not None:
                    if job is not None:
                        job.close()
                    if not group_killed:
                        cleanup = self._kill_group(process)
                        if cleanup:
                            cleanup_errors.append(cleanup)
                    process.wait(timeout=5)
                elif job is not None:
                    job.close()
            except BaseException as exc:
                cleanup_errors.append(f'process cleanup raised {type(exc).__name__}: {exc}')
                cleanup_failure = exc
        if cleanup_errors:
            _mark_cleanup_unconfirmed(record, cleanup_errors)
            record['process_exit_code'] = process.returncode if process is not None else None
            from src.environment_lifecycle import retain_unconfirmed_processes
            receipt = retain_unconfirmed_processes(
                self.executor._dependency_lock_root(), record['cleanup_receipt'])
            self.executor.env_config.update(process_cleanup_confirmed=False, cleanup_receipt=receipt)
        failure = interrupted or cleanup_failure
        if failure is not None:
            # Preserve cancellation or the original cleanup exception. Callers
            # must retain the environment when process termination is unproven.
            failure.repository_step_record = record
            if cleanup_errors:
                failure.process_cleanup_confirmed = False
                failure.cleanup_receipt = record['cleanup_receipt']
        if interrupted is not None:
            # Retain a cancellation record even if later artifact/log bookkeeping
            # fails; those failures must not replace the caller's interruption.
            record.update(success=False, exit_code=130, stdout="", stderr=diagnostic,
                          timed_out=False, cancelled=True, artifacts=[])
            interrupted.repository_step_record = record
        try:
            stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
            raw_stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
            stderr, phase = CodeExecutorAgent._decode_docker_phase(raw_stderr)
            timed_out = timed_out or bool(phase.get("timeout"))
            if interrupted is not None:
                timed_out, exit_code = False, 130
            elif timed_out:
                exit_code = 124
                diagnostic = f"repository step {step['id']} timed out after {step['timeout_s']:g}s"
            if cleanup_errors:
                diagnostic += ("; " if diagnostic else "") + "; ".join(cleanup_errors)
                if exit_code == 0:
                    exit_code = -2
            if diagnostic:
                stderr += ("\n" if stderr and not stderr.endswith("\n") else "") + diagnostic + "\n"
                with stderr_path.open("a", encoding="utf-8") as stream:
                    stream.write(diagnostic + "\n")
            if not stdout_path.exists():
                stdout_path.write_text("", encoding="utf-8")
            record.update(success=exit_code == 0, exit_code=exit_code, stdout=stdout,
                          stderr=stderr, timed_out=timed_out, cancelled=interrupted is not None,
                          elapsed_s=round(time.monotonic() - started, 3))
            # Declared evidence is captured whatever the verdict was; a failed step's
            # partial output is often the thing a later diagnosis needs.
            record["artifacts"] = self._capture(root, run_dir, step, emit) if step["artifacts"] else []
            (run_dir / f"{step['id']}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            emit({"type": "repository_step", "step_id": step["id"],
                  "status": "interrupted" if interrupted is not None else "success" if record["success"] else "error", **record})
        except BaseException as exc:
            if failure is None:
                raise
            failure.add_note(f'repository cleanup evidence collection failed: {exc}')
        if failure is not None:
            raise failure
        return record

    @termination_signals()
    def run(self, workspace, steps, env_config, use_docker=False, on_event=None):
        """Emit an invocation verdict after dependency cleanup and result collection."""
        invocation = {"execution_id": None, "emit": None}
        previous_executor_events = getattr(self.executor, 'on_event', None)
        result, failure = None, None
        try:
            result = self._run_invocation(workspace, steps, env_config, use_docker,
                                          on_event, invocation=invocation)
            return result
        except BaseException as exc:
            failure = exc
            raise
        finally:
            self.executor.on_event = previous_executor_events
            if invocation["execution_id"] is not None:
                status = ("interrupted" if isinstance(failure, (KeyboardInterrupt, SystemExit))
                          or (result is not None and (result.get("cancelled") or result.get("interrupted")))
                          else "error" if failure is not None
                          else "success" if result is not None and result.get("success") is True
                          else "error")
                try:
                    invocation["emit"]({"type": "execution_run",
                                        "execution_id": invocation["execution_id"],
                                        "status": status})
                except BaseException:
                    if failure is None:
                        raise

    def _run_invocation(self, workspace, steps, env_config, use_docker=False,
                        on_event=None, *, invocation):
        """Execute the plan's argv steps in order; halt at the first required failure.

        Accepts either a validated ExecutionPlan or a bare reviewed step list.
        Each run retains full logs, metadata and declared evidence in a unique
        sibling directory, so a discarded workspace cannot erase what actually ran.
        Event callbacks observe progress; observer failures cannot interrupt a
        running process or overwrite its execution verdict.
        """
        attempts, warnings, skipped = [], [], []
        result = {"mode": "repository", "success": False, "executed": False,
                  "attempts": attempts, "stages": attempts, "steps": attempts,
                  "skipped": skipped, "step_artifacts": [],
                  "artifacts": [], "artifact_warnings": warnings, "llm_calls": 0}

        def retain_cleanup_failure(exc):
            record = getattr(exc, 'repository_step_record', None)
            if record is not None:
                if not any(item is record for item in attempts):
                    attempts.append(record)
                result['final'] = dict(record)
            result['executed'] = any(item.get('executed') for item in attempts)
            receipt = getattr(exc, 'cleanup_receipt', {})
            _mark_cleanup_unconfirmed(result, receipt.get('errors') or [str(exc)])
            exc.execution = result
            if result.get('run_dir'):
                try:
                    (Path(result['run_dir']) / 'execution.json').write_text(
                        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                except (OSError, ValueError, TypeError) as evidence_error:
                    exc.add_note(f'cleanup failure record could not be saved: {evidence_error}')

        def emit(event):
            if on_event is not None:
                try:
                    on_event(event)
                except Exception as exc:
                    warnings.append(f"progress callback failed: {exc}")

        invocation["emit"] = emit

        def reject(reason, code=-2):
            result.update(not_runnable=True, reason=reason)
            result["final"] = {"stage": "full", "success": False, "executed": False,
                               "exit_code": code, "stdout": "", "stderr": reason,
                               "timed_out": code == 124}
            if "run_dir" in result:
                (Path(result["run_dir"]) / "execution.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            return result

        if use_docker:
            return reject("repository Docker execution is unsupported; choose local mode", -3)
        try:
            validate_windows_venv()
            supplied = Path(workspace)
            if supplied.is_symlink():
                raise ValueError("workspace must not be a symlink")
            root = supplied.resolve(strict=True)
            if not root.is_dir():
                raise ValueError("workspace must be an existing directory")
            self._check_tree(root)
            self.executor.env_config = dict(env_config or {})
            planned = self._plan(root, plan_steps(steps))
            # Logs, process gates and captured evidence can exceed MAX_PATH even
            # when the author's cwd and script fit. Only format our owned record
            # tree; preserve the reviewed author paths and command unchanged.
            records_root = Path(filesystem_path(root.parent / ".autorepro_repository_runs"))
            if is_link(records_root):
                raise ValueError("execution records directory must not be a symlink or junction")
            records_root.mkdir(exist_ok=True)
            run_dir = records_root / uuid.uuid4().hex
            run_dir.mkdir()
            result["run_dir"] = str(run_dir)
            invocation["execution_id"] = run_dir.name
            self.executor.on_event = lambda event: emit({**event, 'execution_id': run_dir.name})
            emit({"type": "execution_run", "execution_id": run_dir.name,
                  "status": "running"})
            # Native wheels cannot be shared across Python ABIs or machines.
            selected_python = self.executor.env_config.get('python_executable') or sys.executable
            runtime = runtime_fingerprint(selected_python)
            if (self.executor.env_config.get('runtime_fingerprint')
                    and self.executor.env_config['runtime_fingerprint'] != runtime):
                raise ValueError('训练解释器与冻结的运行环境指纹不一致')
            deps_root = DEPS_CACHE_ROOT / "repository" / runtime
            self.executor.deps_cache_root = deps_root
            self.executor.deps_lock_root = DEPS_CACHE_ROOT
            self.executor._deps_dir = None
            self.executor._base_deps_dirs = []
            self.executor._heal_dirs.clear()
            prepare_dir = run_dir / "environment_prepare"
            prepare_dir.mkdir()
            preparation_started = time.monotonic()
            observed_preparation = bool(self.executor.env_config.get("auto_prepare") or
                                        self.executor.env_config.get("dependency_health_check"))
            def save_environment(status, reason="", *, notify=True):
                config = self.executor.env_config
                environment = {"python": self.executor.env_config.get('python_version', sys.version),
                               "executable": selected_python,
                               "platform": sys.platform, "runtime": runtime,
                               "dependencies_path": self.executor._deps_dir,
                               "dependency_paths": ([self.executor._deps_dir, *self.executor._base_deps_dirs]
                                                    if self.executor._deps_dir else []),
                               "requirements_txt": config.get("requirements_txt", ""),
                               "preparation_path": str(prepare_dir), "status": status,
                               "preparation_elapsed_s": time.monotonic() - preparation_started,
                               **{name: config.get(name, []) for name in (
                                   "dependency_install_attempts", "dependency_health_attempts", "dependency_cache_repairs",
                                   "dependency_cache_maintenance", "dependency_temporary_files")},
                               "dependency_reuse": config.get('dependency_reuse')}
                if reason:
                    environment["reason"] = reason
                result["environment"] = environment
                result["effective_env_config"] = config
                (run_dir / "environment.json").write_text(
                    json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
                if observed_preparation and notify:
                    emit({"type": "repository_environment", "execution_id": run_dir.name,
                          "step_id": "environment_prepare", "step_index": 0, "step_count": len(planned),
                          "status": status, "reason": reason, "environment": environment})
            save_environment("running")
            with self.executor.dependency_scope(timeout=self.executor.env_config.get("cache_lock_timeout_s")):
                if (self.executor.env_config.get("require_prepared")
                        and not self.executor.env_config.get("auto_prepare")):
                    cached = self.cached_environment(self.executor.env_config)
                    if not (cached / ".ready").is_file():
                        deps_error = "实验环境尚未准备，请先准备实验环境；本次未安装或训练"
                    else:
                        deps_error = self.executor._check_local_dependency_health(
                            cached, self.executor.env_config["requirements_txt"], "cached")
                        if not deps_error:
                            self.executor._activate_dependency_environment(cached)
                else:
                    deps_error = self.executor._ensure_local_deps(str(prepare_dir))
                # The legacy helper's process-cache fast path does not set the
                # dependency directory on a newly constructed executor.
                requirements = self.executor.env_config.get("requirements_txt", "")
                if not requirements:
                    requirements = "\n".join(self.executor.env_config.get("required_packages", []) or [])
                if not deps_error and requirements and not self.executor._deps_dir:
                    cached_deps = deps_root / reqs_digest(requirements)
                    if (cached_deps / ".ready").is_file():
                        self.executor._deps_dir = str(cached_deps)
                save_environment("error" if deps_error else "success", deps_error or "")
                if deps_error:
                    return reject(deps_error, -4)
                if (self.executor.env_config.get("exclude_environment_preparation_from_deadline")
                        and self.executor.env_config.get("deadline_monotonic") is not None):
                    self.executor.env_config["deadline_monotonic"] += result["environment"]["preparation_elapsed_s"]
                # Linear halt: the first required failure stops everything after it.
                # A dependency graph is unnecessary because reviewed plans schedule each
                # step after its prerequisites; the authoring order is the running order.
                halted = None
                for step_index, step in enumerate(planned):
                    if halted is not None:
                        skipped.append({"id": step["id"], "not_run": "prerequisite_failed",
                                        "blocked_by": halted, "required": step["required"]})
                        emit({"type": "repository_step", "step_id": step["id"], "status": "skipped",
                              "not_run": "prerequisite_failed", "blocked_by": halted})
                        continue
                    # A prerequisite product can be absent even though every earlier step
                    # succeeded. Stopping here keeps a missing checkpoint from surfacing as
                    # a confusing failure deep inside the author's evaluator.
                    unmet = self._unmet_requirement(root, step)
                    if unmet is not None:
                        skipped.append({"id": step["id"], "not_run": "missing_requirement",
                                        "blocked_by": halted, "requirement": unmet,
                                        "required": step["required"]})
                        emit({"type": "repository_step", "step_id": step["id"], "status": "skipped",
                              "not_run": "missing_requirement", "requirement": unmet})
                        halted = step["id"]
                        continue
                    # Identity is 1-based: the position a viewer sees, not the list offset.
                    step = {**step, "step_index": step_index + 1, "step_count": len(planned)}
                    deadline = self.executor.env_config.get("deadline_monotonic")
                    if deadline is not None:
                        remaining = deadline - time.monotonic() - 2
                        if remaining <= 0:
                            return reject("实验总时间预算耗尽", 124)
                        step = {**step, "timeout_s": remaining if step["timeout_s"] is None
                                else min(step["timeout_s"], remaining)}
                    try:
                        record = self._execute(root, step, run_dir, emit)
                    except KeyboardInterrupt as exc:
                        record = getattr(exc, "step_record", None)
                        if record is not None:
                            attempts.append(record)
                        result.update(cancelled=True, success=False,
                                      executed=any(item["executed"] for item in attempts),
                                      final=record or {"success": False, "executed": False,
                                                       "exit_code": 130, "cancelled": True,
                                                       "stderr": "实验已中断", "stdout": ""})
                        for later in planned[step_index+1:]:
                            skipped.append({"id": later["id"], "not_run": "interrupted",
                                            "blocked_by": step["id"], "required": later["required"]})
                        exc.execution = result
                        try:
                            from src.artifact_io import write_json
                            write_json(run_dir / "execution.json", result)
                        except BaseException:
                            pass
                        raise
                    attempts.append(record)
                    result["executed"] = result["executed"] or record["executed"]
                    if record.get('cleanup_unconfirmed'):
                        _mark_cleanup_unconfirmed(result, record['cleanup_errors'])
                        halted = step['id']
                    elif not record["success"] and step["required"]:
                        halted = step["id"]
                # Every required step must have run and succeeded. A blocked step is a
                # failed verdict, never a "skipped/optional" one; an optional step may
                # fail on its own without dragging the experiment down.
                result["success"] = (not result.get('cleanup_unconfirmed') and not skipped
                                     and len(attempts) == len(planned)
                                     and all(s["success"] or not s["required"]
                                             for s in attempts))
                result["final"] = dict(attempts[-1]) if attempts else {
                    "stage": "full", "success": False, "executed": False, "exit_code": -2,
                    "stdout": "", "stderr": "所有步骤因前置条件未满足而未执行", "artifacts": []}
                result["effective_env_config"] = self.executor.env_config
                try:
                    collected = collect_images(str(root), "full", getattr(self.logger, "session_id", ""))
                    result["artifacts"] = collected["artifacts"]
                    warnings.extend(collected.get("artifact_warnings", []))
                except (ImportError, OSError, ValueError) as exc:
                    warnings.append(f"image collection failed: {exc}")
                result["final"]["artifacts"] = result["artifacts"]
                return result
        except (KeyboardInterrupt, SystemExit) as exc:
            record = getattr(exc, "repository_step_record", None)
            if record is not None:
                attempts.append(record)
            result.update(success=False, cancelled=True, status="interrupted",
                          executed=any(item.get("executed") for item in attempts))
            result["final"] = dict(record or {"stage": "full", "success": False, "executed": False,
                                             "exit_code": 130, "cancelled": True, "timed_out": False,
                                             "stdout": "", "stderr": "repository execution interrupted"})
            if getattr(exc, 'process_cleanup_confirmed', True) is False:
                retain_cleanup_failure(exc)
            exc.execution = result
            try:
                if result.get("environment", {}).get("status") == "running":
                    save_environment("interrupted", "实验环境准备已中断", notify=False)
                if "run_dir" in result:
                    (Path(result["run_dir"]) / "execution.json").write_text(
                        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            except BaseException:
                # Cancellation keeps its original identity even when persisting
                # the interrupted result or environment also fails.
                pass
            raise
        except DependencyCacheBusy as exc:
            if "run_dir" in result:
                save_environment("error", str(exc))
            return reject(str(exc), -4)
        except (OSError, ValueError, TypeError) as exc:
            if getattr(exc, 'process_cleanup_confirmed', True) is False:
                retain_cleanup_failure(exc)
                raise
            if result.get("environment", {}).get("status") == "running":
                save_environment("error", str(exc))
            return reject(str(exc))
        except BaseException as exc:
            if getattr(exc, 'process_cleanup_confirmed', True) is False:
                retain_cleanup_failure(exc)
            raise
        finally:
            # Scope-exit collection runs after preparation was persisted.
            # Refresh diagnostics without counting training as preparation.
            environment = result.get("environment")
            if environment is not None and "run_dir" in result:
                config = self.executor.env_config
                for name in ("dependency_cache_maintenance", "dependency_temporary_files"):
                    environment[name] = config.get(name, [])
                try:
                    (Path(result["run_dir"]) / "environment.json").write_text(
                        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
                    execution_path = Path(result["run_dir"]) / "execution.json"
                    if execution_path.is_file() or result.get('cleanup_unconfirmed'):
                        execution_path.write_text(
                            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                except (OSError, ValueError, TypeError) as exc:
                    warnings.append(f"environment maintenance record could not be saved: {exc}")
