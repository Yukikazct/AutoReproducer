"""Fault-inject cached package damage; probes are real and pip is offline."""
import json
import importlib.metadata
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path
from unittest.mock import Mock

import pytest

import src.agents.code_executor as ce
from src.dependency_cache import reset_managed_environment
from src.resource_events import ResourceEventLogger
import src.repository_runner as repository
from src.runtime_platform import runtime_fingerprint


REQUIREMENTS = "native-demo==1.0"
MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    ce._INSTALLED_DEPS.clear()
    monkeypatch.setattr(ce, "DEPS_CACHE_ROOT", tmp_path / "deps")
    monkeypatch.setattr(ce, "PIP_INDEX_URL", MIRROR)
    monkeypatch.setattr(ce, "PIP_FIND_LINKS", "")
    monkeypatch.setattr(ce, "ResourceEventLogger", lambda: ResourceEventLogger(tmp_path / "events.jsonl"))
    yield
    ce._INSTALLED_DEPS.clear()


def package(directory, *, version="1.0", source="VALUE = 7\n", ready=False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "native_demo.py").write_text(source, encoding="utf-8")
    dist = directory / f"native_demo-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: native-demo\nVersion: {version}\n", encoding="utf-8")
    if ready:
        (directory / ".ready").write_text("ok\n", encoding="utf-8")


def executor():
    instance = ce.CodeExecutorAgent(None, logger=Mock())
    instance.env_config = {"requirements_txt": REQUIREMENTS, "dependency_health_check": True}
    return instance


def prepare(instance, tmp_path, name="prepare"):
    workdir = tmp_path / name
    workdir.mkdir()
    return instance._ensure_local_deps(str(workdir))


def fake_installer(monkeypatch, action):
    real_dependency_run = ce.CodeExecutorAgent._run_dependency_command
    calls = []

    def dependency_run(instance, command, **kwargs):
        if command[1:4] == ["-m", "pip", "install"]:
            directory = Path(command[command.index("--target") + 1])
            manifest = Path(command[command.index("-r") + 1]).read_text(encoding="utf-8")
            calls.append({"command": command, "manifest": manifest, "directory": directory})
            return action(directory, len(calls), command)
        assert command[1:3] == ["-I", "-c"], "only real isolated health probes may run"
        return real_dependency_run(instance, command, **kwargs)

    monkeypatch.setattr(ce.CodeExecutorAgent, "_run_dependency_command", dependency_run)
    return calls


@pytest.mark.parametrize("damage", ["missing_metadata", "wrong_version", "native_import", "duplicate_metadata"])
def test_ready_cache_is_probed_and_cleanly_rebuilt_under_same_pins(monkeypatch, tmp_path, damage):
    directory = ce.DEPS_CACHE_ROOT / ce.reqs_digest(REQUIREMENTS)
    version = "0.9" if damage == "wrong_version" else "1.0"
    source = "raise OSError('DLL load failed: corrupt native binary')\n" if damage == "native_import" else "VALUE = 7\n"
    package(directory, version=version, source=source, ready=True)
    if damage == "missing_metadata":
        (directory / f"native_demo-{version}.dist-info" / "METADATA").unlink()
    elif damage == "duplicate_metadata":
        extra = directory / "native_demo-0.5.dist-info"
        extra.mkdir()
        (extra / "METADATA").write_text("Name: native-demo\nVersion: 0.5\n", encoding="utf-8")
    (directory / "obsolete_native.pyd").write_text("stale", encoding="utf-8")
    ce._INSTALLED_DEPS[REQUIREMENTS] = ""

    def install(target, attempt, command):
        assert not list(target.iterdir()), "rebuild must remove old binaries and dist-info"
        package(target)
        return subprocess.CompletedProcess(command, 0, "installed", "")

    calls = fake_installer(monkeypatch, install)
    instance = executor()
    assert prepare(instance, tmp_path) is None
    assert len(calls) == 1 and calls[0]["manifest"] == REQUIREMENTS
    assert instance._deps_dir == str(directory) and (directory / ".ready").is_file()
    assert not (directory / "obsolete_native.pyd").exists()
    assert [item["success"] for item in instance.env_config["dependency_health_attempts"]] == [False, True]
    assert len(instance.env_config["dependency_cache_repairs"]) == 1
    assert instance.env_config["dependency_cache_repairs"][0]["status"] == "succeeded"


def test_healthy_cache_uses_real_probe_without_pip_or_manifest_rewrite(monkeypatch, tmp_path):
    directory = ce.DEPS_CACHE_ROOT / ce.reqs_digest(REQUIREMENTS)
    package(directory, ready=True)
    calls = fake_installer(monkeypatch, lambda *args: pytest.fail("healthy cache must not invoke pip"))
    first, second = executor(), executor()
    assert prepare(first, tmp_path, "first") is None
    assert prepare(second, tmp_path, "second") is None
    assert calls == [] and first._deps_dir == second._deps_dir
    assert not (tmp_path / "second" / "requirements.txt").exists()
    assert second.env_config["dependency_health_attempts"][0]["success"]


@pytest.mark.parametrize('layout', ['healthy', 'wrong_version', 'wrong_module_only', 'broken_import'])
def test_google_drive_distribution_uses_original_public_import(layout):
    requirements = 'googledrivedownloader==0.4'
    directory = ce.DEPS_CACHE_ROOT / 'google-drive-alias'
    directory.mkdir(parents=True)
    version = '0.5' if layout == 'wrong_version' else '0.4'
    metadata = directory / f'googledrivedownloader-{version}.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text(
        f'Metadata-Version: 2.1\nName: googledrivedownloader\nVersion: {version}\n', encoding='utf-8')
    name = 'googledrivedownloader.py' if layout == 'wrong_module_only' else 'google_drive_downloader.py'
    source = "raise ImportError('broken downloader dependency')\n" if layout == 'broken_import' else 'VALUE = 1\n'
    (directory / name).write_text(source, encoding='utf-8')
    instance = executor()
    instance.env_config['requirements_txt'] = requirements
    error = instance._check_local_dependency_health(directory, requirements, 'public_import_alias')
    if layout == 'healthy':
        assert error is None, error
        assert ce.python_package_for('google_drive_downloader') == 'googledrivedownloader'
    else:
        assert error is not None
        if layout == 'broken_import':
            assert 'broken downloader dependency' in error


@pytest.mark.parametrize(('wheel_entries', 'source_import', 'expected_error'), [
    ('top_level', None, None),
    ('record', None, None),
    ('top_level', 'mixedwidget', None),
    ('top_level', 'MixedWidget', "No module named 'MixedWidget'"),
    ('ambiguous', None, 'ambiguous import casing'),
    ('unrelated', None, "No module named 'MixedWidget'"),
])
def test_wheel_import_casing_preserves_explicit_source_imports(wheel_entries, source_import, expected_error):
    directory = ce.DEPS_CACHE_ROOT / 'cased-wheel'
    metadata = directory / 'mixedwidget-1.0.dist-info'
    metadata.mkdir(parents=True)
    (metadata / 'METADATA').write_text('Name: MixedWidget\nVersion: 1.0\n', encoding='utf-8')
    name = 'somethingelse' if wheel_entries == 'unrelated' else 'mixedwidget'
    (directory / (name + '.py')).write_text('VALUE = 1\n', encoding='utf-8')
    if wheel_entries == 'record':
        (metadata / 'RECORD').write_text(name + '.py,,\n', encoding='utf-8')
    else:
        names = [name, 'MixedWidget'] if wheel_entries == 'ambiguous' else [name]
        (metadata / 'top_level.txt').write_text('\n'.join(names), encoding='utf-8')
    instance = executor()
    if source_import:
        instance.env_config['dependency_health_imports'] = [source_import]
    error = instance._check_local_dependency_health(directory, 'MixedWidget==1.0', 'import_casing')
    if expected_error:
        assert expected_error in (error or '')
    else:
        assert error is None, error


@pytest.mark.parametrize("state", ["missing", "corrupt", "healthy"])
def test_offline_presets_only_use_healthy_cached_dependencies(monkeypatch, tmp_path, state):
    directory = ce.DEPS_CACHE_ROOT / ce.reqs_digest(REQUIREMENTS)
    if state != "missing":
        package(directory, source="raise OSError('broken DLL')\n" if state == "corrupt" else "VALUE = 7\n", ready=True)
    calls = fake_installer(monkeypatch, lambda *args: pytest.fail("offline preparation must never invoke pip"))
    instance = executor()
    instance.env_config.update(offline=True, auto_prepare=True)
    diagnostic = prepare(instance, tmp_path)
    assert calls == []
    if state == "healthy":
        assert diagnostic is None and instance._deps_dir == str(directory)
    else:
        assert "离线模式" in diagnostic and instance._deps_dir is None
        if state == "corrupt":
            assert "broken DLL" in diagnostic
            assert (directory / "native_demo.py").is_file()


def test_new_successful_pip_with_corrupt_native_package_gets_one_clean_rebuild(monkeypatch, tmp_path):
    def install(directory, attempt, command):
        assert not list(directory.iterdir())
        package(directory, source="raise OSError('invalid Win32 native image')\n" if attempt == 1 else "VALUE = 7\n")
        return subprocess.CompletedProcess(command, 0, "installed", "")

    calls = fake_installer(monkeypatch, install)
    instance = executor()
    assert prepare(instance, tmp_path) is None
    assert len(calls) == 2
    assert all(call["manifest"] == REQUIREMENTS for call in calls)
    assert [item["success"] for item in instance.env_config["dependency_install_attempts"]] == [False, True]
    assert [item["phase"] for item in instance.env_config["dependency_health_attempts"]] == ["installed", "rebuild"]


def test_repeated_native_failure_stops_without_publishing_ready_or_training(monkeypatch, tmp_path):
    def install(directory, attempt, command):
        package(directory, source="raise ImportError('native ABI incompatibility')\n")
        return subprocess.CompletedProcess(command, 0, "installed", "")

    calls = fake_installer(monkeypatch, install)
    instance = executor()
    diagnostic = prepare(instance, tmp_path)
    assert len(calls) == 2 and "native ABI incompatibility" in diagnostic
    assert "依赖健康检查失败" in diagnostic
    assert instance._deps_dir is None
    assert not (ce.DEPS_CACHE_ROOT / ce.reqs_digest(REQUIREMENTS) / ".ready").exists()
    assert instance.env_config["dependency_cache_repairs"][0]["status"] == "failed"


def test_public_source_fallback_cleans_partial_target_before_native_repair(monkeypatch, tmp_path):
    def install(directory, attempt, command):
        assert not list(directory.iterdir())
        if attempt == 1:
            (directory / "partial.dll").write_text("partial", encoding="utf-8")
            return subprocess.CompletedProcess(command, 1, "", "ConnectionError: mirror refused")
        package(directory, source="raise OSError('DLL load failed')\n" if attempt == 2 else "VALUE = 7\n")
        return subprocess.CompletedProcess(command, 0, "installed", "")

    calls = fake_installer(monkeypatch, install)
    instance = executor()
    assert prepare(instance, tmp_path) is None
    assert [call["command"][call["command"].index("-i") + 1] for call in calls] == [
        MIRROR, ce._PUBLIC_PIP_INDEXES[1], ce._PUBLIC_PIP_INDEXES[1]]
    assert all(call["manifest"] == REQUIREMENTS for call in calls)


def test_global_package_cannot_mask_missing_cached_module(monkeypatch, tmp_path):
    directory = ce.DEPS_CACHE_ROOT / ce.reqs_digest("packaging")
    directory.mkdir(parents=True)
    metadata = directory / "packaging-99.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: packaging\nVersion: 99\n", encoding="utf-8")
    instance = executor()
    assert "outside the managed cache" in instance._check_local_dependency_health(directory, "packaging", "cached")


def test_health_probe_imports_packaging_from_the_managed_environment(monkeypatch, tmp_path):
    import packaging

    version = importlib.metadata.version('packaging')
    requirements = f'packaging=={version}'
    directory = ce.DEPS_CACHE_ROOT / ce.reqs_digest(requirements)
    directory.mkdir(parents=True)
    shutil.copytree(Path(packaging.__file__).parent, directory / 'packaging')
    metadata = directory / f'packaging-{version}.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text(f'Name: packaging\nVersion: {version}\n', encoding='utf-8')
    (directory / '.ready').write_text('ok\n', encoding='utf-8')
    calls = fake_installer(monkeypatch, lambda *args: pytest.fail('healthy packaging must not invoke pip'))
    instance = executor()
    instance.env_config['requirements_txt'] = requirements
    assert prepare(instance, tmp_path) is None
    assert calls == [] and instance._deps_dir == str(directory)


@pytest.mark.parametrize(("marker", "active"), [
    ("python_full_version >= '3.0'", True),
    ("python_full_version < '3.0'", False),
    ("platform_python_implementation == 'CPython'", True),
])
def test_health_markers_use_the_probe_interpreter_environment(monkeypatch, tmp_path, marker, active):
    import packaging.markers

    directory = ce.DEPS_CACHE_ROOT / "marker-environment"
    package(directory, ready=True)
    app_environment = packaging.markers.default_environment()
    app_environment.update(python_full_version="0.0.0", platform_python_implementation="Other")
    monkeypatch.setattr(packaging.markers, "default_environment", lambda: app_environment)
    instance = executor()
    instance.env_config["python_version"] = f"{sys.version_info.major}.{sys.version_info.minor}"

    diagnostic = instance._check_local_dependency_health(directory, f"native-demo>=2; {marker}", "cached")
    if active:
        assert diagnostic and "does not satisfy fixed requirement" in diagnostic
    else:
        assert diagnostic is None


def test_full_python_hint_does_not_hide_an_active_minor_version_marker(tmp_path):
    directory = ce.DEPS_CACHE_ROOT / "full-version-hint"
    package(directory, ready=True)
    instance = executor()
    instance.env_config["python_version"] = ".".join(map(str, sys.version_info[:3]))
    marker = f"python_version == '{sys.version_info.major}.{sys.version_info.minor}'"
    diagnostic = instance._check_local_dependency_health(directory, f"native-demo>=2; {marker}", "cached")
    assert diagnostic and "does not satisfy fixed requirement" in diagnostic


def test_health_probe_works_in_clean_training_python_without_packaging(tmp_path):
    directory = ce.DEPS_CACHE_ROOT / ce.reqs_digest(REQUIREMENTS)
    package(directory, ready=True, source=(
        "import sys\n"
        "if 'pip' in sys.modules: raise RuntimeError('health probe imported the installer before author packages')\n"
        "VALUE = 7\n"))
    with tempfile.TemporaryDirectory(prefix="training-python-", dir=tmp_path) as runtime:
        venv.EnvBuilder(with_pip=True).create(runtime)
        executable = Path(runtime) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        subprocess.run([str(executable), "-I", "-c",
                        "import importlib.util; assert importlib.util.find_spec('packaging') is None"],
                       check=True, capture_output=True, text=True, timeout=15)
        instance = executor()
        instance.env_config["python_executable"] = str(executable)
        assert instance._check_local_dependency_health(directory, REQUIREMENTS, "cached") is None
        diagnostic = instance._check_local_dependency_health(directory, "native-demo>=2", "cached")
        assert "cached version does not satisfy fixed requirement" in diagnostic
        assert instance._check_local_dependency_health(
            directory, "native-demo>=2; python_full_version < '3.0'", "cached") is None


def test_legacy_vendored_parser_dependencies_do_not_import_the_installer(tmp_path):
    import packaging
    directory = ce.DEPS_CACHE_ROOT / 'legacy-vendored-parser'
    package(directory, source="import sys\nassert 'pip' not in sys.modules\nVALUE=7\n")
    pip = directory / 'pip'
    vendor = pip / '_vendor'
    vendor.mkdir(parents=True)
    (pip / '__init__.py').write_text("raise RuntimeError('installer executed while loading its parser')\n", encoding='utf-8')
    metadata = directory / 'pip-0.1.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text('Name: pip\nVersion: 0.1\n', encoding='utf-8')
    shutil.copytree(Path(packaging.__file__).parent, vendor / 'packaging')
    # Older pip rewrites these imports to pip._vendor rather than relative paths.
    markers = vendor / 'packaging/markers.py'
    source = markers.read_text('utf-8')
    future = 'from __future__ import annotations\n'
    insertion = 'from pip._vendor.legacy_marker_helper import SENTINEL\n'
    source = source.replace(future, future + insertion) if future in source else insertion + source
    markers.write_text(source, encoding='utf-8')
    (vendor / 'legacy_marker_helper.py').write_text('SENTINEL=True\n', encoding='utf-8')
    with tempfile.TemporaryDirectory(prefix='legacy-parser-python-', dir=tmp_path) as runtime:
        venv.EnvBuilder(with_pip=True).create(runtime)
        executable = Path(runtime) / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
        instance = executor()
        instance.env_config['python_executable'] = str(executable)
        assert instance._check_local_dependency_health(directory,
            'native-demo==1.0; python_version >= "3.0"', 'legacy_vendored_parser') is None


@pytest.mark.parametrize("source,missing", [("", "packaging.specifiers"),
                                           ("import missing_packaging_dependency", "missing_packaging_dependency")])
def test_probe_does_not_mask_broken_managed_packaging(tmp_path, source, missing):
    directory = ce.DEPS_CACHE_ROOT / ce.reqs_digest(REQUIREMENTS)
    package(directory, ready=True)
    managed_packaging = directory / "packaging"
    managed_packaging.mkdir()
    (managed_packaging / "__init__.py").write_text(source, encoding="utf-8")
    diagnostic = executor()._check_local_dependency_health(directory, REQUIREMENTS, "cached")
    assert "No module named '" + missing + "'" in diagnostic


def test_health_probe_timeout_is_bounded_and_not_ready(monkeypatch, tmp_path):
    def install(directory, attempt, command):
        package(directory)
        return subprocess.CompletedProcess(command, 0, "installed", "")

    calls = fake_installer(monkeypatch, install)
    fake_run = ce.subprocess.run

    def run(command, **kwargs):
        if command[1:3] == ["-I", "-c"]:
            assert kwargs["timeout"] == ce.LOCAL_DEPENDENCY_HEALTH_TIMEOUT
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return fake_run(command, **kwargs)

    monkeypatch.setattr(ce.subprocess, "run", run)
    instance = executor()
    diagnostic = prepare(instance, tmp_path)
    assert "健康检查超时" in diagnostic and len(calls) == 2
    assert all(item["timed_out"] for item in instance.env_config["dependency_health_attempts"])
    assert instance._deps_dir is None


def test_supplemental_repair_is_isolated_and_preserves_primary_dependency_directory(monkeypatch, tmp_path):
    instance = executor()
    instance.deps_cache_root = ce.DEPS_CACHE_ROOT / "repository" / "abi-platform"
    instance._deps_dir = "primary"

    def install(directory, attempt, command):
        package(directory)
        return subprocess.CompletedProcess(command, 0, "installed", "")

    calls = fake_installer(monkeypatch, install)
    assert instance._heal_install_local("native_demo") is None
    repaired = calls[0]["directory"]
    assert repaired.is_relative_to(instance.deps_cache_root / "supplemental" / ce.reqs_digest(REQUIREMENTS))
    assert instance._deps_dir == "primary" and str(repaired) in instance._heal_dirs
    assert json.loads((repaired / "meta.json").read_text(encoding="utf-8"))["kind"] == "heal"
    assert instance._heal_install_local("native_demo") is None and len(calls) == 1


def test_cache_reset_rejects_root_and_outside_directory(tmp_path):
    managed = tmp_path / "managed"
    managed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="cache root"):
        reset_managed_environment(managed, managed)
    with pytest.raises(ValueError, match="escapes"):
        reset_managed_environment(managed, outside)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_cache_reset_rejects_nested_symlink_without_touching_external_files(tmp_path):
    managed, outside = tmp_path / "managed", tmp_path / "outside"
    target = managed / "cache"
    target.mkdir(parents=True)
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    try:
        (target / "link").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Host does not permit test symlinks: {exc}")
    with pytest.raises(ValueError, match="symlink or junction"):
        reset_managed_environment(managed, target)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_health_enabled_runtime_namespace_rejects_linked_ancestor(monkeypatch, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    ce.DEPS_CACHE_ROOT.mkdir()
    linked = ce.DEPS_CACHE_ROOT / "repository"
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Host does not permit test symlinks: {exc}")
    instance = executor()
    instance.deps_cache_root = linked / "abi-platform"
    instance.deps_lock_root = ce.DEPS_CACHE_ROOT
    directory = instance.deps_cache_root / ce.reqs_digest(REQUIREMENTS)
    package(directory, ready=True)
    sentinel = directory / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    fake_installer(monkeypatch, lambda *args: pytest.fail("linked cache must not run pip"))
    diagnostic = prepare(instance, tmp_path)
    assert "路径检查失败" in diagnostic and "symlink or junction" in diagnostic
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("cached_damage", [False, True])
def test_repository_auto_prepare_installs_or_repairs_before_real_import_step(monkeypatch, tmp_path, cached_damage):
    monkeypatch.setattr(repository, "DEPS_CACHE_ROOT", ce.DEPS_CACHE_ROOT)
    directory = ce.DEPS_CACHE_ROOT / "repository" / runtime_fingerprint() / ce.reqs_digest(REQUIREMENTS)
    if cached_damage:
        package(directory, source="raise OSError('broken cached DLL')\n", ready=True)

    def install(target, attempt, command):
        assert not list(target.iterdir())
        package(target)
        return subprocess.CompletedProcess(command, 0, "installed", "")

    calls = fake_installer(monkeypatch, install)
    events = []
    runner = repository.RepositoryRunner(executor=executor())
    result = runner.run(tmp_path, [{"id": "import_check", "argv": ["python", "-c", "import native_demo; print(native_demo.VALUE)"]}],
                        {"requirements_txt": REQUIREMENTS, "require_prepared": True, "auto_prepare": True,
                         "dependency_health_check": True}, on_event=events.append)
    assert result["success"] and result["final"]["stdout"] == "7\n"
    assert len(calls) == 1 and calls[0]["manifest"] == REQUIREMENTS
    assert result["environment"]["dependencies_path"] == str(directory)
    saved = json.loads((Path(result["run_dir"]) / "environment.json").read_text(encoding="utf-8"))
    assert saved["dependency_health_attempts"] == result["environment"]["dependency_health_attempts"]
    if cached_damage:
        assert saved["dependency_cache_repairs"][0]["status"] == "succeeded"
    assert [event["status"] for event in events if event["type"] == "repository_environment"] == ["running", "success"]


def test_repository_failed_health_rebuild_retains_diagnostics_and_never_runs_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(repository, "DEPS_CACHE_ROOT", ce.DEPS_CACHE_ROOT)

    def install(target, attempt, command):
        package(target, source="raise OSError('unrepairable native DLL')\n")
        return subprocess.CompletedProcess(command, 0, "installed", "")

    fake_installer(monkeypatch, install)
    runner = repository.RepositoryRunner(executor=executor())
    run_plan = Mock(side_effect=AssertionError("failed preparation must not launch training"))
    monkeypatch.setattr(runner, "_execute", run_plan)
    result = runner.run(tmp_path, [{"id": "train", "argv": ["python", "-c", "print('NEVER')"]}],
                        {"requirements_txt": REQUIREMENTS, "auto_prepare": True, "dependency_health_check": True})
    assert not result["success"] and not result["executed"] and result["final"]["exit_code"] == -4
    run_plan.assert_not_called()
    saved = json.loads((Path(result["run_dir"]) / "environment.json").read_text(encoding="utf-8"))
    assert saved["status"] == "error" and saved["dependencies_path"] is None
    assert len(saved["dependency_install_attempts"]) == 2
    assert saved["dependency_cache_repairs"][0]["status"] == "failed"
    assert "unrepairable native DLL" in saved["dependency_health_attempts"][-1]["diagnostic"]
    execution = json.loads((Path(result["run_dir"]) / "execution.json").read_text(encoding="utf-8"))
    assert execution["environment"] == saved


@pytest.mark.parametrize('preset', ['repository', 'method'])
@pytest.mark.parametrize('damage', ['healthy', 'wrong_version', 'native_import'])
def test_preset_entrypoints_probe_ready_cache_before_any_author_step(monkeypatch, tmp_path, preset, damage):
    """Exercise the public service and real runner, including a real import probe."""
    from copy import deepcopy
    from src.audit.audit_logger import AuditLogger
    from src.repository_profiles import get_profile
    import src.repository_reproduction as fixed
    import src.method_reproduction as method

    monkeypatch.setattr('src.resource_assessment.probe_host_capacity',
                        lambda: {'gpus': [], 'gpu_status': 'none', 'available_ram_bytes': 8 * 1024**3})
    monkeypatch.setattr(repository, 'DEPS_CACHE_ROOT', ce.DEPS_CACHE_ROOT)
    directory = ce.DEPS_CACHE_ROOT / 'repository' / runtime_fingerprint() / ce.reqs_digest(REQUIREMENTS)
    installs = fake_installer(monkeypatch, lambda *args: pytest.fail('offline preset must never install packages'))
    profile_id = 'dlinear_etth1_smoke' if preset == 'repository' else 'neural_ode_spiral'
    profile = get_profile(profile_id)
    profile['environment'] = {'requirements_txt': REQUIREMENTS}
    profile['steps'] = [{'id': 'train', 'kind': 'train', 'cwd': '.',
                         'argv': ['python', 'train.py']}]
    module = fixed if preset == 'repository' else method
    monkeypatch.setattr(module, 'get_profile', lambda _identifier: deepcopy(profile))

    def export(_root, _profile, workspace, **_kwargs):
        workspace.mkdir()
        # The public service clears the previous disposable environment before
        # export; inject a ready target inside this run's preparation boundary.
        package(directory, version='0.9' if damage == 'wrong_version' else '1.0',
                source="raise OSError('broken preset native DLL')\n" if damage == 'native_import' else 'VALUE = 7\n',
                ready=True)
        (workspace / 'train.py').write_text(
            "from pathlib import Path\nimport native_demo\n"
            "assert native_demo.VALUE == 7\nPath('author-ran.txt').write_text('completed')\n", encoding='utf-8')
        return {'path': str(workspace), 'url': profile['repository']['url'],
                'resolved_sha': profile['repository']['revision'], 'files': {}}

    monkeypatch.setattr(fixed, 'export_repository', export)
    adapter = Mock()
    adapter.prepare_dataset.return_value = {'url': 'fixture://data', 'verified': False}
    adapter.materialize.return_value = {'files': {}}
    adapter.public_sources.return_value = []
    adapter.steps.return_value = deepcopy(profile['steps'])
    adapter.metric_records.return_value = []
    monkeypatch.setattr(module, 'get_adapter', lambda _profile: adapter)
    runner = repository.RepositoryRunner(executor=executor())
    if damage != 'healthy':
        monkeypatch.setattr(runner, '_execute', Mock(side_effect=AssertionError('unhealthy cache cannot execute author code')))
    logger = AuditLogger(log_dir=str(tmp_path / 'logs'), ledger_dir=str(tmp_path / 'ledger'))
    service_type = fixed.RepositoryReproduction if preset == 'repository' else method.MethodReproduction
    service = service_type(tmp_path / 'service', logger, runner=runner)
    result = service.run({'experiment_profile': profile_id, 'offline': True,
                          'use_llm_review': True, 'allow_result_summary_review': True})
    data = result['data']
    assert installs == []
    assert 'env_config' in data, result['error']
    assert data['env_config']['dependency_health_check'] is True
    execution = data.get('environment_preparation_execution') or data['execution']
    attempts = execution['environment']['dependency_health_attempts']
    assert attempts and all(attempt['success'] is (damage == 'healthy') for attempt in attempts)
    if damage == 'healthy':
        assert result['state'] == 'COMPLETED', result['error']
        assert data['validation']['status'] == 'author_code_completed'
        assert data['validation']['is_reproduced'] is None
        assert (Path(data['run_dir']) / 'repo' / 'author-ran.txt').read_text() == 'completed'
    else:
        assert result['state'] == 'ERROR'
        assert not execution['executed']
        runner._execute.assert_not_called()
        assert not (Path(data['run_dir']) / 'repo' / 'author-ran.txt').exists()
        assert execution['environment']['status'] == 'error'
        assert '健康检查' in execution['final']['stderr']
    adapter.verify_protocol.assert_not_called()
    adapter.recompute_metrics.assert_not_called()
