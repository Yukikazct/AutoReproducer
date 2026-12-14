"""CLI preparation must not request unused credentials or run training."""
import importlib.util
import os
from pathlib import Path
from unittest.mock import Mock
import subprocess

import pytest


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setattr("getpass.getpass", Mock(side_effect=AssertionError("Unexpected credentials prompt")))
    monkeypatch.setattr("builtins.input", Mock(side_effect=AssertionError("Unexpected interactive prompt")))
    path = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_repository.py"
    spec = importlib.util.spec_from_file_location("reproduce_repository_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_with_review_does_not_request_credentials(cli, monkeypatch):
    from src import runtime_preparation as runtime
    monkeypatch.setattr(runtime, "runtime_requirement", lambda: None)
    monkeypatch.setenv("LLM_API_KEY", "unused-fixture-key")
    orchestrator = Mock()
    orchestrator.run.return_value = {
        "state": "COMPLETED", "data": {"validation": {"result_level": "prepared"}},
    }
    def create(**kwargs):
        assert "LLM_API_KEY" not in os.environ
        return orchestrator
    factory = Mock(side_effect=create)
    monkeypatch.setattr(cli, "Orchestrator", factory)

    assert cli.main(["--prepare-only", "--llm-review", "--offline"]) == 0
    request = orchestrator.run.call_args.args[0]
    assert request == {
        "experiment_profile": "dlinear_etth1_reference", "prepare_only": True,
        "offline": True,
    }
    factory.assert_called_once_with(mock_mode=False)
    assert os.environ["LLM_API_KEY"] == "unused-fixture-key"


def test_delegated_legacy_review_never_requests_credentials(cli, monkeypatch, capsys):
    from src import runtime_preparation as runtime
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    secret = "private-hidden-fixture"
    names = ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "AUTOREPRO_GITHUB_TOKEN")
    for name in names:
        monkeypatch.setenv(name, secret)
    monkeypatch.setattr(runtime, "runtime_requirement", lambda: "Store host")
    monkeypatch.setattr(runtime, "prepare_runtime", Mock(return_value=runtime.RuntimePreparation(
        "safe-python.exe", True, False, "Store host", "cpython-312")))
    def execute(argv, **kwargs):
        assert secret not in " ".join(argv)
        assert not set(names).intersection(kwargs["env"])
        assert kwargs["timeout_s"] is None
        return subprocess.CompletedProcess(argv, 1, "completed " + secret, "failure " + secret)
    monkeypatch.setattr(runtime, "run_owned_process", execute)
    assert cli.main(["--llm-review"]) == 1
    assert all(os.environ[name] == secret for name in names)
    output = capsys.readouterr()
    assert secret not in output.out + output.err
    assert "[REDACTED]" in output.out


def test_delegated_prepare_never_prompts_for_unused_credentials(cli, monkeypatch):
    from src import runtime_preparation as runtime
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(runtime, "runtime_requirement", lambda: "Store host")
    monkeypatch.setattr(runtime, "prepare_runtime", Mock(return_value=runtime.RuntimePreparation(
        "safe-python.exe", True, False, "Store host", "cpython-312")))
    monkeypatch.setattr(runtime, "run_owned_process", Mock(return_value=subprocess.CompletedProcess([], 0, "", "")))
    assert cli.main(["--prepare-only", "--llm-review", "--offline"]) == 0


@pytest.mark.parametrize("budget", [0, 100000])
def test_legacy_budget_is_compatible_without_enabling_optimization(cli, monkeypatch, budget):
    from src import runtime_preparation as runtime

    monkeypatch.setattr(runtime, "runtime_requirement", lambda: None)
    orchestrator = Mock()
    orchestrator.run.return_value = {
        "state": "COMPLETED", "data": {"validation": {"result_level": "author_code_completed"}},
    }
    factory = Mock(return_value=orchestrator)
    monkeypatch.setattr(cli, "Orchestrator", factory)

    assert cli.main(["--profile", "neural_ode_spiral", "--budget-seconds", str(budget),
                     "--max-candidates", "2", "--analysis-mode", "public_protocol",
                     "--optimization", "validate", "--llm-review", "--result-review"]) == 0
    request = orchestrator.run.call_args.args[0]
    assert request == {"experiment_profile": "neural_ode_spiral", "prepare_only": False,
                       "prepare_environment": False, "offline": False}
    factory.assert_called_once_with(mock_mode=False)


def test_help_omits_legacy_flags(cli, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    assert stop.value.code == 0
    help_text = capsys.readouterr().out
    for flag in ("--budget-seconds", "--optimization", "--analysis-mode", "--llm-review", "--result-review"):
        assert flag not in help_text
    assert "--max-candidates" not in help_text
