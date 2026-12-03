"""Removed optimization budgets cannot prevent author execution in old sessions."""
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from frontend import backend_pipeline, history_manager


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(history_manager, "get_project_data_dir", lambda: tmp_path)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30)
    app.session_state["docker_probe"] = (True, None)
    app.run()
    app.sidebar.radio(key="input_mode").set_value("官方仓库预设").run()
    app.sidebar.selectbox(key="experiment_profile").set_value("siren_camera_quick").run()
    return app


def start_button(app):
    return next(button for button in app.sidebar.button if "开始复现" in button.label)


@pytest.mark.parametrize("minutes", [0, 40, None, "stale"])
def test_stale_budget_and_optimization_flags_cannot_block_execution(app, monkeypatch, minutes):
    start = Mock()
    monkeypatch.setattr(backend_pipeline, "run_pipeline_background", start)
    app.session_state["method_optimization"] = "validate"
    app.session_state["method_budget_minutes"] = minutes
    app.run()
    assert not any(item.key == "method_budget_minutes" for item in app.sidebar.number_input)
    assert not any(item.key == "method_optimization" for item in app.sidebar.selectbox)
    start_button(app).click().run()
    assert not app.exception
    start.assert_called_once()
    assert start.call_args.kwargs["optimization_mode"] == "off"
    assert start.call_args.kwargs["use_llm_review"] is False
    assert app.session_state["running"] is True


@pytest.mark.parametrize("action,minutes", [("运行实验", 120), ("准备实验环境", 40)])
def test_valid_budget_or_environment_preparation_can_start(app, monkeypatch, action, minutes):
    start = Mock()
    monkeypatch.setattr(backend_pipeline, "run_pipeline_background", start)
    app.sidebar.selectbox(key="method_action").set_value(action).run()
    app.session_state["method_budget_minutes"] = minutes
    start_button(app).click().run()
    assert not app.exception
    start.assert_called_once()
    assert start.call_args.kwargs["optimization_mode"] == "off"
    assert start.call_args.kwargs["prepare_environment"] is (action == "准备实验环境")


def test_budgeted_exploration_has_an_explicit_web_request(app, monkeypatch):
    start = Mock()
    monkeypatch.setattr(backend_pipeline, "run_pipeline_background", start)
    app.sidebar.selectbox(key="method_action").set_value("按预算验证候选").run()
    app.sidebar.number_input(key="resource_budget_seconds").set_value(180)
    app.sidebar.number_input(key="resource_candidates").set_value(1)
    app.sidebar.number_input(key="resource_vram_cap").set_value(4096)
    start_button(app).click().run()
    assert not app.exception
    assert start.call_args.kwargs["resource_options"] == {
        "mode": "explore", "budget_seconds": 180, "max_candidates": 1, "vram_mib": 4096}


def test_fixed_preset_can_assess_resources_before_training(app, monkeypatch):
    start = Mock()
    monkeypatch.setattr(backend_pipeline, "run_pipeline_background", start)
    app.sidebar.selectbox(key="experiment_profile").set_value("dlinear_etth1_reference").run()
    app.sidebar.checkbox(key="preset_resource_only").check().run()
    start_button(app).click().run()
    assert not app.exception
    assert start.call_args.kwargs["resource_options"] == {"mode": "assess"}
    assert start.call_args.kwargs["prepare_only"] is False


def test_old_budget_limited_result_distinguishes_baseline_from_optimization(app):
    app.session_state["result"] = {"state": "COMPLETED", "data": {
        "validation": {"status": "method_experiment_completed", "metric_records": [
            {"name": "psnr", "value": 37.362052, "unit": "dB", "split": "fit"}]},
        "optimization": {"mode": "validate", "status": "budget_insufficient", "optimized": False,
                         "reason": "剩余预算不足以预留40分钟确认阶段", "trials": [], "confirmation": []},
    }}
    app.run()
    assert not app.exception
    assert any("基线方法实验已完成" in notice.value for notice in app.success)
    assert any("参数优化验证未完成" in notice.value for notice in app.warning)
    assert any("已尝试 0 个" in item.value and "0/2" in item.value for item in app.caption)
    assert not any("已通过两个随机种子" in notice.value for notice in app.success)
