"""Distinguish completed baseline phases from live additional execution."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import frontend.history_manager as history
from frontend.backend_pipeline import ProgressStore


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOREPRO_RESUME_PROGRESS", raising=False)
    monkeypatch.setattr(history, "get_project_data_dir", lambda: tmp_path)
    instance = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    instance.session_state["docker_probe"] = (True, None)
    instance.run()
    assert not instance.exception
    return instance


def state(store, phase, agent, status):
    store.emit({"type": "state", "phase_id": phase, "agent": agent,
                "state": "OPTIMIZE" if phase == "method_advice" else "EXECUTE_CODE", "status": status})


def step(store, identifier, index, status, *, phase="method_advice", count=3):
    store.emit({"type": "repository_step", "execution_id": identifier, "phase_id": phase,
                "step_id": f"arbitrary_step_{index}", "step_index": index, "step_count": count, "status": status})


def output(store, identifier, index, text, *, phase="method_advice", count=3):
    store.emit({"type": "repository_output", "execution_id": identifier, "phase_id": phase,
                "step_id": f"arbitrary_step_{index}", "step_index": index, "step_count": count,
                "stream": "stdout", "text": text})


def method_progress(path):
    store = ProgressStore(str(path))
    store.emit({"type": "pipeline_plan", "stages": [
        {"id": "execute_repository", "agent": "⚡ CodeExecutor", "title": "代码执行", "status": "waiting"},
        {"id": "verify_protocol", "agent": "🛡️ Verifier", "title": "核验本次协议与产物", "status": "waiting"},
        {"id": "method_advice", "agent": "🧪 Optimizer", "title": "智能建议与参数试验", "status": "waiting"},
        {"id": "generate_report", "agent": "📝 ReportGenerator", "title": "生成报告", "status": "waiting"},
    ]})
    # The invocation number includes environment probes. It is independent of
    # training epochs, candidate numbers and the owning pipeline phase.
    step(store, "environment", 1, "success", phase="prepare_environment", count=1)
    step(store, "baseline", 3, "success", phase="execute_repository")
    state(store, "execute_repository", "⚡ CodeExecutor", "success")
    state(store, "verify_protocol", "🛡️ Verifier", "success")
    state(store, "method_advice", "🧪 Optimizer", "running")
    return store


def load(app, path):
    app.session_state["progress_file"] = str(path)
    app.run()
    assert not app.exception
    return {row["id"]: row for row in app.session_state["pipeline_stages"]}


def card(app, identifier):
    grid = next(item.value for item in app.markdown if 'data-stage-id="' in item.value)
    return next(chunk for chunk in grid.split('<div class="agent-card ')
                if f'data-stage-id="{identifier}"' in chunk)


def active_caption(app, label):
    return any(f"正在执行：{label} · 进行中" in item.value for item in app.caption)


def test_generic_completed_code_phase_does_not_claim_active_later_phase_is_done(app, tmp_path):
    path = tmp_path / "generic.jsonl"
    store = ProgressStore(str(path))
    store.emit({"type": "pipeline_plan", "stages": [
        {"id": "previous", "agent": "CodeExecutor", "title": "代码执行", "status": "waiting"},
        {"id": "additional", "agent": "CustomWorker", "title": "额外计算", "status": "waiting"},
    ]})
    state(store, "previous", "CodeExecutor", "success")
    state(store, "additional", "CustomWorker", "running")
    step(store, "additional-operation", 2, "running", phase="additional", count=7)
    output(store, "additional-operation", 2, "live calculation\n", phase="additional", count=7)
    rows = load(app, path)
    assert rows["previous"]["status"] == "success" and rows["additional"]["status"] == "running"
    prior = card(app, "previous")
    assert "代码执行（此前轮次）" in prior and "此前轮次完成" in prior
    assert "本阶段完成" not in prior
    assert "当前执行：" not in prior
    assert "步骤 2/7" in card(app, "additional")
    assert any("代码仍在执行" in notice.value for notice in app.info)
    assert "阶段完成: 1/2" in app.get("progress")[0].proto.text
    assert app.session_state["running"] is True


def test_early_phase_and_task_completion_remain_pending_until_invocation_cleanup(app, tmp_path):
    path = tmp_path / "early.jsonl"
    store = method_progress(path)
    store.emit({"type": "execution_run", "execution_id": "owned-study",
                "phase_id": "method_advice", "status": "running"})
    step(store, "owned-study", 1, "success")
    state(store, "method_advice", "🧪 Optimizer", "success")
    store.emit({"type": "done", "result": {"state": "COMPLETED", "data": {}}})
    rows = load(app, path)
    assert rows["method_advice"]["status"] == "running"
    assert rows["method_advice"]["completion_pending"]
    assert "结束确认中" in card(app, "method_advice")
    assert app.session_state["running"] is True
    assert app.session_state["result"] is None
    assert any("尚未确认任务结束" in notice.value for notice in app.warning)
    assert any("执行轮次尚未结束" in notice.value for notice in app.info)
    assert not any("任务完成" in notice.value for notice in app.success)
    store.emit({"type": "execution_run", "execution_id": "owned-study",
                "phase_id": "method_advice", "status": "success", "cleanup_confirmed": True})
    rows = load(app, path)
    assert rows["method_advice"]["completion_confirmed"]
    assert app.session_state["running"] is False


def test_api_auth_failure_explains_retry_without_dumping_provider_response(app, tmp_path):
    path = tmp_path / "unauthorized.jsonl"
    store = ProgressStore(str(path))
    store.emit({"type": "error", "error": '论文阅读 API 调用失败：[LLM API Error: HTTP 401 {"detail":"private"}]'})
    load(app, path)
    message = " ".join(item.value for item in app.error)
    assert "HTTP 401" in message and "测试 AI 连接" in message
    assert "private" not in message


def test_child_done_is_not_rendered_complete_before_worker_reaping(app, tmp_path):
    path = tmp_path / "worker.jsonl"
    store = ProgressStore(str(path))
    state(store, "generate_report", "ReportGenerator", "success")
    store.emit({"type": "pipeline_worker", "worker_id": "owned", "status": "running"})
    store.emit({"type": "done", "result": {"state": "COMPLETED", "data": {}}})
    load(app, path)
    assert app.session_state["running"] and app.session_state["result"] is None
    assert any("等待后台进程返回并完成清理" in notice.value for notice in app.info)
    assert any("尚未确认任务结束" in notice.value for notice in app.warning)
    store.emit({"type": "pipeline_worker", "worker_id": "owned", "status": "success", "cleanup_confirmed": True})
    load(app, path)
    assert app.session_state["running"] is False


@pytest.mark.parametrize('comparison_status', ['comparable', 'reference_only'])
@pytest.mark.parametrize('patched', [False, True])
def test_completed_author_run_and_comparison_are_judged_directly(app, comparison_status, patched):
    data = {
        'execution': {'mode': 'repository', 'executed': True, 'success': True,
                      'final': {'stage': 'eval', 'success': True, 'exit_code': 0}},
        'validation': {'status': 'author_code_completed', 'is_reproduced': None,
                       'paper_metrics_verified': False, 'source_modified': patched,
                       'author_claim_comparison': {
                           'status': 'compared', 'basis': 'patched_author_output' if patched else 'author_output',
                           'comparisons': [{'metric': 'accuracy', 'status': comparison_status,
                               'meets_reference': False,
                               'reference': {'value': 84.0, 'unit': 'percent'},
                               'actual': {'value': 82.0, 'unit': 'percent', 'source': 'train:stdout:1'}}]}}}
    app.session_state['result'] = {'state': 'COMPLETED', 'data': data}
    app.run()
    assert not app.exception
    assert any('实测指标未达到论文参考值，复现未成功' in notice.value for notice in app.warning)
    assert not any('复现成功' in notice.value for notice in app.success)
