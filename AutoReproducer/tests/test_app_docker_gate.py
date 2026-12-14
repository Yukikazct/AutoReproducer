"""Current web uploads stay on local author execution without Docker controls."""
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src.base_agent import BaseAgent
from frontend import history_manager

APP_PATH = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(history_manager, "get_project_data_dir", lambda: tmp_path)
    probe = Mock(return_value=(True, None))
    monkeypatch.setattr(BaseAgent, "docker_engine_available", staticmethod(probe))

    def make(*, mock_mode=False):
        app = AppTest.from_file(APP_PATH, default_timeout=30)
        app.session_state["mock_mode"] = mock_mode
        app.session_state["use_docker"] = True
        app.session_state["docker_probe"] = (True, None)
        return app.run()

    return make, probe


def test_upload_hides_docker_even_when_engine_is_available(app_factory):
    make, probe = app_factory
    app = make()
    assert not app.exception, app.exception
    assert not any("Docker" in toggle.label for toggle in app.sidebar.toggle)
    assert app.session_state["use_docker"] is False
    assert "本地受控进程" in " ".join(item.value for item in app.sidebar.caption)
    assert len(app.sidebar.get("file_uploader")) == 1
    assert not any(radio.key == "input_mode" for radio in app.sidebar.radio)
    probe.assert_not_called()


def test_mock_mode_clears_stale_docker_selection_without_probe(app_factory):
    make, probe = app_factory
    app = make(mock_mode=True)
    assert not app.exception, app.exception
    assert not any("Docker" in toggle.label for toggle in app.sidebar.toggle)
    assert app.session_state["use_docker"] is False
    assert any("Mock 模式不执行真实代码" in item.value for item in app.sidebar.caption)
    probe.assert_not_called()
