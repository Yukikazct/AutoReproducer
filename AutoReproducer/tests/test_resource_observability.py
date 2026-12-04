import json
from src.resource_manager import ResourceManager
from src.resource_events import read_resource_activity, ResourceEventLogger


def test_dataset_download_emits_event_and_inventory(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREPRO_DATA_ROOT", str(tmp_path / "data"))
    manager = ResourceManager(data_root=str(tmp_path / "data"),
                             dataset_registry=False)

    result = manager.fetch_dataset("paper001", "SyntheticSet", level="smoke")

    assert result["state"] == "smoke-synth"
    event_file = tmp_path / "data" / "resource_events.jsonl"
    events = [json.loads(line) for line in event_file.read_text(encoding="utf-8").splitlines()]
    assert [event["state"] for event in events] == ["running", "succeeded"]
    assert events[-1]["resource_type"] == "dataset"


def test_cached_dataset_emits_cached_event(tmp_path):
    manager = ResourceManager(data_root=str(tmp_path / "data"),
                             dataset_registry=False)
    manager.fetch_dataset("paper002", "SyntheticSet", level="smoke")
    manager.fetch_dataset("paper002", "SyntheticSet", level="smoke")

    events = manager.resource_events.list()
    assert events[-1]["state"] == "cached"


def test_history_resource_activity_pairs_each_start_even_outside_display_tail(tmp_path):
    logger = ResourceEventLogger(tmp_path / 'resource_events.jsonl')
    logger.emit('dependency', 'torch', 'install', 'running')
    logger.emit('dependency', 'torch', 'health_check', 'running')
    logger.emit('dataset', 'cora', 'download', 'running')
    logger.emit('dataset', 'cora', 'download', 'running')
    # Same operation name on a different resource must not close either download.
    logger.emit('dataset', 'other', 'download', 'cached')
    logger.emit('dependency', 'torch', 'health_check', 'succeeded')
    events, count = read_resource_activity(logger.path, recent_limit=2)
    assert count == 3
    assert [event['state'] for event in events] == ['succeeded', 'cached']
    logger.emit('dependency', 'torch', 'install', 'succeeded')
    logger.emit('dataset', 'cora', 'download', 'cached')
    assert read_resource_activity(logger.path, recent_limit=2)[1] == 1
    logger.emit('dataset', 'cora', 'download', 'failed')
    assert read_resource_activity(logger.path, recent_limit=2)[1] == 0
