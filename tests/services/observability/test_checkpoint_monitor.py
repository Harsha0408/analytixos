import pytest

from app.services.observability.checkpoint_monitor import CheckpointPutMonitor


class FakeSaver:
    def __init__(self, failure=None):
        self.failure = failure
        self.calls = []

    def put(self, config, checkpoint, metadata, new_versions=None):
        self.calls.append((config, checkpoint, metadata, new_versions))
        if self.failure is not None:
            raise self.failure
        return "checkpoint-id"


def test_checkpoint_monitor_records_success_duration_and_preserves_call_contract():
    observed = []
    saver = FakeSaver()
    monitor = CheckpointPutMonitor(saver, lambda **kwargs: observed.append(kwargs))
    config = {"configurable": {"thread_id": "r1"}}
    checkpoint = {"channel_values": {}}
    metadata = {"step": 3}
    versions = {"state": 1}

    assert monitor.installed
    result = saver.put(config, checkpoint, metadata, versions)

    assert result == "checkpoint-id"
    assert saver.calls == [(config, checkpoint, metadata, versions)]
    assert observed[-1]["status"] == "success"
    assert observed[-1]["error"] is None
    assert observed[-1]["duration_ms"] >= 0


def test_checkpoint_persistence_failure_is_observed_and_original_error_is_reraised():
    original = OSError("disk is full")
    observed = []
    saver = FakeSaver(failure=original)
    CheckpointPutMonitor(saver, lambda **kwargs: observed.append(kwargs))

    with pytest.raises(OSError) as exc_info:
        saver.put({}, {"channel_values": {"current_stage": "normalization"}}, {"step": 4})

    assert exc_info.value is original
    assert observed[-1]["status"] == "failed"
    assert observed[-1]["error"] is original
    assert observed[-1]["duration_ms"] >= 0


def test_checkpoint_observer_errors_do_not_mask_saver_result_or_failure():
    success_saver = FakeSaver()
    CheckpointPutMonitor(success_saver, lambda **kwargs: (_ for _ in ()).throw(RuntimeError("telemetry down")))
    assert success_saver.put({}, {}, {}) == "checkpoint-id"

    original = OSError("write failed")
    failure_saver = FakeSaver(failure=original)
    CheckpointPutMonitor(failure_saver, lambda **kwargs: (_ for _ in ()).throw(RuntimeError("telemetry down")))
    with pytest.raises(OSError) as exc_info:
        failure_saver.put({}, {}, {})
    assert exc_info.value is original
