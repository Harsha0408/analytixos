from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import pytest

from app.services.observability.run_control import RUN_CONTROL, RunCancellationRequested, run_control_context, run_stage_context
from streamlit_app.services.run_tasks import AnalysisTaskManager


class FakeRuntime:
    def __init__(self, tenant_id=None):
        self.tenant_id = tenant_id
        self.last_state = None
    def run(self, *, file_path, cleaning_overrides, tenant_id, correlation_id):
        assert all(Path(path).exists() for path in file_path)
        with run_control_context(correlation_id):
            with run_stage_context("ingestion", progress=0.1):
                pass
        self.last_state = SimpleNamespace(project_name="project-1", correlation_id=correlation_id)
        return self.last_state
    def close(self):
        pass


def test_analysis_task_runs_in_background_and_removes_raw_uploads(tmp_path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = upload_dir / "test.csv"
    source.write_text("id,value\n1,2\n")
    manager = AnalysisTaskManager(max_workers=1)
    task = manager.submit(paths=[source], upload_dir=upload_dir, filenames=["test.csv"], frames={}, tenant_id="tenant-a", run_id="run-task-success", runtime_factory=FakeRuntime)
    result = task.future.result(timeout=3)
    assert result.project_name == "project-1"
    assert task.runtime.tenant_id == "tenant-a"
    assert not upload_dir.exists()
    manager.remove(task.task_id)


def test_analysis_task_can_be_cancelled_and_cleans_uploads(tmp_path):
    upload_dir = tmp_path / "uploads-cancel"
    upload_dir.mkdir()
    source = upload_dir / "test.csv"
    source.write_text("id,value\n1,2\n")
    started = Event()
    class SlowRuntime(FakeRuntime):
        def run(self, *, file_path, cleaning_overrides, tenant_id, correlation_id):
            with run_control_context(correlation_id):
                started.set()
                with run_stage_context("ingestion", progress=0.1):
                    for _ in range(300):
                        RUN_CONTROL.check_cancelled(correlation_id)
                        time.sleep(0.005)
            return SimpleNamespace(project_name="never-finished")
    manager = AnalysisTaskManager(max_workers=1)
    task = manager.submit(paths=[source], upload_dir=upload_dir, filenames=["test.csv"], frames={}, tenant_id="tenant-a", run_id="run-task-cancel", runtime_factory=SlowRuntime)
    assert started.wait(timeout=2)
    outcome = manager.cancel(task.task_id)
    assert outcome["accepted"] is True
    with pytest.raises(RunCancellationRequested):
        task.future.result(timeout=3)
    assert not upload_dir.exists()
    manager.remove(task.task_id)


def test_stage_retry_inputs_reserializes_retained_frames_without_mutating_them(tmp_path):
    import pandas as pd
    from streamlit_app.services.run_tasks import stage_retry_inputs

    frame = pd.DataFrame({"PRODUCT_ID": ["001", "002"], "RECOMMENDED_PRODUCT": ["002", None]})
    before = frame.copy(deep=True)
    upload_dir, paths = stage_retry_inputs(
        {"bakery_synthetic_dataset_csv_1": frame},
        ["bakery_synthetic_dataset.csv (1).xlsx"],
        staging_root=tmp_path,
    )

    assert upload_dir.exists()
    assert len(paths) == 1 and paths[0].exists()
    assert paths[0].suffix == ".csv"
    restored = pd.read_csv(paths[0], dtype={"PRODUCT_ID": str})
    assert restored["PRODUCT_ID"].tolist() == ["001", "002"]
    pd.testing.assert_frame_equal(frame, before)


def test_stage_retry_inputs_requires_retained_source_frames(tmp_path):
    from streamlit_app.services.run_tasks import stage_retry_inputs
    with pytest.raises(ValueError, match="Upload the file again"):
        stage_retry_inputs({}, [], staging_root=tmp_path)
