"""Background analysis task manager used by the customer workspace UI.

The worker owns its Snowflake runtime and temporary upload folder. The Streamlit
thread only polls sanitized task/progress metadata, so users can see progress and
request cancellation while long analyses execute.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any
from uuid import uuid4

from app.services.observability.run_control import RUN_CONTROL


def stage_retry_inputs(frames: dict[str, Any], filenames: list[str], *, staging_root: str | Path | None = None) -> tuple[Path, list[Path]]:
    """Restage session-retained source frames so a failed analysis can be rerun.

    The original uploaded bytes are discarded after ingestion for privacy. This
    helper reserializes the in-memory DataFrames using CSV (which is already a
    supported input type) and returns a fresh temporary directory plus paths.
    It never mutates the retained frames.
    """
    items = list((frames or {}).items())
    if not items:
        raise ValueError("The original source data is no longer available in this session. Upload the file again to retry.")

    root = Path(staging_root or os.getenv("ANALYTIXOS_UPLOAD_STAGING_DIR", "outputs/upload_staging")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    upload_dir = Path(tempfile.mkdtemp(prefix="retry-analysis-", dir=str(root)))
    paths: list[Path] = []
    used_names: set[str] = set()
    try:
        for index, (frame_name, frame) in enumerate(items):
            original_name = filenames[index] if index < len(filenames) else str(frame_name)
            stem = Path(str(original_name)).stem or Path(str(frame_name)).stem or f"source_{index + 1}"
            candidate = f"{stem}.csv"
            if candidate.casefold() in used_names:
                candidate = f"{stem}_{index + 1}.csv"
            used_names.add(candidate.casefold())
            path = upload_dir / candidate
            if not hasattr(frame, "to_csv"):
                raise TypeError(f"Retained source {frame_name!r} is not a tabular DataFrame and cannot be retried safely.")
            frame.to_csv(path, index=False)
            paths.append(path)
        return upload_dir, paths
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise


@dataclass
class AnalysisTask:
    task_id: str
    run_id: str
    filenames: list[str]
    frames: dict[str, Any]
    upload_dir: str
    tenant_id: str | None = None
    future: Future | None = None
    runtime: Any = None
    submitted_at: float = field(default_factory=__import__("time").monotonic)


class AnalysisTaskManager:
    def __init__(self, max_workers: int | None = None):
        workers = max_workers or max(1, min(4, int(os.getenv("ANALYTIXOS_ANALYSIS_WORKERS", "2"))))
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="analytixos-analysis")
        self._lock = threading.RLock()
        self._tasks: dict[str, AnalysisTask] = {}

    def submit(self, *, paths: list[str | Path], upload_dir: str | Path,
               filenames: list[str], frames: dict[str, Any], tenant_id: str | None = None,
               run_id: str | None = None, runtime_factory=None) -> AnalysisTask:
        paths = [Path(path) for path in paths]
        directory = Path(upload_dir)
        if not paths or any(not p.is_file() for p in paths):
            raise ValueError("Analysis task requires existing uploaded file paths")
        if not directory.exists():
            raise ValueError("Analysis upload staging directory does not exist")
        task = AnalysisTask(
            task_id=uuid4().hex,
            run_id=run_id or uuid4().hex,
            filenames=list(filenames), frames=dict(frames), upload_dir=str(directory), tenant_id=tenant_id,
        )
        with self._lock:
            self._tasks[task.task_id] = task
        RUN_CONTROL.record(task.run_id, status="running", stage="queued", progress=0.0)
        task.future = self._executor.submit(self._worker, task, paths, runtime_factory)
        return task

    @staticmethod
    def _worker(task: AnalysisTask, paths: list[Path], runtime_factory=None):
        runtime = None
        try:
            if runtime_factory is None:
                from streamlit_app.services.pilot_runtime import PilotRuntime
                runtime_factory = PilotRuntime
            runtime = runtime_factory(tenant_id=task.tenant_id)
            task.runtime = runtime
            return runtime.run(
                file_path=paths,
                cleaning_overrides={},
                tenant_id=task.tenant_id,
                correlation_id=task.run_id,
            )
        finally:
            # Raw staged uploads are only needed while the ingestion worker runs.
            # Remove them even on exceptions and cancellation.
            try:
                shutil.rmtree(task.upload_dir, ignore_errors=True)
            except Exception:
                pass

    def get(self, task_id: str | None) -> AnalysisTask | None:
        if not task_id:
            return None
        with self._lock:
            return self._tasks.get(str(task_id))

    def cancel(self, task_id: str) -> dict:
        task = self.get(task_id)
        if task is None:
            return {"accepted": False, "status": "not_found", "message": "This analysis task is no longer available."}
        task_snapshot = RUN_CONTROL.snapshot(task.run_id)
        if task.future is not None and task.future.done():
            return {"accepted": False, "status": "completed", "message": "This analysis has already finished."}
        result = RUN_CONTROL.cancel(task.run_id)
        return result if task_snapshot or result.get("accepted") else {
            "accepted": False, "status": "not_active", "message": "This analysis has not started running yet."
        }

    def remove(self, task_id: str) -> AnalysisTask | None:
        with self._lock:
            return self._tasks.pop(str(task_id), None)


ANALYSIS_TASKS = AnalysisTaskManager()
