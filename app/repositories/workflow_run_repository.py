from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.artifacts.workflow_run import WorkflowRun


class WorkflowRunRepository(ABC):
    """
    Persistence contract for WorkflowRun.

    The workflow orchestration layer depends on this interface,
    not on a particular persistence technology.

    Implementations may persist WorkflowRun to:

        - local files
        - Snowflake
        - another durable database

    The domain model remains WorkflowRun.
    """

    @abstractmethod
    def create(
        self,
        workflow_run: WorkflowRun,
    ) -> WorkflowRun:
        """
        Persist a new workflow run.

        Implementations should reject duplicate run IDs.
        """
        raise NotImplementedError

    @abstractmethod
    def get(
        self,
        run_id: str,
    ) -> WorkflowRun | None:
        """
        Retrieve a workflow run by run ID.
        """
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        workflow_run: WorkflowRun,
    ) -> WorkflowRun:
        """
        Replace the persisted representation of a workflow run.
        """
        raise NotImplementedError

    @abstractmethod
    def delete(
        self,
        run_id: str,
    ) -> None:
        """
        Delete a workflow run.

        This is primarily useful for development/test
        implementations. Production policy may eventually
        prohibit physical deletion.
        """
        raise NotImplementedError

    @abstractmethod
    def list(
        self,
    ) -> list[WorkflowRun]:
        """
        Return all persisted workflow runs.
        """
        raise NotImplementedError


class FileWorkflowRunRepository(
    WorkflowRunRepository
):
    """
    Durable local implementation of WorkflowRunRepository.

    This implementation is intentionally simple.

    Storage layout:

        <root>/
            <run_id>.json

    The repository stores the complete WorkflowRun artifact.

    This is NOT the production persistence implementation.

    It exists to establish and test the persistence contract
    before introducing Snowflake-backed workflow metadata.

    Writes use an atomic temporary-file replacement so a process
    interruption does not normally leave a partially written
    JSON document.
    """

    def __init__(
        self,
        root: str | Path,
    ):
        self.root = Path(root)

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ==========================================================
    # INTERNAL HELPERS
    # ==========================================================

    def _path(
        self,
        run_id: str,
    ) -> Path:
        """
        Resolve a workflow run to its storage path.

        Run IDs are intentionally restricted from containing
        path separators.
        """

        if not run_id:
            raise ValueError(
                "run_id must not be empty"
            )

        if (
            "/" in run_id
            or "\\" in run_id
            or run_id in {".", ".."}
        ):

            raise ValueError(
                "run_id contains invalid path characters"
            )

        return self.root / f"{run_id}.json"

    @staticmethod
    def _serialize(
        workflow_run: WorkflowRun,
    ) -> str:
        """
        Serialize WorkflowRun using its Pydantic JSON mode.
        """

        payload = workflow_run.model_dump(
            mode="json"
        )

        return json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )

    @staticmethod
    def _deserialize(
        raw: str,
    ) -> WorkflowRun:
        """
        Deserialize persisted JSON into the domain model.
        """

        payload = json.loads(raw)

        return WorkflowRun.model_validate(
            payload
        )

    def _write_atomic(
        self,
        path: Path,
        content: str,
    ) -> None:
        """
        Atomically replace the destination file.

        The temporary file is created in the same directory
        so os.replace() remains on the same filesystem.
        """

        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.root,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:

            temporary_path = Path(
                temporary.name
            )

            temporary.write(
                content
            )

            temporary.flush()

        temporary_path.replace(
            path
        )

    # ==========================================================
    # CREATE
    # ==========================================================

    def create(
        self,
        workflow_run: WorkflowRun,
    ) -> WorkflowRun:

        path = self._path(
            workflow_run.run_id
        )

        if path.exists():

            raise ValueError(
                "Workflow run already exists: "
                f"{workflow_run.run_id}"
            )

        self._write_atomic(
            path,
            self._serialize(
                workflow_run
            ),
        )

        return workflow_run

    # ==========================================================
    # GET
    # ==========================================================

    def get(
        self,
        run_id: str,
    ) -> WorkflowRun | None:

        path = self._path(
            run_id
        )

        if not path.exists():
            return None

        raw = path.read_text(
            encoding="utf-8"
        )

        return self._deserialize(
            raw
        )

    # ==========================================================
    # UPDATE
    # ==========================================================

    def update(
        self,
        workflow_run: WorkflowRun,
    ) -> WorkflowRun:

        path = self._path(
            workflow_run.run_id
        )

        if not path.exists():

            raise ValueError(
                "Cannot update missing workflow run: "
                f"{workflow_run.run_id}"
            )

        self._write_atomic(
            path,
            self._serialize(
                workflow_run
            ),
        )

        return workflow_run

    # ==========================================================
    # DELETE
    # ==========================================================

    def delete(
        self,
        run_id: str,
    ) -> None:

        path = self._path(
            run_id
        )

        if path.exists():
            path.unlink()

    # ==========================================================
    # LIST
    # ==========================================================

    def list(
        self,
    ) -> list[WorkflowRun]:

        runs: list[WorkflowRun] = []

        for path in sorted(
            self.root.glob("*.json")
        ):

            raw = path.read_text(
                encoding="utf-8"
            )

            runs.append(
                self._deserialize(
                    raw
                )
            )

        return runs
