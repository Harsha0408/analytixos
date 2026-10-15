from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.services.observability.metrics import get_metrics_registry
from app.services.analytics.visualization_contract import visualization_result_is_usable
from app.release_info import RELEASE_VERSION

logger = logging.getLogger(__name__)


class RunTrace:
    """Append-only, redacted stage trace for terminal debugging."""

    # Contract-level lineage only: these are artifact names, never field values or
    # source rows. It makes stage-to-stage movement inspectable without copying
    # business data or credentials into diagnostic logs.
    STAGE_IO = {
        "bootstrap": ((), ("correlation_id", "workflow_run")),
        "ingestion": (("data_scope",), ("batch", "bronze_table_map")),
        "schema": (("bronze_table_map",), ("raw_source_profile", "source_profile")),
        "normalization": (("raw_source_profile", "source_profile", "bronze_table_map"), ("source_profile", "cleaned_table_map", "dmf_quality_results", "cleaning_lineage")),
        "data_quality": (("source_profile", "cleaned_table_map", "dmf_quality_results"), ("cleaned_data_quality_profile", "data_quality_profile")),
        "business": (("source_profile", "cleaned_table_map"), ("business_ontology",)),
        "modeling": (("business_ontology", "source_profile"), ("entity_blueprint", "analytical_model_plan")),
        "validation": (("entity_blueprint", "analytical_model_plan"), ("validation_report",)),
        "repair": (("entity_blueprint", "validation_report"), ("entity_blueprint",)),
        "mart": (("analytical_model_plan", "entity_blueprint"), ("mart_plan",)),
        "mart_execution": (("mart_plan",), ("physical_model_metadata",)),
        "curated_data_quality": (("mart_plan", "physical_model_metadata"), ("dmf_quality_results",)),
        "cortex": (("mart_plan", "entity_blueprint"), ("cortex_capability_assessment",)),
        "cortex_capability": (("mart_plan", "entity_blueprint"), ("cortex_capability_assessment",)),
        "text_intelligence": (("cortex_capability_assessment", "source_profile"), ("text_intelligence_report",)),
        "kpi": (("business_ontology", "entity_blueprint", "mart_plan", "cortex_capability_assessment"), ("kpi_candidates", "kpi_catalog", "kpi_validation_report", "kpi_scoring_artifact", "kpi_selected_portfolio", "kpi_draft_execution_pool")),
        "kpi_execution": (("kpi_catalog", "kpi_draft_execution_pool", "kpi_selected_portfolio", "mart_plan"), ("kpi_execution_results",)),
        "insights": (("kpi_execution_results",), ("insight_portfolio",)),
        "visualization": (("kpi_execution_results", "mart_plan"), ("visualization_plan", "visualization_execution_results")),
        "semantic": (("kpi_execution_results", "visualization_plan", "mart_plan"), ("semantic_model",)),
        "evaluation": (("kpi_execution_results", "semantic_model"), ("evaluation_report",)),
        "product": (("semantic_model", "evaluation_report"), ("product_definition",)),
        "governance": (("product_definition", "evaluation_report"), ("workflow_status", "workflow_run")),
    }

    def __init__(self, directory: str | Path | None = None):
        configured_directory = directory or os.getenv("PLATFORM_TRACE_DIR", "outputs/observability")
        self.directory = Path(configured_directory).expanduser()
        # Keep the legacy flat JSONL for existing tools while adding a per-run
        # directory suitable for support bundles and audit/lineage inspection.
        configured_runs = os.getenv("PLATFORM_RUNS_DIR")
        self.runs_directory = Path(configured_runs).expanduser() if configured_runs else self.directory.parent / "runs"
        self.enabled = os.getenv("PLATFORM_TRACE_ENABLED", "1") != "0"
        self.console = os.getenv("PLATFORM_TRACE_CONSOLE", "1") != "0"

    @staticmethod
    def _safe_token(value: object, max_len: int = 120) -> str:
        token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("._-")
        return (token or "unknown")[:max_len]

    @classmethod
    def _run_id(cls, state) -> str:
        value = (
            getattr(state, "correlation_id", None)
            or getattr(getattr(state, "workflow_run", None), "run_id", None)
            or getattr(state, "project_name", None)
            or "unknown"
        )
        return cls._safe_token(value)

    @staticmethod
    def _append_jsonl(path: Path, record: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()

    @staticmethod
    def _atomic_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(payload, default=str, ensure_ascii=False, indent=2).encode("utf-8")
        fd, temp_name = tempfile.mkstemp(prefix=".run-trace-", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def _update_manifest(self, run_root: Path, record: dict, *, artifact: dict | None = None) -> None:
        manifest_path = run_root / "run.json"
        try:
            manifest_exists = manifest_path.exists()
            if manifest_exists:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                # A legacy manifest upgraded by a newer runtime must not be
                # falsely attributed to that newer build.
                manifest.setdefault("created_with_release_version", None)
            else:
                manifest = {
                    "schema_version": 1, "run_id": record["run_id"], "project": record.get("project"),
                    "started_at": record["timestamp"], "updated_at": record["timestamp"],
                    "status": "running", "event_count": 0, "stages": {}, "artifacts": [],
                    "created_with_release_version": record.get("release_version", RELEASE_VERSION),
                }
            manifest["last_seen_release_version"] = record.get("release_version", RELEASE_VERSION)
            manifest["updated_at"] = record.get("timestamp")
            if not manifest.get("started_at"):
                manifest["started_at"] = record.get("timestamp")
            if record.get("project"):
                manifest["project"] = record["project"]
            if not artifact:
                manifest["event_count"] = int(manifest.get("event_count", 0)) + 1
                manifest["last_sequence"] = record.get("sequence")
                manifest["last_event"] = record.get("event")
                manifest["last_stage"] = record.get("stage")
                stage_item = manifest.setdefault("stages", {}).setdefault(str(record.get("stage")), {"events": 0})
                stage_item["events"] = int(stage_item.get("events", 0)) + 1
                stage_item["last_status"] = record.get("status")
                stage_item["last_event"] = record.get("event")
                if (
                    record.get("status") in {"failed", "failure", "error"}
                    or record.get("event") in {"stage_failed", "handoff_failed", "terminal_integrity_failed", "state_artifact_missing"}
                ):
                    manifest["status"] = "failed"
                    manifest["error"] = record.get("error") or (record.get("details") or {}).get("error")
                    manifest["finished_at"] = record.get("timestamp")
                elif record.get("stage") == "governance" and record.get("event") == "stage_complete" and record.get("status") == "success":
                    manifest["status"] = "completed"
                    manifest["finished_at"] = record.get("timestamp")
                elif record.get("stage") == "governance" and record.get("event") == "stage_complete" and record.get("status") == "partial":
                    manifest["status"] = "completed_partial"
                    manifest["finished_at"] = record.get("timestamp")
                elif record.get("status") == "waiting":
                    # A user can still be personalizing an already-published
                    # workspace. Do not downgrade the durable release manifest
                    # when the graph pauses for that non-gating selection.
                    if not (manifest.get("status") == "completed" and (record.get("details") or {}).get("publication_ready") is True):
                        manifest["status"] = "waiting_for_approval"
            else:
                artifacts = manifest.setdefault("artifacts", [])
                if not any(item.get("sha256") == artifact.get("sha256") and item.get("path") == artifact.get("path") for item in artifacts):
                    artifacts.append(artifact)
            self._atomic_json(manifest_path, manifest)
        except Exception as exc:
            # Diagnostics must never turn a successfully computed stage into an
            # analytical failure. Keep a warning in the terminal and continue.
            logger.warning("run_manifest_write_failed path=%s error=%s", manifest_path, exc)

    def write_artifact(self, state, name: str, payload) -> dict:
        """Write a deterministic JSON artifact in the run bundle and return lineage metadata.

        Only metadata/evidence objects should be passed here; source data rows and
        credentials must never be written to observability artifacts.
        """
        run_id = self._run_id(state)
        raw_parts = Path(str(name or "artifact.json")).parts
        if not raw_parts or Path(str(name)).is_absolute() or any(part in {"..", "."} for part in raw_parts):
            raise ValueError("Run artifact name must be a safe relative path")
        safe_parts = [self._safe_token(part, max_len=100) for part in raw_parts]
        if not safe_parts[-1].endswith(".json"):
            safe_parts[-1] += ".json"
        relative_under_run = Path("artifacts", *safe_parts)
        run_root = (self.runs_directory / run_id).resolve()
        destination = (run_root / relative_under_run).resolve()
        destination.relative_to(run_root)
        if hasattr(payload, "model_dump"):
            payload = payload.model_dump(mode="json", warnings="none")
        encoded = json.dumps(payload, default=str, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            fd, temp_name = tempfile.mkstemp(prefix=".artifact-", suffix=".tmp", dir=str(destination.parent))
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_name, destination)
            except Exception:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
                raise
        artifact = {
            "name": str(name), "path": destination.as_posix(),
            "sha256": digest, "size_bytes": len(encoded),
            "item_count": len(payload) if isinstance(payload, (list, dict)) else 1,
        }
        self._update_manifest(run_root, {"run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(), "project": getattr(state, "project_name", None)}, artifact=artifact)
        return artifact

    @staticmethod
    def snapshot(state) -> dict:
        stage_results = list(getattr(state, "stage_results", []) or [])
        normalization_result = next(
            (item for item in reversed(stage_results) if str(item.get("stage", "")).casefold() == "normalization"),
            {},
        )
        dataset_outcomes = getattr(state, "dataset_outcomes", {}) or {}
        artifact_refs = getattr(state, "state_artifact_refs", {}) or {}
        source_profile_ref = artifact_refs.get("source_profile", {}) if isinstance(artifact_refs, dict) else {}
        raw_profile_ref = artifact_refs.get("raw_source_profile", {}) if isinstance(artifact_refs, dict) else {}
        quality_ref = artifact_refs.get("data_quality_profile", {}) if isinstance(artifact_refs, dict) else {}
        cleaned_quality_ref = artifact_refs.get("cleaned_data_quality_profile", {}) if isinstance(artifact_refs, dict) else {}
        state_payload_metrics = getattr(state, "state_payload_metrics", {}) or {}
        def effective_count(field_name: str, value) -> int:
            if isinstance(value, (list, tuple, dict, set)) and len(value):
                return len(value)
            reference = artifact_refs.get(field_name, {}) if isinstance(artifact_refs, dict) else {}
            try:
                return int(reference.get("item_count", 0) or 0)
            except (TypeError, ValueError):
                return 0
        normalization_dataset_durations = {
            str(name): float(outcome["preparation_duration_ms"])
            for name, outcome in dataset_outcomes.items()
            if isinstance(outcome, dict) and outcome.get("preparation_duration_ms") is not None
        }
        return {
            "normalization_phase_timings_ms": dict(normalization_result.get("phase_timings_ms", {}) or {}),
            "normalization_dataset_durations_ms": normalization_dataset_durations,
            "workflow_status": getattr(getattr(state, "workflow_status", None), "value", getattr(state, "workflow_status", None)),
            "datasets": len(getattr(getattr(state, "data_scope", None), "dataset_ids", []) or []),
            "bronze_tables": len(getattr(state, "bronze_table_map", {}) or {}),
            "cleaned_tables": len(getattr(state, "cleaned_table_map", {}) or {}),
            "source_tables": len(getattr(getattr(state, "source_profile", None), "tables", []) or [])
                or int((source_profile_ref.get("summary", {}) or {}).get("table_count", 0) or 0),
            "raw_source_tables": len(getattr(getattr(state, "raw_source_profile", None), "tables", []) or [])
                or int((raw_profile_ref.get("summary", {}) or {}).get("table_count", 0) or 0),
            "entities": len(getattr(getattr(state, "entity_blueprint", None), "entities", []) or []),
            "relationships": len(getattr(getattr(state, "entity_blueprint", None), "relationships", []) or []),
            "mart_objects": len(getattr(getattr(state, "mart_plan", None), "objects", []) or []),
            "raw_dmf_checks": effective_count("raw_dmf_quality_results", getattr(state, "raw_dmf_quality_results", []) or []),
            "dmf_checks": effective_count("dmf_quality_results", getattr(state, "dmf_quality_results", []) or []),
            "kpi_candidates": effective_count("kpi_candidates", getattr(state, "kpi_candidates", []) or []),
            "kpi_validated": len(getattr(state, "kpi_validated_candidates", []) or []),
            "kpi_llm_shortlist": len(getattr(state, "kpi_llm_shortlist", []) or []),
            # Keep recommendation, current portfolio and approval counts distinct:
            # the AI shortlist can legitimately differ from the user-approved set.
            "kpi_recommended": len(getattr(getattr(state, "kpi_scoring_artifact", None), "selected_kpis", []) or []),
            "kpi_portfolio_current": len(getattr(state, "kpi_selected_portfolio", []) or []),
            "kpi_draft_execution_pool": len(getattr(state, "kpi_draft_execution_pool", []) or []),
            "kpi_approved": (
                len(getattr(state, "kpi_selected_portfolio", []) or [])
                if str(getattr(getattr(getattr(state, "approvals", None), "kpi", None), "value", getattr(getattr(state, "approvals", None), "kpi", ""))).lower() == "approved"
                else 0
            ),
            "kpi_selected": len(getattr(state, "kpi_selected_portfolio", []) or []),
            "kpi_selection_mode": getattr(getattr(state, "kpi_scoring_artifact", None), "selection_mode", None),
            "kpi_selection_fallback": bool(getattr(getattr(state, "kpi_scoring_artifact", None), "fallback_reason", None)),
            "kpi_scoring_mode": getattr(getattr(state, "kpi_scoring_artifact", None), "scoring_mode", None),
            "kpi_results": len(getattr(state, "kpi_execution_results", []) or []),
            "insights": len(getattr(getattr(state, "insight_portfolio", None), "insights", []) or []),
            "visualizations_planned": len(getattr(getattr(state, "visualization_plan", None), "items", []) or []),
            "visualizations_executed": len(getattr(state, "visualization_execution_results", []) or []),
            "visualizations_succeeded": sum(1 for r in (getattr(state, "visualization_execution_results", []) or []) if visualization_result_is_usable(r)),
            "visualizations_failed": sum(1 for r in (getattr(state, "visualization_execution_results", []) or []) if not visualization_result_is_usable(r)),
            "visualizations_usable": sum(1 for r in (getattr(state, "visualization_execution_results", []) or []) if visualization_result_is_usable(r)),
            "visualization_plan_empty": not bool(getattr(getattr(state, "visualization_plan", None), "items", []) or []),
            "evaluation_status": getattr(getattr(getattr(state, "evaluation_report", None), "evaluation_status", None), "value", None),
            "evaluation_failed_metrics": [
                {"metric_name": getattr(m, "metric_name", None), "score": getattr(m, "score", None), "threshold": getattr(m, "threshold", None)}
                for m in (getattr(getattr(state, "evaluation_report", None), "metrics", []) or [])
                if str(getattr(getattr(m, "status", None), "value", getattr(m, "status", ""))).lower() == "failed"
            ],
            "source_null_cells": int(getattr(getattr(state, "data_quality_profile", None), "total_null_cells", 0) or 0)
                or int((quality_ref.get("summary", {}) or {}).get("total_null_cells", 0) or 0),
            "cleaned_null_cells": int(getattr(getattr(state, "cleaned_data_quality_profile", None), "total_null_cells", 0) or 0)
                or int((cleaned_quality_ref.get("summary", {}) or {}).get("total_null_cells", 0) or 0),
            "state_payload_metrics": state_payload_metrics,
            "state_artifact_refs": {
                name: {"size_bytes": ref.get("size_bytes"), "sha256": ref.get("sha256"), "summary": ref.get("summary", {})}
                for name, ref in artifact_refs.items() if isinstance(ref, dict)
            },
            "near_duplicate_candidates": sum(len(rows) for rows in (getattr(getattr(state, "data_preparation_report", None), "near_duplicate_candidates", {}) or {}).values()),
            "text_intelligence_status": getattr(getattr(state, "text_intelligence_report", None), "status", None),
            "text_fields_detected": int(getattr(getattr(state, "text_intelligence_report", None), "fields_detected", 0) or 0),
            "text_fields_analyzed": int(getattr(getattr(state, "text_intelligence_report", None), "fields_analyzed", 0) or 0),
            "text_rows_analyzed": int(getattr(getattr(state, "text_intelligence_report", None), "rows_analyzed", 0) or 0),
            "semantic_model": bool(getattr(state, "semantic_model", None)),
            "evaluation_report": bool(getattr(state, "evaluation_report", None)),
            "product_definition": bool(getattr(state, "product_definition", None)),
            "errors": len(getattr(state, "errors", []) or []),
            "workflow_errors": len(getattr(state, "errors", []) or []),
        }

    @staticmethod
    def _artifact_item_count(value) -> int | None:
        if isinstance(value, (list, tuple, set, dict)):
            return len(value)
        for member in ("kpis", "objects", "tables", "entities", "relationships", "items", "insights", "metrics", "decisions", "approved_kpis", "rows", "dataset_ids"):
            nested = getattr(value, member, None)
            if isinstance(nested, (list, tuple, set, dict)):
                return len(nested)
        return 1 if value is not None else 0

    @classmethod
    def _artifact_descriptors(cls, state, fields: tuple[str, ...] | list[str]) -> list[dict]:
        references = getattr(state, "state_artifact_refs", {}) or {}
        result = []
        for field_name in fields:
            value = getattr(state, field_name, None)
            reference = references.get(field_name, {}) if isinstance(references, dict) else {}
            count = cls._artifact_item_count(value)
            present = value is not None and not (isinstance(value, (list, dict, tuple, set)) and len(value) == 0)
            # An empty compacted state field is not empty data when a valid
            # checksum-verified external artifact reference owns its payload.
            if not present and reference:
                ref_count = reference.get("item_count")
                present = ref_count is None or int(ref_count or 0) > 0
                if ref_count is not None:
                    count = int(ref_count or 0)
            descriptor = {"artifact": field_name, "present": bool(present), "item_count": count or 0}
            if reference:
                descriptor.update({
                    "artifact_path": reference.get("relative_path"),
                    "sha256": reference.get("sha256"),
                    "size_bytes": reference.get("size_bytes"),
                })
            result.append(descriptor)
        return result

    def emit(self, state, *, stage: str, status: str, event: str, duration_ms: float | None = None, error: str | None = None, details: dict | None = None) -> dict:
        timestamp = datetime.now(timezone.utc).isoformat()
        run_id = self._run_id(state)
        try:
            sequence = int(getattr(state, "trace_sequence", 0) or 0) + 1
            setattr(state, "trace_sequence", sequence)
        except Exception:
            sequence = int(len(getattr(state, "observability_events", []) or [])) + 1
        details = dict(details or {})
        stage_io = self.STAGE_IO.get(str(stage))
        if stage_io:
            if "inputs" not in details:
                details["inputs"] = self._artifact_descriptors(state, stage_io[0])
            if "outputs" not in details:
                details["outputs"] = self._artifact_descriptors(state, stage_io[1])
        lineage = {
            "inputs": details.get("inputs", []),
            "outputs": details.get("outputs", []),
            "rows_read": details.get("rows_read"),
            "rows_written": details.get("rows_written"),
            "schema_fingerprint": details.get("schema_fingerprint"),
            "content_fingerprint": details.get("content_fingerprint"),
            "dataset_lineage": details.get("dataset_lineage", getattr(state, "cleaning_lineage", []) or []),
        }
        record = {
            "event_id": uuid4().hex,
            "sequence": sequence,
            "timestamp": timestamp,
            "run_id": run_id,
            "release_version": RELEASE_VERSION,
            "project": getattr(state, "project_name", None),
            "stage": stage,
            "event": event,
            "status": status,
            "duration_ms": duration_ms,
            "details": details,
            "lineage": lineage,
            "snapshot": self.snapshot(state),
            "state_payload_metrics": getattr(state, "state_payload_metrics", {}) or {},
        }
        if error:
            record["error"] = str(error)
        try:
            state.observability_events.append(record)
        except Exception:
            pass
        try:
            metrics = get_metrics_registry()
            metrics.observe_stage(stage, status, duration_ms)
            if os.getenv("PLATFORM_METRICS_AUTOFLUSH", "0") == "1":
                metrics.flush()
        except Exception:
            pass

        if self.enabled:
            try:
                legacy_path = self.directory / f"{run_id}.jsonl"
                run_root = (self.runs_directory / run_id).resolve()
                run_root.relative_to(self.runs_directory.resolve())
                self._append_jsonl(legacy_path, record)
                self._append_jsonl(run_root / "events.jsonl", record)
                self._append_jsonl(run_root / "lineage.jsonl", {
                    "event_id": record["event_id"], "sequence": sequence,
                    "timestamp": timestamp, "run_id": run_id, "stage": stage,
                    "event": event, "status": status, "lineage": lineage,
                })
                self._append_jsonl(run_root / "state_snapshots.jsonl", {
                    "event_id": record["event_id"], "sequence": sequence,
                    "timestamp": timestamp, "run_id": run_id, "stage": stage,
                    "event": event, "status": status, "snapshot": record["snapshot"],
                    "state_payload_metrics": record["state_payload_metrics"],
                })
                if error or status in {"failed", "failure", "error"} or event in {"stage_failed", "handoff_failed", "terminal_integrity_failed", "state_artifact_missing"}:
                    self._append_jsonl(run_root / "errors.jsonl", {
                        "event_id": record["event_id"], "sequence": sequence,
                        "timestamp": timestamp, "run_id": run_id, "stage": stage,
                        "event": event, "status": status, "error": error or details.get("error"),
                        "details": details,
                    })
                self._update_manifest(run_root, record)
            except Exception as exc:
                logger.warning("run_trace_persistence_failed run_id=%s event=%s error=%s", run_id, event, exc)

        if self.console:
            logger.info("platform_trace", extra={"trace_record": record})
            # Print every emitted phase to the launching terminal. Payloads are
            # summarized; the complete structured records live in JSONL/artifacts.
            compact_details = json.dumps(details, default=str, ensure_ascii=False, separators=(",", ":"))
            if len(compact_details) > 700:
                compact_details = compact_details[:697] + "..."
            snapshot = record.get("snapshot", {})
            summary = (
                f"datasets={snapshot.get('datasets', 0)} bronze={snapshot.get('bronze_tables', 0)} "
                f"cleaned={snapshot.get('cleaned_tables', 0)} marts={snapshot.get('mart_objects', 0)} "
                f"kpi_candidates={snapshot.get('kpi_candidates', 0)} kpi_validated={snapshot.get('kpi_validated', 0)} "
                f"kpi_shortlist={snapshot.get('kpi_llm_shortlist', 0)} kpi_recommended={snapshot.get('kpi_recommended', 0)} "
                f"kpi_approved={snapshot.get('kpi_approved', 0)} kpi_portfolio={snapshot.get('kpi_portfolio_current', snapshot.get('kpi_selected', 0))} "
                f"kpi_mode={snapshot.get('kpi_selection_mode') or 'not_set'} kpi_fallback={snapshot.get('kpi_selection_fallback', False)} "
                f"score_mode={snapshot.get('kpi_scoring_mode') or 'not_set'} kpi_results={snapshot.get('kpi_results', 0)} "
                f"charts={snapshot.get('visualizations_executed', 0)} chart_failed={snapshot.get('visualizations_failed', 0)} "
                f"chart_usable={snapshot.get('visualizations_usable', 0)} workflow_errors={snapshot.get('workflow_errors', snapshot.get('errors', 0))} "
                f"source_nulls={snapshot.get('source_null_cells', 0)} near_dup={snapshot.get('near_duplicate_candidates', 0)} "
                f"text_status={snapshot.get('text_intelligence_status') or 'not_set'} text_fields={snapshot.get('text_fields_analyzed', 0)} "
                f"text_rows={snapshot.get('text_rows_analyzed', 0)}"
            )
            duration = f" duration_ms={duration_ms}" if duration_ms is not None else ""
            error_text = f" error={str(error)[:400]}" if error else ""
            print(
                f"[workflow run={run_id}] {stage} {event} status={status} "
                f"seq={sequence} event_id={record['event_id']} {summary}{duration} "
                f"details={compact_details}{error_text}",
                flush=True,
            )
        return record
