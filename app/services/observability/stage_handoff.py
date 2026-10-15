from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.release_info import RELEASE_VERSION

from app.services.analytics.visualization_contract import visualization_result_is_usable


class StageHandoffError(ValueError):
    pass


class StageHandoffValidator:
    """Validate content, not just non-nullness, at workflow stage boundaries.

    The requirements describe artifact shapes shared by all data domains. Evidence
    summaries are written to the run history so a failed transition shows exactly
    which contract was checked and how much usable data was available.
    """

    REQUIREMENTS = {
        "ingestion": ("data_scope", "batch", "bronze_table_map"),
        "schema": ("data_scope", "source_profile"),
        "normalization": ("raw_source_profile", "source_profile", "cleaned_table_map", "dmf_quality_results"),
        "data_quality": ("source_profile", "cleaned_table_map", "dmf_quality_results"),
        "business": ("source_profile", "business_ontology"),
        "modeling": ("business_ontology", "entity_blueprint", "analytical_model_plan"),
        "validation": ("entity_blueprint", "validation_report"),
        "repair": ("entity_blueprint",),
        "mart": ("analytical_model_plan", "mart_plan"),
        "mart_execution": ("mart_plan", "physical_model_metadata"),
        "curated_data_quality": ("mart_plan", "dmf_quality_results"),
        "cortex": ("mart_plan", "cortex_capability_assessment"),
        "text_intelligence": ("cortex_capability_assessment", "text_intelligence_report"),
        "kpi": ("mart_plan", "kpi_catalog", "kpi_scoring_artifact", "kpi_selected_portfolio"),
        "kpi_execution": ("kpi_selected_portfolio", "kpi_execution_results"),
        "insights": ("kpi_execution_results", "insight_portfolio"),
        "visualization": ("kpi_execution_results", "visualization_plan"),
        "semantic": ("mart_plan", "kpi_execution_results", "visualization_plan", "semantic_model"),
        "evaluation": ("kpi_execution_results", "semantic_model", "evaluation_report"),
        "product": ("semantic_model", "evaluation_report", "product_definition"),
    }

    # Min-count contracts on *contents* that a downstream stage needs, not just
    # whether a dataclass/Pydantic object happens to exist.
    CONTENT_REQUIREMENTS = {
        "schema": (("source_profile", "tables"),),
        "normalization": (("raw_source_profile", "tables"), ("source_profile", "tables"), ("cleaned_table_map",), ("dmf_quality_results",)),
        "data_quality": (("source_profile", "tables"), ("cleaned_table_map",), ("dmf_quality_results",)),
        "business": (("business_ontology", "concepts"), ("business_ontology", "processes")),
        "modeling": (("entity_blueprint", "entities"), ("analytical_model_plan", "tables")),
        "mart": (("mart_plan", "objects"),),
        "curated_data_quality": (("mart_plan", "objects"), ("dmf_quality_results",)),
        "cortex": (("cortex_capability_assessment", "decisions"),),
        "kpi": (("kpi_catalog", "kpis"), ("kpi_validation_report", "approved_kpis"), ("kpi_selected_portfolio",)),
        "kpi_execution": (("kpi_execution_results",),),
        "insights": (("insight_portfolio", "insights"),),
        "semantic": (("semantic_model", "entities"), ("semantic_model", "metrics")),
        "product": (("product_definition",),),
    }

    @staticmethod
    def _path(state: Any, path: tuple[str, ...]):
        value = state
        for member in path:
            if isinstance(value, Mapping):
                value = value.get(member)
            else:
                value = getattr(value, member, None)
            if value is None:
                break
        return value

    @classmethod
    def _count(cls, value: Any) -> int | None:
        if isinstance(value, (list, tuple, dict, set, str)):
            return len(value)
        return None

    @classmethod
    def _summarize_artifact(cls, value: Any) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "present": value is not None,
            "type": type(value).__name__ if value is not None else None,
        }
        count = cls._count(value)
        if count is not None:
            summary["count"] = count
        if value is not None and not isinstance(value, (str, list, tuple, dict, set)):
            for collection_name in (
                "tables", "columns", "entities", "relationships", "objects",
                "concepts", "processes", "kpis", "approved_kpis", "rejected_kpis",
                "items", "metrics", "insights", "decisions", "results", "rows",
            ):
                member = getattr(value, collection_name, None)
                member_count = cls._count(member)
                if member_count is not None:
                    summary[f"{collection_name}_count"] = member_count
        return summary

    @staticmethod
    def _normalized_name(value: Any) -> str:
        return str(value or "").replace('"', "").strip().casefold()

    @classmethod
    def _normalized_leaf(cls, value: Any) -> str:
        normalized = cls._normalized_name(value).rstrip(";")
        return normalized.rsplit(".", 1)[-1]

    @classmethod
    def _content_errors(cls, state, stage: str) -> list[str]:
        errors: list[str] = []
        for path in cls.CONTENT_REQUIREMENTS.get(stage, ()):
            value = cls._path(state, path)
            count = cls._count(value)
            # Non-empty values are required for list/dict/string content; scalar
            # artifact objects (e.g., product_definition) are checked separately.
            if value is None or (count is not None and count == 0):
                errors.append(".".join(path) + " (required content is empty)")

        if stage == "ingestion":
            scope = getattr(state, "data_scope", None)
            if scope is None or not (getattr(scope, "dataset_ids", None) or []):
                errors.append("data_scope.dataset_ids (at least one dataset is required)")
            table_map = getattr(state, "bronze_table_map", {}) or {}
            if not table_map or any(not str(value or "").strip() for value in table_map.values()):
                errors.append("bronze_table_map (every registered dataset needs a physical table)")

        if stage == "schema":
            profile = getattr(state, "source_profile", None)
            tables = list(getattr(profile, "tables", []) or []) if profile is not None else []
            if tables and any(not (getattr(table, "columns", None) or []) for table in tables):
                errors.append("source_profile.tables[].columns (every profiled table needs discovered columns)")

        if stage == "normalization":
            profile_tables = list(getattr(getattr(state, "source_profile", None), "tables", []) or [])
            if profile_tables and not any(getattr(table, "row_count", 0) > 0 for table in profile_tables):
                errors.append("source_profile.tables[].row_count (no prepared records are available)")
            quality = getattr(state, "dmf_quality_results", []) or []
            usable_quality = [
                item for item in quality
                if item.get("status") == "success"
                and item.get("value") is not None
                and item.get("metric") in {"ROW_COUNT", "NULL_COUNT", "NULL_PERCENT"}
            ]
            if quality and not usable_quality:
                errors.append("dmf_quality_results (no required row/null measurement succeeded)")

        if stage == "data_quality":
            mapped = {cls._normalized_leaf(value) for value in (getattr(state, "cleaned_table_map", {}) or {}).values()}
            observed = {
                cls._normalized_leaf(item.get("object")) for item in (getattr(state, "dmf_quality_results", []) or [])
                if item.get("status") == "success" and item.get("metric") == "ROW_COUNT"
            }
            # A failed mapping is not allowed to count as successful coverage.
            if mapped and not (mapped & observed):
                errors.append("dmf_quality_results.ROW_COUNT (no successful, non-null row-count evidence matches a cleaned dataset)")

        if stage == "mart":
            objects = list(getattr(getattr(state, "mart_plan", None), "objects", []) or [])
            if objects and any(not (getattr(obj, "columns", None) or []) for obj in objects):
                errors.append("mart_plan.objects[].columns (every mart needs a physical schema contract)")

        if stage == "kpi":
            selected = list(getattr(state, "kpi_selected_portfolio", []) or [])
            validated = set(getattr(getattr(state, "kpi_validation_report", None), "approved_kpis", []) or [])
            if selected and not (set(selected) & validated):
                errors.append("kpi_selected_portfolio (no selected KPI is in the deterministic validator-approved set)")

        if stage == "kpi_execution":
            approvals = getattr(state, "approvals", None)
            approval_value = str(getattr(getattr(approvals, "kpi", None), "value", getattr(approvals, "kpi", ""))).casefold()
            draft_pool = list(getattr(state, "kpi_draft_execution_pool", []) or [])
            selected_names = draft_pool if approval_value != "approved" and draft_pool else (getattr(state, "kpi_selected_portfolio", []) or [])
            selected = {str(name).casefold() for name in selected_names}
            results = list(getattr(state, "kpi_execution_results", []) or [])
            result_names = {str(getattr(result, "kpi_name", "")).casefold() for result in results}
            missing = sorted(selected - result_names)
            if missing:
                errors.append("kpi_execution_results (missing results for selected KPI(s): " + ", ".join(missing[:8]) + ")")

        if stage == "visualization":
            plan = getattr(state, "visualization_plan", None)
            plan_items = list(getattr(plan, "items", []) or []) if plan is not None else []
            if not plan_items:
                errors.append("visualization_plan.items (at least one planned chart is required)")
            results = getattr(state, "visualization_execution_results", []) or []
            usable = [result for result in results if visualization_result_is_usable(result)]
            if plan_items and not usable:
                errors.append("visualization_execution_results (at least one usable result is required)")

        return errors

    @classmethod
    def validate(cls, state, stage: str) -> dict:
        required = list(cls.REQUIREMENTS.get(stage, ()))
        missing = []
        evidence = {}
        for field_name in required:
            value = getattr(state, field_name, None)
            evidence[field_name] = cls._summarize_artifact(value)
            if value is None or (isinstance(value, (dict, list)) and not value):
                missing.append(field_name)
        missing.extend(cls._content_errors(state, stage))
        # Preserve ordering while avoiding repeated diagnostics.
        missing = list(dict.fromkeys(missing))
        if missing:
            raise StageHandoffError(
                f"Stage handoff '{stage}' has missing or insufficient artifacts: {', '.join(missing)}"
            )
        content_evidence = {
            ".".join(path): cls._summarize_artifact(cls._path(state, path))
            for path in cls.CONTENT_REQUIREMENTS.get(stage, ())
        }
        dynamic_evidence = {}
        if stage in {"normalization", "data_quality", "curated_data_quality"}:
            quality = list(getattr(state, "dmf_quality_results", []) or [])
            dynamic_evidence["quality_measurements"] = {
                "total": len(quality),
                "success": sum(1 for item in quality if item.get("status") == "success" and item.get("value") is not None),
                "unavailable": sum(1 for item in quality if item.get("status") == "unavailable"),
                "skipped": sum(1 for item in quality if item.get("status") in {"skipped", "not_applicable"}),
            }
        if stage == "kpi":
            dynamic_evidence["kpi_discovery"] = dict(getattr(state, "kpi_discovery_diagnostics", {}) or {})
        return {
            "stage": stage,
            "status": "passed",
            "required_artifacts": required,
            "artifact_evidence": evidence,
            "content_evidence": content_evidence,
            "dynamic_evidence": dynamic_evidence,
            "content_contracts_checked": len(cls.CONTENT_REQUIREMENTS.get(stage, ())) + (1 if stage in {"ingestion", "schema", "normalization", "data_quality", "mart", "kpi", "kpi_execution", "visualization"} else 0),
        }


class PipelineIntegrityValidator:
    """Validate completed workflow evidence and report where state stopped."""

    REQUIRED_STAGES = (
        "ingestion", "schema", "normalization", "data_quality", "business",
        # Repair is conditional on model validation; it is verified separately below.
        "modeling", "validation", "mart", "mart_execution", "curated_data_quality",
        "cortex", "text_intelligence", "kpi", "kpi_execution", "insights",
        "visualization", "semantic", "evaluation", "product",
    )

    @classmethod
    def _repair_skip_is_justified(cls, state, event: dict, prior_events: list[dict]) -> bool:
        """Accept a skipped repair only when validation proves it was unnecessary.

        A skip marker is an explicit workflow decision, not a way to make a
        missing stage disappear. Require both the current validation artifact
        and the preceding successful validation trace to agree that no repair
        is needed, and reject skips after a repair/retry has already occurred.
        """
        details = event.get("details") or {}
        if not isinstance(details, Mapping):
            return False
        if details.get("reason") != "validation_passed_no_repairs_needed":
            return False
        if details.get("conditional_stage") is not True:
            return False
        try:
            reported_failed_checks = int(details.get("validation_failed_checks"))
            artifact_failed_checks = int(getattr(getattr(state, "validation_report", None), "failed_checks", -1))
            reported_retry_count = int(details.get("retry_count"))
            retry_count = int(getattr(state, "retry_count", 0) or 0)
        except (TypeError, ValueError):
            return False
        report_status = getattr(getattr(state, "validation_report", None), "overall_status", None)
        report_status = str(getattr(report_status, "value", report_status) or "").casefold()
        recorded_status = str(details.get("validation_status", "")).casefold()
        if (
            reported_failed_checks != 0
            or artifact_failed_checks != 0
            or reported_retry_count != 0
            or retry_count != 0
            or report_status != "passed"
            or recorded_status != "passed"
        ):
            return False

        validation_passed_before = any(
            str(previous.get("stage")) == "validation"
            and str(previous.get("event", "")) == "stage_complete"
            and str(previous.get("status", "")).lower() in {"success", "passed"}
            for previous in prior_events
        )
        repair_was_attempted = any(
            str(previous.get("stage")) == "repair"
            and str(previous.get("event", "")) in {"stage_start", "stage_complete", "stage_failed", "handoff_failed"}
            for previous in prior_events
        )
        return validation_passed_before and not repair_was_attempted

    @classmethod
    def repair_branch_diagnostics(cls, state, events: list[dict] | None = None) -> dict:
        """Return the evidence behind the conditional repair-branch decision."""
        events = list(events if events is not None else (getattr(state, "observability_events", []) or []))
        repair_events = [event for event in events if str(event.get("stage", "")) == "repair"]
        attempted = any(
            str(event.get("event", "")) in {"stage_start", "stage_complete", "stage_failed", "handoff_failed"}
            for event in repair_events
        )
        successful_repair_indexes = [
            index for index, event in enumerate(events)
            if str(event.get("stage", "")) == "repair"
            and str(event.get("event", "")) == "stage_complete"
            and str(event.get("status", "")).casefold() in {"success", "passed"}
        ]
        revalidated = bool(successful_repair_indexes) and any(
            str(event.get("stage", "")) == "validation"
            and str(event.get("event", "")) == "stage_complete"
            and str(event.get("status", "")).casefold() in {"success", "passed"}
            and index > successful_repair_indexes[-1]
            for index, event in enumerate(events)
        )
        report = getattr(state, "validation_report", None)
        failed_checks = getattr(report, "failed_checks", None)
        raw_report_status = getattr(report, "overall_status", None)
        report_status = str(getattr(raw_report_status, "value", raw_report_status) or "").casefold()
        retry_count = int(getattr(state, "retry_count", 0) or 0)
        skip_events = [
            (index, event) for index, event in enumerate(events)
            if str(event.get("stage", "")) == "repair" and str(event.get("event", "")) == "stage_skipped"
        ]
        if attempted and revalidated and report_status in {"passed", "success"} and (failed_checks is None or int(failed_checks or 0) == 0):
            decision = "repaired_and_revalidated"
        elif not attempted and retry_count == 0 and report_status in {"passed", "success"} and (failed_checks is None or int(failed_checks or 0) == 0):
            decision = "not_required"
        else:
            decision = "incomplete_or_invalid"
        return {
            "decision": decision,
            "repair_attempted": attempted,
            "successful_repair_events": len(successful_repair_indexes),
            "revalidated_after_last_repair": revalidated,
            "explicit_skip_event_recorded": bool(skip_events),
            "explicit_skip_event_justified": bool(skip_events) and all(
                str(event.get("status", "")).casefold() == "skipped"
                and cls._repair_skip_is_justified(state, event, events[:index])
                for index, event in skip_events
            ),
            "retry_count": retry_count,
            "validation_status": report_status or "unknown",
            "validation_failed_checks": failed_checks,
        }

    @classmethod
    def _repair_branch_errors(cls, state, events: list[dict]) -> list[str]:
        """Validate the conditional validation/repair branch without requiring a fake repair stage.

        A clean first validation may legitimately route straight to the mart stage.
        Once a repair is attempted (or retry_count is non-zero), however, both a
        successful repair event and a later successful validation event are required.
        """
        errors: list[str] = []
        retry_count = int(getattr(state, "retry_count", 0) or 0)
        repair_events = [
            (idx, event) for idx, event in enumerate(events)
            if str(event.get("stage", "")) == "repair"
        ]
        attempted = any(
            str(event.get("event", "")) in {"stage_start", "stage_complete", "stage_failed", "handoff_failed"}
            for _, event in repair_events
        )
        for event_index, event in repair_events:
            if str(event.get("event", "")) == "stage_skipped":
                if str(event.get("status", "")).casefold() != "skipped" or not cls._repair_skip_is_justified(
                    state, event, list(events[:event_index])
                ):
                    errors.append("repair skip event is not justified by a clean, first-pass validation")
        validation_report = getattr(state, "validation_report", None)
        failed_checks = getattr(validation_report, "failed_checks", None)
        report_status = str(getattr(getattr(validation_report, "overall_status", None), "value", getattr(validation_report, "overall_status", "")) or "").casefold()

        if not attempted and retry_count == 0:
            # No repair was needed on a clean first-pass validation. Absence of a
            # synthetic skip event is not an integrity failure.
            if failed_checks == 0 and report_status in {"passed", "success"}:
                return errors
            if failed_checks is None and report_status in {"passed", "success"}:
                return errors
            errors.append("validation/repair branch has no repair attempt but validation is not evidenced as a clean first-pass success")
            return errors

        successful_repairs = [
            (idx, event) for idx, event in repair_events
            if str(event.get("event", "")) == "stage_complete"
            and str(event.get("status", "")).casefold() in {"success", "passed"}
        ]
        if not successful_repairs:
            errors.append("repair was attempted or retried but no successful repair stage_complete event exists")
            return errors

        last_successful_repair_index = successful_repairs[-1][0]
        later_validation = any(
            str(event.get("stage", "")) == "validation"
            and str(event.get("event", "")) == "stage_complete"
            and str(event.get("status", "")).casefold() in {"success", "passed"}
            and idx > last_successful_repair_index
            for idx, event in enumerate(events)
        )
        if not later_validation:
            errors.append("repair path has no successful validation stage_complete event after the last repair")
        if failed_checks is not None and int(failed_checks or 0) > 0:
            errors.append(f"final validation report still contains failed_checks={failed_checks}")
        if report_status and report_status not in {"passed", "success"}:
            errors.append(f"final validation report status is not passed: {report_status}")
        return errors

    @classmethod
    def validate_completed_run(cls, state) -> dict:
        events = getattr(state, "observability_events", []) or []
        terminal_events = []
        for event_index, event in enumerate(events):
            stage = str(event.get("stage"))
            status = str(event.get("status", "")).lower()
            kind = str(event.get("event", ""))
            is_terminal = kind in {"stage_complete", "approval_decided", "quality_gate", "stage_skipped"}
            accepted_status = status in {"success", "passed"}
            accepted_partial = (
                stage == "visualization" and status == "partial" and is_terminal
            ) or (
                stage == "kpi_execution" and status == "partial" and is_terminal
                and bool(getattr(state, "kpi_execution_results", []))
            ) or (
                stage == "kpi" and status == "partial" and is_terminal
                and bool((getattr(state, "kpi_discovery_diagnostics", {}) or {}).get("fallback_used"))
            )
            accepted_optional = stage == "text_intelligence" and status in {"partial", "skipped", "failed"} and kind in {"stage_complete", "stage_failed"}
            accepted_conditional_repair_skip = (
                stage == "repair" and status == "skipped" and kind == "stage_skipped"
                and cls._repair_skip_is_justified(state, event, list(events[:event_index]))
            )
            if (is_terminal and (accepted_status or accepted_partial)) or accepted_optional or accepted_conditional_repair_skip:
                terminal_events.append(event)

        successful = {str(e.get("stage")) for e in terminal_events}
        missing_stages = [stage for stage in cls.REQUIRED_STAGES if stage not in successful]
        observed_order = []
        seen_order = set()
        for event in terminal_events:
            stage = str(event.get("stage"))
            if stage in cls.REQUIRED_STAGES and stage not in seen_order:
                observed_order.append(stage)
                seen_order.add(stage)
        positions = {stage: index for index, stage in enumerate(cls.REQUIRED_STAGES)}
        observed_positions = [positions[stage] for stage in observed_order]
        order_errors = []
        if observed_positions != sorted(observed_positions):
            order_errors.append(f"Observed terminal stage order is not monotonic: {observed_order}")

        handoff_errors = list(order_errors)
        handoff_errors.extend(cls._repair_branch_errors(state, list(events)))
        for stage in cls.REQUIRED_STAGES:
            if stage == "kpi_approval":
                continue
            try:
                StageHandoffValidator.validate(state, stage)
            except StageHandoffError as exc:
                handoff_errors.append(str(exc))

        selected = {str(name).lower() for name in (getattr(state, "kpi_selected_portfolio", []) or [])}
        results = {str(r.kpi_name).lower(): r for r in (getattr(state, "kpi_execution_results", []) or [])}
        missing_kpis = sorted(selected - set(results))
        failed_kpis = sorted(name for name in selected if name in results and getattr(results[name].status, "value", results[name].status) != "success")

        if handoff_errors or missing_stages or missing_kpis or failed_kpis:
            raise StageHandoffError(
                "Completed-run integrity check failed: "
                f"missing_stages={missing_stages}; handoff_errors={handoff_errors}; "
                f"missing_kpis={missing_kpis}; failed_kpis={failed_kpis}"
            )
        return {
            "status": "passed", "stages_checked": len(cls.REQUIRED_STAGES),
            "missing_stages": [], "missing_kpis": [], "failed_kpis": [],
            "handoff_errors": [], "stage_order": observed_order,
            "repair_branch": cls.repair_branch_diagnostics(state, events),
            "release_version": RELEASE_VERSION,
            "data_handoff_path": [
                {
                    "stage": stage,
                    "snapshot": next((e.get("snapshot", {}) for e in terminal_events if str(e.get("stage")) == stage), {}),
                }
                for stage in cls.REQUIRED_STAGES if stage in successful
            ],
        }
