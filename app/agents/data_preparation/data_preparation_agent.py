from __future__ import annotations

import os
import hashlib
import time
from pathlib import Path

import pandas as pd

from app.agents.base.base_agent import BaseAgent
from app.artifacts.data_preparation import CleaningAction, CleaningRecommendation, DataPreparationReport
from app.artifacts.source_profile import SourceProfile, TableProfile, ColumnProfile
from app.services.analytics.data_preparation import DataPreparationService
from app.services.analytics.relationship_detector import RelationshipDetector
from app.services.analytics.data_quality import DataQualityService
from app.services.analytics.duplicate_detection import NearDuplicateDetector
from app.services.analytics.source_audit import SourceAuditService
from app.services.analytics.snowflake_data_quality import SnowflakeDataQualityService
from app.services.schema_drift_detector import SchemaDriftDetector
from app.services.schema_baseline_store import SchemaBaselineStore
from app.services.snowflake_quarantine_writer import SnowflakeQuarantineWriter
from app.services.snowflake_cleaned_writer import SnowflakeCleanedWriter
from app.state.platform_state import PlatformFactoryState, WorkflowStage


class DataPreparationAgent(BaseAgent):
    """Prepare and quality-check uploaded datasets before analytics reasoning.

    Pipeline:
        source files -> loss-minimizing preparation -> semantic column mapping
        -> CLEANED Snowflake tables -> local profile -> Snowflake DMFs
        -> relationship evidence.
    """

    def __init__(self, file_paths, connection, database: str, cleaned_schema: str = "CLEANED", gateway=None):
        self.file_paths = list(file_paths) if isinstance(file_paths, (list, tuple)) else [file_paths]
        self.connection = connection
        self.database = database
        self.cleaned_schema = cleaned_schema
        self.gateway = gateway
        from app.services.bronze_ingestion import BronzeIngestionService
        self.ingestion_service = BronzeIngestionService()
        self.preparer = DataPreparationService()
        self.dq = DataQualityService()
        self.near_duplicate_detector = NearDuplicateDetector()
        self.source_auditor = SourceAuditService()
        self.relationship_detector = RelationshipDetector()
        self.writer = SnowflakeCleanedWriter(connection, gateway=gateway)
        self.dmf = SnowflakeDataQualityService(connection, gateway=gateway)
        self.quarantine = SnowflakeQuarantineWriter(connection)
        self.schema_baseline = SchemaBaselineStore()

    @property
    def name(self) -> str:
        return "data_preparation_agent"

    @staticmethod
    def _dataset_token(value) -> str:
        """Compare dataset/table identities without relying on source filenames."""
        import re
        text = str(value or "").strip().strip('"`[]')
        text = text.replace("\\", "/").rsplit("/", 1)[-1]
        # Fully-qualified physical object names use the final identifier; ordinary
        # uploaded names keep their basename until file extensions are removed.
        if text.count(".") >= 2 or ('"."' in str(value)):
            text = text.rsplit(".", 1)[-1].strip().strip('"`[]')
        text = re.sub(r"\.(csv|parquet|json|ndjson|xlsx?|tsv)$", "", text, flags=re.IGNORECASE)
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    @staticmethod
    def _table_leaf(value) -> str:
        text = str(value or "").strip().rstrip(";")
        leaf = text.rsplit(".", 1)[-1].strip()
        if len(leaf) >= 2 and leaf[0] == '"' and leaf[-1] == '"':
            leaf = leaf[1:-1].replace('""', '"')
        return leaf.casefold()

    @staticmethod
    def _profile(name: str, frame: pd.DataFrame) -> TableProfile:
        columns = []
        for column in frame.columns:
            s = frame[column]
            non_null = s.dropna()
            numeric = pd.api.types.is_numeric_dtype(s)
            dt = pd.api.types.is_datetime64_any_dtype(s)
            avg = None
            if numeric and s.notna().any():
                try:
                    avg = float(s.mean())
                except Exception:
                    avg = None
            try:
                distinct_count = int(s.nunique(dropna=True))
            except (TypeError, ValueError):
                # Nested/object cells may be unhashable; a string representation
                # is sufficient for profile-level cardinality, not for identity.
                distinct_count = int(non_null.map(lambda value: repr(value)).nunique(dropna=True))
            min_value = max_value = None
            if len(non_null) and (numeric or dt):
                try:
                    min_value = str(non_null.min())
                    max_value = str(non_null.max())
                except (TypeError, ValueError):
                    # Preserve profiling for mixed/invalid values; do not discard
                    # the whole dataset because a descriptive statistic is unavailable.
                    min_value = max_value = None
            columns.append(
                ColumnProfile(
                    name=str(column),
                    data_type=str(s.dtype),
                    nullable=bool(s.isna().any()),
                    null_count=int(s.isna().sum()),
                    distinct_count=distinct_count,
                    min_value=min_value,
                    max_value=max_value,
                    avg_value=avg,
                    sample_values=[str(v) for v in non_null.head(5).tolist()],
                )
            )
        return TableProfile(name=name, row_count=len(frame), columns=columns)

    @staticmethod
    def _frame_fingerprint(frame: pd.DataFrame) -> str:
        """Stable content fingerprint for data lineage; never stores row values."""
        schema = "|".join(f"{c}:{frame[c].dtype}" for c in frame.columns)
        try:
            row_hashes = pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy().tobytes()
        except Exception:
            row_hashes = frame.astype("string").fillna("<NULL>").to_csv(index=False).encode("utf-8")
        digest = hashlib.sha256()
        digest.update(schema.encode("utf-8"))
        digest.update(b"\0")
        digest.update(row_hashes)
        return digest.hexdigest()

    @staticmethod
    def _infer_key(frame: pd.DataFrame) -> list[str]:
        """Infer only complete, evidence-supported row keys.

        A field that is unique *among non-null values* is not necessarily a key:
        nullable measures such as percentage changes can be unique while still
        failing key completeness. Prefer explicit identifier signals, then a
        varying temporal field, then a complete high-cardinality categorical
        field. For multi-row-per-entity time series, infer a composite key only
        when it is complete, exactly unique, and supported by identifier/time
        roles. Numeric measures are not promoted to keys merely because their
        observed values happen to be unique.
        """
        import itertools
        import re

        if frame is None or frame.empty or not len(frame.columns):
            return []

        def name_tokens(name: str) -> set[str]:
            return set(re.findall(r"[a-z0-9]+", str(name).strip().lower()))

        def identifier_signal(name: str) -> bool:
            normalized = str(name).strip().lower()
            tokens = name_tokens(normalized)
            return bool(
                tokens.intersection({"id", "uuid", "guid", "identifier", "key", "code"})
                or normalized.endswith(("_id", "_uuid", "_guid", "_identifier", "_key", "_code"))
            )

        def temporal_signal(name: str, series: pd.Series) -> bool:
            if pd.api.types.is_datetime64_any_dtype(series):
                return True
            tokens = name_tokens(name)
            named_temporal = bool(tokens.intersection({"date", "time", "timestamp", "datetime", "period"}))
            if not named_temporal and not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
                return False
            values = series.dropna()
            if values.empty:
                return False
            try:
                parsed = pd.to_datetime(values, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                parsed = pd.to_datetime(values, errors="coerce")
            return float(parsed.notna().mean()) >= 0.95 and parsed.nunique(dropna=True) > 1

        def categorical(series: pd.Series) -> bool:
            return (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(series)
            )

        def complete_and_unique(columns: list[str]) -> bool:
            subset = frame[columns]
            return bool(
                subset.notna().all(axis=None)
                and not subset.duplicated().any()
            )

        roles: dict[str, int] = {}
        for column in frame.columns:
            name = str(column)
            series = frame[column]
            non_null = series.dropna()
            if non_null.empty:
                continue
            is_identifier = identifier_signal(name)
            is_temporal = temporal_signal(name, series)
            if is_identifier:
                roles[name] = 4
            elif is_temporal:
                roles[name] = 3
            elif categorical(series) and non_null.nunique(dropna=True) >= 2:
                roles[name] = 2
            # Other numeric columns are measures by default. A name carrying an
            # identifier signal is the only exception for numeric identifiers.

        single_candidates = []
        for column, role in roles.items():
            series = frame[column]
            if not series.notna().all() or series.nunique(dropna=True) != len(frame):
                continue
            # A categorical label may be a key; a numeric measure may not.
            if role < 4 and pd.api.types.is_numeric_dtype(series):
                continue
            single_candidates.append((role, column))

        if single_candidates:
            best_role = max(role for role, _ in single_candidates)
            best = [column for role, column in single_candidates if role == best_role]
            # Do not arbitrarily select between multiple equally plausible keys.
            return [best[0]] if len(best) == 1 else []

        # Composite keys are considered only from semantically plausible fields,
        # never from arbitrary combinations of numeric measures. The bounded
        # candidate set keeps profiling cost predictable for wide data.
        max_key_candidates = max(2, int(os.getenv("DATA_PREP_MAX_KEY_CANDIDATES", "12")))
        candidate_columns = sorted(
            roles,
            key=lambda column: (
                roles[column],
                float(frame[column].nunique(dropna=True) / max(1, len(frame))),
            ),
            reverse=True,
        )[:max_key_candidates]
        pairs = []
        for left, right in itertools.combinations(candidate_columns, 2):
            left_role, right_role = roles[left], roles[right]
            if not (
                (left_role >= 3 and right_role >= 2)
                or (right_role >= 3 and left_role >= 2)
                or (left_role == 4 and right_role == 4)
            ):
                continue
            columns = [left, right]
            if not complete_and_unique(columns):
                continue
            score = left_role + right_role
            pairs.append((score, columns))
        if not pairs:
            return []
        highest = max(score for score, _ in pairs)
        best_pairs = [columns for score, columns in pairs if score == highest]
        return best_pairs[0] if len(best_pairs) == 1 else []

    @staticmethod
    def _invalid_rows(frame: pd.DataFrame, recommendations: list[CleaningRecommendation]) -> pd.DataFrame:
        masks = []
        for rec in recommendations:
            if rec.action != CleaningAction.FLAG_INVALID_VALUES or rec.column == "__ROW__" or rec.column not in frame.columns:
                continue
            series = frame[rec.column]
            text = series.dropna().astype(str).str.strip()
            if "numeric" in rec.rationale.lower():
                parsed = pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce")
            elif "date/time" in rec.rationale.lower() or "datetime" in rec.rationale.lower():
                parsed = pd.to_datetime(text, errors="coerce", format="mixed")
            else:
                continue
            bad_index = parsed[parsed.isna()].index
            if len(bad_index):
                part = frame.loc[bad_index].copy()
                part["_INVALID_COLUMN"] = rec.column
                part["_INVALID_REASON"] = rec.rationale
                masks.append(part)
        if not masks:
            return pd.DataFrame()
        return pd.concat(masks, axis=0).drop_duplicates().reset_index(drop=True)

    def run(self, state: PlatformFactoryState) -> PlatformFactoryState:
        scope = state.require_data_scope()
        phase_timings_ms: dict[str, float] = {}
        phase_clock = time.perf_counter()

        def record_phase(name: str) -> None:
            nonlocal phase_clock
            now = time.perf_counter()
            phase_timings_ms[name] = round((now - phase_clock) * 1000, 3)
            phase_clock = now

        prior_profile = state.source_profile
        raw_frames: dict[str, pd.DataFrame] = {}
        prepared_frames: dict[str, pd.DataFrame] = {}
        recommendations: list[CleaningRecommendation] = []
        rows_before = 0

        bronze_map = getattr(state, "bronze_table_map", {}) or {}
        dataset_failures: dict[str, str] = {}
        diagnostic_degradation = False
        if bronze_map and self.connection is not None:
            # Read each registered Bronze dataset independently. Never fall back to
            # the original upload on a read error because that would break lineage.
            bronze_schema = os.getenv("INGESTION_BRONZE_SCHEMA", "BRONZE")
            for logical_name, physical_name in list(bronze_map.items()):
                try:
                    if not physical_name:
                        raise RuntimeError(f"Bronze table mapping for {logical_name!r} is empty")
                    quote = lambda value: '"' + str(value).replace('"', '""') + '"'
                    sql = f'SELECT * FROM {quote(self.database)}.{quote(bronze_schema)}.{quote(physical_name)}'
                    from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
                    gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
                    result = gateway.execute(
                        sql, database=self.database, schema=bronze_schema,
                        allowed_tables={f"{self.database}.{bronze_schema}.{physical_name}", str(physical_name)},
                        allowed_statement_types={"SELECT"},
                    )
                    frame = pd.DataFrame(result.rows, columns=result.columns)
                    frame = frame.drop(columns=[c for c in frame.columns if str(c).upper() in {"_BATCH_ID", "_INGESTED_AT", "ROW_HASH"}], errors="ignore")
                    raw_frames[str(logical_name)] = frame
                    rows_before += len(frame)
                except Exception as exc:
                    dataset_failures[str(logical_name)] = f"Bronze read failed: {type(exc).__name__}: {exc}"
                    state.dataset_outcomes.setdefault(str(logical_name).lower(), {}).update({
                        "status": "failed", "phase": "preparation_read", "error": dataset_failures[str(logical_name)]
                    })
                    failed_token = self._dataset_token(logical_name)
                    state.bronze_table_map = {
                        key: value for key, value in state.bronze_table_map.items()
                        if self._dataset_token(key) != failed_token
                    }
                    logger.exception("dataset_bronze_read_failed", extra={"dataset": str(logical_name)})
        else:
            # Local-file fallback is deliberately limited to tests and standalone preparation.
            for path_value in self.file_paths:
                path = Path(path_value)
                try:
                    raw = self.ingestion_service.read_file(path)
                    raw_frames[path.stem] = raw
                    rows_before += len(raw)
                except Exception as exc:
                    dataset_failures[path.stem] = f"Source read failed: {type(exc).__name__}: {exc}"
                    state.dataset_outcomes.setdefault(path.stem.lower(), {}).update({
                        "status": "failed", "phase": "preparation_read", "error": dataset_failures[path.stem]
                    })
                    logger.exception("dataset_source_read_failed", extra={"dataset": path.stem})
        if not raw_frames:
            details = "; ".join(f"{name}: {error}" for name, error in dataset_failures.items())
            raise RuntimeError("No datasets could be read for normalization. " + (details or "No source datasets were available."))

        record_phase("source_read_ms")
        state.raw_source_profile = SourceProfile(
            source_type="multi_file" if len(raw_frames) > 1 else "file",
            tables=[self._profile(name, frame) for name, frame in raw_frames.items()],
            relationship_candidates=[],
        )
        # Capture independent source-level controls before cleaning/modeling. They
        # are later used to reconcile mart/KPI values and diagnose join fan-out.
        source_audit_summary = {}
        # Source audit is diagnostic and runs independently per dataset. A nested
        # value or unsupported pandas operation in one frame must not erase audit
        # evidence (or processing results) for unrelated files in this batch.
        for source_name, source_frame in raw_frames.items():
            try:
                source_audit_summary.update(self.source_auditor.audit_sources({source_name: source_frame}))
            except Exception as exc:
                source_audit_summary[source_name] = {
                    "status": "unavailable", "error_type": type(exc).__name__, "error": str(exc),
                    "rows": int(len(source_frame)), "columns": int(len(source_frame.columns)),
                }
                diagnostic_degradation = True
                state.dataset_outcomes.setdefault(source_name.lower(), {}).update({
                    "source_audit": "unavailable",
                    "source_audit_error": f"{type(exc).__name__}: {exc}",
                })
                logger.exception("source_audit_unavailable", extra={"dataset": source_name})

        # Compare against the latest project baseline when available; this is a
        # current-shape checkpoint, not schema versioning. A resumed run can also
        # contribute its in-memory prior profile.
        previous_baseline = self.schema_baseline.load(scope.project_id)
        if previous_baseline:
            drift_report = self.schema_baseline.compare(previous_baseline, state.raw_source_profile)
        elif prior_profile is not None:
            previous = {t.name.lower(): {c.name: c.data_type for c in t.columns} for t in prior_profile.tables}
            current = {t.name.lower(): {c.name: c.data_type for c in t.columns} for t in state.raw_source_profile.tables}
            table_reports = {}
            for table_name in sorted(set(previous) | set(current)):
                prev_cols = previous.get(table_name, {})
                curr_cols = current.get(table_name, {})
                added = sorted(set(curr_cols) - set(prev_cols))
                removed = sorted(set(prev_cols) - set(curr_cols))
                changed = sorted(c for c in set(curr_cols) & set(prev_cols) if str(curr_cols[c]).lower() != str(prev_cols[c]).lower())
                table_reports[table_name] = {"changed": bool(added or removed or changed), "added_columns": added, "removed_columns": removed, "changed_types": changed}
            drift_report = {"changed": any(v["changed"] for v in table_reports.values()), "baseline": "previous_source_profile", "tables": table_reports}
        else:
            drift_report = {"changed": False, "baseline": "none", "tables": {}}
        state.schema_drift_report = drift_report
        record_phase("source_profile_audit_and_schema_drift_ms")

        # Establish a Snowflake-native quality baseline on the raw Bronze
        # objects before any transformation. This gives the workflow evidence
        # of what cleaning actually changed.
        raw_tables = {}
        raw_schema = os.getenv("INGESTION_BRONZE_SCHEMA", "BRONZE")
        for source_name, physical in state.bronze_table_map.items():
            raw_tables[source_name.lower()] = f'"{self.database}"."{raw_schema}"."{physical}"'
        state.raw_dmf_quality_results = self.dmf.assess_tables(
            raw_tables,
            source_profile=state.raw_source_profile,
        ) if raw_tables else []
        record_phase("raw_bronze_quality_scan_ms")

        # Prepare each source, then apply only evidence-supported, low-risk fixes.
        quarantine_frames: dict[str, pd.DataFrame] = {}
        review_required: list[CleaningRecommendation] = []
        exact_duplicate_candidate_counts: dict[str, int] = {}
        for name, raw in list(raw_frames.items()):
            dataset_started = time.perf_counter()
            try:
                prepared, recs = self.preparer.prepare(name, raw)
                # Capture exact duplicates before configured remediation so reports
                # describe what was found rather than only what remains.
                exact_duplicate_candidate_counts[name] = int(prepared.duplicated().sum())
                protected_keys = self._infer_key(prepared)
                quarantine = self._invalid_rows(prepared, recs)
                if not quarantine.empty:
                    quarantine_frames[name] = quarantine
                overrides = {k: v for k, v in state.cleaning_overrides.items() if k.lower().startswith(f"{name.lower()}.")}
                cleaned, applied, review = self.preparer.apply_quality_fixes(
                    name, prepared, overrides=overrides, protected_columns=protected_keys
                )
                prepared_frames[name] = cleaned
                recommendations.extend(recs)
                recommendations.extend(applied)
                review_required.extend(review)
                state.dataset_outcomes.setdefault(name.lower(), {}).update({
                    "status": "success", "phase": "preparation", "rows_before": int(len(raw)),
                    "rows_after_cleaning": int(len(cleaned)), "key_candidates": protected_keys,
                    "preparation_duration_ms": round((time.perf_counter() - dataset_started) * 1000, 3),
                })
            except Exception as exc:
                dataset_failures[name] = f"Preparation failed: {type(exc).__name__}: {exc}"
                state.dataset_outcomes.setdefault(name.lower(), {}).update({
                    "status": "failed", "phase": "preparation", "error": dataset_failures[name],
                    "preparation_duration_ms": round((time.perf_counter() - dataset_started) * 1000, 3),
                })
                raw_frames.pop(name, None)
                logger.exception("dataset_preparation_failed", extra={"dataset": name})

        record_phase("local_preparation_and_key_inference_ms")
        if not prepared_frames:
            details = "; ".join(f"{name}: {error}" for name, error in dataset_failures.items())
            raise RuntimeError("No datasets survived preparation. " + (details or "No dataset was successfully prepared."))
        # Remove preparation-failed datasets from subsequent raw-profile/DMF handoffs.
        successful_preparation_names = {name.casefold() for name in prepared_frames}
        successful_preparation_tokens = {self._dataset_token(name) for name in prepared_frames}
        state.raw_source_profile.tables = [
            t for t in state.raw_source_profile.tables
            if self._dataset_token(t.name) in successful_preparation_tokens
        ]
        failed_dataset_tokens = {self._dataset_token(name) for name in dataset_failures}
        failed_bronze_tokens = {
            self._table_leaf(physical) for logical, physical in state.bronze_table_map.items()
            if self._dataset_token(logical) in failed_dataset_tokens
        }
        state.raw_dmf_quality_results = [
            item for item in state.raw_dmf_quality_results
            if self._table_leaf(item.get("object", "")) not in failed_bronze_tokens
        ]

        # Then use cross-file evidence to canonicalize semantically equivalent
        # column names. This never merges tables; it only creates a logical field
        # representation that modeling/relationship detection can reason over.
        try:
            mapping_candidates = self.preparer.mapping_candidates(prepared_frames)
            canonical_frames, canonical_map = self.preparer.canonicalize_cross_file_columns(
                prepared_frames, mapping_candidates
            )
        except Exception as exc:
            # Cross-file alias discovery is an optimization, not a prerequisite for
            # safely retaining each independent source. Fall back to per-file schemas.
            mapping_candidates, canonical_map = [], {}
            canonical_frames = {name: frame.copy() for name, frame in prepared_frames.items()}
            diagnostic_degradation = True
            state.stage_results.append({
                "stage": WorkflowStage.NORMALIZATION.value, "status": "partial",
                "diagnostic": "cross_file_mapping_fallback", "error_type": type(exc).__name__,
                "error": str(exc), "fallback": "preserve_independent_dataset_schemas",
            })
            logger.exception("cross_file_mapping_failed_using_independent_schemas")
        for table_name, mappings in canonical_map.items():
            for original, canonical in mappings.items():
                if original != canonical:
                    recommendations.append(
                        CleaningRecommendation(
                            table=table_name,
                            column=original,
                            action=CleaningAction.NORMALIZE_COLUMN_NAME,
                            confidence=next(
                                (
                                    c.confidence
                                    for c in mapping_candidates
                                    if (c.left_table == table_name and c.left_column == original and c.right_column == canonical)
                                    or (c.right_table == table_name and c.right_column == original and c.left_column == canonical)
                                ),
                                0.82,
                            ),
                            rationale="Canonicalized an evidence-supported cross-file semantic alias; the physical source table remains separate.",
                            applied=True,
                            canonical_column=canonical,
                        )
                    )

        # Persist unsafe-to-clean records separately. Raw and cleaned datasets are never
        # overwritten by quarantine failures or remediation decisions.
        quarantine_counts: dict[str, int] = {}
        quarantine_failures: set[str] = set()
        for name, frame in quarantine_frames.items():
            try:
                result = self.quarantine.write(
                    frame, database=self.database, schema=os.getenv("INGESTION_QUARANTINE_SCHEMA", "QUARANTINE"),
                    project_id=scope.project_id, source_table=name, reason="invalid_value_detected_before_safe_transformation",
                )
                quarantine_counts[name] = int(result.get("rows_written", 0))
                if result.get("table_name"):
                    state.quarantine_table_map[name.lower()] = result["table_name"]
            except Exception as exc:
                # A failed quarantine write affects only its originating dataset; do
                # not silently continue with its unsafe rows as if quarantine worked.
                quarantine_failures.add(name)
                dataset_failures[name] = f"Quarantine persistence failed: {type(exc).__name__}: {exc}"
                state.dataset_outcomes.setdefault(name.lower(), {}).update({
                    "status": "failed", "phase": "quarantine_persist", "error": dataset_failures[name]
                })
                logger.exception("dataset_quarantine_persist_failed", extra={"dataset": name})
        for failed_name in quarantine_failures:
            prepared_frames.pop(failed_name, None)
            raw_frames.pop(failed_name, None)
            canonical_frames.pop(failed_name, None)
            canonical_map.pop(failed_name, None)
            mapping_candidates = [m for m in mapping_candidates if m.left_table != failed_name and m.right_table != failed_name]
        if not canonical_frames:
            details = "; ".join(f"{name}: {error}" for name, error in dataset_failures.items())
            raise RuntimeError("No datasets remained after quarantine persistence. " + (details or "All datasets were excluded."))
        record_phase("cross_file_mapping_and_quarantine_ms")

        cleaned_map: dict[str, str] = {}
        key_map: dict[str, list[str]] = {}
        profiles: list[TableProfile] = []
        persisted_frames: dict[str, pd.DataFrame] = {}

        for name, frame in list(canonical_frames.items()):
            try:
                physical_name = self.writer.table_name(scope.project_id, name)
                self.writer.write(
                    frame, database=self.database, schema=self.cleaned_schema,
                    project_id=scope.project_id, target_table=name,
                )
                cleaned_map[name.lower()] = physical_name
                profiles.append(self._profile(name, frame))
                key_map[name.lower()] = self._infer_key(frame)
                persisted_frames[name] = frame
                state.dataset_outcomes.setdefault(name.lower(), {}).update({
                    "status": "success", "phase": "cleaned_table_persisted", "cleaned_table": physical_name,
                    "rows_after_cleaning": int(len(frame)), "inferred_key": key_map[name.lower()],
                })
            except Exception as exc:
                dataset_failures[name] = f"Cleaned table write failed: {type(exc).__name__}: {exc}"
                state.dataset_outcomes.setdefault(name.lower(), {}).update({
                    "status": "failed", "phase": "cleaned_table_persist", "error": dataset_failures[name]
                })
                logger.exception("dataset_cleaned_write_failed", extra={"dataset": name})

        record_phase("cleaned_table_write_and_key_inference_ms")
        canonical_frames = persisted_frames
        if not canonical_frames:
            details = "; ".join(f"{name}: {error}" for name, error in dataset_failures.items())
            raise RuntimeError("No datasets could be persisted to CLEANED. " + (details or "All cleaned writes failed."))
        rows_after = sum(len(frame) for frame in canonical_frames.values())
        successful_names = {name.casefold() for name in canonical_frames}
        successful_tokens = {self._dataset_token(name) for name in canonical_frames}
        state.raw_source_profile.tables = [
            t for t in state.raw_source_profile.tables if self._dataset_token(t.name) in successful_tokens
        ]
        state.bronze_table_map = {
            k: v for k, v in state.bronze_table_map.items() if self._dataset_token(k) in successful_tokens
        }
        relationship_discovery_status = "success"
        try:
            relationships = self.relationship_detector.detect(canonical_frames)
        except Exception as exc:
            # Relationship discovery is evidence for joining, not permission to
            # discard otherwise valid independent datasets. Disable cross-file
            # joins for this run and retain the diagnostic for review.
            relationships = []
            diagnostic_degradation = True
            relationship_discovery_status = "unavailable"
            state.stage_results.append({
                "stage": WorkflowStage.NORMALIZATION.value, "status": "partial",
                "diagnostic": "relationship_discovery_unavailable",
                "error_type": type(exc).__name__, "error": str(exc),
                "fallback": "retain_independent_datasets_without_inferred_relationships",
            })
            for dataset_name in canonical_frames:
                state.dataset_outcomes.setdefault(dataset_name.lower(), {}).update({
                    "relationship_discovery": "unavailable",
                    "relationship_discovery_error": f"{type(exc).__name__}: {exc}",
                })
            logger.exception("relationship_discovery_unavailable")
        try:
            relationship_audit_results = self.source_auditor.audit_relationships(canonical_frames, relationships)
        except Exception as exc:
            relationship_audit_results = []
            diagnostic_degradation = True
            state.stage_results.append({
                "stage": WorkflowStage.NORMALIZATION.value, "status": "partial",
                "diagnostic": "relationship_audit_unavailable",
                "error_type": type(exc).__name__, "error": str(exc),
                "fallback": "retain_detected_relationship_candidates_without_audit",
            })
            logger.exception("relationship_audit_unavailable")
        state.cleaned_table_map = cleaned_map
        # Schema baseline persistence is owned by the workflow quality-gate stage.
        # This agent only computes the candidate profile; a failed DMF gate must not
        # advance the accepted baseline.
        state.column_mapping_candidates = mapping_candidates
        state.source_profile = SourceProfile(
            source_type="multi_file" if len(canonical_frames) > 1 else "file",
            tables=profiles,
            relationship_candidates=relationships,
        )
        state.cleaned_data_quality_profile = self._combined_quality(canonical_frames)
        near_duplicate_candidates = {}
        for name, frame in canonical_frames.items():
            try:
                candidates = self.near_duplicate_detector.detect(name, frame)
                if candidates:
                    near_duplicate_candidates[name] = candidates
            except Exception as exc:
                diagnostic_degradation = True
                # Duplicate detection is review-only. Its failure is not a source
                # data failure, but must be visible so the absence of candidates is
                # not mistaken for a passed detection result.
                state.dataset_outcomes.setdefault(name.lower(), {}).update({
                    "near_duplicate_detection": "unavailable",
                    "near_duplicate_detection_error": f"{type(exc).__name__}: {exc}",
                })
                logger.exception("near_duplicate_detection_unavailable", extra={"dataset": name})
        def quality_summary(frame):
            per_column = {}
            for column in frame.columns:
                series = frame[column]
                detail = {
                    "data_type": str(series.dtype),
                    "null_count": int(series.isna().sum()),
                    "null_rate": float(series.isna().mean()) if len(series) else 0.0,
                    "distinct_count": int(series.nunique(dropna=True)),
                }
                if pd.api.types.is_numeric_dtype(series):
                    numeric = pd.to_numeric(series, errors="coerce").dropna()
                    if not numeric.empty:
                        detail.update({
                            "min": float(numeric.min()),
                            "max": float(numeric.max()),
                            "mean": float(numeric.mean()),
                            "median": float(numeric.median()),
                        })
                per_column[str(column)] = detail
            return {
                "row_count": int(len(frame)),
                "column_count": int(len(frame.columns)),
                "null_cells": int(frame.isna().sum().sum()),
                "exact_duplicate_rows": int(frame.duplicated().sum()),
                "columns": per_column,
            }

        quality_deltas = {}
        for table_name, after_frame in canonical_frames.items():
            before_frame = raw_frames.get(table_name, after_frame)
            before_summary = quality_summary(before_frame)
            after_summary = quality_summary(after_frame)
            quality_deltas[table_name] = {
                "before": before_summary,
                "after": after_summary,
                "delta": {
                    "rows": after_summary["row_count"] - before_summary["row_count"],
                    "columns": after_summary["column_count"] - before_summary["column_count"],
                    "null_cells": after_summary["null_cells"] - before_summary["null_cells"],
                    "exact_duplicate_rows": after_summary["exact_duplicate_rows"] - before_summary["exact_duplicate_rows"],
                },
                "note": "Aggregate-only summary; original source rows are not included.",
            }

        state.data_preparation_report = DataPreparationReport(
            tables_processed=len(canonical_frames),
            rows_processed=rows_before,
            rows_after_cleaning=rows_after,
            recommendations=recommendations,
            column_mappings=mapping_candidates,
            canonical_column_map=canonical_map,
            duplicate_row_counts=exact_duplicate_candidate_counts,
            quarantine_row_counts=quarantine_counts,
            review_required=review_required,
            applied_strategies=[r.model_dump(mode="json") for r in recommendations if r.applied],
            near_duplicate_candidates=near_duplicate_candidates,
            source_audit_summary={
                name: value for name, value in source_audit_summary.items()
                if self._dataset_token(name) in successful_tokens
            },
            relationship_audit_results=relationship_audit_results,
            quality_deltas=quality_deltas,
            dataset_outcomes=dict(state.dataset_outcomes),
        )
        state.cleaning_review_required = [r.model_dump(mode="json") for r in review_required]
        state.normalization_plan = [r.model_dump(mode="json") for r in recommendations]
        state.null_handling_plan = [
            r.model_dump(mode="json") for r in state.cleaned_data_quality_profile.recommendations
        ]
        # Profiles are aggregated across source tables, never across a vertical
        # concatenation of unrelated schemas. Structural NULLs created by such a
        # concat are not evidence of missing source data.
        # Preserve the pre-cleaning rollup for source-quality counters. The
        # prepared rollup lives in cleaned_data_quality_profile; overwriting this
        # field with the same prepared values makes the UI/log appear to show no
        # before-vs-after comparison even when the source and output differ.
        state.data_quality_profile = self._combined_quality(raw_frames) if raw_frames else None
        state.cleaning_lineage = [
            {"table": name, "source_dataset": (state.bronze_table_map or {}).get(name),
             "output_dataset": cleaned_map.get(name.lower()),
             "rows_before": len(raw_frames[name]), "rows_after": len(canonical_frames[name]),
             "source_content_fingerprint": self._frame_fingerprint(raw_frames[name]),
             "output_content_fingerprint": self._frame_fingerprint(canonical_frames[name]),
             "cleaning_actions": [r.action.value for r in recommendations if r.table == name and r.applied],
             "review_actions": [r.action.value for r in review_required if r.table == name],
             "quarantine_rows": quarantine_counts.get(name, 0)}
            for name in canonical_frames
        ]

        record_phase("relationship_detection_and_local_quality_profile_ms")
        tables_for_dmf = {
            name.lower(): f'"{self.database}"."{self.cleaned_schema}"."{physical}"'
            for name, physical in cleaned_map.items()
        }
        dmf_results = self.dmf.assess_tables(
            tables_for_dmf,
            source_profile=state.source_profile,
            primary_keys=key_map,
            relationships=relationships,
        )
        state.dmf_quality_results = dmf_results
        record_phase("cleaned_snowflake_quality_scan_ms")
        state.stage_results.append(
            {
                "stage": WorkflowStage.NORMALIZATION.value,
                "status": ("passed" if rows_after and not dataset_failures and not diagnostic_degradation
                           else ("partial" if rows_after else "failed")),
                "tables": len(canonical_frames),
                "datasets_failed": len(dataset_failures),
                "dataset_failures": dict(dataset_failures),
                "relationship_discovery_status": relationship_discovery_status,
                "raw_dmf_checks": len(state.raw_dmf_quality_results),
                "dmf_checks": len(dmf_results),
                "rows_before": rows_before,
                "rows_after": rows_after,
                "column_mappings": len(mapping_candidates),
                "review_required": len(review_required),
                "quarantined_rows": sum(quarantine_counts.values()),
                "phase_timings_ms": dict(phase_timings_ms),
                "dataset_outcomes": dict(state.dataset_outcomes),
            }
        )
        state.current_stage = WorkflowStage.BUSINESS
        return state

    def _combined_quality(self, frames):
        profiles = [self.dq.profile(name, frame) for name, frame in frames.items()]
        from app.artifacts.analytics import DataQualityProfile
        return DataQualityProfile(
            recommendations=[r for p in profiles for r in p.recommendations],
            total_null_cells=sum(p.total_null_cells for p in profiles),
            total_cells=sum(p.total_cells for p in profiles),
            duplicate_rows=sum(p.duplicate_rows for p in profiles),
            null_classification_counts={
                name: sum(int((p.null_classification_counts or {}).get(name, 0)) for p in profiles)
                for name in {key for p in profiles for key in (p.null_classification_counts or {})}
            },
        )
