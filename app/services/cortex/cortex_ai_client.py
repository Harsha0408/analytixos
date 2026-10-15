from __future__ import annotations

import json
import logging
import os
import time

from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.services.cortex.cortex_response_parser import CortexResponseParser
from app.services.observability.metrics import get_metrics_registry

logger = logging.getLogger(__name__)


class CortexAIClient:
    """Small structured wrapper around Snowflake AI_COMPLETE."""

    def __init__(self, connection, model: str, gateway=None):
        self.connection = connection
        self.model = model
        self.gateway = gateway or (SnowflakeExecutionGateway(connection) if connection is not None else None)
        self.last_query_id = None
        self.last_usage = None

    def complete(self, prompt: str, response_format: dict, max_tokens: int = 2048):
        if self.connection is None:
            raise RuntimeError("CortexAIClient requires a Snowflake connection")
        sql = """
            SELECT AI_COMPLETE(
                model => %s,
                prompt => %s,
                model_parameters => PARSE_JSON(%s),
                response_format => PARSE_JSON(%s),
                show_details => TRUE,
                return_error_details => TRUE
            )
        """
        params = json.dumps({"temperature": 0, "max_tokens": max_tokens})
        # Cortex AI_COMPLETE structured output expects an outer format wrapper
        # and the JSON Schema inside its `schema` member. Several generic
        # clients pass a raw JSON Schema, while Cortex-specific reasoners already
        # pass the wrapped form; normalize both contracts here.
        if (
            isinstance(response_format, dict)
            and response_format.get("type") == "json"
            and isinstance(response_format.get("schema"), dict)
        ):
            format_payload = response_format
        else:
            format_payload = {"type": "json", "schema": response_format}
        fmt = json.dumps(format_payload)
        started = time.perf_counter()
        retries = max(0, int(os.getenv("CORTEX_MAX_RETRIES", "2")))
        backoff = max(0.05, float(os.getenv("CORTEX_RETRY_BACKOFF_SECONDS", "0.5")))
        result = None
        attempts_used = 0
        for attempt in range(retries + 1):
            attempts_used = attempt + 1
            try:
                result = self.gateway.execute(
                    sql,
                    params=(self.model, prompt, params, fmt),
                    allowed_statement_types={"SELECT"},
                )
                break
            except Exception as exc:
                message = str(exc).lower()
                transient = any(token in message for token in ("timeout", "timed out", "429", "too many requests", "503", "502", "504", "temporarily", "connection"))
                if not transient or attempt >= retries:
                    elapsed = round((time.perf_counter() - started) * 1000, 3)
                    try:
                        metrics = get_metrics_registry()
                        metrics.observe_component("cortex_call", "error", elapsed)
                        if attempts_used > 1:
                            metrics.observe_component("cortex_retry", "retry", None)
                    except Exception:
                        pass
                    raise
                try:
                    get_metrics_registry().observe_component("cortex_retry", "retry", None)
                except Exception:
                    pass
                sleep_for = backoff * (2 ** attempt)
                logger.warning("cortex_retry", extra={"model": self.model, "attempt": attempt + 1, "sleep_seconds": sleep_for, "error": str(exc)})
                time.sleep(sleep_for)
        if result is None:
            raise RuntimeError("Cortex execution produced no result")
        self.last_query_id = result.query_id
        row = (result.rows[0] if result.rows else None)
        self.last_usage = {"duration_ms": result.duration_ms}
        if not row:
            raise ValueError("AI_COMPLETE returned no row")
        raw = row[0]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if isinstance(raw, str):
            raw = json.loads(raw)
        if isinstance(raw, dict):
            if raw.get("error"):
                raise ValueError(f"AI_COMPLETE failed: {raw['error']}")
            self.last_usage = raw.get("details") or raw.get("usage") or self.last_usage
            if "value" in raw:
                raw = raw["value"]
        if isinstance(raw, str):
            raw = json.loads(raw)
        # With show_details=TRUE Snowflake can return the JSON object under
        # structured_output/raw_message/choices. Normalize only these envelopes;
        # plain application objects such as {"keep": [...]} must remain intact.
        if isinstance(raw, dict) and any(
            key in raw for key in ("structured_output", "raw_message", "choices")
        ):
            raw = CortexResponseParser.parse(raw)
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        if isinstance(self.last_usage, dict):
            self.last_usage = {**self.last_usage, "duration_ms": elapsed, "model": self.model, "attempts": attempts_used}
        else:
            self.last_usage = {"duration_ms": elapsed, "model": self.model, "attempts": attempts_used}
        try:
            metrics = get_metrics_registry()
            metrics.observe_component("cortex_call", "success", elapsed)
            usage = self.last_usage if isinstance(self.last_usage, dict) else {}
            token_aliases = {
                "prompt_tokens": ("prompt_tokens", "input_tokens", "inputTokens"),
                "completion_tokens": ("completion_tokens", "output_tokens", "outputTokens"),
                "total_tokens": ("total_tokens", "totalTokens"),
            }
            normalized_usage = {}
            for metric_name, aliases in token_aliases.items():
                raw_value = next((usage.get(key) for key in aliases if usage.get(key) is not None), None)
                if raw_value is not None:
                    try:
                        normalized_usage[metric_name] = int(float(raw_value))
                        metrics.add_amount(f"cortex_{metric_name}", float(raw_value))
                    except (TypeError, ValueError):
                        pass
            if normalized_usage:
                try:
                    from app.services.observability.cost_accounting import record_cortex_usage
                    from app.services.observability.run_control import current_run_id, current_stage
                    record_cortex_usage(
                        run_id=current_run_id(), query_id=self.last_query_id,
                        stage=current_stage(), model=self.model,
                        prompt_tokens=normalized_usage.get("prompt_tokens"),
                        completion_tokens=normalized_usage.get("completion_tokens"),
                        total_tokens=normalized_usage.get("total_tokens"),
                    )
                except Exception:
                    # Missing token telemetry must never break an AI response.
                    logger.debug("cortex_usage_ledger_write_failed", exc_info=True)
        except Exception:
            pass
        logger.info("cortex_ai_complete", extra={"model": self.model, "duration_ms": elapsed, "query_id": self.last_query_id, "attempts": attempts_used})
        return raw
