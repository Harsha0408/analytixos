# AnalytixOS per-run cost accounting (additive sidecar)

## Safety / scope

This feature is deliberately shipped as an **opt-in sidecar**. It adds new files only; it does not modify the existing workflow, `PlatformFactoryState`, KPI compiler/executor, agents, Snowflake gateway, Streamlit UI, or run-trace behavior. When installed, the helpers do not change SQL, bindings, allowlists, result objects, or exceptions.

The sidecar provides:

- A durable append-only JSONL usage ledger (`outputs/observability/cost_ledger.jsonl` by default).
- A transparent `CostTrackingGateway` decorator that records query IDs, stage labels, operation category, status, row count, and duration without recording SQL, bind values, prompts, results, or credentials.
- A report command to view tracked usage and clearly labeled rough compute estimates.
- A reconciliation command that joins recorded query IDs to Snowflake `ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY` and `ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY`.
- Per-run summaries at `outputs/runs/<run_id>/cost.json` and authoritative usage reconciliations at `outputs/runs/<run_id>/cost_reconciliation.json`.

**Important integration boundary:** this archive intentionally does not change any existing core file. Therefore, the feature is not automatically observing all current application queries until `CostTrackingGateway` is passed at the gateway injection boundary. Existing services that instantiate `SnowflakeExecutionGateway` internally and do not accept an injected gateway will not be recorded by this opt-in decorator yet. Do not represent an empty ledger as a zero-cost run.

## Quick start

### 1. Optional gateway wrapper

At an existing dependency-injection point where a gateway is already passed into a service, wrap it without changing the service or gateway internals:

```python
from app.services.observability.cost_accounting import (
    CostLedger,
    CostTrackingGateway,
    cost_run_context,
    cost_stage_context,
)
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

ledger = CostLedger()
base_gateway = SnowflakeExecutionGateway(connection)
tracked_gateway = CostTrackingGateway(base_gateway, ledger=ledger)

with cost_run_context(run_id, ledger=ledger):
    with cost_stage_context("kpi_execution"):
        # Pass tracked_gateway via the service's existing `gateway=` parameter.
        result = existing_service.execute(...)
```

The decorator delegates calls to the existing gateway. The context manager and stage context only add attribution metadata. Keep a single run-bound context per task/thread, and do not share a mutable Snowflake session between concurrent runs. In the current repository there are multiple gateway construction sites, so full coverage should be enabled only through an intentional central injection update in a later, separately reviewed change.

### 2. Inspect the ledger

```bash
python scripts/cost_report.py --run-id <run_id>
python scripts/cost_report.py --run-id <run_id> --json
```

Optional rough compute estimate inputs:

```bash
export ANALYTIXOS_EST_WAREHOUSE_CREDITS_PER_HOUR=<actual warehouse credits/hour>
export SNOWFLAKE_CREDIT_PRICE_USD=<your contracted USD per credit>
python scripts/cost_report.py --run-id <run_id>
```

The estimate is based on summed client-observed query wall time multiplied by a configured warehouse credit rate. It is **not billed usage** and excludes starts/idle time, parallelism effects, Cortex, storage, transfer and application hosting. Do not use it as a customer invoice.

### 3. Reconcile measured query IDs with Snowflake

Set the normal AnalytixOS Snowflake connection environment variables, including the appropriate role and account-specific usage-view privileges. Then run after usage views have had time to update:

```bash
export SNOWFLAKE_CREDIT_PRICE_USD=<your contracted USD per credit>
python scripts/reconcile_run_cost.py --run-id <run_id>
```

The report intentionally leaves total credits/cost unresolved when some tracked query IDs are missing, when a query event has no captured query ID, or when Snowflake returns NULL for per-query compute attribution (for example, on Adaptive Warehouses). Possible statuses include `reconciled`, `pending_usage_data`, `partial_or_unavailable_attribution`, and `no_tracked_query_ids`. Snowflake account usage data is delayed; a missing record or NULL credit field is not treated as free. The reconciler does not set session `QUERY_TAG`, change a session parameter, replay customer SQL, or modify warehouse state.

### 4. Token metadata

When a caller already has structured token details, it can explicitly record them without passing prompts:

```python
from app.services.observability.cost_accounting import record_cortex_usage

record_cortex_usage(
    run_id=run_id,
    query_id=query_id,
    model=model_name,
    prompt_tokens=prompt_tokens,
    completion_tokens=completion_tokens,
    total_tokens=total_tokens,
)
```

Measured Cortex credits from Snowflake usage history take precedence for cost reconciliation. Token metadata is explanatory telemetry; token counts alone are not converted to a billable price by this module.

## Cost components and accounting rules

- `QUERY_ATTRIBUTION_HISTORY` supplies per-query warehouse compute and query acceleration credits; warehouse idle usage is not part of query attribution.
- `CORTEX_AI_FUNCTIONS_USAGE_HISTORY` supplies function/model credit usage by query ID; it is added to warehouse query compute rather than replacing it.
- The currency conversion requires `SNOWFLAKE_CREDIT_PRICE_USD` or an explicit `--credit-price-usd` based on the account's actual contract. The code does not hardcode a generic list price.
- The report does not assign shared storage, data transfer, warehouse idle time, application hosting or unallocated cloud services to an individual run. Those require a separate explicit allocation policy.
- Failed queries may be missing query IDs depending on which layer raised the exception; they are still counted as failed observations where the observer saw them.
- No SQL text, prompts, bind values, result values, secret values, or source rows are written to the cost ledger.

## Operational guidance

1. Start with one controlled test run and verify query IDs are captured.
2. Reconcile only after usage views have populated; rerun reconciliation later if status is pending.
3. Compare account-level metering against aggregated per-query costs; the two differ because per-query attribution excludes idle and certain shared charges.
4. Keep usage-ledger access restricted because query IDs, run IDs and timing can still be operationally sensitive.
5. Do not expose customer-facing costs until the deployment has broad gateway coverage, reconciliation completeness, currency-rate governance and a policy for shared overhead.

## Snowflake references

- Query attribution: https://docs.snowflake.com/en/sql-reference/account-usage/query_attribution_history
- Cortex AI function usage: https://docs.snowflake.com/en/sql-reference/account-usage/cortex_ai_functions_usage_history
- Cost attribution guidance: https://docs.snowflake.com/en/user-guide/cost-attributing
