# AnalytixOS run/session cost reconciliation add-on

This bundle adds retroactive cost reconciliation for existing run traces, plus session aggregation. It is additive: it does not alter existing agents, KPI generation, NLP/Cortex processing, data modelling, or the workflow graph.

## What was found in the supplied run

Run ID: `33011a995b0e4ce2b5c248c48cdbb2bf`  
Project: `pilot_7e92693129c3`  
Status: `completed`  
Observed period: `2026-10-12T22:12:18Z` through `2026-10-12T22:21:14Z`

The supplied `events.jsonl` contains six distinct Snowflake query IDs. Two have Cortex usage values supplied from the user's Snowflake result:

- `AI_CLASSIFY`: `0.006855840` credits
- `SENTIMENT`: `0.000020610` credits
- Measured Cortex subtotal: **`0.006876450` credits**

Warehouse query attribution returned no rows when checked. Therefore warehouse credits and final currency total remain unknown, not zero. The event traces do not prove that all SQL/Cortex query IDs for the run were captured, so the generated cost record is deliberately marked partial.

## 1. Add scripts without modifying core files

Copy these three files into the project:

- `scripts/build_run_cost.py`
- `scripts/reconcile_artifact_run_cost.py`
- `scripts/aggregate_session_cost.py`

The ZIP also includes `examples/observed_usage.json` showing the two currently measured Cortex rows and `output/cost.json`, a cost record built from the user's uploaded logs.

## 2. Build JSON from local run artifacts without connecting to Snowflake

From the project root:

```bash
python scripts/build_run_cost.py \
  --run-dir outputs/runs/33011a995b0e4ce2b5c248c48cdbb2bf \
  --usage-json examples/observed_usage.json
```

This creates `outputs/runs/<run_id>/cost.json`. It is an initial partial record; it won't invent missing warehouse costs.

## 3. Reconcile with Snowflake directly

Uses the same existing config/connection factory as AnalytixOS. The Snowflake role needs access to `INFORMATION_SCHEMA.QUERY_HISTORY`, `SNOWFLAKE.ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY`, and `SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY`.

For the supplied run, the query history previously showed service user `AUTO_ANALYTICS_SVC` and warehouse `AUTO_ANALYTICS_WH`:

```bash
export SNOWFLAKE_CREDIT_PRICE_USD='<your negotiated USD per credit>'
python scripts/reconcile_artifact_run_cost.py \
  --run-id 33011a995b0e4ce2b5c248c48cdbb2bf \
  --user AUTO_ANALYTICS_SVC \
  --warehouse AUTO_ANALYTICS_WH \
  --session-id '<your-session-id>' \
  --include-window-candidates
```

This discovers query-history records by run time, service user, and warehouse. `--include-window-candidates` includes those candidate queries in the report. **Use it only when those filters isolate this run.** If concurrent jobs share the same service user/warehouse, candidates may include unrelated queries; exact future attribution should use run tags or a dedicated connection/user/warehouse. The script does not set tags or alter Snowflake state.

Snowflake `ACCOUNT_USAGE` can lag. Re-run the command later to update `cost.json`; absent rows remain pending/unavailable and are not treated as free. The full currency total remains unresolved when query coverage, warehouse attribution, Cortex usage coverage, or applicable rates are incomplete.

## 4. Aggregate full session cost

Every run belonging to a customer session must have the same `session_id` in its `cost.json`. This can include initial product creation and separately tracked Ask Your Data requests.

```bash
python scripts/aggregate_session_cost.py \
  --runs-dir outputs/runs \
  --session-id '<your-session-id>'
```

It writes `outputs/runs/session_<session-id>_cost.json`. Requests with no run/query traces or no shared session ID cannot be reliably included retroactively. For future automatic coverage, session IDs must be assigned at the application/session boundary and propagated to each run/request; the core workflow is intentionally not changed by this bundle.

## Data safety

The scripts persist query IDs, timestamps, operation metadata, credit values, warehouse name/status and source file paths. They do not persist SQL text, prompts, bound values, result rows or credentials. The Snowflake reconciler reads usage metadata and writes JSON artifacts only.
