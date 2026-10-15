#!/usr/bin/env python3
"""Aggregate per-run cost.json files into a session-level cost summary."""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-dir', type=Path, default=Path('outputs/runs'))
    p.add_argument('--session-id', required=True)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    matches: list[dict[str, Any]] = []
    for path in args.runs_dir.glob('*/cost.json'):
        try:
            d = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        if d.get('session_id') == args.session_id:
            matches.append(d)
    matches.sort(key=lambda d: str(d.get('started_at') or ''))
    if not matches:
        print(f'No cost.json files found for session_id={args.session_id!r} under {args.runs_dir}', file=sys.stderr)
        return 2

    def sum_known(key: str):
        values = [r.get('costs', {}).get(key) for r in matches]
        known = [float(v) for v in values if isinstance(v, (int, float))]
        return round(sum(known), 12) if known else None

    cost_values = [r.get('costs', {}).get('known_cost_usd_partial') for r in matches]
    known_usd = [float(v) for v in cost_values if isinstance(v, (int, float))]
    all_complete = all(r.get('cost_status') == 'complete' and isinstance(r.get('costs', {}).get('total_cost_usd'), (int, float)) for r in matches)
    out = {
        'schema_version': 1,
        'session_id': args.session_id,
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'cost_status': 'complete' if all_complete else 'partial',
        'currency': matches[0].get('currency', 'USD'),
        'run_count': len(matches),
        'run_ids': [r.get('run_id') for r in matches],
        'costs': {
            'warehouse_compute_credits': sum_known('warehouse_compute_credits'),
            'query_acceleration_credits': sum_known('query_acceleration_credits'),
            'cortex_ai_credits_measured': sum_known('cortex_ai_credits_measured'),
            'known_cost_usd_partial': round(sum(known_usd), 8) if known_usd else None,
            'total_cost_usd': round(sum(float(r['costs']['total_cost_usd']) for r in matches), 8) if all_complete else None,
        },
        'runs': [{
            'run_id': r.get('run_id'),
            'started_at': r.get('started_at'),
            'finished_at': r.get('finished_at'),
            'run_status': r.get('run_status'),
            'cost_status': r.get('cost_status'),
            'costs': r.get('costs'),
        } for r in matches],
        'limitations': [
            'Only runs with matching session_id in cost.json are included.',
            'Ask Your Data requests are included only when they have separately reconciled cost.json records assigned to the same session ID.',
            'Partial costs are subtotals, not customer-invoice totals.',
        ],
    }
    target = args.output or (args.runs_dir / f'session_{args.session_id}_cost.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Session cost report written: {target}')
    print(f'Session: {args.session_id}; runs: {len(matches)}; status: {out["cost_status"]}')
    print(f'Measured Cortex credits: {out["costs"]["cortex_ai_credits_measured"]}')
    print(f'Known cost subtotal USD: {out["costs"]["known_cost_usd_partial"]}')
    print(f'Total cost USD: {out["costs"]["total_cost_usd"]}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
