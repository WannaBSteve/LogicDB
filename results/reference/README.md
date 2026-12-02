# Reference measurements

These compact tables cover analytical quality, heterogeneous analytical tasks,
OLAP completion and engine comparisons, evolution costs, workload drift,
safeguard outcomes, operation-family ablation, and co-optimization ablation.
Numeric values retain the precision needed to reproduce the rounded figures
and derived speedups.

Validate table schemas, hashes, and derived values with:

```bash
python scripts/validate_results.py
```

The OLAP request-stream hashes are in `data/workloads/manifest.json`. Full
runs emit per-request latency, five-stage evolution time, paired replay
measurements, refinement decisions, and publication events through
`logicdb run-olap`.

`results/records/` contains request excerpts and the complete 80-phase and
22-template latency records behind the TPC-H completion and drift summaries.
Their manifest and derived values are checked by the same validation command.
