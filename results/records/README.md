# Execution records

This directory contains compact records from the TPC-H SF10 reference run.
`tpch_request_excerpt.jsonl` retains request records at the beginning, first
evolution boundary, workload midpoint, and final phase. The two CSV files
cover all 80 chronological phases and all 22 templates. Each CSV row reports
the number of requests and the summed query execution time for DuckDB and
LogicDB. `tpch_run.json` records the workload, configuration, total time, and
links to the record files.

The records support the TPC-H completion and workload-drift measurements in
`results/reference/olap_performance.csv` and
`results/reference/workload_drift.csv`. Run
`python scripts/validate_results.py` to verify their hashes and recompute the
reported totals, phase counts, template counts, speedups, and regression.
