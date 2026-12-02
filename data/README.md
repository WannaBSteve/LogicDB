# Workloads

This directory contains the TPC-H, TPC-DS, and JOB request streams used by the
OLAP runner. Every record has `request_id`, `phase_id`, `template_id`, and
`sql`; TPC-H and TPC-DS also include the query seed, while JOB records the
position within each phase. `workloads/manifest.json` records the schema,
count, and SHA-256 digest of each stream.

Benchmark databases are obtained separately from their official releases. Run
`python scripts/reproduce.py all --validate-only` to validate the included
streams.
