# Reproduction

The repository contains the LogicDB runtime, exact OLAP request streams,
NL2Analytics adapters, run configurations, compact reference measurements,
and request-, phase-, and template-level records for the TPC-H reference run.

## Local verification

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
bash scripts/run_tests.sh
logicdb demo --workdir /tmp/logicdb-demo
```

`run_tests.sh` covers sketch resolution, execution traces, analytical
evidence, OpenOps contracts, candidate generation, route estimation, joint
selection, private realization, dependency-closed refinement, per-class
publication guards, workload hashes, and reference measurements.

## Experiment map

| Experiment | Configuration or input | Reference measurement | Check |
|---|---|---|---|
| NL2SQL and table reasoning | `scripts/run_nl2analytics.py` and dataset adapters | `results/reference/analytical_quality.csv` | `scripts/validate_results.py` |
| Heterogeneous analytics | serving and evolution services | `results/reference/heterogeneous_analytics.csv` | `scripts/validate_results.py` |
| TPC-H, TPC-DS, and JOB completion | `configs/*.json`, `data/workloads/*` | `olap_performance.csv`, `olap_engines.csv`, `evolution_cost.csv` | `scripts/reproduce.py all --validate-only` and `scripts/validate_results.py` |
| TPC-H workload drift | `configs/tpch.json`, `data/workloads/tpch/*` | `results/records/tpch_phase_latency.csv`, `tpch_template_latency.csv`, and `results/reference/workload_drift.csv` | `scripts/validate_results.py` |
| Selection, refinement, publication, and storage | evolution round records | `results/reference/evolution_safeguards.csv` | `scripts/validate_results.py` |
| Evolution operation families | joint selector and private replay | `results/reference/evolution_family_ablation.csv` | `scripts/validate_results.py` |
| Serving and evolution coupling | `src/logicdb/evaluation/variants.py` | `results/reference/cooptimization_ablation.csv` | unit tests and `scripts/validate_results.py` |

## Full OLAP protocol

1. Build file-backed DuckDB databases for TPC-H SF10, TPC-DS SF10, and JOB
   from their official data sources.
2. Set the database and output paths listed in `.env.example`.
3. Run `python scripts/reproduce.py all --validate-only` to check the request
   streams before execution.
4. Run `python scripts/reproduce.py tpch`, `tpcds`, or `job`.
5. Inspect the output JSON for ordered request measurements, five-stage
   evolution time, selected and refined actions, paired replay samples,
   timing envelopes, and publication events.

NL2Analytics runs also require the benchmark files and model credentials. The
output JSONL contains predictions and references for offline scoring. The
adjacent `.run.json` records the selected variant, models, cadence, state
partitioning, and evolution rounds.

`results/records/tpch_run.json` connects the public TPC-H workload and
configuration to the recorded totals. The validation script sums every phase
and template row, checks them against the workload, and recomputes the
completion speedup and drift measurements.
