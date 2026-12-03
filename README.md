<p align="center"><img src="docs/logicdb-mark.svg" width="76" alt="LogicDB mark"></p>

<h1 align="center">LogicDB</h1>

<p align="center"><strong>Analytical work that improves the database it runs on.</strong></p>

<p align="center">
  <a href="#quick-start">Run the local demo</a> &nbsp;&middot;&nbsp;
  <a href="#serving-and-evolution">How the loop works</a> &nbsp;&middot;&nbsp;
  <a href="docs/reproduction.md">Reproduce experiments</a>
</p>

An analytical answer reveals more than a result. It shows what the request
needed from the database and where the work was spent. LogicDB carries that
information forward. The serving agent resolves a question through checked
waypoints and records the execution behind the answer. The evolution agent
uses that evidence to choose physical changes, measures them by paired replay,
and publishes the changes that hold up. Later requests run against the new
database state.

<p align="center">
  <a href="architecture/logicdb.html"><img src="architecture/logicdb.gif" width="1200" alt="Animated LogicDB architecture: checked serving, analytical evidence, workload-driven evolution, and published-state feedback"></a>
</p>

<p align="center">
  <a href="architecture/logicdb.html">Interactive diagram</a> &nbsp;&middot;&nbsp;
  <a href="architecture/logicdb.png">High-resolution image</a> &nbsp;&middot;&nbsp;
  <a href="architecture/logicdb.zh.html">中文版</a> &nbsp;&middot;&nbsp;
  <a href="architecture/README.md">Diagram source</a>
</p>

## Quick start

LogicDB requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
logicdb demo --workdir /tmp/logicdb-demo
```

The local demo has no external model or dataset dependency. It serves a short
analytical workload, constructs a private reusable computation, checks it by
paired replay, publishes it, and routes a later request through the published
state.

Run the network-free test suite with:

```bash
bash scripts/run_tests.sh
```

## Serving and evolution

Serving synthesizes a request-local sketch of analytical waypoints and their
checks. It resolves one active waypoint at a time through registered OpenOps
operations. Failed attempts remain in the execution trace. Analytical evidence
contains only the validated execution units that support waypoints still
solved when the request finishes. A revisit reopens the affected waypoint and
its transitive dependents without discarding unrelated solved work.

Evolution groups recent execution units by their data access and analytical
role. Three advisors propose layout, index, and reusable-computation actions.
One evolution opportunity has five stages:

1. family-specific candidate generation;
2. access-aware joint selection;
3. private construction;
4. paired replay and dependency-closed refinement;
5. verification and publication.

The selector estimates signed latency savings over observed execution units.
DuckDB plans describe scan, join, aggregation, sort, and lookup work, while
completed executions calibrate those units. Candidate routes replace only the
affected work. Construction cost uses a matching measurement when one exists,
then candidate size and measured family throughput. Paired replay supplies the
measurements used to remove harmful actions and decide publication.

## OpenOps

An OpenOps contract records an operation, its arguments and object scope, the
capabilities required to expose it, its allowed effect, its returned
observation, and its guard. The registry projects contracts by serving or
evolution role and by backend capability before a model can select them.

The built-in registry contains representative contracts in four families:

| Family | Representative operations |
|---|---|
| Manipulation | `inspect`, `schema_link`, `execute`, `validate` |
| Schema/Layout | `ingest`, `reorganize_layout` |
| Index | `build_index`, `drop_index` |
| Reusable Computation | `create_artifact`, `drop_artifact` |

Additional operations use the same `OperationContract` and
`OpenOpsRegistry.extend()` interface. A backend exposes a contract only when it
provides the required capability and execution path. Advisors receive the
projected contracts directly.

## Repository layout

| Path | Contents |
|---|---|
| `src/logicdb/serving` | sketch synthesis, waypoint resolution, validation, and answer composition |
| `src/logicdb/evolution` | profiling, route estimation, joint selection, private realization, refinement, and publication |
| `src/logicdb/openops` | operation contracts, capability projection, and shared state |
| `src/logicdb/context` | execution traces, analytical evidence, and database context |
| `src/logicdb/backends` | DuckDB, SQLite, Parquet, and optional PostgreSQL adapters |
| `src/logicdb/evaluation` | benchmark adapters, importers, metrics, and ablation policies |
| `data/workloads` | TPC-H, TPC-DS, and JOB request streams |
| `results/records` | request excerpts and complete phase- and template-level TPC-H records |
| `results/reference` | compact reference measurements |
| `docs/reproduction.md` | experiment inputs, commands, and expected outputs |

## NL2Analytics

Live runs use GPT-5-mini for serving and GPT-5 for evolution by default. Set
`OPENAI_API_KEY`, then choose a dataset adapter:

```bash
python scripts/run_nl2analytics.py spider \
  --root /datasets/spider --split dev \
  --output /runs/spider/logicdb.jsonl

python scripts/run_nl2analytics.py bird \
  --root /datasets/bird --split dev \
  --output /runs/bird/logicdb.jsonl

python scripts/run_nl2analytics.py wtq \
  --root /datasets/wtq \
  --split-file /datasets/wtq/data/pristine-unseen-tables.tsv \
  --output /runs/wtq/logicdb.jsonl

python scripts/run_nl2analytics.py tabfact \
  --root /datasets/tabfact \
  --split validation \
  --tabfact-file tokenized_data/val_examples.json \
  --output /runs/tabfact/logicdb.jsonl
```

The configured splits are Spider development (1,034 requests), BIRD
development (1,534), WikiTableQuestions pristine-unseen-tables (4,344), and
TabFact validation. State is isolated by database or table. For each state, an
evolution opportunity opens after every ten completed requests and consumes
only preceding request history.

The co-optimization controls are available through `--variant`:

| Variant | Serving | Evidence to evolution | Published state to serving |
|---|---|---:|---:|
| `without-both` | basic ReAct | no | no |
| `without-evolution` | sketch-guided | no evolution | no evolution |
| `without-serving` | basic ReAct | ordinary traces | yes |
| `without-coupling` | sketch-guided | ordinary traces | no |
| `without-evolution-to-serving` | sketch-guided | analytical evidence | no |
| `without-serving-to-evolution` | sketch-guided | ordinary traces | yes |
| `logicdb` | sketch-guided | analytical evidence | yes |

## OLAP workloads

The included streams preserve the executed request order and use one request
worker. Each JSONL record contains a request ID, phase, template, SQL text, and
the benchmark seed when applicable.

| Workload | Requests | Engine threads | Window `L` | Interval `K` | Auxiliary storage |
|---|---:|---:|---:|---:|---:|
| TPC-H SF10 | 10,000 | `os.cpu_count()` | 240 | 320 | 10% |
| TPC-DS SF10 | 1,000 | 8 | 240 | 320 | 10% |
| JOB | 1,130 | 8 | 240 | 320 | 10% |

Check the stream schemas, counts, and hashes without running a database:

```bash
python scripts/reproduce.py all --validate-only
```

For full runs, prepare file-backed DuckDB databases and set:

```bash
export LOGICDB_TPCH_DB=/datasets/tpch-sf10.duckdb
export LOGICDB_TPCDS_DB=/datasets/tpcds-sf10.duckdb
export LOGICDB_JOB_DB=/datasets/job.duckdb
export LOGICDB_RUN_DIR=/runs/logicdb
export OPENAI_API_KEY=...

python scripts/reproduce.py tpch
python scripts/reproduce.py tpcds
python scripts/reproduce.py job
```

The configurations are under `configs/`. Each run records request latency,
the five evolution stages, paired-replay safeguards, refinement decisions, and
publication events.

## Reference measurements

`results/reference/` contains the compact analytical, heterogeneous, OLAP,
drift, safeguard, action-family, and co-optimization measurements used by the
reproduction checks. Validate their schemas, hashes, and derived values with:

```bash
python scripts/validate_results.py
```

The same command checks the request excerpts and reconstructs the TPC-H
completion and drift results from the 80 phase records and 22 template
records in `results/records/`.

See `docs/reproduction.md` for the experiment map.

## Optional PostgreSQL adapter

Install PostgreSQL support with:

```bash
pip install -e ".[postgres]"
```

The adapter supports analytical execution and index application. Its route
cost interface accepts a hypothetical-plan provider such as HypoPG without
changing the selector.

## License

LogicDB uses the MIT License. External datasets and database systems retain
their own licenses.
