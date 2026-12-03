# LogicDB architecture

The [English diagram](logicdb.html) and [Chinese diagram](logicdb.zh.html) are
self-contained HTML pages. The [GIF](logicdb.gif) is embedded in the repository
README; the [PNG](logicdb.png) is a high-resolution still.

| Diagram path | Implementation |
|---|---|
| Sketch, OpenOps resolution, answer | [`serving/service.py`](../src/logicdb/serving/service.py), [`serving/sketch.py`](../src/logicdb/serving/sketch.py), [`openops/registry.py`](../src/logicdb/openops/registry.py) |
| Execution trace and retained evidence | [`context/workload.py`](../src/logicdb/context/workload.py) |
| Candidate advisors and joint selection | [`evolution/candidates.py`](../src/logicdb/evolution/candidates.py), [`evolution/selection.py`](../src/logicdb/evolution/selection.py) |
| Private construction, replay, refinement, publication | [`evolution/realization.py`](../src/logicdb/evolution/realization.py), [`evolution/replay.py`](../src/logicdb/evolution/replay.py), [`evolution/refinement.py`](../src/logicdb/evolution/refinement.py), [`evolution/publication.py`](../src/logicdb/evolution/publication.py) |
| Published context returned to serving | [`context/database.py`](../src/logicdb/context/database.py), [`system.py`](../src/logicdb/system.py) |

The layout and wording live in `build-spec.mjs`; `theme.css` tunes typography
and `icons.mjs` provides the line icons.
`render.mjs` generates both JSON specs and HTML pages using the MIT-licensed
`arch-diagram` renderer. Set
`ARCH_DIAGRAM_SKILL` to its installed directory if it is not in the default
Codex skill location, then run:

```bash
node architecture/render.mjs
```

The committed HTML, GIF, and PNG do not require that renderer to view.
