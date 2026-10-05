# CUDASTF substrate spike report

## Executive result

**Recommendation: YELLOW.** CUDASTF is promising as the task/data frontend and graph-materialization backend for **epoch-level planned rematerialization**, but the checked-out public stackable interface lacks one important capability for the proposed region executor: several independently launchable sibling regions cannot be kept pending in one logical-data context. A two-phase launchable pop is top-level-only, and a pending pop forbids another push. Nested regions become child graphs but receive no public launchable handle.

> **The exact missing abstraction that would stop an adaptive region planner tomorrow:** a public “finalize nested region as a storable launchable graph” operation with explicit logical-data freeze/resource lifetime, allowing several sibling region handles to coexist and be selected independently. The existing API exposes one pending top-level handle per `stackable_ctx`, or one launchable whole-plan/whole-variant graph.

No CUDASTF/CCCL source was modified.

## Validation state

- Audited checkout: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4` (`main`, `v3.6.0.dev-200-gd10a88a945`, encoded CCCL/CUDAX 3.6.0).
- Build: all five targets compiled with NVCC 12.4.131, GCC 13.3, CMake 3.30.3, and `sm_89` on Minerva.
- Reference runtime: Slurm job `254627`, node `uranus`, two NVIDIA L40S GPUs, CUDA runtime 12.4, driver API version 13.2. Both directions report `cudaDeviceCanAccessPeer=true`.
- Reference suite: system probe **PASS**, S1 **PASS**, S2 **PARTIAL**, S3 **PARTIAL**, S4 **PARTIAL**, with no unexpected FAIL and process exit 0.
- Negative portability control: job `254629`, node `callisto`, two NVIDIA L4 GPUs with the same software versions and bidirectional peer access. S1–S3 match the reference run, but S4 **FAILS**: T1–T3 are correct while cross-device T4 reads poisoned inputs and writes `-2` for every element. The same failure occurs in `stream_ctx`, one-shot `stackable_ctx`, and replayable variants.

The matrix combines checked-out source evidence with the successful L40S runtime. L4 remains an unresolved hardware/node-specific CUDASTF multi-GPU portability risk; reported peer-access capability alone does not predict correctness.

## Required capability matrix

| Item | Verdict | Concrete evidence |
|---|---|---|
| A. Native CUDA graph visibility | **YES** | `graph_ctx::get_graph()` and `get_shared_graph()` publicly expose the support graph without instantiation (`graph_ctx.cuh:427–435`). S1 enumerates nodes/edges/types and exports DOT. |
| B. Robust CUDASTF-task → child-graph mapping | **PARTIAL** | Low-level `graph_task::get_graph()` permits an explicit per-task child graph. S2 inserts a unique host-node marker and maps the embedded child by `userData`, never by order. CUDASTF provides no intrinsic task ID/symbol association on the parent child node; raw child handle identity is not portable because CUDA clones before CUDA 13 and moves ownership in CUDA 13. |
| C. Access to complete logical task DAG | **NO** | No public context DAG accessor exists. Complete predecessor/successor payloads were found only in internal deferred `stream_ctx` reordering (`stream_ctx.cuh:715–798`, `internal/reorderer.cuh:48–92`), not graph_ctx. |
| D. Access to task dependency/data metadata | **PARTIAL** | A retained `task` exposes ID, mapping ID, symbol, dependency descriptors, access modes, data, and execution place (`internal/task.cuh:197–208,285–304,393–403`). It does not expose context-wide predecessor/successor relations after submission. |
| E. Manually group multiple tasks into a launchable region | **YES** | `push()` + task submission + top-level `pop_prologue()` returns `launchable_graph_handle`; S3 groups `{T2,T3}` and `{T1,T2,T3}`. The checked-in unit tests at `stackable_ctx.cuh:1724–1818` exercise repeated and manual launch. |
| F. Materialize a second grouping of the same task definitions | **YES** | S3 Plan A and Plan B call the same four `submit_t*` helpers; only orchestration boundaries differ. This is planned rematerialization. |
| G. Post-hoc regrouping of already-submitted tasks | **NO** | graph_ctx tasks are materialized immediately. No API extracts/reparents arbitrary submitted logical tasks. Stackable boundaries are selected by push/pop during submission. |
| H. Obtain `cudaGraph_t` per region | **YES** for a top-level region; **NO** for an independent nested sibling handle | `launchable_graph_handle::graph()` is explicitly topology-only and does not instantiate (`stackable_ctx.cuh:884–917`). Nested `pop()` embeds a child but returns no handle. Overall verdict **PARTIAL** if “region” requires many simultaneous siblings. |
| I. Obtain `cudaGraphExec_t` per region | **YES** for a top-level region | `launchable_graph_handle::exec()` lazily instantiates and returns it (`stackable_ctx.cuh:843–861`). Same sibling limitation as H. |
| J. Replay a region | **YES** | `launch()` is explicitly repeatable before epilogue; `exec()`/`stream()` support manual CUDA launch. S3 records first/replay completion latencies. |
| K. Construct region placement variants | **PARTIAL** | S4 submits the same task helpers under P0/P1. Requested and construction-time devices are `0/1` and `1/0`; both variants verify on L40S. The identical L4 run fails cross-device consumption. |
| L. Keep multiple placement variants alive | **PARTIAL** | On L40S, whole P0/P1 `launchable_graph` variants coexist, expose distinct graph/exec handles, and replay correctly. Multiple independently launchable sibling regions cannot coexist in one context. |
| M. Graph executable-cache support | **YES** mechanism; empirical hit pending | `graph_ctx::instantiate()` calls `async_resources().cached_graphs_query` and updates hit/miss stats (`graph_ctx.cuh:491–530`). Stackable instantiation does the same (`stackable_ctx_impl.cuh:663–704`). `get_cache_stats.cu` is a checked-in cache-hit test. S4 does not claim a hit, and separate `stackable_ctx` objects cannot publicly share one injected handle. |
| N. Clean host-side planner insertion point | **YES** | Above submission: our augmented IR owns the canonical DAG and reusable task descriptions, then emits chosen boundaries/places per epoch. The internal per-task scheduler is not suitable. |
| O. Need to modify CUDASTF core | **PARTIAL** | **NO** for whole-plan/top-level-region planned rematerialization. **YES** (or use native CUDA Graph orchestration) for simultaneous independently launchable sibling regions with shared CUDASTF logical-data lifetime, or for a public post-submission DAG/planner hook. |

## Answers to Q1–Q10

1. **Q1 — YES.** Parent native topology is directly accessible and inspectable before instantiation.
2. **Q2 — PARTIAL.** Explicit low-level marker instrumentation yields a robust mapping. CUDASTF supplies no intrinsic mapping for ordinary high-level tasks, and CUDA 12.3+ capture may put task nodes directly in the parent rather than in a child graph.
3. **Q3 — PARTIAL at submission / NO post hoc.** An application can build its canonical DAG while it submits reusable task descriptors. CUDASTF does not return a completed logical DAG for graph_ctx.
4. **Q4 — YES, sequential top-level regions.** Several tasks can be grouped and replayed through one launchable top-level graph.
5. **Q5 — YES.** Reusing task helper callables allows different grouping plans without rewriting kernels.
6. **Q6 — PARTIAL across tested hardware.** Explicit per-task `exec_place::device` materializes P0/P1 and CUDASTF inserts transfers. The L40S variants verify; the identical L4 variants do not.
7. **Q7 — PARTIAL.** Whole P0/P1 variants coexist, replay, and can be cheaply selected on L40S. Several ready sibling-region handles in one context cannot.
8. **Q8 — YES with ownership caveats.** Parent/region graph, executable, support stream, and embedded child graph handles are accessible. The native handle matrix defines valid use.
9. **Q9 — PARTIAL.** The implemented planned-rematerialization path uses public experimental interfaces. A complete DAG, custom scheduler injection, nested launchable regions, and cross-stackable shared resources are not public.
10. **Q10 — A vs B:**
    - **A, post-hoc coarsening: NO.** Already-submitted tasks cannot be arbitrarily regrouped.
    - **B, planned rematerialization: YES.** Reusable logical task descriptions can be resubmitted under a new valid plan for the next epoch.

## Region-plan interpretation

Plan A uses `{T1}`, `{T2,T3}`, `{T4}`. The originally suggested `{T1,T2}`, `{T3,T4}` is topologically possible only with an inter-region edge from T2 to T4 and an intra-plan edge from T1 to T3 crossing the boundary; while not inherently invalid, it obscures the intended clean wavefront. The chosen Plan A places the parallel middle wave in one multi-task region. Plan B uses `{T1,T2,T3}`, `{T4}`.

Each region is deterministic and idempotent with respect to repeated launches: T1 overwrites X, T2/T3 overwrite Y/Z, and T4 overwrites O. Replaying a region therefore preserves the same final numerical result.

## Placement evidence and limits

S4 records three kinds of evidence:

1. the requested `exec_place::device` for every logical task;
2. `cudaGetDevice` observed while CUDASTF constructs/captures each task body;
3. the resulting whole-variant parent topology, node-type counts, and DOT.

The native CUDA graph does not supply a CUDASTF logical task/region label. The code therefore does not infer region identity or placement from child enumeration or timing. Kernel-node execution-context inspection may become available in newer CUDA APIs, but the checked-out portable path does not rely on it.

On L40S, `placement_variants.csv` confirms that each task body was constructed on its requested device, both graphExec variants remained live, and all numerical outputs matched. On L4, the source-side `X/Y/Z` values are correct but T4 produces `-2` throughout in stream, one-shot graph, and replayable graph controls. Both L4 peer-access directions report true, so this remains an unresolved CUDASTF/driver/topology interaction rather than a simple lack of peer capability.

## Cache interpretation

An executable graph cache is definitely present and reusable in principle. A hit is empirically established only if per-context cache stats report `update_cnt`, as in the checked-in `get_cache_stats.cu`. This spike records handles/timings but does not label a small timing delta as a cache hit. Separate default `stackable_ctx` objects own separate resource pools and expose no constructor for injecting one shared `async_resources_handle`.

## Cost/awkwardness of an epoch rebuild

Planned rematerialization is mechanically clean: replay-safe kernel submissions are already factored from grouping, and graph topology can be inspected without instantiation. The rebuild cost comprises task/data acquisition, graph construction, top-level prologue/finalization, and lazy instantiation/cache update. S3 records these separately plus first/replay launch latency. The cost must be measured on the Chalmers GPU before selecting an epoch length; tiny host timing differences are not substrate evidence by themselves.

## Required extension hooks for GREEN

To upgrade this recommendation from YELLOW to GREEN for independently scheduled regions, add one public extension:

```text
finalize nested stackable graph
  -> shared launchable region handle
     - retains imported logical-data/resources
     - permits multiple sibling handles to coexist
     - exposes graph/exec/support stream
     - defines cache sharing and mutation isolation
     - releases/unfreezes on explicit completion/reset
```

A second hook—a public completed logical-DAG view—is unnecessary if the augmented IR remains above submission, which is the recommended architecture. It would be necessary only if the project insists on discovering/planning an arbitrary CUDASTF DAG after submission.

## Final recommendation

**YELLOW: CUDASTF is a good candidate for the task/data frontend and for materializing replayable whole-plan or sequential top-level regions. Epoch-level planned rematerialization works on the L40S reference. It does not support post-hoc coarsening, its stackable lifetime model needs the explicit nested-launchable-region hook above, and the L4 cross-device correctness failure must be understood before treating multi-GPU placement as portable.**
