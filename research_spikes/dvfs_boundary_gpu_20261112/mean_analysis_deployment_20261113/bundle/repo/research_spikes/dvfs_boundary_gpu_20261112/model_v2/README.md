# Boundary scoring v2

CPU preparation. No capture output has been accepted and no GPU program has been run by this module. The approved
scope is `../MODEL_V2_SCOPE_20261113.md`. Old `model/`, `runner/freeze/` and the queued capture are untouched.

Run from the repository root:

```sh
python3 -B research_spikes/dvfs_boundary_gpu_20261112/model_v2/prepare.py \
  --request /ABS/request.json --output /ABS/NEW_DRAFT
python3 -I -m unittest discover -s research_spikes/dvfs_boundary_gpu_20261112/model_v2 -p test_model.py -v
```

The request has `schema_version:1`, `kind:boundary_model_v2_request`, `synthetic:false`, the actual driver `shape`,
and path/SHA references named `operator_components`, `auxiliary_observations`, `approved_runtime`, `runtime_binding`
and `historical_idle_source`. References resolve relative to the request. Nested artifacts use their producer's
recorded paths, as in the existing capture; preserve those original inputs when analysing on the cluster.

- `operator_components`: the existing accepted `OPERATOR_COMPONENTS_PENDING_AUXILIARY` JSON. All three operators,
  including init, require the actual 63-point15MHz grid and separate unlocked point. The scorer recomputes medians
  from `operator_windows.csv` host durations/operation and board mJ/operation. Original raw files, producer/build,
  process and compatibility bindings are checked; it does not rerun the adapter or numerical GPU work.
- `auxiliary_observations`: the existing `AUXILIARY_OBSERVATIONS_PARTIAL` JSON. Per-GPU1410 pull observations are pooled
  over their measured K values; the exported model records that pooling and its transfer across K/clocks. Both
  measured request directions for every GPU are required. The current capture supplies directional groups from K8;
  additional observed-K request groups require an explicit pooling amendment rather than silently changing weights.
- `approved_runtime` and `runtime_binding`: the approved actual driver identity and its matching bound source/binary.
- `historical_idle_source`: actual `research_spikes/region_scheduler_sim/platforms.py` bytes. Only its source identity
  and the approved112W/58.8W values are read; no platform constructor, curve, old drain constant or energy scale is loaded.

Main scoring is the approved nominal approximation: measured operator host/board costs; init per batch; measured
pull duration; measured request-return duration; zero **additional** dispatch term above the profiler loop; assumed
historical idle power for pull/control energy and idle tails. No post-return stall is added. Steady target-profile
availability on return remains an unmeasured transient approximation. First-match query lag is retained separately;
when every direction is observed it is used only for a lag-as-idle sensitivity. The ±50% assumed-power sensitivity
does not add physical plans or veto a result. Operator energy already includes ordinary active-interval idle.

Outputs are exclusively `DRAFT_NOT_FROZEN`, with an explicit synthetic flag and external SHA sidecar. They contain all
K8/16/32, both5/10% budgets, mu0 and mu.02 roles, model references, exact matched CSVs/configs, deduplicated physical
plans and five globally interleaved block orders. The restricted exact static solver includes per-GPU0/unlocked;
dynamic search enumerates distinct common locked phase pairs only. Every plan has identical work/order/cuts/slots.
The M0 static comparator is kept. Missing feasible dynamic choices retain a labelled late diagnostic, never a
feasible pick; mean-clock and neighbour controls are retained even when late. There is no saving threshold.

Data changes invalidate the draft. Output directories must be new. Root must accept actual data/runtime evidence,
optionally declare a common reference-only residual before selection, approve budget and bind tiny gates in the real
freeze consumed by `timing/`. This module never automatically fits candidate results or promotes a draft.

Eight focused tests use explicit SYNTHETIC fixture costs, not GPU evidence. They check scoring/accounting, static
including0 against exhaustive small enumeration, absent data, identity changes, late dynamic retention, all-K/orders,
late means/negative gains and missing init/directional data.
