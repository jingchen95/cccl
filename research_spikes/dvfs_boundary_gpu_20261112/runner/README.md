# Boundary experiment runner preparation

Status: **CPU components and compile identities; not GPU validated, not frozen**.
Claude owns `../profiler/`; root owns integration and the modules below.

| Component | Responsibility | Current limit |
|---|---|---|
| `node/` | Actual allocation/device/UUID/capacity/support receipt | Helper compiled; no node query yet |
| `process/` | Exact process contract, argv, exits, immutable inputs, timeout and allocated-device cleanup | Synthetic subprocess tests only |
| `evidence/` | Read actual wrapper/application records; independently check tiny full outputs and trace/policy equivalence | No actual GPU evidence supplied |
| `freeze/` | Recompute hashed component costs; one calibrated model for reference, scoring and selection; export matched controls | Selection drafts only; no campaign freeze |
| `integration_tests/` | Exercise the interfaces together with explicitly synthetic Python processes | Does not run the GPU binary |

The actual implementation identity is given by
`../frontend_build_f17d07cdee27/runtime_bundle/approved_runtime.json` and its
runtime binding. This is source `52d89838…`, binary `5bd6eaae…`, with all 1088
actual compiler dependencies bundled by content hash. The original compiler
manifest and receipt are preserved. `bind_runtime.py` checks that identity;
it does not execute the application. Its absolute paths need explicit hash-exact
relocation before deployment, with a new binding record.

This driver revision explicitly selects each task's GPU before submitting its
CUDASTF host/device tasks. The host execution place borrows the current device's
stream pool; the revision removes reliance on incidental current-device state.
It changes neither the profiler's operator math, layout nor initializers.
Physical host-callback scheduling, drain locality and effective clock behavior
still require GPU diagnostics.

Claude's profiler format is now joined through
`../profiler_integration_20261113/{collection,adapter}/`, with CPU tests only.
Root still needs actual collection and compatible driver-side pull, incremental dispatch, idle
and both-direction switch/lag evidence. Missing data stop calibrated selection;
legacy curves, `energy_scale` and old whole-driver control costs are not silently
substituted. Profiler source/binary identities are distinct from driver identities;
operator compatibility uses exact math/call/layout/shape/initializer fields.

Remaining integration includes full tiny GPU correctness, trace equivalence,
profile acceptance, all-three-K global ordering and resource budget, a genuine
immutable campaign freeze, gated timing and complete five-block analysis. Per-K
draft orders are not the final cross-K campaign schedule. No new boundary GPU
job has been submitted by this preparation.
