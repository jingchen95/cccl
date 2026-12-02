# Capture entry handoff

Completed and stopped writes. Exclusive changes are under `capture/` only.
No GPU, remote command, compile, upload or job submission was performed.

- `run_capture.py`: default preview; explicit allocated-node execution using
  the existing node/process/profiler/evidence/reference/adapter APIs.13 fixed
  application processes, two-hour hard budget, exact caller path/SHA bindings.
- `README.md`: sequence, CLI, resource composition, provenance and limits.
- `CRITICAL_PATH.md`: first capture can proceed before the auxiliary reader or
  complete cost schema; prospective assumptions must remain distinct from data.
- `test_run_capture.py`: six targeted CPU wiring checks, all pass. Fixed plans
  and profiler configs also pass the actual existing validators. Orchestration
  tests inject explicit CPU fixture APIs and invoke no GPU helper/application.
- `CPU_VALIDATION.json`: test outcome and source hashes.

Output success is **CAPTURED_NOT_FROZEN**, never a formal result. No candidate
selection or hardware timing pool is consulted. Child, numerical or evidence
failure stops later stages and preserves the failed stage and real collector
records. Existing collectors perform their own UUID-scoped cleanup.

Root deployment requirements: use current driver/profile/probe bindings with
actual relocated file paths and original content hashes; profiler source is
inside the supplied runtime_v2 tree, and driver reference.py accompanies the
source. The allocated process needs real NVML permission and intact OAR/CUDA/
loader environment. These are actual-node checks, not established by CPU tests.

The first driver trace/static/dynamic observation uses the fixed generator order
(GPU, local batch, step) already used by the model exporter. Treat measured
global start skew or host-control serialization as diagnostics; the component
model does not separately capture them. Do not fit selected candidate results
or claim that sum-of-spans equals makespan.
