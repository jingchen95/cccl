# Minimum first boundary allocation

The first allocation does **not** require a complete auxiliary-cost table or a
finished auxiliary reader. The compiled driver and operator profiler already
emit the raw evidence those readers need. Waiting to fill every model field
before collecting anything would put software completeness on the critical path.

`run_capture.py` is the smallest concrete next block: one existing allocation,
13 deterministic application processes, first failed gate stops, preserved
process exits/raw files and a final `CAPTURED_NOT_FROZEN` status. It executes
tiny independent numerical checks first, then captures real operator curves
and four current-driver reference/control traces. It does not select candidates,
freeze a forecast, read formal candidate timings or claim a formal result.

The genuinely necessary next scientific inputs are actual-call operator time
and energy, numerical correctness, actual switch request/return/effective-clock
observations, and current-driver reference behavior. The remaining final-step
code is the calibrated scorer/freeze assembly and the finite five-block timing
schedule. Existing per-K draft/scoring/statistics code can be reused after
actual inputs are available; no new search framework is needed.

## Avoid turning schema completeness into extra experiments

The current `runner/freeze/costs.py` requires pull, dispatch and idle rows at
every frequency on every GPU, three repeated measurements, and auxiliary
receipts matching the whole K/M shape. Those are conservative software demands,
not a reason to remeasure the same physical path at every phase depth:

- Operator shape, graph/weight bytes and memcpy path do not change with K.
  A declared transfer of shared-pull characterization across K is defensible;
  the model must identify the measured source and the transfer assumption.
- CPU submission overhead is not automatically an independent frequency curve.
  The profiler host window already contains launch work. A residual or an
  additional dispatch term must be incremental, with an explicit approximation;
  total time minus summed kernel spans is not a measured dispatch component.
- Existing task events and request logs do not measure per-component energy.
  Do not split entire replay joules among copies/switches or manufacture raw
  windows to satisfy the loader. Control energy can instead use a prospective,
  explicitly named power-times-duration approximation with sensitivity, while
  measured total energy remains the validation target.
- Compatible archived or sparsely characterized idle power may be an explicit
  model assumption. In this balanced fixed-placement workload, show the size of
  predicted idle tails before spending a full 4-GPU × 64-frequency idle campaign.
  Never describe an approximation as newly measured input.
- Up/down cost transfer is already a declared representative-direction model;
  measuring every pair in the 63-point clock grid is unnecessary for the first
  test. K8 dynamic capture records both directions, with first-target observations
  retained as upper-bound diagnostics, not instantaneous application claims.

Any such simplification must be recorded **before selection/freezing** and
represented separately from raw observations. Do not silently weaken the old
loader or insert fake complete tables. A small versioned model amendment is
enough; no general provenance framework is needed. Keep all K8/16/32, the same
work/order/placement/slots for static and dynamic controls, strict deadlines,
prospective picks and paired measurement. No benefit-magnitude cutoff applies.
