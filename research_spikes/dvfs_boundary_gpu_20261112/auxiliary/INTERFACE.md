# Auxiliary evidence reader: API and output schema

Status: **CPU implementation tested on SYNTHETIC fixtures only.** No driver output from a GPU has been read.

`read_auxiliary.py` reads the auxiliary-cost records that the current driver already writes and returns observations
with their provenance. It does not calibrate, fit, select or freeze anything.

## Call

```python
import read_auxiliary as aux
document = aux.observe(request_path, request_sha256)       # fail-closed: AUXILIARY_READ_STOPPED on any problem
document = aux.read_auxiliary(request_path, request_sha256) # raises aux.AuxiliaryStop instead
```

```sh
python3 -B auxiliary/read_auxiliary.py /ABS/request.json --request-sha256 FULL_SHA --out /ABS/NEW_observations.json
```

CLI exit codes:

| Code | Meaning |
|---|---|
| 0 | Document written. Its status is still partial or synthetic, never a calibration. |
| 2 | `--out` already exists; nothing is read or written. |
| 3 | STOP; nothing is written. The reasons are printed. |

## Request (written by the coordinator)

Exact top-level keys:

```json
{
  "schema_version": 1,
  "kind": "boundary_auxiliary_request",
  "synthetic": false,
  "validator": {"path": "/ABS/runner/evidence/validate_evidence.py", "sha256": "FULL"},
  "approved_runtime": {"path": "/ABS/approved_runtime.json", "sha256": "FULL"},
  "runs": [
    {"label": "k16_static1410_trace", "wrapper_dir": "/ABS/wrapper",
     "expected": {"path": "/ABS/expected.json", "sha256": "FULL"},
     "receipt": {"path": "/ABS/run_evidence.json", "sha256": "FULL"}}
  ]
}
```

- **Paths.** Relative paths resolve from the request's directory. Every `{path, sha256}` is checked against the bytes.
- **Request hash.** The caller passes the request's own SHA separately, so the request cannot vouch for itself.
- **`approved_runtime`.** A `boundary_approved_runtime` document, with status
  `APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED`, or `SYNTHETIC_APPROVED_COMPILE_IDENTITY` for fixtures. Its source and
  binary SHAs are the only accepted driver identity. Nothing is hard-coded, so a new driver build needs a new approved
  document, and runs from another build STOP.
- **`expected`.** The exact document the validator takes. It must have stage `calibration` or `diagnostic` and a
  non-null `tiny_gate`. Verification and timing runs are refused: verification work lies inside their windows, and
  timing runs may not be reused as calibration.
- **`receipt`.** The stored output of `validate_run` for the same wrapper and expected document.

## Per-run gate (all must hold, otherwise STOP)

1. The stored receipt has status `VALID_RUN_EVIDENCE` and `formal_result: false`. A FAIL receipt stops the reader, even
   when the CSV files look valid.
2. The expected source and binary SHAs equal the approved identity, and the synthetic scope matches the request.
3. `validate_run(wrapper, expected)` is called again on the actual files, using the hash-bound validator module. This
   covers:
   - source, binary, plan and contract;
   - argv and config;
   - application and wrapper exit codes, preflight / postflight and cleanup;
   - raw, switch, trace, origin, clock and memory records;
   - the independent tiny gate, recomputed from the dump bytes.

   The result must be `VALID_RUN_EVIDENCE`, with `VALID_TINY_REFERENCE_GATE`, and must equal the stored receipt
   exactly (normalised JSON).
4. Each CSV file is read once as bytes. Its SHA must equal the recomputed `evidence_sha256` entry, and the plan must
   still match its SHA and structure fingerprint. All extraction uses those bytes.

The reader also runs its own checks on those bytes; it does not rely on the validator alone. It STOPs on:

- missing, duplicate or foreign iterations, and warm-up flags that disagree with the iteration;
- missing or duplicate `shared_pull` spans, and a pull row carrying a task, batch, step or region;
- switches missing, duplicated or reordered relative to the plan, or a switch with the wrong task;
- non-finite, negative or inverted times;
- non-monotonic clock queries;
- origin brackets that are inverted or lie after the window start.

## Extraction rules

| Quantity | Source | Rule |
|---|---|---|
| Pull duration | `task_trace.csv` `shared_pull` | `end − start` in the pulling GPU's own event domain. GPU0 is `gpu0_home_no_copy` with 0 copy bytes; its zero or near-zero span is kept. Other GPUs are `peer_copy_from_gpu0` with `(N+1)·4 + 2·N·d·4 + F²·4` bytes. `requested_mhz_during_pull` is the GPU's first plan clock, which the driver sets before the window. |
| Pull position in the window | the same span plus `trace_origins.csv` | A bracket `[t + host_begin, t + host_end]` using **this GPU's own origin**. Spans of different GPUs are never subtracted from each other. |
| Request/return | `switches.csv` | `cost_ms` per call, plus the request start and return (host clock, window-relative). `timestamp_quantum_ms` gives the resolution of the six-significant-digit printing. |
| Effective clock | `clock_samples.csv` of the **same** GPU and iteration | The first query that starts at or after the return, ends inside the window and before that GPU's next request, and reads within ±15 MHz of the target. `lag_upper_bound_ms` = query end − return. With no such query the status is `NOT_OBSERVED` and the lag is null, never 0. An unlocked target (0) is `NOT_APPLICABLE_UNLOCKED_TARGET`. |
| Diagnostics | the same files | Queries overlapping the request; queries after the window end; non-matching queries before and after the first match; the reading returned with `observed_mhz` (unbracketed); drain brackets (predecessor end → request start, return → successor start) through the GPU's own origin. |
| Trace occupancy | `task_trace.csv` | Per GPU and iteration: span sum, union, first-to-last and gaps, labelled `GAPS_NOT_DISPATCH`. |

## Groups

Groups contain measured iterations only. Warm-up values are listed separately. Groups never span GPUs.

- **Pull groups.** Keyed by (shape, gpu, requested clock, source). Each lists all values, the median, the count and the
  runs.
- **Switch groups by exact pair.** Keyed by (shape, gpu, direction, from, to). Each gives the request/return median and
  a lag summary.
- **Switch groups by direction.** Keyed by (shape, gpu, direction). Each lists the pooled pairs and states that transfer
  to other pairs is an assumption.

Lag summary values:

| `lag_status` | Meaning |
|---|---|
| `FIRST_MATCH_UPPER_BOUND` | Every trial observed a match; `lag_upper_bound_median_ms` is set. |
| `PARTIAL_NOT_OBSERVED` | Some trials have no match; the median is null. |
| `MISSING_EVIDENCE` | No trial has a match; the median is null. |
| `NOT_APPLICABLE_UNLOCKED_TARGET` | The target is unlocked. |

`observed_only_lag_median_ms_diagnostic` is always labelled as a diagnostic. The shape key holds
K, M, rows, nnz, F, batches, GPU count and slots, so nothing is pooled across K implicitly.

## Output document

- **Fixed fields:**
  - `status`: `AUXILIARY_OBSERVATIONS_PARTIAL` (real) or `SYNTHETIC_AUXILIARY_OBSERVATIONS`;
  - `formal_result`, `calibrated_components`, `frozen` and `model_loadable`: always `false`.
- **`components`:** status words only.
  - `shared_pull.time`: `OBSERVED_GPU_EVENT_SPAN` / `MISSING_EVIDENCE`;
  - `drain_request.time`: `OBSERVED_HOST_REQUEST_RETURN` / `MISSING_EVIDENCE`;
  - `effective_clock.lag`: `FIRST_MATCH_UPPER_BOUND` / `PARTIAL_OR_MISSING` / `MISSING_EVIDENCE`, with the list of
    (shape, gpu, direction) lacking complete observations;
  - every `energy`, `dispatch.*` and `idle.power`: `MISSING_EVIDENCE`.
- **Data sections:** `shared_pull`, `switches`, `per_gpu_trace_occupancy_diagnostic`.
- **`whole_replay_energy_context`:** the raw per-GPU replay counters, labelled as not apportionable.
- **`not_derivable`:** why pull energy, switch energy, incremental dispatch and idle power are `MISSING_EVIDENCE`; legacy
  substitution is `REFUSED`.
- **`inputs`:**
  - the request, validator and approved-runtime bindings, and the reader's own source SHA;
  - per run: the expected and receipt bindings, the tiny-gate reference and receipt SHAs, the structure fingerprint,
    the configuration, the recomputed `evidence_sha256` and the SHA of every file read.

This document is not the `runner/freeze` component package. It never creates `CALIBRATED_COMPONENTS`, an
`auxiliary_windows.csv` or a `clock_diagnostics` document. Mapping its observations into those schemas, and supplying
the missing energy, dispatch and idle sources, are coordinator decisions (see `AUXILIARY_CAPTURE_PLAN.md`).
