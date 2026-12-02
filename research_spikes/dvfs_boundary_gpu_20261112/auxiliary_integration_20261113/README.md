# Auxiliary reader joined to the first capture

CPU preparation only. The original `auxiliary/`, evidence validator, driver and
submitted capture snapshot are unchanged. Four targeted checks pass: actual
capture-shaped request → actual evidence/tiny gate → auxiliary reader; changed
raw data rejected; a10-second rounding counterexample; a bounded/ambiguous clock
query example. The delivered30-test suite was not repeated.

## Request constructor

`build_request.py` reads the actual `capture_status.json` layout. It includes
only driver `calibration` and `diagnostic` stages with the capture's exact
`CAPTURED_VALIDATED_NOT_FROZEN` status and hash-bound `evidence.json`. Their
`expected.json` identities must match the caller's approved driver. It preserves
original wrapper/input paths and constructs the auxiliary reader's exact
request schema. It does not certify those runs itself: the reader subsequently
revalidates every file and independent tiny gate.

Default input is a complete `CAPTURED_NOT_FROZEN` capture. Explicit
`--allow-partial` permits already completed diagnostics from a `CAPTURE_FAILED`
capture, with excluded incomplete diagnostic stages recorded in a separate
selection receipt. This is diagnostic reuse, never formal selection or timing.
Synthetic inputs additionally need `--allow-synthetic`. Existing request or
selection files are never overwritten.

## Prospective Lille CPU analysis command

Run from a **separate analysis copy** of the boundary directory containing the
delivered `auxiliary/` and this integration directory. Do not upload analysis
code into the queued immutable capture snapshot. After capture2248600 finishes:

```sh
study=/home/jchen/g5k/boundary_capture_first_20261113_ac3fb560e8a7
snapshot="$study/bundle"
capture="$study/results_2248600"
analysis=/ABS/NEW_ANALYSIS_OUTPUT
python3 -B auxiliary_integration_20261113/build_request.py \
  --capture "$capture" \
  --approved-runtime "$snapshot/artifacts/driver_approved.json" \
  --validator "$snapshot/repo/research_spikes/dvfs_boundary_gpu_20261112/runner/evidence/validate_evidence.py" \
  --output "$analysis/aux_request.json"
request_sha=$(sha256sum "$analysis/aux_request.json" | cut -d' ' -f1)
python3 -B auxiliary/read_auxiliary.py "$analysis/aux_request.json" \
  --request-sha256 "$request_sha" --out "$analysis/observations.json"
```

These are later CPU-only commands; no actual capture output was read during
this implementation. Source52d89838/binary5bd6eaae remain caller-bound through
the existing approval document, with no hardcoded acceptance pair.

## Timestamp precision: observation and possible acceptance blocker

The driver's switch writer prints six significant digits. The reader reports
`timestamp_quantum_ms`, but its existing `lag_upper_bound_ms` subtracts the
rounded return as if exact. A conservative relative bound is:

```
query_end - (printed_return - return_quantum/2)
```

Also, a query is **certainly** post-return only if its start is at least
`printed_return + return_quantum/2`; a query before the rounded next-request
time may need the corresponding lower-bound check. `timestamp_precision.py`
provides these intervals, keeps the nominal value, and marks ambiguous queries.
It does not change original observations, select another matching sample or
claim instantaneous application/residency. Sub-quantum lag is unresolved.

There is one concrete possible validator false rejection, independent of a
claim about physical lag: real start10000.04ms, return10008.06ms and cost8.02ms
print as10000,10008.1,8.02. The existing validator permits only
`5e-6 * max(start,return,cost)` ≈0.05004ms residual; these valid rounded numbers
have0.08ms residual. Endpoint rounding intervals overlap the cost interval.

No queued source or original validator was changed. If actual capture evidence
hits this case, preserve it and the failed record, make an explicit CPU
timestamp-parser amendment with its new source hash, and write new acceptance
evidence in a separate analysis tree. Do not rerun the GPU merely to hide a
format-precision issue or rewrite the original capture's record.

No other capture/reader interface blocker was found in the bounded check.
