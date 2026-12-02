# Auxiliary evidence reader: handoff to Codex

Date: 2026-11-13. Task: `research_spikes/CLAUDE_BOUNDARY_AUXILIARY_TASK_20261113.txt`.

**Status: `CPU_READER_SYNTHETIC_TESTED`.**

- The reader's output status is `AUXILIARY_OBSERVATIONS_PARTIAL` for real runs and `SYNTHETIC_AUXILIARY_OBSERVATIONS`
  for fixtures. `formal_result`, `calibrated_components`, `frozen` and `model_loadable` are always false.
- **Not done:**
  - no upload, compile, application run, GPU query or job submission;
  - no write outside `auxiliary/`. The following are unchanged: `executor/` (52d89838…, aeec63e9…), `profiler/`,
    `runner/` (`validate_evidence.py` f5245636…), `profiler_integration_20261113/`, the shared simulator, the master
    table, CRITERIA and the paper.

## Delivered

| Path | Content |
|---|---|
| `read_auxiliary.py` | Reader, API and CLI. |
| `INTERFACE.md` | Request schema, gate, extraction rules, groups, output schema. |
| `AUXILIARY_CAPTURE_PLAN.md` | Item 5: what one allocation can give now, and what needs a probe or a declared assumption. |
| `tests/fixtures.py`, `tests/test_read_auxiliary.py` | 30 CPU tests on SYNTHETIC fixtures; log in `tests/cpu_tests.log`. |
| `CPU_VALIDATION.json`, `SOURCE_MANIFEST.json` | Test receipt and the hashes of every file here. |

## How it works (items 1–3)

**Request.** Codex writes a request JSON naming:

- the validator module and the approved runtime document, each as `{path, sha256}`;
- per run: the wrapper directory, its expected document and its stored `VALID_RUN_EVIDENCE` receipt.

The request's own SHA is passed separately.

**Driver identity.** It comes only from the approved document. Nothing is hard-coded, so another build STOPs instead of
inheriting measurements. A check confirmed that the real `frontend_build_f17d07cdee27/runtime_bundle/approved_runtime.json`
loads as 52d89838 / 5bd6eaae.

**Receipts are not trusted.**

- A FAIL receipt stops the reader, even when the CSV files look valid.
- `validate_run` is re-run on the actual files, including the independent tiny gate recomputed from the dump bytes. The
  result must be `VALID_RUN_EVIDENCE` with `VALID_TINY_REFERENCE_GATE` and must equal the stored receipt exactly.
- Every CSV is read once as bytes, and its SHA must equal the recomputed evidence hash. Extraction uses only those
  bytes.
- Only `calibration` and `diagnostic` stages are read; `verification` and `timing` are refused.

**Pulls.**

- One `shared_pull` span per GPU × iteration is required. Missing, duplicate, wrong-identity and wrong-iteration rows
  STOP, as do non-finite or inverted times.
- GPU0 is recorded as `gpu0_home_no_copy`: 0 bytes, with its zero-length span kept.
- The pull clock is that GPU's initial plan clock.
- Durations come from one GPU's own events. Window-position brackets use only that GPU's own origin.
- Values are never summed or subtracted across GPUs. Groups give every value, the median and the scope; warm-ups are
  listed but excluded.

**Switches and the effective clock.**

- Per GPU, the up and down NVML request/return durations are kept, together with request and return timestamps.
- The first query of the same GPU that starts at or after the return, ends before that GPU's next request and inside
  the window, and is within ±15 MHz gives the bracket `lag_upper_bound_ms`, labelled as an upper bound.
- With no match the status is `NOT_OBSERVED` and the lag null, never 0.
- Queries overlapping the request, queries after the window end, and non-matching queries before or after the match
  are listed as diagnostics.
- Another GPU's samples or origin are refused with "cross-GPU clock combination refused".

## Not derivable (item 4)

Pull energy, switch energy, incremental dispatch and idle power are reported as `MISSING_EVIDENCE`, each with its
reason. Legacy substitution is `REFUSED`; the old 9.1 ms / 544 mJ and `energy_scale` values are never read.

**Traced gaps.** They are reported only as `GAPS_NOT_DISPATCH`. The sum, union and first-to-last values are kept
separate.

**Replay energy.** Whole-replay per-GPU counters appear only as non-apportionable context.

**Freeze package.** The reader never writes the `runner/freeze` package or its `auxiliary_windows.csv` /
`clock_diagnostics`.

## Tests (item 6)

30 tests, all OK, run with `python3 -B -W error::ResourceWarning -m unittest discover -s auxiliary/tests -p 'test_*.py'`
under Python 3.9.6.

**Accepted paths:**

- a complete synthetic run, with `MISSING_EVIDENCE` components;
- GPU0 no-copy zero spans;
- four GPUs reported per GPU;
- full input hashes;
- the first-match bracket;
- NOT_OBSERVED never being 0 lag;
- a static plan with missing directions;
- an untraced diagnostic run without pulls;
- an unlocked target;
- post-window samples;
- two runs pooled by shape.

**STOP controls:**

| Group | Controls |
|---|---|
| Identity and scope | wrong approved identity; real request reading synthetic runs; missing tiny gate; verification or timing stage |
| Receipts | FAIL receipt with valid-looking CSV files; VALID receipt but a failed wrapper; stale receipt after a file change; receipt, request or validator hash change; edited tiny-gate receipt |
| End to end | missing pull; missing down switch |
| Reader level (does not rely on the validator) | duplicate, missing or wrong-task pull; wrong iteration; warm-up flag; NaN or inverted span; missing, duplicate, wrong-task or foreign-iteration switch; inf or inverted switch; inverted, non-monotonic or NaN clock query; inverted origin; duplicate, missing or NaN raw window |
| Clock domains | GPU0 does not borrow GPU1's matching samples; a direct cross-GPU search STOPs |
| CLI | writes a new file; refuses to overwrite; exit 3 writes nothing |

## Interface findings for the driver owner (no change made)

1. **Timestamp precision.** `switches.csv` uses the stream's default six significant digits, while `clock_samples.csv`
   uses 17. Request start and return therefore lose resolution as the replay grows: 0.01 ms beyond 1 s, 0.1 ms beyond
   10 s. Each record carries `timestamp_quantum_ms`. Lags smaller than that quantum are not resolved.
2. **Unbracketed return reading.** `observed_mhz` in `switches.csv` is read after the return timestamp without a
   bracket. It is kept only as a diagnostic.
3. **Sampler cadence.** The sampler queries GPUs 0–3 in turn, then waits `clock_sample_ms`. The effective per-GPU
   period is the interval plus four query times, and that sets the lag bound's resolution.
4. **Pull start includes submission.** The pull start event is recorded after token acquisition. The window-start
   bracket therefore includes submission latency, while the span itself excludes it.

## Still needed (GPU, in Codex's allocation)

- A real calibration-stage wrapper with trace, clocks and sampling on, plus its tiny gate and stored receipt; then run
  the reader.
- The sources listed in `AUXILIARY_CAPTURE_PLAN.md` section 2 (idle, control energy, dispatch, pull energy and pull per
  clock), or declared assumptions for them. Until then the package stays blocked, as `runner/freeze` requires.

## H100

4259873 was still `Waiting` at the 09:22 CET poll on 2026-11-13. The watcher keeps polling and only fetches. No
resubmission or queue change was made.

Writing in this block stops here.
