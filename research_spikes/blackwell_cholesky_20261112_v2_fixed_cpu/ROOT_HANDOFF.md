# Codex integration of the Blackwell v2 CPU delivery

This is a separate canonical repair tree. Claude's v1 and v2 directories remain unchanged. The original
`HANDOFF_TO_CODEX.md` is retained as historical delivery context; use this note and `ROOT_INTEGRATION.json` for the
current status and hashes. No GPU run, private sm_120 build, real freeze or job submission was performed here.

## What was accepted

Codex reproduced the original 47-control suite in an isolated canonical copy. Independent read reviews confirmed
the actual cost-file coverage (134 CSV reads covered by 137 bound paths), derived platform fingerprint, same-cut
controls, global per-block physical-plan order, raw iteration coverage and calibration file receipts.

The source v2 directory currently contains 25 unlisted ` 2.*` files under plans: 22 byte-identical copies and three
different generation-record copies. Strict entry rejection is correct. They are preserved in the original directory;
only the exact delivered snapshot files are used in the canonical review/repair copy. Do not weaken the real entry
check to silently ignore unlisted inputs. Details are in the sibling review directory's `canonical_copy.json`.

## Three concrete evidence guards repaired

1. Calibration now compares every task ID, logical symbol and task-to-region mapping with the admitted singleton plan,
   including duplicate/missing/foreign-ID rejection. Previously, swapping POTRF and GEMM region membership retained
   all region counts but changed an accepted POTRF factor from 1.01 to 4.80.
2. Verification now independently computes the fixed FP64 Cholesky bound `gamma_(N+1)` for `N=16*4096`, approximately
   `7.276e-12`. It permits only floating-point serialization variation in the reported threshold; the residual must
   satisfy the independently computed bound. A claimed PASS with backward error 1 and threshold 2 is rejected.
3. Structural mapping excludes only `VERIFY_COPYOUT_*` and exact `VERIFY_PEER_PROBE_A00`. Unknown `VERIFY_*` tasks are
   extras, rather than being silently discarded. Real L40S verification copy-out records remain accepted.

The proposed patch and 16 targeted CPU tests are retained at
`../blackwell_cholesky_20261112_v2_review/proposed_repair/`. The full original suite and the targeted tests are rerun
against this integrated tree; `ROOT_INTEGRATION.json` records their actual exit codes. CPU tests are not GPU evidence.

## Identities and scientific scope

Only `tools/calibrate_chol.py` and `tools/freeze_chol.py` change runtime behavior. `SNAPSHOT.sha256` is regenerated for
this new source identity. The base snapshot/source lists are preserved under `provenance_v2/`. Original plan CSVs,
cost tables, reference, ten-point grid, M=0, five-block schedule and scientific rules do not change. Generation records
retain their v2 scientific identity; this guard-only revision is distinguished by the new source snapshot and root
integration receipt, not by relabelling an old freeze.

## Remaining deployment gates

- Build planned_cholesky for sm_120 from a private immutable executor/header snapshot.
- Enforce the resulting build/source/header dependency binding at entry and re-check it later. The current
  `BUILD_MANIFEST` gate checks the binary SHA only; providing a file with that field is not complete build provenance.
- Deploy a CPU tree matching all generation cost/source/input hashes and the derived Blackwell fingerprint.
- Confirm the granite environment, and perform actual capacity, staged-transfer/copy-source, calibration and
  independent five-block timing checks inside the eventual allocation.

These are the previously declared real-resource gates, not a request for another CPU-only proof of all hardware.
Blackwell resource expansion remains behind the already-submitted SM test and the author-prioritized dynamic
phase-boundary experiment. Claude's next independent assignment is the new implementation-matched boundary profiler;
Codex owns its strict runner/integration and this Blackwell repair tree.
