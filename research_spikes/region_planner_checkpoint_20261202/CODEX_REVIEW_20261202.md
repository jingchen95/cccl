# Codex review of the 2026-12-02 checkpoint

## Scope decisions

- Keep the source, run scripts, frozen inputs and compact evidence for E1, E3, E4, Boundary and Blackwell on the checkpoint branch. Retain the shared dependencies needed by these campaigns in the same checkpoint. The three modified tracked source files are pinned to their build evidence. Leave the other nine worktree modifications out.
- Preserve the Boundary source files in their recorded locations. The authoritative execution overlay is `boundary_2254495_deployed/`, with the full runtime in the archive and its file identities in `RUNTIME_FULL.sha256`. The archived `d1a9129b` graph header is the build input for Boundary and the E4 GCN probe. Neither of the two driver sources calls `set_peer_copy_mode` or `peer_copy_infos` directly.
- Include `planned_gcn_stf/gcn_run_contract.py` and `planned_gcn_stf/compare_checksums.py`. They were missing from the proposed list. Both match the hashes in the E4 measurement's input receipt.
- Keep DEFT-R's overlay and dependency hashes in Git. Its external DEFT source tree, historical or superseded runs, raw traces, and executables belong to the separate archive. The L40S `39294236` binary is the exact executable used in the archived run. The later rebuild has a different hash, so use the archived binary for exact replay. The recorded absolute deployment paths still require the corresponding archive and cluster environment.
- All 17 top-level objects in the local archive passed their SHA-256 checks. The archived and subsequently fetched Boundary result summaries have matching hashes. The local watcher reached `TERMINAL_EVIDENCE_FETCHED` at 19:56 CET and no restart is needed.

## Git candidate review

The explicit staging list is `inventory/REVIEWED_COMMIT_LIST.txt` (2,053 paths). It adds the missing E4 dependencies, exact Boundary overlay, build and archive checksums, and the Blackwell copy-source and Boundary startup receipts. Transient watcher logs and PID files are excluded. The candidate byte identities match the reviewed files. E4 input generation and the reuse preview pass from a clean export of the staged candidate.

The repository hooks ran in a disposable checkout. TruffleHog's eight findings resolve to Python test method identifiers or their test-log entries. The hooks reported formatting and lint failures on the existing sources and evidence. The unrelated `mypy` hook requires a newer Python than the host's Python 3.9. The checkpoint preserves the recorded bytes and carries no CI-ready claim.

## Results review

**Boundary OAR 2254495, A100.** The node completed all five blocks and validated 330 runs. Rerunning the deployed analysis on the Lille frontend reproduced the archived JSON and observations CSV byte for byte. The primary comparison uses 5% slack and zero prediction margin.

| Phase length | Frozen comparison | Hardware outcome |
|---|---|---|
| K=8 | The portfolio selected 1290 MHz static. The dynamic group had no predicted-feasible choice. | Static met 5/5 paired deadlines. The retained dynamic diagnostic exceeded the median deadline by 25.55% and missed all five paired deadlines. |
| K=16 | The portfolio selected 1290 MHz static. Its dynamic alternative used 1275/1410 MHz. | Both met 5/5 paired deadlines. The dynamic alternative used 13.06% more energy than static. |
| K=32 | The portfolio selected 990/1365 MHz dynamic. The frozen static choice used 1290 MHz. | Both met 5/5 paired deadlines. Dynamic used 3.24% less energy, with a pointwise paired 95% bootstrap interval of 1.88--4.90%. The frozen static choice was also the lowest-energy feasible static plan among the timed K=32 plans. |

At K=32 the 1170 MHz same-cut mean-clock control used less energy but exceeded the median deadline by 4.86% and missed all five paired deadlines. The K=32 result establishes an advantage against the declared feasible static pool at that operating point. The experiment sampled three phase lengths on one A100 workload. The analyzer's `formal_result` and `winner_declared` fields are always false by design. `TIMING_ANALYSIS_COMPLETE`, five blocks and 330 validated runs establish completion of the planned empirical comparison.

**Blackwell OAR 7113580, Cholesky.** The second launch resolved the driver library, completed each declared step, and produced five blocks of seven physical plans with zero integrity problems. The original analyzer reproduced the report byte for byte on the Nancy frontend. At 5%, 10% and 15% slack, the frozen choices were strictly feasible in 5/5 paired blocks and saved 2.57%, 4.53% and 4.53% versus the 2430 MHz two-GPU HEFT reference. At 15%, the same-cut mean/static control was feasible and used less energy than the frozen choice. The tight-slack same-cut static controls on the ten-point grid resolve to 2430 MHz. The experiment covers this two-GPU staged configuration without establishing superiority over a finer static grid.
