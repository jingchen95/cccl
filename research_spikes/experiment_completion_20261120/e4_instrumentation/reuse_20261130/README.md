# E4 reuse measurement, OAR 2254496

One four-A100 host on Lille, with a one-hour walltime limit. The job excludes chuc-6, the Boundary reservation host. The short-run binaries and four plans retain their pilot identities. The updated runner reproduces the original phase summaries on the 12 archived phase logs. Its ten-replay aggregation and two-block summary were checked with synthetic repeated phase rows. The new job uses the original numerical checks on the node before timing.

QR compares the 1410 and 1260 MHz HEFT plans. GCN compares unlocked default with the frozen 1140 MHz choice. Each plan runs once per block with each of two repetition counts, 1 and 10 measured executions in a persistent process, after a single warm-up. Two blocks reverse both plan and repetition-count order. The design has 8 verification processes and 16 timing processes.

The runner records phase-level startup, warm-up, recurring work, and cleanup, together with the legacy GPU measurement window and process wall time. It reports allocated-GPU counter energy summed across logged phases, with short-phase energy treated as diagnostic. CPU, offline setup, and energy outside the logged process phases are outside the measurement.

The scheduler receipt is `submission.json`. The local watcher queries the job and retrieves raw data and `reuse_analysis.json` on termination.

## Result

2254496 completed on chuc-7. The local recheck reproduced the eight groups from 16 timed processes and the original phase logs. For ten measured replays per process, QR setup took 19.52–19.57 s and work outside the original window averaged 91–126 ms per replay. GCN setup took about 0.98 s and the corresponding recurring overhead was 187–253 ms. Relative to their own references, the lower-clock plans saved 18.3% and 29.7%, respectively, on total GPU energy across the logged phases, including one warm-up. The paper reports the two paired blocks and these measurement boundaries in §5.5 and Appendix E.
