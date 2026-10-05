# CUDASTF S4 L4 node sweep

Date: 2026-08-21

## Conclusion

**Classification: A — NODE-SPECIFIC.** More precisely, the failure is specific
to a subset of L4 nodes, not only to the original `callisto` GPU pair:

- `callisto`: 5/5 sweep runs failed across physical pairs 2-3, 4-5, and 6-7.
- `io`: 7/7 runs failed across all four physical pairs.
- `ganymede`: 3/3 runs passed across physical pairs 0-1 and 2-3.
- `europa`: 2/2 runs passed on physical pair 1-2.

This rules out a failure limited to `callisto` pair 2-3. It also rules out an
L4-general failure: two independent L4 nodes passed repeated runs. All tested
pairs have the same `NODE` topology class, report CUDA peer access in both
directions, and report `OK` for `nvidia-smi topo -p2p r/w`; therefore the data
do not support classification B as a topology-class correlation.

No identical node/pair changed between PASS and FAIL, so classification D is
not supported. The failure *value* did vary on failing nodes: every failing
stream control produced `-2`, while one-shot/P0 produced either `-2` or `0`.

## Experimental invariants

No CUDASTF core, workload source, placement logic, problem size, or validation
logic was changed. The sweep added only
`scripts/minerva_l4_s4_sweep.sbatch`, a thin wrapper around the existing
`system_probe` and `s4_placement_variants` executables.

- CCCL commit: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4`
- CCCL describe: `v3.6.0.dev-200-gd10a88a94`
- Existing build: Release, CUDA architecture 89
- NVCC: CUDA 12.4, V12.4.131
- Host compiler: GCC 13.3.0
- NVIDIA driver: 595.71.05
- S4 repetitions: 20
- CUDA logical devices: 0 and 1 within every two-GPU allocation

Every run recorded `git rev-parse HEAD` and `git status --short` before invoking
the executables. All 17 records contain the same commit and the same expected
isolated-checkout status:

```text
?? .minerva-tools/
?? research_spikes/
```

The pre-existing `callisto` reference
`results/run_20260821T125537Z` used the same commit and build metadata. It
failed on physical GPUs 2-3, with `-2` from stream, one-shot, and P0.

## Node availability

The live cluster snapshot was taken at `2026-08-21T13:30:03Z` using `sinfo`,
`squeue`, and `scontrol show node`.

| Node | L4 GPUs | Initial state | Initial allocated L4 GPUs | Partitions | Tested |
|---|---:|---|---:|---|---|
| callisto | 8 | MIXED | 2 | short, long, debug | Yes, reference plus three physical pairs |
| europa | 8 | MIXED | 1 | short, long, debug | Yes, one physical pair twice |
| ganymede | 8 | IDLE | 0 | short, long, debug | Yes, two physical pairs |
| io | 8 | IDLE | 0 | short, long | Yes, all four physical pairs |

No L4 node was drained, down, or reserved. `ganymede`, `io`, and `europa` were
the available alternative L4 nodes; all three were tested. The full snapshots
are in `results/l4_node_sweep/cluster_state_before.txt` and
`cluster_state_after.txt`.

## Results by physical pair

`PASS` in the replayable column means both P0 and P1 coexisted, replayed, and
validated. On a failing run, the unchanged executable validates P0 first and
returns before P1 validation; those cells are therefore reported as
`FAIL (P0; P1 not reached)`, not as evidence about P1 output.

| Node | Physical GPUs | PCI bus IDs | Runs | Topology | P2P reported | stream_ctx | one-shot | replayable | Failure signature |
|---|---|---|---:|---|---|---|---|---|---|
| callisto | 2-3 | 4A:00.0 / 61:00.0 | 3 sweep + reference | NODE | CUDA YES both ways; r/w OK | FAIL | FAIL | FAIL (P0; P1 not reached) | all three paths `-2` |
| callisto | 4-5 | A0:00.0 / B5:00.0 | 1 | NODE | CUDA YES both ways; r/w OK | FAIL | FAIL | FAIL (P0; P1 not reached) | stream `-2`; one-shot/P0 `0` |
| callisto | 6-7 | CA:00.0 / E1:00.0 | 1 | NODE | CUDA YES both ways; r/w OK | FAIL | FAIL | FAIL (P0; P1 not reached) | stream `-2`; one-shot/P0 `0` |
| europa | 1-2 | 37:00.0 / 4A:00.0 | 2 | NODE | CUDA YES both ways; r/w OK | PASS | PASS | PASS | none |
| ganymede | 0-1 | 0D:00.0 / 37:00.0 | 2 | NODE | CUDA YES both ways; r/w OK | PASS | PASS | PASS | none |
| ganymede | 2-3 | 4A:00.0 / 61:00.0 | 1 | NODE | CUDA YES both ways; r/w OK | PASS | PASS | PASS | none |
| io | 0-1 | 0D:00.0 / 37:00.0 | 3 | NODE | CUDA YES both ways; r/w OK | FAIL | FAIL | FAIL (P0; P1 not reached) | stream always `-2`; one-shot/P0 `0` once, `-2` twice |
| io | 2-3 | 4A:00.0 / 61:00.0 | 2 | NODE | CUDA YES both ways; r/w OK | FAIL | FAIL | FAIL (P0; P1 not reached) | stream always `-2`; one-shot/P0 `0` once, `-2` once |
| io | 4-5 | A0:00.0 / B5:00.0 | 1 | NODE | CUDA YES both ways; r/w OK | FAIL | FAIL | FAIL (P0; P1 not reached) | stream `-2`; one-shot/P0 `0` |
| io | 6-7 | CA:00.0 / E1:00.0 | 1 | NODE | CUDA YES both ways; r/w OK | FAIL | FAIL | FAIL (P0; P1 not reached) | stream `-2`; one-shot/P0 `0` |

The exact per-run rows, including Slurm job IDs, are in
`results/l4_node_sweep/sweep_summary.csv`. Slurm jobs 254630 through 254646
all completed successfully at the wrapper level. The internal S4 exit code and
status are preserved separately in each run's `run_status.csv`.

## Validation details

For every failing stream, one-shot, and P0 value file:

- all 256 host-visible X, Y, and Z values are correct after finalization;
- all 256 output values are uniformly the reported failure value (`-2` or `0`);
- the expected output starts at 6 and follows the unchanged workload formula;
- S4 stdout/stderr and both P0/P1 DOT files are preserved.

The exact original `T4 = -2` signature reproduced on all failing-node stream
controls, on every `callisto` 2-3 run, and on repeated `io` 0-1/2-3 runs. It
did not reproduce identically in every one-shot/P0 failure: some of those runs
returned uniform zero instead. This is a failure-signature variation, but not
a PASS/FAIL variation.

`placement_variants.csv` exists for passing runs. On failing runs the existing
S4 executable returns during P0 validation before it reaches the statement
that emits that CSV. The wrapper intentionally did not alter this behavior;
the absence is recorded in each failing run's `manifest.txt`, while requested
and observed placement evidence remains available in the DOT, system probe,
logical/physical mapping, and S4 logs.

## Interpretation boundaries

The evidence supports only the scope statement: the S4 failure is stable on
`callisto` and `io`, stable as a pass on `ganymede` and `europa`, and is not
explained by the coarse topology/P2P capability reports collected here. It
does not establish whether the cause is CUDASTF, the CUDA driver/runtime,
host PCIe/IOMMU configuration, or lower-level peer data movement.

## Next smallest isolation experiment (not implemented)

Use a standalone raw CUDA control on the same recorded pairs, with no CUDASTF:

1. Allocate 256-element source buffers on logical device 0 and destination
   buffers on logical device 1; fill the source buffers with deterministic Y
   and Z values.
2. Call `cudaDeviceEnablePeerAccess` where applicable, perform explicit
   `cudaMemcpyPeerAsync` copies from device 0 to device 1 on raw CUDA streams,
   synchronize, and validate the copied buffers byte-for-byte on the host.
3. If the copies pass, launch the existing-equivalent T4 kernel directly on
   device 1 and validate its output. Repeat in the reverse direction.
4. Run first on one failing pair (`callisto` 2-3 or `io` 0-1) and one passing
   pair (`ganymede` 0-1), using the same CUDA 12.4 environment. Only if raw
   streams pass should a second phase put the identical raw operations into a
   CUDA graph.

A raw peer-copy failure would move the boundary below CUDASTF. A raw control
pass with the unchanged S4 failure would isolate the next investigation to
CUDASTF's multi-device data movement or synchronization path. No such control
was added or run during this sweep.

## Evidence layout

Every `results/l4_node_sweep/<timestamp>_<hostname>_<physical_pair>/` directory
contains:

- `environment.txt`, including commit/status, toolchain, Slurm allocation,
  `CUDA_VISIBLE_DEVICES`, and `nvidia-smi -L`/GPU UUIDs;
- `logical_physical_map.csv`, including logical IDs, physical NVIDIA indices,
  PCI bus IDs, UUIDs, and model;
- `topology.txt`, including `topo -m` and P2P read/write matrices;
- `system_probe.txt`, including CUDA-visible properties and peer-access flags;
- independent S4 stdout/stderr, `summary.jsonl`, `run_status.csv`, DOT files,
  and validation CSV files.

