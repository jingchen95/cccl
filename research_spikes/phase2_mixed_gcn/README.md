# Mixed-size GCN stream panel

Fixed design before scoring. The two cohorts follow workloads.gcn_mixed(seed=7) and its 2M/d16 equal control. This is a generated inference proxy with existing operator shapes, not a sampled production trace. Each uses four whole devices, two local slots per device, a single lane, batch-major submission, GPU0 shared home and batch-reset inside every replay. Same three-layer FP32 computation for every assignment. No artificial slowdowns.

Compare RR, input-order batch EFT, balanced longest-first with deterministic single moves and swaps, shape-grouped locality, and two vector-conditioned rebalances. Every retained mapping admits every uniform and static vector. Canonicalize GPU labels by first appearance and carry clocks through that permutation. The solver tries the full 15 MHz lattice of uniform clocks and a shared menu of downward offsets. Hardware sampled frontier per mapping includes anchors, each slack's model-optimal uniform and both adjacent ticks when present, and every nonuniform vector. No hardware-guided narrowing. Compare across the union of placements. Reference is batch EFT at 1410 MHz within each cohort. Primary +1%, sensitivities +0% and +5%, zero margin. Pilot never changes this design.

## Reproduce locally

From this directory use Python 3.9+ (standard library) and POSIX patch. Use new paths.
The built-in fixture is fabricated for software checks. It is rejected by the hardware path.

```sh
python3 -m unittest -v test_panel
dest=$(mktemp -d)
sha=$(python3 campaign.py prepare "$dest/fixture")
python3 campaign.py preview "$dest/fixture" --sha "$sha" > "$dest/preview.json"
python3 -c 'import json,sys; assert json.load(open(sys.argv[1])) == json.load(open("sample.json"))' "$dest/preview.json"
python3 build.py "$dest/source"
```

For a prior-based freeze, provide the compact operator JSON via `prepare DIR --prior FILE`.
To reconstruct that JSON from a local worker archive, use `python3 campaign.py extract WORKERS > prior.json`.
Extraction retains 8 requested frequencies within the modeled domain for each of 5 operators,
using medians of latency rows and per-operation counter energy rows. The digest covers sorted
file names and hashes. Do not mix in other widths, other accelerators or replay corrections.
The output digest of prepare pins the profile, design, code, cohort inputs, choices, full model
panel, CSV hashes and block orders. Preview replays generation and validates sampled CSVs
with the checkpoint contract. A plan with two identical families counts once. Per-plan hashes
also bind the exact mapping, slot order and requested frequencies.

## Execution and analysis

The SHA-checked patch applies to a copy of the E4 driver, never to the original.
Each active shape has its own CSR descriptors, dimensioned from the CSV. Two alternating
slots per GPU each provide maximum-size H, T and Hout buffers. Every task has the data
dependencies of the base driver. The SpMM scratch index is the global slot. The prologue
pulls all graphs and W regardless of placement. Grouping by shape can influence reuse,
but makes no promise of reduced transfers. SGEMM computes W-transpose times T-transpose in
column-major notation, matching row-major SpMM on both sides. Indexed reads follow the same
layout. Every active batch gets a deterministic fresh H0 on every forward.

The FP64 reference computes A cubed times H0 times W cubed. It groups input rows by residue
modulo 251 and enumerates all three sparse hops for each requested row. Each CSR lane permutes
rows, so the global first moment is independently computable as well. Check all tiny outputs
and 64 indexed values per full-size batch (relative 3e-5, absolute 1e-12), the sum (relative
1e-4) and replay consistency of sum of squares (relative 1e-5). The small CPU test separately
multiplies literal alternating sparse/dense layers. Full-size verification is sampled.

For a **separately approved** exclusive four-device run on a supported Linux CUDA 12.9
installation with NVML clock permissions, compile via `python3 build.py BUILD --compile`
(new directory). Use exactly the approved prior freeze and the compiled directory.
The hardware-only entry is `python3 campaign.py execute DIR --sha SHA --build BUILD --approved-gpu-and-clocks`.
It queries supported graphics clocks at the highest memory clock, then runs the entire fixed
sequence, including verification for every sampled configuration and a variance pilot on each
reference. An unavailable clock, failed job or bad evidence stops the panel. No substitutions.
The driver changes and resets application GPU locks. No scheduler commands are included.
Offline replay of the analysis uses `python3 campaign.py analyze DIR --sha SHA`. Preserve
the full runs directory, including order, receipt, raw records and sidecars.

The full-size windows require four distinct devices in stable order, positive counter deltas,
zero switches, at least ten in-window clock samples per device with gaps at most 100 ms and
at least 90% within 15 MHz of request. Residency is the fraction of samples. Tiny correctness
windows can be shorter than a poll or counter update. Time and four-GPU energy include the
prologue, reset, task execution and final synchronization. Context setup, allocation, initial
lock and stabilization, warmup and verification are outside confirmatory windows. Counter
reads bracket the synchronized work, with slight skew across devices.

## Interpretation

CPU predictions use sequential per-device operator sums, 0.2 ms per task and 112 W for
overhead and idle gaps up to the longest device time. Interpolate within shape only.
The historical GEMM profile has different physical layout and potentially different math
mode. Treat its transfer to this row-major FP32 path as an uncalibrated proxy. Reset, pulls,
host submission and contention or overlap are unmodeled. No error bound is assumed.
After the initial menu was scored, a separate sensitivity arm was added before hardware.
It enumerates possible makespans, independently minimizing energy minus idle credit on each
device within each cap. It crosses the resulting nominees with every mapping. These extra
vectors enter only the expanded comparison. Uniform controls are common to both comparisons.

Opportunity compares the lowest median joules among strictly feasible sampled configurations
with the best feasible uniform across placements. Report the nonuniform-only comparison too,
since the inclusive family can always fall back to uniform. Selection scores the precomputed
choices against held-out blocks. Report late picks without savings. Times include nearest-rank
P95 (maximum of five) and paired block decisions. Count each configuration once regardless of
the number of aliases. Model and measurement optima cover different finite grids.

For acquisition compare against selecting uniform on the same curves and against a direct
uniform tune (one probe per sampled uniform, no model). Use the cheaper credible complete
alternative at each reuse count, accounting for shared costs once. Estimate payback only
for adequate, matched setup data using ceil(extra setup J / strict per-forward saving J).
For each alternative require positive savings, and use the larger crossing to beat both.
Diagnostic replay sums exclude process setup and warmups. They cannot establish payback.
Reset is inside each replay, never charged twice. Missing costs remain UNKNOWN.
