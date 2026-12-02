# E4 short run on four A100s

This probe checks the cost of enabling phase logging and gives measured durations for sizing the reuse experiment. It uses two existing A100 plan pairs. QR compares the 1410 and 1260 MHz HEFT plans from job 2242983. GCN compares unlocked default with the frozen 1140 MHz choice from job 2245024. `prepare_inputs.py` checks the four CSVs against their original result records and copies the two GCN validators with the inputs.

Each backend first runs both plans with phase logging off and on in verification mode. QR checks the existing numerical residual records. GCN checks all four outputs against the default plan with phase logging off using the existing validator. The runner then times each plan in two paired cycles, off/on and on/off, with one warm-up and one measured replay per process. This is 24 processes across both backends. The pairs show probe variability and instrumentation cost. The job requests 35 minutes on one `chuc` host. The actual runtime and instrumentation impact require a GPU run.

## Prepare and preview locally

From this directory, generate the input directory and preview the fixed probe. The preview checks plan and validator identities without needing binaries or a GPU.

```sh
python3 -B prepare_inputs.py data
python3 -B run_probe.py data prepared_build preview
```

## Build on Lille and run in a `chuc` allocation

Keep `src/`, `src_stream/` and `short_run/` as sibling directories on Lille and include the generated `short_run/data/`. Use a private CUDASTF checkout with the graph executor and clock-controller headers corresponding to these sources.

```sh
module load cuda-toolkit/12.9.1 cmake/4.1.3 ninja/1.13.2
cmake -S . -B prepared_build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCCCL_SOURCE_DIR=/absolute/path/to/verified/cccl
cmake --build prepared_build --target qr_phase_probe gcn_phase_probe -j 2
(cd prepared_build && sha256sum qr_phase_probe gcn_phase_probe > binaries.sha256)
chmod u+x chuc_e4_probe.oar
oarsub -S ./chuc_e4_probe.oar
```

The entry stages the four checked plans and two binaries into node-local storage. It requires a whole-node four-A100 allocation and creates a fresh `results_<OAR_JOB_ID>/`. Raw output and logs are retained per invocation. The pilot sources previously passed object compilation for L40S. The two `sm_80` targets and the actual node environment still require a build and smoke check.

## Read the short-run output

`probe_analysis.json` reports per-pair changes in legacy-window runtime, allocated-GPU counter energy and process wall time. It also records QR restoration and post-window drain and GCN lock/settle and context registration as recurring costs. Warm-up is separate. Per-phase records and their measured edges remain in the original `phases.csv` files. The process wall envelope includes the launcher and teardown, while phase counters end at the last in-process mark. The difference between those times is unclassified.

Use the paired observed delays to size the subsequent persistent-process experiment and retain a flag-off control if the overhead is material. Individual short-phase counter deltas are diagnostic pending an A100 resolution check. The pilot estimates neither offline setup energy nor a full-system break-even point.
