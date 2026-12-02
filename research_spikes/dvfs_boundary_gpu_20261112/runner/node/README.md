# Allocated-node check

This block is CPU preparation. `inspect_node.cpp` was compiled on the Lille
frontend; it has **not** been run or queried on a GPU node. The compile and
230 included dependencies are preserved in `frontend_build_34e536046904/`.

`node_preflight.py` defaults to preview. Actual querying requires an active OAR
allocation, a hash-valid compiled-helper binding and a new output path:

```sh
python3 -B node_preflight.py --binding /ABS/build/binding.json \
  --output /ABS/NEW/node.json --gpus 4 --clocks 480 495 1410 --execute
```

The clock list above illustrates the interface; use the complete requested
campaign list. The tool does not set clocks, execute kernels or submit jobs.
CUDA context initialization during capacity queries remains outside timing.

CUDA ordinal is mapped through its actual PCI bus ID to NVML UUID. NVML device
index may differ. The receipt records visible-device count, model, capacity in
bytes, free bytes, SM count, supported clocks, peer capability, environment,
hostname, job ID and an explicit validity interval. A four-device whole A100
SXM4 40GB allocation is required; the selected prefix can be smaller for tiny
tests. Workspace allocation and numerical correctness require the driver and
the sibling evidence gate.

Supported graphics clocks are queried at the maximum **supported** memory
clock, separately recorded as `supported_clocks_memory_mhz`. The observed
memory/core clock snapshot does not prove a memory lock or in-load residency.
Requests are checked for exact support; no frequency is rounded.

The lifetime is a declared maximum, not a grant of node ownership. The process
collector also requires the live scheduler job/hostname/environment and enough
remaining receipt lifetime for its timeout plus cleanup grace. Receipts may
be refreshed on the same active allocation before later processes; never
extend an expired receipt by editing its timestamps.

Tests: 13 synthetic CPU cases, including distinct unset/empty visibility,
mismatched CUDA/NVML indices, missing
allocation, wrong capacity units/model, unsupported clocks and dependency
tampering. Local validation of the returned helper binding only hashes files;
it does not execute the Linux binary on the Mac.
