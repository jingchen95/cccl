# Phase 3B Cholesky port audit

Date: 2026-08-23  
CCCL commit: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4`

This audit records the pre-port state and the subsequent mandatory capture smoke test.

## Source inventory

The exact C++ example in this checkout is:

- `cudax/examples/stf/linear_algebra/07-cholesky.cu`

It is registered by `cudax/examples/stf/CMakeLists.txt`. Nearby copies/tests are:

- `cudax/test/stf/examples/07-cholesky-redux.cu`
- `cudax/test/stf/examples/07-cholesky-unified.cu`
- `cudax/test/stf/gnu/07-cholesky.cpp`
- `python/cuda_stf/tests/stf/examples/cholesky.py`

The production example and the C++ tests use `stream_ctx`. The unified test contains a commented `graph_ctx` alias, but selects `stream_ctx`; therefore it is not evidence that Cholesky currently works with CUDA Graphs.

## Existing algorithm and logical data

`matrix<double>` stores tiled host data in registered pinned memory. Each lower-triangular tile of the symmetric matrix is a distinct CUDASTF `logical_data<slice<double, 2>>`. CUDASTF remains responsible for allocation, instances, dependency discovery, coherence, and transfers. The current block-cyclic preferred device is only a requested task placement.

`PDPOTRF` submits the standard lower tiled Cholesky loop. For `ntiles = 4`, the actual loop nests produce:

| Task type | Count | Operation |
|---|---:|---|
| POTRF (`DPOTRF`) | 4 | Diagonal tile factorization with `cusolverDnDpotrf` |
| TRSM (`DTRSM`) | 6 | Panel triangular solve with `cublasDtrsm` |
| SYRK (`DSYRK`) | 6 | Diagonal trailing update with `cublasDsyrk` |
| GEMM (`DGEMM`) | 4 | Off-diagonal trailing update with `cublasDgemm` |
| Total | 20 | Retained logical task DAG |

The count follows the implementation, not an assumed graph: for iteration `K`, it submits one POTRF, `3-K` TRSMs, `3-K` SYRKs, and `(3-K)(2-K)/2` GEMMs.

POTRF declares its cuSOLVER workspace and `devInfo` as CUDASTF logical data. `cusolverDnDpotrf_bufferSize` runs during submission, outside the task body. Each task body receives its CUDA stream, binds the matching library handle to that stream, then enqueues the library operation.

The example verifies more than factorization alone: after POTRF it solves `A X = B` using the factor, forms `Aref X - B`, and requires `||Aref X - B|| / ||B|| < 0.01`. Phase 3B will retain a numerical factorization check but keep initialization and verification outside the measured 20-task region DAG.

## CUDA Graph compatibility assessment

The planned path materializes every stream-signature logical task by beginning stream capture, invoking the task body, ending capture, and inserting the captured graph as a child node of the region graph. This makes library initialization during capture unsafe and makes capture support of each library call a hard requirement.

| Task type | Pre-port assessment | Reason / required action |
|---|---|---|
| GEMM | Expected compatible | NVIDIA documents that cuBLAS routines are capturable in most situations. Pre-create handles and keep host pointer-mode scalar values alive through capture. |
| TRSM | Expected compatible | Same cuBLAS capture path; no host output or explicit allocation in the task body. |
| SYRK | Expected compatible | Same cuBLAS capture path; no host output or explicit allocation in the task body. |
| POTRF | Compatible on the Phase 3B platform | The cuSOLVER documentation available for this toolkit does not make the same general CUDA Graph capture guarantee, so compatibility was established by the L40S smoke test below. |

The [cuBLAS CUDA Graph section](https://docs.nvidia.com/cuda/cublas/index.html#cuda-graphs-support) says most routines can be captured, with exceptions including host-output synchronization and some child-graph memory-node cases. The current GEMM/TRSM/SYRK calls have neither host outputs nor explicit allocations. The explicit cuSOLVER workspace is already outside the POTRF task body, which is the smallest viable structure, but only the hardware smoke test can close that compatibility question.

Smallest planned adaptation:

1. Make the Cholesky submission functions accept a context instead of using the global `stream_ctx`.
2. Preserve the four task bodies and their `logical_data` dependencies.
3. Pre-create one cuBLAS and one cuSOLVER handle per participating CUDA device before region materialization; never lazily initialize a library during capture.
4. Let the Phase 2 planner override the legacy block-cyclic requested places.
5. Materialize the retained 20-task DAG as independent regions and execute it with `region_dag_executor`.
6. Keep the capture smoke test as a platform gate; if another toolkit rejects legacy `cusolverDnDpotrf`, report that platform as unsupported rather than silently changing the algorithm.

### Capture smoke-test result

`test/cholesky_graph_capture_smoke.cu` was built with CUDA 12.4.131 for `sm_89` and run on Neptune L40S GPU 0. For each of GEMM, SYRK, TRSM, and POTRF it:

1. initialized library handles and all allocations before capture;
2. captured the library call on a non-blocking stream;
3. inserted the captured graph as a child of a parent CUDA Graph;
4. instantiated and launched the parent graph; and
5. synchronized successfully.

All four operations reported `CAPTURE_PASS`; POTRF also returned `devInfo = 0`. The final marker was `CHOLESKY_GRAPH_CAPTURE_SMOKE_PASS`.

## Measurement and hardware preflight

Read-only inspection on `neptune` found four idle NVIDIA L40S GPUs, driver `595.71.05`, each with 46,068 MiB. Their UUIDs and PCI IDs are:

| CUDA/NVML index | UUID | PCI bus ID |
|---:|---|---|
| 0 | `GPU-35fd1bf9-5849-1263-ccc4-a5ccc837400f` | `00000000:4A:00.0` |
| 1 | `GPU-a59fb458-a10d-49e3-c7e2-39daba72a66d` | `00000000:61:00.0` |
| 2 | `GPU-ebc2e033-0d59-2451-884a-dfd75a4915e5` | `00000000:CA:00.0` |
| 3 | `GPU-5dbe54b5-dc6b-9e84-5431-1900a995efdc` | `00000000:E1:00.0` |

All four report one 9001 MHz memory clock and supported graphics clocks from 210 through 2520 MHz in 15 MHz steps. The Phase 3B sweep will select ten members of that queried set, including both endpoints; it will not alter memory clocks.

`nvmlDeviceGetTotalEnergyConsumption` succeeded on all four GPUs. NVIDIA defines this counter as cumulative millijoules since driver load ([NVML device queries](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html)); field unit definition [here](https://docs.nvidia.com/deploy/nvml-api/group__nvmlFieldValueEnums.html)). Short tasks will therefore be measured in synchronized repeated batches of approximately 0.5 seconds or longer, not inferred from instantaneous power. GPU clocks will be set/reset with `nvmlDeviceSetGpuLockedClocks` / `nvmlDeviceResetGpuLockedClocks`; the [NVML command documentation](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceCommands.html) confirms the API and root requirement.

## Audit decision

The existing application is suitable for a localized planned-runtime port. All four original task bodies passed the L40S child-graph capture gate after eager handle initialization, so no algorithm or library substitution is required. CUDASTF `logical_data` remains the sole coherence/data system throughout.
