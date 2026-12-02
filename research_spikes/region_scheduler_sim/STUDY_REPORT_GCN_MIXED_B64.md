# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 64 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 2556 ms, 2932.7 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +36.4% (k4) | +36.4% (k4) | +37.4% (k4) | +36.4% (k4, G1, 0 sw) | **+37.4%** (heft+dp, k4) | +1.5% |
| 3% | +36.4% (k4) | +36.4% (k4) | +37.4% (k4) | +36.4% (k4, G1, 0 sw) | **+37.4%** (heft+dp, k4) | +1.5% |
| 5% | +36.4% (k4) | +36.4% (k4) | +37.4% (k4) | +36.4% (k4, G1, 0 sw) | **+37.4%** (heft+dp, k4) | +1.5% |
| 8% | +36.4% (k4) | +36.4% (k4) | +37.4% (k4) | +36.4% (k4, G1, 0 sw) | **+37.4%** (heft+dp, k4) | +1.5% |
| 10% | +36.4% (k4) | +36.4% (k4) | +37.4% (k4) | +36.4% (k4, G1, 0 sw) | **+37.4%** (heft+dp, k4) | +1.5% |
| 15% | +36.4% (k4) | +36.4% (k4) | +37.4% (k4) | +36.4% (k4, G1, 0 sw) | **+37.4%** (heft+dp, k4) | +1.5% |
| 20% | +36.4% (k4) | +36.4% (k4) | +37.4% (k4) | +36.4% (k4, G1, 0 sw) | **+37.4%** (heft+dp, k4) | +1.5% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +36.4% | +36.4% | +37.4% | +36.4% | +37.4% |
| 3% | +36.4% | +36.4% | +37.4% | +36.4% | +37.4% |
| 5% | +36.4% | +36.4% | +37.4% | +36.4% | +37.4% |
| 8% | +36.4% | +36.4% | +37.4% | +36.4% | +37.4% |
| 10% | +36.4% | +36.4% | +37.4% | +36.4% | +37.4% |
| 15% | +36.4% | +36.4% | +37.4% | +36.4% | +37.4% |
| 20% | +36.4% | +36.4% | +37.4% | +36.4% | +37.4% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +36.4% (k4, 0 sw) | - | - |
| 3% | +36.4% (k4, 0 sw) | - | - |
| 5% | +36.4% (k4, 0 sw) | - | - |
| 8% | +36.4% (k4, 0 sw) | - | - |
| 10% | +36.4% (k4, 0 sw) | - | - |
| 15% | +36.4% (k4, 0 sw) | -21.4% (k4, 0 sw) | - |
| 20% | +36.4% (k4, 0 sw) | -3.1% (k4, 1 sw) | - |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
