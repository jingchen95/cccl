# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 16 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 637 ms, 654.4 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |
| 3% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |
| 5% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |
| 8% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |
| 10% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |
| 15% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |
| 20% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |
| 3% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |
| 5% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |
| 8% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |
| 10% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |
| 15% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |
| 20% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +35.9% (k4, 0 sw) | - | - |
| 3% | +35.9% (k4, 0 sw) | - | - |
| 5% | +35.9% (k4, 0 sw) | - | - |
| 8% | +35.9% (k4, 0 sw) | - | - |
| 10% | +35.9% (k4, 0 sw) | - | - |
| 15% | +35.9% (k4, 0 sw) | - | - |
| 20% | +35.9% (k4, 0 sw) | +10.5% (k4, 4 sw) | - |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%

## L40S: GCN 3 layers x 16 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 1002 ms, 746.7 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +18.6% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 3% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +18.6% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 5% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +18.6% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 8% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +18.6% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 10% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +18.6% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 15% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +18.6% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 20% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +18.6% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% |
| 3% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% |
| 5% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% |
| 8% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% |
| 10% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% |
| 15% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% |
| 20% | +18.6% | +18.6% | +18.6% | +18.6% | +18.6% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +18.6% (k4, 0 sw) | - | - |
| 3% | +18.6% (k4, 0 sw) | - | - |
| 5% | +18.6% (k4, 0 sw) | - | - |
| 8% | +18.6% (k4, 0 sw) | - | - |
| 10% | +18.6% (k4, 0 sw) | - | - |
| 15% | +18.6% (k4, 0 sw) | - | - |
| 20% | +18.6% (k4, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1200MHz x24t/24r; gpu1: 1200MHz x24t/24r; gpu2: 1200MHz x24t/24r; gpu3: 1200MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1200MHz x24t/24r; gpu1: 1200MHz x24t/24r; gpu2: 1200MHz x24t/24r; gpu3: 1200MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1200MHz x24t/24r; gpu1: 1200MHz x24t/24r; gpu2: 1200MHz x24t/24r; gpu3: 1200MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1200MHz x24t/24r; gpu1: 1200MHz x24t/24r; gpu2: 1200MHz x24t/24r; gpu3: 1200MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1200MHz x24t/24r; gpu1: 1200MHz x24t/24r; gpu2: 1200MHz x24t/24r; gpu3: 1200MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1200MHz x24t/24r; gpu1: 1200MHz x24t/24r; gpu2: 1200MHz x24t/24r; gpu3: 1200MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1200MHz x24t/24r; gpu1: 1200MHz x24t/24r; gpu2: 1200MHz x24t/24r; gpu3: 1200MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
