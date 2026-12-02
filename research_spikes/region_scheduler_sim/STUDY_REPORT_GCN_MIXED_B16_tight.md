# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 16 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 637 ms, 654.4 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +12.2% (k4) | +12.2% (k4) | +0.0% (k4) | +0.0% (k4, G1, 0 sw) | **+12.2%** (heft+uniform, k4) | +0.0% |
| 3% | +19.5% (k4) | +19.5% (k4) | +19.5% (k4) | +0.0% (k4, G1, 0 sw) | **+19.5%** (heft+uniform, k4) | +0.0% |
| 5% | +23.4% (k4) | +23.4% (k4) | +23.4% (k4) | +19.5% (k4, G1, 0 sw) | **+23.4%** (heft+uniform, k4) | +0.0% |
| 8% | +27.5% (k4) | +27.5% (k4) | +23.6% (k4) | +23.4% (k4, G1, 0 sw) | **+27.5%** (heft+uniform, k4) | +0.0% |
| 10% | +33.0% (k4) | +33.0% (k4) | +24.9% (k4) | +23.4% (k4, G1, 0 sw) | **+33.0%** (heft+uniform, k4) | +0.0% |
| 15% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |
| 20% | +35.9% (k4) | +35.9% (k4) | +35.9% (k4) | +35.9% (k4, G1, 0 sw) | **+35.9%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +12.2% | +12.2% | +0.0% | +0.0% | +12.2% |
| 3% | +19.5% | +19.5% | +19.5% | +0.0% | +19.5% |
| 5% | +23.4% | +23.4% | +23.4% | +19.5% | +23.4% |
| 8% | +27.5% | +27.5% | +23.6% | +23.4% | +27.5% |
| 10% | +33.0% | +33.0% | +24.9% | +23.4% | +33.0% |
| 15% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |
| 20% | +35.9% | +35.9% | +35.9% | +35.9% | +35.9% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +0.0% (k4, 0 sw) | - | - |
| 3% | +0.0% (k4, 0 sw) | - | - |
| 5% | +19.5% (k4, 0 sw) | - | - |
| 8% | +23.4% (k4, 0 sw) | - | - |
| 10% | +23.4% (k4, 0 sw) | - | - |
| 15% | +35.9% (k4, 0 sw) | - | - |
| 20% | +35.9% (k4, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1410MHz x24t/24r; gpu1: 1410MHz x24t/24r; gpu2: 1410MHz x24t/24r; gpu3: 1410MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1410MHz x24t/24r; gpu1: 1410MHz x24t/24r; gpu2: 1410MHz x24t/24r; gpu3: 1410MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1290MHz x24t/24r; gpu1: 1290MHz x24t/24r; gpu2: 1290MHz x24t/24r; gpu3: 1290MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1245MHz x24t/24r; gpu1: 1245MHz x24t/24r; gpu2: 1245MHz x24t/24r; gpu3: 1245MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1245MHz x24t/24r; gpu1: 1245MHz x24t/24r; gpu2: 1245MHz x24t/24r; gpu3: 1245MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1020MHz x24t/24r; gpu1: 1020MHz x24t/24r; gpu2: 1020MHz x24t/24r; gpu3: 1020MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%

## L40S: GCN 3 layers x 16 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 1002 ms, 746.7 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +17.8% (k4) | +17.8% (k4) | +16.0% (k4) | +14.4% (k4, G1, 0 sw) | **+17.8%** (heft+uniform, k4) | +0.0% |
| 3% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +14.4% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 5% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +14.4% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 8% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +14.4% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 10% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +14.4% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 15% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +15.8% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |
| 20% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | +15.8% (k4, G1, 0 sw) | **+18.6%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +17.8% | +17.8% | +16.0% | +14.4% | +17.8% |
| 3% | +18.6% | +18.6% | +18.6% | +14.4% | +18.6% |
| 5% | +18.6% | +18.6% | +18.6% | +14.4% | +18.6% |
| 8% | +18.6% | +18.6% | +18.6% | +14.4% | +18.6% |
| 10% | +18.6% | +18.6% | +18.6% | +14.4% | +18.6% |
| 15% | +18.6% | +18.6% | +18.6% | +15.8% | +18.6% |
| 20% | +18.6% | +18.6% | +18.6% | +15.8% | +18.6% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +14.4% (k4, 0 sw) | - | - |
| 3% | +14.4% (k4, 0 sw) | - | - |
| 5% | +14.4% (k4, 0 sw) | - | - |
| 8% | +14.4% (k4, 0 sw) | - | - |
| 10% | +14.4% (k4, 0 sw) | - | - |
| 15% | +15.8% (k4, 0 sw) | - | - |
| 20% | +15.8% (k4, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1980MHz x24t/24r; gpu1: 1980MHz x24t/24r; gpu2: 1980MHz x24t/24r; gpu3: 1980MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1980MHz x24t/24r; gpu1: 1980MHz x24t/24r; gpu2: 1980MHz x24t/24r; gpu3: 1980MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1980MHz x24t/24r; gpu1: 1980MHz x24t/24r; gpu2: 1980MHz x24t/24r; gpu3: 1980MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1980MHz x24t/24r; gpu1: 1980MHz x24t/24r; gpu2: 1980MHz x24t/24r; gpu3: 1980MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1980MHz x24t/24r; gpu1: 1980MHz x24t/24r; gpu2: 1980MHz x24t/24r; gpu3: 1980MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 720MHz x24t/24r; gpu1: 720MHz x24t/24r; gpu2: 720MHz x24t/24r; gpu3: 720MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 720MHz x24t/24r; gpu1: 720MHz x24t/24r; gpu2: 720MHz x24t/24r; gpu3: 720MHz x24t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
