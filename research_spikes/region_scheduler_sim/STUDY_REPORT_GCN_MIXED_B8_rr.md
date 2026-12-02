# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 8 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max] [clock policies on the round-robin placement]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 353 ms, 327.2 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +12.2% (k4) | +27.2% (k4) | +16.4% (k4) | - | **+27.2%** (heft+static, k4) | +17.1% |
| 3% | +19.5% (k4) | +29.9% (k4) | +25.4% (k4) | +20.4% (k4, G1, 12 sw) | **+29.9%** (heft+static, k4) | +12.9% |
| 5% | +23.4% (k4) | +31.3% (k4) | +27.8% (k4) | +21.6% (k4, G1, 12 sw) | **+31.3%** (heft+static, k4) | +10.4% |
| 8% | +30.1% (k4) | +33.7% (k4) | +28.3% (k4) | +31.4% (k4, G1, 0 sw) | **+33.7%** (heft+static, k4) | +5.1% |
| 10% | +33.0% (k4) | +34.8% (k4) | +27.9% (k4) | +28.1% (k4, G1, 2 sw) | **+34.8%** (heft+static, k4) | +2.7% |
| 15% | +35.9% (k4) | +35.9% (k4) | +36.0% (k4) | +28.1% (k4, G1, 2 sw) | **+36.0%** (heft+dp, k4) | +0.1% |
| 20% | +35.9% (k4) | +35.9% (k4) | +36.0% (k4) | +28.1% (k4, G1, 2 sw) | **+36.0%** (heft+dp, k4) | +0.1% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +12.2% | +27.2% | +16.4% | - | +27.2% |
| 3% | +19.5% | +29.9% | +25.4% | +20.4% | +29.9% |
| 5% | +23.4% | +31.3% | +27.8% | +21.6% | +31.3% |
| 8% | +30.1% | +33.7% | +28.3% | +31.4% | +33.7% |
| 10% | +33.0% | +34.8% | +27.9% | +28.1% | +34.8% |
| 15% | +35.9% | +35.9% | +36.0% | +28.1% | +36.0% |
| 20% | +35.9% | +35.9% | +36.0% | +28.1% | +36.0% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | - | - | - |
| 3% | +20.4% (k4, 12 sw) | - | - |
| 5% | +21.6% (k4, 12 sw) | - | - |
| 8% | +31.4% (k4, 0 sw) | - | - |
| 10% | +28.1% (k4, 2 sw) | - | - |
| 15% | +28.1% (k4, 2 sw) | - | - |
| 20% | +28.1% (k4, 2 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 3%: gpu0: 480MHz x1t/1r | 1065MHz x6t/6r | 1410MHz x1t/1r | 480MHz x1t/1r | 1020MHz x3t/3r; gpu1: 480MHz x1t/1r | 1065MHz x6t/6r | 1410MHz x1t/1r | 480MHz x1t/1r | 1020MHz x3t/3r; gpu2: 750MHz x2t/2r | 1410MHz x1t/1r | 1020MHz x9t/9r; gpu3: 750MHz x2t/2r | 1410MHz x1t/1r | 1020MHz x9t/9r  
  kind mix gpu0: spmm 42%, gemm 58%; gpu1: spmm 42%, gemm 58%; gpu2: spmm 58%, gemm 42%; gpu3: spmm 58%, gemm 42%
- 5%: gpu0: 480MHz x1t/1r | 1020MHz x6t/6r | 1410MHz x1t/1r | 480MHz x1t/1r | 1020MHz x3t/3r; gpu1: 480MHz x1t/1r | 1020MHz x6t/6r | 1410MHz x1t/1r | 480MHz x1t/1r | 1020MHz x3t/3r; gpu2: 750MHz x2t/2r | 1335MHz x1t/1r | 1020MHz x9t/9r; gpu3: 750MHz x2t/2r | 1335MHz x1t/1r | 1020MHz x9t/9r  
  kind mix gpu0: spmm 42%, gemm 58%; gpu1: spmm 42%, gemm 58%; gpu2: spmm 58%, gemm 42%; gpu3: spmm 58%, gemm 42%
- 8%: gpu0: 975MHz x15t/15r; gpu1: 975MHz x15t/15r; gpu2: 750MHz x9t/9r; gpu3: 750MHz x9t/9r  
  kind mix gpu0: spmm 47%, gemm 53%; gpu1: spmm 47%, gemm 53%; gpu2: spmm 56%, gemm 44%; gpu3: spmm 56%, gemm 44%
- 10%: gpu0: 480MHz x1t/1r | 1020MHz x15t/15r; gpu1: 480MHz x1t/1r | 1020MHz x15t/15r; gpu2: 750MHz x8t/8r; gpu3: 750MHz x8t/8r  
  kind mix gpu0: spmm 44%, gemm 56%; gpu1: spmm 44%, gemm 56%; gpu2: spmm 62%, gemm 38%; gpu3: spmm 62%, gemm 38%
- 15%: gpu0: 480MHz x1t/1r | 1020MHz x15t/15r; gpu1: 480MHz x1t/1r | 1020MHz x15t/15r; gpu2: 750MHz x8t/8r; gpu3: 750MHz x8t/8r  
  kind mix gpu0: spmm 44%, gemm 56%; gpu1: spmm 44%, gemm 56%; gpu2: spmm 62%, gemm 38%; gpu3: spmm 62%, gemm 38%
- 20%: gpu0: 480MHz x1t/1r | 1020MHz x15t/15r; gpu1: 480MHz x1t/1r | 1020MHz x15t/15r; gpu2: 750MHz x8t/8r; gpu3: 750MHz x8t/8r  
  kind mix gpu0: spmm 44%, gemm 56%; gpu1: spmm 44%, gemm 56%; gpu2: spmm 62%, gemm 38%; gpu3: spmm 62%, gemm 38%

## L40S: GCN 3 layers x 8 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max] [clock policies on the round-robin placement]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 551 ms, 373.4 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +18.4% (k4) | +18.6% (k4) | +18.5% (k4) | - | **+18.6%** (heft+static, k4) | +0.2% |
| 3% | +18.6% (k4) | +18.7% (k4) | +18.7% (k4) | - | **+18.7%** (heft+static, k4) | +0.1% |
| 5% | +18.6% (k4) | +18.7% (k4) | +18.7% (k4) | - | **+18.7%** (heft+static, k4) | +0.1% |
| 8% | +18.6% (k4) | +18.7% (k4) | +18.7% (k4) | +3.6% (k4, G1, 0 sw) | **+18.7%** (heft+static, k4) | +0.1% |
| 10% | +18.6% (k4) | +18.7% (k4) | +18.7% (k4) | +3.6% (k4, G1, 0 sw) | **+18.7%** (heft+static, k4) | +0.1% |
| 15% | +18.6% (k4) | +18.7% (k4) | +18.7% (k4) | +8.3% (k4, G1, 0 sw) | **+18.7%** (heft+static, k4) | +0.1% |
| 20% | +18.6% (k4) | +18.7% (k4) | +18.7% (k4) | +8.3% (k4, G1, 0 sw) | **+18.7%** (heft+static, k4) | +0.1% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +18.4% | +18.6% | +18.5% | - | +18.6% |
| 3% | +18.6% | +18.7% | +18.7% | - | +18.7% |
| 5% | +18.6% | +18.7% | +18.7% | - | +18.7% |
| 8% | +18.6% | +18.7% | +18.7% | +3.6% | +18.7% |
| 10% | +18.6% | +18.7% | +18.7% | +3.6% | +18.7% |
| 15% | +18.6% | +18.7% | +18.7% | +8.3% | +18.7% |
| 20% | +18.6% | +18.7% | +18.7% | +8.3% | +18.7% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | - | - | - |
| 3% | - | - | - |
| 5% | - | - | - |
| 8% | +3.6% (k4, 0 sw) | - | - |
| 10% | +3.6% (k4, 0 sw) | - | - |
| 15% | +8.3% (k4, 0 sw) | - | - |
| 20% | +8.3% (k4, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 8%: gpu0: 1200MHz x16t/16r; gpu1: 1200MHz x16t/16r; gpu2: 720MHz x8t/8r; gpu3: 720MHz x8t/8r  
  kind mix gpu0: spmm 44%, gemm 56%; gpu1: spmm 44%, gemm 56%; gpu2: spmm 62%, gemm 38%; gpu3: spmm 62%, gemm 38%
- 10%: gpu0: 1200MHz x16t/16r; gpu1: 1200MHz x16t/16r; gpu2: 720MHz x8t/8r; gpu3: 720MHz x8t/8r  
  kind mix gpu0: spmm 44%, gemm 56%; gpu1: spmm 44%, gemm 56%; gpu2: spmm 62%, gemm 38%; gpu3: spmm 62%, gemm 38%
- 15%: gpu0: 1200MHz x16t/16r; gpu1: 1200MHz x16t/16r; gpu2: 720MHz x8t/8r; gpu3: 720MHz x8t/8r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1200MHz x16t/16r; gpu1: 1200MHz x16t/16r; gpu2: 720MHz x8t/8r; gpu3: 720MHz x8t/8r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
