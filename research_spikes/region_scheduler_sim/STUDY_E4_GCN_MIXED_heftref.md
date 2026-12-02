# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 64 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 2556 ms, 2773.1 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +16.0% (k4) | +13.7% (k4) | +16.0% (k4) | +4.6% (k4) | +8.8% (k4, G1, 0 sw) | +37.4% (k4, gpu0: [split 54] 1020MHz, t 0.84x) | **+37.4%** (heft+cosched, k4) | +25.5% |
| 3% | +24.0% (k4) | +24.0% (k4) | +24.0% (k4) | +24.0% (k4) | +2.5% (k4, G1, 0 sw) | +37.4% (k4, gpu0: [split 54] 1020MHz, t 0.84x) | **+37.4%** (heft+cosched, k4) | +17.7% |
| 5% | +28.2% (k4) | +24.0% (k4) | +28.2% (k4) | +28.2% (k4) | +23.5% (k4, G1, 0 sw) | +37.4% (k4, gpu0: [split 54] 1020MHz, t 0.84x) | **+37.4%** (heft+cosched, k4) | +12.8% |
| 8% | +35.1% (k4) | +35.1% (k4) | +35.1% (k4) | +32.2% (k4) | +27.8% (k4, G1, 0 sw) | +37.4% (k4, gpu0: [split 54] 1020MHz, t 0.84x) | **+37.4%** (heft+cosched, k4) | +3.5% |
| 10% | +35.7% (k4) | +35.1% (k4) | +35.7% (k4) | +35.5% (k4) | +27.8% (k4, G1, 0 sw) | +37.4% (k4, gpu0: [split 54] 1020MHz, t 0.84x) | **+37.4%** (heft+cosched, k4) | +2.6% |
| 15% | +36.5% (k4) | +36.5% (k4) | +36.5% (k4) | +37.7% (k4) | +36.0% (k4, G1, 0 sw) | +37.4% (k4, gpu0: [split 54] 1020MHz, t 0.84x) | **+37.7%** (heft+dp, k4) | +1.9% |
| 20% | +36.5% (k4) | +36.5% (k4) | +36.5% (k4) | +37.9% (k4) | +36.0% (k4, G1, 0 sw) | +37.4% (k4, gpu0: [split 54] 1020MHz, t 0.84x) | **+37.9%** (heft+dp, k4) | +2.2% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +16.0% | +13.7% | +16.0% | +4.6% | +8.8% | +37.4% | +37.4% |
| 3% | +24.0% | +24.0% | +24.0% | +24.0% | +2.5% | +37.4% | +37.4% |
| 5% | +28.2% | +24.0% | +28.2% | +28.2% | +23.5% | +37.4% | +37.4% |
| 8% | +35.1% | +35.1% | +35.1% | +32.2% | +27.8% | +37.4% | +37.4% |
| 10% | +35.7% | +35.1% | +35.7% | +35.5% | +27.8% | +37.4% | +37.4% |
| 15% | +36.5% | +36.5% | +36.5% | +37.7% | +36.0% | +37.4% | +37.7% |
| 20% | +36.5% | +36.5% | +36.5% | +37.9% | +36.0% | +37.4% | +37.9% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +8.8% (k4, 0 sw) | - | - |
| 3% | +2.5% (k4, 0 sw) | - | - |
| 5% | +23.5% (k4, 0 sw) | - | - |
| 8% | +27.8% (k4, 0 sw) | - | - |
| 10% | +27.8% (k4, 0 sw) | - | - |
| 15% | +36.0% (k4, 0 sw) | - | - |
| 20% | +36.0% (k4, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1380MHz x96t/96r; gpu1: 1380MHz x96t/96r; gpu2: 1380MHz x96t/96r; gpu3: 1380MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1410MHz x96t/96r; gpu1: 1410MHz x96t/96r; gpu2: 1410MHz x96t/96r; gpu3: 1410MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1290MHz x96t/96r; gpu1: 1290MHz x96t/96r; gpu2: 1290MHz x96t/96r; gpu3: 1290MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1245MHz x96t/96r; gpu1: 1245MHz x96t/96r; gpu2: 1245MHz x96t/96r; gpu3: 1245MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1245MHz x96t/96r; gpu1: 1245MHz x96t/96r; gpu2: 1245MHz x96t/96r; gpu3: 1245MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1020MHz x96t/96r; gpu1: 1020MHz x96t/96r; gpu2: 1020MHz x96t/96r; gpu3: 1020MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%

## L40S: GCN 3 layers x 64 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 4064 ms, 3416.8 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +25.0% (k4) | - | +25.0% (k4) | +24.7% (k4) | +20.9% (k4, G1, 0 sw) | - | **+25.0%** (heft+uniform, k4) | +0.0% |
| 3% | +25.0% (k4) | - | +25.0% (k4) | +24.7% (k4) | +20.2% (k4, G1, 0 sw) | - | **+25.0%** (heft+uniform, k4) | +0.0% |
| 5% | +25.0% (k4) | - | +25.0% (k4) | +24.7% (k4) | +20.2% (k4, G1, 0 sw) | - | **+25.0%** (heft+uniform, k4) | +0.0% |
| 8% | +25.0% (k4) | - | +25.0% (k4) | +24.7% (k4) | +20.2% (k4, G1, 0 sw) | - | **+25.0%** (heft+uniform, k4) | +0.0% |
| 10% | +25.0% (k4) | - | +25.0% (k4) | +24.7% (k4) | +20.2% (k4, G1, 0 sw) | - | **+25.0%** (heft+uniform, k4) | +0.0% |
| 15% | +25.0% (k4) | - | +25.0% (k4) | +24.7% (k4) | +20.2% (k4, G1, 0 sw) | - | **+25.0%** (heft+uniform, k4) | +0.0% |
| 20% | +25.0% (k4) | - | +25.0% (k4) | +24.7% (k4) | +20.2% (k4, G1, 0 sw) | - | **+25.0%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +25.0% | - | +25.0% | +24.7% | +20.9% | - | +25.0% |
| 3% | +25.0% | - | +25.0% | +24.7% | +20.2% | - | +25.0% |
| 5% | +25.0% | - | +25.0% | +24.7% | +20.2% | - | +25.0% |
| 8% | +25.0% | - | +25.0% | +24.7% | +20.2% | - | +25.0% |
| 10% | +25.0% | - | +25.0% | +24.7% | +20.2% | - | +25.0% |
| 15% | +25.0% | - | +25.0% | +24.7% | +20.2% | - | +25.0% |
| 20% | +25.0% | - | +25.0% | +24.7% | +20.2% | - | +25.0% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +20.9% (k4, 0 sw) | - | - |
| 3% | +20.2% (k4, 0 sw) | - | - |
| 5% | +20.2% (k4, 0 sw) | - | - |
| 8% | +20.2% (k4, 0 sw) | - | - |
| 10% | +20.2% (k4, 0 sw) | - | - |
| 15% | +20.2% (k4, 0 sw) | - | - |
| 20% | +20.2% (k4, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1920MHz x96t/96r; gpu1: 1920MHz x96t/96r; gpu2: 1920MHz x96t/96r; gpu3: 1920MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1980MHz x96t/96r; gpu1: 1980MHz x96t/96r; gpu2: 1980MHz x96t/96r; gpu3: 1980MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1980MHz x96t/96r; gpu1: 1980MHz x96t/96r; gpu2: 1980MHz x96t/96r; gpu3: 1980MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1980MHz x96t/96r; gpu1: 1980MHz x96t/96r; gpu2: 1980MHz x96t/96r; gpu3: 1980MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1980MHz x96t/96r; gpu1: 1980MHz x96t/96r; gpu2: 1980MHz x96t/96r; gpu3: 1980MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1980MHz x96t/96r; gpu1: 1980MHz x96t/96r; gpu2: 1980MHz x96t/96r; gpu3: 1980MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1980MHz x96t/96r; gpu1: 1980MHz x96t/96r; gpu2: 1980MHz x96t/96r; gpu3: 1980MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
