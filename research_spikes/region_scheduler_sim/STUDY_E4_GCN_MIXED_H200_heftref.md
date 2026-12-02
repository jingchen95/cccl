# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## H200: GCN 3 layers x 64 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 998 ms, 1780.1 J. Transfer model: measured chicoree NVLink (operator_curves_g5k job 2231140).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +5.4% (k4) | - | +5.4% (k4) | +2.2% (k4) | - | - | **+5.4%** (heft+uniform, k4) | +0.0% |
| 3% | +7.0% (k4) | - | +7.0% (k4) | +7.0% (k4) | - | - | **+7.0%** (heft+uniform, k4) | +0.0% |
| 5% | +8.7% (k4) | - | +8.7% (k4) | +8.3% (k4) | +1.6% (k4, G1, 0 sw) | - | **+8.7%** (heft+uniform, k4) | +0.0% |
| 8% | +9.6% (k4) | - | +9.6% (k4) | +9.6% (k4) | +7.6% (k4, G1, 0 sw) | - | **+9.6%** (heft+uniform, k4) | +0.0% |
| 10% | +9.6% (k4) | - | +9.6% (k4) | +9.6% (k4) | +7.6% (k4, G1, 0 sw) | - | **+9.6%** (heft+uniform, k4) | +0.0% |
| 15% | +10.3% (k4) | - | +10.3% (k4) | +9.6% (k4) | +7.6% (k4, G1, 0 sw) | - | **+10.3%** (heft+uniform, k4) | +0.0% |
| 20% | +10.9% (k4) | - | +10.9% (k4) | +10.9% (k4) | +7.6% (k4, G1, 0 sw) | - | **+10.9%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +5.4% | - | +5.4% | +2.2% | - | - | +5.4% |
| 3% | +7.0% | - | +7.0% | +7.0% | - | - | +7.0% |
| 5% | +8.7% | - | +8.7% | +8.3% | +1.6% | - | +8.7% |
| 8% | +9.6% | - | +9.6% | +9.6% | +7.6% | - | +9.6% |
| 10% | +9.6% | - | +9.6% | +9.6% | +7.6% | - | +9.6% |
| 15% | +10.3% | - | +10.3% | +9.6% | +7.6% | - | +10.3% |
| 20% | +10.9% | - | +10.9% | +10.9% | +7.6% | - | +10.9% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | - | - | - |
| 3% | - | - | - |
| 5% | +1.6% (k4, 0 sw) | - | - |
| 8% | +7.6% (k4, 0 sw) | - | - |
| 10% | +7.6% (k4, 0 sw) | - | - |
| 15% | +7.6% (k4, 0 sw) | - | - |
| 20% | +7.6% (k4, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 5%: gpu0: 1785MHz x96t/96r; gpu1: 1785MHz x96t/96r; gpu2: 1785MHz x96t/96r; gpu3: 1785MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1605MHz x96t/96r; gpu1: 1605MHz x96t/96r; gpu2: 1605MHz x96t/96r; gpu3: 1605MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1605MHz x96t/96r; gpu1: 1605MHz x96t/96r; gpu2: 1605MHz x96t/96r; gpu3: 1605MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1605MHz x96t/96r; gpu1: 1605MHz x96t/96r; gpu2: 1605MHz x96t/96r; gpu3: 1605MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1605MHz x96t/96r; gpu1: 1605MHz x96t/96r; gpu2: 1605MHz x96t/96r; gpu3: 1605MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
