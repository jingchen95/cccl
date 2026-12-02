# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## H200: GCN 3 layers x 64 batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 866 ms, 1785.2 J. Transfer model: measured chicoree NVLink (operator_curves_g5k job 2231140).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +2.1% (k4) | - | +2.1% (k4) | -0.1% (k4) | +1.7% (k4, G16, 4 sw) | - | **+2.1%** (heft+uniform, k4) | +0.0% |
| 3% | +4.3% (k4) | - | +4.3% (k4) | -0.1% (k4) | +4.2% (k4, G16, 0 sw) | - | **+4.3%** (heft+uniform, k4) | +0.0% |
| 5% | +8.2% (k4) | - | +8.2% (k4) | +8.2% (k4) | +6.4% (k4, G16, 0 sw) | - | **+8.2%** (heft+uniform, k4) | +0.0% |
| 8% | +10.2% (k4) | - | +10.2% (k4) | +8.2% (k4) | +7.6% (k4, G1, 0 sw) | - | **+10.2%** (heft+uniform, k4) | +0.0% |
| 10% | +11.1% (k4) | - | +11.1% (k4) | +11.1% (k4) | +11.1% (k4, G16, 0 sw) | - | **+11.1%** (heft+uniform, k4) | +0.0% |
| 15% | +11.5% (k4) | - | +11.5% (k4) | +11.1% (k4) | +11.2% (k4, G16, 8 sw) | - | **+11.5%** (heft+uniform, k4) | +0.0% |
| 20% | +11.7% (k4) | - | +11.7% (k4) | +11.7% (k4) | +11.5% (k4, G16, 20 sw) | - | **+11.7%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +2.1% | - | +2.1% | -0.1% | +1.7% | - | +2.1% |
| 3% | +4.3% | - | +4.3% | -0.1% | +4.2% | - | +4.3% |
| 5% | +8.2% | - | +8.2% | +8.2% | +6.4% | - | +8.2% |
| 8% | +10.2% | - | +10.2% | +8.2% | +7.6% | - | +10.2% |
| 10% | +11.1% | - | +11.1% | +11.1% | +11.1% | - | +11.1% |
| 15% | +11.5% | - | +11.5% | +11.1% | +11.2% | - | +11.5% |
| 20% | +11.7% | - | +11.7% | +11.7% | +11.5% | - | +11.7% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +1.7% (k4, 4 sw) | -0.3% (k4, 0 sw) | +1.7% (k4, 4 sw) |
| 3% | +4.2% (k4, 0 sw) | -0.3% (k4, 0 sw) | +4.2% (k4, 0 sw) |
| 5% | +6.4% (k4, 0 sw) | +6.3% (k4, 0 sw) | +6.4% (k4, 0 sw) |
| 8% | +7.6% (k4, 0 sw) | +6.3% (k4, 0 sw) | +6.5% (k4, 16 sw) |
| 10% | +11.1% (k4, 0 sw) | +11.0% (k4, 0 sw) | +11.1% (k4, 0 sw) |
| 15% | +11.2% (k4, 8 sw) | +11.0% (k4, 0 sw) | +11.2% (k4, 8 sw) |
| 20% | +11.5% (k4, 20 sw) | +11.0% (k4, 0 sw) | +11.5% (k4, 20 sw) |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1515MHz x16t/1r | 1785MHz x80t/5r; gpu1: 1515MHz x16t/1r | 1785MHz x80t/5r; gpu2: 1515MHz x16t/1r | 1785MHz x80t/5r; gpu3: 1515MHz x16t/1r | 1785MHz x80t/5r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1695MHz x96t/6r; gpu1: 1695MHz x96t/6r; gpu2: 1695MHz x96t/6r; gpu3: 1695MHz x96t/6r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1650MHz x96t/6r; gpu1: 1650MHz x96t/6r; gpu2: 1650MHz x96t/6r; gpu3: 1650MHz x96t/6r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1605MHz x96t/96r; gpu1: 1605MHz x96t/96r; gpu2: 1605MHz x96t/96r; gpu3: 1605MHz x96t/96r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1470MHz x96t/6r; gpu1: 1470MHz x96t/6r; gpu2: 1470MHz x96t/6r; gpu3: 1470MHz x96t/6r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1470MHz x48t/3r | 1290MHz x16t/1r | 1470MHz x32t/2r; gpu1: 1470MHz x48t/3r | 1290MHz x16t/1r | 1470MHz x32t/2r; gpu2: 1470MHz x48t/3r | 1290MHz x16t/1r | 1470MHz x32t/2r; gpu3: 1470MHz x48t/3r | 1290MHz x16t/1r | 1470MHz x32t/2r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1335MHz x16t/1r; gpu1: 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1335MHz x16t/1r; gpu2: 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1335MHz x16t/1r; gpu3: 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1290MHz x16t/1r | 1470MHz x16t/1r | 1335MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
