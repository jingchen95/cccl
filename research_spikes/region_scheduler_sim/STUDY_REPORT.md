# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 64 batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)

Default CUDASTF (k=4, batch round-robin, one graph, boost clocks): 2216 ms, 2879.9 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default (best k for each policy; k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler (best G) | online − uniform |
|---|---|---|---|---|---|
| 2% | +4.0% (k4) | +4.0% (k4) | +6.8% (k4) | -0.0% (k4, G16, 0 sw) | -4.1% |
| 3% | +9.9% (k4) | +9.9% (k4) | +6.8% (k4) | -0.0% (k4, G16, 0 sw) | -11.0% |
| 5% | +19.3% (k4) | +19.3% (k4) | +20.2% (k4) | +23.2% (k4, G16, 20 sw) | +4.8% |
| 8% | +23.8% (k4) | +23.8% (k4) | +27.5% (k4) | +29.0% (k4, G16, 20 sw) | +6.7% |
| 10% | +27.2% (k4) | +27.2% (k4) | +27.5% (k4) | +30.2% (k4, G16, 20 sw) | +4.2% |
| 15% | +35.1% (k4) | +35.1% (k4) | +35.1% (k4) | +35.1% (k4, G4, 0 sw) | -0.0% |
| 20% | +35.3% (k4) | +35.3% (k4) | +35.1% (k4) | +35.6% (k4, G1, 4 sw) | +0.5% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | -0.0% (k4, 0 sw) | - | -0.0% (k4, 0 sw) |
| 3% | -0.0% (k4, 0 sw) | - | -0.0% (k4, 0 sw) |
| 5% | +23.2% (k4, 20 sw) | +10.4% (k4, 4 sw) | +23.2% (k4, 20 sw) |
| 8% | +29.0% (k4, 20 sw) | +10.4% (k4, 4 sw) | +29.0% (k4, 20 sw) |
| 10% | +30.2% (k4, 20 sw) | +19.6% (k4, 12 sw) | +30.2% (k4, 20 sw) |
| 15% | +35.1% (k4, 0 sw) | +35.1% (k4, 0 sw) | +34.5% (k4, 12 sw) |
| 20% | +35.6% (k4, 4 sw) | +35.3% (k4, 0 sw) | +35.1% (k4, 4 sw) |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1410MHz x96t/6r; gpu1: 1410MHz x96t/6r; gpu2: 1410MHz x96t/6r; gpu3: 1410MHz x96t/6r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1410MHz x96t/6r; gpu1: 1410MHz x96t/6r; gpu2: 1410MHz x96t/6r; gpu3: 1410MHz x96t/6r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r; gpu1: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r; gpu2: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r; gpu3: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu1: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu2: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu3: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu1: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu2: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu3: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1020MHz x96t/24r; gpu1: 1020MHz x96t/24r; gpu2: 1020MHz x96t/24r; gpu3: 1020MHz x96t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 480MHz x16t/16r | 1020MHz x80t/80r; gpu1: 480MHz x16t/16r | 1020MHz x80t/80r; gpu2: 480MHz x16t/16r | 1020MHz x80t/80r; gpu3: 480MHz x16t/16r | 1020MHz x80t/80r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%

### Same-k comparison (k = 4): online vs HEFT+uniform vs DP

| slack | uniform | static | DP | online (best G) |
|---|---|---|---|---|
| 2% | +4.0% | +4.0% | +6.8% | -0.0% |
| 3% | +9.9% | +9.9% | +6.8% | -0.0% |
| 5% | +19.3% | +19.3% | +20.2% | +23.2% |
| 8% | +23.8% | +23.8% | +27.5% | +29.0% |
| 10% | +27.2% | +27.2% | +27.5% | +30.2% |
| 15% | +35.1% | +35.1% | +35.1% | +35.1% |
| 20% | +35.3% | +35.3% | +35.1% | +35.6% |

## L40S: GCN 3 layers x 64 batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)

Default CUDASTF (k=4, batch round-robin, one graph, boost clocks): 3163 ms, 3113.7 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default (best k for each policy; k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler (best G) | online − uniform |
|---|---|---|---|---|---|
| 2% | +15.2% (k4) | +15.2% (k4) | +12.5% (k4) | +15.0% (k4, G16, 16 sw) | -0.3% |
| 3% | +16.9% (k4) | +16.9% (k4) | +17.7% (k4) | +17.7% (k4, G16, 20 sw) | +1.0% |
| 5% | +17.5% (k4) | +17.5% (k4) | +17.7% (k4) | +17.7% (k4, G16, 20 sw) | +0.3% |
| 8% | +17.5% (k4) | +17.5% (k4) | +17.7% (k4) | +17.7% (k4, G16, 20 sw) | +0.3% |
| 10% | +17.5% (k4) | +17.5% (k4) | +17.7% (k4) | +17.7% (k4, G16, 20 sw) | +0.3% |
| 15% | +17.5% (k4) | +17.5% (k4) | +17.7% (k4) | +17.7% (k4, G16, 20 sw) | +0.3% |
| 20% | +17.5% (k4) | +17.5% (k4) | +17.7% (k4) | +17.7% (k4, G16, 20 sw) | +0.3% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +15.0% (k4, 16 sw) | - | +15.0% (k4, 16 sw) |
| 3% | +17.7% (k4, 20 sw) | - | +17.7% (k4, 20 sw) |
| 5% | +17.7% (k4, 20 sw) | +17.5% (k4, 0 sw) | +17.7% (k4, 20 sw) |
| 8% | +17.7% (k4, 20 sw) | +17.5% (k4, 0 sw) | +17.7% (k4, 20 sw) |
| 10% | +17.7% (k4, 20 sw) | +17.5% (k4, 0 sw) | +17.7% (k4, 20 sw) |
| 15% | +17.7% (k4, 20 sw) | +17.5% (k4, 0 sw) | +17.7% (k4, 20 sw) |
| 20% | +17.7% (k4, 20 sw) | +17.5% (k4, 0 sw) | +17.7% (k4, 20 sw) |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x32t/2r | 2100MHz x16t/1r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x32t/2r | 2100MHz x16t/1r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x32t/2r | 2100MHz x16t/1r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x32t/2r | 2100MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1980MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%

### Same-k comparison (k = 4): online vs HEFT+uniform vs DP

| slack | uniform | static | DP | online (best G) |
|---|---|---|---|---|
| 2% | +15.2% | +15.2% | +12.5% | +15.0% |
| 3% | +16.9% | +16.9% | +17.7% | +17.7% |
| 5% | +17.5% | +17.5% | +17.7% | +17.7% |
| 8% | +17.5% | +17.5% | +17.7% | +17.7% |
| 10% | +17.5% | +17.5% | +17.7% | +17.7% |
| 15% | +17.5% | +17.5% | +17.7% | +17.7% |
| 20% | +17.5% | +17.5% | +17.7% | +17.7% |
