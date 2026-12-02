# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 64 batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 2216 ms, 2709.1 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|
| 2% | +5.3% (k4) | +5.3% (k4) | +6.9% (k4) | +9.4% (k4, G16, 12 sw) | +34.4% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.4%** (heft+cosched, k4) | +30.8% |
| 3% | +10.8% (k4) | +10.8% (k4) | +6.9% (k4) | +13.2% (k4, G16, 12 sw) | +34.4% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.4%** (heft+cosched, k4) | +26.4% |
| 5% | +22.6% (k4) | +22.6% (k4) | +20.8% (k4) | +23.0% (k4, G16, 20 sw) | +34.4% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.4%** (heft+cosched, k4) | +15.2% |
| 8% | +28.8% (k4) | +28.8% (k4) | +28.0% (k4) | +29.8% (k4, G16, 20 sw) | +34.4% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.4%** (heft+cosched, k4) | +7.9% |
| 10% | +31.0% (k4) | +31.0% (k4) | +28.0% (k4) | +30.2% (k4, G16, 20 sw) | +34.4% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.4%** (heft+cosched, k4) | +5.0% |
| 15% | +34.6% (k4) | +34.6% (k4) | +34.6% (k4) | +34.5% (k4, G4, 0 sw) | +34.4% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.6%** (heft+uniform, k4) | +0.0% |
| 20% | +34.6% (k4) | +34.6% (k4) | +35.7% (k4) | +36.1% (k4, G16, 20 sw) | +34.4% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+36.1%** (online_G16, k4) | +2.3% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|
| 2% | +5.3% | +5.3% | +6.9% | +9.4% | +34.4% | +34.4% |
| 3% | +10.8% | +10.8% | +6.9% | +13.2% | +34.4% | +34.4% |
| 5% | +22.6% | +22.6% | +20.8% | +23.0% | +34.4% | +34.4% |
| 8% | +28.8% | +28.8% | +28.0% | +29.8% | +34.4% | +34.4% |
| 10% | +31.0% | +31.0% | +28.0% | +30.2% | +34.4% | +34.4% |
| 15% | +34.6% | +34.6% | +34.6% | +34.5% | +34.4% | +34.6% |
| 20% | +34.6% | +34.6% | +35.7% | +36.1% | +34.4% | +36.1% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +9.4% (k4, 12 sw) | +5.7% (k4, 4 sw) | +9.4% (k4, 12 sw) |
| 3% | +13.2% (k4, 12 sw) | +12.7% (k4, 12 sw) | +13.2% (k4, 12 sw) |
| 5% | +23.0% (k4, 20 sw) | +22.5% (k4, 0 sw) | +23.0% (k4, 20 sw) |
| 8% | +29.8% (k4, 20 sw) | +23.9% (k4, 20 sw) | +29.8% (k4, 20 sw) |
| 10% | +30.2% (k4, 20 sw) | +28.2% (k4, 20 sw) | +30.2% (k4, 20 sw) |
| 15% | +34.2% (k4, 0 sw) | +34.5% (k4, 0 sw) | +33.4% (k4, 12 sw) |
| 20% | +36.1% (k4, 20 sw) | +34.5% (k4, 0 sw) | +36.1% (k4, 20 sw) |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r; gpu1: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r; gpu2: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r; gpu3: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r; gpu1: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r; gpu2: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r; gpu3: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 1020MHz x16t/1r | 1335MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r; gpu1: 1020MHz x16t/1r | 1335MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r; gpu2: 1020MHz x16t/1r | 1335MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r; gpu3: 1020MHz x16t/1r | 1335MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r | 1020MHz x16t/1r | 1380MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu1: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu2: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu3: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu1: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu2: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu3: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1020MHz x96t/24r; gpu1: 1020MHz x96t/24r; gpu2: 1020MHz x96t/24r; gpu3: 1020MHz x96t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 480MHz x16t/1r | 1110MHz x16t/1r | 480MHz x16t/1r | 1155MHz x16t/1r | 480MHz x16t/1r | 1110MHz x16t/1r; gpu1: 480MHz x16t/1r | 1110MHz x16t/1r | 480MHz x16t/1r | 1155MHz x16t/1r | 480MHz x16t/1r | 1110MHz x16t/1r; gpu2: 480MHz x16t/1r | 1110MHz x16t/1r | 480MHz x16t/1r | 1155MHz x16t/1r | 480MHz x16t/1r | 1110MHz x16t/1r; gpu3: 480MHz x16t/1r | 1110MHz x16t/1r | 480MHz x16t/1r | 1155MHz x16t/1r | 480MHz x16t/1r | 1110MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
