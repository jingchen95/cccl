# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 64 batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 2216 ms, 2884.5 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|
| 2% | +3.8% (k4) | +3.8% (k4) | +6.9% (k4) | +7.6% (k4, G16, 12 sw) | +38.9% (k4, gpu0: [split 54] 1020MHz, t 0.89x) | **+38.9%** (heft+cosched, k4) | +36.5% |
| 3% | +9.8% (k4) | +9.8% (k4) | +6.9% (k4) | +13.3% (k4, G16, 12 sw) | +38.9% (k4, gpu0: [split 54] 1020MHz, t 0.89x) | **+38.9%** (heft+cosched, k4) | +32.3% |
| 5% | +19.2% (k4) | +19.2% (k4) | +21.0% (k4) | +23.0% (k4, G16, 20 sw) | +38.9% (k4, gpu0: [split 54] 1020MHz, t 0.89x) | **+38.9%** (heft+cosched, k4) | +24.4% |
| 8% | +23.6% (k4) | +23.6% (k4) | +27.3% (k4) | +28.7% (k4, G16, 20 sw) | +38.9% (k4, gpu0: [split 54] 1020MHz, t 0.89x) | **+38.9%** (heft+cosched, k4) | +20.0% |
| 10% | +27.0% (k4) | +27.0% (k4) | +27.3% (k4) | +30.0% (k4, G16, 20 sw) | +38.9% (k4, gpu0: [split 54] 1020MHz, t 0.89x) | **+38.9%** (heft+cosched, k4) | +16.3% |
| 15% | +34.9% (k4) | +34.9% (k4) | +34.9% (k4) | +34.8% (k4, G4, 0 sw) | +38.9% (k4, gpu0: [split 54] 1020MHz, t 0.89x) | **+38.9%** (heft+cosched, k4) | +6.1% |
| 20% | +35.1% (k4) | +35.1% (k4) | +35.4% (k4) | +35.0% (k4, G4, 0 sw) | +38.9% (k4, gpu0: [split 54] 1020MHz, t 0.89x) | **+38.9%** (heft+cosched, k4) | +5.9% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|
| 2% | +3.8% | +3.8% | +6.9% | +7.6% | +38.9% | +38.9% |
| 3% | +9.8% | +9.8% | +6.9% | +13.3% | +38.9% | +38.9% |
| 5% | +19.2% | +19.2% | +21.0% | +23.0% | +38.9% | +38.9% |
| 8% | +23.6% | +23.6% | +27.3% | +28.7% | +38.9% | +38.9% |
| 10% | +27.0% | +27.0% | +27.3% | +30.0% | +38.9% | +38.9% |
| 15% | +34.9% | +34.9% | +34.9% | +34.8% | +38.9% | +38.9% |
| 20% | +35.1% | +35.1% | +35.4% | +35.0% | +38.9% | +38.9% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +7.6% (k4, 12 sw) | +4.9% (k4, 4 sw) | +7.6% (k4, 12 sw) |
| 3% | +13.3% (k4, 12 sw) | +12.4% (k4, 12 sw) | +13.3% (k4, 12 sw) |
| 5% | +23.0% (k4, 20 sw) | +19.1% (k4, 0 sw) | +23.0% (k4, 20 sw) |
| 8% | +28.7% (k4, 20 sw) | +24.0% (k4, 20 sw) | +28.7% (k4, 20 sw) |
| 10% | +30.0% (k4, 20 sw) | +28.2% (k4, 20 sw) | +30.0% (k4, 20 sw) |
| 15% | +34.5% (k4, 0 sw) | +34.8% (k4, 0 sw) | +34.3% (k4, 12 sw) |
| 20% | +34.9% (k4, 4 sw) | +35.0% (k4, 0 sw) | +34.9% (k4, 4 sw) |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r; gpu1: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r; gpu2: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r; gpu3: 1155MHz x16t/1r | 1410MHz x48t/3r | 1245MHz x16t/1r | 1410MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 3%: gpu0: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r; gpu1: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r; gpu2: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r; gpu3: 1020MHz x16t/1r | 1410MHz x48t/3r | 1020MHz x16t/1r | 1410MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 5%: gpu0: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r; gpu1: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r; gpu2: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r; gpu3: 975MHz x16t/1r | 1335MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r | 975MHz x16t/1r | 1380MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 8%: gpu0: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu1: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu2: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r; gpu3: 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r | 1020MHz x16t/1r | 1245MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 10%: gpu0: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu1: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu2: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r; gpu3: 975MHz x16t/1r | 1200MHz x16t/1r | 975MHz x16t/1r | 1155MHz x16t/1r | 975MHz x16t/1r | 1200MHz x16t/1r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 15%: gpu0: 1020MHz x96t/24r; gpu1: 1020MHz x96t/24r; gpu2: 1020MHz x96t/24r; gpu3: 1020MHz x96t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
- 20%: gpu0: 975MHz x96t/24r; gpu1: 975MHz x96t/24r; gpu2: 975MHz x96t/24r; gpu3: 975MHz x96t/24r  
  kind mix gpu0: spmm 50%, gemm 50%; gpu1: spmm 50%, gemm 50%; gpu2: spmm 50%, gemm 50%; gpu3: spmm 50%, gemm 50%
