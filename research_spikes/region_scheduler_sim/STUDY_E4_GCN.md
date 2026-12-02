# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 64 batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 2216 ms, 2639.1 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +5.2% (k4) | +8.7% (k4) | +5.2% (k4) | +6.5% (k4) | +8.8% (k4, G16, 12 sw) | +34.7% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.7%** (heft+cosched, k4) | +31.1% |
| 3% | +10.5% (k4) | +8.7% (k4) | +10.5% (k4) | +6.5% (k4) | +12.5% (k4, G16, 12 sw) | +34.7% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.7%** (heft+cosched, k4) | +27.1% |
| 5% | +21.0% (k4) | +17.0% (k4) | +21.0% (k4) | +19.8% (k4) | +22.0% (k4, G16, 20 sw) | +34.7% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.7%** (heft+cosched, k4) | +17.3% |
| 8% | +27.5% (k4) | +26.4% (k4) | +27.5% (k4) | +26.7% (k4) | +28.3% (k4, G16, 20 sw) | +34.7% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.7%** (heft+cosched, k4) | +9.9% |
| 10% | +29.5% (k4) | +29.5% (k4) | +29.5% (k4) | +26.7% (k4) | +29.1% (k4, G16, 20 sw) | +34.7% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.7%** (heft+cosched, k4) | +7.4% |
| 15% | +33.2% (k4) | +33.2% (k4) | +33.2% (k4) | +33.2% (k4) | +33.0% (k4, G4, 0 sw) | +34.7% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+34.7%** (heft+cosched, k4) | +2.3% |
| 20% | +33.2% (k4) | +33.2% (k4) | +33.2% (k4) | +34.4% (k4) | +35.2% (k4, G16, 20 sw) | +34.7% (k4, gpu0: [split 54] 1020MHz, t 0.91x) | **+35.2%** (online_G16, k4) | +3.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +5.2% | +8.7% | +5.2% | +6.5% | +8.8% | +34.7% | +34.7% |
| 3% | +10.5% | +8.7% | +10.5% | +6.5% | +12.5% | +34.7% | +34.7% |
| 5% | +21.0% | +17.0% | +21.0% | +19.8% | +22.0% | +34.7% | +34.7% |
| 8% | +27.5% | +26.4% | +27.5% | +26.7% | +28.3% | +34.7% | +34.7% |
| 10% | +29.5% | +29.5% | +29.5% | +26.7% | +29.1% | +34.7% | +34.7% |
| 15% | +33.2% | +33.2% | +33.2% | +33.2% | +33.0% | +34.7% | +34.7% |
| 20% | +33.2% | +33.2% | +33.2% | +34.4% | +35.2% | +34.7% | +35.2% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +8.8% (k4, 12 sw) | +5.4% (k4, 4 sw) | +8.8% (k4, 12 sw) |
| 3% | +12.5% (k4, 12 sw) | +12.0% (k4, 12 sw) | +12.5% (k4, 12 sw) |
| 5% | +22.0% (k4, 20 sw) | +20.9% (k4, 0 sw) | +22.0% (k4, 20 sw) |
| 8% | +28.3% (k4, 20 sw) | +22.8% (k4, 20 sw) | +28.3% (k4, 20 sw) |
| 10% | +29.1% (k4, 20 sw) | +26.9% (k4, 20 sw) | +29.1% (k4, 20 sw) |
| 15% | +32.7% (k4, 0 sw) | +33.0% (k4, 0 sw) | +32.1% (k4, 12 sw) |
| 20% | +35.2% (k4, 20 sw) | +33.5% (k4, 32 sw) | +35.2% (k4, 20 sw) |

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

## L40S: GCN 3 layers x 64 batches (spmm_n2m_d16_f256 + gemm_m2m_k256_n256)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 3163 ms, 3023.2 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +18.3% (k4) | - | +18.3% (k4) | +16.8% (k4) | +17.4% (k4, G16, 12 sw) | - | **+18.3%** (heft+uniform, k4) | +0.0% |
| 3% | +19.0% (k4) | - | +19.0% (k4) | +19.1% (k4) | +18.1% (k4, G16, 20 sw) | - | **+19.1%** (heft+dp, k4) | +0.2% |
| 5% | +19.0% (k4) | - | +19.0% (k4) | +19.1% (k4) | +18.1% (k4, G16, 20 sw) | - | **+19.1%** (heft+dp, k4) | +0.2% |
| 8% | +19.0% (k4) | - | +19.0% (k4) | +19.1% (k4) | +18.1% (k4, G16, 20 sw) | - | **+19.1%** (heft+dp, k4) | +0.2% |
| 10% | +19.0% (k4) | - | +19.0% (k4) | +19.1% (k4) | +18.1% (k4, G16, 20 sw) | - | **+19.1%** (heft+dp, k4) | +0.2% |
| 15% | +19.0% (k4) | - | +19.0% (k4) | +19.1% (k4) | +18.1% (k4, G16, 20 sw) | - | **+19.1%** (heft+dp, k4) | +0.2% |
| 20% | +19.0% (k4) | - | +19.0% (k4) | +19.1% (k4) | +18.1% (k4, G16, 20 sw) | - | **+19.1%** (heft+dp, k4) | +0.2% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +18.3% | - | +18.3% | +16.8% | +17.4% | - | +18.3% |
| 3% | +19.0% | - | +19.0% | +19.1% | +18.1% | - | +19.1% |
| 5% | +19.0% | - | +19.0% | +19.1% | +18.1% | - | +19.1% |
| 8% | +19.0% | - | +19.0% | +19.1% | +18.1% | - | +19.1% |
| 10% | +19.0% | - | +19.0% | +19.1% | +18.1% | - | +19.1% |
| 15% | +19.0% | - | +19.0% | +19.1% | +18.1% | - | +19.1% |
| 20% | +19.0% | - | +19.0% | +19.1% | +18.1% | - | +19.1% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | +17.4% (k4, 12 sw) | +16.6% (k4, 4 sw) | +17.4% (k4, 12 sw) |
| 3% | +18.1% (k4, 20 sw) | +16.6% (k4, 4 sw) | +18.1% (k4, 20 sw) |
| 5% | +18.1% (k4, 20 sw) | +17.4% (k4, 0 sw) | +18.1% (k4, 20 sw) |
| 8% | +18.1% (k4, 20 sw) | +17.4% (k4, 0 sw) | +18.1% (k4, 20 sw) |
| 10% | +18.1% (k4, 20 sw) | +17.4% (k4, 0 sw) | +18.1% (k4, 20 sw) |
| 15% | +18.1% (k4, 20 sw) | +17.4% (k4, 0 sw) | +18.1% (k4, 20 sw) |
| 20% | +18.1% (k4, 20 sw) | +17.4% (k4, 0 sw) | +18.1% (k4, 20 sw) |

### Plans chosen by the online scheduler (best G and k)

- 2%: gpu0: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x48t/3r; gpu1: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x48t/3r; gpu2: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x48t/3r; gpu3: 1200MHz x16t/1r | 1980MHz x16t/1r | 1200MHz x16t/1r | 1500MHz x48t/3r  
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
