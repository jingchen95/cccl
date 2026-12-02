# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 8 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 353 ms, 352.8 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|
| 2% | +8.9% (k4) | +18.8% (k4) | +16.7% (k4) | - | +39.3% (k4, gpu0: [split 54] 1020MHz, t 0.72x) | **+39.3%** (heft+cosched, k4) | +33.3% |
| 3% | +15.6% (k4) | +22.6% (k4) | +16.7% (k4) | - | +39.3% (k4, gpu0: [split 54] 1020MHz, t 0.72x) | **+39.3%** (heft+cosched, k4) | +28.0% |
| 5% | +25.8% (k4) | +29.1% (k4) | +25.8% (k4) | - | +39.3% (k4, gpu0: [split 54] 1020MHz, t 0.72x) | **+39.3%** (heft+cosched, k4) | +18.1% |
| 8% | +29.5% (k4) | +33.5% (k4) | +31.1% (k4) | - | +39.3% (k4, gpu0: [split 54] 1020MHz, t 0.72x) | **+39.3%** (heft+cosched, k4) | +13.8% |
| 10% | +31.9% (k4) | +34.7% (k4) | +31.7% (k4) | - | +39.3% (k4, gpu0: [split 54] 1020MHz, t 0.72x) | **+39.3%** (heft+cosched, k4) | +10.9% |
| 15% | +37.0% (k4) | +37.0% (k4) | +37.6% (k4) | - | +39.3% (k4, gpu0: [split 54] 1020MHz, t 0.72x) | **+39.3%** (heft+cosched, k4) | +3.6% |
| 20% | +37.0% (k4) | +37.0% (k4) | +37.6% (k4) | - | +39.3% (k4, gpu0: [split 54] 1020MHz, t 0.72x) | **+39.3%** (heft+cosched, k4) | +3.6% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|
| 2% | +8.9% | +18.8% | +16.7% | - | +39.3% | +39.3% |
| 3% | +15.6% | +22.6% | +16.7% | - | +39.3% | +39.3% |
| 5% | +25.8% | +29.1% | +25.8% | - | +39.3% | +39.3% |
| 8% | +29.5% | +33.5% | +31.1% | - | +39.3% | +39.3% |
| 10% | +31.9% | +34.7% | +31.7% | - | +39.3% | +39.3% |
| 15% | +37.0% | +37.0% | +37.6% | - | +39.3% | +39.3% |
| 20% | +37.0% | +37.0% | +37.6% | - | +39.3% | +39.3% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | - | - | - |
| 3% | - | - | - |
| 5% | - | - | - |
| 8% | - | - | - |
| 10% | - | - | - |
| 15% | - | - | - |
| 20% | - | - | - |

### Plans chosen by the online scheduler (best G and k)

