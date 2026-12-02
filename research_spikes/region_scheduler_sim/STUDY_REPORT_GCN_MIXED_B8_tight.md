# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: GCN 3 layers x 8 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 353 ms, 327.2 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +3.4% (k4) | +13.6% (k4) | +11.5% (k4) | - | **+13.6%** (heft+static, k4) | +10.6% |
| 3% | +10.7% (k4) | +17.7% (k4) | +11.5% (k4) | - | **+17.7%** (heft+static, k4) | +7.9% |
| 5% | +21.8% (k4) | +24.8% (k4) | +21.8% (k4) | - | **+24.8%** (heft+static, k4) | +3.8% |
| 8% | +26.0% (k4) | +29.6% (k4) | +27.3% (k4) | - | **+29.6%** (heft+static, k4) | +4.9% |
| 10% | +28.6% (k4) | +31.1% (k4) | +27.9% (k4) | - | **+31.1%** (heft+static, k4) | +3.5% |
| 15% | +34.4% (k4) | +34.4% (k4) | +34.4% (k4) | - | **+34.4%** (heft+uniform, k4) | +0.0% |
| 20% | +34.4% (k4) | +34.5% (k4) | +34.5% (k4) | - | **+34.5%** (heft+static, k4) | +0.1% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +3.4% | +13.6% | +11.5% | - | +13.6% |
| 3% | +10.7% | +17.7% | +11.5% | - | +17.7% |
| 5% | +21.8% | +24.8% | +21.8% | - | +24.8% |
| 8% | +26.0% | +29.6% | +27.3% | - | +29.6% |
| 10% | +28.6% | +31.1% | +27.9% | - | +31.1% |
| 15% | +34.4% | +34.4% | +34.4% | - | +34.4% |
| 20% | +34.4% | +34.5% | +34.5% | - | +34.5% |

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


## L40S: GCN 3 layers x 8 batches of mixed graph sizes (1M/16, 2M/16, 2M/32; slack test) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 551 ms, 373.4 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +17.2% (k4) | +17.7% (k4) | +16.9% (k4) | - | **+17.7%** (heft+static, k4) | +0.6% |
| 3% | +18.4% (k4) | +18.5% (k4) | +18.5% (k4) | - | **+18.5%** (heft+static, k4) | +0.1% |
| 5% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | - | **+18.6%** (heft+uniform, k4) | +0.0% |
| 8% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | - | **+18.6%** (heft+uniform, k4) | +0.0% |
| 10% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | - | **+18.6%** (heft+uniform, k4) | +0.0% |
| 15% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | - | **+18.6%** (heft+uniform, k4) | +0.0% |
| 20% | +18.6% (k4) | +18.6% (k4) | +18.6% (k4) | - | **+18.6%** (heft+uniform, k4) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +17.2% | +17.7% | +16.9% | - | +17.7% |
| 3% | +18.4% | +18.5% | +18.5% | - | +18.5% |
| 5% | +18.6% | +18.6% | +18.6% | - | +18.6% |
| 8% | +18.6% | +18.6% | +18.6% | - | +18.6% |
| 10% | +18.6% | +18.6% | +18.6% | - | +18.6% |
| 15% | +18.6% | +18.6% | +18.6% | - | +18.6% |
| 20% | +18.6% | +18.6% | +18.6% | - | +18.6% |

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

