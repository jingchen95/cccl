# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: DEFT miniweather (72 tasks, deft_curves_g5k profile (A100, 10 clocks))

Default CUDASTF (k=4, user placement, one graph, boost clocks): 298 ms, 277.3 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +14.2% (k3) | +12.3% (k3) | +30.6% (k3) | +24.4% (k3) | - | - | **+30.6%** (heft+static, k3) | +19.2% |
| 3% | +20.8% (k3) | +20.8% (k3) | +33.2% (k3) | +31.0% (k3) | - | - | **+33.2%** (heft+static, k3) | +15.6% |
| 5% | +29.1% (k3) | +20.8% (k3) | +36.6% (k3) | +32.6% (k3) | - | - | **+36.6%** (heft+static, k3) | +10.6% |
| 8% | +33.5% (k3) | +33.5% (k3) | +38.4% (k3) | +35.1% (k3) | - | - | **+38.4%** (heft+static, k3) | +7.4% |
| 10% | +33.5% (k3) | +33.5% (k3) | +38.4% (k3) | +35.1% (k3) | - | - | **+38.4%** (heft+static, k3) | +7.4% |
| 15% | +33.5% (k3) | +33.5% (k3) | +38.4% (k3) | +35.1% (k3) | - | - | **+38.4%** (heft+static, k3) | +7.4% |
| 20% | +33.5% (k3) | +33.5% (k3) | +38.4% (k3) | +35.1% (k3) | - | - | **+38.4%** (heft+static, k3) | +7.4% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +2.0% | +0.2% | +21.4% | +12.4% | - | - | +21.4% |
| 3% | +8.6% | +8.6% | +24.0% | +18.7% | - | - | +24.0% |
| 5% | +16.6% | +8.6% | +26.6% | +20.2% | - | - | +26.6% |
| 8% | +20.7% | +20.7% | +27.7% | +22.4% | - | - | +27.7% |
| 10% | +20.7% | +20.7% | +27.7% | +22.4% | - | - | +27.7% |
| 15% | +20.7% | +20.7% | +27.7% | +22.4% | - | - | +27.7% |
| 20% | +20.7% | +20.7% | +27.7% | +22.4% | - | - | +27.7% |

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

