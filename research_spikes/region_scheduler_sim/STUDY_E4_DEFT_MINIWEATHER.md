# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## L40S: DEFT miniweather (72 tasks, DEFT L40S task profiles, 155 clocks)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 1048 ms, 568.8 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +5.9% (k3) | - | +14.9% (k3) | +12.1% (k3) | - | - | **+14.9%** (heft+static, k3) | +9.6% |
| 3% | +5.9% (k3) | - | +14.9% (k3) | +12.1% (k3) | - | - | **+14.9%** (heft+static, k3) | +9.6% |
| 5% | +6.0% (k3) | - | +15.4% (k3) | +13.1% (k3) | - | - | **+15.4%** (heft+static, k3) | +10.0% |
| 8% | +8.3% (k3) | - | +15.8% (k3) | +13.4% (k3) | - | - | **+15.8%** (heft+static, k3) | +8.1% |
| 10% | +8.8% (k3) | - | +15.8% (k3) | +13.4% (k3) | - | - | **+15.8%** (heft+static, k3) | +7.7% |
| 15% | +10.1% (k3) | - | +15.8% (k3) | +13.4% (k3) | - | - | **+15.8%** (heft+static, k3) | +6.3% |
| 20% | +11.4% (k3) | - | +15.8% (k3) | +13.4% (k3) | - | - | **+15.8%** (heft+static, k3) | +4.9% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | -0.0% | - | +4.8% | -2.6% | - | - | +4.8% |
| 3% | -0.0% | - | +4.8% | -2.6% | - | - | +4.8% |
| 5% | -0.0% | - | +5.3% | -2.2% | - | - | +5.3% |
| 8% | -0.0% | - | +5.8% | -2.2% | - | - | +5.8% |
| 10% | -0.0% | - | +5.8% | -2.2% | - | - | +5.8% |
| 15% | -0.0% | - | +5.6% | -2.2% | - | - | +5.6% |
| 20% | -0.0% | - | +5.6% | -2.2% | - | - | +5.6% |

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

