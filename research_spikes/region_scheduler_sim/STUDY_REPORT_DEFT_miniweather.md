# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## L40S: DEFT miniweather (72 tasks, DEFT L40S task profiles, 155 clocks) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 1048 ms, 527.9 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +2.3% (k3) | +6.3% (k3) | +5.4% (k3) | - | **+6.3%** (heft+static, k3) | +4.2% |
| 3% | +2.3% (k3) | +6.3% (k3) | +5.4% (k3) | - | **+6.3%** (heft+static, k3) | +4.2% |
| 5% | +4.5% (k3) | +7.4% (k3) | +7.4% (k3) | - | **+7.4%** (heft+static, k3) | +3.0% |
| 8% | +6.8% (k3) | +8.2% (k3) | +8.2% (k3) | - | **+8.2%** (heft+static, k3) | +1.5% |
| 10% | +7.0% (k3) | +8.2% (k3) | +8.2% (k3) | - | **+8.2%** (heft+static, k3) | +1.3% |
| 15% | +8.2% (k3) | +8.8% (k3) | +8.8% (k3) | - | **+8.8%** (heft+static, k3) | +0.6% |
| 20% | +9.1% (k3) | +9.1% (k3) | +9.1% (k3) | - | **+9.1%** (heft+uniform, k3) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +2.3% | +6.3% | +5.4% | - | +6.3% |
| 3% | +2.3% | +6.3% | +5.4% | - | +6.3% |
| 5% | +4.5% | +7.4% | +7.4% | - | +7.4% |
| 8% | +6.8% | +8.1% | +8.1% | - | +8.1% |
| 10% | +7.0% | +8.2% | +8.1% | - | +8.2% |
| 15% | +8.2% | +8.8% | +8.8% | - | +8.8% |
| 20% | +9.1% | +9.1% | +9.1% | - | +9.1% |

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

