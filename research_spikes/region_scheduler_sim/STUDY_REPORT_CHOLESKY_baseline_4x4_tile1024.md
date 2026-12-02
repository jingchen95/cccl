# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## L40S: Cholesky baseline_4x4_tile1024 (20 tasks; regions = one kind of one iteration)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 32 ms, 5.4 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +2.4% (k3) | +2.7% (k3) | +2.7% (k3) | - | **+2.7%** (heft+static, k3) | +0.3% |
| 3% | +2.4% (k3) | +2.7% (k3) | +2.7% (k3) | - | **+2.7%** (heft+static, k3) | +0.3% |
| 5% | +2.4% (k3) | +2.7% (k3) | +2.7% (k3) | - | **+2.7%** (heft+static, k3) | +0.3% |
| 8% | +2.4% (k3) | +2.7% (k3) | +2.7% (k3) | - | **+2.7%** (heft+static, k3) | +0.3% |
| 10% | +2.4% (k3) | +2.7% (k3) | +2.7% (k3) | - | **+2.7%** (heft+static, k3) | +0.3% |
| 15% | +2.5% (k2) | +2.7% (k3) | +2.7% (k3) | - | **+2.7%** (heft+static, k3) | +0.2% |
| 20% | +2.5% (k2) | +2.7% (k3) | +2.7% (k3) | - | **+2.7%** (heft+static, k3) | +0.2% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | -1.6% | -1.3% | -1.3% | - | -1.3% |
| 3% | -1.6% | -1.3% | -1.3% | - | -1.3% |
| 5% | -1.6% | -1.3% | -1.3% | - | -1.3% |
| 8% | -1.6% | -1.3% | -1.3% | - | -1.3% |
| 10% | -1.6% | -1.3% | -1.3% | - | -1.3% |
| 15% | -1.6% | -1.3% | -1.3% | - | -1.3% |
| 20% | -1.6% | -1.3% | -1.3% | - | -1.3% |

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

