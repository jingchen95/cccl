# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## L40S: Cholesky larger_6x6_tile1024 (56 tasks; regions = one kind of one iteration)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 61 ms, 15.1 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +2.2% (k3) | +2.5% (k3) | +2.2% (k3) | - | **+2.5%** (heft+static, k3) | +0.3% |
| 3% | +2.2% (k3) | +3.0% (k3) | +2.2% (k3) | - | **+3.0%** (heft+static, k3) | +0.8% |
| 5% | +3.2% (k3) | +3.4% (k3) | +3.4% (k3) | - | **+3.4%** (heft+static, k3) | +0.2% |
| 8% | +3.5% (k3) | +3.6% (k3) | +3.5% (k3) | - | **+3.6%** (heft+static, k3) | +0.0% |
| 10% | +3.6% (k3) | +3.6% (k3) | +3.5% (k3) | - | **+3.6%** (heft+static, k3) | +0.0% |
| 15% | +3.6% (k3) | +3.7% (k3) | +3.7% (k3) | - | **+3.7%** (heft+static, k3) | +0.1% |
| 20% | +3.6% (k3) | +3.7% (k3) | +3.7% (k3) | - | **+3.7%** (heft+static, k3) | +0.1% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | -1.1% | -0.9% | -0.9% | - | -0.9% |
| 3% | -1.1% | -0.9% | -0.9% | - | -0.9% |
| 5% | -1.1% | -0.9% | -0.9% | - | -0.9% |
| 8% | -1.1% | -0.9% | -0.9% | - | -0.9% |
| 10% | -1.1% | -0.9% | -0.9% | - | -0.9% |
| 15% | -1.1% | -0.9% | -0.9% | - | -0.9% |
| 20% | -1.1% | -0.9% | -0.9% | - | -0.9% |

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

