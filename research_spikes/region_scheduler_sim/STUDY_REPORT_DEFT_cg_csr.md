# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## L40S: DEFT cg_csr (285 tasks, DEFT L40S task profiles, 155 clocks) [deadline relative to HEFT@f_max]

Default CUDASTF (k=4, user placement, one graph, boost clocks): 4301 ms, 1069.2 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+static/GPU | HEFT+offline DP | online region scheduler | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|
| 2% | +20.3% (k3) | +20.6% (k3) | +20.6% (k3) | - | **+20.6%** (heft+static, k3) | +0.4% |
| 3% | +20.8% (k3) | +20.8% (k3) | +20.8% (k3) | - | **+20.8%** (heft+static, k3) | +0.0% |
| 5% | +20.8% (k3) | +20.8% (k3) | +20.8% (k3) | - | **+20.8%** (heft+static, k3) | +0.0% |
| 8% | +20.8% (k3) | +20.8% (k3) | +20.8% (k3) | - | **+20.8%** (heft+static, k3) | +0.0% |
| 10% | +20.8% (k3) | +20.8% (k3) | +20.8% (k3) | - | **+20.8%** (heft+static, k3) | +0.0% |
| 15% | +20.8% (k3) | +20.8% (k3) | +20.8% (k3) | - | **+20.8%** (heft+static, k3) | +0.0% |
| 20% | +28.8% (k1) | +28.8% (k1) | +27.3% (k1) | - | **+28.8%** (heft+uniform, k1) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | static | DP | online (best G) | planner |
|---|---|---|---|---|---|
| 2% | +18.1% | +19.4% | +19.4% | - | +19.4% |
| 3% | +18.5% | +19.4% | +19.4% | - | +19.4% |
| 5% | +18.5% | +19.4% | +19.4% | - | +19.4% |
| 8% | +18.5% | +19.4% | +19.4% | - | +19.4% |
| 10% | +18.5% | +19.4% | +19.4% | - | +19.4% |
| 15% | +18.5% | +19.4% | +19.4% | - | +19.4% |
| 20% | +18.5% | +19.4% | +19.4% | - | +19.4% |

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

