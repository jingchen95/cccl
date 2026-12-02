# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## L40S: Cholesky larger_6x6_tile1024 (56 tasks; regions = one kind of one iteration)

Default CUDASTF (k=4, user placement, one graph, boost clocks): 61 ms, 19.4 J. Transfer model: measured uranus PCIe (gnn_dlrm_full_dag/p2p_curve).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +10.4% (k3) | - | +10.4% (k3) | -5.0% (k3) | - | - | **+10.4%** (heft+uniform, k3) | +0.0% |
| 3% | +10.4% (k3) | - | +10.4% (k3) | -5.0% (k3) | - | - | **+10.4%** (heft+uniform, k3) | +0.0% |
| 5% | +10.4% (k3) | - | +10.4% (k3) | -2.9% (k3) | - | - | **+10.4%** (heft+uniform, k3) | +0.0% |
| 8% | +10.4% (k3) | - | +10.4% (k3) | -2.9% (k3) | - | - | **+10.4%** (heft+uniform, k3) | +0.0% |
| 10% | +10.4% (k3) | - | +10.4% (k3) | -2.9% (k3) | - | - | **+10.4%** (heft+uniform, k3) | +0.0% |
| 15% | +10.4% (k3) | - | +10.4% (k3) | -2.9% (k3) | - | - | **+10.4%** (heft+uniform, k3) | +0.0% |
| 20% | +10.4% (k3) | - | +10.4% (k3) | -2.9% (k3) | - | -77.5% (k4, gpu0: [split 56] defMHz/, t 1.18x) | **+10.4%** (heft+uniform, k3) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +0.9% | - | +0.9% | -20.2% | - | - | +0.9% |
| 3% | +0.9% | - | +0.9% | -20.2% | - | - | +0.9% |
| 5% | +0.9% | - | +0.9% | -20.2% | - | - | +0.9% |
| 8% | +0.9% | - | +0.9% | -20.2% | - | - | +0.9% |
| 10% | +0.9% | - | +0.9% | -20.2% | - | - | +0.9% |
| 15% | +0.9% | - | +0.9% | -20.2% | - | - | +0.9% |
| 20% | +0.9% | - | +0.9% | -20.2% | - | -77.5% | +0.9% |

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

