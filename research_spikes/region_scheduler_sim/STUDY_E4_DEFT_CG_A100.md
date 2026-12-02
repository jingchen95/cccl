# Region scheduler study (simulated, calibrated model)

Energy savings vs the default CUDASTF execution (user batch round-robin placement on all GPUs, one CUDA graph, boost clocks) under a deadline of (1 + slack) x default time. Allocated-energy accounting (only the GPUs a plan uses are charged). Simulator validated on the measured single-GPU A100 sweep: time error 0.1%, energy +5.7% bias (island gains over-estimated by ~2 points, see validation_A100.csv).

## A100: DEFT cg_csr (285 tasks, deft_curves_g5k profile (A100, 10 clocks))

Default CUDASTF (k=4, user placement, one graph, boost clocks): 718 ms, 331.5 J. Transfer model: measured chuc NVLink (operator_curves_g5k job 2231139).

### Energy vs default, best GPU count per policy (k in parentheses)

| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |
|---|---|---|---|---|---|---|---|---|
| 2% | +70.4% (k1) | +68.6% (k1) | +70.4% (k1) | +70.2% (k1) | - | - | **+70.4%** (heft+uniform, k1) | +0.0% |
| 3% | +70.4% (k1) | +68.6% (k1) | +70.4% (k1) | +70.2% (k1) | - | - | **+70.4%** (heft+uniform, k1) | +0.0% |
| 5% | +70.9% (k1) | +68.6% (k1) | +70.9% (k1) | +70.9% (k1) | - | - | **+70.9%** (heft+uniform, k1) | +0.0% |
| 8% | +71.4% (k1) | +68.6% (k1) | +71.4% (k1) | +70.9% (k1) | - | - | **+71.4%** (heft+uniform, k1) | +0.0% |
| 10% | +71.4% (k1) | +68.6% (k1) | +71.4% (k1) | +70.9% (k1) | - | - | **+71.4%** (heft+uniform, k1) | +0.0% |
| 15% | +71.4% (k1) | +68.6% (k1) | +71.4% (k1) | +70.9% (k1) | - | - | **+71.4%** (heft+uniform, k1) | +0.0% |
| 20% | +71.4% (k1) | +68.6% (k1) | +71.4% (k1) | +70.9% (k1) | +68.6% (k1, G1, 0 sw) | - | **+71.4%** (heft+uniform, k1) | +0.0% |

### Same GPU count (k = 4): what each decision adds

| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |
|---|---|---|---|---|---|---|---|
| 2% | +12.2% | +12.2% | +20.8% | +1.8% | - | - | +20.8% |
| 3% | +12.2% | +12.2% | +20.8% | +1.8% | - | - | +20.8% |
| 5% | +12.2% | +12.2% | +20.8% | +1.8% | - | - | +20.8% |
| 8% | +12.2% | +12.2% | +20.8% | +1.8% | - | - | +20.8% |
| 10% | +12.2% | +12.2% | +20.8% | +1.8% | - | - | +20.8% |
| 15% | +12.2% | +12.2% | +20.8% | +1.8% | - | - | +20.8% |
| 20% | +12.2% | +12.2% | +20.8% | +1.8% | - | - | +20.8% |

### Online scheduler by region granularity (energy vs default, best k)

| slack | G=1 | G=4 | G=16 |
|---|---|---|---|
| 2% | - | - | - |
| 3% | - | - | - |
| 5% | - | - | - |
| 8% | - | - | - |
| 10% | - | - | - |
| 15% | - | - | - |
| 20% | +68.6% (k1, 0 sw) | - | - |

### Plans chosen by the online scheduler (best G and k)

- 20%: gpu0: 480MHz x285t/285r  
  kind mix gpu0: task 8 0%, task 5 0%, copy 1%, SPMV 10%, -= vector 0%, task 60 0%, task 74 0%, DOT 20%, AXPY 20%, task 87 0%, SCALE 9%, task 113 0%, task 121 0%, task 132 0%, task 143 0%, task 149 0%, task 160 0%, task 178 0%, task 185 0%, task 197 0%, task 215 0%, task 223 0%, task 236 0%, task 255 0%, task 262 0%, task 274 0%, task 297 0%, task 304 0%, task 317 0%, task 335 0%, task 342 0%, task 356 0%, task 370 0%, task 376 0%, task 390 0%, task 406 0%, task 414 0%, task 427 0%, task 445 0%, task 453 0%, task 466 0%, task 479 0%, task 488 0%, task 503 0%, task 517 0%, task 523 0%, task 538 0%, task 553 0%, task 560 0%, task 574 0%, task 591 0%, task 599 0%, task 613 0%, task 629 0%, task 637 0%, task 651 0%, task 667 0%, task 673 0%, task 685 0%, task 700 0%, task 708 0%, task 722 0%, task 737 0%, task 746 0%, task 758 0%, task 774 0%, task 780 0%, task 793 0%, task 808 0%, task 815 0%, task 830 0%, task 845 0%, task 853 0%, task 866 0%, task 881 0%, task 888 0%, task 902 0%, task 919 0%, task 927 0%, task 941 0%, task 956 0%, task 964 0%, task 979 0%, task 994 0%, task 1002 0%, task 1015 0%, task 1033 0%, task 1040 0%, task 1053 0%, task 1070 0%, task 1078 0%, wait 10%
