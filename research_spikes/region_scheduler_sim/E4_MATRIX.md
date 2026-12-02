# E4 matrix: planner pick per workload x platform x slack (simulated, calibrated model; energy saving vs stock CUDASTF)

| workload | platform | slack | planner pick | k | planner % | uniform % | pick − uniform |
|---|---|---|---|---|---|---|---|
| Cholesky larger_6x6_tile1024 | L40S | 2% | uniform | 3 | +10.4 | +10.4 | +0.0 |
| Cholesky larger_6x6_tile1024 | L40S | 5% | uniform | 3 | +10.4 | +10.4 | +0.0 |
| Cholesky larger_6x6_tile1024 | L40S | 10% | uniform | 3 | +10.4 | +10.4 | +0.0 |
| DEFT cg_csr | L40S | 2% | uniform | 1 | +58.1 | +58.1 | +0.0 |
| DEFT cg_csr | L40S | 5% | uniform | 1 | +58.1 | +58.1 | +0.0 |
| DEFT cg_csr | L40S | 10% | uniform | 1 | +58.1 | +58.1 | +0.0 |
| DEFT cg_csr | A100 | 2% | uniform | 1 | +70.4 | +70.4 | +0.0 |
| DEFT cg_csr | A100 | 5% | uniform | 1 | +70.9 | +70.9 | +0.0 |
| DEFT cg_csr | A100 | 10% | uniform | 1 | +71.4 | +71.4 | +0.0 |
| DEFT miniweather | L40S | 2% | per-GPU static | 3 | +14.9 | +5.9 | +9.0 |
| DEFT miniweather | L40S | 5% | per-GPU static | 3 | +15.4 | +6.0 | +9.4 |
| DEFT miniweather | L40S | 10% | per-GPU static | 3 | +15.8 | +8.8 | +7.0 |
| DEFT miniweather | A100 | 2% | per-GPU static | 3 | +30.6 | +14.2 | +16.5 |
| DEFT miniweather | A100 | 5% | per-GPU static | 3 | +36.6 | +29.1 | +7.5 |
| DEFT miniweather | A100 | 10% | per-GPU static | 3 | +38.4 | +33.5 | +4.9 |
| GCN equal sizes | A100 | 2% | SM co-scheduling | 4 | +34.7 | +5.2 | +29.5 |
| GCN equal sizes | A100 | 5% | SM co-scheduling | 4 | +34.7 | +21.0 | +13.7 |
| GCN equal sizes | A100 | 10% | SM co-scheduling | 4 | +34.7 | +29.5 | +5.2 |
| GCN equal sizes | H200 | 2% | uniform | 4 | +2.1 | +2.1 | +0.0 |
| GCN equal sizes | H200 | 5% | uniform | 4 | +8.2 | +8.2 | +0.0 |
| GCN equal sizes | H200 | 10% | uniform | 4 | +11.1 | +11.1 | +0.0 |
| GCN equal sizes | L40S | 2% | uniform | 4 | +18.3 | +18.3 | +0.0 |
| GCN equal sizes | L40S | 5% | DP islands | 4 | +19.1 | +19.0 | +0.1 |
| GCN equal sizes | L40S | 10% | DP islands | 4 | +19.1 | +19.0 | +0.1 |
| GCN mixed sizes | A100 | 2% | SM co-scheduling | 4 | +37.4 | +16.0 | +21.4 |
| GCN mixed sizes | A100 | 5% | SM co-scheduling | 4 | +37.4 | +28.2 | +9.2 |
| GCN mixed sizes | A100 | 10% | SM co-scheduling | 4 | +37.4 | +35.7 | +1.7 |
| GCN mixed sizes | H200 | 2% | uniform | 4 | +5.4 | +5.4 | +0.0 |
| GCN mixed sizes | H200 | 5% | uniform | 4 | +8.7 | +8.7 | +0.0 |
| GCN mixed sizes | H200 | 10% | uniform | 4 | +9.6 | +9.6 | +0.0 |
| GCN mixed sizes | L40S | 2% | uniform | 4 | +25.0 | +25.0 | +0.0 |
| GCN mixed sizes | L40S | 5% | uniform | 4 | +25.0 | +25.0 | +0.0 |
| GCN mixed sizes | L40S | 10% | uniform | 4 | +25.0 | +25.0 | +0.0 |

## Notes added 2026-10-15 (after the A100 mixed-graph and Cholesky round-3 replays)

- "GCN mixed sizes / A100 / SM co-scheduling +37.4%" is a model number that the replay contradicts:
  measured, the co-scheduled plans reach 0.83x (2% slack) to 0.70x (10%) of the stock energy while
  per-GPU static clocks reach 0.715x / 0.634x, and the planner's actual pick on that replay was static
  (zero regret to 10% slack, `planned_gcn_stf/G2_REPORT_A100_MIXED.md`). The co-scheduling model now
  uses the measured mixed-size pairs (energy within 3%) but still under-predicts the co-scheduled
  makespan by 12-17% on mixed sizes (the SpMM lane's throughput; standalone SM curves of the 1M and
  2M x 32 shapes are being measured, OAR 2232712). Quote this row as "model, not confirmed" until then;
  the equal-size A100 row is measured (0.92x time / 0.63x energy, zero regret).
- The Cholesky rows are now computed under the graph-backend semantics (`Plan.region_deps`, fitted
  on the round-3 replay, time MAPE 4.5% / energy ~6%); the planner's prediction is unchanged (uniform
  k = 3, +10.4%). Round 4 (Slurm 276040) replays the plans made under this model.
- H200 rows are now measured (OAR 2232677 / 2232678, `planned_gcn_stf/G2_REPORT_H200*.md`): the
  planner's uniform-only prediction holds on equal sizes (zero regret 2-20%, 0.95x at 2% to 0.87x at
  20%), and on mixed sizes per-GPU static clocks beat uniform by +8 to +3 points at 0-5% slack
  (mechanism B on a third platform). Cholesky L40S round 4 (Slurm 276040) confirms the k = 3 pick at
  15-20% slack with the model gate passed (4.6% / 5.9%).
