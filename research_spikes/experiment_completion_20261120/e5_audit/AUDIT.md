# E5: execution audit (CPU, existing records) and implementation contract

Stage: `retrospective_analysis`. No historical freeze or result was modified; new findings are recorded here.

## 1. L40S Cholesky 281794: the omitted pre-freeze copy-source check, now run

- **Tool and output:** `region_scheduler_sim/copy_source_check.py` was run on every materialized plan, against its `peer_copies.csv`. Full log: `l40s_cholesky_281794_copy_source_check.txt`.

| family | plans | result |
|---|---|---|
| own (14 plans) and default_k4 | 15 | MATCH: model copy sources equal the executor's |
| heft (heft_k4_fmax = the reference, uniform_s5, uniform_s10, dp_s5) | 4 (+ default) | MISMATCH: 115 of 595 regions read a different source GPU. Copy counts (827) and bytes (111.00 GB) are identical; only the (src, dst) distribution differs. |

- **Status of the historical result:**
  - The L40S transfer model is a single pair-uniform PCIe fit (`platforms.py`, the L40S `fit_transfer` with no per-pair table), so the mismatch changes no priced cost in the frozen predictions.
  - It may change link contention and copy ordering, which the model does not represent.
  - By the 2026-10-30 rule in `copy_source_check.py`, a mismatching plan has no valid **per-pair** prediction. On this platform no per-pair prediction was made.
  - The 281794 results stand as recorded, and this caveat applies to the reference and the heft-family plans.
  - The same caveat is declared in the E1 follow-up bundle.

## 2. Replay entry clock (dynamic plans)

- **Model vs measurement:**
  - Frozen predictions call `simulate(initial_mhz=None)`: each GPU starts at its first region clock, with no entry transition.
  - In the measured protocol (1 warm-up and 1 measured replay, no clock reset between them) the measured replay starts at the warm-up's last clock.
  - `dvfs_transitions.csv` confirms the executor applies the transition at the first region inside the window. Example: QR `heft_k4_dp_s5` block 1, GPU 3, 1380→1110 MHz at region 4 of iteration 1.
- **Re-scored with `initial_mhz` = last clock** (`replay_entry_clock.py` → `replay_entry_clock.csv`):

  | plan | time effect | energy effect |
  |---|---|---|
  | QR `heft_k4_dp_s10` | +0.13% | +0.05% |
  | L40S `own_k4_dp_s15` | +0.05% | +0.05% |
  | other dynamic plans | 0 | ≤ 0.01% |

  No selection in the campaigns changes, because uniform and static plans have no entry transition. The model under-charges this term. A future version should simulate the steady-state entry, in a new version with a new freeze.
- **Bimodal transition cost:** a single measured transition took 83.7 ms (QR dp_s5, block 1, GPU 1), against about 6.5–12 ms typical. The model's A100 `switch_ms` is 9.1, so occasional long switches are not charged. This is consistent with the bimodal NVML cost already found on the boundary captures.

## 3. QR output contract

- **What is checked:** `planned_cholesky.cu` `verify_qr()` (lines 812-882) checks **R only**, via the Gram identity R^T R = A^T A, where A^T A is computed from the known input.
  - Positions: 512 pseudo-random (p, q) plus 3 per tile, 944 positions at 12x12.
  - Error: componentwise, accumulated in long double, against 4·γ_{N+1}. All diagonals must be finite.
- **What is not checked:** Q is never formed or applied. Householder reflectors and T factors are not validated (no orthogonality or reconstruction test).
- **Claim scope:** "QR" results validate the R factor at sampled positions. They do not validate the complete factorisation or the stored reflectors. Errors in UNMQR/TSMQR updates generally propagate into R and would be caught at the sampled positions, but that is indirect.

  If complete factors are to be claimed, add a test: apply Q^T to random vectors via the stored reflectors and check ||Q^T x|| = ||x|| and Q R x reconstruction. That would be a new executor version.

## 4. Implementation contract: final-selection path (for the writing agent)

Sources (local copies; `region_scheduler_sim/` is untracked in git, so identities are by sha256 in `e1_feedback_ablation/*/selection_records.json`):

| step | rule | source |
|---|---|---|
| reference r* | Fastest max-clock plan over all placement families at generation (`fast` vs `fast_heft`; `--ref-ms` imposes one campaign-wide reference). | `make_g2_cholesky_plans.py` ~180-190 |
| generation per slack and k | `search_uniform` over `[DEFAULT_CLOCK] + fine_grid` (lowest energy with T ≤ D). `search_static`: coordinate descent over per-GPU clocks starting from the uniform pick's clock. `offline_dp`: per-GPU DP. `dpmean`: island plan with each GPU at its time-weighted mean clock. | `policies.py` 117-151, 154-271; `make_g2_cholesky_plans.py` 196-217 |
| DP objective | Per unit: Σ E(f)·energy_factor(f) + λ_g T(f), plus switch energy + λ_g·switch time at clock changes. λ grid: {0} ∪ {10^(x/8) : x = -16..40} mJ/ms (0.01 to 1e5). A global λ sweep is followed by per-GPU coordinate descent. The deadline is checked by the full simulator. | `policies.py` 154-242 |
| DP repair | Toward the lowest-energy infeasible λ solution. Unit moves are ranked by ΔE/ΔT and accepted while feasible and lower in energy. | `policies.py` 243-268 |
| dwell rule | An island (dp) plan is dropped if its shortest clock segment is under min_dwell: 12 ms on L40S, `switch_ms` elsewhere (A100 9.1 ms). The `dpmean` control is still emitted. | `make_g2_cholesky_plans.py` 193-220 |
| final selection (graph-backend campaigns) | Each materialized plan is re-scored with its own copy-order edges (+ same-GPU pool edges, none in QR/Cholesky) and the singleton calibration. Per slack s: D_hat = (1+s)·T_hat(r*), with r* re-scored the same way. Feasible = T_hat ≤ D_hat. The pick is the lowest frozen energy; **the reference is eligible**. Exact ties go to the first plan in manifest order. | `qr_campaign_20261029/freeze_qr.py` 179-195 |
| shortlist | The whole materialized pool (every generated candidate that passed memory admission and verification) is re-scored. There is no separate shortlist rule. | same |
| no feasible candidate | The role is written with `plan: null` and the note "no materialized plan predicted feasible". **No fallback is implemented.** | `freeze_qr.py` 183-185 |
| hardware feasibility | Deadline (1+s)·median measured T(r*) over the same blocks; strict iff median T ≤ deadline; the 1% tolerance is reported separately. | `reference.json` of each campaign |
| seeds / portfolio | The QR/Cholesky graph campaigns are deterministic (no solver seed). Multi-seed joint search exists only in the A100 Cholesky S/C study (`paper_data/cholesky_sc_a100_2241164`, 3 seeds × 3 slacks, seeds kept separate; portfolio return in `cholesky_portfolio_return.py`). Read its winner-selection rule and cost from that export, not from this table. | paper_data |

### Default search budget and per-campaign overrides

- The default is the full `fine_grid` per policy, the full λ grid (58 values), and coordinate descent to convergence. There is no iteration cap.
- Per-campaign overrides:
  - A100 QR sweep 2242983: a hand-declared pool (`make_qr_sweep_pool.py`) with 7 uniform clocks, the 2242607 island and dpmean plans copied byte-for-byte, and one static vector at 10%.
  - L40S Cholesky 281794: HEFT (5) and owner-balanced (14) families.
  - Other campaigns: not audited in this pass.

### Controller/backend matrix (as audited here)

| backend | controller | implemented | modelled | hardware-validated in a frozen campaign |
|---|---|---|---|---|
| graph (QR/Cholesky) | drain (locked clocks, switch at region boundaries) | yes | yes (switch_ms/mJ; entry transition not charged, see §2) | yes: A100 QR 2242607/2242983, L40S QR 279919, L40S Cholesky 281794, A100 Cholesky 2241164 |
| graph | daemon / daemon-pergpu (`SWITCH_MODE`) | runner option exists | `platforms.daemon_switch` exists | not established in this audit |
| stream (GCN, Transformer) | drain | yes | yes | yes: GCN A100/L40S/Blackwell/H100, Transformer A100 (per the `paper_data` index; backend and controller details not re-audited in this pass) |
| stream | SM partition (GCN SM experiments) | GCN only | co-schedule model in `policies.py`/`simulator.py` (`plan.splits`) | A100 SM–frequency matched controls 2248777; mechanism not re-audited here |

Mark anything absent here as unresolved. Do not invent a policy to complete the description.
