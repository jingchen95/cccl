# Model v2 handoff

**Implemented and stopped after CPU checks. DRAFT-only; no actual GPU output was accepted, no GPU/build/upload/job.**

- `model.py`: reads the existing operator-components and auxiliary-observations formats directly, with their bound
  files and current driver identity. No fake complete auxiliary table, old9.1ms/544mJ or energy scale is used.
- `prepare.py`: measured/assumed scoring → same-model selection → matched CSVs/roles for all three K, both budgets and
  margins. All output is `DRAFT_NOT_FROZEN`. It already uses the minimal timing freeze's plan/config/reference/role/
  global-order layout; root supplies the final freeze `kind/status`, model binding, tiny gates and runtime approval.
- Primary treatment follows `MODEL_V2_SCOPE_20261113.md`. Per-GPU1410 pull medians pool existing observations across K;
  request medians transfer from the observed K/pairs. Their source K values and all approximations remain in the model.
  Additional dispatch is an unmodelled zero extra term, not measured0. Query lag is diagnostic, not primary blocked time.
- Exact static selection includes mixed per-GPU locked/unlocked options; it is exact in this finite component model,
  not a hardware optimum. Dynamic search is common phase pairs only. Late dynamic/mean controls, M0 static choices,
  negative cases and all K are retained without a gain cutoff. ±50% power and optional observed-lag sensitivities apply
  to the fixed physical pool only.
- `README.md` gives the request and output API. The coordinator can write one request pointing at accepted actual
  capture/auxiliary outputs, call `prepare`, inspect reference diagnostics and approve a real freeze. No current request
  or result claims actual data readiness. A source/input change requires a fresh draft.

Targeted command: `python3 -I -m unittest discover -s research_spikes/dvfs_boundary_gpu_20261112/model_v2 -p test_model.py -v`.
Eight checks passed on synthetic fixtures; the final log/receipt/manifest bind the authored files. Existing old
model/freeze code, queued capture and Claude's timing module remain untouched. No extra protocol/schema was imposed
on the data collection.
