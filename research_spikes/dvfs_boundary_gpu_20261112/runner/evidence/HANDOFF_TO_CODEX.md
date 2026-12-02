# Evidence gate handoff

Scope: only `runner/evidence/` was written. No executor/model/profiler/process
file was edited; no GPU, remote command, upload, build, freeze, or job submission
was performed.

Delivered:

- `validate_evidence.py`: independent strict reader of the private driver's
  actual outputs and the process wrapper's actual records. Public API and
  trusted expected-document schema are in `README.md`.
- `test_validate_evidence.py`: 33 synthetic CPU tests. Several tests contain
  multiple independent corruptions; this count denotes test methods, not GPU
  experiments or separately measured observations.
- `test_receipt.json`, `test_output.txt`, `manifest.json`: local test result and
  content identities. These certify CPU tests only.

The gate binds full source/binary hashes supplied by the coordinator; it does
not hardcode the superseded compiled build. A replacement private build must
have its own bound runtime/contract and independent tiny verification evidence.

Wrapper integration was coordinated with the process agent: execute the copied
`run_dir/plan.csv`; pass its full SHA plus source/binary identities and the
**mandatory contract SHA** to `validate_run`. It reads `contract.json`,
`invocation.json`, `process_result.json`, `argv.json`, `exit_code.txt`, the bound
runtime/node files and all application output files. App exit zero plus wrapper
exit two is rejected. Relative references follow the process wrapper's original
contract-directory rule. NVML total capacity is not compared byte-for-byte with
CUDA total capacity.

Numerical gating is intentionally split: independent tiny full-field reference
recomputation first; recorded campaign moments/samples and trace-on/off or policy
equivalence second. Campaign-size accuracy is not claimed. Static plans require
zero switches; dynamic logs are matched to the actual plan. In-window clocks
and matching fractions remain observed diagnostics, not an attained-frequency
PASS. Cross-GPU event clocks are never directly aligned.

Only `VALID_RUN_EVIDENCE` and `VERIFIED_OUTPUT_EQUIVALENCE` can succeed, always
`formal_result: false`. Root must add freeze/roles/reference/all-five-block
checks. Physical per-device host/drain locality still requires later GPU
verification. CPU synthetic fixtures cannot establish it.

Status: CPU-only implementation and targeted tests complete. No formal boundary
result exists. After the final content manifest is written this agent stops
editing this directory for root integration.
