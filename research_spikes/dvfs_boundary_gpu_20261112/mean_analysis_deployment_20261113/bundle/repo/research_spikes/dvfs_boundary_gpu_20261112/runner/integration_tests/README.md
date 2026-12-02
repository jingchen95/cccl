# Cross-module CPU integration checks

These tests execute the **real process wrapper** with a temporary, explicitly
synthetic Python executable. They do not execute a GPU ELF, CUDA API, NVML call,
remote command, clock operation or job submission.

The executable imports the evidence module's synthetic fixture builder, checks
the actual received CLI and copied plan against that fixture, then writes only
its synthetic application CSV/sidecar subtree to the actual `--output` path.
It does not manufacture the tested wrapper records. Those are produced by
`process.run_contract`; `evidence.validate_run` independently reads them afterward.
The producer helper, evidence reader and independent reference source are bound
as the synthetic process's dependencies. The source/build/node identities are
explicitly synthetic, not an approved physical build or observed GPU allocation.

The tests cover:

- Successful collection plus evidence validation, including two visible GPU
  schemas, global slot mapping and separate GPU event origins.
- A real Python subprocess exiting seven after writing output: rejected.
- The Python subprocess altering its executed plan: actual wrapper postflight
  fails, even though the subprocess itself exits zero.
- Bound source changes, wrong config and missing supported-clock tables: no
  child is launched. Later expected identity/config/plan tampering is rejected.
- Every physical plan exported by the actual synthetic draft builder is accepted
  by both `process.check_plan` and `evidence.read_plan`, with identical structural
  fingerprints and actual CSV hashes.
- Missing actual cost-package input and missing bound raw component data stop
  draft construction without producing a draft directory. No nominal fallback.

The helper cost fixture is imported read-only from `runner/freeze/test_contract.py`.
It supplies declared synthetic costs; no profiler format mapping is certified by
these tests. Successful draft creation remains `SYNTHETIC_DRAFT` with
`real_campaign_freeze: false`. No formal freeze, prediction validity, real clock
attainment, numerical accuracy at campaign scale or hardware saving is proved.

Run from the repository root:

```bash
python3 -B -m unittest discover -s research_spikes/dvfs_boundary_gpu_20261112/runner/integration_tests -p 'test_*.py' -v
```

`CPU_VALIDATION.json`, `targeted_tests.log`, and `SOURCE_MANIFEST.json` record the
targeted test outcome and the exact sibling source bytes used. This directory is
the only repository write scope of the integration work.
