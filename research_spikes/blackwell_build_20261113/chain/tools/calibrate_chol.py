#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Per-kind calibration of the granite Cholesky curves from the singleton HEFT replay (private copy of
qr_campaign_20261029/calibrate_qr.py, base hash in ../BASE_SOURCES.sha256). The factor is unchanged (median measured
execution_ms over the measured replays / curve at the plan clock, applied to time and energy at every clock as a declared
approximation; no new coefficient is fitted). Gates, each a STOP:
- run identity of campaign.py: staged transport, inline, publish none, drain, device input, verification kernels DISABLED,
  1 warm-up + 2 measured replays, batch 1, the runner's full binary sha256 and runner sha256 from the entry snapshot,
  run_log exit code 0, the plan the runner used equal to the admitted calibration plan, all clocks 2430 MHz;
- raw_runs.csv exactly iterations 0 (warm-up), 1, 2 (measured), each once, batch 1, finite positive;
- region_runs.csv exactly one row per (measured iteration 1 and 2, replay 0, region) for all 816 singleton regions on the
  plan's GPU, finite positive execution_ms; no warm-up rows (planned_cholesky records region times of measured replays
  only); task_regions.csv one task per region with exactly the plan's task -> region and symbol map; every kind sampled;
- the entry snapshot (snapshot.check) still holds.
The output carries a receipt: the hashes of plan, used plan, summary, raw_runs, region_runs, logical_tasks, task_regions,
environment and run_log (paths relative to the output's directory). freeze_chol re-reads them and recomputes the factors
with compute(); a receipt or factor difference stops the freeze. SYNTHETIC input needs --allow-synthetic (labelled output).
  usage: calibrate_chol.py RUN_DIR --plan ADMITTED_PLAN_CSV --binary-sha SHA256 --snapshot snapshot.json --out calibration.json
RUN_DIR = <step>/runs/heft1_k2_fmax (its ../../environment.txt, run_log.csv and plans/ are read)."""
import argparse
import csv
import math
import os
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign  # noqa: E402
import snapshot  # noqa: E402

KINDS = ("POTRF", "TRSM", "SYRK", "GEMM")
MIN_SAMPLES = 4


def receipt_files(run, plan):
    step = run.parent.parent
    return {"plan": plan, "used_plan": step / "plans" / plan.name, "summary": run / "summary.txt", "raw_runs": run / "raw_runs.csv",
            "region_runs": run / "region_runs.csv", "logical_tasks": run / "logical_tasks.csv", "task_regions": run / "task_regions.csv",
            "environment": step / "environment.txt", "run_log": step / "run_log.csv"}


def check_singleton_mapping(plan_rows, logical_rows, task_region_rows):
    """Require the measured singleton tasks and symbols to be the admitted plan's.

    Counts alone cannot establish which operator produced a region's timing.
    Keep this gate before aggregating samples by operator kind.
    """
    try:
        expected = [(int(r["task_id"]), int(r["region_id"]), r["symbol"]) for r in plan_rows]
        logical = [(int(r["task_id"]), r["symbol"]) for r in logical_rows]
        mapping = [(int(r["task_id"]), int(r["region_id"])) for r in task_region_rows]
    except (KeyError, TypeError, ValueError) as error:
        return [f"calibration singleton structure unreadable: {error}"]
    expected_ids = {t for t, _, _ in expected}
    if len(expected) != campaign.TASKS or expected_ids != set(range(campaign.TASKS)) \
            or len({r for _, r, _ in expected}) != campaign.TASKS:
        return ["calibration plan must contain every computation task exactly once in a distinct singleton region"]
    problems = []
    for name, rows in (("logical_tasks", logical), ("task_regions", mapping)):
        counts = Counter(t for t, _ in rows)
        duplicate = [t for t, count in counts.items() if count != 1]
        missing = sorted(expected_ids - set(counts))
        foreign = sorted(set(counts) - expected_ids)
        if duplicate or missing or foreign:
            problems.append(f"calibration {name} task coverage: {len(duplicate)} duplicate, {len(missing)} missing, {len(foreign)} foreign")
    if problems:
        return problems
    actual_symbols, actual_regions = dict(logical), dict(mapping)
    bad_symbols = [t for t, _, symbol in expected if actual_symbols[t] != symbol]
    bad_regions = [t for t, region, _ in expected if actual_regions[t] != region]
    if bad_symbols:
        problems.append(f"calibration logical task symbols differ from the plan for {len(bad_symbols)} tasks")
    if bad_regions:
        problems.append(f"calibration task -> region mapping differs from the plan for {len(bad_regions)} tasks")
    return problems


def compute(run, plan, binary_sha, runner_sha, p, allow_synthetic=False):
    """-> (factors document without receipt, problems). Pure function of the receipt files."""
    run, plan = Path(run), Path(plan)
    files = receipt_files(run, plan)
    missing = [k for k, f in files.items() if not f.exists()]
    if missing:
        return None, [f"calibration files missing: {missing}"]
    problems = []
    env = campaign.kv(files["environment"])
    tokens = campaign.env_tokens(env)
    synthetic = campaign.is_synthetic(env)
    if synthetic and not allow_synthetic:
        problems.append("SYNTHETIC run: refused (use --allow-synthetic in CPU self-tests only)")
    if env.get("binary_sha256") != binary_sha:
        problems.append(f"runner binary {env.get('binary_sha256')} != declared {binary_sha}")
    if env.get("runner_sha256") != runner_sha:
        problems.append(f"runner script {env.get('runner_sha256')} != snapshot {runner_sha}")
    for key, val in dict(campaign.ENV_TOKENS, repetitions=campaign.STEPS["calibration"]["measured_iterations"], verify="").items():
        if tokens.get(key) != val:
            problems.append(f"environment {key}={tokens.get(key)!r} (expected {val!r})")
    log = list(csv.DictReader(open(files["run_log"])))
    if [(r["plan"], r["exit_code"]) for r in log] != [(campaign.CALIBRATION_PLAN, "0")]:
        problems.append(f"run_log {[(r['plan'], r['exit_code']) for r in log]}: expected exactly {campaign.CALIBRATION_PLAN} with exit 0")
    if plan.name != f"{campaign.CALIBRATION_PLAN}.csv" or run.name != campaign.CALIBRATION_PLAN:
        problems.append(f"calibration plan {plan.name} / run {run.name} is not {campaign.CALIBRATION_PLAN}")
    if campaign.sha(files["used_plan"]) != campaign.sha(plan):
        problems.append("the plan file the runner used differs from the admitted calibration plan")
    summary = campaign.kv(files["summary"])
    expected = dict(campaign.SUMMARY_IDENTITY, **campaign.STEPS["calibration"])
    problems += [f"summary {k}={summary.get(k)!r} (expected {v!r})" for k, v in expected.items() if summary.get(k) != v]
    rows = list(csv.DictReader(open(files["raw_runs"])))
    if [(r["iteration"], r["warmup"], r["batch_repetitions"]) for r in rows] != [("0", "1", "1"), ("1", "0", "1"), ("2", "0", "1")] \
            or not all(campaign.finite_positive(r["makespan_ms"]) and campaign.finite_positive(r["total_gpu_energy_mj"]) for r in rows):
        problems.append(f"raw_runs iterations {[(r['iteration'], r['warmup']) for r in rows]}: expected exactly 0 warm-up, 1 and 2 measured, batch 1, finite positive")
    plan_rows = list(csv.DictReader(open(plan)))
    logical_rows = list(csv.DictReader(open(files["logical_tasks"])))
    task_region_rows = list(csv.DictReader(open(files["task_regions"])))
    problems += check_singleton_mapping(plan_rows, logical_rows, task_region_rows)
    if problems:
        return None, problems
    gpu_of = {int(r["region_id"]): int(r["gpu"]) for r in plan_rows}
    clock_of = {int(r["region_id"]): int(float(r["frequency_mhz"])) for r in plan_rows}
    if set(clock_of.values()) != {campaign.F_MAX}:
        problems.append(f"calibration plan clocks {sorted(set(clock_of.values()))}, declared {campaign.F_MAX}")
    symbol = {int(r["task_id"]): r["symbol"] for r in logical_rows}
    region_of = defaultdict(list)
    for r in task_region_rows:
        region_of[int(r["region_id"])].append(int(r["task_id"]))
    if len(symbol) != campaign.TASKS or len(region_of) != campaign.TASKS or any(len(ts) != 1 for ts in region_of.values()) \
            or set(region_of) != set(gpu_of) or len(plan_rows) != campaign.TASKS:
        problems.append(f"{len(region_of)} executor regions for {len(symbol)} tasks / {len(gpu_of)} plan regions: one task per region required")
    warm, reps = int(campaign.STEPS["calibration"]["warmup_iterations"]), int(campaign.STEPS["calibration"]["measured_iterations"])
    want = {(it, 0, rid) for it in range(warm, warm + reps) for rid in gpu_of}
    seen = Counter()
    samples = defaultdict(list)
    for r in csv.DictReader(open(files["region_runs"])):
        try:
            key = (int(r["iteration"]), int(r["replay"]), int(r["region_id"]))
            ms, g = float(r["execution_ms"]), int(r["gpu"])
        except (KeyError, ValueError):
            problems.append(f"region_runs row unreadable: {dict(r)}"); continue
        seen[key] += 1
        if key not in want:
            continue
        if g != gpu_of[key[2]] or not (math.isfinite(ms) and ms > 0):
            problems.append(f"region_runs {key}: gpu {g} / execution_ms {ms} (plan gpu {gpu_of[key[2]]}, finite positive required)"); continue
        if region_of.get(key[2]):
            samples[symbol[region_of[key[2]][0]].split("_")[0]].append(ms)
    dup = [k for k, n in seen.items() if n > 1]
    extra = [k for k in seen if k not in want]
    lost = [k for k in want if k not in seen]
    if dup or extra or lost:
        problems.append(f"region_runs coverage: {len(dup)} duplicated, {len(extra)} unexpected (wrong iteration / replay / region or warm-up rows), {len(lost)} missing of {len(want)}")
    if problems:
        return None, problems
    doc = {"status": "SYNTHETIC self-test, NOT a calibration" if synthetic else "CALIBRATED from the singleton replay",
           "binary_sha256": binary_sha, "runner_sha256": runner_sha, "plan": plan.name, "transport": summary.get("transport"),
           "measured_iterations": summary.get("measured_iterations"), "region_rows": len(want),
           "rule": "factor = median measured / curve at the plan clock, applied to time and energy at every clock (declared approximation)",
           "kinds": {}}
    for kind in KINDS:
        name = f"{kind}_{campaign.TILE}"
        v = samples.get(kind, [])
        if len(v) < MIN_SAMPLES:
            return None, [f"{name}: {len(v)} samples (need {MIN_SAMPLES})"]
        curve_ms = p.curves[name].time_ms(campaign.F_MAX)
        med = st.median(v)
        doc["kinds"][name] = {"clock_mhz": campaign.F_MAX, "n": len(v), "measured_median_ms": med, "curve_ms": curve_ms,
                              "factor": med / curve_ms, "applied": True}
    return doc, []


def verify_receipt(cal_path, snap, p, allow_synthetic=False):
    """Re-read the calibration's receipt files, check their hashes and recompute the factors (freeze / gen_controls)."""
    cal_path = Path(cal_path)
    if not cal_path.exists():
        return None, [f"no calibration {cal_path}"]
    cal = campaign.json.loads(cal_path.read_text())
    base = cal_path.resolve().parent
    rec = cal.get("receipt", {})
    if sorted(rec) != sorted(receipt_files(Path("r/runs/x"), Path("p.csv"))):
        return cal, [f"calibration receipt incomplete: {sorted(rec)}"]
    problems = [f"calibration receipt {k}: {v['path']} changed or missing" for k, v in rec.items()
                if not (base / v["path"]).exists() or campaign.sha(base / v["path"]) != v["sha256"]]
    if cal.get("snapshot_sha256") is None or cal.get("binary_sha256") != snap.get("binary_sha256") or cal.get("runner_sha256") != snap.get("runner_sha256"):
        problems.append("calibration identity differs from the entry snapshot (binary / runner)")
    if problems:
        return cal, problems
    doc, more = compute((base / rec["summary"]["path"]).parent, base / rec["plan"]["path"], snap.get("binary_sha256"), snap.get("runner_sha256"), p, allow_synthetic)
    if more:
        return cal, [f"calibration recomputation: {x}" for x in more]
    if {k: v["factor"] for k, v in doc["kinds"].items()} != {k: v.get("factor") for k, v in cal.get("kinds", {}).items()} or doc["status"] != cal.get("status"):
        return cal, ["calibration factors / status differ from a recomputation from its receipt files"]
    return cal, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--plan", type=Path, required=True, help="the admitted one-task-per-region plan (heft1_k2_fmax.csv)")
    ap.add_argument("--binary-sha", required=True, help="full sha256 of the declared executor")
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-synthetic", action="store_true", help="CPU self-test only")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"STOP: {a.out} exists")
    if len(a.binary_sha) != 64:
        sys.exit("STOP: --binary-sha must be the full 64-hex sha256 (no prefix match)")
    problems = snapshot.check(a.snapshot, a.allow_synthetic)
    snap = campaign.json.loads(a.snapshot.read_text()) if a.snapshot.exists() else {}
    if snap.get("binary_sha256") != a.binary_sha:
        problems.append("binary differs from the entry snapshot")
    p = campaign.platform()
    doc, more = compute(a.run, a.plan, a.binary_sha, snap.get("runner_sha256"), p, a.allow_synthetic) if not problems else (None, [])
    problems += more
    if problems:
        print("\n".join(f"   {x}" for x in problems[:40]))
        sys.exit(f"STOP: calibration refused -- {len(problems)} problems")
    base = a.out.resolve().parent
    doc["receipt"] = {k: {"path": os.path.relpath(f.resolve(), base), "sha256": campaign.sha(f)} for k, f in receipt_files(a.run, a.plan).items()}
    doc["snapshot_sha256"] = campaign.sha(a.snapshot)
    for name, k in doc["kinds"].items():
        print(f"  {name:12s} @{campaign.F_MAX} MHz n={k['n']:4d} measured {k['measured_median_ms']:8.2f} ms curve {k['curve_ms']:8.2f} -> factor {k['factor']:.4f}")
    campaign.dump(a.out, doc)
    print(f"calibration written: {a.out} ({doc['status']})")


if __name__ == "__main__":
    main()
