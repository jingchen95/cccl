#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU self-test of the private Blackwell Cholesky chain, v2. Runs scripts/run_chain_blackwell.sh on SYNTHETIC data (command
stubs + tests/fake_planned_cholesky.py in planned_cholesky's file formats; everything inside a temporary directory), checks
that the good chain passes, then tampers copies of its output and requires the targeted control to STOP. Grouped by the six
gaps of Codex's v1 review (numeric records, calibration receipt, cost inputs, same-cut controls, frozen interleaved order,
entry snapshot), plus the v1 regressions that still guard distinct paths (transport, copy source, capacity, GPU count).
Nothing is written outside the temporary directory; the shared tree is only read (cost-input controls use a private tree).
  usage: python3 tests/test_negative_controls.py"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SPIKES = STUDY.parent
FAKE = HERE / "fake_planned_cholesky.py"
RESULTS = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


BIN = sha(FAKE)
OTHER = "0" * 64


def run_tool(study, name, *args, env=None):
    r = subprocess.run([sys.executable, "-I", str(study / "tools" / name), *map(str, args)], capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


def expect(label, rc_out, ok=False, pattern="STOP"):
    rc, out = rc_out
    good = (rc == 0) if ok else (rc != 0 and (pattern is None or re.search(pattern, out) is not None))
    RESULTS.append((label, good))
    print(f"  {'ok  ' if good else 'FAIL'} {label}: rc={rc}" + ("" if good else "\n" + out[-2000:]))


def edit(path, old, new):
    s = Path(path).read_text()
    assert old in s, (path, old)
    Path(path).write_text(s.replace(old, new, 1))


def rewrite_csv(path, fn):
    """Apply fn(list of row lists incl. header) and write back."""
    rows = list(csv.reader(open(path)))
    rows = fn(rows)
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def private_tree(root, idle_offset_w=0.0, drop_transfer=False):
    """A CPU tree for cost-input controls: copied simulator sources, links to every data directory, and a copied ops
    directory whose locked idle samples can be offset (the review's +50 W case) or a staged transfer file removed."""
    root.mkdir()
    (root / "region_scheduler_sim").mkdir()
    for f in (SPIKES / "region_scheduler_sim").glob("*.py"):
        shutil.copy(f, root / "region_scheduler_sim" / f.name)
    for d in ("cost_calibration", "gnn_shape_headroom", "cholesky_phase3b", "blackwell_cholesky_20261112_cpu"):
        os.symlink(SPIKES / d, root / d)
    nancy = root / "operator_curves_g5k" / "results" / "nancy"
    nancy.mkdir(parents=True)
    src = SPIKES / "operator_curves_g5k" / "results" / "nancy"
    (nancy / "transfers_6981700" / "p2p").mkdir(parents=True)
    for f in (src / "transfers_6981700" / "p2p").glob("*.csv"):
        if not (drop_transfer and f.name.endswith("_1073741824.csv") and f.name.startswith("staged_0_1")):
            os.symlink(f, nancy / "transfers_6981700" / "p2p" / f.name)
    ops = nancy / "ops_6981636"
    ops.mkdir()
    os.symlink(src / "ops_6981636" / "workers", ops / "workers")
    shutil.copy(src / "ops_6981636" / "idle_default_clocks.csv", ops / "idle_default_clocks.csv")
    text = (src / "ops_6981636" / "idle_locked_max.csv").read_text().splitlines()
    head = [h.strip() for h in text[0].split(",")]
    col = next(i for i, h in enumerate(head) if h.startswith("power.draw"))
    out = [text[0]]
    for line in text[1:]:
        cells = line.split(",")
        m = re.search(r"[0-9.]+", cells[col]) if col < len(cells) else None
        if m and idle_offset_w:
            cells[col] = cells[col].replace(m.group(0), f"{float(m.group(0)) + idle_offset_w:.2f}", 1)
        out.append(",".join(cells))
    (ops / "idle_locked_max.csv").write_text("\n".join(out) + "\n")
    return root


def main():
    with tempfile.TemporaryDirectory(prefix="bw_chol_v2_selftest_") as td:
        td = Path(td)
        env = dict(os.environ, PATH=f"{HERE / 'stubs'}:{os.environ['PATH']}", SYNTHETIC="1", TMPDIR=str(td), LIBRARY_PATH="SYNTHETIC",
                   PLANNED_CHOLESKY_BINARY=str(FAKE), BINARY_SHA=BIN, BW_CPU_TREE=str(SPIKES))

        def chain(study, out, **extra):
            r = subprocess.run(["bash", str(study / "scripts" / "run_chain_blackwell.sh"), str(out)], env=dict(env, **extra), capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr

        base = td / "chain"
        rc_out = chain(STUDY, base)
        expect("good synthetic chain passes every gate", rc_out, ok=True)
        if rc_out[0]:
            return 1
        n = [0]

        def copy():
            n[0] += 1
            d = td / f"case{n[0]}"
            shutil.copytree(base, d, symlinks=True)
            return d

        def drop_materialized(d, fam, plan):
            """Remove a plan everywhere a generator / runner that never had it would leave no trace."""
            rewrite_csv(d / f"materialize/{fam}/run_log.csv", lambda r: [x for x in r if x[1] != plan])
            shutil.rmtree(d / f"materialize/{fam}/runs/{plan}")
            (d / f"materialize/{fam}/plans/{plan}.csv").unlink()

        def freeze(d, study=STUDY, tool_env=None, binary=BIN):
            return run_tool(study, "freeze_chol.py", "--campaign", d / "admitted", "--controls", d / "admitted_ctl", "--materialize", d / "materialize",
                            "--calibration", d / "calibration.json", "--snapshot", d / "snapshot.json", "--binary-sha", binary,
                            "--out", d / f"freeze_retry{n[0]}", "--allow-synthetic", env=tool_env or env)

        def analyze(d, study=STUDY, tool_env=None):
            return run_tool(study, "analyze_chol.py", d, d / "freeze", "--snapshot", d / "snapshot.json", "--allow-synthetic", env=tool_env or env)

        def calibrate(d):
            return run_tool(STUDY, "calibrate_chol.py", d / "step1b_calibration/runs/heft1_k2_fmax", "--plan", d / "admitted/plans_blackwell_heft1/heft1_k2_fmax.csv",
                            "--binary-sha", BIN, "--snapshot", d / "snapshot.json", "--out", d / "calibration_retry.json", "--allow-synthetic")

        print("== baseline")
        expect("good materialization freezes (SYNTHETIC label)", freeze(copy()), ok=True)
        expect("good five blocks analyse in the frozen order", analyze(copy()), ok=True)

        print("== 1. numeric records (verification and raw iterations)")
        d = copy(); v = d / "materialize/own/runs/own_k2_dp_s10/verification_1.txt"
        v.write_text(v.read_text().replace("diagonal_ok=true", "diagonal_ok=false").replace("status=PASS", "status=FAIL"))
        expect("verification FAIL + diagonal_ok=false with a small residual under a summary PASS", freeze(d), pattern="verification_1 not a valid PASS")
        d = copy(); v = d / "materialize/heft/runs/heft_k2_fmax/verification_2.txt"; v.write_text(v.read_text().replace("status=PASS\n", ""))
        expect("verification record without a status field", freeze(d), pattern="verification_2 not a valid PASS")
        d = copy(); edit(d / "materialize/heft/runs/heft_k2_dp_s5/verification_0.txt", "skipped_tasks=0", "skipped_tasks=1")
        expect("verification with skipped tasks", freeze(d), pattern="verification_0 not a valid PASS")
        d = copy(); (d / "materialize/own/runs/own_k2_fmax/verification_2.txt").unlink()
        expect("one verification record missing", freeze(d), pattern="verification records")
        d = copy(); rewrite_csv(d / "materialize/heft/runs/default_k2/raw_runs.csv", lambda r: r[:2] + [r[2]] + [r[2]])
        expect("materialization raw_runs with iteration 1 duplicated (0,1,1)", freeze(d), pattern="raw_runs")
        d = copy(); rewrite_csv(d / "materialize/heft/runs/heft_k2_fmax/raw_runs.csv", lambda r: [r[0], r[1], r[2], [*(["3"] + r[3][1:])]])
        expect("materialization raw_runs mis-numbered (0,1,3)", freeze(d), pattern="raw_runs")
        d = copy(); rewrite_csv(d / "block_3/runs/own_k2_fmax/raw_runs.csv", lambda r: [r[0], r[1], r[2], r[2]])
        expect("timing raw_runs with the measured iteration duplicated", analyze(d), pattern="raw_runs")

        print("== 2. calibration coverage and receipt")
        d = copy(); rewrite_csv(d / "step1b_calibration/runs/heft1_k2_fmax/region_runs.csv", lambda r: r + [r[5]])
        expect("calibration region_runs with a duplicated region row", calibrate(d), pattern="1 duplicated")
        d = copy(); rewrite_csv(d / "step1b_calibration/runs/heft1_k2_fmax/region_runs.csv", lambda r: r[:7] + r[8:])
        expect("calibration region_runs missing one region", calibrate(d), pattern="1 missing")
        d = copy(); rewrite_csv(d / "step1b_calibration/runs/heft1_k2_fmax/region_runs.csv", lambda r: r + [["0"] + r[1][1:]])
        expect("calibration region_runs with a warm-up (iteration 0) row", calibrate(d), pattern="1 unexpected")
        d = copy(); rewrite_csv(d / "step1b_calibration/runs/heft1_k2_fmax/raw_runs.csv", lambda r: r[:3] + [r[2]])
        expect("calibration raw_runs with a duplicated measured iteration", calibrate(d), pattern="raw_runs iterations")
        d = copy(); rewrite_csv(d / "step1b_calibration/runs/heft1_k2_fmax/region_runs.csv", lambda r: [r[0]] + [x[:4] + [str(float(x[4]) * 1.05)] + x[5:] for x in r[1:]])
        expect("receipt file region_runs.csv changed after the calibration", freeze(d), pattern="calibration receipt region_runs")
        d = copy(); rewrite_csv(d / "step1b_calibration/run_log.csv", lambda r: [r[0], r[1][:5] + ["1"]])
        expect("receipt run_log exit code changed after the calibration", freeze(d), pattern="calibration receipt run_log")
        d = copy(); j = json.loads((d / "calibration.json").read_text()); j["kinds"]["GEMM_4096"]["factor"] *= 0.97; (d / "calibration.json").write_text(json.dumps(j))
        rec = d / "admitted_ctl/plans_blackwell_ctl/generation_record.json"; r = json.loads(rec.read_text()); r["calibration_sha256"] = sha(d / "calibration.json"); rec.write_text(json.dumps(r))
        expect("calibration factor edited with its receipt intact", freeze(d), pattern="differ from a recomputation")

        print("== 3. cost inputs (private CPU trees; the shared tree is not touched)")
        hot = private_tree(td / "tree_idle50", idle_offset_w=50.0)
        envt = dict(env, BW_CPU_TREE=str(hot))
        expect("locked idle power +50 W: entry snapshot", run_tool(STUDY, "snapshot.py", "verify", "--binary", FAKE, "--binary-sha", BIN, "--out", td / "s_idle.json",
                                                                  "--allow-synthetic", env=envt), pattern="differs from the .* generation record")
        expect("locked idle power +50 W: freeze", freeze(copy(), tool_env=envt), pattern="CPU tree")
        miss = private_tree(td / "tree_missing_transfer", drop_transfer=True)
        expect("staged transfer file missing: freeze", freeze(copy(), tool_env=dict(env, BW_CPU_TREE=str(miss))), pattern="CPU tree")
        same = private_tree(td / "tree_identical")
        expect("identical private tree is accepted (the controls above are not tree-path artefacts)", freeze(copy(), tool_env=dict(env, BW_CPU_TREE=str(same))), ok=True)

        print("== 4. same-cut controls")
        d = copy(); m = d / "admitted/plans_blackwell_own/manifest.csv"
        rewrite_csv(m, lambda r: [x for x in r if not (x[0] == "own_k2_fmax" or (len(x) > 1 and x[0] == "own_k2_fmax"))])
        for f in (m, ):
            shutil.copy(f, f.parent / "manifest_generated.txt")
        recp = m.parent / "generation_record.json"; r = json.loads(recp.read_text()); r["plans_sha256"]["manifest.csv"] = sha(m); recp.write_text(json.dumps(r))
        (m.parent / "own_k2_fmax.csv").unlink()
        drop_materialized(d, "own", "own_k2_fmax")
        expect("island returned without an f_max plan on its own cut (same family and k only)", freeze(d), pattern="same-cut controls of own_k2_dp_s")
        d = copy(); rewrite_csv(d / "materialize/own/runs/own_k2_dp_s10/task_regions.csv", lambda r: [r[0], [r[1][0], str(int(r[1][1]) + 1)]] + r[2:])
        expect("executor task -> region map differs from the plan's cut", freeze(d), pattern="task -> region -> GPU map differs")
        d = copy(); tr = d / "materialize/heft/runs/heft_k2_dp_s5/task_regions.csv"; lt = d / "materialize/heft/runs/heft_k2_dp_s5/logical_tasks.csv"
        rewrite_csv(tr, lambda r: r + [["9999", r[1][1]]]); rewrite_csv(lt, lambda r: r + [["9999", "GEMM_99_99_99", "0", "0"]])
        expect("executor region holds a task outside the plan that is not a verification copy-out", freeze(d), pattern="not verification copy-outs")
        d = copy(); m = d / "admitted/plans_blackwell_heft/manifest.csv"
        rewrite_csv(m, lambda r: [x for x in r if x[0] != "heft_k1_fmax"]); shutil.copy(m, m.parent / "manifest_generated.txt")
        recp = m.parent / "generation_record.json"; r = json.loads(recp.read_text()); r["plans_sha256"]["manifest.csv"] = sha(m); recp.write_text(json.dumps(r))
        (m.parent / "heft_k1_fmax.csv").unlink()
        drop_materialized(d, "heft", "heft_k1_fmax")
        expect("one-GPU control neither materialized nor excluded", freeze(d), pattern="required control heft_k1_fmax")

        print("== 5. frozen cross-family order")
        d = copy(); rewrite_csv(d / "block_2/run_log.csv", lambda r: [r[0], [r[1][0]] + r[2][1:], [r[2][0]] + r[1][1:]] + r[3:])
        expect("block run in another order than frozen", analyze(d), pattern="differs from the frozen order")
        d = copy(); rewrite_csv(d / "block_4/run_log.csv", lambda r: r[:-1])
        expect("run_log missing its last run", analyze(d), pattern="differs from the frozen order")
        d = copy(); rewrite_csv(d / "block_1/run_log.csv", lambda r: r + [[str(len(r) - 1)] + r[1][1:]])
        expect("run_log with a plan run twice", analyze(d), pattern="differs from the frozen order")
        d = copy(); env_ = d / "block_5/environment.txt"; env_.write_text(re.sub(r"order=frozen:\S+", "order=seeded:5", env_.read_text()))
        expect("block run from a seed instead of the frozen order", analyze(d), pattern="environment order")
        d = copy(); rewrite_csv(d / "freeze/timing_order_block_3.csv", lambda r: [r[0], r[2], r[1]] + r[3:])
        expect("frozen order file edited after the freeze", analyze(d), pattern="frozen order file differs")

        print("== 6. entry snapshot, runner and build identity")
        st = td / "study_copy"
        shutil.copytree(STUDY, st, ignore=shutil.ignore_patterns("__pycache__"))
        with open(st / "scripts/run_chol_blackwell.sh", "a") as f:
            f.write("# edited after the snapshot\n")
        expect("runner script edited after the snapshot: chain entry", chain(st, td / "chain_runner_edit"), pattern="scripts/run_chol_blackwell.sh: changed after the snapshot")
        st2 = td / "study_copy2"
        shutil.copytree(STUDY, st2, ignore=shutil.ignore_patterns("__pycache__"))
        good2 = td / "chain2"
        expect("good chain from a study copy", chain(st2, good2), ok=True)
        with open(st2 / "tools/analyze_chol.py", "a") as f:
            f.write("# edited after the snapshot\n")
        expect("analyser edited after the snapshot", analyze(good2, study=st2), pattern="tools/analyze_chol.py: changed after the snapshot")
        (st2 / "tools/extra_tool.py").write_text("# unlisted\n")
        expect("unlisted tool added after the snapshot", freeze(good2, study=st2), pattern="extra_tool.py: not in the snapshot")
        d = copy(); edit(d / "materialize/heft/environment.txt", "runner_sha256=", "runner_sha256=0")
        expect("materialization by another runner script", freeze(d), pattern="runner script")
        d = copy(); env_ = d / "block_2/environment.txt"; env_.write_text(re.sub(r"runner_sha256=\S+", f"runner_sha256={OTHER}", env_.read_text()))
        expect("timing block by another runner script", analyze(d), pattern="runner script")
        expect("real (non-SYNTHETIC) entry without a build manifest", run_tool(STUDY, "snapshot.py", "verify", "--binary", FAKE, "--binary-sha", BIN, "--out", td / "s_nb.json"),
               pattern="no build manifest")
        bm = td / "build_manifest.txt"; bm.write_text(f"status=BUILT\nbinary_sha256={OTHER}\n")
        expect("build manifest of another binary", run_tool(STUDY, "snapshot.py", "verify", "--binary", FAKE, "--binary-sha", BIN, "--build-manifest", bm, "--out", td / "s_bm.json"),
               pattern="build manifest binary_sha256")
        for label, value in (("runner refuses a binary given by a sha prefix", BIN[:16]), ("runner refuses a binary whose sha differs", OTHER)):
            r = subprocess.run(["bash", str(STUDY / "scripts/run_chol_blackwell.sh"), str(td / "r"), str(base / "admitted/plans_blackwell_heft"), "1"],
                               env=dict(env, BINARY_SHA=value), capture_output=True, text=True)
            expect(label, (r.returncode, r.stdout + r.stderr), pattern="sha256|declared executor")

        print("== v1 regressions on distinct paths")
        tight = td / "chain_tight"  # 37888 MiB - 2 GiB reserve = 35 GiB usable: the k=1 plans (36 GiB) are excluded, k=2 fits
        rc_t, out_t = chain(STUDY, tight, STUB_MEMORY="37888 MiB")
        fz = json.loads((tight / "freeze/frozen_predictions.json").read_text()) if (tight / "freeze/frozen_predictions.json").exists() else {}
        recorded = any(c["role"] == "control_heft_k1_fmax" and c["plan"] is None and "excluded" in c["note"] for c in fz.get("fixed_controls", []))
        expect("admission exclusion of the one-GPU control is recorded, not timed, chain completes",
               (0 if rc_t == 0 and recorded and "heft_k1_fmax" not in fz.get("timing_plans", []) else 1, out_t[-1500:]), ok=True)
        d = copy(); edit(d / "materialize/own/runs/own_k2_fmax/summary.txt", "transport=STAGED_D2H_H2D", "transport=DIRECT_P2P_SRC_STREAM")
        expect("direct_src summary under a staged runner", freeze(d), pattern="transport='DIRECT_P2P_SRC_STREAM'")
        d = copy(); pc = d / "materialize/own/runs/own_k2_dp_s10/peer_copies.csv"
        rewrite_csv(pc, lambda r: [r[0], r[1][:2] + [r[1][3], r[1][3]] + r[1][4:]] + r[2:])
        expect("copy-source MISMATCH", freeze(d), pattern="copy-source MISMATCH")
        d = copy(); edit(d / "materialize/own/environment.txt", "gpu_count=2", "gpu_count=4")
        expect("wrong GPU count on the node", freeze(d), pattern="node GPUs")
        cap = td / "cap_gib.csv"; cap.write_text("index, name, memory.total [GiB]\n0, NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GiB\n1, NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GiB\n")
        expect("capacity in GiB", run_tool(STUDY, "admit_memory.py", STUDY / "plans/plans_blackwell_heft", "--gpu-memory", cap, "--out", td / "adm_gib"), pattern="expected")
        d = copy(); env_ = d / "block_1/environment.txt"; env_.write_text(re.sub(r"date_utc=\S+", "date_utc=2026-01-01T00:00:00Z", env_.read_text(), count=1))
        expect("timing started before the freeze", analyze(d), pattern="before the freeze")
        expect("SYNTHETIC freeze analysed without the self-test flag", run_tool(STUDY, "analyze_chol.py", base, base / "freeze", "--snapshot", base / "snapshot.json"),
               pattern="SYNTHETIC freeze")
    bad = [l for l, g in RESULTS if not g]
    print(f"{len(RESULTS) - len(bad)}/{len(RESULTS)} controls behaved as required" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
