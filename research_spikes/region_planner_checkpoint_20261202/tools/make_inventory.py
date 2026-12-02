#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Minimal-reproduction inventory for the region-planner checkpoint (E1, E3, E4, Boundary, Blackwell).

Read-only over the repository. For every file under the declared roots it records the experiment, the group role,
a category, the proposed action and the sha256:

  COMMIT   minimal reproduction: sources, job scripts, analyzers, protocols, freezes/configs, checksums, receipts,
           condensed results
  ARCHIVE  outside git: raw timing, full logs, monitor polling, binaries, snapshots/tarballs, deployment code copies
  BOTH     condensed result or freeze that lives inside a raw directory: committed AND kept inside the archive
  REVIEW   group role HISTORY or SUPERSEDED: not needed to reproduce the current results; Codex decides (default:
           archive only)

usage: make_inventory.py REPO OUT_DIR
Writes OUT_DIR/INVENTORY.tsv, OUT_DIR/INVENTORY_SUMMARY.tsv, OUT_DIR/COMMIT_LIST.txt, OUT_DIR/ARCHIVE_LIST.txt.
"""
import collections
import hashlib
import re
import sys
from pathlib import Path

RS = "research_spikes/"
EC = RS + "experiment_completion_20261120/"
BG = RS + "dvfs_boundary_gpu_20261112/"

# (experiment, role, root relative to the repository). Role: CORE (the experiment itself), DEPENDENCY (another
# directory the experiment reads), COMMON (shared records), HISTORY / SUPERSEDED (not needed to reproduce).
GROUPS = [
    ("COMMON", "COMMON", EC + "HANDOFF_TO_CODEX_20261128.md"),
    ("COMMON", "COMMON", EC + "RESULTS_HANDOFF.md"),
    ("COMMON", "COMMON", EC + "SOURCE_HASHES.txt"),
    ("COMMON", "COMMON", EC + "SOURCE_MANIFEST.sha256"),
    ("COMMON", "COMMON", RS + "CLAUDE_NEXT_TASK_20261128.txt"),
    ("COMMON", "DEPENDENCY", RS + "region_scheduler_sim"),
    ("COMMON", "DEPENDENCY", RS + "cost_calibration/inputs"),
    ("E1", "CORE", EC + "e1_feedback_ablation"),
    ("E1", "CORE", EC + "bundles/e1_l40s_followup"),
    ("E1", "CORE", EC + "handoff_for_writing_20261121"),
    ("E1", "CORE", EC + "e5_audit"),
    ("E1", "DEPENDENCY", RS + "paper_data/qr_sweep_a100_2242983"),
    ("E1", "DEPENDENCY", RS + "paper_data/cholesky_l40s_281794"),
    ("E1", "DEPENDENCY", RS + "qr_campaign_20261029"),
    ("E1", "DEPENDENCY", RS + "cholesky_l40s_chain_20261102"),
    ("E3", "CORE", EC + "e3_deft"),
    ("E3", "CORE", EC + "e3_window_stamps"),
    ("E3", "CORE", EC + "bundles/e3_stamp_check"),
    ("E3", "CORE", EC + "bundles/e3_deft_r_smoke"),
    ("E3", "CORE", EC + "bundles/e3_deft_r_formal"),
    ("E3", "CORE", EC + "e3_deft_r_acceptance_20261129"),
    ("E3", "SUPERSEDED", EC + "bundles/e3_deft_formal"),
    ("E3", "SUPERSEDED", EC + "bundles/E2_E4_PROPOSALS.md"),
    ("E3", "SUPERSEDED", EC + "bundles/E2_SCORER_SCOPE.md"),
    ("E4", "CORE", EC + "e4_instrumentation"),
    ("E4", "DEPENDENCY", RS + "paper_data/gcn_sweep_a100_2245024"),
    ("E4", "DEPENDENCY", RS + "planned_gcn_stf/a100_sweep_20261101"),
    ("Blackwell", "CORE", RS + "blackwell_cholesky_20261110_review"),
    ("Blackwell", "CORE", RS + "blackwell_cholesky_20261112_v2_fixed_cpu"),
    ("Blackwell", "CORE", RS + "blackwell_build_20261113"),
    ("Blackwell", "CORE", RS + "blackwell_build_review_20261113"),
    ("Blackwell", "HISTORY", RS + "blackwell_cholesky_20261112_cpu"),
    ("Blackwell", "HISTORY", RS + "blackwell_cholesky_20261112_v2_cpu"),
    ("Blackwell", "HISTORY", RS + "blackwell_cholesky_20261112_v2_review"),
    ("Blackwell", "HISTORY", RS + "blackwell_cholesky_20261112_review.json"),
    ("Boundary", "HISTORY", RS + "dvfs_boundary_20261112"),
]
BOUNDARY_CORE = ["README.md", "PROTOCOL_DRAFT.md", "MODEL_V2_SCOPE_20261113.md", "TIMING_ACCEPTANCE_20261113.json",
                 "CPU_VALIDATION_20261112.json", "INTEGRATION_STATUS_20261112.json", "compile_frontend.py",
                 "analysis_tests_root.log", "executor_tests_root.log", "model_tests_root.log",
                 "executor", "runner", "timing", "model_v2", "analysis", "auxiliary", "auxiliary_integration_20261113",
                 "capture", "timing_integration_20261113", "profiler", "frontend_build_f17d07cdee27",
                 "capture_deployment_20261113", "capture_analysis_2248600", "capture_continuation_2248600",
                 "capture_continuation_deployment_20261113", "capture_analysis_2248621", "actual_mean_cost_20261113",
                 "actual_curve_interpretation_20261113", "mean_analysis_deployment_20261113", "mean_timing_deployment_20261113",
                 "reservation_fix_20261120", "reservation_nov30_20261128", "reservation_argv_fix_20261130"]
BOUNDARY_HISTORY = ["actual_analysis_deployment_20261113", "interleaved_analysis_deployment_20261113",
                    "timing_deployment_20261113", "actual_submission_fix_20261113", "actual_timing_launch_20261113",
                    "advance_reservation_20261117", "scheduler_fix_20261116", "day_slot_20261117", "day_slot_20261119",
                    "reservation_20261119", "result_2249753_review", "integration_history", "frontend_build_2ce475860760",
                    "profiler_integration_20261113", "model"]
GROUPS += [("Boundary", "CORE", BG + d) for d in BOUNDARY_CORE] + [("Boundary", "HISTORY", BG + d) for d in BOUNDARY_HISTORY]

RAW_DIR = re.compile(r"(^|/)(results_\d+|results_[a-z]+_\d+|watch_\d+|fetch_\d+|chain_\d+|sweep_\d+|block_\d+|include_snapshot|"
                     r"returned_build|repo|runs|monitor|raw|driver_includes|snapshot/cccl)(/|$)")
# The deployed code that produced Boundary freeze 1bd0c280: its model_v2 differs from the stale top-level copy.
AUTHORITATIVE_REPO = "dvfs_boundary_gpu_20261112/mean_analysis_deployment_20261113/bundle/repo/"
BLOB = re.compile(r"\.(tar|tar\.gz|tgz|zip|o|a|so)$")
CONDENSED = re.compile(r"(^|/)(analysis\.(txt|json)|[a-z_]*analysis\.json|[A-Za-z_]*summary[A-Za-z_]*\.(json|csv|txt|md)|"
                       r"allocation_status\.json|timing_status\.json|startup_status\.json|watch_status\.json|evidence\.json|"
                       r"frozen_predictions\.(json|sha256)|frozen\.sha256|calibration\.json|block_orders\.json|order_actual\.csv|"
                       r"steps\.csv|admission\.json|observations\.csv|region_edges\.csv|SUBMISSION\.json|submission\.json)$")
FREEZE_DIR = re.compile(r"(^|/)(freeze|draft)(/|$)")
MAX_COMMIT = 1 << 20  # 1 MiB; larger files go to the archive unless they are a condensed result


def category(path):
    name = path.rsplit("/", 1)[-1]
    if name.endswith((".cu", ".cuh", ".cpp", ".h", ".hpp", ".patch", ".diff")) or name == "CMakeLists.txt":
        return "source"
    if name.endswith((".sh", ".oar", ".sbatch")):
        return "job_script"
    if name.endswith(".py"):
        return "analyzer_or_tool"
    if name.endswith(".sha256"):
        return "checksum"
    if name.endswith((".md", ".txt", ".rst")):
        return "protocol_or_record"
    if name.endswith(".json"):
        return "config_or_receipt"
    if name.endswith((".csv", ".dot", ".tsv")):
        return "plan_or_table"
    if name.endswith(".log"):
        return "log"
    return "other"


def is_elf(p):
    with open(p, "rb") as f:
        return f.read(4) == b"\x7fELF"


def classify(rel, sub, p, role):
    size = p.stat().st_size
    if is_elf(p):
        return "binary", "ARCHIVE"
    if BLOB.search(rel):
        return "snapshot_blob", "ARCHIVE"
    raw = RAW_DIR.search(sub) is not None
    if AUTHORITATIVE_REPO in rel and "include_snapshot" not in rel:
        raw = False
    condensed = (CONDENSED.search(sub) is not None or FREEZE_DIR.search(sub) is not None) and size <= MAX_COMMIT
    name, parent = p.name, p.parent.name
    if condensed and name == "region_edges.csv" and "/materialize/" not in rel:
        condensed = False  # per-run structure export of a timed block, not the materialized plan E1 re-scores
    if condensed and "summary" in name and not re.fullmatch(r"results_\w+|chain_\d+|sweep_\d+|analysis|fetch_\d+", parent):
        condensed = False  # per-run summaries stay raw; only campaign-level summaries are condensed results
    if condensed and re.search(r"(^|/)(runs|block_\d+)/", sub) and name not in ("region_edges.csv",):
        condensed = False  # nothing inside a per-run or per-block directory is a condensed result
    cat = category(rel)
    if raw:
        action = "BOTH" if condensed else "ARCHIVE"
        cat = "condensed_result" if condensed else ("monitor_trace" if re.search(r"power_gpu|clock_samples|monitor", sub) else
                                                    "poll" if re.search(r"poll_\d+\.json$", sub) else "raw")
    elif size > MAX_COMMIT and not condensed:
        action, cat = "ARCHIVE", "large_" + cat
    elif cat == "log" and size > 256 << 10:
        action = "ARCHIVE"
    else:
        action = "COMMIT"
    if role in ("HISTORY", "SUPERSEDED"):
        action = "REVIEW"
    return cat, action


def main():
    repo, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    rows, seen = [], set()
    for exp, role, root in GROUPS:
        base = repo / root
        files = [base] if base.is_file() else sorted(q for q in base.rglob("*") if q.is_file() and not q.is_symlink())
        if not base.exists():
            rows.append((exp, role, root, "MISSING", "MISSING", "", "0"))
            continue
        for p in files:
            rel = str(p.relative_to(repo))
            if rel in seen or p.name == ".DS_Store":
                continue
            seen.add(rel)
            sub = rel[len(root):].lstrip("/") or p.name
            cat, action = classify(rel, sub, p, role)
            rows.append((exp, role, rel, cat, action, hashlib.sha256(p.read_bytes()).hexdigest(), str(p.stat().st_size)))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "INVENTORY.tsv", "w") as f:
        f.write("experiment\trole\tpath\tcategory\taction\tsha256\tbytes\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    agg = collections.defaultdict(lambda: [0, 0])
    for exp, role, _, cat, action, _, size in rows:
        a = agg[(exp, role, action, cat)]
        a[0] += 1
        a[1] += int(size)
    with open(out / "INVENTORY_SUMMARY.tsv", "w") as f:
        f.write("experiment\trole\taction\tcategory\tfiles\tbytes\n")
        for k in sorted(agg):
            f.write("\t".join(k) + f"\t{agg[k][0]}\t{agg[k][1]}\n")
    (out / "COMMIT_LIST.txt").write_text("".join(r[2] + "\n" for r in rows if r[4] in ("COMMIT", "BOTH")))
    (out / "ARCHIVE_LIST.txt").write_text("".join(r[2] + "\n" for r in rows if r[4] in ("ARCHIVE", "BOTH", "REVIEW")))
    tot = collections.Counter()
    for r in rows:
        tot[r[4]] += int(r[6])
        tot[r[4] + "_n"] += 1
    print({k: (f"{v / 1e6:.1f} MB" if not k.endswith("_n") else v) for k, v in sorted(tot.items())})


if __name__ == "__main__":
    main()
