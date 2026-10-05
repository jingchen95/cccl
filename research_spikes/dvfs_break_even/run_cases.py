#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Run only inside the exclusive allocation; keep privileged temporary raw data."""
import argparse
import csv
import os
import pathlib
import subprocess


def run(manifest, binary, output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Slurm allocation required")
    with manifest.open(newline="") as stream:
        cases = list(csv.DictReader(stream))
    library = f"{os.environ['CONDA_PREFIX']}/lib:/lib/x86_64-linux-gnu"
    for case in cases:
        for mode in ("verification", "measurement"):
            destination = output / case["plan_id"] / mode
            destination.mkdir(parents=True, exist_ok=False)
            temporary = subprocess.check_output(["sudo", "-n", "mktemp", "-d", "/tmp/dvfs-break-even.XXXXXX"], text=True).strip()
            command = ["sudo", "-n", "env", "CUDA_VISIBLE_DEVICES=0,1,2,3", f"LD_LIBRARY_PATH={library}", str(binary),
                       "--workload", "gnn", "--plan", str(manifest.parent / f"{case['plan_id']}_{mode}.csv"),
                       "--results-dir", temporary, "--transport", "direct", "--warmup", "1",
                       "--repetitions", "1" if mode == "verification" else "5", "--energy-batch-repetitions", "10",
                       "--energy-window-ms", "1000", "--energy-max-window-ms", "5000", "--skip-graph-dot",
                       "--gnn-partitions", case["partitions"], "--gnn-rows", case["rows"],
                       "--gnn-spmm-features", case["features"], "--gnn-gemm-output-width", case["features"],
                       "--gnn-nnz-per-row", case["nnz"], "--gnn-island-gemms", case["gemm_tasks"]]
            if case["low_tail"] == "1": command.append("--gnn-low-tail")
            command.append("--verify" if mode == "verification" else "--application-only")
            print(f"RUN {case['plan_id']} {mode}", flush=True)
            with (destination / "stdout.log").open("x") as stdout, (destination / "stderr.log").open("x") as stderr:
                status = subprocess.run(command, stdout=stdout, stderr=stderr).returncode
            subprocess.run(["sudo", "-n", "chmod", "-R", "a+rX", temporary], check=True)
            subprocess.run(["cp", "-a", temporary + "/.", str(destination)], check=True)
            (destination / "raw_temporary_path.txt").write_text(temporary + "\n")
            subprocess.run(["sudo", "-n", "/usr/bin/nvidia-smi", "-i", "0,1,2,3", "-rgc"], check=True, stdout=subprocess.DEVNULL)
            if status:
                raise RuntimeError(f"{case['plan_id']} {mode} exit {status}; raw preserved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--binary", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    run(args.manifest, args.binary, args.output)
