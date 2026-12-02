#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Copy E4's four plan CSVs after checking them against formal A100 results."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new input directory")
    args = parser.parse_args()
    spikes = Path(__file__).resolve().parents[3]
    qr_export = spikes / "paper_data/qr_sweep_a100_2242983/plans.csv"
    with qr_export.open(newline="") as stream:
        qr_rows = {row["plan"]: row for row in csv.DictReader(stream)}
    sweep = spikes / "planned_gcn_stf/a100_sweep_20261101"
    gcn_freeze = sweep / "frozen_predictions.json"
    gcn_rows = json.loads(gcn_freeze.read_text())["plans"]
    cases = {
        "qr": (spikes / "qr_campaign_20261029/plans_a100_heft_sweep_fit",
               qr_export, qr_rows, ["heft_k4_uniform_1410", "heft_k4_uniform_1260"]),
        "gcn": (sweep / "plans", gcn_freeze, gcn_rows, ["default_k4", "heft_k4_uniform_1140"]),
    }
    inputs = {}
    for backend, (directory, evidence, rows, plans) in cases.items():
        inputs[backend] = []
        for plan in plans:
            source = directory / (plan + ".csv")
            digest = sha256(source)
            if digest != rows[plan]["plan_sha256"]:
                raise ValueError(f"historical plan identity differs: {source}")
            inputs[backend].append({"name": plan, "source": str(source.relative_to(spikes)),
                                    "sha256": digest, "evidence": str(evidence.relative_to(spikes))})

    args.output.mkdir(parents=True, exist_ok=False)
    for records in inputs.values():
        for record in records:
            shutil.copyfile(spikes / record["source"], args.output / (record["name"] + ".csv"))
    tools = {}
    for name in ("gcn_run_contract.py", "compare_checksums.py"):
        source = spikes / "planned_gcn_stf" / name
        shutil.copyfile(source, args.output / name)
        tools[name] = sha256(source)
    (args.output / "inputs.json").write_text(json.dumps({"cases": inputs, "tools": tools}, indent=2) + "\n")
    print(f"Prepared four verified plan inputs in {args.output}")


if __name__ == "__main__":
    main()
