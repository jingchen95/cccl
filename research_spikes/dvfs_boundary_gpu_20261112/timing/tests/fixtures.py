# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""SYNTHETIC freeze, node and runtime fixtures for CPU wiring tests; never GPU observations.

The real process.run_contract launches a Python stand-in instead of the GPU ELF, as in
runner/integration_tests. Plans are written by the existing capture exporter. Evidence
and tiny gates are replaced by explicit synthetic stand-ins whose values are declared here.
"""
import json
import os
from pathlib import Path
import random
import sys

TIMING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TIMING))

import campaign  # noqa: E402

API = campaign.tools()
process, capture = API["process"], API["capture"]

# Stand-in for the driver: it writes one marker file and exits as the test requests.
DRIVER = r'''import os,sys
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--output')+1]);out.mkdir()
(out/'SYNTHETIC_NOT_GPU_OUTPUT').write_text(' '.join(sys.argv[1:]))
state=Path(os.environ['TIMING_FIXTURE_STATE']);count=int(state.read_text())+1 if state.exists() else 1
state.write_text(str(count))
raise SystemExit(7 if str(count)==os.environ.get('TIMING_FIXTURE_FAIL_AT') else 0)
'''
CLEANUP = "raise SystemExit(0)\n"
POLICIES = {"reference": (1410, 1410), "unlocked": (0, 0), "static": (1200, 1200), "mean": (1155, 1155), "dynamic": (1005, 1410)}
# Declared synthetic medians: K8 dynamic is late, K16 dynamic costs more energy, K32 dynamic saves 3%.
VALUES = {
    8: {"reference": (1000, 900), "unlocked": (990, 940), "static": (1040, 800), "mean": (1045, 790), "dynamic": (1080, 760)},
    16: {"reference": (2000, 1800), "unlocked": (1980, 1880), "static": (2080, 1600), "mean": (2090, 1590), "dynamic": (2060, 1640)},
    32: {"reference": (4000, 3600), "unlocked": (3960, 3760), "static": (4160, 3200), "mean": (4180, 3180), "dynamic": (4150, 3104)},
}


def script(path, body):
    path.write_text(f"#!{sys.executable}\n" + body)
    path.chmod(0o700)
    return path


def runtime(base):
    binary = script(base / "synthetic_driver.py", DRIVER)
    source = base / "synthetic_source.cu"
    source.write_text("// SYNTHETIC identity only; no CUDA execution\n")
    manifest, build = base / "dependencies.json", base / "build.json"
    process.dump(manifest, {"files": {str(source): process.sha(source)}})
    process.dump(build, {"status": "SYNTHETIC_NOT_A_GPU_BUILD"})
    binding = base / "binding.json"
    process.dump(binding, {"schema_version": 1, "kind": "boundary_runtime_binding", "synthetic": True,
                           "binary": process.reference(binary), "driver_source": process.reference(source),
                           "dependency_manifest": process.reference(manifest), "build_receipt": process.reference(build), "path_map": {}})
    approved = base / "approved_runtime.json"
    process.dump(approved, {"schema_version": 1, "kind": "boundary_approved_runtime", "status": "SYNTHETIC_APPROVED_COMPILE_IDENTITY",
                            "source_sha256": process.sha(source), "binary_sha256": process.sha(binary)})
    return binding, approved


def freeze_document(base):
    """A complete synthetic freeze: five physical plans per K, all twelve roles."""
    binding, approved = runtime(base)
    model = base / "model.json"
    process.dump(model, {"synthetic": True, "inputs": {"SYNTHETIC_operator_profile": "0" * 64},
                         "assumptions": {"power": "SYNTHETIC declared assumption"}})
    (base / "plans").mkdir()
    plans, ids = [], {}
    for k in campaign.KS:
        for name, (fs, fg) in POLICIES.items():
            identifier = f"k{k}_{name}"
            path = base / "plans" / f"{identifier}.csv"
            config = campaign.campaign_config(k)
            capture.write_plan(path, config, fs, fg)
            ids[k, name] = identifier
            time, energy = VALUES[k][name]
            plans.append(dict(id=identifier, k=k, plan={"path": f"plans/{identifier}.csv", "sha256": process.sha(path)},
                              config=config, prediction={"time_ms": time * 0.98, "energy_mj": energy * 1000 * 1.01}))
    roles = [dict(k=k, slack=slack, prediction_margin=mu, static_pick=ids[k, "static"], dynamic_pick=ids[k, "dynamic"],
                  mean_control=ids[k, "mean"], portfolio_pick=ids[k, "dynamic"], missing_reason=None)
             for k in campaign.KS for slack in campaign.SLACKS for mu in campaign.MARGINS]
    orders = {}
    for block in campaign.BLOCKS:
        order = sorted(plan["id"] for plan in plans)
        random.Random(f"synthetic-timing-{block}").shuffle(order)
        orders[block] = order
    gate = {key: "SYNTHETIC" for key in campaign.TINY_KEYS}
    return dict(schema_version=1, kind="boundary_campaign_freeze", status="FROZEN", synthetic=True,
                runtime_binding={"path": "binding.json", "sha256": process.sha(binding)},
                approved_runtime={"path": "approved_runtime.json", "sha256": process.sha(approved)},
                model={"path": "model.json", "sha256": process.sha(model)}, blocks=5, plans=plans,
                reference_by_k={str(k): ids[k, "reference"] for k in campaign.KS},
                unlocked_by_k={str(k): ids[k, "unlocked"] for k in campaign.KS},
                roles=roles, block_orders=orders, tiny_gates_by_k={str(k): dict(gate) for k in campaign.KS},
                clock_coverage_policy=dict(campaign.COVERAGE))


def write_freeze(base, document, name="freeze.json"):
    path = base / name
    path.write_text(json.dumps(document, indent=1))
    return path, process.sha(path)


def node_and_cleanup(base):
    devices = [dict(cuda_index=i, uuid="GPU-" + format(i + 1, "032x"), pci_bus_id=f"0000:{i + 1:02x}:00.0", name="SYNTHETIC A100",
                    memory_total_bytes=40 << 30, cuda_memory_total_bytes=40 << 30,
                    supported_graphics_clocks_mhz=[1005, 1155, 1200, 1410]) for i in range(4)]
    node = base / "node.json"
    process.dump(node, {"schema_version": 1, "kind": "boundary_allocated_node", "status": "SYNTHETIC_ALLOCATED_NODE",
                        "synthetic": True, "devices": devices,
                        "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}})
    return node, script(base / "nvidia-smi", CLEANUP)


class SyntheticEvidence:
    """Real evidence helpers, except run/tiny validation, which return declared SYNTHETIC values."""

    def __init__(self, values=VALUES):
        self.real, self.values = API["evidence"], values

    def __getattr__(self, name):
        return getattr(self.real, name)

    def validate_reference_gate(self, gate, parent):
        return {"status": "VALID_TINY_REFERENCE_GATE", "synthetic": True}

    def validate_run(self, wrapper, expected):
        wrapper = Path(wrapper)
        if (wrapper / "exit_code.txt").read_text().strip() != "0" or expected.get("stage") != "timing" \
                or expected.get("clock_coverage_policy") != campaign.COVERAGE or expected.get("tiny_gate") is None \
                or process.sha(wrapper / "plan.csv") != expected["plan_sha256"]:
            return {"status": "INVALID_RUN_EVIDENCE", "formal_result": False, "errors": ["synthetic stand-in refused"]}
        position = json.loads((wrapper / "contract.json").read_text())["campaign_position"]
        k, name = position["plan_id"][1:].split("_", 1)
        time, energy = self.values[int(k)][name]
        jitter = 1 + 0.002 * (int(position["block"]) - 3)
        return {"status": "VALID_RUN_EVIDENCE", "formal_result": False, "synthetic": True,
                "raw": {0: {"time_ms": time * 1.1, "energy_mj": energy * 1100.0},
                        1: {"time_ms": time * jitter, "energy_mj": energy * 1000.0 * jitter}}}


def api(values=VALUES):
    return dict(API, evidence=SyntheticEvidence(values))
