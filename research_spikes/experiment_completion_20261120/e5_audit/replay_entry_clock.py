#!/usr/bin/env python3
"""E5: does a steady-state replay pay an entry transition the frozen model does not charge?
Frozen predictions use simulate(initial_mhz=None): each GPU starts at its FIRST region clock. In the measured protocol
(1 warm-up + 1 measured replay, no clock reset between them) the measured replay starts at the LAST clock of the warm-up.
This re-scores every materialized plan of a frozen campaign with initial_mhz = last region clock per GPU (F_cal structure +
calibration as frozen) and lists the plans whose first and last clocks differ, with the measured in-window transition count."""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "region_scheduler_sim"))
import model, platforms, workloads
from executor_structure import import_region_edges, plan_from_executor_csv
from simulator import simulate
C = {"qr_a100_2242983": (ROOT / "qr_campaign_20261029", ROOT / "qr_campaign_20261029/results/sweep_2242983"),
     "cholesky_l40s_281794": (ROOT / "cholesky_l40s_chain_20261102", ROOT / "cholesky_l40s_chain_20261102/results/chain_281794")}
model.DEFAULT_REGION_DEPS = True
w = csv.writer(sys.stdout)
w.writerow(["campaign", "plan", "gpus_first_ne_last", "frozen_time_ms", "steady_entry_time_ms", "delta_time_pct", "frozen_energy_j", "steady_entry_energy_j", "delta_energy_pct", "measured_window_transitions_block1"])
for name, (camp, res) in C.items():
    fr = json.load(open(res / "freeze/frozen_predictions.json"))
    p = platforms.platform(fr["platform"], "drain", 15.0)
    p.kind_time_factor = {k: float(v["factor"]) for k, v in fr["calibration"]["kinds"].items() if k in p.curves}
    dag = workloads.cholesky(ROOT / "cost_calibration/inputs" / fr["input"])
    for n, info in fr["plans"].items():
        plan = plan_from_executor_csv(camp / f"plans_{fr['platform'].lower()}_{info['family']}" / f"{n}.csv")
        import_region_edges(plan, res / "materialize" / info["family"] / "runs" / n, publish_mode="none")
        first = [plan.regions[o[0]].mhz if o else None for o in plan.orders]
        last = [plan.regions[o[-1]].mhz if o else None for o in plan.orders]
        diff = [g for g in range(plan.k) if first[g] != last[g]]
        if not diff:
            continue
        base = simulate(plan, dag, p)
        steady = simulate(plan, dag, p, initial_mhz=[l if l is not None else 0 for l in last])
        assert abs(base.time_ms - info["frozen"]["time_ms"]) < 1e-6 * base.time_ms
        tr = ""
        f = res / "block_1" / info["family"] / "runs" / n / "raw_runs.csv"
        if f.exists():
            rows = [r for r in csv.DictReader(open(f)) if r["warmup"] == "0"]
            tr = ";".join(r["dvfs_transitions"] for r in rows)
        w.writerow([name, n, ";".join(map(str, diff)), base.time_ms, steady.time_ms, 100 * (steady.time_ms / base.time_ms - 1), base.energy_mj / 1e3, steady.energy_mj / 1e3, 100 * (steady.energy_mj / base.energy_mj - 1), tr])
