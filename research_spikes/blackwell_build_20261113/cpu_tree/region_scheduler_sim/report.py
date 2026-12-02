# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Render the study tables from the evaluated plans (also usable on study_rows.csv).

The "planner" column is the policy actually proposed: every candidate (uniform, per-GPU static,
offline DP, online region scheduler for each region size) is evaluated in this simulator before
the run and the lowest-energy feasible one is chosen, so uniform is a possible decision and the
planner can never lose to it in the model.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

GROUPS = (1, 4, 16)


def pct(a, b):
    return 100 * (1 - a / b)


def best_of(rows, prefix, slack, k=None):
    cands = [r for r in rows if r["slack_pct"] == slack and r["policy"].startswith(prefix) and (k is None or r["k"] == k)]
    return min(cands, key=lambda r: r["energy_mj"]) if cands else None


def cell(r, with_k=True):
    if r is None:
        return "-"
    return f"{r['gain_vs_default_pct']:+.1f}%" + (f" (k{r['k']})" if with_k else "")


def render(platform_name, transfer_source, max_gpus, d_time, d_energy, rows, dag_desc):
    slacks = sorted({r["slack_pct"] for r in rows})
    lines = [f"## {platform_name}: {dag_desc}", "",
             f"Default CUDASTF (k={max_gpus}, user placement, one graph, boost clocks): {d_time:.0f} ms, "
             f"{d_energy / 1000:.1f} J. Transfer model: {transfer_source}.", "",
             "### Energy vs default, best GPU count per policy (k in parentheses)", "",
             "| slack | HEFT+uniform | HEFT+power cap | HEFT+static/GPU | HEFT+offline DP | online region scheduler | SM co-scheduling | **planner (best candidate)** | planner − uniform |",
             "|---|---|---|---|---|---|---|---|---|"]
    for slack in slacks:
        u, w, s, d, o, c = (best_of(rows, p, slack) for p in ("heft+uniform", "heft+cap", "heft+static", "heft+dp", "online", "heft+cosched"))
        p = best_of(rows, "", slack)
        ocell = "-" if o is None else f"{o['gain_vs_default_pct']:+.1f}% (k{o['k']}, {o['policy'][7:]}, {o['switches']} sw)"
        ccell = "-" if c is None else f"{c['gain_vs_default_pct']:+.1f}% (k{c['k']}, {c['plan'][:24]}, t {c['time_ms'] / c['default_time_ms']:.2f}x)"
        delta = "-" if (u is None or p is None) else f"{pct(p['energy_mj'], u['energy_mj']):+.1f}%"
        pcell = "-" if p is None else f"**{p['gain_vs_default_pct']:+.1f}%** ({p['policy']}, k{p['k']})"
        lines.append(f"| {slack}% | {cell(u)} | {cell(w)} | {cell(s)} | {cell(d)} | {ocell} | {ccell} | {pcell} | {delta} |")
    lines += ["", f"### Same GPU count (k = {max_gpus}): what each decision adds", "",
              "| slack | uniform | power cap | static | DP | online (best G) | co-scheduling | planner |", "|---|---|---|---|---|---|---|---|"]
    for slack in slacks:
        cells = [cell(best_of(rows, p, slack, max_gpus), False) for p in ("heft+uniform", "heft+cap", "heft+static", "heft+dp", "online", "heft+cosched", "")]
        lines.append(f"| {slack}% | " + " | ".join(cells) + " |")
    lines += ["", "### Online scheduler by region granularity (energy vs default, best k)", "",
              "| slack | " + " | ".join(f"G={G}" for G in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for slack in slacks:
        cells = []
        for G in GROUPS:
            r = best_of(rows, f"online_G{G}", slack)
            cells.append("-" if r is None else f"{r['gain_vs_default_pct']:+.1f}% (k{r['k']}, {r['switches']} sw)")
        lines.append(f"| {slack}% | " + " | ".join(cells) + " |")
    lines += ["", "### Plans chosen by the online scheduler (best G and k)", ""]
    for slack in slacks:
        o = best_of(rows, "online", slack)
        if o and o.get("mix"):
            mix = "; ".join(f"gpu{g}: " + ", ".join(f"{k} {v:.0%}" for k, v in m.items()) for g, m in enumerate(o["mix"]) if m)
            lines.append(f"- {slack}%: {o['plan']}  \n  kind mix {mix}")
        elif o:
            lines.append(f"- {slack}%: {o['plan']}")
    return lines


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "study_rows.csv")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for key in ("slack_pct", "k", "switches"):
            r[key] = int(float(r[key]))
        for key in ("time_ms", "energy_mj", "gain_vs_default_pct", "default_time_ms", "default_energy_mj"):
            r[key] = float(r[key])
    for platform in sorted({r["platform"] for r in rows}):
        prow = [r for r in rows if r["platform"] == platform]
        print("\n".join(render(platform, prow[0].get("transfer", "?"), max(r["k"] for r in prow), prow[0]["default_time_ms"],
                               prow[0]["default_energy_mj"], prow, prow[0].get("workload", "?"))))


if __name__ == "__main__":
    main()
