# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU generation and sealing. All placements receive exactly the same clock menu."""

import json
import random

import panel
from panel import GRID, HIGH, D, digest, encode, write
from v2_stats import V, best, opportunity


def identity():
    files = [
        "v2_design.json",
        "v2_panel.py",
        "v2_stats.py",
        "v2_gate.cuh",
        "v2_build.py",
        "v2_run.py",
    ]
    return {
        **panel.bundle(),
        **{f: digest((panel.HERE / f).read_bytes()) for f in files},
    }


def costs(work, profiles):
    overhead = 2 * D["layers"] * D["assumptions"]["task_overhead_ms"]

    def batch(s, f):
        sparse = profiles[panel.NAMES[panel.SHAPES.index(s)]]
        gemm = profiles[panel.NAMES[3 if s[0] == 1048576 else 4]]
        return (
            3 * (sparse.time_ms(f) + gemm.time_ms(f)) + overhead,
            3 * (sparse.energy_mj(f) + gemm.energy_mj(f))
            + overhead * D["assumptions"]["idle_locked_w"],
        )

    return [{f: batch(s, f) for f in GRID} for s in work["shapes"]]


def placements(work, cost):
    maps = panel.placements(cost)
    # Shape affinity without equal-count overload: segment the shape-sorted list
    # at the closest cumulative quarter-work boundaries. Do not reorder execution.
    order = sorted(range(len(cost)), key=work["shapes"].__getitem__)
    prefix = [0.0]
    for b in order:
        prefix.append(prefix[-1] + cost[b][HIGH[0]][0])
    cuts = [0]
    for g in (1, 2, 3):
        legal = range(cuts[-1] + 2, len(cost) - 2 * (4 - g) + 1)
        cuts.append(min(legal, key=lambda n: abs(prefix[n] - prefix[-1] * g / 4)))
    cuts.append(len(cost))
    mapping = [0] * len(cost)
    for g in panel.GPUS:
        for i in order[cuts[g] : cuts[g + 1]]:
            mapping[i] = g
    canonical, _ = panel.canonical(mapping)
    maps.setdefault(canonical, {})["type_weighted"] = HIGH
    return maps


def staged(rows, seed, deadline):
    """Two orthogonal traversals, one common rectangular universe and equal unique scores."""
    high = [r for r in rows if tuple(r["mhz"]) == HIGH]
    first = [r for r in rows if r["mapping_sha256"] == seed]
    pivot = min(high, key=lambda r: (r["ms"], r["J"], r["id"]))
    vector = best(first, deadline)
    if vector is None:
        # A seed can miss the fastest-relative deadline even at fmax.
        vector = min(first, key=lambda r: (r["ms"], r["J"], r["id"]))

    def traverse(initial, second, start):
        winner = best(second, deadline)
        visited = sorted({r["id"] for r in initial + second})
        return {
            "pivot": start["id"],
            "id": winner["id"] if winner else None,
            "unique_scores": len(visited),
            "visited_sha256": digest(encode(visited)),
            "changed_map": winner is not None
            and winner["mapping_sha256"] != start["mapping_sha256"],
        }

    pf = traverse(
        high, [r for r in rows if r["mapping_sha256"] == pivot["mapping_sha256"]], pivot
    )
    cf = traverse(first, [r for r in rows if r["mhz"] == vector["mhz"]], vector)
    if (
        pf["unique_scores"] != cf["unique_scores"]
        or cf["unique_scores"] != len(high) + len(first) - 1
    ):
        raise ValueError("unmatched traversal")
    return {"placement_first": pf, "clock_first": cf}


def gate_roles(cohort, rows, pred):
    by_id = {r["id"]: r for r in rows}

    def named(label, f):
        return next(
            r for r in rows if label in r["families"] and tuple(r["mhz"]) == (f,) * 4
        )

    if cohort == "equal":
        other = by_id[pred["cases"][V["primary"]]["ids"]["U"]]
        ref = named("eft", 1410)
        if other["id"] == ref["id"]:
            other = named("eft", 1275)
        return {"high": ref["id"], "control": other["id"]}
    picks = {
        label: named(label, 1410)["id"]
        for label in ("rr", "eft", "balanced", "grouped")
    }
    picks["uniform_5"] = pred["cases"]["eft_5"]["ids"]["U"]
    if list(picks.values()).count(picks["uniform_5"]) > 1:
        del picks["uniform_5"]
    u = by_id[pred["cases"][V["primary"]]["ids"]["U"]]
    near = sorted(
        (
            r
            for r in rows
            if r["mapping_sha256"] == u["mapping_sha256"] and r["uniform"]
        ),
        key=lambda r: (abs(r["mhz"][0] - u["mhz"][0]), r["mhz"]),
    )
    for r in near:
        if len(set(picks.values())) >= 8:
            break
        if r["id"] not in picks.values():
            picks["near_" + str(r["mhz"][0])] = r["id"]
    # Prefer feasible low-energy nonuniform nominees from different structures.
    candidates = [r for r in rows if max(r["mhz"]) - min(r["mhz"]) > GRID.step]
    used = set()
    for key in ("eft_1", "eft_5"):
        limit = pred["cases"][key]["deadline_ms"]
        r = min(
            candidates,
            key=lambda x: (
                x["ms"] > limit,
                x["mapping_sha256"] in used,
                max(x["ms"] - limit, 0),
                x["J"],
                x["id"],
            ),
        )
        picks["static_" + key] = r["id"]
        candidates.remove(r)
        used.add(r["mapping_sha256"])
    return picks


def make_cohort(cohort, profiles):
    work = panel.workload(cohort)
    cost = costs(work, profiles)
    maps = placements(work, cost)
    ref = next(m for m, labels in maps.items() if "eft" in labels)
    eft = panel.score(cost, ref, HIGH)[0]
    fastest = min(panel.score(cost, m, HIGH)[0] for m in maps)
    limits = {
        f"{i}_{s}": anchor * (1 + s / 100)
        for i, anchor in enumerate([eft, fastest])
        for s in V["slacks"]
    }
    menu = set(panel.vectors(maps))
    for m in maps:
        menu.update(panel.static_sensitivity(cost, m, limits))
    # Give even the perfectly balanced structure local feasible perturbations.
    # A one-tick speedup per device around each placement-aware U optimum.
    uniform = [
        (
            *panel.score(cost, m, (f,) * 4),
            digest(panel.plan_bytes(work, m, (f,) * 4)),
            f,
        )
        for m in maps
        for f in GRID
    ]
    for limit in limits.values():
        f = min((e, t, h, f) for t, e, h, f in uniform if t <= limit)[-1]
        if f < max(GRID):
            menu.update(
                tuple(f + (GRID.step if j == g else 0) for j in panel.GPUS)
                for g in panel.GPUS
            )
    rows = []
    for m, labels in maps.items():
        loads = sorted(
            [
                sum(x == g and shape == s for x, shape in zip(m, work["shapes"]))
                for s in panel.SHAPES
            ]
            for g in panel.GPUS
        )
        for v in sorted(menu):
            t, e = panel.score(cost, m, v)
            sha = digest(panel.plan_bytes(work, m, v))
            rows.append(
                {
                    "source": "CPU_MODEL",
                    "id": cohort + "_" + sha[:16],
                    "sha256": sha,
                    "mapping_sha256": digest(encode(m)),
                    "mapping": m,
                    "shape_loads": loads,
                    "families": list(labels),
                    "mhz": v,
                    "uniform": len(set(v)) == 1,
                    "ms": t,
                    "J": e,
                    "sampled": True,
                }
            )
    high = next(r for r in rows if r["mapping"] == ref and r["mhz"] == HIGH)
    pred = opportunity(rows, high["id"], "CPU_MODEL")
    stages = {
        k: staged(rows, high["mapping_sha256"], case["deadline_ms"])
        for k, case in pred["cases"].items()
    }
    roles = gate_roles(cohort, rows, pred)
    return {
        "work": work,
        "rows": rows,
        "reference": high["id"],
        "gate": roles,
        "predictions": pred,
        "staged": stages,
        "maps": len(maps),
        "vectors": len(menu),
        "menu_sha256": digest(encode(sorted(menu))),
    }


def orders(names, phase):
    n = V[phase + "_blocks"]
    rng = random.Random(str(V["seed"]) + ":" + phase)
    ids = sorted(names)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate config")
    return [rng.sample(ids, len(ids)) for _ in range(n)]


def freeze(prior):
    if (
        V["k"] != D["k"]
        or V["k"] != 4
        or V["uniform_mhz"] != [min(GRID), max(GRID), GRID.step]
        or V["poll_tolerance_mhz"] >= GRID.step / 2
        or V["slacks"] != D["slacks_percent"]
    ):
        raise ValueError("design mismatch")
    profiles = panel.curves(prior)
    cohorts = {c: make_cohort(c, profiles) for c in ("mixed", "equal")}
    gate = [name for p in cohorts.values() for name in p["gate"].values()]
    if not 8 <= len(gate) <= 12:
        raise ValueError("diagnostic size")
    all_ids = [r["id"] for p in cohorts.values() for r in p["rows"]]
    return {
        "version": V["version"],
        "identity": identity(),
        "design": V,
        "base_design": D,
        "profiles": prior,
        "hardware": "NOT RUN",
        "acquisition": "UNKNOWN",
        "panels": cohorts,
        "orders": {
            "gate": orders(gate, "gate"),
            "discovery": orders(all_ids, "discovery"),
            "confirmation_priority": orders(all_ids, "confirmation"),
        },
    }


def plan_path(root, name):
    return root / "plans" / (name + ".csv")


def prepare(root, prior):
    data = freeze(prior)
    root.mkdir(parents=True)
    (root / "plans").mkdir()
    for c, p in data["panels"].items():
        for r in p["rows"]:
            plan_path(root, r["id"]).write_bytes(
                panel.plan_bytes(p["work"], r["mapping"], r["mhz"])
            )
            if r["id"] == p["reference"]:
                plan_path(root, c + "_tiny").write_bytes(
                    panel.plan_bytes(panel.workload(c, True), r["mapping"], HIGH)
                )
    write(root / "v2.json", data)
    for stage in ("gate", "discovery"):
        write(root / (stage + ".json"), ticket(data, stage))
    return digest((root / "v2.json").read_bytes())


def ticket(data, stage):
    return {
        "freeze": digest(encode(data) + b"\n"),
        "phase": stage,
        "order": data["orders"][stage],
        "profiles": V["profile_mhz"] if stage == "gate" else [],
        "status": "PROPOSED",
    }


def load(root, sha):
    raw = (root / "v2.json").read_bytes()
    if digest(raw) != sha:
        raise ValueError("v2 freeze mismatch")
    data = json.loads(raw)
    if encode(freeze(data["profiles"])) + b"\n" != raw:
        raise ValueError("v2 regeneration failed")
    for stage in ("gate", "discovery"):
        if (root / (stage + ".json")).read_bytes() != encode(
            ticket(data, stage)
        ) + b"\n":
            raise ValueError("phase ticket mismatch")
    return data
