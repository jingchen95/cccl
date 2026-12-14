# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Shared strict estimands. Discovery and prediction nominate. Confirmation never optimizes."""

import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from statistics import mean, median, stdev

import panel

V = json.loads((panel.HERE / "v2_design.json").read_text())
ROLES = ("U", "N_fixed", "N", "nonuniform")
PAIRS = {
    "fixed": ("U", "N_fixed"),
    "interaction": ("N_fixed", "N"),
    "total": ("U", "N"),
    "nonuniform_only": ("U", "nonuniform"),
}


def order(row):
    return row["J"], row["ms"], row["id"]


def best(rows, deadline):
    return min((r for r in rows if r["ms"] <= deadline), key=order, default=None)


def high_ref(rows):
    return min(
        (r for r in rows if tuple(r["mhz"]) == panel.HIGH),
        key=lambda r: (r["ms"], r["J"], r["id"]),
    )["id"]


def frontier(rows):
    out = []
    energy = math.inf
    for r in sorted(rows, key=lambda x: (x["ms"], x["J"], x["id"])):
        if r["J"] < energy:
            out.append({k: r[k] for k in ("ms", "J", "id")})
            energy = r["J"]
    return out


def decompose(values):
    """Signed contrasts of fixed nominees are also defined for out-of-sample losses."""
    if values["U"] is None:
        return {key: None for key in PAIRS}
    out = {}
    for name, (a, b) in PAIRS.items():
        out[name] = None
        if values[a] is not None and values[b] is not None:
            delta = values[a] - values[b]
            out[name] = {"J": delta, "percent": 100 * delta / values["U"]}
    return out


def select(rows, deadline):
    u = best((r for r in rows if r["uniform"]), deadline)
    if not u:
        raise ValueError("missing feasible uniform reference")
    fixed = best(
        (r for r in rows if r["mapping_sha256"] == u["mapping_sha256"]), deadline
    )
    rich = best(rows, deadline)
    n = best((r for r in rows if not r["uniform"]), deadline)
    chosen = dict(zip(ROLES, (u, fixed, rich, n)))
    values = {k: r["J"] if r else None for k, r in chosen.items()}
    # Same-clock cross checks distinguish a conditional change of placement
    # from a universally better mapping overlooked in discovery.
    for key, m, v in (("U_at_N", u, rich), ("N_at_U", rich, u)):
        chosen[key] = next(
            r
            for r in rows
            if r["mapping_sha256"] == m["mapping_sha256"] and r["mhz"] == v["mhz"]
        )
    return {
        "ids": {k: r["id"] if r else None for k, r in chosen.items()},
        "p_U": {"k": 4, "mapping_sha256": u["mapping_sha256"]},
        "energies_J": values,
        "gains": decompose(values),
    }


def opportunity(rows, reference, source):
    index = {r["id"]: r for r in rows}
    fastest = high_ref(rows)
    by_vector = defaultdict(list)
    for r in rows:
        by_vector[tuple(r["mhz"])].append(r)
    cases = {}
    for basis in V["bases"]:
        anchor = reference if basis == "eft" else fastest
        for slack in V["slacks"]:
            limit = index[anchor]["ms"] * (1 + slack / 100)
            cases[f"{basis}_{slack}"] = {
                "anchor": anchor,
                "slack": slack,
                "deadline_ms": limit,
                "feasible": [r["id"] for r in rows if r["ms"] <= limit],
                "best_id_by_vector": {
                    "/".join(map(str, v)): winner["id"]
                    if (winner := best(opts, limit))
                    else None
                    for v, opts in by_vector.items()
                },
                "nominal_percent": 100 * (limit / index[reference]["ms"] - 1),
                "effective_percent": 100 * (limit / index[fastest]["ms"] - 1),
                **select(rows, limit),
            }
    return {
        "source": source,
        "fastest_high": fastest,
        "eft": reference,
        "cases": cases,
        "frontiers": {
            "uniform": frontier([r for r in rows if r["uniform"]]),
            "fixed_by_mapping": {
                m: frontier([r for r in rows if r["mapping_sha256"] == m])
                for m in sorted({r["mapping_sha256"] for r in rows})
            },
            "inclusive": frontier(rows),
            "nonuniform": frontier([r for r in rows if not r["uniform"]]),
        },
    }


def summarize(cohort, records, required, count):
    if set(records) != set(required):
        raise ValueError("incomplete or unexpected configurations")
    index = {r["id"]: r for r in cohort["rows"]}
    observed = []
    for name in sorted(required):
        blocks = records[name]
        if (
            len(blocks) != count
            or [r["block"] for r in blocks] != list(range(count))
            or any(
                not math.isfinite(r[k]) or r[k] <= 0
                for r in blocks
                for k in ("ms", "J")
            )
        ):
            raise ValueError("invalid or unpaired block")
        times = [r["ms"] for r in blocks]
        observed.append(
            {
                **index[name],
                "source": "NEW_GPU_MEASURED",
                "ms": median(times),
                "p95_ms": sorted(times)[math.ceil(0.95 * count) - 1],
                "J": median(r["J"] for r in blocks),
                "cv": {
                    k: stdev(b[k] for b in blocks) / mean(b[k] for b in blocks)
                    for k in ("ms", "J")
                },
                "blocks": blocks,
            }
        )
    return observed


def held_ids(cohort, discovery):
    ids = {r["id"] for r in cohort["rows"] if tuple(r["mhz"]) == panel.HIGH}
    for key, case in discovery["cases"].items():
        ids.update(case["ids"].values())
        ids.update(cohort["predictions"]["cases"][key]["ids"].values())
        ids.update(x["id"] for x in cohort["staged"][key].values())
    return sorted(ids - {None})


@lru_cache(None)
def draws(n):
    rng = random.Random(V["bootstrap_seed"])
    return [tuple(rng.randrange(n) for _ in range(n)) for _ in range(V["paired_draws"])]


@lru_cache(1024)
def intervals(a, b, u):
    """Resample entire paired blocks. Estimate difference of medians and ratio to uniform."""
    if a == b:
        return {"J": [0.0, 0.0], "percent": [0.0, 0.0]}
    dj = []
    pct = []
    for idx in draws(len(a)):
        delta = median(a[i] for i in idx) - median(b[i] for i in idx)
        dj.append(delta)
        pct.append(100 * delta / median(u[i] for i in idx))

    def bounds(v):
        v.sort()
        return [v[math.ceil(q * len(v)) - 1] for q in (0.025, 0.975)]

    return {"J": bounds(dj), "percent": bounds(pct)}


def evaluate(index, ids, anchor, slack):
    """No fallback, no reselection and no positive-savings credit for a late role."""
    limit = index[anchor]["ms"] * (1 + slack / 100)
    status = {}
    valid = {}
    for role, name in ids.items():
        if name is None:
            status[role] = {"status": "absent"}
            continue
        r = index[name]
        blocks = r["blocks"]
        paired = [
            x["ms"] <= a["ms"] * (1 + slack / 100)
            for x, a in zip(blocks, index[anchor]["blocks"])
        ]
        ok = r["ms"] <= limit
        status[role] = {
            "id": name,
            "paired_margin_ms_95": intervals(
                tuple(a["ms"] * (1 + slack / 100) for a in index[anchor]["blocks"]),
                tuple(b["ms"] for b in blocks),
                (1.0,) * len(blocks),
            )["J"],
            "status": "strict" if ok else "late",
            "paired": paired,
            "passes": sum(paired),
            "fraction": sum(paired) / len(paired),
            "ms": r["ms"],
            "J": r["J"],
            "p95_ms": r["p95_ms"],
        }
        if ok:
            valid[role] = tuple(b["J"] for b in blocks)
    values = {k: median(valid[k]) if k in valid else None for k in ROLES}
    gains = decompose(values)
    for k, (a, b) in PAIRS.items():
        if gains[k] is not None:
            gains[k]["paired_95"] = intervals(valid[a], valid[b], valid["U"])
    for arm in ("placement_first", "clock_first"):
        if arm in valid and "U" in valid:
            gains[arm] = {
                "J": values["U"] - median(valid[arm]),
                "paired_95": intervals(valid["U"], valid[arm], valid["U"]),
            }
    different = index[ids["U"]]["shape_loads"] != index[ids["N"]]["shape_loads"]
    switches = {}
    for left, right in (("U_at_N", "N"), ("N_at_U", "U")):
        if left not in status or right not in valid:
            continue
        if left in valid:
            switches[left] = (
                intervals(valid[left], valid[right], valid[right])["J"][0] > 0
            )
        else:
            switches[left] = (
                status[left]["status"] == "late"
                and status[left]["paired_margin_ms_95"][1] < 0
            )
    supported = bool(
        different
        and gains["interaction"]
        and gains["interaction"]["paired_95"]["J"][0] > 0
        and gains["total"]["paired_95"]["J"][0] > 0
        and len(switches) == 2
        and all(switches.values())
    )
    if "placement_first" in ids:
        pf, cf = ids["placement_first"], ids["clock_first"]
        if (
            pf
            and cf
            and index[pf]["mapping_sha256"] != index[cf]["mapping_sha256"]
            and all(key in valid for key in ("placement_first", "clock_first", "U"))
        ):
            a, b = valid["placement_first"], valid["clock_first"]
            gains["PF_minus_CF"] = {
                "J": median(a) - median(b),
                "paired_95": intervals(a, b, valid["U"]),
            }
    return {
        "deadline_ms": limit,
        "anchor": anchor,
        "roles": status,
        "gains": gains,
        "shape_loads_changed": different,
        "crossed_mapping_support": switches,
        "interaction_signal": supported,
    }


def discovery_result(cohort, records):
    rows = summarize(
        cohort, records, [r["id"] for r in cohort["rows"]], V["discovery_blocks"]
    )
    result = opportunity(rows, cohort["reference"], "NEW_GPU_MEASURED")
    result["observed"] = rows
    index = {r["id"]: r for r in rows}
    for case in result["cases"].values():
        ref = index[case["anchor"]]
        case["paired_passes"] = {
            r["id"]: sum(
                b["ms"] <= a["ms"] * (1 + case["slack"] / 100)
                for a, b in zip(ref["blocks"], r["blocks"])
            )
            for r in rows
        }
    return result


def confirmation(cohort, discovery, records):
    rows = summarize(
        cohort, records, held_ids(cohort, discovery), V["confirmation_blocks"]
    )
    index = {r["id"]: r for r in rows}
    out = {}
    for key, case in discovery["cases"].items():
        pre = cohort["predictions"]["cases"][key]
        ids = {**pre["ids"], **{k: x["id"] for k, x in cohort["staged"][key].items()}}
        # Fastest-high identity fixed separately on model vs discovery, never re-selected on holdout.
        prospective = evaluate(index, ids, pre["anchor"], pre["slack"])
        held = evaluate(index, case["ids"], case["anchor"], case["slack"])
        for r in (prospective, held):
            r["effective_percent"] = 100 * (
                r["deadline_ms"] / index[high_ref(rows)]["ms"] - 1
            )
            r["nominal_percent"] = 100 * (
                r["deadline_ms"] / index[cohort["reference"]]["ms"] - 1
            )
        out[key] = {"frozen_planner": prospective, "discovery_nominees": held}
        if pre["anchor"] == case["anchor"]:
            out[key]["planner_against_discovery_U"] = evaluate(
                index,
                dict(case["ids"], N=pre["ids"]["N"], U_at_N=None, N_at_U=None),
                case["anchor"],
                case["slack"],
            )["gains"]["total"]
    return {"source": "NEW_GPU_MEASURED", "held": out, "observed": rows}


def diagnostic(cohort, records):
    rows = summarize(cohort, records, cohort["gate"].values(), V["gate_blocks"])
    index = {r["id"]: r for r in rows}
    pred = {r["id"]: r for r in cohort["rows"]}
    errors = {}
    rankings = defaultdict(list)
    for label, name in cohort["gate"].items():
        errors[label] = {
            k: 100 * (index[name][k] / pred[name][k] - 1) for k in ("ms", "J")
        }
    for k in ("ms", "J"):
        for label, name in cohort["gate"].items():
            for other, target in cohort["gate"].items():
                if label >= other:
                    continue

                def sign(diff):
                    return int(diff > 0) - int(diff < 0)

                rankings[k].append(
                    [
                        label,
                        other,
                        sign(pred[name][k] - pred[target][k]),
                        sign(index[name][k] - index[target][k]),
                        intervals(
                            tuple(x[k] for x in index[name]["blocks"]),
                            tuple(x[k] for x in index[target]["blocks"]),
                            tuple(x[k] for x in index[name]["blocks"]),
                        )["J"],
                    ]
                )
    return {
        "source": "NEW_GPU_MEASURED",
        "diagnostic_only": True,
        "observed": rows,
        "actual_minus_model_percent": errors,
        "pairs_label_label_predsign_obssign_interval": dict(rankings),
    }
