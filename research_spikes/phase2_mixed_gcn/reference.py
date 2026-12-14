# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Independent FP64 oracle for H3 = A^3 H0 W^3. No dense million-row allocation."""

import functools
import math

from panel import contract


def position(j, n, f):
    if n * f <= 64:
        return (j // f) % n, j % f
    if j < 4:
        return (n - 1 if j & 1 else 0, f - 1 if j & 2 else 0)
    return (j * 2654435761 + 12345) % n, (j * 40503 + 7) % f


@functools.lru_cache(None)
def dense_table(f):
    # There are only 251 distinct possible input rows, indexed by initial residue.
    x = [
        [0.01 * ((start + 17 * i) % 251) / 251 for i in range(f)]
        for start in range(251)
    ]
    columns = [
        [0.002 * ((17 * (i * f + j) + 11) % 251) / 251 for i in range(f)]
        for j in range(f)
    ]
    for _ in range(3):
        x = [[sum(a * b for a, b in zip(row, col)) for col in columns] for row in x]
    return x


@functools.lru_cache(None)
def leaf_weights(n, d, row):
    # A row of A^3 grouped by leaf row modulo 251. Preserve modulo n at EACH hop.
    hist = [0.0] * 251
    inv = [1 / (j + 1) for j in range(d)]
    for i, wi in enumerate(inv):
        a = (131 * row + 8191 * i) % n
        for j, wj in enumerate(inv):
            b = (131 * a + 8191 * j) % n
            for k, wk in enumerate(inv):
                hist[((131 * b + 8191 * k) % n) % 251] += wi * wj * wk
    return hist


@functools.lru_cache(None)
def expected(n, d, f, b):
    if n & (n - 1) or d > n:
        raise ValueError("oracle needs power-of-two rows and unique CSR lanes")
    table = dense_table(f)
    by_row = [table[(r * f * 17 + 11 + b * 7919) % 251] for r in range(251)]
    # For power-of-two n each lane is a permutation (131 odd). Hence column sums
    # are identical, and the total output sum also has a cheap independent check.
    total = (
        sum(sum(values) * ((n + 250 - r) // 251) for r, values in enumerate(by_row))
        * sum(1 / (j + 1) for j in range(d)) ** 3
    )
    samples = []
    for j in range(64):
        r, c = position(j, n, f)
        samples.append(
            (
                r,
                c,
                sum(w * values[c] for w, values in zip(leaf_weights(n, d, r), by_row)),
            )
        )
    return total, samples


def verify(folder, work, name, repeats):
    f = work["features"]
    shapes = work["shapes"]
    if work["layers"] != 3:
        raise ValueError("wrong depth")

    def index(filename, keys):
        result = {}
        for row in contract.read_csv(folder / filename):
            key = tuple(int(row[k]) for k in keys)
            if row["plan"] != name or key in result:
                raise ValueError("wrong plan or duplicate numeric record")
            result[key] = row
        return result

    sums = index("checksums.csv", ["repeat", "batch"])
    samples = index("samples.csv", ["repeat", "batch", "index"])
    previous = {}
    for i in range(repeats):
        for b, (n, d) in enumerate(shapes):
            total, values = expected(n, d, f, b)
            row = sums.pop((i, b))
            sq = float(row["sum_of_squares"])
            if (
                int(row["rows"]) != n
                or not math.isfinite(sq)
                or sq <= 0
                or not math.isclose(float(row["sum"]), total, rel_tol=1e-4)
                or not math.isclose(previous.setdefault(b, sq), sq, rel_tol=1e-5)
            ):
                raise ValueError("invalid batch moments")
            for j, (r, c, x) in enumerate(values):
                sample = samples.pop((i, b, j))
                if tuple(int(sample[k]) for k in ("rows", "row", "feature")) != (
                    n,
                    r,
                    c,
                ) or not math.isclose(
                    float(sample["value"]), x, rel_tol=3e-5, abs_tol=1e-12
                ):
                    raise ValueError(f"batch {b} sample {j} mismatch")
    if sums or samples:
        raise ValueError("extra numerics")
