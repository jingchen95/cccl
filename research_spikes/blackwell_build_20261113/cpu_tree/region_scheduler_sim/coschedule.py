# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""SM-partition co-scheduling model for the planner, built from the sm_partition_energy measurements.

A GPU can be split once into two lanes (green contexts) of S and N-S SMs. A task on a lane runs
with time T(f) x time_factor(kind, f, S) x interference(kind, other lane's kind), and draws dynamic
power dyn(kind, f, S) on top of the GPU's idle power; the two lanes' dynamic powers add and the sum is
clamped at the board power cap (what the measured pairs show: additive below the cap, flat at it).

Sources per platform: single-operator SM sweeps (time and power vs SMs at the default clock and one
locked clock) and concurrent pairs (measured slowdown of each side when both lanes are busy).
"""

from __future__ import annotations

import bisect
import csv
import re
import statistics as st
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SPIKES = Path(__file__).resolve().parent.parent

# simulator task kinds -> measured operator prefix in the SM sweeps
PREFIX_OF_KIND = [
    (re.compile(r"^spmm"), "cusparseSpMM"),
    (re.compile(r"^gemm|GEMM"), "cublasSgemm"),
    (re.compile(r"^triad"), "triad"),
    (re.compile(r"^softmax|SOFTMAX"), "softmax"),
    (re.compile(r"^layernorm|LAYERNORM"), "layernorm"),
    (re.compile(r"^embed|EMBEDDING"), "embed"),
    (re.compile(r"^sgemm_small|DLRM_GEMM"), "sgemm_small"),
    (re.compile(r"^dgemm_tile|POTRF|TRSM|SYRK"), "dgemm_tile"),
]


def prefix_of(kind):
    for pattern, prefix in PREFIX_OF_KIND:
        if pattern.search(kind):
            return prefix
    return None


@dataclass
class SMCurve:
    """time_ms and board power (W) vs SM count for one operator at one requested clock."""

    prefix: str
    mhz: int
    points: dict  # sms -> (time_ms, power_w)

    def __post_init__(self):
        self._s = sorted(self.points)

    def _interp(self, sms, idx):
        s = self._s
        if sms <= s[0]:
            return self.points[s[0]][idx]
        if sms >= s[-1]:
            return self.points[s[-1]][idx]
        j = bisect.bisect_left(s, sms)
        if s[j] == sms:
            return self.points[sms][idx]
        lo, hi = s[j - 1], s[j]
        w = (sms - lo) / (hi - lo)
        return self.points[lo][idx] * (1 - w) + self.points[hi][idx] * w

    @property
    def full(self):
        return self._s[-1]

    def time_factor(self, sms):
        return self._interp(sms, 0) / self.points[self.full][0]

    def power_w(self, sms):
        return self._interp(sms, 1)


@dataclass
class CoscheduleModel:
    platform_name: str
    total_sms: int
    cap_w: float
    curves: dict = field(default_factory=dict)  # (prefix, mhz) -> SMCurve; mhz 0 = default clocks
    pairs: dict = field(default_factory=dict)  # (prefix_a, prefix_b, mhz) -> list of (sa, sb, slow_a, slow_b, power_w)
    source: str = ""

    def measured_clocks(self, prefix):
        return sorted(m for (p, m) in self.curves if p == prefix)

    def _curve_for(self, prefix, mhz, f_max):
        """Nearest measured clock: default rows stand for f_max."""
        clocks = self.measured_clocks(prefix)
        if not clocks:
            return None
        target = f_max if mhz == 0 else mhz
        best = min(clocks, key=lambda m: abs((f_max if m == 0 else m) - target))
        return self.curves[(prefix, best)]

    def time_factor(self, kind, mhz, sms, f_max):
        prefix = prefix_of(kind)
        c = self._curve_for(prefix, mhz, f_max) if prefix else None
        if c is None or sms <= 0:
            return 1.0
        return c.time_factor(sms)

    def dyn_power_share(self, kind, mhz, sms, f_max, idle_w):
        """Fraction of the whole-device dynamic power that `sms` SMs draw for this kind (at the nearest
        measured clock); 1.0 when the kind has no SM curve or the lane is the whole device."""
        prefix = prefix_of(kind)
        c = self._curve_for(prefix, mhz, f_max) if prefix else None
        if c is None or sms <= 0:
            return 1.0
        full_dyn = max(c.power_w(c.full) - idle_w, 1e-6)
        return max(c.power_w(sms) - idle_w, 0.0) / full_dyn

    def _dyn_scale(self, kind, mhz, f_max, platform):
        """Dynamic-power scale of clock `mhz` relative to the SM curve's measured clock, from the
        frequency curve at full SMs: (P(f) - idle) / (P(f_meas) - idle)."""
        prefix = prefix_of(kind)
        c = self._curve_for(prefix, mhz, f_max) if prefix else None
        if c is None:
            return 1.0
        f_meas = f_max if c.mhz == 0 else c.mhz
        f = f_max if mhz == 0 else mhz
        if f == f_meas:
            return 1.0
        curve = platform.curves.get(kind)
        if curve is None:
            return 1.0
        idle = platform.idle_w(mhz)
        p_f = curve.energy_mj(f) / curve.time_ms(f) - idle
        p_m = curve.energy_mj(f_meas) / curve.time_ms(f_meas) - idle
        return max(p_f, 1e-6) / max(p_m, 1e-6)

    @staticmethod
    def _dyn_scale_between(kind, f_from, f_to, idle_from, idle_to, platform):
        """(P(f_to) - idle_to) / (P(f_from) - idle_from) from the operator's frequency curve at full SMs."""
        curve = platform.curves.get(kind)
        if curve is None:
            return 1.0
        p_to = curve.energy_mj(f_to) / curve.time_ms(f_to) - idle_to
        p_from = curve.energy_mj(f_from) / curve.time_ms(f_from) - idle_from
        return max(p_to, 1e-6) / max(p_from, 1e-6)

    def fit_exact_pairs(self, platform):
        """Exact-kind pair rows (mixed-size pairs): their slowdowns are the measured concurrent lane times over
        the kind's own standalone time at the lane's SM count (frequency curve x SM-curve time factor), not
        over the default operator's SM curve. Called once the platform's operator curves are known."""
        for (pa, pb, m), rows in self.pairs.items():
            if pa not in platform.curves or pb not in platform.curves:
                continue
            f = platform.f_max if m == 0 else m
            fixed = []
            for sa, sb, slow_a, slow_b, power, ta, tb in rows:
                ref_a = platform.curves[pa].time_ms(f) * self.time_factor(pa, m, sa, platform.f_max)
                ref_b = platform.curves[pb].time_ms(f) * self.time_factor(pb, m, sb, platform.f_max)
                fixed.append((sa, sb, ta / ref_a if ref_a > 0 else slow_a, tb / ref_b if ref_b > 0 else slow_b, power, ta, tb))
            rows[:] = fixed

    def standalone_power(self, kind, mhz, sms, f_max, platform):
        """Board power (W) while only this lane computes: the measured single-operator power at `sms`
        SMs (nearest measured clock), its dynamic part rescaled to `mhz`."""
        prefix = prefix_of(kind)
        c = self._curve_for(prefix, mhz, f_max) if prefix else None
        if c is None:
            return None
        idle = platform.idle_w(mhz)
        idle_meas = platform.idle_w(c.mhz)
        return idle + max(c.power_w(sms) - idle_meas, 0.0) * self._dyn_scale(kind, mhz, f_max, platform)

    def _pair_keys(self, kind_a, kind_b):
        """The pair table's names for this pair of kinds: exact kinds when measured, else operator prefixes."""
        if any((a, b) in ((kind_a, kind_b), (kind_b, kind_a)) for (a, b, _) in self.pairs):
            return kind_a, kind_b
        return prefix_of(kind_a), prefix_of(kind_b)

    def pair_power(self, kind_a, kind_b, mhz, sa, sb, f_max, platform):
        """Board power while both lanes compute: measured concurrent power of the operator pair at the
        nearest split (linear between measured splits), rescaled like standalone_power. None if unmeasured."""
        pa, pb = self._pair_keys(kind_a, kind_b)
        if pa is None or pb is None:
            return None
        clocks = sorted({m for (a, b, m) in self.pairs if (a, b) in ((pa, pb), (pb, pa))})
        if not clocks:
            return None
        target = f_max if mhz == 0 else mhz
        m = min(clocks, key=lambda c: abs((f_max if c == 0 else c) - target))
        rows = self.pairs.get((pa, pb, m))
        key = sa
        if rows is None:
            rows = self.pairs.get((pb, pa, m))
            key = sb
        pts = sorted((r[0], r[4]) for r in rows)
        if key <= pts[0][0]:
            p = pts[0][1]
        elif key >= pts[-1][0]:
            p = pts[-1][1]
        else:
            j = bisect.bisect_left([x for x, _ in pts], key)
            (x0, p0), (x1, p1) = pts[j - 1], pts[j]
            p = p0 + (p1 - p0) * (key - x0) / (x1 - x0)
        idle_meas = platform.idle_w(m)
        idle = platform.idle_w(mhz)
        f_meas = f_max if m == 0 else m
        f = f_max if mhz == 0 else mhz
        # the pair row's dynamic power is rescaled from the row's own clock (frequency curve of lane a)
        scale = 1.0 if f == f_meas else self._dyn_scale_between(kind_a, f_meas, f, idle_meas, idle, platform)
        return idle + max(p - idle_meas, 0.0) * scale

    def interference(self, kind_a, kind_b, mhz, sa, sb, f_max):
        """(slow_a, slow_b) measured for the nearest split of this operator pair; (1, 1) if unmeasured."""
        pa, pb = self._pair_keys(kind_a, kind_b)
        if pa is None or pb is None:
            return 1.0, 1.0
        clocks = sorted({m for (a, b, m) in self.pairs if (a, b) == (pa, pb) or (a, b) == (pb, pa)})
        if not clocks:
            return 1.0, 1.0
        target = f_max if mhz == 0 else mhz
        m = min(clocks, key=lambda c: abs((f_max if c == 0 else c) - target))
        rows = self.pairs.get((pa, pb, m))
        flipped = False
        if rows is None:
            rows = self.pairs.get((pb, pa, m))
            flipped = True
        if not rows:
            return 1.0, 1.0
        row = min(rows, key=lambda r: abs(r[0] - (sb if flipped else sa)))
        return (row[3], row[2]) if flipped else (row[2], row[3])


def _parse_pair(cfg):
    """(a, b, a_sms, b_sms, a_ms, b_ms, kind_a, kind_b): the operator names, SM counts and standalone
    times of the two sides, plus the simulator kind of each side when the side configuration names a
    GCN shape (spmm_n<rows>m_d<nnz>_f<features>, gemm_m<rows>m_k<f>_n<f>), else None."""
    body = cfg[len("pair:"):]
    cfg_a = cfg_b = ""
    if ";a_cfg=" in body:
        body, rest = body.split(";a_cfg=", 1)
        cfg_a, cfg_b = (rest.split(";b_cfg=", 1) + [""])[:2]
    parts = dict(p.split("=", 1) for p in body.split(";") if "=" in p)
    if "a" in parts:
        return (parts["a"], parts["b"], int(parts["a_sms"]), int(parts["b_sms"]), float(parts["a_ms"]), float(parts["b_ms"]),
                kind_of_cfg(cfg_a), kind_of_cfg(cfg_b))
    return "spmm", "gemm", int(parts["spmm_sms"]), int(parts["gemm_sms"]), float(parts["spmm_ms"]), float(parts["gemm_ms"]), None, None


def kind_of_cfg(cfg):
    """Simulator kind from a sm_sweep side configuration, e.g. 'cusparseSpMM:rows=1048576;nnz_per_row=16;features=256'
    -> 'spmm_n1m_d16_f256', 'cublasSgemm:m=2097152;n=k=256' -> 'gemm_m2m_k256_n256'; None for other operators."""
    import re
    m = re.match(r"cusparseSpMM:rows=(\d+);nnz_per_row=(\d+);features=(\d+)", cfg)
    if m:
        return f"spmm_n{int(m.group(1)) // 1048576}m_d{m.group(2)}_f{m.group(3)}"
    m = re.match(r"cublasSgemm:m=(\d+);n=k=(\d+)", cfg)
    if m:
        return f"gemm_m{int(m.group(1)) // 1048576}m_k{m.group(2)}_n{m.group(2)}"
    return None


OP_PREFIX = {"spmm": "cusparseSpMM", "gemm": "cublasSgemm", "triad": "triad", "softmax": "softmax", "layernorm": "layernorm",
             "embed": "embed", "sgemm_small": "sgemm_small", "dgemm_tile": "dgemm_tile"}


def load_model(platform_name, result_dirs, total_sms, cap_w):
    """Build the model from one or more sm_partition_energy result directories (their workers/*.csv)."""
    by = defaultdict(list)
    pair_rows = defaultdict(list)
    for d in result_dirs:
        for path in Path(d).glob("workers/sweep*_gpu*.csv"):
            with path.open(newline="") as stream:
                for r in csv.DictReader(stream):
                    cfg = r["configuration"]
                    mhz = int(r["mhz_requested"])
                    if cfg.startswith("pair:"):
                        a, b, sa, sb, ta, tb, ka, kb = _parse_pair(cfg)
                        row = (ta, tb, float(r["ms_per_op"]), float(r["mj_per_op"]))
                        if ka and kb:
                            # exact shapes: the model prefers these (mixed-size pairs); the prefix key keeps the
                            # equal-size default pairs (2M x 16 SpMM with the 2M GEMM) for any shape
                            pair_rows[(ka, kb, mhz, sa, sb)].append(row)
                            if (ka, kb) == ("spmm_n2m_d16_f256", "gemm_m2m_k256_n256"):
                                pair_rows[(OP_PREFIX[a], OP_PREFIX[b], mhz, sa, sb)].append(row)
                        else:
                            pair_rows[(OP_PREFIX[a], OP_PREFIX[b], mhz, sa, sb)].append(row)
                    else:
                        prefix = cfg.split(":")[0]
                        by[(prefix, mhz, int(r["sms_granted"]))].append((float(r["ms_per_op"]), float(r["mj_per_op"])))
    curves = {}
    for (prefix, mhz, sms), vals in by.items():
        t = st.median(v[0] for v in vals)
        e = st.median(v[1] for v in vals)
        curves.setdefault((prefix, mhz), {})[sms] = (t, e / t)  # W = mJ/ms
    model = CoscheduleModel(platform_name, total_sms, cap_w, source=", ".join(str(d) for d in result_dirs))
    for key, pts in curves.items():
        model.curves[key] = SMCurve(key[0], key[1], pts)
    for (pa, pb, mhz, sa, sb), vals in pair_rows.items():
        # SM-demand curves exist per operator prefix; an exact-kind pair uses its prefix's curve
        ca = _nearest_curve(model, prefix_of(pa) or pa, mhz)
        cb = _nearest_curve(model, prefix_of(pb) or pb, mhz)
        if ca is None or cb is None:
            continue
        ta = st.median(v[0] for v in vals)
        tb = st.median(v[1] for v in vals)
        t_layer = st.median(v[2] for v in vals)
        e_layer = st.median(v[3] for v in vals)
        slow_a = ta / ca._interp(sa, 0)
        slow_b = tb / cb._interp(sb, 0)
        model.pairs.setdefault((pa, pb, mhz), []).append((sa, sb, slow_a, slow_b, e_layer / t_layer, ta, tb))
    return model


def _nearest_curve(model, prefix, mhz):
    """The operator's SM curve at the pair row's clock, else at the nearest locked clock (default rows only
    stand for default rows)."""
    if (prefix, mhz) in model.curves:
        return model.curves[(prefix, mhz)]
    clocks = [m for m in model.measured_clocks(prefix) if (m == 0) == (mhz == 0)]
    return model.curves[(prefix, min(clocks, key=lambda m: abs(m - mhz)))] if clocks else None


def a100_model():
    root = SPIKES / "sm_partition_energy" / "results" / "lille"
    dirs = [d for d in (root / "sm_2231281", root / "sm_2231392", root / "small_2231550", root / "mixedpairs_2232686") if d.exists()]
    return load_model("A100", dirs, 108, 400.0)


def h200_model():
    root = SPIKES / "sm_partition_energy" / "results" / "lille"
    dirs = [d for d in (root / "sm_2231294", root / "sm_2231393", root / "small_2231549") if d.exists()]
    return load_model("H200", dirs, 132, 600.0)


def l40s_model():
    root = SPIKES / "sm_partition_energy" / "results" / "minerva"
    dirs = [d for d in root.glob("sm_*") if (d / "workers").exists()]
    return load_model("L40S", dirs, 142, 350.0)


MODELS = {"A100": a100_model, "H200": h200_model, "L40S": l40s_model}


if __name__ == "__main__":
    for name, make in MODELS.items():
        m = make()
        print(f"{name}: {len(m.curves)} SM curves, pairs {[(k, len(v)) for k, v in m.pairs.items()]}")
        for key in sorted(m.curves):
            c = m.curves[key]
            print(f"  {key}: time x at half SMs {c.time_factor(m.total_sms // 2):.2f}, power {c.power_w(c.full):.0f} W full / {c.power_w(m.total_sms // 2):.0f} W half")
        for key, rows in m.pairs.items():
            for r in rows:
                print(f"  pair {key}: split {r[0]}/{r[1]} slow {r[2]:.2f}/{r[3]:.2f}, {r[4]:.0f} W")
