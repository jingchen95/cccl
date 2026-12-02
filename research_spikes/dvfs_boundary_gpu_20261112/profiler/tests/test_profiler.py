#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU tests and negative controls for the operator profiler's parser, single-operator reference and source identity.
SYNTHETIC fixtures only (tests/fixtures.py); no GPU, no measurement. Run: python3 -B -m unittest -v tests/test_profiler.py"""
import csv
import io
import math
import re
import shutil
import struct
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILER = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROFILER / "tools"))
import fixtures  # noqa: E402
import parse_profile  # noqa: E402
import reference_ops  # noqa: E402


def args(out, **kw):
    base = dict(out=out, binary_sha=None, source_sha=None, numerical_receipt=None, expect_shape="2097152,16,256",
                expect_grid="480:510:15", expect_unlocked=False)
    base.update(kw)
    return Namespace(**base)


def rewrite(path, fn):
    with open(path, newline="") as stream:
        rows = fn(list(csv.reader(stream)))
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    Path(path).write_text(buf.getvalue())


def edit_kv(path, key, value):
    lines = [f"{key}={value}" if line.split("=", 1)[0] == key else line for line in Path(path).read_text().splitlines()]
    Path(path).write_text("\n".join(lines) + "\n")


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="profiler_test_"))
        self.raw = fixtures.make_profile(self.tmp / "raw")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def problems(self, **kw):
        problems, _ = parse_profile.validate(self.raw, args(self.tmp / "out", **kw))
        return problems

    def assertStops(self, pattern, **kw):
        problems = self.problems(**kw)
        self.assertTrue(problems, "expected a STOP")
        self.assertTrue(any(re.search(pattern, p) for p in problems), problems)

    def windows(self):
        return self.raw / "windows.csv"

    def measured_rows(self, rows, unit="0"):
        return [i for i, r in enumerate(rows) if r[0] == unit and r[4] == "measured"]

    # --- acceptance
    def test_good_profile_exports_complete_table(self):
        self.assertEqual(self.problems(), [])
        problems, parsed = parse_profile.validate(self.raw, args(self.tmp / "out"))
        receipt = parse_profile.export(self.raw, parsed, args(self.tmp / "out"))
        self.assertTrue(receipt["coverage_complete"])
        self.assertFalse(receipt["model_loadable"])
        table = reference_ops.read_csv(self.tmp / "out" / "profile_table.csv")
        self.assertEqual(len(table), 9)
        self.assertEqual({r["status"] for r in table}, {"VALID"})
        self.assertEqual({r["fraction_within_15mhz"] for r in table}, {"1.0"})

    def test_missing_grid_points_are_reported_missing_not_filled(self):
        _, parsed = parse_profile.validate(self.raw, args(self.tmp / "out"))
        receipt = parse_profile.export(self.raw, parsed, args(self.tmp / "out", expect_grid="480:1410:15"))
        self.assertFalse(receipt["coverage_complete"])
        self.assertEqual(receipt["coverage"], {"VALID": 9, "MISSING": 180})

    def test_unsupported_frequency_is_reported_and_not_measured(self):
        raw = fixtures.make_profile(self.tmp / "raw_u", unsupported=(495,))
        problems, parsed = parse_profile.validate(raw, args(self.tmp / "o"))
        self.assertEqual(problems, [])
        receipt = parse_profile.export(raw, parsed, args(self.tmp / "o"))
        self.assertEqual(receipt["coverage"], {"VALID": 6, "UNSUPPORTED_FREQUENCY": 3})

    def test_unlocked_control_is_a_separately_named_point(self):
        raw = fixtures.make_profile(self.tmp / "raw_x", unlocked=True)
        problems, parsed = parse_profile.validate(raw, args(self.tmp / "o"))
        self.assertEqual(problems, [])
        receipt = parse_profile.export(raw, parsed, args(self.tmp / "o", expect_unlocked=True))
        table = {(r["operator"], r["point"]): r for r in reference_ops.read_csv(self.tmp / "o" / "profile_table.csv")}
        self.assertEqual(table[("gemm", "unlocked")]["requested_mhz"], "0")
        self.assertEqual(table[("gemm", "unlocked")]["fraction_within_15mhz"], "")  # no requested clock to attain
        self.assertTrue(receipt["coverage_complete"])

    def test_capped_short_windows_are_exported_as_not_valid(self):
        raw = fixtures.make_profile(self.tmp / "raw_s", max_ops=8)  # the cap leaves every window far below min_window_ms
        problems, parsed = parse_profile.validate(raw, args(self.tmp / "o"))
        self.assertEqual(problems, [])
        receipt = parse_profile.export(raw, parsed, args(self.tmp / "o"))
        self.assertEqual(receipt["coverage"], {"SHORT_WINDOW": 9})
        self.assertFalse(receipt["coverage_complete"])

    def test_short_window_labelled_measured_stops(self):
        def shorten(r):  # one measured window at 900 ms with consistent per-op / energy values, unit still MEASURED
            for x in r:
                if x[0] == "1" and x[4] == "measured" and x[5] == "2":
                    x[7] = "900.0"
                    x[12] = repr(900.0 / int(x[6]))
            return r
        rewrite(self.windows(), shorten)
        self.assertStops("inconsistent with window lengths")

    # --- identity
    def test_layout_mismatch_stops(self):
        edit_kv(self.raw / "identity.txt", "activation_layout", "column-major")
        self.assertStops("activation_layout")

    def test_gemm_shape_of_the_old_screen_stops(self):
        edit_kv(self.raw / "identity.txt", "gemm_mnk", "rows,features,features")
        self.assertStops("gemm_mnk")

    def test_math_mode_and_algorithm_mismatch_stop(self):
        edit_kv(self.raw / "identity.txt", "blas_math", "CUBLAS_DEFAULT_MATH")
        edit_kv(self.raw / "identity.txt", "spmm_algorithm", "CUSPARSE_SPMM_CSR_ALG2")
        problems = self.problems()
        self.assertTrue(any("blas_math" in p for p in problems) and any("spmm_algorithm" in p for p in problems), problems)

    def test_other_shape_stops(self):
        edit_kv(self.raw / "identity.txt", "features", "128")
        self.assertStops("identity features")

    def test_other_profiler_source_stops(self):
        self.assertStops("profiler source", source_sha="0" * 64)

    # --- schedule / coverage
    def test_schedule_not_from_the_declared_seed_stops(self):
        rewrite(self.raw / "schedule.csv", lambda r: [r[0], r[2][:1] + r[1][1:], r[1][:1] + r[2][1:]] + r[3:])
        self.assertStops("schedule.csv differs")

    def test_scheduled_unit_without_a_record_stops(self):
        rewrite(self.raw / "units.csv", lambda r: r[:-1])
        self.assertStops("one row per scheduled unit")

    def test_snapped_request_stops(self):
        rewrite(self.windows(), lambda r: [x if x[0] != "2" else x[:2] + [str(int(x[2]) + 15)] + x[3:] for x in r])
        self.assertStops("snapping")

    def test_supported_clock_reported_unsupported_stops(self):
        rewrite(self.raw / "units.csv", lambda r: [r[0], r[1][:4] + ["UNSUPPORTED_FREQUENCY", "", "", "", "", ""]] + r[2:])
        self.assertStops("reported unsupported although")

    # --- windows / counts / units
    def test_duplicate_measured_window_number_stops(self):
        def dup(r):
            i = self.measured_rows(r)
            r[i[2]][5] = "1"
            return r
        rewrite(self.windows(), dup)
        self.assertStops("not exactly 0..2")

    def test_missing_measured_window_stops(self):
        rewrite(self.windows(), lambda r: [x for k, x in enumerate(r) if k != self.measured_rows(r)[1]])
        self.assertStops("not exactly 0..2")

    def test_nonfinite_value_stops(self):
        rewrite(self.windows(), lambda r: [r[0]] + [x if k != 1 else x[:11] + ["nan"] + x[12:] for k, x in enumerate(r[1:])])
        self.assertStops("non-finite|non-numeric")

    def test_wrong_unit_header_stops(self):
        rewrite(self.windows(), lambda r: [[c.replace("energy_mj", "energy_j") for c in r[0]]] + r[1:])
        self.assertStops("windows.csv header")

    def test_energy_counter_backwards_stops(self):
        def back(r):
            k = self.measured_rows(r)[0]
            r[k][10] = str(int(r[k][9]) - 5)
            return r
        rewrite(self.windows(), back)
        self.assertStops("backwards")

    def test_measured_op_counts_differ_stops(self):
        def change(r):
            k = self.measured_rows(r)[1]
            r[k][6] = str(int(r[k][6]) + 1)
            return r
        rewrite(self.windows(), change)
        self.assertStops("fixed op count|per-op values")

    def test_per_op_not_window_over_ops_stops(self):
        def change(r):
            k = self.measured_rows(r)[0]
            r[k][13] = repr(float(r[k][13]) * 0.9)
            return r
        rewrite(self.windows(), change)
        self.assertStops("per-op values")

    def test_clock_sample_count_mismatch_stops(self):
        rewrite(self.raw / "clock_samples.csv", lambda r: r[:-1])
        self.assertStops("clock samples")

    def test_all_zero_outputs_stop(self):
        rewrite(self.raw / "output_samples.csv", lambda r: [r[0]] + [x[:4] + ["0.0"] if x[0] == "3" else x for x in r[1:]])
        self.assertStops("output samples")

    def test_pilot_continuing_past_pilot_ms_stops(self):
        def extend(r):
            pilots = [k for k, x in enumerate(r) if x[0] == "0" and x[4] == "pilot"]
            last = list(r[pilots[-1]])
            last[5] = str(int(last[5]) + 1)
            last[6] = str(int(last[6]) * 2)
            r.insert(pilots[-1] + 1, last)
            return r
        rewrite(self.windows(), extend)
        self.assertStops("pilot")

    def test_export_never_overwrites(self):
        (self.tmp / "out").mkdir()
        import subprocess
        r = subprocess.run([sys.executable, "-I", str(PROFILER / "tools" / "parse_profile.py"), str(self.raw), "--out", str(self.tmp / "out"),
                            "--expect-grid", "480:510:15"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("exists", r.stdout + r.stderr)


class ReferenceTests(unittest.TestCase):
    ROWS, NNZ, F = 32, 4, 8

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="profiler_ref_"))
        self.graph, self.weights, self.x0 = reference_ops.data(self.ROWS, self.NNZ, self.F, 0)
        self.good = reference_ops.expected_outputs(self.ROWS, self.NNZ, self.F, 0)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def check(self, **override):
        outputs = {op: [reference_ops.f32(v) for v in vals] for op, vals in self.good.items()}
        outputs.update(override)
        d = fixtures.make_dump(self.tmp / f"d{len(list(self.tmp.iterdir()))}", self.ROWS, self.NNZ, self.F, outputs)
        return reference_ops.compare_dump(d)

    def test_single_operator_math_composes_to_the_executor_chain_reference(self):
        chain = reference_ops.executor_reference.reference(self.ROWS, self.NNZ, self.F, 0, 1, 1)
        mine = reference_ops.flat(reference_ops.gemm(reference_ops.spmm(self.graph, self.x0), self.weights))
        self.assertEqual(chain, mine)

    def test_good_dump_passes(self):
        self.assertEqual(self.check()["status"], "PASS")

    def test_gemm_with_transposed_weights_fails(self):
        wt = [list(col) for col in zip(*self.weights)]
        self.assertEqual(self.check(gemm=reference_ops.flat(reference_ops.gemm(self.x0, wt)))["status"], "FAIL")

    def test_gemm_on_a_column_major_reinterpretation_fails(self):
        flat = reference_ops.flat(self.x0)  # the old screen's flat-buffer reading: X as column-major (N,F)
        colmajor = [[flat[c * self.ROWS + r] for c in range(self.F)] for r in range(self.ROWS)]
        y = reference_ops.gemm(colmajor, self.weights)
        reread = [y[r][c] for c in range(self.F) for r in range(self.ROWS)]
        self.assertEqual(self.check(gemm=reread)["status"], "FAIL")

    def test_spmm_with_transposed_matrix_fails(self):
        transposed = [[] for _ in range(self.ROWS)]
        for r, row in enumerate(self.graph):
            for c, w in row:
                transposed[c].append((r, w))
        self.assertEqual(self.check(spmm=reference_ops.flat(reference_ops.spmm(transposed, self.x0)))["status"], "FAIL")

    def test_skipped_operator_output_equal_to_input_fails(self):
        self.assertEqual(self.check(spmm=reference_ops.flat(self.x0))["status"], "FAIL")
        self.assertEqual(self.check(gemm=reference_ops.flat(self.x0))["status"], "FAIL")

    def test_init_must_match_bit_for_bit(self):
        values = [reference_ops.f32(v) for v in self.good["init"]]
        bits = struct.unpack("<I", struct.pack("<f", values[5]))[0]
        values[5] = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
        result = self.check(init=values)
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("1 values differ", " ".join(result["errors"]))

    def test_wrong_size_and_identity_fail(self):
        self.assertEqual(self.check(spmm=self.good["spmm"][:-1])["status"], "FAIL")
        outputs = {op: [reference_ops.f32(v) for v in vals] for op, vals in self.good.items()}
        d = fixtures.make_dump(self.tmp / "ident", self.ROWS, self.NNZ, self.F, outputs)
        edit_kv(d / "identity.txt", "gemm_operands", "X;W")
        self.assertEqual(reference_ops.compare_dump(d)["status"], "FAIL")

    def test_upstream_reference_hash_is_enforced(self):
        want = [l for l in (PROFILER / "UPSTREAM_SOURCES.sha256").read_text().splitlines() if l.endswith("/reference.py")][0].split()[0]
        import hashlib
        self.assertEqual(hashlib.sha256((PROFILER / "upstream" / "reference.py").read_bytes()).hexdigest(), want)


class SourceIdentityTests(unittest.TestCase):
    SOURCE = (PROFILER / "src" / "operator_profiler.cu").read_text()
    UPSTREAM = (PROFILER / "upstream" / "phase_boundary.cu").read_text()

    @staticmethod
    def block(text, start):
        i = text.index(start)
        depth, j = 0, text.index("{", i)
        while True:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
            if depth == 0:
                return text[i:j]

    def test_generators_and_normaliser_are_verbatim_executor_code(self):
        for start in ("__global__ void initialize_graph(", "__global__ void initialize_weights(", "__global__ void initialize_input(",
                      "float harmonic(int count)"):
            self.assertEqual(self.block(self.SOURCE, start), self.block(self.UPSTREAM, start), start)

    def test_library_calls_match_the_executor_call(self):
        self.assertIn("cublasSgemm(d.dense, CUBLAS_OP_N, CUBLAS_OP_N, d.features, d.rows, d.features, &alpha, d.weights, d.features, d.gemm_in,", self.SOURCE)
        self.assertIn("cublasSgemm(device.dense, CUBLAS_OP_N, CUBLAS_OP_N, o.features, o.rows, o.features,", self.UPSTREAM)
        for token in ("CUSPARSE_ORDER_ROW", "CUSPARSE_SPMM_ALG_DEFAULT", "CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE",
                      "CUBLAS_PEDANTIC_MATH", "CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F"):
            self.assertIn(token, self.SOURCE)
            self.assertIn(token, self.UPSTREAM)

    def test_identity_strings_written_by_the_binary_are_the_parser_expectation(self):
        written = dict(re.findall(r'\\n([a-z_0-9]+)=([^"\\]*)', self.block(self.SOURCE, "void write_identity(")))
        for key, value in reference_ops.IDENTITY.items():
            if key in ("schema_version", "executor_source_sha256", "activation_layout", "precision", "spmm_operations", "spmm_algorithm",
                       "blas_math", "gemm_operands"):
                continue  # adjacent literals; checked below as substrings
            self.assertEqual(written.get(key), value, key)
        for key, value in reference_ops.IDENTITY.items():
            self.assertIn(f"{key}={value}", self.SOURCE.replace('"\n    << "', ""), key)

    def test_default_grid_is_the_declared_63_points(self):
        points, _, _ = parse_profile.declared("operator_profiler --output x")
        self.assertEqual(len(points), 63)
        self.assertEqual((points[0][1], points[-1][1]), (480, 1410))
        self.assertIn("for (unsigned f = 480; f <= 1410; f += 15)", self.SOURCE)

    def test_execution_units_text_matches_the_parser(self):
        for value in parse_profile.EXECUTION.values():
            if value not in ("EXECUTION_COMPLETE", "0", "profile"):
                self.assertIn(value, self.SOURCE)


if __name__ == "__main__":
    unittest.main()
