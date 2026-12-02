#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU unit/negative tests for the independent numerical gate, no GPU evidence."""
import csv
import math
from pathlib import Path
import struct
import tempfile
import unittest

import reference


class ReferenceTests(unittest.TestCase):
    def test_dense_is_row_major_with_nonidentity_weights(self):
        graph, weights = reference.coefficients(2, 1, 2)
        values = reference.initial(2, 2, 0)
        expected = [sum(values[row][inner] * weights[inner][column] for inner in range(2))
                    for row in range(2) for column in range(2)]
        # rows2 -> (row*131)%2 is the identity sparse mapping here.
        self.assertEqual(reference.reference(2, 1, 2, 0, 1, 1), expected)
        self.assertGreater(weights[0][1], 0)
        self.assertLess(weights[0][0], 1)

    def test_long_chain_is_bounded_and_batch_distinct(self):
        first = reference.reference(8, 4, 4, 0, 32, 64)
        second = reference.reference(8, 4, 4, 1, 32, 64)
        self.assertGreater(min(first), 0.009)
        self.assertLess(max(first), 0.013)
        self.assertNotEqual(first, second)

    def test_deep_chain_detects_missing_sparse_and_dense_steps(self):
        expected = reference.reference(64, 4, 8, 0, 32, 64)
        rms = math.sqrt(sum(value * value for value in expected) / len(expected))
        for propagation, dense in [(31, 64), (32, 63)]:
            omitted = reference.reference(64, 4, 8, 0, propagation, dense)
            error = max(abs(a - b) for a, b in zip(expected, omitted)) / rms
            self.assertGreater(error, 2e-5, (propagation, dense, error))

    def fixture(self, path):
        metadata = dict(status="EXECUTION_COMPLETE", exit_code="0", mode="verification", verify="1", dump_full="1",
                        buffers_per_slot="2", activation_layout="row-major", input_mode="batch-reset",
                        blas_math="CUBLAS_PEDANTIC_MATH", spmm_algorithm="CUSPARSE_SPMM_ALG_DEFAULT",
                        blas_m="features", blas_n="rows", blas_k="features", blas_operands="W;X",
                        per_gpu_task_order="serial-token-rw", switch_mode="drain", warmup_outputs_recorded="1",
                        rows="4", nnz_per_row="2", features="3", batches="2", propagation_steps="2", dense_steps="4",
                        warmup="1", repeats="2")
        (path / "execution.txt").write_text("".join(f"{key}={value}\n" for key, value in metadata.items()))
        records = []
        for iteration in range(3):
            for batch in range(2):
                values = reference.reference(4, 2, 3, batch, 2, 4)
                values = [reference.f32(value) for value in values]
                name = f"output_i{iteration}_b{batch}.f32"
                (path / name).write_bytes(struct.pack("<12f", *values))
                records.append(dict(iteration=iteration, warmup=int(iteration == 0), batch=batch, finite=1, nonzero=1, full_output=name,
                                    sum=sum(values), sum_of_squares=sum(value * value for value in values), min=min(values), max=max(values)))
        self.write_rows(path, records)
        return records

    @staticmethod
    def write_rows(path, records):
        with (path / "verification.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["iteration", "warmup", "batch", "finite", "nonzero", "full_output",
                                                        "sum", "sum_of_squares", "min", "max"])
            writer.writeheader()
            writer.writerows(records)

    def check_mutation(self, mutate):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            records = self.fixture(path)
            self.assertEqual(reference.compare_directory(path)["status"], "PASS")
            mutate(path, records)
            self.assertEqual(reference.compare_directory(path)["status"], "FAIL")

    def test_complete_fixture_accepts(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(Path(directory))
            report = reference.compare_directory(Path(directory))
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(len(report["comparisons"]), 6)
            self.assertFalse(report["campaign_size_accuracy_proven"])

    def test_wrong_batch_rejected(self):
        self.check_mutation(lambda path, _: (path / "output_i1_b1.f32").write_bytes((path / "output_i1_b0.f32").read_bytes()))

    def test_nan_rejected(self):
        self.check_mutation(lambda path, _: (path / "output_i1_b0.f32").write_bytes(struct.pack("<12f", *([float("nan")] + [1] * 11))))

    def test_missing_record_rejected(self):
        self.check_mutation(lambda path, rows: self.write_rows(path, rows[:-1]))

    def test_duplicate_record_rejected(self):
        self.check_mutation(lambda path, rows: self.write_rows(path, rows + rows[:1]))

    def test_wrong_math_identity_rejected(self):
        self.check_mutation(lambda path, _: (path / "execution.txt").write_text((path / "execution.txt").read_text().replace("CUBLAS_PEDANTIC_MATH", "TF32")))

    def test_wrong_warmup_rejected(self):
        def mutate(path, rows):
            rows[0]["warmup"] = 0
            self.write_rows(path, rows)
        self.check_mutation(mutate)

    def test_fabricated_moment_rejected(self):
        def mutate(path, rows):
            rows[0]["sum"] = float("nan")
            self.write_rows(path, rows)
        self.check_mutation(mutate)


if __name__ == "__main__":
    unittest.main()
