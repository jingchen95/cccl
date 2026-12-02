# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU regressions for the graph executor's predecessor barrier before deferred copies."""

import unittest

from model import Curve, DAG, Plan, Platform, Region, Task, Transfer
from simulator import simulate


def platform():
    # Four MB takes four ms. No switch/submission/idle cost obscures the dependency ordering under test.
    return Platform("dependency-test", (1000,), 0, 0, 0, 0, 0, 0, Transfer(0, 1, 0), curves={
        "fast": Curve("fast", {1000: (1.0, 1.0)}),
        "slow": Curve("slow", {1000: (10.0, 10.0)}),
    })


def three_regions(inputs=(0, 1), extra=None, graph=True, first_bytes=4000000):
    dag = DAG([Task(0, "fast", (), first_bytes), Task(1, "slow", (), 4000000), Task(2, "fast", inputs, 0)])
    plan = Plan("three-regions", 3, [Region(index, [index], index, 1000) for index in range(3)],
                [[0], [1], [2]], region_deps=graph, extra_region_preds=extra or {})
    return dag, plan


class GraphPrecopyDependencyTest(unittest.TestCase):
    def test_every_producer_is_ready_before_first_copy(self):
        dag, plan = three_regions()
        result = simulate(plan, dag, platform())
        # Both inputs must be ready at t=10, then two serial 4-ms copies precede the 1-ms consumer.
        # The old model copied the early input at t=1..5 while waiting for the other producer: 15 ms instead of 19.
        self.assertEqual(result.region_start[2], 18.0)
        self.assertEqual(result.finish[2], 19.0)
        self.assertEqual(result.time_ms, 19.0)
        self.assertEqual(result.transfer_ms, 8.0)
        self.assertEqual(result.transfer_bytes, 8000000)

    def test_copy_order_predecessor_precedes_copy_not_only_consumer(self):
        dag, plan = three_regions(inputs=(0,), extra={2: [1]})
        result = simulate(plan, dag, platform())
        # An independent region's completion at t=10 guards the source replica, before the 4-ms copy starts.
        self.assertEqual(result.region_start[2], 14.0)
        self.assertEqual(result.time_ms, 15.0)
        self.assertEqual(result.transfer_ms, 4.0)

    def test_ordering_only_edge_still_guards_all_copies(self):
        dag = DAG([Task(0, "slow", (), 0), Task(1, "fast", (), 4000000), Task(2, "fast", (0, 1), 0)])
        plan = Plan("ordering-only", 3, [Region(index, [index], index, 1000) for index in range(3)],
                    [[0], [1], [2]], region_deps=True)
        result = simulate(plan, dag, platform())
        self.assertEqual(result.region_start[2], 14.0)
        self.assertEqual(result.time_ms, 15.0)
        self.assertEqual(result.transfer_bytes, 4000000)

    def test_already_resident_input_release_guards_other_input_copy(self):
        dag = DAG([Task(0, "slow", (), 4000000), Task(1, "fast", (), 4000000), Task(2, "fast", (0, 1), 0)])
        plan = Plan("resident-input", 3,
                    [Region(0, [0], 0, 1000), Region(1, [1], 2, 1000), Region(2, [2], 1, 1000)],
                    [[0], [2], [1]], region_deps=True)
        result = simulate(plan, dag, platform(), start_resident=[set(), {0}, set()])
        self.assertEqual(result.region_start[2], 14.0)
        self.assertEqual(result.time_ms, 15.0)
        self.assertEqual(result.transfer_bytes, 4000000)

    def test_published_input_does_not_wait_for_independent_producer_tail(self):
        dag = DAG([Task(0, "fast", (), 4000000), Task(1, "slow", (), 0), Task(2, "fast", (0,), 0)])
        plan = Plan("published-input", 2, [Region(0, [0, 1], 0, 1000), Region(1, [2], 1, 1000)],
                    [[0], [1]], region_deps=True, published={0})
        result = simulate(plan, dag, platform())
        self.assertEqual(result.region_start[1], 5.0)
        self.assertEqual(result.finish[2], 6.0)
        self.assertEqual(result.time_ms, 11.0)

        # A copy-order edge on that region pair overrides early publication and must wait for the full tail.
        plan.extra_region_preds = {1: [0]}
        guarded = simulate(plan, dag, platform())
        self.assertEqual(guarded.region_start[1], 15.0)
        self.assertEqual(guarded.time_ms, 16.0)

    def test_stream_backend_keeps_existing_per_input_copy_order(self):
        dag, plan = three_regions(graph=False)
        result = simulate(plan, dag, platform())
        self.assertEqual(result.region_start[2], 14.0)
        self.assertEqual(result.time_ms, 15.0)
        self.assertEqual(result.transfer_ms, 8.0)


if __name__ == "__main__":
    unittest.main()
