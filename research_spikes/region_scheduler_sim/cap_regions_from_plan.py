#!/usr/bin/env python3
"""Size-capped cut derived from an existing executor plan (2026-10-20 review): every region of the plan is split, in its
task-id order, into consecutive pieces of at most N tasks; GPU, clock, publish flags and task order are unchanged, so the
capped plan differs from its source ONLY in the cut. Splitting a region of an acyclic region graph into consecutive pieces
keeps it acyclic (a cycle through a piece would already be a cycle through the original region). Region ids are renumbered
in the original order, pieces in place, so they stay topological.
  usage: cap_regions_from_plan.py SRC.csv DST.csv N"""
import csv
import sys
from collections import defaultdict


def main():
    src, dst, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(src, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    by_region = defaultdict(list)
    for r in rows:
        by_region[int(r["region_id"])].append(r)
    new_id, out = 0, []
    for rid in sorted(by_region):
        tasks = sorted(by_region[rid], key=lambda r: int(r["task_id"]))
        for i in range(0, len(tasks), cap):
            for r in tasks[i:i + cap]:
                r = dict(r)
                r["region_id"] = str(new_id)
                out.append(r)
            new_id += 1
    out.sort(key=lambda r: int(r["task_id"]))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{src} -> {dst}: {len(by_region)} regions -> {new_id} (cap {cap})")


if __name__ == "__main__":
    main()
