"""Matched CPU timing against a saved implementation of the same exact bound."""
import argparse
import importlib.util
from itertools import product
import json
from pathlib import Path
import sys
from time import process_time

from causal_memory import peak_bound
from study_causal_memory import pipeline_graph


def compare(reference):
    spec = importlib.util.spec_from_file_location("memory_bound_reference", reference)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    methods = dict(old=module.peak_bound, new=peak_bound)
    grid = list(product((4, 8, 16, 32), (4, 8, 16)))
    hold = [(8, 24), (16, 24), (32, 24), (48, 16)]
    rows = []
    for i, (depth, batches) in enumerate(grid+hold):
        order = ("old", "new") if i % 2 == 0 else ("new", "old")
        results, times = {}, {}
        for name in order:
            start = process_time()
            results[name] = pipeline_graph(depth, batches, memory_query=methods[name])
            times[name] = process_time() - start
        assert results["old"] == results["new"]
        rows.append(dict(depth=depth, batches=batches, order=order, heldout=(depth, batches) in hold,
                         results=results["new"], cpu_seconds=times))
    stats = {}
    for kind, use_heldout in (("original", False), ("heldout", True)):
        group = [row for row in rows if row["heldout"] == use_heldout]
        totals = {key: sum(row["cpu_seconds"][key] for row in group) for key in methods}
        stats[kind] = dict(cpu_seconds=totals, speedup=totals["old"]/totals["new"])
    return dict(rows=rows, stats=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference), indent=2))
