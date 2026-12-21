"""Evaluate exact projections under repeated assignments of physical byte sizes."""
import json
from dataclasses import replace
from itertools import product
from random import Random
from time import process_time

from causal_memory import ProjectedMemory, Storage, peak_bound
from study_causal_memory import pipeline_inputs, sum_live

SEED = 640119


def exhaustive(rng):
    for _ in range(64):
        count = rng.randrange(6, 11)
        parents = {i: {j for j in range(i) if rng.random() < .15} for i in range(count)}
        storage = []
        for _ in range(rng.randrange(5, 16)):
            finish = rng.randrange(1, count)
            start = rng.randrange(finish)
            parents[finish].add(start)
            storage.append(Storage(str(rng.randrange(3)), rng.randrange(1, 80), start, finish))
        model = ProjectedMemory(parents, storage)
        got = model.query([item.size for item in storage])
        expected = {device: 0 for device in got}
        for bits in range(1 << count):
            prefix = {i for i in range(count) if bits & (1 << i)}
            if any(not parents[i] <= prefix for i in prefix):
                continue
            for device in expected:
                expected[device] = max(expected[device], sum_live(prefix, storage, device))
        assert {d: value for d, (value, _) in got.items()} == expected
        for device, (value, witness) in got.items():
            full = model.lift(witness)
            assert all(parents[p] <= full for p in full)
            assert sum_live(full, storage, device) == value


def pipeline_study(rng):
    rows = []
    for shape_index, (depth, batches) in enumerate(product((4, 8, 16, 32), (6, 12))):
        parents, _, storage, _ = pipeline_inputs(depth, batches)
        start = process_time()
        model = ProjectedMemory(parents, storage)
        compile_time = process_time() - start
        old_time, new_time = 0., 0.
        repeats = []
        for query in range(12):
            sizes = [round(item.size * rng.uniform(.4, 1.8)) for item in storage]
            modified = [replace(s, size=v) for s, v in zip(storage, sizes)]
            answers, timings = {}, {}
            order = ("baseline", "projection") if (shape_index + query) % 2 == 0 else (
                "projection", "baseline")
            for method in order:
                start = process_time()
                answers[method] = (peak_bound(parents, modified) if method == "baseline"
                                   else model.query(sizes))
                timings[method] = process_time() - start
            old_time += timings["baseline"]
            new_time += timings["projection"]
            for device, (projected_value, projected_witness) in answers["projection"].items():
                witness = model.lift(projected_witness)
                assert answers["baseline"][device][0] == projected_value
                assert sum_live(witness, modified, device) == projected_value
            repeats.append(dict(query=query, timings=timings,
                                max_peak=max(result[0] for result in answers["projection"].values())))
        rows.append(dict(depth=depth, batches=batches, graph_events=len(parents),
                         projected_events_max=max(map(len, model.graphs.values())),
                         compile_s=compile_time, unprojected_queries_s=old_time,
                         projected_queries_s=new_time, queries=repeats))
    totals = {name: sum(r[name] for r in rows) for name in (
        "compile_s", "unprojected_queries_s", "projected_queries_s")}
    return dict(heldout=rows, totals=totals,
                amortized_speedup=totals["unprojected_queries_s"]/
                (totals["compile_s"]+totals["projected_queries_s"]))


if __name__ == "__main__":
    generator = Random(SEED)
    exhaustive(generator)
    results = pipeline_study(generator)
    print(json.dumps(dict(seed=SEED, exhaustive_cases=64, **results), indent=2))
