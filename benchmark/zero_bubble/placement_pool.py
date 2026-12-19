"""Audit a small ZeroBubble placement space from a trusted Alpa profile cache."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path

from profiled_hill_climb import Stage, stage_option


def export_profiles(placement, shapes, configs, overall, limits, phases, cache):
    """Export the native profiler's costs and memory bounds for CPU-only studies."""
    layers = overall.shape[0]
    records = []
    for start in range(layers):
        for end in range(start + 1, layers + 1):
            for mesh, shape in enumerate(shapes):
                for config in range(len(configs[mesh])):
                    index = start, end - 1, mesh, config
                    total = float(overall[index])
                    costs = [float(table[index]) for table in phases]
                    if math.isfinite(total):
                        records.append(dict(
                            stage=[start, end, mesh, config], devices=math.prod(shape),
                            limit=int(limits[index]), overall=total,
                            phases=[value if math.isfinite(value) else None for value in costs]))
    return dict(placement=placement, shapes=shapes, configs=configs,
                cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                profiles=records)


def enumerate_pool(snapshot):
    """Return every feasible plan and screen counts by stage depth."""
    shapes, configs = snapshot["shapes"], snapshot["configs"]
    layers = snapshot["placement"]["auto_layers"]
    devices = sum(map(math.prod, snapshot["placement"]["stage_option"]["submesh_physical_shapes"]))
    profiles = {Stage(*record["stage"]): record for record in snapshot["profiles"]}
    choices = [(mesh, config) for mesh, row in enumerate(configs) for config in range(len(row))]
    plans = {}
    counts = {}
    for depth in range(2, min(layers, devices) + 1):
        counter = Counter(nominal=0, feasible=0, missing_profile=0, memory_screen=0)
        mesh_options = [row for row in product(choices, repeat=depth)
                        if sum(math.prod(shapes[mesh]) for mesh, _ in row) == devices]
        for cuts, meshes in product(combinations(range(1, layers), depth - 1), mesh_options):
            bounds = (0, *cuts, layers)
            plan = tuple(Stage(start, end, mesh, config)
                         for start, end, (mesh, config) in zip(bounds, bounds[1:], meshes))
            counter["nominal"] += 1
            entries = [profiles.get(stage) for stage in plan]
            if any(entry is None or None in entry["phases"] for entry in entries):
                counter["missing_profile"] += 1
                continue
            if any(entry["limit"] < depth - i - 1 for i, entry in enumerate(entries)):
                counter["memory_screen"] += 1
                continue
            counter["feasible"] += 1
            key = f"p{len(plans) + 1:04}"
            plans[key] = dict(stages=plan, phase_seconds=[entry["phases"] for entry in entries],
                              stage_option=stage_option(plan, shapes, configs))
        counts[depth] = dict(counter)
    return dict(counts=counts, plans=plans)


def enumerate_plans(candidates, layers, devices, start=0):
    if start == layers and devices == 0:
        yield ()
        return
    for stage in candidates:
        if stage.start != start or stage.devices > devices:
            continue
        for tail in enumerate_plans(candidates, layers, devices - stage.devices, stage.end):
            if len(tail) <= stage.limit:
                yield (stage, *tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("pool", type=Path)
    args = parser.parse_args()
    placement = json.loads(args.placement.read_text())
    from profiled_hill_climb import read_profiles
    profiles = read_profiles(args.placement.parent, placement)
    snapshot = export_profiles(placement, *profiles, args.placement.parent / placement["profile_cache"])
    args.snapshot.write_text(json.dumps(snapshot, indent=2) + "\n")
    args.pool.write_text(json.dumps(enumerate_pool(snapshot), indent=2) + "\n")


if __name__ == "__main__":
    main()
