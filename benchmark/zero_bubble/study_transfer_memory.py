"""Replay a common transfer timeline with and without its staging storage."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random

from memory_ledger import replay
from replay_memory import StageMemory, memory_events
from resource_replay import link_tasks, schedule
from transfer_memory import replay_transfer_memory

SEED = 934872
MIB = 1024**2


def oracle(timeline, profiles, sizes, phase_events):
    """Evaluate staging intervals against the per-device local event maxima."""
    phases = replay(phase_events, capture=True)["snapshots"]
    local_states = defaultdict(dict)
    for event, updated in zip(phase_events, phases):
        local_states[event.device].setdefault(event.time, []).append(updated)
    extras = defaultdict(list)
    for key, (begin, done) in timeline.items():
        if key[0] == "link":
            _, edge, direction, mb = key
            if direction == 0:
                start_i, end_i = edge, edge+1
                producer = ("compute", start_i, "F", mb)
                consumer = ("compute", end_i, "F", mb)
            else:
                start_i, end_i = edge+1, edge
                producer = ("compute", start_i, "B", mb)
                consumer = ("compute", end_i, "B" if end_i else "BW", mb)
            extras[str(start_i)].append((timeline[producer][1], done, sizes[edge][direction]))
            extras[str(end_i)].append((begin, timeline[consumer][1], sizes[edge][direction]))
    peaks = {}
    for i in range(len(profiles)):
        device = str(i)
        times = set(local_states[device])
        times.update(t for a, b, _ in extras[device] for t in (a, b))
        previous = peak = 0
        for t in sorted(times):
            states = local_states[device].get(t, [previous])
            augmented = max(previous, *states) + sum(v for a, b, v in extras[device] if a <= t <= b)
            peak = max(augmented, peak)
            previous = states[-1]
        peaks[device] = peak
    return peaks


def study(baseline):
    rng = Random(SEED)
    rows = []
    for case in baseline["cases"]:
        n = case["depth"]
        tasks = link_tasks(case["costs"], case["microbatches"], case["edge_delays"],
                           [("fabric", "fabric")]*(n-1))
        timeline = schedule(tasks)
        compute_trace = [(i, mb, phase, start, end)
                         for (kind, i, phase, mb), (start, end) in timeline.items()
                         if kind == "compute"]
        profiles = [StageMemory(*(MIB*value for value in (
            256, rng.randint(8, 32), rng.randint(8, 32), rng.randint(4, 16), 8, 12, 12, 24)))
                    for _ in range(n)]
        sizes = [tuple(rng.randint(4, 32)*MIB for _ in range(2)) for _ in range(n-1)]
        phase_events = memory_events(compute_trace, profiles)
        old = {key: r["peak_bytes"] for key, r in replay(phase_events)["devices"].items()}
        new = {key: r["peak_bytes"] for key, r in replay_transfer_memory(
            timeline, profiles, sizes).items()}
        assert new == oracle(timeline, profiles, sizes, phase_events)
        assert all(new[key] >= value for key, value in old.items())
        excess = max(new[key]-value for key, value in old.items())
        rows.append(dict(case=case["case"], depth=n, mb=case["microbatches"],
                         phase_peak_mib=max(old.values())/MIB,
                         staging_peak_mib=max(new.values())/MIB,
                         max_device_peak_increase_mib=excess/MIB))
    return dict(seed=SEED, cases=rows, oracle_matches=len(rows),
                above_64_mib_margin=sum(r["max_device_peak_increase_mib"] > 64 for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(json.loads(args.baseline.read_text())), indent=2))
