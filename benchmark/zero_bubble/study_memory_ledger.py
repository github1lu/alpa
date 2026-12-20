"""Compare the CPU memory ledger against independently specified storage intervals."""
import json
from random import Random

from memory_ledger import Event, replay

MiB = 1024**2
SEED = 215019


def frontier(retained):
    events = []
    for batch in range(2):
        events.extend((Event(batch, "gpu0", "allocate", f"b{batch}", size=(32-retained)*MiB),
                       Event(batch, "gpu0", "allocate", f"w{batch}", size=retained*MiB)))
    events.extend(Event(2 + batch, "gpu0", "release", f"b{batch}") for batch in range(2))
    result = replay(events)["devices"]["gpu0"]
    return dict(outstanding_microbatches=2, retained_mib=result["final_bytes"] / MiB,
                allocation_peak_mib=result["peak_bytes"] / MiB)


def interval_case(rng, case_id):
    events = []
    intervals = []
    for storage in range(rng.randint(6, 32)):
        device = f"d{rng.randrange(4)}"
        start = rng.randint(0, 25)
        last_handle_use = start + rng.randint(1, 9)
        end_pin = start + rng.randint(1, 14)
        size = rng.randrange(1, 1024)
        label = f"storage-{storage}"
        # Order allocations and retains before releases at ties in these cases.
        # The final storage death is the later of its logical release and async pin.
        k0, k1 = (start, 0, storage), (start, 1, storage)
        k2, k3 = (last_handle_use, 2, storage), (end_pin, 3, storage)
        events.extend(((k0, Event(start, device, "allocate", label, size=size)),
                       (k1, Event(start, device, "retain", label + "-pin", label)),
                       (k2, Event(last_handle_use, device, "release", label)),
                       (k3, Event(end_pin, device, "release", label + "-pin"))))
        intervals.append((device, k0, max(k2, k3), size))
    events.sort()
    expected = [sum(size for name, start, stop, size in intervals
                    if name == event.device and start <= key < stop)
                for key, event in events]
    got = replay([event for key, event in events], capture=True)
    assert got["snapshots"] == expected, (case_id, events, expected, got)
    assert all(device["final_bytes"] == 0 for device in got["devices"].values())
    return dict(case=case_id, events=len(events),
                peaks={name: peak["peak_bytes"] for name, peak in got["devices"].items()})


if __name__ == "__main__":
    narrow, broad = frontier(8), frontier(32)
    assert narrow["retained_mib"] == 16 and broad["retained_mib"] == 64
    assert narrow["allocation_peak_mib"] == broad["allocation_peak_mib"] == 64
    rng = Random(SEED)
    cases = [interval_case(rng, i) for i in range(256)]
    print(json.dumps(dict(seed=SEED, post_backward_frontiers=[narrow, broad],
                          oracle_matches=len(cases), cases=cases), indent=2))
