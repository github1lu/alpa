"""Optional send and receive staging memory on an explicit link timeline."""
from memory_ledger import Event, replay
from replay_memory import memory_events


def transfer_intervals(timeline, transfer_bytes):
    """Return (device, identity, ready, retired, bytes, category) intervals.

    Sender staging reserves bytes when its producer completes, including
    any wait for a link. Receiver staging reserves at transfer start and
    survives until the consumer finishes. Both are additional copies.
    """
    for (kind, index, phase, batch), (start, end) in timeline.items():
        if kind != "link":
            continue
        forward = phase == 0
        source, destination = (index, index+1) if forward else (index+1, index)
        producer = "F" if forward else "B"
        consumer = "F" if forward else ("B" if destination else "BW")
        size = transfer_bytes[index][phase]
        produced = timeline["compute", source, producer, batch][1]
        consumed = timeline["compute", destination, consumer, batch][1]
        tag = f"{index}:{phase}:{batch}"
        yield str(source), f"send:{tag}", produced, end, size, "send"
        yield str(destination), f"recv:{tag}", start, consumed, size, "recv"


def replay_transfer_memory(timeline, profiles, transfer_bytes):
    trace = [(i, batch, phase, start, end)
             for (kind, i, phase, batch), (start, end) in timeline.items() if kind == "compute"]
    base = memory_events(trace, profiles)
    # Stage-local ordering is preserved. Extra staging allocations happen
    # before stage-local events at a tied timestamp and retirements happen
    # after them, deliberately retaining possible overlap at boundaries.
    events = [(event.time, 1, i, event) for i, event in enumerate(base)]
    for i, (device, name, start, stop, size, category) in enumerate(
            transfer_intervals(timeline, transfer_bytes)):
        events.extend(((start, 0, i, Event(start, device, "allocate", name, size=size,
                                          category=category)),
                       (stop, 2, i, Event(stop, device, "release", name))))
    return replay(event for _, _, _, event in sorted(events))["devices"]
