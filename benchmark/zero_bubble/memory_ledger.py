"""Replay dependency-ordered storage events with physical rather than logical bytes."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Event:
    time: float
    device: str
    action: str
    handle: str
    source: str = ""
    size: int = 0
    category: str = ""


class DeviceMemory:
    def __init__(self):
        self.handles = {}
        self.live = {}
        self.current = 0
        self.peak = 0
        self.categories = {}
        self.peak_event = None
        self.peak_categories = {}

    def apply(self, event, sequence):
        if event.action == "release":
            allocation = self.handles.pop(event.handle)
            size, category, references = self.live[allocation]
            if references == 1:
                del self.live[allocation]
                self.current -= size
                self.categories[category] -= size
            else:
                self.live[allocation] = size, category, references - 1
            return

        if event.handle in self.handles:
            raise ValueError(f"Handle already live: {event.handle}")
        if event.action == "retain":
            # Donation aliases and in-flight readers are both references to the
            # same device-local storage. Retaining a released handle is invalid.
            allocation = self.handles[event.source]
            size, category, references = self.live[allocation]
            self.live[allocation] = size, category, references + 1
        elif event.action == "allocate":
            if not isinstance(event.size, int) or event.size < 0:
                raise ValueError("Expected nonnegative integer allocation bytes")
            # An allocation instance has fresh identity even if its public
            # handle string was reused while old storage remains pinned.
            allocation = sequence
            category = event.category or "unclassified"
            self.live[allocation] = event.size, category, 1
            self.current += event.size
            self.categories[category] = self.categories.get(category, 0) + event.size
        else:
            raise ValueError(f"Unknown memory action: {event.action}")
        self.handles[event.handle] = allocation
        if self.current > self.peak:
            self.peak = self.current
            self.peak_event = sequence
            self.peak_categories = {key: value for key, value in self.categories.items() if value}


def replay(events, *, capture=False):
    """Consume an event stream in caller-provided happens-before order.

    A retain makes an additional handle, for example a donated output or
    transfer pin. Release it only after that handle's final use completes.
    Equal timestamps retain the caller's order. The ledger neither infers
    dependency safety nor changes the order to minimize the watermark.
    """
    devices = {}
    snapshots = []
    previous = 0.
    for i, event in enumerate(events):
        if not math.isfinite(event.time) or event.time < previous:
            raise ValueError("Memory events require finite nondecreasing times")
        previous = event.time
        if event.device not in devices:
            devices[event.device] = DeviceMemory()
        device = devices[event.device]
        try:
            device.apply(event, i)
        except KeyError as missing:
            raise ValueError(f"Unknown handle on {event.device}: {missing.args[0]}") from missing
        if capture:
            snapshots.append(device.current)
    return {
        "devices": {name: dict(peak_bytes=d.peak, final_bytes=d.current,
                               peak_event=d.peak_event, peak_categories=d.peak_categories)
                    for name, d in devices.items()},
        "snapshots": snapshots,
    }
