"""Convert a linear split-task trace and synthetic manifest into memory events."""
from dataclasses import dataclass

from memory_ledger import Event, replay


@dataclass(frozen=True)
class StageMemory:
    persistent: int
    b_only: int
    w_live: int
    bridge: int
    scratch_f: int
    scratch_b: int
    scratch_w: int
    update: int


def memory_events(trace, stages, *, count_proxy=False):
    """Model one mesh/device per stage; timings remain those of the input trace.

    The apply temporary runs after the simulated pipeline drain. No optimizer
    duration, link allocations, or sharding aliases are inferred here.
    """
    events = []
    for stage, model in enumerate(stages):
        events.append((0., -1, stage, Event(0., str(stage), "allocate", "persistent",
                                          size=model.persistent, category="persistent")))

    def emit(time, seq, stage, action, name, size=0, category=""):
        events.append((time, seq, len(events), Event(time, str(stage), action, name,
                                                    size=size, category=category)))

    for seq, (stage, batch, phase, start, end) in enumerate(trace):
        model = stages[stage]
        key = str(batch)
        retire = []
        # Reserve a B-produced bridge before B retires its input.
        # This conservative convention includes possible coexistence at B.
        if phase == "F":
            emit(start, seq, stage, "allocate", key + "-b", model.b_only, "B-only")
            emit(start, seq, stage, "allocate", key + "-w", model.w_live, "W-live")
        elif phase == "B":
            if not count_proxy:
                emit(start, seq, stage, "allocate", key + "-bridge", model.bridge, "B-to-W")
                retire.append(key + "-b")
        elif phase == "W":
            if count_proxy:
                retire.append(key + "-b")
            else:
                retire.append(key + "-bridge")
            retire.append(key + "-w")
        elif phase == "BW":
            retire.append(key + "-b")
            retire.append(key + "-w")
        else:
            raise ValueError(f"Unknown phase {phase}")
        scratch = {"F": model.scratch_f, "B": model.scratch_b, "W": model.scratch_w,
                   "BW": max(model.scratch_b, model.scratch_w)}[phase]
        name = key + "-" + phase + "-scratch"
        # Scratch is ephemeral for each task, including zero-duration tasks.
        emit(start, seq, stage, "allocate", name, scratch, "scratch")
        # At a tied start/end timestamp this task acquires its working set
        # before its retirements. The next task can reuse the retired bytes.
        for handle in (*retire, name):
            emit(end, seq, stage, "release", handle)

    drain = max((end for _, _, _, _, end in trace), default=0.)
    for stage, model in enumerate(stages):
        emit(drain, len(trace), stage, "allocate", "apply", model.update, "apply")
        emit(drain, len(trace), stage, "release", "apply")
    return [event for _, _, _, event in sorted(events)]


def replay_memory(trace, stages, *, count_proxy=False):
    return replay(memory_events(trace, stages, count_proxy=count_proxy))["devices"]
