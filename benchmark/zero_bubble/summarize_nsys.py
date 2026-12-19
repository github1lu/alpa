"""Summarize kernel execution inside the three post-warmup NVTX ranges per case."""
import argparse
import collections
import json
import sqlite3
import statistics
from pathlib import Path


def occupied_ns(intervals):
    total = end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(db):
    windows = db.execute("""
        SELECT coalesce(e.text,s.value), e.start, e.end FROM NVTX_EVENTS e
        LEFT JOIN StringIds s ON e.textId=s.id
        WHERE coalesce(e.text,s.value) LIKE 'alpa-step:%' AND e.end>e.start
        ORDER BY e.start
    """)
    result = collections.defaultdict(list)
    for label, start, end in windows:
        _, schedule, batches, step = label.split(':')
        rows = db.execute("""
            SELECT k.globalPid,k.deviceId,k.start,k.end,s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
            WHERE k.start>=? AND k.start<?
        """, (start, end)).fetchall()
        # Ray workers have process-local CUDA ordinals. Map to physical UUIDs.
        devices = {(pid, ordinal): uuid for pid, ordinal, uuid in db.execute(
            "SELECT pid,cudaId,uuid FROM TARGET_INFO_CUDA_DEVICE")}
        intervals = collections.defaultdict(list)
        nccl_count = nccl_time = 0
        for global_pid, ordinal, begin, stop, name in rows:
            pid = (global_pid >> 24) & 0xffffff
            gpu = devices.get((pid, ordinal))
            if gpu is None:
                raise ValueError(f"{label}: missing physical GPU mapping for {pid}/{ordinal}")
            intervals[gpu].append((begin, min(stop, end)))
            if "nccl" in name.lower():
                nccl_count += 1
                nccl_time += stop - begin
        if len(intervals) != 4:
            raise ValueError(f"{label}: incomplete trace, observed {len(intervals)} GPUs")
        result[f"{schedule}-{batches}"].append(dict(
            step=int(step), gpu_kernels=len(rows), nccl_kernels=nccl_count,
            nccl_kernel_ms=nccl_time/1e6,
            summed_kernel_ms=sum(r[3]-r[2] for r in rows)/1e6,
            mean_gpu_kernel_busy_pct=25*sum(map(occupied_ns, intervals.values()))/(end-start)))
    expected = {f"{schedule}-{count}" for schedule in ("1f1b", "zero_bubble")
                for count in (4, 8, 16)}
    if set(result) != expected or any([r["step"] for r in steps] != [0, 1, 2]
                                      for steps in result.values()):
        raise ValueError("Expected three measured steps for each of six cases")
    return {name: dict(steps=steps, median={k: statistics.median(row[k] for row in steps)
                                           for k in steps[0] if k != "step"})
            for name, steps in result.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(summarize(db), indent=2))
