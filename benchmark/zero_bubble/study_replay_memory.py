"""Check split-task memory peaks against direct interval arithmetic."""
import json
from random import Random

from evaluate import simulate_stages
from replay_memory import StageMemory, replay_memory

SEED = 622871


def oracle(trace, models, count_proxy):
    """Derive liveness intervals offline from the entire task trace."""
    starts, ends, scratches = {}, {}, []
    epoch = max(t[-1] for t in trace)
    for i, (device, batch, phase, start, end) in enumerate(trace):
        starts[device, batch, phase] = start, i, 0
        ends[device, batch, phase] = end, i, 1
        profile = models[device]
        scratch = {"F": profile.scratch_f, "B": profile.scratch_b, "W": profile.scratch_w,
                   "BW": max(profile.scratch_b, profile.scratch_w)}[phase]
        scratches.append((device, (start, i, 0), (end, i, 1), scratch))
    intervals = scratches
    for (d, mb, phase), start in starts.items():
        if phase != "F":
            continue
        p = models[d]
        last = "BW" if (d, mb, "BW") in ends else "W"
        split = last == "W" and not count_proxy
        end = ends[d, mb, last]
        intervals.extend(((d, start, end if not split else ends[d, mb, "B"], p.b_only),
                          (d, start, end, p.w_live)))
        if split:
            intervals.append((d, starts[d, mb, "B"], end, p.bridge))
    for d, p in enumerate(models):
        intervals.append((d, (epoch, len(trace), 0), (epoch, len(trace), 1), p.update))
    result = []
    for d, p in enumerate(models):
        local = [(a, b, n) for dev, a, b, n in intervals if dev == d]
        max_extra = max(sum(n for a, b, n in local if a <= t < b) for t, _, _ in local)
        result.append(p.persistent + max_extra)
    return result


def run():
    rng = Random(SEED)
    rows = []
    for n in (2, 3, 4, 8):
        for case in range(32):
            m = rng.choice((4, 8, 16))
            costs = [tuple(rng.randint(1, 5) / 1000 for _ in range(3)) for _ in range(n)]
            f, b, w = costs[0]
            costs[0] = f, 0., w + b
            metric, trace = simulate_stages(costs, m, .0005, True, integrated=True)
            bridge_ceiling = 8 if case % 2 else 60
            manifests = [StageMemory(512, rng.randint(4, 64), rng.randint(2, 38),
                                     rng.randint(1, bridge_ceiling), rng.randint(2, 16),
                                     rng.randint(2, 16), rng.randint(2, 16), rng.randint(1, 64))
                         for _ in range(n)]
            estimates = []
            for count_proxy in (True, False):
                actual = [v["peak_bytes"] for v in
                          replay_memory(trace, manifests, count_proxy=count_proxy).values()]
                # Replay always sees devices starting in ascending stage order.
                expected = oracle(trace, manifests, count_proxy)
                assert actual == expected, (actual, expected, n, case)
                estimates.append(max(actual))
            rows.append(dict(depth=n, case=case, microbatches=m, replay_seconds=metric["time"],
                             peak_live_batches=metric["peak_live_batches"], bridge_limit=bridge_ceiling,
                             count_proxy_peak=estimates[0], phase_peak=estimates[1]))
    return dict(seed=SEED, cases=rows, oracle_checks=len(rows)*2,
                phase_higher=sum(r["phase_peak"] > r["count_proxy_peak"] for r in rows),
                phase_lower=sum(r["phase_peak"] < r["count_proxy_peak"] for r in rows))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
