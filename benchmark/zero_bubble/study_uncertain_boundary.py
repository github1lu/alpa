"""Bounded same-sample hill climb for uncertainty in synthetic edge costs."""
import json
import math
from functools import lru_cache
from random import Random
from statistics import mean, stdev
from time import process_time

from compare_zb_cost_models import models
from study_boundary_penalty import REFERENCE, make_case, replay

REGIMES = ("aligned", "noisy", "uniform", "reversed", "biased")
TRAIN_SEED = 38001
HELD_SEED = 71291


def observations(case, seed, regime):
    rng = Random(seed)
    replicate_count = 6
    common = {(cut, r): rng.gauss(0, .00035) for cut in range(1, case.groups)
              for r in range(replicate_count)}
    bank = {}
    for edge, truth in case.reference.items():
        # A measurement made under a different layout/timing condition can
        # have a coherent bias that repeatability statistics won't expose.
        target = case.estimated[edge] if regime == "biased" else truth
        bank[edge] = [sum(max(0., x + common[edge[0], r] + rng.gauss(0, .0012))
                          for x in target) for r in range(replicate_count)]
    return bank


def estimate(bank, threshold):
    per_cut = {}
    for cut in sorted({edge[0] for edge in bank}):
        rows = [values for key, values in bank.items() if key[0] == cut]
        per_cut[cut] = list(map(mean, zip(*rows)))
    table = {}
    for edge, samples in bank.items():
        center = per_cut[edge[0]]
        contrasts = [x - y for x, y in zip(samples, center)]
        delta = mean(contrasts)
        uncertainty = stdev(contrasts) / math.sqrt(len(contrasts))
        remaining = math.copysign(max(0., abs(delta) - threshold * uncertainty), delta)
        table[edge] = mean(center) + remaining
    return table


def work_items(seed, cases_per_regime, heldout):
    for i, regime in enumerate(REGIMES):
        for j in range(cases_per_regime):
            identifier = f"{'held' if heldout else 'train'}-{regime}-{j}"
            depth = (4, 6, 8, 10)[j % 4] if heldout else (4, 5, 6)[j % 3]
            batches = (8, 16, 32)[j % 3]
            case_seed = seed + 97*i + j
            case = make_case(identifier, case_seed, "reversed" if regime == "biased" else regime,
                             depth, batches)
            yield identifier, case, observations(case, case_seed + 907631, regime), regime, case_seed


def study():
    train = list(work_items(TRAIN_SEED, 6, False))
    held = list(work_items(HELD_SEED, 20, True))
    by_name = {item[0]: item[1:] for item in train + held}

    @lru_cache(None)
    def placement(name, threshold):
        case, bank, regime, _ = by_name[name]
        costs = estimate(bank, threshold) if threshold is not None else {}

        def penalty(a, b):
            return case.batches * costs[a.end, a.config, b.config] / (case.depth - 1)

        _, plan = models.solve(case.candidates, case.groups, case.depth*2, case.batches,
                               REFERENCE, boundary_penalty=penalty if threshold is not None else None)
        return plan, replay(case, plan, case.reference)

    def trial(items, threshold):
        rows = []
        for name, case, _, regime, seed in items:
            point, baseline = placement(name, 0.)
            selected, measured = placement(name, threshold)
            rows.append(dict(case=name, depth=case.depth, microbatches=case.batches, regime=regime,
                             seed=seed, point_s=baseline, replay_s=measured,
                             point_plan=[s[:4] for s in point], plan=[s[:4] for s in selected],
                             gain_pct=100*(1-measured/baseline)))
        return rows

    @lru_cache(None)
    def tune(k):
        rows = trial(train, k)
        return mean(row["gain_pct"] for row in rows), rows

    proposed = [0., .5, 1., 2., 4.]
    winner = max(proposed, key=lambda k: tune(k)[0])
    for step in (.5, .25, .125):
        neighbors = [winner]
        for k in (winner-step, winner+step):
            if 0 <= k <= 4:
                neighbors.append(k)
                if k not in proposed:
                    proposed.append(k)
        winner = max(neighbors, key=lambda k: tune(k)[0])
    return dict(training_seed=TRAIN_SEED, heldout_seed=HELD_SEED, chosen=winner,
                training=[dict(k=k, mean_gain_pct=tune(k)[0], cases=tune(k)[1]) for k in proposed],
                heldout=trial(held, winner), no_edge_heldout=trial(held, None))


if __name__ == "__main__":
    started = process_time()
    result = study()
    result["cpu_seconds"] = process_time() - started
    print(json.dumps(result, indent=2))
