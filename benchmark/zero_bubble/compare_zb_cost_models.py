"""Compare analytical DP optima and replay selection on a small cached pool."""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from functools import lru_cache
import importlib.util
from itertools import product, zip_longest
import json
import math
from pathlib import Path
import sys
from time import monotonic

from evaluate import simulate_stages
from placement_pool import enumerate_pool
from profiled_hill_climb import Stage

TRANSFER_MS = (0., .25, .5, 1., 2.)
COEFFICIENTS = (0., .5, 1., 2., 4.)
K_VALUES = (1, 3, 5, 10, 20)


def load_module(name):
    path = Path(__file__).resolve().parents[2] / "alpa/pipeline_parallel" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dp = load_module("zb_stage_dp")
models = load_module("zb_cost_models")


def settings():
    for alpha, weight in product((0., 1., 2., 3.), COEFFICIENTS[1:]):
        yield models.CostModel("bubble", alpha, weight)
        yield models.CostModel("split_bubble", alpha, weight)
    yield models.CostModel("bubble", 0., 0.)
    for combined_front in (False, True):
        for weight in COEFFICIENTS[1:]:
            yield models.CostModel("critical", weight, 0., combined_front=combined_front)
            yield models.CostModel("critical", 0., weight, combined_front=combined_front)
        for beta, gamma in product((.5, 1., 2.), repeat=2):
            yield models.CostModel("critical", beta, gamma, combined_front=combined_front)
    for rho in (.5, 1., 2.):
        for alpha, weight in ((1., 1.), (2., 2.)):
            yield models.CostModel("position", alpha, weight, rho)
    for weight in COEFFICIENTS[1:]:
        yield models.CostModel("adjacent", weight)
    for weights in ((0., 1.), (1., .5), (1., 1.)):
        yield models.CostModel("adjacent", *weights)


def label(model):
    if model.family != "critical":
        return model.family
    mode = ("combined" if model.primary and model.secondary else
            "sum" if model.primary else "peak")
    return f"critical_{mode}"


def placement_key(plan):
    return tuple(Stage(*stage[:4]) for stage in plan)


def compare(snapshot, frozen=None, finalist_dir=None, include_exhaustive_winner=False):
    pool = enumerate_pool(snapshot)
    plans = pool["plans"]
    placement = snapshot["placement"]
    batches = placement["microbatches"]
    layers = placement["auto_layers"]
    devices = sum(map(math.prod, placement["stage_option"]["submesh_physical_shapes"]))
    original = next((key for key, row in plans.items()
                     if row["stage_option"] == placement["stage_option"]), None)
    if original is None:
        stage_count = len(placement["stage_option"]["forward_stage_layer_ids"])
        raise ValueError(
            f"Original Alpa selected {stage_count} stages and its placement is "
            "outside the profile-screened pool of pipeline placements. "
            f"Screen counts: {pool['counts']}")
    candidates = [dp.Candidate(*row["stage"], row["devices"], row["limit"], *row["phases"])
                  for row in snapshot["profiles"] if None not in row["phases"] and row["limit"] >= 0]
    by_stage = {Stage(*stage[:4]): stage for stage in candidates}
    dp_plans = {key: tuple(by_stage[stage] for stage in row["stages"])
                for key, row in plans.items()}
    ids = {placement_key(plan): key for key, plan in dp_plans.items()}

    @lru_cache(None)
    def replay(key, transfer_ms=0.):
        metrics, _ = simulate_stages(plans[key]["phase_seconds"], batches,
                                     transfer_ms / 1000., True, integrated=True)
        return metrics["time"]

    @lru_cache(None)
    def ranking(model):
        return sorted(plans, key=lambda key: (model.score(dp_plans[key], batches), key))

    @lru_cache(None)
    def trial(model):
        started = monotonic()
        if model.family == "bubble":
            predicted, plan = dp.solve(candidates, layers, devices, batches,
                                       model.primary, model.secondary)
        else:
            predicted, plan = models.solve(candidates, layers, devices, batches, model)
        dp_seconds = monotonic() - started
        key = ids[placement_key(plan)]
        ordered = ranking(model)
        optimum = model.score(dp_plans[ordered[0]], batches)
        if not math.isclose(predicted, optimum, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError((model, key, predicted, optimum))
        ties = [candidate for candidate in ordered if math.isclose(
            model.score(dp_plans[candidate], batches), optimum, rel_tol=1e-12, abs_tol=1e-12)]
        if key not in ties:
            raise AssertionError((model, key, ties))
        return dict(model=asdict(model), label=label(model), placement=key,
                    objective_seconds=predicted, objective_ties=ties,
                    replay_seconds=replay(key), dp_seconds=dp_seconds)

    groups = defaultdict(list)
    initial_models = (settings() if frozen is None else
                      [models.CostModel(**row["model"])
                       for row in frozen["analytical"].values()])
    for model in initial_models:
        trial(model)
        groups[label(model)].append(model)
    coarse_count = trial.cache_info().misses
    primary = ("bubble", "split_bubble", "critical_sum", "critical_peak", "critical_combined")

    def improve(members, start):
        best = min(members, key=lambda model: trial(model)["replay_seconds"])
        for step in (.5, .25):
            for _ in range(3):
                neighbors = [best]
                for field in ("primary", "secondary", "position"):
                    value = getattr(best, field)
                    if field == "position" and best.family != "position":
                        continue
                    if field == "secondary" and best.family == "adjacent" and value == 0:
                        continue
                    if start.startswith("critical_") and label(best) != "critical_combined" and value == 0:
                        continue
                    for new_value in (value - step, value + step):
                        if 0 <= new_value <= 4:
                            candidate = replace(best, **{field: new_value})
                            if label(candidate) == start:
                                neighbors.append(candidate)
                selected = min(neighbors, key=lambda model: trial(model)["replay_seconds"])
                members.extend(candidate for candidate in neighbors if candidate not in members)
                if selected == best:
                    break
                best = selected
        return best

    if frozen is None:
        promote = set()
        primary_plans = {trial(model)["placement"] for family in primary for model in groups[family]}
        best_primary = min(replay(key) for key in primary_plans)
        for family in ("position", "adjacent"):
            if any(trial(model)["placement"] not in primary_plans
                   and trial(model)["replay_seconds"] <= best_primary * 1.005 for model in groups[family]):
                promote.add(family)

        for family, members in groups.items():
            if family in (*primary, *promote):
                # Freeze the alternatives for stage zero as separate tuning tracks.
                for front in {model.combined_front for model in members}:
                    track = [model for model in members if model.combined_front == front]
                    improve(track, family)
                    members.extend(model for model in track if model not in members)
    else:
        promote = set(frozen["promoted"])
    family_winners = {family: min(members, key=lambda model: trial(model)["replay_seconds"])
                      for family, members in groups.items()}
    analytical = {family: trial(model) for family, model in family_winners.items()}
    setting_rows = [trial(model) for members in groups.values() for model in members]
    family_ids = {family: sorted({trial(model)["placement"] for model in members})
                  for family, members in groups.items()}
    generators = [family_winners[family] for family in (*primary, *sorted(promote))]
    best_model = (min(generators, key=lambda model: trial(model)["replay_seconds"])
                  if frozen is None else family_winners[frozen["best_single_generator"]])

    def top_k(models_to_use):
        # Put each DP winner first in its ranking, including in score ties.
        ordered = [[trial(model)["placement"], *ranking(model)] for model in models_to_use]
        combined = dict.fromkeys(key for row in zip_longest(*ordered) for key in row if key)
        candidates = list(dict.fromkeys([original, *combined]))
        return [dict(k=k, pool=candidates[:k],
                     winner=min(candidates[:k], key=lambda key: (replay(key), key)))
                for k in K_VALUES]

    rerank = dict(single_family=top_k([best_model]), cross_family=top_k(generators))
    replay_time = {key: replay(key) for key in plans}
    full_winner = min(plans, key=lambda key: (replay(key), key))
    full_ties = [key for key in plans if math.isclose(
        replay(key), replay(full_winner), rel_tol=1e-12, abs_tol=1e-12)]
    direct_winner = trial(best_model)["placement"]
    exhaustive_challenger = next(key for key in (original, direct_winner, full_winner)
                                 if key in full_ties)
    best_by_depth = {depth: min((key for key in plans if len(plans[key]["stages"]) == depth),
                                key=lambda key: (replay(key), key))
                     for depth, counts in pool["counts"].items() if counts["feasible"]}
    finalist_k = 3 if frozen is not None else K_VALUES[-1]
    rerank_finalists = [row["winner"] for rows in rerank.values()
                        for row in rows if row["k"] == finalist_k]
    finalists = list(dict.fromkeys([
        original, direct_winner,
        # Keep the exhaustive winner as a separate diagnostic in frozen runs.
        *([full_winner] if frozen is None else []),
        *([exhaustive_challenger] if include_exhaustive_winner else []),
        *rerank_finalists,
        *(key for depth, key in best_by_depth.items()
          if frozen is None and depth < 4 and replay(key) <= replay(full_winner) * 1.05)]))
    original_time = replay_time[original]
    original_ties = sum(math.isclose(seconds, original_time, rel_tol=1e-12,
                                     abs_tol=1e-12)
                        for seconds in replay_time.values())
    original_rank = 1 + sum(seconds < original_time and not math.isclose(
        seconds, original_time, rel_tol=1e-12, abs_tol=1e-12)
                            for seconds in replay_time.values())
    finalist_deltas = {key: replay_time[key] - original_time for key in finalists}
    sensitivity = {key: {transfer: replay(key, transfer) for transfer in TRANSFER_MS}
                   for key in dict.fromkeys([*finalists, *best_by_depth.values()])}
    if finalist_dir is not None:
        finalist_dir.mkdir(parents=True, exist_ok=False)
        for key in finalists:
            directory = finalist_dir / key
            directory.mkdir()
            selected = dict(placement, stage_option=plans[key]["stage_option"])
            path = directory / f"placement-{batches}.json"
            path.write_text(json.dumps(selected, indent=2) + "\n")
    return dict(original=original, counts=pool["counts"], microbatches=batches,
                auto_layers=layers, frozen=frozen is not None,
                cache_sha256=snapshot.get("cache_sha256"),
                coarse_trials=coarse_count, settings=setting_rows, analytical=analytical,
                unique_placements_by_family=family_ids, promoted=sorted(promote),
                replay_seconds=replay_time, rerank=rerank, full_pool_winner=full_winner,
                exhaustive_replay_challenger=exhaustive_challenger,
                original_replay_rank=original_rank, original_replay_tie_count=original_ties,
                finalist_replay_delta_seconds=finalist_deltas,
                full_pool_replay_delta_seconds=replay_time[full_winner] - original_time,
                full_pool_ties=full_ties, best_single_generator=label(best_model),
                best_by_depth=best_by_depth, finalist_k=finalist_k,
                finalists=finalists, sensitivity=sensitivity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frozen-from", type=Path,
                        help="Reuse selected objectives and reranking generators from this report")
    parser.add_argument("--finalist-dir", type=Path,
                        help="Write ready-to-replay placements under a new directory")
    parser.add_argument("--include-exhaustive-winner", action="store_true",
                        help="Export a full-pool replay winner even in frozen mode")
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text())
    frozen = json.loads(args.frozen_from.read_text()) if args.frozen_from else None
    result = compare(snapshot, frozen=frozen, finalist_dir=args.finalist_dir,
                     include_exhaustive_winner=args.include_exhaustive_winner)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
