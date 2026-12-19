"""Run a paired Alpa GPT training benchmark in isolated driver processes."""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import statistics
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]


def summarize(name, actual, samples, memory, batch):
    if actual != name:
        raise ValueError(f"Requested {name}, executable reported {actual}")
    times = [float(t) for t in samples]
    if not times or any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("Invalid Alpa timing samples")
    median = statistics.median(times)
    return dict(status="ok", schedule=actual, step_seconds=times,
                median_seconds=median, samples_per_second=batch / median,
                peak_bytes=int(memory))


def measure(args, name):
    sys.path[:0] = [str(ROOT), str(ROOT / "benchmark/alpa")]
    import alpa
    from alpa.pipeline_parallel.schedules import pipeline_schedule
    if name not in pipeline_schedule:
        return dict(status="unsupported", registered=sorted(pipeline_schedule))

    from benchmark_one_case_gpt_bert import benchmark_gpt_bert_3d_internal
    from benchmark_parallel_utils import BenchmarkCase, UniformParallelArgs
    from suite_manual_gpt import gpt_specs

    stages = args.hosts * args.gpus_per_host
    config = gpt_specs[args.model]
    if config.num_layers % stages:
        raise ValueError("GPT layer count must be divisible by pipeline stages")
    batch = args.microbatches * args.microbatch_size
    case = BenchmarkCase(batch, config, args.microbatches, "uniform",
                         UniformParallelArgs(True, args.remat, 1, 1, stages, True))
    alpa.global_config.pipeline_sync_for_timer = True
    alpa.global_config.use_dummy_value_for_benchmarking = True
    alpa.init(cluster="ray")
    try:
        _, memory, times, _, metadata = benchmark_gpt_bert_3d_internal(
            "gpt", case, args.iterations, args.hosts, args.gpus_per_host,
            pipeline_schedule=name)
        return summarize(name, metadata["pipeline_schedule"], times, memory, batch)
    finally:
        alpa.shutdown()


def worker(args, name, pipe):
    try:
        result = measure(args, name)
    except Exception as exc:
        traceback.print_exc()
        result = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
    pipe.send(result)
    pipe.close()


def run(args, name):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(args, name, writer))
    process.start()
    writer.close()
    with reader:
        if not reader.poll(args.timeout):
            process.kill()
            process.join()
            return dict(status="timeout")
        try:
            result = reader.recv()
        except EOFError:
            result = None
    process.join(10)
    if process.is_alive():
        process.kill()
        process.join()
    if process.exitcode or result is None:
        return dict(status="failed", error=f"Driver exit {process.exitcode}")
    return result


def compare(base, candidate):
    if base["status"] != "ok" or candidate["status"] != "ok":
        return None
    ratio = candidate["median_seconds"] / base["median_seconds"]
    return dict(speedup=1 / ratio, latency_change_percent=100 * (ratio - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", default="zero_bubble")
    parser.add_argument("--model", choices=["125M", "350M", "760M"], default="125M")
    parser.add_argument("--hosts", type=int, default=1)
    parser.add_argument("--gpus-per-host", type=int, default=4)
    parser.add_argument("--microbatches", type=int, default=16)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--remat", action="store_true")
    parser.add_argument("--output", default="runtime.json")
    args = parser.parse_args()
    if min(args.hosts, args.gpus_per_host, args.microbatches,
           args.microbatch_size, args.timeout) < 1 or args.iterations < 5:
        parser.error("Sizes and timeout must be positive, iterations at least 5")
    if args.candidate in ("1f1b", "inference"):
        parser.error("Choose a different training schedule")
    report = dict(config=vars(args))
    for key, name in [("baseline", "1f1b"), ("candidate", args.candidate)]:
        report[key] = run(args, name)
        print(name, report[key], flush=True)
    report["comparison"] = compare(report["baseline"], report["candidate"])
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    if report["comparison"] is None:
        sys.exit(f"No valid comparison. See {args.output}")
    print(report["comparison"])


if __name__ == "__main__":
    main()
