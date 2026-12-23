"""Compare nested actor groups with one fixed count-neutral judge."""
import argparse
import random
import time
from pathlib import Path
from statistics import mean, median

from legal_prompt_optimization.pipeline.engine import aggregate, metric, task_for
from legal_prompt_optimization.pipeline.io import digest, public, read, write
from legal_prompt_optimization.simple_experiment import _seeds
from scripts.run_followups import Phi, Qwen, setup

SIZES = (1, 2, 4, 8)
JUDGE = ("Evaluate the proposed responses against the problem. Resolve disagreements "
         "using the evidence and return your best answer.")


def tokens(record, name):
    usage = record["usage"][name]
    continuation = record.get("answer_forcing", {}).get("usage") or {}
    return usage + continuation.get(name, 0)


def predict(backend, rows, n, prompt, columns=None):
    if columns is None:
        # Measure the latency of an isolated question, issuing its actors in parallel.
        assert len(rows) == 1
        actors = backend.generate([public(rows[0])] * n, prompt,
                                  [_seeds(rows, 42, i)[0] for i in range(n)])
        columns = [[actor] for actor in actors]
    frames = [{**row, "candidates": [col[i] for col in columns[:n]]}
              for i, row in enumerate(rows)]
    backend.expected_actors = n
    judged = backend.generate([public(r) for r in frames], JUDGE, _seeds(rows, 42, 8), judge=True)
    return frames, judged


def summarize(rows, frames, judged, task, name):
    gold = [r["answer"] for r in rows]
    preds = [r["prediction"] if r["valid"] else None for r in judged]
    groups = [r["candidates"] for r in frames]
    cost = {}
    for field in ("prompt_tokens", "completion_tokens"):
        cost[field] = mean(sum(tokens(r, field) for r in actors + [j])
                           for actors, j in zip(groups, judged, strict=True))
    return dict(aggregate=metric(task, gold, [aggregate(g, task.kind) for g in groups], name),
                judge=metric(task, gold, preds, name), tokens_per_case=cost,
                invalid_actors=sum(not r["valid"] for group in groups for r in group))


def run(args):
    model, name = args.model, args.dataset
    source = args.data or Path("runs/paper-gepa" if model.startswith("qwen") else "runs/phi-aware")
    cfg, groups, extra, sha = setup(model, name, 42, source, args.variant)
    task = task_for(groups)
    root = args.out / model / name
    out = root / "counts"
    prompt = cfg["prompts"]["response"]
    spec = dict(config=cfg, data=sha, template=digest(extra), judge=JUDGE, counts=list(SIZES), judge_draw=8)
    if (out / "plan.json").exists() and read(out / "plan.json") != spec:
        raise ValueError("Actor-count plan changed")
    write(out / "plan.json", spec)
    backend_type = Qwen if model.startswith("qwen") else Phi
    if args.latency:
        # Separate on-disk caches prevent application-level cache hits. vLLM prefix caching stays enabled.
        rng = random.Random(42)
        cases = rng.sample(groups["dev"], 16)
        for index, row in enumerate(cases):
            for n in rng.sample(SIZES, len(SIZES)):
                base = out / "timing" / str(index) / str(n)
                if (base / "time.json").exists():
                    continue
                backend = backend_type(cfg, base / str(time.time_ns()), *extra)
                start = time.perf_counter()
                predict(backend, [row], n, prompt)
                elapsed = time.perf_counter() - start
                write(base / "time.json", elapsed)
        write(out / "latency.json", {str(n): median(
            read(out / "timing" / str(i) / str(n) / "time.json") for i in range(len(cases)))
            for n in SIZES})
        return
    backend = backend_type(cfg, root / "eval-cache", *extra)
    backend.preflight(include_proposer=False)
    for split in ("dev", "test"):
        rows = groups[split]
        visible = [public(r) for r in rows]
        columns = []
        scores = {}
        for n in SIZES:
            while len(columns) < n:
                columns.append(backend.generate(visible, prompt, _seeds(rows, 42, len(columns))))
            frames, judged = predict(backend, rows, n, prompt, columns)
            scores[str(n)] = summarize(rows, frames, judged, task, cfg["task"]["metric"])
            write(out / split / f"judge-{n}.json", judged)
            write(out / split / "metrics.json", scores)
            print(split, n, scores[str(n)], flush=True)
        write(out / split / "actors.json", columns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["phi", "qwen", "qwen9"])
    parser.add_argument("dataset", choices=["parcel", "ecthr_npd"])
    parser.add_argument("--latency", action="store_true", help="Use an otherwise idle inference pair")
    parser.add_argument("--variant", default="original")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/study"))
    run(parser.parse_args())
