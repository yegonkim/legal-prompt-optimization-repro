"""Analyze saved predictions, with each four-answer group kept intact."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from legal_prompt_optimization.pipeline.io import dataset, read, write


def records(folder, rows):
    """Return one (gold, actors, judge) triple per trial in input order."""
    def prediction(r, field="prediction"):
        return r[field] if r["valid"] else None

    if (folder / "per-case-readout.json").exists():
        path = folder / read(folder / "per-case-readout.json")["records_path"]
        groups = defaultdict(dict)
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r["condition"] == "ordinary":
                    continue
                key = (r["source_record_id"] or r["record_id"], r["trial"])
                slot = 4 if r["condition"] == "judge" else r["draw"] % 4
                if slot in groups[key]:
                    raise ValueError(f"Duplicate slot in {folder}")
                groups[key][slot] = prediction(r, "answer")
        for row in rows:
            for trial in range(4):
                group = groups.pop((row["record_id"], trial))
                yield row["answer"], [group[i] for i in range(4)], group[4]
        if groups:
            raise ValueError("Unexpected trial records")
    else:
        bank = read(folder / "optimized-bank.json")
        judges = read(folder / "judge-predictions.json")
        for row, item, judge in zip(rows, bank, judges, strict=True):
            if not (row["record_id"] == item["record_id"] == judge["record_id"]
                    and row["answer"] == item["answer"] and len(item["candidates"]) == 4):
                raise ValueError(f"Misaligned cohort in {folder}")
            yield row["answer"], [prediction(c) for c in item["candidates"]], prediction(judge)


def summarize(trials, numeric=False):
    n = len(trials)
    result = dict(groups=n, invalid_judges=sum(j is None for _, _, j in trials),
                  invalid_actors=sum(a.count(None) for _, a, _ in trials),
                  disagreement=sum(len(set(a) - {None}) > 1 for _, a, _ in trials))
    if numeric:
        errors = [(min(abs(v-y) for v in a if v is not None), abs(j-y))
                  for y, a, j in trials if j is not None and any(v is not None for v in a)]
        result.update(paired_n=len(errors), oracle_mae=mean(a for a, _ in errors),
                      judge_mae=mean(j for _, j in errors),
                      judge_better_than_best=sum(j < a for a, j in errors),
                      judge_worse_than_best=sum(j > a for a, j in errors))
    else:
        hits = sum(y in a for y, a, _ in trials)
        correct = sum(y == j for y, _, j in trials)
        missed = sum(y in a and j != y for y, a, j in trials)
        recovered = sum(y not in a and j == y for y, a, j in trials)
        assert hits - missed + recovered == correct
        result.update(oracle_accuracy=hits / n, judge_accuracy=correct / n,
                      missed=missed, recovered=recovered, none_correct=n-hits)
    return result


def analyze(folder, rows, numeric):
    result = summarize(list(records(folder, rows)), numeric)
    m = read(folder / "metrics.json")["judge"]
    assert result["groups"] == m["n"] and result["invalid_judges"] == m["failed"]
    if not numeric:
        assert math.isclose(result["judge_accuracy"], m["accuracy"])
    elif result["paired_n"] == m["valid"]:
        assert math.isclose(result["judge_mae"], m["mae"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phi", type=Path, default=Path("runs/phi-aware"))
    parser.add_argument("--qwen", type=Path, default=Path("runs/paper-gepa"))
    parser.add_argument("--out", type=Path, default=Path("runs/study/oracle.json"))
    args = parser.parse_args()
    scores = {}
    for model, root in (("phi", args.phi), ("qwen", args.qwen)):
        for source in sorted(root.glob("*.jsonl")):
            name = source.stem
            groups = dataset(source)
            for temp in ([0, 0.1, 0.7] if model == "qwen" else [0.7]):
                base = (root / f"temp-{temp}" if model == "qwen" and temp else root) / name
                paths = {v: base / v for v in ("generic", "aware", "all", "coordinated")}
                if model == "qwen":
                    paths = {v: base / ("joint" if v == "generic" else "joint-" + v) for v in paths}
                    paths["sequential"] = base
                for method, path in paths.items():
                    key = f"{model}/{name}/{temp}/{method}"
                    scores[key] = {s: analyze(path / s, groups[s], name == "ecthr_npd")
                                   for s in ("dev", "test")}
                    print(key, flush=True)
    write(args.out, scores)


if __name__ == "__main__":
    main()
