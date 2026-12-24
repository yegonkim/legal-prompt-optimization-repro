"""Audit paired PARCEL outputs and publish aggregate metrics and selected prompts."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from legal_prompt_optimization.pipeline.engine import aggregate, bank_metrics, metric, task_for
from legal_prompt_optimization.pipeline.io import dataset, digest, file_hash, read
from scripts.parcel_disjoint import SPLITS
from scripts.parcel_significance import contributions, macro_f1

ROOT = Path("runs/disjoint")
ARMS = ("sequential", "generic", "aware", "coordinated", "feedback", "cold42", "cold43", "cold44")


def paired(a, b, weights):
    n = len(a)
    delta = macro_f1(a.sum(0)) - macro_f1(b.sum(0))
    ci = np.quantile(macro_f1(weights @ a) - macro_f1(weights @ b), [.025, .975])
    swaps = np.array(list(product((0, 1), repeat=n)))
    change = swaps @ (a-b)
    permuted = macro_f1(b.sum(0) + change) - macro_f1(a.sum(0) - change)
    return dict(difference=float(delta), bootstrap_95=ci.tolist(),
                exact_p=float(np.mean(abs(permuted) >= abs(delta)-1e-12)))


def citation(row):
    return row["question"].split("Citation: ", 1)[1].split("\n")[0]


def main():
    source = ROOT / "parcel.jsonl"
    groups = dataset(source)
    task = task_for(groups)
    summary = read(ROOT / "parcel.summary.json")
    assert summary["prepared"] == file_hash(source)
    seen = set()
    for split, (count, size) in SPLITS.items():
        keys = {citation(row) for row in groups[split]}
        assert not seen.intersection(keys) and len(keys) == count and len(groups[split]) == size
        seen.update(keys)
    unique, clusters = np.unique([citation(r) for r in groups["test"]], return_inverse=True)
    n = len(unique)
    weights = np.random.default_rng(42).multinomial(n, [1/n]*n, 100000)
    prompts = {}
    for model in ("phi", "qwen"):
        summary[model] = {}
        prompts[model] = {}
        baseline = {}
        matrices = {}
        for arm in ARMS:
            path = ROOT / model / "parcel" / arm
            plan, winner = read(path / "plan.json"), read(path / "winner.json")
            assert plan["source"] == summary["prepared"] and winner["plan"] == digest(plan)
            prompts[model][arm] = dict(start=plan["start"], program=winner["program"])
            search = {}
            for f in (path / "opt").glob("*/winner.json"):
                choice = read(f)
                assert choice["selected_on"] == "SELECT"
                assert choice["reflection_calls"] == plan["config"]["gepa"][f.parent.name]["max_proposals"]
                search[f.parent.name] = {k: v for k, v in choice.items() if k != "program"}
                for k, value in choice["program"].items():
                    assert winner["program"][k] == value
            assert set(search) == ({"response", "judge"} if arm == "sequential" else {"joint"})
            stats = dict(search=search, seed=plan["config"]["seed"])
            for split in ("dev", "test"):
                d = path / split
                scores = read(d / "metrics.json")
                rows = groups[split]
                ids = [r["record_id"] for r in rows]
                for key, field in (("baseline", "baseline"), ("optimized", "optimized_response")):
                    bank = read(d / (key + "-bank.json"))
                    assert [r["record_id"] for r in bank] == ids
                    assert all(r["answer"] == s["answer"] and len(s["candidates"]) == 4
                               for r, s in zip(rows, bank, strict=True))
                    assert bank_metrics(bank, task, "macro_f1") == scores[field]
                assert baseline.setdefault(split, scores["baseline"]) == scores["baseline"]
                judges = read(d / "judge-predictions.json")
                assert [r["record_id"] for r in judges] == ids
                preds = [r["prediction"] if r["valid"] else None for r in judges]
                check = metric(task, [r["answer"] for r in rows], preds, "macro_f1")
                assert all(scores["judge"][k] == v for k, v in check.items())
                if split == "test":
                    matrices[arm] = contributions(rows, clusters, preds)
                    votes = [aggregate(r["candidates"], "classification") for r in bank]
                    matrices[arm + "_vote"] = contributions(rows, clusters, votes)
                stats[split] = scores
            summary[model][arm] = stats
        summary[model]["cold42_minus"] = {key: paired(matrices["cold42"], matrices[key], weights)
                                          for key in ("generic", "coordinated", "cold42_vote")}
    out = Path("results/disjoint")
    out.mkdir(parents=True, exist_ok=True)
    for name, value in [("metrics", summary), ("prompts", prompts)]:
        (out / (name + ".json")).write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
