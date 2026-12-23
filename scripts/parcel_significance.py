"""Paired comparison of fixed Phi programs, clustering PARCEL claims by citation."""

from pathlib import Path

import numpy as np

from legal_prompt_optimization.pipeline.engine import aggregate
from legal_prompt_optimization.pipeline.io import dataset, read, write


def contributions(rows, clusters, values):
    labels = ["Supported", "Refuted", "Not Found"]
    matrix = np.zeros((max(clusters) + 1, 9))
    for k, row, prediction in zip(clusters, rows, values, strict=True):
        gold = labels.index(row["answer"])
        matrix[k, 3 + gold] += 1
        if prediction in labels:
            matrix[k, 6 + labels.index(prediction)] += 1
            if row["answer"] == prediction:
                matrix[k, gold] += 1
    return matrix


def macro_f1(x):
    return (2*x[..., :3] / (x[..., 3:6] + x[..., 6:])).mean(-1)


def compare(a, b, weights, swaps):
    delta = macro_f1(a.sum(0)) - macro_f1(b.sum(0))
    ci = np.quantile(macro_f1(weights @ a) - macro_f1(weights @ b), [.025, .975])
    x = swaps @ (a-b)
    perm = macro_f1(b.sum(0) + x) - macro_f1(a.sum(0) - x)
    return dict(difference=float(delta), bootstrap_95=ci.tolist(),
                p=float((1 + (abs(perm) >= abs(delta)-1e-12).sum()) / (len(swaps)+1)))


def main():
    root = Path("runs/phi-aware")
    rows = dataset(root / "parcel.jsonl")["test"]
    citations = [r["question"].split("Citation: ")[1].split("\n")[0] for r in rows]
    unique, clusters = np.unique(citations, return_inverse=True)
    matrices = {}
    for folder in [root / "parcel", Path("runs/study/phi/parcel")]:
        for path in sorted(folder.glob("*/test/judge-predictions.json")):
            d = path.parent
            stats = read(d / "metrics.json")
            bank = read(d / "optimized-bank.json")
            judges = read(path)
            assert all(r["record_id"] == b["record_id"] == j["record_id"]
                       for r, b, j in zip(rows, bank, judges, strict=True))
            key = d.parent.name
            matrices[key] = contributions(rows, clusters, [
                v["prediction"] if v["valid"] else None for v in judges])
            matrices[key + "-vote"] = contributions(rows, clusters, [
                aggregate(v["candidates"], "classification") for v in bank])
            for suffix, score in [("", stats["judge"]), ("-vote", stats["optimized_response"]["vote4"])]:
                assert np.isclose(macro_f1(matrices[key+suffix].sum(0)), score["macro_f1"])
    rng = np.random.default_rng(42)
    n = 100000
    weights = rng.multinomial(len(unique), [1/len(unique)]*len(unique), n)
    swaps = rng.integers(2, size=(n, len(unique)))
    write("runs/study/parcel-stats.json", dict(
        n=len(rows), opinions=len(unique), samples=n, seed=42,
        all_minus={key: compare(matrices["all"], value, weights, swaps)
                   for key, value in matrices.items() if key != "all"}))


if __name__ == "__main__":
    main()
