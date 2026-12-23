"""Verify and export selected programs and aggregate scores without raw cases."""

import csv
import json
from pathlib import Path

import numpy as np

from legal_prompt_optimization.pipeline.engine import bank_metrics, task_for
from legal_prompt_optimization.pipeline.io import dataset, digest, file_hash, read
from scripts.actor_counts import JUDGE, SIZES, summarize
from scripts.npd_full import GUIDE, VARIANTS, compare
from scripts.oracle_analysis import analyze
from scripts.parcel_significance import main as significance

OUT = Path("results/followups")
STUDY = Path("runs/study")


def save(name, value):
    (OUT / name).parent.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def full_results():
    root = Path("runs/9b")
    result = dict(variants=VARIANTS, guided_template=GUIDE, runs={})
    for name in [".", *["val-" + k for k in VARIANTS], "full-gravity", "full-guided",
                 "full-restrained", "4b-gravity", "4b-restrained"]:
        path = root / name
        scores = read(path / "metrics.json")
        plan = read(path / "plan.json")
        assert scores["plan_sha256"] == digest(plan)
        with (path / "scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        gold = [float(r["gold"]) for r in rows]
        predictions = [int(r["prediction"]) if r["prediction"] else None for r in rows]
        split = "validation" if name.startswith("val-") else "test"
        assert scores[split] == compare(gold, predictions, 3200)
        result["runs"]["full-original" if name == "." else name] = dict(metrics=scores, plan=plan)
    with Path("runs/qwen4b/npd-qwen35-4b.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    result["original_4b"] = compare([float(r["gold"]) for r in rows],
        [int(r["prediction"]) if r["status"] == "ok" else None for r in rows], 3200)
    errors = []
    for model in ["full", "4b"]:
        with (root / (model+"-restrained") / "scores.csv").open() as stream:
            errors.append({r["case_id"]: abs(float(r["gold"])-int(r["prediction"]))
                           for r in csv.DictReader(stream)})
    assert errors[0].keys() == errors[1].keys()
    diff = np.array([v-errors[1][k] for k, v in errors[0].items()])
    rng = np.random.default_rng(42)
    boot = np.concatenate([rng.choice(diff, (100, len(diff))).mean(1) for _ in range(100)])
    result["restrained_9b_minus_4b"] = dict(mae=float(diff.mean()),
        paired_bootstrap_95=np.quantile(boot, [.025, .975]).tolist())
    save("npd/metrics.json", result)


def main():
    full_results()
    significance()
    summary = dict(previous_oracle=read(STUDY / "oracle.json"),
                   parcel=read(STUDY / "parcel-stats.json"), runs={}, counts={})
    prompts = dict(count_judge=JUDGE, programs={})
    for model, name in [("phi", "parcel"), ("phi", "ecthr_npd"),
                        ("qwen", "parcel"), ("qwen9", "ecthr_npd")]:
        source = Path("runs/phi-aware" if model == "phi" else "runs/paper-gepa") / (name+".jsonl")
        groups = dataset(source)
        task = task_for(groups)
        base = STUDY / model / name
        counts = base / "counts"
        summary["counts"][model+"/"+name] = {
            split: read(counts / split / "metrics.json") for split in ["dev", "test"]}
        summary["counts"][model+"/"+name]["median_seconds"] = read(counts / "latency.json")
        for split in ["dev", "test"]:
            rows = groups[split]
            columns = read(counts / split / "actors.json")
            for n in SIZES:
                judges = read(counts / split / f"judge-{n}.json")
                frames = [{**row, "candidates": [c[i] for c in columns[:n]]}
                          for i, row in enumerate(rows)]
                for frame, judge in zip(frames, judges, strict=True):
                    assert all(x["record_id"] == frame["record_id"] for x in [judge, *frame["candidates"]])
                score = summarize(rows, frames, judges, task, read(counts / "plan.json")["config"]["task"]["metric"])
                assert score == summary["counts"][model+"/"+name][split][str(n)]
        plans = [base / k for k in ["sequential", "warm", "feedback", "large", "cold42", "cold43", "cold44"]]
        if model == "qwen9":
            plans += [base / ("temp-"+t) / k for t in ["0", "0.1", "0.7"]
                      for k in ["sequential", "generic", "aware", "all", "coordinated"]]
        for folder in plans:
            key = str(folder.relative_to(STUDY))
            plan, winner = read(folder / "plan.json"), read(folder / "winner.json")
            assert plan["source"] == file_hash(source) and digest(plan) == winner["plan"]
            cfg = plan["config"]
            prompts["programs"][key] = dict(start=plan["start"], program=winner["program"])
            scores = dict(data=plan["source"], seed=cfg["seed"], temperature=cfg["generation"]["response"]["temperature"],
                          search={})
            for path in sorted((folder / "opt").glob("*/winner.json")):
                record = read(path)
                assert record["selected_on"] == "SELECT"
                scores["search"][path.parent.name] = {k: v for k, v in record.items() if k != "program"}
            for split in ["dev", "test"]:
                path = folder / split
                metrics = read(path / "metrics.json")
                for bank, role in [("optimized", "optimized_response"), ("baseline", "baseline")]:
                    values = read(path / (bank + "-bank.json"))
                    assert [v["record_id"] for v in values] == [r["record_id"] for r in groups[split]]
                    assert metrics[role] == bank_metrics(values, task, cfg["task"]["metric"])
                metrics["oracle"] = analyze(path, groups[split], name == "ecthr_npd")
                scores[split] = metrics
            summary["runs"][key] = scores
            print(key, flush=True)
    save("metrics.json", summary)
    save("prompts.json", prompts)


if __name__ == "__main__":
    main()
