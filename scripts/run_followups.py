"""Controlled follow-ups for PARCEL and ECtHR-NPD using the cohort protocol."""

import argparse
import fcntl
import os
import time
from pathlib import Path

from legal_prompt_optimization.pipeline.backend import Backend
from legal_prompt_optimization.pipeline.config import load
from legal_prompt_optimization.pipeline.engine import evaluate, optimize, optimize_stage, task_for
from legal_prompt_optimization.pipeline.io import dataset, digest, file_hash, read, validate_contract, write
from scripts.run_paper_gepa import PaperBackend, paper_prompt
from scripts.npd_full import GUIDE, MODEL, REVISION, VARIANTS
from legal_prompt_optimization.pipeline.reflection import joint_templates


def setup(model, name, seed, root, variant="original"):
    if (model == "qwen9" or variant != "original") and name != "ecthr_npd":
        raise ValueError("Only ECtHR uses the 9B model or award guidance")
    qwen = model.startswith("qwen")
    source = root / (name + ".jsonl")
    groups = dataset(source)
    cfg = load(Path("configs/experiments") / (name + ".yaml"))
    validate_contract(groups, cfg["data"])
    cfg["seed"] = seed
    cfg["runtime"].update(concurrency=12, max_seconds=172800)
    for offset, role in enumerate(("student", "proposer")):
        port = (8100 if qwen else int(os.getenv("PHI_PORT", "8000"))) + offset
        cfg["models"][role].update(context_tokens=65536, endpoint=f"http://127.0.0.1:{port}")
    cfg["generation"]["proposer"]["seed_offset"] = seed * 10000
    cfg["gepa"]["joint"].update(module_selector="all", max_proposals=25, seed=seed)
    if qwen:
        system, template, schema = paper_prompt(name, Path(".source-cache"))
        if variant == "guided":
            template = GUIDE
        cfg["prompts"]["response"] = system + VARIANTS[variant]
        cfg["models"]["student"].update(model="Qwen/Qwen3.5-4B", tokenizer=None,
            revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
        for role in ("response", "judge"):
            cfg["generation"][role].update(temperature=0.7, top_p=1, max_tokens=4096)
        cfg["generation"]["answer_forcing"]["enabled"] = False
        if model == "qwen9":
            cfg["runtime"]["concurrency"] = 48
            cfg["models"]["student"].update(model=MODEL, revision=REVISION,
                endpoint="http://127.0.0.1:8190", context_tokens=131072)
        extra = (template, schema)
    else:
        extra = ()
    return cfg, groups, extra, file_hash(source)


class RetryProposal:
    def reflect(self, prompt, *, call_number=None):
        for retry in range(3):
            try:
                return super().reflect(prompt, call_number=call_number if retry == 0 else (call_number or 0) + retry * 1000)
            except ValueError as exc:
                if str(exc) != "Incomplete or empty proposer output" or retry == 2:
                    raise
                print("Retrying truncated proposal", call_number, retry + 1, flush=True)


class Phi(RetryProposal, Backend):
    pass


class Qwen(RetryProposal, PaperBackend):
    pass


def run(args):
    model, name, arm = args.model, args.dataset, args.arm
    root = args.out / model / name
    if args.historical is not None:
        root = root / f"temp-{args.historical:g}"
    out = root / arm
    seed = int(arm[-2:]) if arm.startswith("cold") else 42
    source = args.data or Path("runs/paper-gepa" if model.startswith("qwen") else "runs/phi-aware")
    cfg, groups, extra, sha = setup(model, name, seed, source, args.variant)
    task = task_for(groups)
    cfg["mode"] = "sequential" if arm == "sequential" else "joint"
    joint = cfg["gepa"]["joint"]
    if args.historical is not None:
        if model != "qwen9" or arm not in ("sequential", "generic", "aware", "all", "coordinated"):
            raise ValueError("Use a historical 9B experiment")
        cfg["generation"]["proposer"]["seed_offset"] = None
        for role in ("response", "judge"):
            cfg["generation"][role]["temperature"] = args.historical
        if arm != "all":
            joint.update(module_selector="coordinated" if arm == "coordinated" else "round_robin",
                         max_proposals=24)
        if arm == "aware":
            joint["reflection_templates"] = joint_templates(cfg["task"]["metric"])
    elif name == "parcel" and arm in ("generic", "aware", "coordinated"):
        joint.update(module_selector="coordinated" if arm == "coordinated" else "round_robin",
                     max_proposals=24)
        if arm == "aware":
            joint["reflection_templates"] = joint_templates(cfg["task"]["metric"])
    elif arm in ("generic", "aware", "all", "coordinated"):
        raise ValueError("Specify --historical TEMPERATURE")
    if arm == "large":
        joint["max_proposals"] = 65
    if arm == "feedback":
        joint["actor_feedback"] = True
    if arm == "sequential" and args.historical is None:
        cfg["gepa"]["response"]["max_solver_calls"] = 2500
    initial = cfg["prompts"]
    if arm == "warm":
        initial = read(root / "sequential/winner.json")["program"]
    start = {**{f"actor{i}": initial["response"] for i in range(4)}, "judge": initial["judge"]}
    plan = dict(config=cfg, source=sha, templates=digest(extra), arm=arm, start=start)
    path = out / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError(f"Run plan changed at {path}")
    write(path, plan)
    backend_type = Qwen if model.startswith("qwen") else Phi
    winner = out / "winner.json"
    if not winner.exists():
        backend = backend_type(cfg, root / "train-cache" / str(seed), *extra)
        backend.preflight(include_proposer=True)
        start_time = time.monotonic()
        if arm == "sequential":
            program = optimize(backend, groups, task, cfg, out / "opt")
        else:
            program = optimize_stage(backend, groups["fit"], groups["select"], task,
                                     start, cfg, "joint", out / "opt/joint")
        write(winner, dict(program=program, plan=digest(plan), elapsed=time.monotonic()-start_time))
    selected = read(winner)
    if selected["plan"] != digest(plan):
        raise ValueError("Winner and run plan differ")
    if args.train_only:
        return
    # Optimization changes across seeds. Hold inference draws fixed at evaluation.
    cfg["seed"] = 42
    backend = backend_type(cfg, root / "eval-cache", *extra)
    backend.preflight(include_proposer=False)
    for split in ("dev", "test"):
        dest = out / split
        if (dest / "metrics.json").exists():
            continue
        result = evaluate(backend, groups[split], task, cfg, selected["program"], dest)
        result["judge_optimized"] = selected["program"]["judge"] != cfg["prompts"]["judge"]
        write(dest / "metrics.json", result)
        print(split, result["judge"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["phi", "qwen", "qwen9"])
    parser.add_argument("dataset", choices=["parcel", "ecthr_npd"])
    parser.add_argument("arm", choices=["sequential", "warm", "large", "cold42", "cold43", "cold44", "feedback", "generic", "aware", "all", "coordinated"])
    parser.add_argument("--historical", type=float, choices=[0, 0.1, 0.7])
    parser.add_argument("--variant", default="original")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/study"))
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lock = f".{args.model}-{args.dataset}-{args.historical}-{args.arm}.lock"
    with (args.out / lock).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        run(args)
