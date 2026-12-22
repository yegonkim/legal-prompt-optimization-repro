"""Compare generic and system-aware joint GEPA on a prepared Phi dataset."""
import argparse
from pathlib import Path

import yaml

from legal_prompt_optimization.pipeline.backend import Backend
from legal_prompt_optimization.pipeline.cli import main as pipeline
from legal_prompt_optimization.pipeline.config import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--gpu", type=int, choices=[0, 1], default=0)
    parser.add_argument("--root", type=Path, default=Path("runs/phi-joint"))
    parser.add_argument("--resume", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--coordinated", action="store_true", help="One complete program per proposal")
    group.add_argument("--simultaneous", action="store_true",
                        help="Joint GEPA with five all-component rounds (25 revisions)")
    args = parser.parse_args()
    name = args.dataset
    if name not in {p.stem for p in Path("configs/experiments").glob("*.yaml")} - {"suite"}:
        parser.error("Expected a dataset from configs/experiments")
    cfg = load(Path("configs/experiments") / (name + ".yaml"))
    cfg["mode"] = "joint"
    for offset, role in enumerate(["student", "proposer"]):
        model = cfg["models"][role]
        model["endpoint"] = f"http://127.0.0.1:{8000 + 100 * args.gpu + offset}"
        model["context_tokens"] = 65536
    cfg["runtime"].update(concurrency=16, max_seconds=172800)
    base = args.root / name
    base.mkdir(parents=True, exist_ok=True)
    variants = ["generic", "aware"]
    if args.simultaneous:
        cfg["gepa"]["joint"].update(module_selector="all", max_proposals=25)
        variants = ["all"]
    if args.coordinated:
        cfg["gepa"]["joint"]["module_selector"] = "coordinated"
        variants = ["coordinated"]
    path = base / (f"joint-{variants[0]}.yaml" if len(variants) == 1 else "joint.yaml")
    if path.exists() and yaml.safe_load(path.read_text()) != cfg:
        raise ValueError("Different run configuration. Use a new root.")
    path.write_text(yaml.safe_dump(cfg))
    common = ["--config", str(path), "--data", str(args.root / (name + ".jsonl"))]

    for stage in ["optimize", "dev", "test"]:
        # Only identical requests within the same stage can reuse inference.
        def backend(config, cache, stage=stage):
            return Backend(config, base / "cache" / stage)

        for variant in variants:
            dest = base / variant / stage
            flags = ["--resume"] if args.resume and dest.exists() else []
            if stage == "optimize":
                flags += ["--system-aware"] if variant == "aware" else []
                op = "optimize"
            else:
                op = "evaluate"
                flags += ["--split", stage, "--winner", str(base / variant / "optimize/winner.json")]
            pipeline([op, *common, "--out", str(dest), *flags], backend_factory=backend)


if __name__ == "__main__":
    main()
