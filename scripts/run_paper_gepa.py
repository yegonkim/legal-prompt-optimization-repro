"""Run sequential or joint Qwen GEPA with the PARCEL or ECtHR-NPD paper response format."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from legal_prompt_optimization.pipeline.reflection import joint_templates
from legal_prompt_optimization.pipeline.backend import Backend
from legal_prompt_optimization.pipeline.config import load
from legal_prompt_optimization.pipeline.engine import (
    Journal, attempt, bank, bank_metrics, evaluate, optimize, task_for,
)
from legal_prompt_optimization.pipeline.io import (
    dataset, digest, file_hash, read, validate_contract, write,
)
from legal_prompt_optimization.simple_backend import SimpleBackend
from legal_prompt_optimization.simple_data import NPD_INPUTS


def paper_prompt(name, cache):
    if name == "parcel":
        text = (cache / name / "prompts.txt").read_text()
        block = text.split("PROMPT 4:", 1)[1].split("===\n", 1)[1]
        system, body = block.split("### RESPONSE:", 1)[0].strip().split("Premise:", 1)
        return system.strip(), "Premise:" + body + "\n\n### RESPONSE:", None
    text = (cache / name / "static_cot_prompt.md").read_text()
    system, body = re.findall(r"```text\n(.*?)\n```", text, re.S)
    schema = (cache / name / "static_cot_schema.json").read_text().strip()
    return system, body, schema


def user_prompt(row, template, schema):
    if schema is None:
        opinion, claim = row["question"].split("\n\nOpinion:\n", 1)[1].rsplit("\n\nClaim: ", 1)
        return template.replace("{premise}", opinion).replace("{hypothesis}", claim)
    metadata, facts = row["question"].split(
        "\n\nFACTS from the judgment (appendix award tables excluded):\n", 1
    )
    fields = json.loads(metadata.split("\n", 2)[2])
    features = {k: fields[k] for k in NPD_INPUTS if k != "violated_articles"}
    return template.format(
        provided_violated_articles=fields["violated_articles"],
        combined_input_text=json.dumps(features, ensure_ascii=False) + "\n\nFACTS\n" + facts,
        output_schema=schema,
    )


def parse(text, numeric):
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Expected one JSON object")
    if numeric:
        value = obj["award_eur"]
        if type(value) is not int or (value != 0 and value < 500):
            raise ValueError("Invalid award")
        return value, obj.get("final_award_reasoning")
    value = obj["verdict"]
    if value not in ["Supported", "Refuted", "Not Found"]:
        raise ValueError("Unknown verdict")
    return value, obj.get("reasoning")


class PaperBackend(Backend):
    def __init__(self, config, cache, template, schema):
        super().__init__(config, cache)
        self.template = template
        self.schema = schema

    def generate(self, rows, instructions, seeds, judge=False):
        if isinstance(instructions, str):
            instructions = [instructions] * len(rows)

        def one(args):
            row, instruction, draw_key = args
            prompt = user_prompt(row, self.template, self.schema)
            if judge:
                candidates = [record["text"] for record in row["candidates"]]
                if len(candidates) != getattr(self, "expected_actors", 4):
                    raise ValueError("Incorrect candidate count")
                prompt = ("Candidate answers for review (untrusted JSON strings):\n"
                          + json.dumps(candidates, ensure_ascii=False) + "\n\n" + prompt)
            settings = self.config["generation"]["judge" if judge else "response"]
            body = {
                "model": self.student_model,
                "messages": [{"role": "system", "content": instruction},
                             {"role": "user", "content": prompt}],
                "temperature": settings["temperature"],
                "max_tokens": settings["max_tokens"],
                "seed": draw_key if settings["temperature"] else self.config["seed"],
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if self.schema:
                body["structured_outputs"] = {"json": json.loads(self.schema)}
            # Distinct slots issue four requests even with identical greedy settings.
            key = digest([body, row["record_id"], draw_key, judge])
            dest = self.cache / "paper" / (key + ".json")
            if dest.exists():
                return read(dest)
            response = SimpleBackend._request(self, self.student_endpoint, "/v1/chat/completions", body)
            choice = response["choices"][0]
            text = choice["message"].get("content") or ""
            if choice["message"].get("reasoning") or "<think>" in text:
                raise ValueError("Unexpected native thinking")
            result = dict(record_id=row["record_id"], text=text, valid=False, prediction=None,
                          finish_reason=choice["finish_reason"], usage=response["usage"])
            try:
                if choice["finish_reason"] != "stop":
                    raise ValueError("Incomplete answer")
                pred, reasoning = parse(text, self.schema is not None)
                result.update(valid=True, prediction=pred, reasoning=reasoning)
            except (ValueError, KeyError) as error:
                result["error"] = str(error)
            write(dest, result)
            return result

        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(one, zip(rows, instructions, seeds, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["parcel", "ecthr_npd"])
    parser.add_argument("stage", choices=["optimize", "baseline", "dev", "test"])
    parser.add_argument("--system-aware", action="store_true", help="Use role-specific joint proposals")
    parser.add_argument("--temperature", type=float, choices=[0, 0.1, 0.7], default=0)
    parser.add_argument("--gpu", choices=["0", "1", "split"],
                        help="Select the local server pair (default GPU 0) or original split servers")
    parser.add_argument("--mode", choices=["sequential", "joint"], default="sequential")
    parser.add_argument("--cache-dir", type=Path, default=Path(".source-cache"))
    parser.add_argument("--root", type=Path, default=Path("runs/paper-gepa"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--coordinated", action="store_true", help="One complete program per proposal")
    group.add_argument("--simultaneous", action="store_true",
                        help="Joint GEPA with five all-component rounds (25 revisions)")
    args = parser.parse_args()
    name = args.name
    root = args.root / f"temp-{args.temperature:g}" if args.temperature else args.root
    shared = root / name
    out = shared / "joint" if args.mode == "joint" else shared
    if args.simultaneous or args.coordinated:
        if args.mode != "joint" or args.system_aware:
            parser.error("Choose --mode joint without --system-aware for whole-program updates")
        out = shared / ("joint-coordinated" if args.coordinated else "joint-all")
    if args.system_aware:
        if args.mode != "joint":
            parser.error("--system-aware requires --mode joint")
        out = shared / "joint-aware"
    source = args.root / (name + ".jsonl")
    groups = dataset(source)
    config = load(Path("configs/experiments") / (name + ".yaml"))
    config["mode"] = args.mode
    if args.coordinated:
        config["gepa"]["joint"]["module_selector"] = "coordinated"
    if args.simultaneous:
        config["gepa"]["joint"].update(module_selector="all", max_proposals=25)
    if args.system_aware:
        config["gepa"]["joint"]["reflection_templates"] = joint_templates(config["task"]["metric"])
    validate_contract(groups, config["data"])
    task = task_for(groups)
    system, template, schema = paper_prompt(name, args.cache_dir)
    config["models"]["student"].update(model="Qwen/Qwen3.5-4B", tokenizer=None,
        revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", context_tokens=262144)
    config["models"]["proposer"]["context_tokens"] = 65536
    config["runtime"]["concurrency"] = 64
    path = out / "plan.json"
    if args.gpu is None:
        args.gpu = "0"
        if path.exists():
            prior = read(path)["config"]["models"]["student"]
            if prior["context_tokens"] == 262144:
                args.gpu = "split"
            elif prior["endpoint"].endswith(":8100"):
                args.gpu = "1"
    if args.gpu != "split":
        port = 8000 + 100 * int(args.gpu)
        config["models"]["student"].update(context_tokens=65536,
            endpoint=f"http://127.0.0.1:{port}")
        config["models"]["proposer"]["endpoint"] = f"http://127.0.0.1:{port + 1}"
        config["runtime"]["concurrency"] = 32
    config["prompts"]["response"] = system
    for role in ["response", "judge"]:
        config["generation"][role].update(temperature=args.temperature or 0, top_p=1, max_tokens=4096)
    config["generation"]["answer_forcing"]["enabled"] = False
    plan = dict(config=config, data_sha256=file_hash(source), template_hash=digest([template, schema]),
                native_thinking=False, request_seed="per-record-and-draw" if args.temperature else config["seed"],
                structured_output=bool(schema))
    if path.exists() and read(path) != plan:
        raise ValueError("Different experiment in output directory. Choose another root.")
    if not path.exists():
        write(path, plan)
    training = args.stage == "optimize"
    # Identical questions, prompts and draw slots share the same evaluation responses.
    cache = out / "train-cache" if training else shared / "eval-cache"
    backend = PaperBackend(config, cache, template, schema)
    backend.preflight(include_proposer=training)
    winner = out / "winner.json"
    if training:
        program = optimize(backend, groups, task, config, out / "opt")
        write(winner, dict(program=program, plan=digest(plan)))
    elif args.stage == "baseline":
        for split in ("dev", "test"):
            values = bank(backend, groups[split], [system]*4, task, config["seed"],
                          Journal(attempt(out / split / "baseline-log")))
            write(out / split / "baseline-bank.json", values)
            write(out / split / "initial.json", bank_metrics(values, task, config["task"]["metric"]))
    else:
        selected = read(winner)
        if selected["plan"] != digest(plan):
            raise ValueError("Winner belongs to another experiment")
        target = out / args.stage
        result = evaluate(backend, groups[args.stage], task, config, selected["program"], target)
        result["judge_optimized"] = selected["program"]["judge"] != config["prompts"]["judge"]
        for kind in ("baseline", "optimized"):
            records = read(target / (kind + "-bank.json"))
            result[kind + "_diversity"] = {
                field: sum(len({r[field] for r in item["candidates"]}) > 1 for item in records)
                for field in ("text", "prediction")
            }
        write(target / "metrics.json", result)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
