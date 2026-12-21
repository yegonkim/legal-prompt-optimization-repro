"""Cache ECtHR-NPD cases across all official splits for preparation and evaluation."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from legal_prompt_optimization import simple_data as sources
from legal_prompt_optimization.pipeline.config import DEFAULT_DOWNLOAD_WORKERS
from legal_prompt_optimization.pipeline.io import write
from legal_prompt_optimization.pipeline.prepare import download, npd_facts

COT = (
    "https://raw.githubusercontent.com/YanyiPU/ECtHR-NPD/"
    "d872781c28e10ab16a0d2c377e2eae63aee22d2f/prompts/cot/"
)


def fetch(cache, workers=DEFAULT_DOWNLOAD_WORKERS, offline=False, facts_dir=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    source = sources._download(sources.NPD_URL, cache, offline)
    with source.open(encoding="utf-8-sig") as stream:
        cases = [(r["case_id"], r["split"]) for r in csv.DictReader(stream)]
    counts = Counter(split for _, split in cases)
    if set(counts) != {"train", "validation", "test"} or len(set(k for k, _ in cases)) != len(cases):
        raise ValueError("Expected unique ECtHR case IDs and all three official splits")
    facts = cache / "npd-facts"
    facts.mkdir(parents=True, exist_ok=True)
    docs = cache / "npd-judgments"

    def one(item):
        case, _ = item
        existing = facts_dir if facts_dir and (facts_dir / case).is_file() else facts
        text, _, _ = npd_facts(case, docs, existing, offline)
        if not text or not text.strip():
            return case  # Keep the DOCX for the preparation eligibility audit.
        path = facts / case
        if existing != facts or not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
        return None

    missing = []
    with ThreadPoolExecutor(workers) as pool:
        for index, case in enumerate(pool.map(one, cases), 1):
            if case:
                missing.append(case)
            if index % 500 == 0:
                print(f"ECtHR-NPD {index}/{len(cases)}", flush=True)
    for name in ["static_cot_prompt.md", "static_cot_schema.json"]:
        download(COT + name, cache / "ecthr_npd" / name, offline)
    write(cache / "ecthr_npd" / "coverage.json", dict(splits=counts, no_facts=missing))
    print(f"ECtHR-NPD {dict(counts)}, no FACTS section {len(missing)}, metadata {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".source-cache"))
    parser.add_argument("--facts-dir", type=Path, help="Import existing FACTS named by HUDOC ID")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, default=DEFAULT_DOWNLOAD_WORKERS,
                        help="Concurrent HUDOC downloads (default %(default)s)")
    args = parser.parse_args()
    fetch(args.cache_dir, args.workers, args.offline, args.facts_dir)


if __name__ == "__main__":
    main()
