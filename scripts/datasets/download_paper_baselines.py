"""Cache the two papers' evaluation inputs without creating GEPA splits."""

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from legal_prompt_optimization.pipeline.prepare import bundled_opinions, download, extract_facts, opinion_text
from legal_prompt_optimization.simple_data import NPD_URL, PARCEL_URL

COT = (
    "https://raw.githubusercontent.com/YanyiPU/ECtHR-NPD/"
    "d872781c28e10ab16a0d2c377e2eae63aee22d2f/prompts/cot/"
)
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def validate_opinion(text, citation):
    if not isinstance(text, str) or len(text) < 2000 or citation not in text[:1500]:
        raise ValueError(f"Incomplete or mismatched opinion for {citation}")
    refs = set(re.findall(r"\[FN(\d+)\]", text))
    notes = set(re.findall(r"Footnote\s+(\d+)\s*:", text))
    if "Court of Appeals" not in text[:1500] or refs - notes:
        raise ValueError(f"Check court name or missing footnotes for {citation}")


def save(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def prepare(root, opinions, workers, offline):
    texts = root / "texts"
    texts.mkdir(parents=True, exist_ok=True)
    for name, url in {
        "npd.csv": NPD_URL,
        "parcel.jsonl": PARCEL_URL,
        "prompts.txt": PARCEL_URL.rsplit("/", 1)[0] + "/prompts.txt",
        "static_cot_prompt.md": COT + "static_cot_prompt.md",
        "static_cot_schema.json": COT + "static_cot_schema.json",
    }.items():
        download(url, root / name, offline)
    with (root / "npd.csv").open(encoding="utf-8-sig") as f:
        cases = [r["case_id"] for r in csv.DictReader(f) if r["split"] == "test"]
    with (root / "parcel.jsonl").open(encoding="utf-8") as f:
        citations = sorted({json.loads(line)["citation"] for line in f})
    mapping = opinions or root / "opinions.json"
    supplied = bundled_opinions()
    if opinions or mapping.exists():
        overrides = json.loads(mapping.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("Expected a JSON object mapping citations to full opinions")
        supplied.update(overrides)

    def fetch_case(case):
        if not re.fullmatch(r"001-\d+", case):
            raise ValueError(case)
        path = texts / case
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return
        url = f"https://hudoc.echr.coe.int/app/conversion/docx/?library=ECHR&id={case}&filename=CASE.docx"
        facts = extract_facts(download(url, root / "docx" / (case + ".docx"), offline))
        if not facts or not facts.strip():
            raise ValueError(f"No FACTS section for {case}")
        save(path, facts)

    def fetch_opinion(citation):
        match = re.fullmatch(r"(\d{4}) NY Slip Op (\d{5})", citation)
        if not match:
            raise ValueError(citation)
        path = texts / citation
        if citation in supplied:
            text = supplied[citation]
        elif path.exists():
            text = path.read_text(encoding="utf-8")
        else:
            year, number = match.groups()
            name = f"{year}_{number}.htm"
            url = f"https://www.nycourts.gov/reporter/3dseries/{year}/{name}"
            try:
                html = download(url, root / "parcel-html" / name, offline,
                                lambda b: opinion_text(b, citation))
                text = opinion_text(html, citation)
            except Exception as exc:
                raise RuntimeError(f"{citation} unavailable. Supply --opinions with complete court texts.") from exc
        validate_opinion(text, citation)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            save(path, text)
        return citation, text

    # Check access before downloading thousands of judgments or queuing all NY requests.
    for citation in citations:
        if citation not in supplied and not (texts / citation).exists():
            fetch_opinion(citation)
            break
    with ThreadPoolExecutor(workers) as pool:
        result = dict(pool.map(fetch_opinion, citations))
        list(pool.map(fetch_case, cases))
    save(root / "opinions.json", json.dumps(result, ensure_ascii=False))
    print(f"Ready in {root}: {len(cases)} ECtHR test cases, {len(result)} NY opinions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/qwen4b"))
    parser.add_argument("--opinions", type=Path, help="JSON mapping citations to full opinions")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--with-model", action="store_true", help="Also download Qwen3.5-4B")
    args = parser.parse_args()
    prepare(args.out, args.opinions, args.workers, args.offline)
    if args.with_model:
        from huggingface_hub import snapshot_download

        snapshot_download("Qwen/Qwen3.5-4B", revision=REVISION, local_dir=args.out / "model",
                          local_files_only=args.offline)


if __name__ == "__main__":
    main()
