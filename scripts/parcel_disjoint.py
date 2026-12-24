"""Build fixed-size PARCEL cohorts with no shared court opinion."""
import random
from collections import Counter, defaultdict
from pathlib import Path

from legal_prompt_optimization import simple_data as sources
from legal_prompt_optimization.pipeline.io import dumps, file_hash, read, write
from legal_prompt_optimization.pipeline.prepare import bundled_opinions

SPLITS = {"fit": (5, 128), "select": (3, 64), "dev": (14, 512), "test": (14, 512)}


def partition(rows):
    rng = random.Random(42)
    by_opinion = defaultdict(list)
    texts = {}
    for row in rows:
        citation, rest = row["question"].split("Citation: ", 1)[1].split("\n\nOpinion:\n", 1)
        text = " ".join(rest.rsplit("\n\nClaim: ", 1)[0].split())
        if texts.setdefault(text, citation) != citation:
            raise ValueError("Duplicate opinion under distinct citations")
        by_opinion[citation].append(row)
    citations = sorted(by_opinion)
    if len(citations) != sum(n for n, _ in SPLITS.values()):
        raise ValueError("Expected 36 eligible opinions")
    rng.shuffle(citations)
    result, summary = [], {}
    for split, (n, size) in SPLITS.items():
        keys, citations = citations[:n], citations[n:]
        for key in keys:
            rng.shuffle(by_opinion[key])
        chosen = []
        while len(chosen) < size:
            batch = [by_opinion[k].pop() for k in keys if by_opinion[k]]
            if not batch:
                raise ValueError("Insufficient claims")
            chosen.extend(batch[:size-len(chosen)])
        rng.shuffle(chosen)
        result.extend(dict(row, split=split) for row in chosen)
        summary[split] = dict(opinions=n, claims=size, labels=dict(Counter(r["answer"] for r in chosen)))
    if len(set(r["id"] for r in result)) != len(result):
        raise ValueError("Duplicate claim ID")
    return result, summary


def main():
    source = sources._download(sources.PARCEL_URL, Path(".source-cache"), True)
    rows = sources.normalize_parcel(sources._jsonl(source), bundled_opinions())
    eligible = []
    for root in ("phi-aware", "paper-gepa"):
        meta = read(f"runs/{root}/parcel.jsonl.provenance.json")
        if meta["sources"][0]["sha256"] != file_hash(source) or meta["max_input_tokens_exclusive"] != 4096:
            raise ValueError("Source or threshold changed")
        excluded = {r["id"] for r in meta["exclusions"]}
        eligible.append({r["id"] for r in rows} - excluded)
    pool = [r for r in rows if r["id"] in eligible[0] & eligible[1]]
    records, summary = partition(pool)
    out = Path("runs/disjoint/parcel.jsonl")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text("".join(dumps(r) + "\n" for r in records))
    write(out.with_suffix(".summary.json"), dict(eligible=len(pool), splits=summary,
          seed=42, source=file_hash(source), prepared=file_hash(out)))
    print(summary)


if __name__ == "__main__":
    main()
