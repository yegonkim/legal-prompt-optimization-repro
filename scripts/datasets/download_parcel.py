"""Cache all PARCEL claims, the author prompts and bundled opinions."""

import argparse
import json
import re
from pathlib import Path

from legal_prompt_optimization import simple_data as sources
from legal_prompt_optimization.pipeline.io import write
from legal_prompt_optimization.pipeline.prepare import bundled_opinions, download


def validate_opinion(text, citation):
    if not isinstance(text, str) or len(text) < 2000 or citation not in text[:1500]:
        raise ValueError(f"Incomplete or mismatched opinion for {citation}")
    refs = set(re.findall(r"\[FN(\d+)\]", text))
    notes = set(re.findall(r"Footnote\s+(\d+)\s*:", text))
    if "Court of Appeals" not in text[:1500] or refs - notes:
        raise ValueError(f"Check court name or missing footnotes for {citation}")


def fetch(cache, offline=False):
    source = sources._download(sources.PARCEL_URL, cache, offline)
    with source.open(encoding="utf-8") as stream:
        claims = [json.loads(line) for line in stream if line.strip()]
    citations = {r["citation"] for r in claims}
    opinions = bundled_opinions()
    if not claims or citations != set(opinions):
        raise ValueError("The pinned claims and bundled PARCEL citations differ")
    for citation, text in opinions.items():
        validate_opinion(text, citation)
    root = cache / "parcel"
    url = sources.PARCEL_URL.rsplit("/", 1)[0] + "/prompts.txt"
    download(url, root / "prompts.txt", offline)
    write(root / "opinions.json", opinions)
    print(f"PARCEL {len(claims)} claims, {len(opinions)} opinions, claims {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".source-cache"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    fetch(args.cache_dir, args.offline)


if __name__ == "__main__":
    main()
