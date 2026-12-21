import json
import tempfile
import unittest
from pathlib import Path

from legal_prompt_optimization.pipeline.prepare import bundled_opinions
from unittest.mock import patch
from urllib.error import HTTPError

from legal_prompt_optimization.pipeline.prepare import download
from scripts.datasets.download_ecthr_npd import fetch as fetch_npd
from scripts.datasets.download_parcel import fetch as fetch_parcel, validate_opinion


class PaperDownload(unittest.TestCase):
    def test_bundled_court_texts(self):
        opinions = bundled_opinions()
        self.assertEqual(len(opinions), 85)
        for citation, text in opinions.items():
            validate_opinion(text, citation)
            self.assertNotRegex(text, r"HEADNOTES?|PROCEDURAL SUMMARY|POINTS OF COUNSEL")

    def test_all_splits_and_imported_test_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv = root / "source.csv"
            csv.write_text("case_id,split\n001-1,train\n001-2,validation\n001-3,test\n")
            old = root / "old"
            old.mkdir()
            (old / "001-3").write_text("Previously extracted test facts")
            facts = root / "npd-facts"
            facts.mkdir()
            for name in ["001-1", "001-2"]:
                (facts / name).write_text(name)
            (root / "ecthr_npd").mkdir()
            for name in ["static_cot_prompt.md", "static_cot_schema.json"]:
                (root / "ecthr_npd" / name).write_text("fixture")
            with patch("scripts.datasets.download_ecthr_npd.sources._download", return_value=csv):
                fetch_npd(root, offline=True, facts_dir=old)
                fetch_npd(root, offline=True)
            self.assertEqual((facts / "001-3").read_text(), "Previously extracted test facts")
            coverage = json.loads((root / "ecthr_npd/coverage.json").read_text())
            self.assertEqual(coverage["splits"], {"train": 1, "validation": 1, "test": 1})

    def test_parcel_uses_bundle_even_with_old_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "parcel").mkdir()
            (root / "parcel/prompts.txt").write_text("fixture")
            mapping = root / "parcel/opinions.json"
            mapping.write_text("{}")
            claims = root / "claims.jsonl"
            claims.write_text("\n".join(json.dumps({"citation": c}) for c in bundled_opinions()))
            with patch("scripts.datasets.download_parcel.sources._download", return_value=claims):
                fetch_parcel(root, offline=True)
            self.assertEqual(json.loads(mapping.read_text()), bundled_opinions())

    def test_hudoc_rate_limit_backoff(self):
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen") as get, \
                patch("time.sleep") as sleep:
            get.side_effect = HTTPError("url", 429, "slow down", {"Retry-After": "45"}, None)
            with self.assertRaises(HTTPError):
                download("https://example.org", Path(tmp) / "source")
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [45, 60])

    def test_reject_incomplete_opinions(self):
        citation = "2025 NY Slip Op 03646"
        for text in ["Forbidden", citation + " Court of Appeals [FN1]" + "x" * 2000]:
            with self.assertRaises(ValueError):
                validate_opinion(text, citation)
