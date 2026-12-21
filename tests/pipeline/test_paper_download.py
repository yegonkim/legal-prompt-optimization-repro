import json
import tempfile
import unittest
from pathlib import Path

from legal_prompt_optimization.pipeline.prepare import bundled_opinions
from scripts.datasets.download_paper_baselines import prepare, validate_opinion


class PaperDownload(unittest.TestCase):
    def test_bundled_court_texts(self):
        opinions = bundled_opinions()
        self.assertEqual(len(opinions), 85)
        for citation, text in opinions.items():
            validate_opinion(text, citation)
            self.assertNotRegex(text, r"HEADNOTES?|PROCEDURAL SUMMARY|POINTS OF COUNSEL")

    def test_offline_cache_and_test_only_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            citation = "2025 NY Slip Op 03646"
            text = citation + "\nCourt of Appeals\n" + "Opinion " * 300
            mapping = root / "provided.json"
            mapping.write_text(json.dumps({citation: text}))
            (root / "parcel.jsonl").write_text(json.dumps({"citation": citation}))
            (root / "npd.csv").write_text("case_id,split\n001-1,train\n001-2,test\n")
            (root / "texts").mkdir()
            (root / "texts/001-2").write_text("Case facts")
            for name in ["prompts.txt", "static_cot_prompt.md", "static_cot_schema.json"]:
                (root / name).write_text("fixture")
            prepare(root, mapping, 1, True)
            self.assertEqual((root / "texts" / citation).read_text(), text)
            self.assertFalse((root / "texts/001-1").exists())
            prepare(root, None, 1, True)
            expected = bundled_opinions()[citation]
            self.assertEqual((root / "texts" / citation).read_text(), expected)
            self.assertEqual(json.loads((root / "opinions.json").read_text())[citation], expected)
            self.assertEqual(json.loads(mapping.read_text())[citation], text)

    def test_reject_incomplete_opinions(self):
        citation = "2025 NY Slip Op 03646"
        for text in ["Forbidden", citation + " Court of Appeals [FN1]" + "x" * 2000]:
            with self.assertRaises(ValueError):
                validate_opinion(text, citation)
