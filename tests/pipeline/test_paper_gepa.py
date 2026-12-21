import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from legal_prompt_optimization.pipeline.config import load
from scripts.run_paper_gepa import PaperBackend, parse, user_prompt


class PaperGEPA(unittest.TestCase):
    def test_paper_user_template_excludes_citation_and_gold(self):
        row = dict(question="Intro\n\nCitation: irrelevant\n\nOpinion:\nFacts\n\nClaim: Test", answer="Supported")
        self.assertEqual(user_prompt(row, "{premise} / {hypothesis}", None), "Facts / Test")

    def test_strict_json(self):
        with self.assertRaises(ValueError):
            parse('{"verdict":"Supported","reasoning":"bad\nnewline"}', False)
        self.assertEqual(parse('{"award_eur":0}', True)[0], 0)
        with self.assertRaises(ValueError):
            parse('{"award_eur":-1}', True)

    def test_distinct_draws_and_judge(self):
        config = load(Path("configs/experiments/parcel.yaml"))
        config["models"]["student"]["tokenizer"] = None
        for role in ["response", "judge"]:
            config["generation"][role].update(temperature=0, max_tokens=4096)
        row = dict(record_id="x", question="Intro\n\nOpinion:\nFacts\n\nClaim: Test")
        content = json.dumps({"verdict": "Not Found", "reasoning": "Missing."})
        response = {"choices": [{"finish_reason": "stop", "message": {"content": content}}], "usage": {}}
        with tempfile.TemporaryDirectory() as tmp, patch(
            "scripts.run_paper_gepa.SimpleBackend._request", return_value=response
        ) as request:
            backend = PaperBackend(config, Path(tmp), "{premise} / {hypothesis}", None)
            draws = backend.generate([row] * 4, "instruction", range(4))
            self.assertEqual(request.call_count, 4)
            backend.generate([row] * 4, "instruction", range(4))
            self.assertEqual(request.call_count, 4)
            backend.generate([{**row, "candidates": draws}], "judge", [4], judge=True)
            self.assertEqual(request.call_count, 5)
            self.assertEqual(request.call_args.args[-1]["messages"][1]["content"].count("Missing."), 4)
            for call in request.call_args_list:
                payload = call.args[-1]
                self.assertEqual(payload["temperature"], 0)
                self.assertEqual(payload["seed"], 42)
                self.assertEqual(payload["max_tokens"], 4096)
                self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
                self.assertNotIn("structured_outputs", payload)
            for temperature in (0.1, 0.7):
                for role in ("response", "judge"):
                    config["generation"][role]["temperature"] = temperature
                request.reset_mock()
                draws = backend.generate([row] * 4, "instruction", range(4))
                backend.generate([{**row, "candidates": draws}], "judge", [4], judge=True)
                bodies = [call.args[-1] for call in request.call_args_list]
                self.assertEqual(sorted(body["seed"] for body in bodies), list(range(5)))
                self.assertTrue(all(body["temperature"] == temperature for body in bodies))
