import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import anthropic

from evals import answers, questions, retrieval
from lawrag import answer, chunks, config
from tests.fake_claude import FakeClaude


class QuestionTests(unittest.TestCase):
    def test_every_answer_is_in_its_document(self):
        found = {doc["id"]: chunks.split(doc) for doc in config.sources()}
        for q in questions.load():
            if q["doc_id"]:
                with self.subTest(q["question"]):
                    self.assertTrue(any(questions.holds_answer(q, c) for c in found[q["doc_id"]]))

    def test_rank_of_answer(self):
        q = {"doc_id": "a", "evidence": ["ninety  days"]}
        hits = [SimpleNamespace(chunk=chunks.Chunk(d, "", "", 0, "", 1, [{"text": t, "page": 1}]))
                for d, t in [("b", "ninety days"), ("a", "ten days"), ("a", "Ninety days")]]
        self.assertEqual(retrieval.rank_of_answer(q, hits), 3)
        self.assertIsNone(retrieval.rank_of_answer(q, hits[:2]))


def fake_judge(sent):
    """Reply in the shape each Ragas prompt asks for: half the claims backed, everything else fine."""
    prompt = json.dumps(sent)
    if "classifications" in prompt:
        return {"classifications": [{"statement": "a", "reason": "r", "attributed": 1}]}
    if "statements" in prompt and "verdict" in prompt:
        return {"statements": [{"statement": s, "reason": "r", "verdict": v} for s, v in (("a", 1), ("b", 0))]}
    if "statements" in prompt:
        return {"statements": ["a", "b"]}
    return {"reason": "r", "verdict": 1}


class AnswerEvalTests(unittest.TestCase):
    def run_evals(self, fake, asked):
        hits = [SimpleNamespace(chunk=chunks.Chunk("a", "A", "", 0, "", 1, [{"text": "Ninety days.", "page": 1}]))]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with fake, mock.patch.object(answers.search, "search", return_value=hits), \
                mock.patch.object(answers, "RESULTS", Path(folder.name) / "eval.json"):
            judge_client = anthropic.AsyncAnthropic(api_key="test", base_url=fake.url, max_retries=0)
            return answers.evaluate(None, asked, fake.client, judge_client)

    def test_ragas_grades_answers(self):
        fake = FakeClaude([("Ninety days.", [(0, 0, 1)])], judge=fake_judge)
        rows = self.run_evals(fake, [{"question": "How long?", "doc_id": "a", "reference": "Ninety days."}])
        self.assertNotIn("error", rows[0])
        means = {name: mean for name, (mean, _) in answers.summary(rows).items()}
        self.assertAlmostEqual(means["faithfulness"], 0.5)
        self.assertAlmostEqual(means["context recall"], 1)
        self.assertAlmostEqual(means["context precision"], 1, places=5)
        for sent in fake.requests:  # Haiku 4.5 rejects temperature and top_p together
            self.assertNotIn("top_p", sent)

    def test_unanswerable_question_should_be_declined(self):
        asked = [{"question": "Rent?", "doc_id": None, "reference": ""}]
        good = self.run_evals(FakeClaude([(answer.NOT_FOUND, [])]), asked)
        bad = self.run_evals(FakeClaude([("$500.", [])]), asked)
        self.assertEqual(answers.summary(good)["declined when not in documents"], (1, 1))
        self.assertEqual(answers.summary(bad)["declined when not in documents"], (0, 1))

    def test_failures_are_kept_apart_from_scores(self):
        rows = self.run_evals(FakeClaude(status=500), [{"question": "?", "doc_id": "a", "reference": "x"}])
        self.assertIn("HTTP 500", rows[0]["error"])
        self.assertEqual(answers.summary(rows), {})
