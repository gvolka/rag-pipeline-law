import os
import unittest
from types import SimpleNamespace
from unittest import mock

from lawrag import answer
from lawrag.chunks import Chunk
from lawrag.errors import AnswerError
from tests.fake_claude import FakeClaude

HITS = [
    SimpleNamespace(chunk=Chunk("netgear", "NETGEAR Agreement", "contract", 0, "18. GENERAL", 7, [
        {"text": "First paragraph.", "page": 7}, {"text": "Governed by the laws of California.", "page": 8}])),
    SimpleNamespace(chunk=Chunk("calm", "Calm Agreement", "contract", 3, "", 2, [{"text": "New York law.", "page": 2}])),
]


def run(fake, hits=HITS):
    with fake:
        return list(answer.stream("Which law?", hits, fake.client))


class AnswerTests(unittest.TestCase):
    def test_citations_point_at_the_paragraph(self):
        events = run(FakeClaude([("California law applies.", [(0, 1, 2)]), (" Calm uses New York.", [(1, 0, 1)])]))
        self.assertEqual([kind for kind, _ in events], ["text", "citation", "text", "citation", "done"])
        result = events[-1][1]
        self.assertEqual(result.text, "California law applies. Calm uses New York.")
        self.assertEqual([c["number"] for c in result.citations], [1, 2])
        self.assertEqual(result.citations[0]["page"], 8)
        self.assertEqual(result.citations[0]["text"], "Governed by the laws of California.")
        self.assertEqual(result.citations[1]["doc_id"], "calm")

    def test_same_source_keeps_its_number(self):
        result = run(FakeClaude([("One.", [(0, 0, 1)]), ("Two.", [(0, 0, 1)])]))[-1][1]
        self.assertEqual(len(result.citations), 1)

    def test_request_shape(self):
        fake = FakeClaude([("Hi.", [])])
        run(fake)
        sent = fake.requests[0]
        self.assertEqual(sent["model"], "claude-haiku-4-5")
        self.assertNotIn("output_config", sent)  # Haiku 4.5 has no effort setting
        content = sent["messages"][0]["content"]
        self.assertEqual([b["type"] for b in content], ["search_result", "search_result", "text"])
        self.assertEqual(len(content[0]["content"]), 2)
        self.assertTrue(all(b["citations"]["enabled"] for b in content[:2]))

    def test_not_found(self):
        result = run(FakeClaude([(answer.NOT_FOUND + " No lease is included.", [])]))[-1][1]
        self.assertFalse(result.found)

    def test_no_passages_skips_claude(self):
        fake = FakeClaude()
        self.assertFalse(run(fake, hits=[])[-1][1].found)
        self.assertEqual(fake.requests, [])

    def test_refusal_and_errors_are_explained(self):
        for fake, message in [(FakeClaude([("", [])], "refusal"), "declined"), (FakeClaude(status=401), "key"),
                              (FakeClaude(status=429), "too many"), (FakeClaude(status=500), "HTTP 500")]:
            with self.subTest(message), self.assertRaisesRegex(AnswerError, message):
                run(fake)

    def test_cut_off_reply_is_marked(self):
        self.assertTrue(run(FakeClaude([("Half", [])], "max_tokens"))[-1][1].truncated)

    def test_placeholder_key_is_explained(self):
        from lawrag import config
        no_key = mock.Mock()
        no_key.messages.stream.side_effect = TypeError("Could not resolve authentication method")
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": config.PLACEHOLDER}):
            config.load()
            self.assertNotIn("ANTHROPIC_API_KEY", os.environ)
            with self.assertRaisesRegex(AnswerError, "placeholder"):
                list(answer.stream("Which law?", HITS, no_key))
