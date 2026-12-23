import contextlib
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from lawrag import answer, server
from lawrag.chunks import Chunk
from tests.fake_claude import FakeClaude

HITS = [SimpleNamespace(ranks={"dense": 1}, chunk=Chunk("calm-xpresspa-marketing", "Calm", "contract", 0, "2. Sale", 3, [
    {"text": "New York law.", "page": 3}]))]


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.search = mock.Mock(return_value=HITS)
        for patch in (mock.patch.object(server.index, "connect", lambda: contextlib.nullcontext()),
                      mock.patch.object(server.search, "search", self.search)):
            patch.start()
            self.addCleanup(patch.stop)
        client = TestClient(server.app)
        self.http = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)

    def ask(self, fake, **body):
        with fake, mock.patch.object(answer.anthropic, "Anthropic", return_value=fake.client):
            reply = self.http.post("/api/ask", json={"question": "Which law?", **body})
        return [json.loads(line) for line in reply.text.splitlines()]

    def test_streams_passages_then_answer(self):
        events = self.ask(FakeClaude([("New York.", [(0, 0, 1)])]), type="contract")
        self.assertEqual([e["kind"] for e in events], ["passages", "text", "citation", "done"])
        self.assertEqual(events[2]["value"]["page"], 3)
        self.assertEqual(self.search.call_args.kwargs["doc_type"], "contract")

    def test_errors_still_show_the_passages(self):
        events = self.ask(FakeClaude(status=500))
        self.assertEqual([e["kind"] for e in events], ["passages", "error"])

    def test_only_library_files_are_served(self):
        self.assertEqual(self.http.get("/files/calm-xpresspa-marketing.pdf").headers["content-type"], "application/pdf")
        self.assertEqual(self.http.get("/files/..%2F..%2F.env.pdf").status_code, 404)
        self.assertEqual(self.http.get("/files/unknown.pdf").status_code, 404)

    def test_other_hosts_and_empty_questions_are_refused(self):
        self.assertEqual(self.http.get("/", headers={"host": "evil.example"}).status_code, 400)
        self.assertEqual(self.http.post("/api/ask", json={"question": ""}).status_code, 422)
