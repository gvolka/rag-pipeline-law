import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from qdrant_client import QdrantClient

from lawrag import index, search
from lawrag.chunks import Chunk
from lawrag.errors import IndexMissing

WORDS = ["california", "new york", "royalty", "yacht"]


class FakeDense:
    """One number per known word, so 'similar meaning' is easy to control."""
    def embed(self, texts):
        for text in texts:
            yield np.array([1.0 + 5 * (word in text.lower()) for word in WORDS])

    def query_embed(self, text):
        return self.embed([text])


class FakeSparse:
    def embed(self, texts):
        for text in texts:
            ids = sorted({sum(map(ord, w)) for w in text.lower().replace(".", "").split()})
            yield SimpleNamespace(as_object=lambda ids=ids: {"indices": ids, "values": [1.0] * len(ids)})

    def query_embed(self, text):
        return self.embed([text])


class FakeReranker:
    """Likes passages that mention New York."""
    def rerank(self, question, texts):
        return [float("new york" in text.lower()) for text in texts]


def chunk(doc_id, number, text, type="contract"):
    return Chunk(doc_id, doc_id.title(), type, number, "", 1, [{"text": text, "page": 1}])


CHUNKS = [
    chunk("netgear", 0, "Governed by the laws of California."),
    chunk("netgear", 1, "Prices may change."),
    chunk("calm", 0, "Governed by the laws of New York."),
    chunk("morgan", 0, "The yacht ran aground.", "opinion"),
]


class SearchTests(unittest.TestCase):
    def setUp(self):
        for module in (index, search):
            for name, fake in (("dense_model", FakeDense), ("bm25_model", FakeSparse)):
                patch = mock.patch.object(module, name, fake)
                patch.start()
                self.addCleanup(patch.stop)
        patch = mock.patch.object(search, "rerank_model", FakeReranker)
        patch.start()
        self.addCleanup(patch.stop)
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)

    def find(self, question, **kwargs):
        return search.search(self.client, question, **kwargs)

    def test_every_mode_finds_the_right_chunk(self):
        index.build(self.client, CHUNKS)
        for mode in ("dense", "bm25", "hybrid"):
            with self.subTest(mode):
                self.assertEqual(self.find("netgear california", mode=mode)[0].chunk, CHUNKS[0])

    def test_hybrid_reports_both_positions(self):
        index.build(self.client, CHUNKS)
        self.assertEqual(self.find("netgear california", mode="hybrid")[0].ranks, {"dense": 1, "bm25": 1})

    def test_reranking_changes_the_order(self):
        index.build(self.client, CHUNKS)
        top = self.find("netgear california", mode="rerank")[0]
        self.assertEqual(top.chunk, CHUNKS[2])
        self.assertGreater(top.ranks["merged"], 1)

    def test_filters(self):
        index.build(self.client, CHUNKS)
        self.assertEqual({h.chunk.doc_id for h in self.find("california", doc_type="opinion")}, {"morgan"})
        self.assertEqual({h.chunk.doc_id for h in self.find("california", doc_id="calm")}, {"calm"})

    def test_building_twice_does_not_duplicate(self):
        index.build(self.client, CHUNKS)
        index.build(self.client, CHUNKS)
        self.assertEqual(self.client.count(index.COLLECTION).count, len(CHUNKS))

    def test_fusion_prefers_what_both_lists_found(self):
        self.assertEqual([i for i, _ in search.fuse([["a", "b"], ["c", "b"]])][0], "b")

    def test_missing_index_is_explained(self):
        with self.assertRaisesRegex(IndexMissing, "ingest"):
            self.find("anything")
