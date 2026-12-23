"""Find the passages that best match a question.

dense         similar meaning
bm25          same words
hybrid        both lists merged
rerank        hybrid, then a slower model re-reads the candidates and sorts them again
dense+rerank  the same without bm25, to show what bm25 adds
"""
import threading
from collections import defaultdict
from dataclasses import dataclass, field

from qdrant_client import models

from .chunks import Chunk
from .index import COLLECTION, bm25_model, dense_model, require, rerank_model, to_chunk

MODES = ("dense", "bm25", "hybrid", "dense+rerank", "rerank")
CANDIDATES = 30  # taken from each list before merging
KEEP = 8  # passages passed on to Claude
RRF_K = 60  # the usual constant, softens the gap between the top ranks
one_at_a_time = threading.Lock()  # the local index handles one search at a time


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict = field(default_factory=dict)  # position in each list, such as {"dense": 3, "bm25": 1}


def only(doc_type=None, doc_id=None):
    wanted = {"type": doc_type, "doc_id": doc_id}
    must = [models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in wanted.items() if v]
    return models.Filter(must=must) if must else None


def fuse(lists):
    """Reciprocal rank fusion. Uses positions, since dense and BM25 scores can't be compared."""
    scores = defaultdict(float)
    for ids in lists:
        for rank, point_id in enumerate(ids, 1):
            scores[point_id] += 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def search(client, question, mode="rerank", keep=KEEP, doc_type=None, doc_id=None):
    require(client)
    vectors = {}
    if mode != "bm25":
        vectors["dense"] = next(iter(dense_model().query_embed(question))).tolist()
    if mode not in ("dense", "dense+rerank"):
        vectors["bm25"] = models.SparseVector(**next(iter(bm25_model().query_embed(question))).as_object())
    chosen = only(doc_type, doc_id)
    found = {
        name: client.query_points(COLLECTION, query=vector, using=name, limit=CANDIDATES, query_filter=chosen).points
        for name, vector in vectors.items()
    }
    points = {p.id: p for hits in found.values() for p in hits}
    ranks = defaultdict(dict)
    for name, hits in found.items():
        for rank, p in enumerate(hits, 1):
            ranks[p.id][name] = rank
    merged = fuse([[p.id for p in hits] for hits in found.values()])
    hits = [Hit(to_chunk(points[i]), score, ranks[i]) for i, score in merged]
    if mode.endswith("rerank"):
        hits = rerank(question, hits[:CANDIDATES])
    return hits[:keep]


def rerank(question, hits):
    if not hits:
        return []
    scores = rerank_model().rerank(question, [hit.chunk.search_text for hit in hits])
    for position, (hit, score) in enumerate(zip(hits, scores), 1):
        hit.ranks["merged"] = position
        hit.score = float(score)
    return sorted(hits, key=lambda hit: -hit.score)
