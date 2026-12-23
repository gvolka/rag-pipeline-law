"""Does search find the passage with the answer? Runs locally, no key needed."""
from lawrag import search

from .questions import holds_answer


def rank_of_answer(question, hits):
    return next((rank for rank, hit in enumerate(hits, 1) if holds_answer(question, hit.chunk)), None)


def compare(client, questions):
    """mode -> {hit@1, hit@3, hit@8, mrr, missed}"""
    answerable = [q for q in questions if q["doc_id"]]
    table = {}
    for mode in search.MODES:
        ranks = [rank_of_answer(q, search.search(client, q["question"], mode)) for q in answerable]
        total = len(ranks)
        table[mode] = {
            **{f"hit@{k}": sum(r is not None and r <= k for r in ranks) / total for k in (1, 3, search.KEEP)},
            "mrr": sum(1 / r for r in ranks if r) / total,
            "missed": [q["question"] for q, r in zip(answerable, ranks) if r is None],
        }
    return table


def report(table):
    names = [n for n in next(iter(table.values())) if n != "missed"]
    print(f"{'search':<13}" + "".join(f"{n:>8}" for n in names))
    for mode, row in table.items():
        print(f"{mode:<13}" + "".join(f"{row[n]:>8.2f}" for n in names))
    for mode, row in table.items():
        for question in row["missed"]:
            print(f"  {mode} missed: {question}")
