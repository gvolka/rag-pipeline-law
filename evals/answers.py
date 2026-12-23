"""Are Claude's answers any good? Graded by Ragas, with Claude as the judge. Needs a key.

faithfulness       every claim in the answer is backed by the passages
context recall     the passages contain what the reference answer says
context precision  the useful passages are ranked above the useless ones
"""
import asyncio
import json
import os
from collections import defaultdict

import anthropic

from lawrag import answer, config, search

JUDGE_TOKENS = 8000  # Ragas defaults to 1024, too few for long lists of claims
AT_ONCE = 4
RESULTS = config.DATA / "eval.json"


def judge(client):
    from ragas.llms import llm_factory  # slow to import
    model = os.environ.get("JUDGE_MODEL", "").strip() or answer.DEFAULT_MODEL
    llm = llm_factory(model, provider="anthropic", client=client, max_tokens=JUDGE_TOKENS)
    llm.model_args.pop("top_p", None)  # Haiku 4.5 rejects temperature and top_p together
    return llm


async def grade(llm, question, hits, result):
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness
    contexts = [hit.chunk.search_text for hit in hits]
    asked, reference = question["question"], question["reference"]
    jobs = {
        "context recall": ContextRecall(llm=llm).ascore(
            user_input=asked, retrieved_contexts=contexts, reference=reference),
        "context precision": ContextPrecision(llm=llm).ascore(
            user_input=asked, reference=reference, retrieved_contexts=contexts),
    }
    if result.found:  # "not found" makes no claims to check
        jobs["faithfulness"] = Faithfulness(llm=llm).ascore(
            user_input=asked, response=result.text, retrieved_contexts=contexts)
    scores = await asyncio.gather(*jobs.values())
    return {name: float(score.value) for name, score in zip(jobs, scores)}


async def run_one(question, hits, client, llm, limit):
    row = {"question": question["question"], "answerable": bool(question["doc_id"])}
    async with limit:
        try:
            events = await asyncio.to_thread(lambda: list(answer.stream(question["question"], hits, client)))
            result = events[-1][1]
            row |= {"answer": result.text, "found": result.found, "citations": len(result.citations)}
            if row["answerable"]:
                row["scores"] = await grade(llm, question, hits, result)
        except answer.AnswerError as e:
            if str(e) == answer.NO_KEY:
                raise  # nothing else will work either
            row["error"] = str(e)
        except Exception as e:  # one bad reply from the judge should not lose the whole run
            row["error"] = f"{type(e).__name__}: {e}"[:300]
    return row


async def run_all(asked, client, llm):
    limit = asyncio.Semaphore(AT_ONCE)
    return await asyncio.gather(*(run_one(q, hits, client, llm, limit) for q, hits in asked))


def evaluate(index_client, questions, client=None, judge_client=None):
    asked = [(q, search.search(index_client, q["question"])) for q in questions]
    client = client or anthropic.Anthropic()
    llm = judge(judge_client or anthropic.AsyncAnthropic())
    rows = asyncio.run(run_all(asked, client, llm))
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def summary(rows):
    done = [r for r in rows if "error" not in r]
    values = defaultdict(list)
    for row in done:
        for name, score in row.get("scores", {}).items():
            if score == score:  # Ragas gives NaN when there was nothing to grade
                values[name].append(score)
        if row["answerable"]:
            values["answered"].append(row["found"])
            if row["found"]:
                values["answered with a source"].append(row["citations"] > 0)
        else:
            values["declined when not in documents"].append(not row["found"])
    return {name: (sum(v) / len(v), len(v)) for name, v in values.items()}


def report(rows):
    for name, (mean, count) in summary(rows).items():
        print(f"{name:<31} {mean:>5.2f}  ({count} questions)")
    failed = [r for r in rows if "error" in r]
    if failed:
        print(f"\n{len(failed)} not graded:")
        for row in failed:
            print(f"  {row['question']}: {row['error']}")
    print(f"\nEvery answer and score: {RESULTS}")
