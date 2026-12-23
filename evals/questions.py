"""The question set, and how to tell whether a passage holds the answer.

Contract answers follow the lawyers' labels in the CUAD dataset. Each question carries
an exact phrase from its source, so the check doesn't depend on how documents are cut up.
"""
import json
import re
from pathlib import Path

PATH = Path(__file__).with_name("questions.json")


def load():
    return json.loads(PATH.read_text(encoding="utf-8"))


def plain(text):
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text)


def holds_answer(question, chunk):
    text = plain(chunk.text)
    return chunk.doc_id == question["doc_id"] and any(plain(phrase) in text for phrase in question["evidence"])
