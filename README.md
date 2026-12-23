# RAG pipeline

Ask questions about your PDF documents and get answers with sources. A demo RAG pipeline with hybrid search, reranking, evals and a phone line, running on 10 sample documents.

Clicking a source opens the exact paragraph, and links to that page of the PDF. If the documents don't contain the answer, Claude is told to say so.

This is a demo with public documents. Check every answer against its source.

## Setup

Needs Python 3.11 or newer. In Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python -m lawrag ingest
.venv\Scripts\python -m lawrag serve
```

Then open http://localhost:8000.

To get answers, open `.env` and replace `your-key-here` with a key from https://platform.claude.com. Without one, you can still search and run the search evals. `.env` is in `.gitignore`, so your key stays out of git.

`ingest` downloads about 0.4 GB of search models the first time.

## How it works

```
PDFs ─► paragraphs ─► chunks by section ─► Qdrant
                                             │
question ─► similar meaning (dense) ─┐       │
        └─► same words (BM25) ───────┴─► merge ─► rerank ─► top 8 ─► Claude ─► answer + sources
```

| Step | Tool |
|---|---|
| Read and chunk | pypdfium2 and Unstructured |
| Dense search | `BAAI/bge-base-en-v1.5` |
| Word search | BM25 |
| Merge | Reciprocal rank fusion |
| Rerank | `Xenova/ms-marco-MiniLM-L-12-v2` |
| Vector store | Qdrant, in a local folder |
| Answers | Claude Haiku 4.5, with its built-in citations |
| Evals | Ragas, and a search comparison |

Search runs on your computer. Only the question and the 8 passages found are sent to Anthropic. On phone calls, Twilio also handles the audio and the answer.

## Commands

Run each one as `.venv\Scripts\python -m lawrag <command>`:

| Command | What it does |
|---|---|
| `documents` | List the documents |
| `chunks [id]` | Show how documents are cut up |
| `ingest` | Build the search index |
| `search "question"` | Show the passages found, without Claude |
| `ask "question"` | Answer with sources |
| `serve` | Open the web app |
| `eval` | Compare the search modes |
| `eval --answers` | Grade Claude's answers with Ragas (needs a key) |

`search` and `ask` also take `--type contract`, `--type opinion`, `--document <id>` and `--mode`.

Close the web app before using the other commands, since the local index can only be open once.

## Phone line

Callers can ask questions by phone. Twilio turns their speech into text and reads the answer out, with the document and page it came from. It is off until you set it up:

1. Get a phone number with voice from [Twilio](https://www.twilio.com).
2. Start a tunnel to port 8000, such as `ngrok http 8000`, so Twilio can reach the app.
3. In `.env`, set `PUBLIC_URL` to the tunnel's `https` address and `TWILIO_AUTH_TOKEN` to the token from the Twilio console.
4. Run `serve`. It prints the address Twilio should call.
5. In the Twilio console, open your number and set "A call comes in" to that address, as a webhook with HTTP POST.

Only `/voice` can be reached through the tunnel, and only with Twilio's signature. The web app refuses outside addresses, so don't let the tunnel rewrite the host header.

A call can have 10 questions. Twilio and Anthropic both charge for use.

## Evals

There are 36 questions in `evals/questions.json`: 24 about the agreements, 6 about the published opinions, and 6 that the documents can't answer. Answers about the agreements follow the expert labels in the CUAD dataset. About half the questions avoid the document's own wording.

### Search

How often the passage with the answer is in the top 1, 3 or 8, for the 30 questions that have one. MRR is higher when the right passage is nearer the top.

| Search | Top 1 | Top 3 | Top 8 | MRR |
|---|---|---|---|---|
| Dense only | 0.47 | 0.67 | 0.83 | 0.58 |
| BM25 only | 0.40 | 0.67 | 0.77 | 0.52 |
| Hybrid | 0.43 | 0.63 | 0.73 | 0.53 |
| Dense + rerank | 0.70 | 0.80 | 0.93 | 0.78 |
| **Hybrid + rerank** (used) | 0.70 | 0.80 | 0.93 | 0.77 |

- Reranking makes the big difference.
- BM25 doesn't help here. With only 10 documents, dense search already finds every answer in its first 30 results, so there is nothing for BM25 to add. It is kept for larger libraries, but this test doesn't show that it helps there.
- With 30 questions, one question moves a score by 0.03, so small gaps mean little.

### Answers

`eval --answers` measures:

| Score | Question it answers |
|---|---|
| Faithfulness | Is every claim backed by the passages? |
| Context recall | Do the passages contain the full answer? |
| Context precision | Are the useful passages at the top? |
| Answered | How many answerable questions got an answer? |
| Answered with a source | How many of those answers cite something? |
| Declined | Does it say so when the documents don't have the answer? |

These haven't been run yet, because they need a key. Every answer and score is saved to `data/eval.json`. Claude Haiku is also the judge by default, which can be lenient on its own answers. Set `JUDGE_MODEL` in `.env` to use a stronger one.

## Sample documents

| Documents | Source | Licence |
|---|---|---|
| 7 business agreements | [CUAD v1](https://zenodo.org/records/4595826) by The Atticus Project, from public SEC filings | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| 3 published opinions | [US Supreme Court](https://www.supremecourt.gov/opinions/slipopinion/23) | Public domain |

Each file's source is in `documents/sources.json`. The companies named have no link to this project.

To add a document, put the PDF in `documents`, add it to `sources.json` and run `ingest` again. Scanned PDFs without text won't work.

## Settings

All optional, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `ANSWER_MODEL` | `claude-haiku-4-5` | Claude model that answers |
| `JUDGE_MODEL` | `claude-haiku-4-5` | Claude model that grades answers |
| `QDRANT_URL` | | Use a Qdrant server instead of the local folder |
| `TWILIO_AUTH_TOKEN` | | Checks that calls come from Twilio |
| `PUBLIC_URL` | | Where Twilio reaches the app |

## Limits

- Each question stands alone. It doesn't remember earlier ones.
- Anyone who knows the phone number can ask about every document.
- There are no user accounts. For real use, you would need to control who can see which documents.

## Tests

```bat
.venv\Scripts\python -m unittest
```

The tests use a fake local Claude server, so they need no key and cost nothing.
