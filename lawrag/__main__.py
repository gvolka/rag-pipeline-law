import argparse
import sys

from . import config
from .errors import KNOWN_ERRORS


def cmd_documents(args):
    for doc in config.sources():
        print(f"{doc['type']:<9} {doc['title']}")


def cmd_chunks(args):
    from .chunks import split  # slow to import, so only when needed
    for doc in config.sources():
        if args.id in (None, doc["id"]):
            chunks = split(doc)
            print(f"{doc['id']:<36} {len(chunks):>3} chunks")
            for chunk in chunks if args.id else []:
                print(f"\n--- {chunk.number} · p. {chunk.page} · {chunk.section}\n{chunk.text}")


def cmd_ingest(args):
    from . import index
    from .chunks import split_all
    chunks = split_all()
    print(f"Indexing {len(chunks)} chunks. The first run also downloads the search models.")
    with index.connect() as client:
        index.build(client, chunks)
    print("Done.")


def filters(args):
    return {"doc_type": args.type, "doc_id": args.document}


def cmd_search(args):
    from . import index, search
    with index.connect() as client:
        for rank, hit in enumerate(search.search(client, args.question, args.mode, **filters(args)), 1):
            chunk = hit.chunk
            ranks = ", ".join(f"{name} #{position}" for name, position in hit.ranks.items())
            print(f"{rank}. {chunk.title}, p. {chunk.page} · {chunk.section} ({ranks})")
            print(f"   {chunk.text[:160]!r}")


def cmd_ask(args):
    from . import answer, index, search
    with index.connect() as client:
        hits = search.search(client, args.question, args.mode, **filters(args))
    result = None
    for kind, value in answer.stream(args.question, hits):
        if kind == "text":
            print(value, end="", flush=True)
        elif kind == "citation":
            print(f"[{value['number']}]", end="", flush=True)
        else:
            result = value
    print("\n")
    if result.truncated:
        print("(cut off at the length limit)\n")
    for cited in result.citations:
        print(f"[{cited['number']}] {cited['title']}, p. {cited['page']} · {cited['section']}")
        print(f"    {cited['text'][:200]}")


def cmd_serve(args):
    import uvicorn
    from . import index
    from .server import app
    with index.connect() as client:
        index.require(client)  # say so now, not after the first question
    if phone := config.phone():
        print(f"Phone line on. Twilio should call {phone[0]}/voice")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


def cmd_eval(args):
    from evals import questions, retrieval
    from . import index
    with index.connect() as client:
        if args.answers:
            from evals import answers
            answers.report(answers.evaluate(client, questions.load()))
        else:
            retrieval.report(retrieval.compare(client, questions.load()))


def build_parser():
    parser = argparse.ArgumentParser(prog="lawrag", description="Ask questions about a law firm's documents.")
    commands = parser.add_subparsers(dest="command", required=True)

    documents = commands.add_parser("documents", help="list the documents")
    documents.set_defaults(run=cmd_documents)

    chunks = commands.add_parser("chunks", help="show how the documents are cut up")
    chunks.add_argument("id", nargs="?", help="print every chunk of one document")
    chunks.set_defaults(run=cmd_chunks)

    ingest = commands.add_parser("ingest", help="build the search index")
    ingest.set_defaults(run=cmd_ingest)

    search = commands.add_parser("search", help="show the passages found for a question, without Claude")
    search.add_argument("question")
    search.set_defaults(run=cmd_search)

    ask = commands.add_parser("ask", help="answer a question, with sources")
    ask.add_argument("question")
    ask.set_defaults(run=cmd_ask)

    serve = commands.add_parser("serve", help="open the web app on this computer")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=cmd_serve)

    evaluate = commands.add_parser("eval", help="measure how well search and answers work")
    evaluate.add_argument("--answers", action="store_true",
                          help="grade Claude's answers with Ragas, instead of comparing search modes (needs a key)")
    evaluate.set_defaults(run=cmd_eval)

    for command in (search, ask):
        command.add_argument("--mode", choices=("dense", "bm25", "hybrid", "dense+rerank", "rerank"), default="rerank")
        command.add_argument("--type", choices=("contract", "opinion"), help="search only this kind of document")
        command.add_argument("--document", choices=[d["id"] for d in config.sources()], metavar="ID",
                             help="search only this document, see: chunks")
    return parser


def main():
    # Windows consoles often default to a codepage that can't print every document
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    config.load()
    try:
        return args.run(args)
    except KNOWN_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
