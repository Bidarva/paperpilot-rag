"""Command-line interface.

Examples:
    paperpilot ingest data/papers
    paperpilot ask "How does conformal prediction quantify uncertainty?"
    paperpilot create-index        # Pinecone only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_settings
from .providers import create_pinecone_index
from .rag import PaperPilot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paperpilot", description="Ask questions about research papers.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a PDF/TXT/MD file or a folder of them")
    p_ingest.add_argument("path")

    p_ask = sub.add_parser("ask", help="Ask a question about the indexed papers")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=None, help="Number of passages to retrieve")
    p_ask.add_argument("--json", action="store_true", help="Print the full answer as JSON")

    sub.add_parser("create-index", help="Create the Pinecone index (Pinecone only)")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()

    if args.command == "create-index":
        if settings.vector_store != "pinecone":
            print("Set PAPERPILOT_VECTOR_STORE=pinecone first.")
            return 1
        print(create_pinecone_index(settings))
        return 0

    if args.command == "ingest":
        pilot = PaperPilot(settings, use_llm=False)
        report = pilot.ingest(args.path)
        print(f"Indexed {report.files} file(s), {report.pages} page(s), {report.chunks} chunk(s).")
        return 0

    pilot = PaperPilot(settings)
    answer = pilot.ask(args.question, k=args.k)
    if args.json:
        print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(answer.answer)
    if answer.sources and answer.mode == "llm":
        print("\nSources:")
        for src in answer.sources:
            mark = "*" if src.id in answer.cited else " "
            print(f" {mark}[{src.id}] {src.label}  (score {src.score})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
