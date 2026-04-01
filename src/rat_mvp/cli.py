import argparse
from pathlib import Path

from rat_mvp.bootstrap import build_rag_service, configure_logging


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAT MVP CLI")
    parser.add_argument("--env-file", required=True, help="Absolute or relative path to .env file")
    parser.add_argument(
        "--log-level",
        required=True,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a source file into LanceDB")
    ingest_parser.add_argument("--file", required=True, help="Source file path")

    ask_parser = subparsers.add_parser("ask", help="Ask question with RAG")
    ask_parser.add_argument("--question", required=True, help="User question")
    ask_parser.add_argument("--top-k", required=True, type=int, help="Number of contexts to retrieve")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    logger = configure_logging(level=args.log_level)
    rag_service = build_rag_service(dotenv_path=Path(args.env_file), logger=logger)

    if args.command == "ingest":
        chunk_count = rag_service.ingest_document(source_path=Path(args.file))
        print(f"Ingested chunks: {chunk_count}")
        return

    if args.command == "ask":
        answer, retrieved_chunks = rag_service.answer_question(question=args.question, top_k=args.top_k)
        print("Answer:")
        print(answer)
        print("\nRetrieved contexts:")
        for chunk in retrieved_chunks:
            print(f"- {chunk.source_path}#{chunk.position} score={chunk.score:.4f}")
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()

