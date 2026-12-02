import argparse
from pathlib import Path

from pypdf.errors import PyPdfError

from snt_search.chunks import write_chunks
from snt_search.ingestion.pdf_chunking import DEFAULT_MAX_CHARS, chunk_pdf_pages
from snt_search.ingestion.pdf_ingestion import RESULTS_DIR, extract_pdf_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Split PDF pages into paragraph chunks.")
    parser.add_argument("pdf_path", type=Path, help="Path to the PDF file")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Maximum characters per chunk (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.max_chars < 1:
        parser.error("--max-chars must be a positive integer")

    try:
        document_id, pages = extract_pdf_pages(args.pdf_path)
        chunks = chunk_pdf_pages(pages, args.max_chars)
        output_path = RESULTS_DIR / document_id / "chunks.jsonl"
        write_chunks(output_path, chunks)
    except (OSError, PyPdfError) as error:
        parser.exit(1, f"PDF chunking failed: {error}\n")

    print(f"PDF pages: {len(pages)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main()
