import argparse
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from textwrap import wrap

from pypdf.errors import PyPdfError

from chunks import Chunk, make_chunk_id, write_chunks
from pdf_ingestion import RESULTS_DIR, PdfPage, extract_pdf_pages


DEFAULT_MAX_CHARS = 800
NUMBERED_LINE = re.compile(
    r"(?P<number>[0-9]+(?:\.[0-9]+)*)(?P<separator>[.)])(?=\s|$)"
)
DATE_LABEL = re.compile(r"[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{4}")
REFERENCE_END = re.compile(r"\b(?:п|пп|подп|ст|ч|разд)\.$", re.IGNORECASE)


def page_paragraphs(page: PdfPage) -> Iterator[tuple[str, str | None]]:
    lines = page["text"].rstrip().splitlines()
    footer = f"стр. {page['page_number']}"
    if lines and " ".join(lines[-1].split()).casefold() == footer:
        lines.pop()

    indents = Counter(len(line) - len(line.lstrip()) for line in lines if line.strip())
    if not indents:
        return
    body_indent = indents.most_common(1)[0][0]

    paragraph: list[str] = []
    clause = None
    previous_line = ""
    for raw_line in [*lines, ""]:
        line = " ".join(raw_line.split())
        marker = NUMBERED_LINE.match(line)
        if marker and (
            REFERENCE_END.search(previous_line) or DATE_LABEL.fullmatch(marker["number"])
        ):
            marker = None

        if paragraph and (not line or marker):
            yield " ".join(paragraph), clause
            paragraph = []
        if line:
            if marker and marker["separator"] == ".":
                number = marker["number"]
                indent = len(raw_line) - len(raw_line.lstrip())
                # Single numbers can start a section, so they end the inherited point.
                if "." not in number:
                    clause = None
                elif not previous_line or indent <= body_indent + 1:
                    clause = number
            paragraph.append(line)
        previous_line = line


def chunk_pdf_pages(
    pages: list[PdfPage], max_chars: int = DEFAULT_MAX_CHARS
) -> list[Chunk]:
    if max_chars < 1:
        raise ValueError("max_chars must be a positive integer")

    chunks: list[Chunk] = []
    for page in pages:
        source_id = page["document_id"]
        page_number = page["page_number"]
        page_chunk_number = 0
        for paragraph, clause in page_paragraphs(page):
            for text in wrap(paragraph, width=max_chars, break_on_hyphens=False):
                page_chunk_number += 1
                chunk_id = make_chunk_id(
                    "pdf", source_id, page_number, page_chunk_number, clause, text
                )
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        source_id=source_id,
                        source_type="pdf",
                        text=text,
                        coordinates={"page_number": page_number, "clause": clause},
                    )
                )
    return chunks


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
