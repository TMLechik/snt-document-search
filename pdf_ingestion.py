import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from chunks import LOCAL_RESULTS_DIR


RESULTS_DIR = LOCAL_RESULTS_DIR / "pdf"


class PdfPage(TypedDict):
    document_id: str
    page_number: int
    text: str


def extract_pdf_pages(pdf_path: Path) -> tuple[str, list[PdfPage]]:
    pdf_bytes = pdf_path.read_bytes()
    document_id = sha256(pdf_bytes).hexdigest()
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = [
        PdfPage(
            document_id=document_id,
            page_number=page_number,
            text=page.extract_text(
                extraction_mode="layout", layout_mode_strip_rotated=False
            ).strip(),
        )
        for page_number, page in enumerate(reader.pages, start=1)
    ]
    return document_id, pages


def write_page_results(output_dir: Path, pages: list[PdfPage]) -> list[int]:
    empty_pages = [page["page_number"] for page in pages if not page["text"]]
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        staging_dir = Path(temporary_dir)
        with (
            (staging_dir / "pages.jsonl").open("w", encoding="utf-8") as jsonl_file,
            (staging_dir / "pages.txt").open("w", encoding="utf-8") as text_file,
        ):
            for page in pages:
                jsonl_file.write(json.dumps(page, ensure_ascii=False) + "\n")
                text_file.write(f"--- PDF page {page['page_number']} ---\n")
                text_file.write(page["text"] + "\n\n")

        (staging_dir / "empty_pages.json").write_text(
            json.dumps(empty_pages) + "\n", encoding="utf-8"
        )
        for result in staging_dir.iterdir():
            result.replace(output_dir / result.name)

    return empty_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text from each PDF page.")
    parser.add_argument("pdf_path", type=Path, help="Path to the PDF file")
    args = parser.parse_args()

    try:
        document_id, pages = extract_pdf_pages(args.pdf_path)
        output_dir = RESULTS_DIR / document_id
        empty_pages = write_page_results(output_dir, pages)
    except (OSError, PyPdfError) as error:
        parser.exit(1, f"PDF ingestion failed: {error}\n")

    print(f"PDF pages: {len(pages)}")
    print(f"Pages with text: {len(pages) - len(empty_pages)}")
    print(f"Pages without extracted text: {empty_pages}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
