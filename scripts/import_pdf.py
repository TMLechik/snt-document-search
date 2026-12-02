import argparse
from pathlib import Path

from pypdf.errors import PyPdfError

from snt_search.ingestion.pdf_ingestion import (
    RESULTS_DIR,
    extract_pdf_pages,
    write_page_results,
)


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
