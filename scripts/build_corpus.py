import argparse
from pathlib import Path

from pypdf.errors import PyPdfError

from snt_search.chunks import LOCAL_RESULTS_DIR, write_chunks

from snt_search.ingestion.pdf_chunking import chunk_pdf_pages
from snt_search.ingestion.pdf_ingestion import extract_pdf_pages
from snt_search.ingestion.transcript_ingestion import chunk_transcript


def main() -> None:
    parser = argparse.ArgumentParser(description="Build transcript or combined corpus chunks.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus-dir", type=Path, help="Corpus root with the usual subdirectories")
    source.add_argument("--transcript", type=Path, help="Path to a UTF-8 transcript")
    parser.add_argument("--pdf", type=Path, help="Path to a PDF to include")
    parser.add_argument("--output", type=Path, help="Path to write the resulting chunks.jsonl")
    args = parser.parse_args()

    transcript_path = args.transcript
    pdf_path = args.pdf
    if args.corpus_dir is not None:
        transcript_path = args.corpus_dir / "transcript_of_meetings" / "2026" / "audio.txt"
        pdf_path = pdf_path or args.corpus_dir / "regulation" / "Ustav.pdf"

    try:
        transcript_id, transcript_chunks = chunk_transcript(transcript_path)
        pdf_chunks = []
        output_path = LOCAL_RESULTS_DIR / "transcript" / transcript_id / "chunks.jsonl"
        if pdf_path is not None:
            _, pages = extract_pdf_pages(pdf_path)
            pdf_chunks = chunk_pdf_pages(pages)
            output_path = LOCAL_RESULTS_DIR / "corpus" / "chunks.jsonl"
        output_path = args.output or output_path
        write_chunks(output_path, pdf_chunks + transcript_chunks)
    except UnicodeDecodeError:
        parser.exit(1, f"Transcript must be UTF-8: {transcript_path}\n")
    except (OSError, PyPdfError) as error:
        parser.exit(1, f"Corpus ingestion failed: {error}\n")

    print(f"PDF chunks: {len(pdf_chunks)}")
    print(f"Transcript chunks: {len(transcript_chunks)}")
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main()
