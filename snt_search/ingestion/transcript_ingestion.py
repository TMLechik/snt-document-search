import re
from hashlib import sha256
from pathlib import Path

from snt_search.chunks import Chunk, make_chunk_id


TIMESTAMP_PREFIX = re.compile(
    r"^\[(?P<timestamp>(?:[0-9]+:)?[0-5]?[0-9]:[0-5][0-9](?:[.,][0-9]{1,3})?)\]"
)


def chunk_transcript(transcript_path: Path) -> tuple[str, list[Chunk]]:
    source_bytes = transcript_path.read_bytes()
    source_id = sha256(source_bytes).hexdigest()
    lines = source_bytes.decode("utf-8-sig").splitlines()
    chunks: list[Chunk] = []
    for line_number, raw_line in enumerate(lines, start=1):
        text = raw_line.strip()
        coordinates: dict[str, int | str | None] = {
            "line_start": line_number,
            "line_end": line_number,
        }
        marker = TIMESTAMP_PREFIX.match(text)
        if marker:
            coordinates["timestamp"] = marker["timestamp"]
            text = text[marker.end():].lstrip()
        if text:
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id("transcript", source_id, line_number, text),
                    source_id=source_id,
                    source_type="transcript",
                    text=text,
                    coordinates=coordinates,
                )
            )
    return source_id, chunks
