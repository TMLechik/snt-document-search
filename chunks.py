import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict


LOCAL_RESULTS_DIR = Path(__file__).resolve().parent / "local_results"


class Chunk(TypedDict):
    chunk_id: str
    source_id: str
    source_type: str
    text: str
    coordinates: dict[str, int | str | None]


def make_chunk_id(source_type: str, source_id: str, *fields: int | str | None) -> str:
    identity = [source_type, source_id, *fields]
    identity_bytes = json.dumps(identity, ensure_ascii=False).encode("utf-8")
    return sha256(identity_bytes).hexdigest()


def write_chunks(output_path: Path, chunks: list[Chunk]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temporary_dir:
        staging_path = Path(temporary_dir) / output_path.name
        with staging_path.open("w", encoding="utf-8") as file:
            for chunk in chunks:
                file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        staging_path.replace(output_path)
