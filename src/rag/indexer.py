import json
import uuid
from pathlib import Path
from qdrant_client import models
from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import (
    VectorStore,
    COLLECTION_NAME
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

CHUNK_FILES = [
    "chunks_fixed.jsonl",
    "chunks_semantic.jsonl",
    "chunks_structure.jsonl"
]

CHUNKER_NAMES = {
    "chunks_fixed.jsonl": "fixed_size",
    "chunks_semantic.jsonl": "semantic_bge_m3",
    "chunks_structure.jsonl": "structure_aware"
}

BATCH_SIZE = 32


def load_chunks(file_path: Path):
    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {file_path.name}:{line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid record at line {line_number}"
                )

            content = record.get("content")
            chunk_id = record.get("chunk_id")

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Missing content at {file_path.name}:{line_number}"
                )

            if not chunk_id:
                raise ValueError(
                    f"Missing chunk_id at {file_path.name}:{line_number}"
                )

            chunker_name = CHUNKER_NAMES.get(file_path.name)

            if not chunker_name:
                raise ValueError(
                    f"Unknown chunking file: {file_path.name}"
                )

            records.append((record, chunker_name))
    return records


def make_point_id(record: dict, chunker_name: str):
    unique_key = (
        f"{chunker_name}:"
        f"{record.get('document_id', '')}:"
        f"{record['chunk_id']}"
    )

    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, unique_key)
    )


def index_file(
    store: VectorStore,
    embedding_model: EmbeddingModel,
    file_path: Path
):

    records = load_chunks(file_path)

    if not records:
        print(f"No chunks found in {file_path.name}")
        return 0

    total = len(records)

    for start in range(0, total, BATCH_SIZE):

        batch = records[start:start + BATCH_SIZE]

        texts = [
            record["content"]
            for record, _ in batch
        ]

        vectors = embedding_model.encode(
            texts,
            batch_size=BATCH_SIZE
        )

        points = []

        for (record, chunker_name), vector in zip(batch, vectors):

            payload = {
                **record,
                "chunker_name": chunker_name
            }

            points.append(
                models.PointStruct(
                    id=make_point_id(record, chunker_name),
                    vector=vector.tolist(),
                    payload=payload
                )
            )

        store.client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        processed = min(start + len(batch), total)

        print(
            f"{file_path.name}: "
            f"{processed}/{total} chunks indexed"
        )

    return total


def index_all_chunks():

    store = VectorStore()

    try:
        embedding_model = EmbeddingModel()

        total_indexed = 0

        for filename in CHUNK_FILES:

            file_path = DATA_DIR / filename

            if not file_path.exists():
                raise FileNotFoundError(file_path)

            print(f"\nProcessing: {filename}")

            total_indexed += index_file(
                store,
                embedding_model,
                file_path
            )

        print("\nIndexing completed.")
        print(f"Total chunks processed: {total_indexed}")

        collection_info = store.client.get_collection(
            COLLECTION_NAME
        )

        print(
            f"Total points in Qdrant: "
            f"{collection_info.points_count}"
        )

    finally:
        store.close()
