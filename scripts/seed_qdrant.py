"""Copy the local Qdrant database (data/processed/qdrant_db) into the Qdrant server.

Run once before the API starts (docker compose does this with the
``qdrant-init`` service). If the server already has points, nothing changes.
If the local database does not exist, the script exits successfully and the
API starts with an empty collection.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PATH = Path(
    os.getenv("QDRANT_LOCAL_PATH", str(PROJECT_ROOT / "data" / "processed" / "qdrant_db"))
)
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "gold_market_chunks")
VECTOR_SIZE = 1024
BATCH_SIZE = 128


def main() -> int:
    url = os.getenv("QDRANT_URL")
    if not url:
        print("QDRANT_URL is not set; nothing to seed.")
        return 0

    remote = QdrantClient(url=url, timeout=60)

    if remote.collection_exists(COLLECTION_NAME):
        count = remote.count(COLLECTION_NAME, exact=True).count
        if count > 0:
            print(f"Qdrant collection '{COLLECTION_NAME}' already has {count} points; skip seed.")
            return 0
    else:
        remote.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE, distance=models.Distance.COSINE
            ),
        )

    if not (LOCAL_PATH / "meta.json").is_file():
        print(f"Local Qdrant database not found at {LOCAL_PATH}; collection stays empty.")
        return 0

    local = QdrantClient(path=str(LOCAL_PATH))
    if not local.collection_exists(COLLECTION_NAME):
        print(f"Local collection '{COLLECTION_NAME}' not found; nothing to seed.")
        return 0

    total = 0
    offset = None
    while True:
        points, offset = local.scroll(
            collection_name=COLLECTION_NAME,
            offset=offset,
            limit=BATCH_SIZE,
            with_payload=True,
            with_vectors=True,
        )
        if points:
            payload = [
                models.PointStruct(id=point.id, vector=point.vector, payload=point.payload)
                for point in points
            ]
            remote.upsert(collection_name=COLLECTION_NAME, points=payload, wait=True)
            total += len(points)
        if offset is None:
            break

    local.close()
    count = remote.count(COLLECTION_NAME, exact=True).count
    print(f"Seeded {total} points into '{COLLECTION_NAME}'. Server count: {count}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
