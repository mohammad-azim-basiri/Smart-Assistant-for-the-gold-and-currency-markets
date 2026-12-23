from pathlib import Path
from qdrant_client import QdrantClient, models


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "qdrant_db"
)

COLLECTION_NAME = "gold_market_chunks"

VECTOR_SIZE = 1024


class VectorStore:

    def __init__(self):
        DB_PATH.mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(
            path=str(DB_PATH)
        )

        self.create_collection()

    def create_collection(self):

        if self.client.collection_exists(COLLECTION_NAME):
            print(f"Collection already exists: {COLLECTION_NAME}")
            return

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print(f"Collection created: {COLLECTION_NAME}")

    def close(self):
        self.client.close()
