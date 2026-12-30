from pathlib import Path
import os

from qdrant_client import QdrantClient, models


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "processed" / "qdrant_db"

COLLECTION_NAME = "gold_market_chunks"

VECTOR_SIZE = 1024


class VectorStore:

    def __init__(self):

        qdrant_url = os.getenv("QDRANT_URL")

        if qdrant_url:

            self.client = QdrantClient(
                url=qdrant_url,
                timeout=30
            )

        else:

            db_path = Path(
                os.getenv(
                    "QDRANT_LOCAL_PATH",
                    str(PROJECT_ROOT / "data" / "processed" / "qdrant_db")
                )
            )

            db_path.mkdir(
                parents=True,
                exist_ok=True
            )

            self.client = QdrantClient(
                path=str(db_path)
            )

        self.create_collection()

    def create_collection(self):

        if self.client.collection_exists(
            COLLECTION_NAME
        ):
            return

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

    def close(self):
        self.client.close()