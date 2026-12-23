
import time

from qdrant_client import models

from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import VectorStore, COLLECTION_NAME


class Retriever:

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def search(
        self,
        query: str,
        chunker_name: str,
        top_k: int = 5,
        metrics: dict | None = None
    ):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        # 1. Query Embedding
        embedding_started = time.perf_counter()

        query_vector = self.embedding_model.encode(
            [query]
        )[0].tolist()

        embedding_latency = (
            time.perf_counter() - embedding_started
        ) * 1000

        # 2. Qdrant Search
        retrieval_started = time.perf_counter()

        results = self.vector_store.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunker_name",
                        match=models.MatchValue(
                            value=chunker_name
                        )
                    )
                ]
            ),
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )

        retrieval_latency = (
            time.perf_counter() - retrieval_started
        ) * 1000

        if metrics is not None:
            metrics["embedding_ms"] = round(
                embedding_latency, 2
            )
            metrics["retrieval_ms"] = round(
                retrieval_latency, 2
            )

        return results.points
