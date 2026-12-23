import time
from types import SimpleNamespace

from qdrant_client import models

from src.rag.bm25 import BM25Index
from src.rag.hybrid import rrf_fuse
from src.rag.retriever import Retriever
from src.rag.vector_store import COLLECTION_NAME


class HybridRetriever:

    def __init__(self, vector_store, embedding_model,
                 candidate_k: int = 20, rrf_k: int = 60):
        self.vector_store = vector_store
        self.dense = Retriever(vector_store, embedding_model)
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self._indexes = {}  # chunker_name -> (BM25Index, payloads)

    def _load_index(self, chunker_name: str):
        if chunker_name not in self._indexes:
            payloads, offset = {}, None
            while True:
                points, offset = self.vector_store.client.scroll(
                    collection_name=COLLECTION_NAME,
                    scroll_filter=models.Filter(must=[models.FieldCondition(
                        key="chunker_name",
                        match=models.MatchValue(value=chunker_name))]),
                    limit=256, offset=offset,
                    with_payload=True, with_vectors=False)
                for p in points:
                    payloads[str(p.payload["chunk_id"])] = p.payload
                if offset is None:
                    break
            if not payloads:
                raise RuntimeError(f"No chunks for chunker: {chunker_name}")
            self._indexes[chunker_name] = (
                BM25Index(list(payloads.values())), payloads)
        return self._indexes[chunker_name]

    def search(self, query: str, chunker_name: str,
               top_k: int = 5, metrics: dict | None = None):
        index, payloads = self._load_index(chunker_name)
        candidate_k = max(self.candidate_k, top_k)

        # Dense (همین متد query خالی را هم رد می‌کند)
        dense_points = self.dense.search(
            query, chunker_name, top_k=candidate_k, metrics=metrics)
        dense_ids = [str(p.payload["chunk_id"]) for p in dense_points]

        start = time.perf_counter()
        bm25_ids = index.search(query, candidate_k)
        fused = rrf_fuse([dense_ids, bm25_ids], k=self.rrf_k, top_k=top_k)

        if metrics is not None:
            metrics["bm25_fusion_ms"] = round(
                (time.perf_counter() - start) * 1000, 2)

        # score اینجا امتیاز RRF است، نه Cosine
        return [
            SimpleNamespace(
                payload=payloads[c],
                score=sum(1 / (self.rrf_k + ids.index(c) + 1)
                          for ids in (dense_ids, bm25_ids) if c in ids))
            for c in fused
        ]