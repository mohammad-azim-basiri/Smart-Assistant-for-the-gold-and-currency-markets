from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import VectorStore
from src.rag.retriever import Retriever


QUERY = "رنگ‌های مختلف طلا چگونه ایجاد می‌شوند؟"

CHUNKERS = [
    "fixed_size",
    "semantic_bge_m3",
    "structure_aware"
]


store = VectorStore()

try:
    embedding_model = EmbeddingModel()

    retriever = Retriever(
        vector_store=store,
        embedding_model=embedding_model
    )

    for chunker_name in CHUNKERS:

        print("\n" + "=" * 60)
        print(f"Chunking method: {chunker_name}")
        print("=" * 60)

        results = retriever.search(
            query=QUERY,
            chunker_name=chunker_name,
            top_k=5
        )

        for rank, point in enumerate(results, start=1):

            payload = point.payload or {}

            print(f"\nRank: {rank}")
            print(f"Score: {point.score:.4f}")
            print(f"Title: {payload.get('source_title')}")
            print(f"Chunk ID: {payload.get('chunk_id')}")
            print(f"Source ID: {payload.get('source_id')}")
            print(f"Content: {payload.get('content', '')[:300]}")

finally:
    store.close()
