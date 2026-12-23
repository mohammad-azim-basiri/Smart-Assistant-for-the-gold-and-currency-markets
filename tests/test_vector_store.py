from src.rag.vector_store import VectorStore

store = VectorStore()

print(
    store.client.get_collection("gold_market_chunks")
)

store.close()
