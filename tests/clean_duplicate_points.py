from qdrant_client import models

from src.rag.vector_store import VectorStore, COLLECTION_NAME


store = VectorStore()

try:
    store.client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunker_name",
                        match=models.MatchValue(
                            value="announcement_document"
                        )
                    )
                ]
            )
        ),
        wait=True
    )

    print("Old duplicate points removed.")

    info = store.client.get_collection(COLLECTION_NAME)

    print(f"Remaining points: {info.points_count}")

finally:
    store.close()