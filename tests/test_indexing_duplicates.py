from collections import Counter, defaultdict

from qdrant_client import models

from src.rag.indexer import (
    CHUNK_FILES,
    DATA_DIR,
    load_chunks,
    make_point_id,
)

from src.rag.vector_store import VectorStore, COLLECTION_NAME


all_point_ids = []
global_occurrences = defaultdict(list)

print("=== JSONL DUPLICATE CHECK ===")

for filename in CHUNK_FILES:

    file_path = DATA_DIR / filename
    records = load_chunks(file_path)

    point_ids = [
        make_point_id(record, chunker_name)
        for record, chunker_name in records
    ]

    counts = Counter(point_ids)

    duplicates = {
        point_id: count
        for point_id, count in counts.items()
        if count > 1
    }

    print(f"\nFile: {filename}")
    print(f"Total records: {len(records)}")
    print(f"Unique point IDs: {len(counts)}")
    print(f"Duplicate occurrences: {len(records) - len(counts)}")

    for (record, chunker_name), point_id in zip(records, point_ids):

        global_occurrences[point_id].append({
            "file": filename,
            "chunker": chunker_name,
            "document_id": record.get("document_id"),
            "chunk_id": record.get("chunk_id"),
        })

    all_point_ids.extend(point_ids)


global_duplicates = {
    point_id: occurrences
    for point_id, occurrences in global_occurrences.items()
    if len(occurrences) > 1
}

print("\n=== GLOBAL CHECK ===")
print(f"Total records: {len(all_point_ids)}")
print(f"Unique point IDs: {len(set(all_point_ids))}")
print(f"Duplicate occurrences: {len(all_point_ids) - len(set(all_point_ids))}")

print("\n=== DUPLICATE DETAILS ===")

for point_id, occurrences in list(global_duplicates.items())[:10]:
    print(f"\nPoint ID: {point_id}")

    for item in occurrences:
        print(item)


print("\n=== QDRANT CHECK ===")

store = VectorStore()

try:
    info = store.client.get_collection(COLLECTION_NAME)

    print(f"Qdrant total points: {info.points_count}")

    chunker_names = {
        item["chunker"]
        for occurrences in global_occurrences.values()
        for item in occurrences
    }

    for name in sorted(chunker_names):

        result = store.client.count(
            collection_name=COLLECTION_NAME,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunker_name",
                        match=models.MatchValue(value=name)
                    )
                ]
            ),
            exact=True
        )

        print(f"{name}: {result.count} points")

finally:
    store.close()
