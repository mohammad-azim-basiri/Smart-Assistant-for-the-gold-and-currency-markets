from src.rag.embedding import EmbeddingModel


embedding_model = EmbeddingModel()

texts = [
    "طلای ۱۸ عیار از ترکیب طلا با فلزات دیگر ساخته می‌شود.",
    "قیمت ارز در بازار تحت تأثیر عوامل اقتصادی قرار دارد."
]

vectors = embedding_model.encode(texts)

print("Number of vectors:", len(vectors))
print("Vector dimension:", vectors.shape[1])
print("First vector sample:", vectors[0][:10])
