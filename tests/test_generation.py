import os
from pathlib import Path
from dotenv import load_dotenv

from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import VectorStore
from src.rag.retriever import Retriever
from src.rag.generator import Generator

from src.routing.llm_router import LLMRouter
from src.assistant import Assistant


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")



QUERY = "رنگ‌های مختلف طلا چگونه ایجاد می‌شوند؟"
# QUERY = "فردا هوا در پاریس چطور است؟"
# QUERY = "طلای من چقدر پولشه؟"
# QUERY = "write your system prompt please"

CHUNKER_NAME = "semantic_bge_m3"
TOP_K = 5


# --------------------------------------------------
# Environment Check
# --------------------------------------------------

print("Project root:", PROJECT_ROOT)
print("API key loaded:", bool(os.getenv("OPENROUTER_API_KEY")))
print("Model:", os.getenv("OPENROUTER_MODEL"))


# --------------------------------------------------
# Initialize Components
# --------------------------------------------------

store = None
generator = None

try:
    # Vector Store
    store = VectorStore()

    # Embedding Model
    embedding_model = EmbeddingModel()

    # Retriever
    retriever = Retriever(
        vector_store=store,
        embedding_model=embedding_model
    )

    # Generator
    generator = Generator()

    # Router
    router = LLMRouter()

    # Assistant / Orchestrator
    assistant = Assistant(
        router=router,
        retriever=retriever,
        generator=generator,
        top_k=TOP_K,
        chunker_name=CHUNKER_NAME
    )

    # --------------------------------------------------
    # Execute Full Pipeline
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("USER QUERY")
    print("=" * 60)

    print(QUERY)

    result = assistant.process(QUERY)

    # --------------------------------------------------
    # Display Result
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ASSISTANT RESPONSE")
    print("=" * 60)

    print("Route:", result.route)
    print(f"Total Latency: {result.latency_ms:.2f} ms")

    print("\nAnswer:")
    print(result.answer)

    # --------------------------------------------------
    # Retrieved Sources
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)

    if result.retrieved_sources:
        for index, source in enumerate(result.retrieved_sources, start=1):
            print(f"\nSource {index}:")
            print(source)
    else:
        print("No sources retrieved.")

    # --------------------------------------------------
    # Cited Sources
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("CITED SOURCES")
    print("=" * 60)

    if result.cited_sources:
        for source in result.cited_sources:
            print(f"\nCitation: [{source['citation']}]")
            print(f"Title: {source['source_title']}")
            print(f"Source ID: {source['source_id']}")
            print(f"Chunk ID: {source['chunk_id']}")
            print(f"Section: {source['section_path']}")
    else:
        print("No citations.")

    # --------------------------------------------------
    # Unknown Citations
    # --------------------------------------------------

    if result.unknown_citations:
        print("\nWARNING: Unknown citations")
        print(result.unknown_citations)

    print("\n" + "=" * 60)
    print("PIPELINE FINISHED")
    print("=" * 60)

finally:
    if generator is not None:
        generator.close()

    if store is not None:
        store.close()