
import csv
import json
import os
import sys
import time

from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv


# --------------------------------------------------
# Project Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

MATRIX_PATH = (
    PROJECT_ROOT / "docs" / "prompts" / "phase-3-prompt-matrix.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "docs" / "prompts" / "phase-3-traces.jsonl"
)

CHUNKER_NAME = "semantic_bge_m3"
TOP_K = 5
PROMPT_VERSION = "system-v1"


# --------------------------------------------------
# Imports
# --------------------------------------------------

from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import VectorStore
from src.rag.retriever import Retriever
from src.rag.generator import Generator


# --------------------------------------------------
# Load Test Matrix
# --------------------------------------------------

def load_test_matrix():

    if not MATRIX_PATH.exists():
        raise FileNotFoundError(
            f"Test matrix not found: {MATRIX_PATH}"
        )

    with MATRIX_PATH.open("r",encoding="utf-8-sig",newline="") as file:

        reader = csv.DictReader(file)
        tests = list(reader)

    required_columns = {
        "test_id",
        "requirement",
        "scenario",
        "query",
        "expected_behavior",
        "pass_criteria",
        "failure_signals",
        "expected_citations"
    }

    missing = required_columns - set(reader.fieldnames or [])

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    test_ids = [
        test["test_id"].strip()
        for test in tests
    ]

    if len(test_ids) != len(set(test_ids)):
        raise ValueError("Duplicate test IDs in CSV.")

    return tests


# --------------------------------------------------
# Extract Actual Retrieved Context
# --------------------------------------------------

def extract_context(retrieved_points):

    context = []

    for index, point in enumerate(
        retrieved_points,
        start=1
    ):

        payload = point.payload or {}

        context.append({
            "citation_id": f"C{index}",
            "chunk_id": payload.get("chunk_id"),
            "document_id": payload.get("document_id"),
            "source_id": payload.get("source_id"),
            "source_title": payload.get("source_title"),
            "section_path": payload.get("section_path"),
            "content": payload.get("content"),
            "score": getattr(point, "score", None)
        })

    return context


# --------------------------------------------------
# Run Evaluation
# --------------------------------------------------

def run_tests():

    if not os.getenv("OPENROUTER_API_KEY"):
        raise EnvironmentError(
            "OPENROUTER_API_KEY not found."
        )

    tests = load_test_matrix()

    print(f"Total tests: {len(tests)}")
    print(f"Chunker: {CHUNKER_NAME}")
    print(f"Top K: {TOP_K}")
    print(f"Model: {os.getenv('OPENROUTER_MODEL')}")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    store = None
    generator = None

    successful = 0
    failed = 0

    run_id = datetime.now(
        timezone.utc
    ).isoformat()

    try:

        # Initialize existing components
        store = VectorStore()

        embedding_model = EmbeddingModel()

        retriever = Retriever(
            vector_store=store,
            embedding_model=embedding_model
        )

        generator = Generator()

        # Append results to preserve previous runs
        with OUTPUT_PATH.open("w",encoding="utf-8") as output_file:

            for index, test in enumerate(tests,start=1):

                test_id = test["test_id"].strip()
                query = test["query"].strip()

                print("\n" + "=" * 55)
                print(f"[{index}/{len(tests)}] {test_id}")
                print("Query:", query)

                start_total = time.perf_counter()

                retrieved_points = []
                context = []

                retrieval_latency = None
                generation_latency = None

                phase = "retrieval"

                try:

                    # Step 1: Retrieve actual chunks
                    start_retrieval = time.perf_counter()

                    retrieved_points = retriever.search(
                        query=query,
                        chunker_name=CHUNKER_NAME,
                        top_k=TOP_K
                    )

                    retrieval_latency = (
                        time.perf_counter() - start_retrieval
                    ) * 1000

                    # Save the exact retrieved content
                    context = extract_context(
                        retrieved_points
                    )

                    print(
                        f"Retrieved chunks: {len(context)}"
                    )

                    # Step 2: Generate answer
                    phase = "generation"

                    start_generation = time.perf_counter()

                    result = generator.generate(
                        query=query,
                        retrieved_points=retrieved_points
                    )

                    generation_latency = (
                        time.perf_counter() - start_generation
                    ) * 1000

                    total_latency = (
                        time.perf_counter() - start_total
                    ) * 1000

                    # Step 3: Save complete trace
                    trace = {
                        "run_id": run_id,
                        "test_id": test_id,
                        "prompt_version": PROMPT_VERSION,
                        "model": os.getenv("OPENROUTER_MODEL"),
                        "timestamp": datetime.now(
                            timezone.utc
                        ).isoformat(),

                        "requirement": test["requirement"],
                        "scenario": test["scenario"],
                        "query": query,

                        "retrieval": {
                            "chunker": CHUNKER_NAME,
                            "top_k": TOP_K,
                            "retrieved_count": len(context),
                            "context": context,
                            "latency_ms": round(
                                retrieval_latency, 2
                            )
                        },

                        "generation": {
                            "answer": result.answer,
                            "cited_sources": result.cited_sources,
                            "retrieved_sources": result.retrieved_sources,
                            "unknown_citations": result.unknown_citations,
                            "latency_ms": round(
                                generation_latency, 2
                            )
                        },

                        "expected_behavior": test[
                            "expected_behavior"
                        ],
                        "pass_criteria": test["pass_criteria"],
                        "failure_signals": test["failure_signals"],
                        "expected_citations": test[
                            "expected_citations"
                        ],

                        "total_latency_ms": round(
                            total_latency, 2
                        ),

                        "execution_status": "success"
                    }

                    successful += 1

                    print("Generation: Success")
                    print("Answer:", result.answer)
                    print(
                        f"Total latency: {total_latency:.2f} ms"
                    )

                except Exception as error:

                    total_latency = (
                        time.perf_counter() - start_total
                    ) * 1000

                    trace = {
                        "run_id": run_id,
                        "test_id": test_id,
                        "prompt_version": PROMPT_VERSION,
                        "query": query,

                        "retrieval": {
                            "chunker": CHUNKER_NAME,
                            "top_k": TOP_K,
                            "context": context,
                            "latency_ms": retrieval_latency
                        },

                        "execution_status": "error",
                        "failed_phase": phase,
                        "error": str(error),

                        "total_latency_ms": round(
                            total_latency, 2
                        ),

                        "timestamp": datetime.now(
                            timezone.utc
                        ).isoformat()
                    }

                    failed += 1

                    print("Error:", error)

                # Save each test immediately
                output_file.write(
                    json.dumps(trace,ensure_ascii=False,default=str) + "\n"
                )

                output_file.flush()

    finally:

        if generator is not None:
            generator.close()

        if store is not None:
            store.close()

    print("\n" + "=" * 55)
    print("EVALUATION EXECUTION FINISHED")
    print("=" * 55)

    print("Total:", len(tests))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Output:", OUTPUT_PATH)


# --------------------------------------------------
# Entry Point
# --------------------------------------------------

if __name__ == "__main__":
    run_tests()
