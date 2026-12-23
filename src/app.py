import logging
import time
from src.bootstrap import build_application


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(

    level=logging.INFO,

    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    )
)

logger = logging.getLogger(__name__)


# ============================================================
# DISPLAY HELPERS
# ============================================================

def display_sources(title, sources):

    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)

    if not sources:

        print("No sources.")

        return

    for index, source in enumerate(sources, start=1):

        print(f"\nSource {index}")

        print(
            "Title:",
            source.get("source_title")
        )

        print(
            "Source ID:",
            source.get("source_id")
        )

        print(
            "Chunk ID:",
            source.get("chunk_id")
        )

        print(
            "Section:",
            source.get("section_path")
        )

        if source.get("citation"):

            print(
                "Citation:",
                f"[{source['citation']}]"
            )


# ============================================================
# RESPONSE DISPLAY
# ============================================================

def display_response(result, total_latency_ms):

    print("\n" + "=" * 60)
    print("ASSISTANT RESPONSE")
    print("=" * 60)

    print("Route:", result.route)

    print("\nAnswer:\n")

    print(result.answer)

    display_sources("RETRIEVED SOURCES",result.retrieved_sources)
    display_sources("CITED SOURCES",result.cited_sources)

    if result.unknown_citations:
        print("\nWARNING: Unknown citations")
        print(result.unknown_citations)

    print(f"\nTrace ID: {result.trace_id}")
    print(f"Router latency: {result.latency_ms:.2f} ms")
    print(f"Total latency: {result.total_latency_ms:.2f} ms")

    print("\nStage Latencies:")

    for stage, latency in result.stage_latencies_ms.items():
        print(f"  {stage}: {latency:.2f} ms")

    if result.usage:
        print("\nToken Usage:")
        print(result.usage)

    if result.finish_reason:
        print(f"Finish Reason: {result.finish_reason}")
# ============================================================
# CHAT LOOP
# ============================================================

def run_chat(assistant):

    print("\n" + "=" * 60)

    print("ZARVAN AI")

    print("Persian Gold & Currency Market Assistant")

    print("=" * 60)

    print("\nType your question.")

    print("Type 'exit' or 'quit' to stop.")

    while True:

        try:

            user_message = input(
                "\nYou: "
            ).strip()

        except EOFError:

            print("\nInput stream closed.")

            break

        if not user_message:

            continue

        if user_message.lower() in {
            "exit",
            "quit",
            ":q",
            "خروج"
        }:

            print("\nGoodbye!")

            break

        try:

            started = time.perf_counter()

            result = assistant.process(
                user_message
            )

            total_latency_ms = (
                time.perf_counter() - started
            ) * 1000

            display_response(
                result,
                total_latency_ms
            )

        except Exception as exc:

            logger.exception(
                "Request processing failed."
            )

            print(
                f"\nخطا در پردازش درخواست: {exc}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    application = None

    try:

        # Build the complete application only once.
        application = build_application()

        # Reuse the same components for every request.
        run_chat(
            application.assistant
        )

    except KeyboardInterrupt:

        print("\nApplication interrupted.")

    except Exception:

        logger.exception(
            "Application startup failed."
        )

        return 1

    finally:

        if application is not None:

            application.close()

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
