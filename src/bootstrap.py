from __future__ import annotations
import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol
from dotenv import load_dotenv
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.reranker import build_reranker, RerankingRetriever

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load environment variables before importing project components.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def load_secret_files() -> None:
    """Load Docker secrets passed as ``<NAME>_FILE`` paths.

    Example: ``GROQ_API_KEY_FILE=/run/secrets/groq_api_key`` sets
    ``GROQ_API_KEY`` when it is not already set. Plain environment
    variables from ``.env`` keep priority.
    """
    for name, path in list(os.environ.items()):
        if not name.endswith("_FILE") or len(name) <= 5:
            continue
        target = name[:-5]
        if os.getenv(target):
            continue
        try:
            value = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value:
            os.environ[target] = value


load_secret_files()


# ============================================================
# PROJECT COMPONENTS
# ============================================================

from src.assistant import Assistant
from src.memory.store import MemoryStore
from src.tool_agent import ToolAgent, execute_tool
from src.api.cache import TTLCache
from src.api.cache_policy import CachingExecutor
from src.rag.answer_cache import RagAnswerCache, prompt_fingerprint
from src.routing.llm_router import LLMRouter
from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import (
    VectorStore,
    DB_PATH,
    COLLECTION_NAME,
)
from src.rag.retriever import Retriever
from src.rag.generator import Generator, SYSTEM_PROMPT


logger = logging.getLogger(__name__)


# ============================================================
# RETRIEVER INTERFACE
# ============================================================

class RetrieverProtocol(Protocol):

    def search(
        self,
        query: str,
        chunker_name: str,
        top_k: int = 5
    ) -> Any:
        ...


# ============================================================
# APPLICATION SETTINGS
# ============================================================

@dataclass(frozen=True)
class AppSettings:

    # Router
    router_model: str = "qwen/qwen3.8-27b"

    # RAG
    top_k: int = 5
    chunker_name: str = "semantic_bge_m3"

    # Retrieval strategy
    retrieval_method: str = "dense"

    @classmethod
    def from_env(cls) -> "AppSettings":

        try:
            top_k = int(os.getenv("RAG_TOP_K", "5"))
        except ValueError as exc:
            raise ValueError(
                "RAG_TOP_K must be an integer."
            ) from exc

        settings = cls(
            router_model=os.getenv(
                "GROQ_ROUTER_MODEL",
                "qwen/qwen3.8-27b"
            ),
            top_k=top_k,
            chunker_name=os.getenv(
                "RAG_CHUNKER_NAME",
                "semantic_bge_m3"
            ),
            retrieval_method=os.getenv(
                "RAG_RETRIEVAL_METHOD",
                "dense"
            ).strip().lower()
        )

        settings.validate()

        return settings

    def validate(self):

        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not self.chunker_name.strip():
            raise ValueError("chunker_name cannot be empty.")

        if not self.router_model.strip():
            raise ValueError("router_model cannot be empty.")


# ============================================================
# COMPONENT FACTORIES
# ============================================================

ComponentFactory = Callable[
    [AppSettings],
    Any
]

RetrieverBuilder = Callable[
    [AppSettings, dict[str, Any]],
    RetrieverProtocol
]


def build_router(settings: AppSettings):

    return LLMRouter(
        model=settings.router_model
    )


def build_embedding_model(settings: AppSettings):

    return EmbeddingModel()


def build_vector_store(settings: AppSettings):

    return VectorStore()


def build_generator(settings: AppSettings):

    return Generator()


def history_llm(prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=os.environ["GEMINI_API_KEY"].strip(),
            timeout=90.0,
            max_retries=2
        )
    response = client.chat.completions.create(
        model=os.environ["GEMINI_MODEL"],
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content or "نتوانستم از روی تاریخچه جواب بدهم."

# ============================================================
# RETRIEVER REGISTRY
# ============================================================

def build_dense_retriever(settings: AppSettings,components: dict[str, Any]):

    return Retriever(
        vector_store=components["vector_store"],
        embedding_model=components["embedding_model"]
    )


RETRIEVER_BUILDERS: dict[str, RetrieverBuilder] = {
    "dense": build_dense_retriever
}


def build_hybrid_retriever(settings: AppSettings, components: dict[str, Any]):
    return HybridRetriever(
        vector_store=components["vector_store"],
        embedding_model=components["embedding_model"]
    )


RETRIEVER_BUILDERS: dict[str, RetrieverBuilder] = {
    "dense": build_dense_retriever,
    "hybrid": build_hybrid_retriever
}


def register_retriever_builder(name: str,builder: RetrieverBuilder,replace: bool = False):
    """
    Register a new retrieval implementation.

    Example:
        register_retriever_builder(
            "hybrid",
            build_hybrid_retriever
        )
    """

    name = name.strip().lower()

    if not name:
        raise ValueError("Retriever name cannot be empty.")

    if name in RETRIEVER_BUILDERS and not replace:
        raise ValueError(
            f"Retriever '{name}' is already registered."
        )

    RETRIEVER_BUILDERS[name] = builder


# ============================================================
# RESOURCE MANAGEMENT
# ============================================================

def close_resources(resources: list[Any]):

    for resource in reversed(resources):

        try:

            closer = getattr(resource, "close", None)

            # Some components expose their client instead.
            if not callable(closer):

                client = getattr(resource, "client", None)

                closer = getattr(client, "close", None)

            if callable(closer):
                closer()

        except Exception:

            logger.exception(
                "Failed to close resource: %s",
                type(resource).__name__
            )


# ============================================================
# APPLICATION CONTAINER
# ============================================================

@dataclass
class AssistantApplication:

    assistant: Assistant
    settings: AppSettings

    cache: TTLCache | None = None

    _resources: list[Any] = field(default_factory=list,repr=False)

    _closed: bool = False

    def close(self):

        if self._closed:
            return

        close_resources(self._resources)

        self._closed = True

        logger.info("Application resources closed.")


# ============================================================
# DATABASE VALIDATION
# ============================================================

def validate_vector_database(store: VectorStore):

    if not DB_PATH.is_dir():

        raise FileNotFoundError(
            f"Qdrant database directory not found: {DB_PATH}"
        )

    if not store.client.collection_exists(COLLECTION_NAME):

        raise RuntimeError(
            f"Qdrant collection not found: {COLLECTION_NAME}"
        )

    collection_info = store.client.get_collection(
        COLLECTION_NAME
    )

    points_count = collection_info.points_count or 0

    if points_count == 0:

        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' is empty. "
            "Check the database path and indexing process."
        )

    logger.info(
        "Qdrant connected successfully. Collection=%s, Points=%s",
        COLLECTION_NAME,
        points_count
    )


# ============================================================
# APPLICATION BUILDER
# ============================================================

def build_application(

    settings: AppSettings | None = None,

    *,

    router_factory: ComponentFactory | None = None,

    embedding_factory: ComponentFactory | None = None,

    vector_store_factory: ComponentFactory | None = None,

    generator_factory: ComponentFactory | None = None,

    retriever_builder: RetrieverBuilder | None = None

) -> AssistantApplication:
    """
    Build the complete assistant application.

    Components are constructed here and injected into Assistant.

    This keeps Assistant independent from concrete implementations.
    """

    settings = settings or AppSettings.from_env()

    settings.validate()

    logger.info("Building Zarvan AI application...")

    # Resolve selected retrieval implementation.
    if retriever_builder is None:

        retriever_builder = RETRIEVER_BUILDERS.get(
            settings.retrieval_method
        )

    if retriever_builder is None:

        available = list(RETRIEVER_BUILDERS.keys())

        raise ValueError(
            f"Unknown retrieval method: "
            f"{settings.retrieval_method}. "
            f"Available methods: {available}"
        )

    resources = []

    try:

        # ----------------------------------------------------
        # 1. Vector Database
        # ----------------------------------------------------

        if not DB_PATH.is_dir():

            raise FileNotFoundError(
                f"Qdrant directory does not exist: {DB_PATH}. "
                "Correct DB_PATH in src/rag/vector_store.py."
            )

        store_factory = (
            vector_store_factory
            or build_vector_store
        )

        vector_store = store_factory(settings)

        resources.append(vector_store)

        validate_vector_database(vector_store)

        # ----------------------------------------------------
        # 2. Embedding Model
        # ----------------------------------------------------

        embedding_factory = (
            embedding_factory
            or build_embedding_model
        )

        embedding_model = embedding_factory(settings)

        resources.append(embedding_model)

        # ----------------------------------------------------
        # 3. Router
        # ----------------------------------------------------

        router_factory = (
            router_factory
            or build_router
        )

        router = router_factory(settings)

        resources.append(router)

        # ----------------------------------------------------
        # 4. Generator
        # ----------------------------------------------------

        generator_factory = (
            generator_factory
            or build_generator
        )

        generator = generator_factory(settings)

        resources.append(generator)

        # ----------------------------------------------------
        # 5. Retriever
        # ----------------------------------------------------

        components = {
            "vector_store": vector_store,
            "embedding_model": embedding_model
        }

        retriever = retriever_builder(
            settings,
            components
        )

        reranker = build_reranker(os.getenv("RAG_RERANKER", "none"))
        if reranker:
            retriever = RerankingRetriever(retriever, reranker)


        if not callable(getattr(retriever, "search", None)):

            raise TypeError(
                "Retriever must implement a callable search() method."
            )

        # ----------------------------------------------------
        # 6. Assistant / Orchestrator
        # ----------------------------------------------------

        cache = TTLCache()
        answer_cache = RagAnswerCache(cache, {
            "model": os.getenv("GEMINI_MODEL"),
            "prompt": prompt_fingerprint(SYSTEM_PROMPT),
            "retrieval": settings.retrieval_method,
            "reranker": os.getenv("RAG_RERANKER", "none"),
            "chunker": settings.chunker_name,
            "top_k": settings.top_k,
        })

        assistant = Assistant(

            router=router,

            retriever=retriever,

            generator=generator,

            top_k=settings.top_k,

            chunker_name=settings.chunker_name,

            tool_agent=ToolAgent(executor=CachingExecutor(execute_tool, cache)),

            answer_cache=answer_cache,

            memory=MemoryStore(PROJECT_ROOT / "data" / "memory.db"),

            history_llm=history_llm
        )

        logger.info(
            "Application built successfully."
        )

        logger.info(
            "Router model: %s",
            settings.router_model
        )

        logger.info(
            "Retrieval method: %s",
            settings.retrieval_method
        )

        logger.info(
            "Chunker: %s",
            settings.chunker_name
        )

        logger.info(
            "Top-K: %s",
            settings.top_k
        )

        return AssistantApplication(

            assistant=assistant,

            settings=settings,

            cache=cache,

            _resources=resources
        )

    except Exception:

        close_resources(resources)

        logger.exception(
            "Application initialization failed."
        )

        raise