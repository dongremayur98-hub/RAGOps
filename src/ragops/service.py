"""RagService, the use-case layer, and build_service, the one place the real parts are wired.

The UI and the scripts call RagService and never the modules behind it. Its parts arrive as
constructor arguments, so tests can pass fakes (for example a FakeEmbedder for Gemini).
M1.3 adds ingest; M1.4 adds ask, list and delete.
"""

from collections.abc import Callable
from pathlib import Path

from ragops.config import Settings
from ragops.ingestion.chunking import chunker_id
from ragops.ingestion.pipeline import ingest_file
from ragops.models import Chunk, IngestionResult
from ragops.providers.gemini import GeminiProvider, build_client
from ragops.storage.document_registry import DocumentRegistry
from ragops.storage.file_store import FileStore
from ragops.storage.usage_ledger import UsageLedger
from ragops.storage.vector_index import VectorIndex, collection_name


class RagService:
    """Ingests documents (and, from M1.4, answers questions about them)."""

    # Keyword-only arguments, so two parts can't be swapped by accident.
    def __init__(
        self,
        *,
        settings: Settings,
        embed_documents: Callable[[list[Chunk]], list[list[float]]],
        vector_index: VectorIndex,
        registry: DocumentRegistry,
        file_store: FileStore,
        usage_ledger: UsageLedger,
    ):
        self.settings = settings
        self.embed_documents = embed_documents
        self.vector_index = vector_index
        self.registry = registry
        self.file_store = file_store
        # Scripts and the UI read today's spend from it.
        self.usage_ledger = usage_ledger

    # Ingests one uploaded file; see ingestion/pipeline.py for the stages.
    def ingest(self, path: Path, original_filename: str) -> IngestionResult:
        return ingest_file(
            path,
            original_filename,
            settings=self.settings,
            registry=self.registry,
            file_store=self.file_store,
            vector_index=self.vector_index,
            embed_documents=self.embed_documents,
        )


# Creates the real parts, each with its own file or folder under settings.data_dir.
def build_service(settings: Settings) -> RagService:
    data_dir = settings.data_dir
    usage_ledger = UsageLedger(data_dir / "usage.sqlite3")
    provider = GeminiProvider(build_client(settings), settings, usage_ledger)
    name = collection_name(
        settings.embedding_model,
        settings.embedding_dimensions,
        chunker_id(settings.chunk_size_tokens, settings.chunk_overlap_tokens),
    )
    return RagService(
        settings=settings,
        embed_documents=provider.embed_documents,
        vector_index=VectorIndex(data_dir / "chroma", name),
        registry=DocumentRegistry(data_dir / "registry.sqlite3"),
        file_store=FileStore(data_dir / "files"),
        usage_ledger=usage_ledger,
    )
