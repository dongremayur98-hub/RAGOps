"""Shared test helpers. pytest loads this file itself and offers its fixtures to every test."""

import hashlib
import math
import random

import pymupdf  # tests build their own PDFs; the app reads PDFs only in pdf_parser.py
import pytest


# Gives tests a function that writes a small PDF with known text on known pages, so parsing
# can be checked without any real document or network access.
@pytest.fixture
def make_pdf(tmp_path):
    def make(
        page_texts,
        title=None,
        user_password=None,
        owner_password=None,
        filename="sample.pdf",
    ):
        document = pymupdf.open()
        for page_text in page_texts:
            page = document.new_page()
            page.insert_text((72, 72), page_text)
        if title is not None:
            document.set_metadata({"title": title})

        path = tmp_path / filename
        if user_password is None and owner_password is None:
            document.save(path)
        else:
            # A user password is needed to open the file; an owner password only limits
            # printing or copying, so anyone can still read the text.
            document.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw=owner_password,
                user_pw=user_password,
            )
        document.close()
        return path

    return make


class FakeEmbedder:
    """Stands in for the Gemini embedder: the same text always gets the same unit vector.

    It records the chunk ids of every call, and raises error_to_raise when that is set.
    """

    def __init__(self, dimensions=768):
        self.dimensions = dimensions
        self.calls = []
        self.error_to_raise = None

    def embed_documents(self, chunks):
        chunk_ids = []
        for chunk in chunks:
            chunk_ids.append(chunk.id)
        self.calls.append(chunk_ids)
        if self.error_to_raise is not None:
            raise self.error_to_raise

        vectors = []
        for chunk in chunks:
            # sha256 (unlike hash()) gives the same seed in every run.
            seed = int.from_bytes(hashlib.sha256(chunk.text.encode()).digest()[:8], "big")
            generator = random.Random(seed)
            values = []
            for _ in range(self.dimensions):
                values.append(generator.gauss(0.0, 1.0))
            length = math.sqrt(sum(value * value for value in values))
            vectors.append([value / length for value in values])
        return vectors


# A fresh FakeEmbedder for each test, so tests can count its calls or make it fail.
@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


class FakeLLM:
    """Stands in for Gemini generation: returns a preset answer and records every prompt.

    Set .answer to change what it returns, or .error_to_raise to make it fail. Query
    rewrites (M3.4) return .rewrite (empty by default, which means "keep the question") and
    .alternatives.
    """

    def __init__(self):
        from ragops.generation.answer import ModelAnswer, ModelSentence

        self.answer = ModelAnswer(
            answer_found=True,
            sentences=[ModelSentence(text="Leave accrues every month.", source_ids=["S1"])],
        )
        self.rewrite = ""
        self.alternatives = []
        self.prompts = []
        self.error_to_raise = None

    def generate_json(self, prompt, schema, *, system_instruction):
        from ragops.providers.gemini import GenerationResult
        from ragops.retrieval.query_transform import AlternativeQueries, RewrittenQuestion

        self.prompts.append(prompt)
        if self.error_to_raise is not None:
            raise self.error_to_raise
        value = self.answer
        if schema is RewrittenQuestion:
            value = RewrittenQuestion(question=self.rewrite)
        elif schema is AlternativeQueries:
            value = AlternativeQueries(queries=list(self.alternatives))
        return GenerationResult(value=value, input_tokens=100, output_tokens=20, cost_usd=0.0001)


# A fresh FakeLLM for each test.
@pytest.fixture
def fake_llm():
    return FakeLLM()


# A RagService on a temporary folder with real storage and fake Gemini parts. The fake
# embedder embeds a question like a chunk, so a question equal to a chunk's text finds that
# chunk with similarity 1.0.
@pytest.fixture
def fake_service(tmp_path, fake_embedder, fake_llm):
    from ragops.config import Settings
    from ragops.logging_setup import TraceWriter
    from ragops.models import Chunk
    from ragops.service import RagService
    from ragops.storage.document_registry import DocumentRegistry
    from ragops.storage.file_store import FileStore
    from ragops.storage.usage_ledger import UsageLedger
    from ragops.storage.vector_index import VectorIndex

    def embed_query(question):
        return fake_embedder.embed_documents([Chunk("q", "q", "q", "q", 1, 0, question)])[0]

    return RagService(
        settings=Settings(_env_file=None, gemini_api_key="fake-key", data_dir=tmp_path),
        embed_documents=fake_embedder.embed_documents,
        embed_query=embed_query,
        generate_json=fake_llm.generate_json,
        vector_index=VectorIndex(tmp_path / "chroma", "chunks__test__768__sentence-512-64"),
        registry=DocumentRegistry(tmp_path / "registry.sqlite3"),
        file_store=FileStore(tmp_path / "files"),
        usage_ledger=UsageLedger(tmp_path / "usage.sqlite3"),
        traces=TraceWriter(tmp_path / "traces"),
    )
