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
