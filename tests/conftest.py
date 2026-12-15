"""Shared test helpers. pytest loads this file itself and offers its fixtures to every test."""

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
