# 0006. PyMuPDF as the PDF parser

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
PDF parsing quality limits everything after it: bad text means bad chunks, bad retrieval and wrong citations. Citations need exact page numbers. Later phases need tables (Phase 6), images and figures (Phase 6), and a way to detect scanned pages for OCR.

The project is intended as a portfolio piece: private for now, or public under an AGPL-compatible license.

## Decision
Use **PyMuPDF** (`pymupdf`, version 2.2 at decision time) for PDF text, metadata, tables and images. It is imported only in `ingestion/pdf_parser.py`, which returns RAGOps' own `PageText` objects with 1-based page numbers.

## Alternatives considered
- **pypdfium2** (BSD): fast and permissively licensed, but text only.
- **pypdf:** pure Python, weaker text extraction.
- **pdfplumber:** good for tables, but slow.
- **Docling** (MIT): the best layout understanding, but much heavier. It is the candidate if Phase 6 table quality is insufficient.
- **LlamaParse and Unstructured:** hosted or heavy, and hosted parsing sends documents to another third party.

## Consequences
- **Easier:** speed and quality in one library, with tables, images and OCR hooks for later phases.
- **Harder:**
  - **AGPL-3.0:** if this repo is published, its license must be AGPL-compatible. That fits the portfolio intent but would not fit a closed-source product.
  - Version 2.2 pulls in onnxruntime and a layout model, which costs disk space.

## Revisit when
The license intent changes to closed source, or Phase 6 evaluation shows table or layout quality is insufficient. Because only `pdf_parser.py` imports PyMuPDF, swapping parsers touches one file plus an evaluation run.
