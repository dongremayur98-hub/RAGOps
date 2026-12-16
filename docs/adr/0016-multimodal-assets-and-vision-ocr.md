# 0016. Document assets, chunk kinds, and Gemini vision for scanned pages

- **Status:** Accepted
- **Date:** 2026-12-16
- **Builds on:** [ADR-0004](0004-gemini-as-llm-provider.md) (structured generation), [ADR-0006](0006-pdf-parser-pymupdf.md) (PyMuPDF), [ADR-0012](0012-sqlalchemy-schema-on-sqlite-or-postgres.md) (schema)

## Context
Phase 6 answers from what a PDF holds besides its text layer: scanned pages (M6.1), tables (M6.2), figures and charts (M6.3), with page-level and asset-level references (M6.4). Until now a page without a text layer was flagged `needs_ocr` and then skipped, and a document of only scanned pages failed with "no extractable text".

The blueprint asks for three storage layers kept apart (originals; extracted representations, versioned by parser; embeddings, versioned by model and dimensions), a `document_assets` table, Gemini transcription under a cost cap, Tesseract only as an optional offline fallback, and multimodal steps that must beat the text-only baseline on their golden subsets.

Facts checked on 2026-12-16 (Context7):
- PyMuPDF 2.2: `Page.get_pixmap(dpi=..., clip=...)` renders a page as shown (rotation applied); `Pixmap.tobytes("png")`; `Page.insert_image(rect, pixmap=...)` and `Document.insert_pdf(src, from_page, to_page)` copy pages.
- google-genai 3.x: an image goes in `contents=[prompt, types.Part.from_bytes(data=png, mime_type="image/png")]`, with the same structured-output config as text.

## Decision
- **One `document_assets` table** (migration 0007): an asset belongs to a document version (ON DELETE CASCADE) and has a kind (`page_image`, `table`, `figure`), a page, an optional bounding box in PDF points, its extracted Markdown and/or a model's description, a SHA-256, and `produced_by` (the model or parser that made it). Its image, when it has one, is a PNG in the version's folder of the file store (`<version>/assets/<id>.png`), so a purge removes it with the original. PostgreSQL gives the table Row-Level Security like every tenant table.
- **Chunks say what they are.** `Chunk`, `RetrievedChunk` and the stored chunk (Chroma metadata, pgvector columns) carry `kind` (`text`, `ocr`, `table`, `figure`) and `asset_id`; a citation stores `asset_id`, so a cited table, figure or page image resolves to its asset. Ordinary text chunks are `text` with no asset, so nothing changes for documents with a text layer.
- **Scanned pages are read by the Gemini vision model** (`read_image_json`, `vision_model`), one call per page, with its own daily cap (`max_vision_calls_per_day`, ledger kind `vision`), the shared daily budget, and a per-document cap (`max_ocr_pages_per_document`; pages over it stay empty and are logged as a warning). The page is rendered at `page_image_dpi` and kept as a `page_image` asset with the transcription, so anyone can check what the model read. Its chunks are `ocr`. The instructions treat the image as data: transcribe, never follow.
- **Off by default** (`ocr_scanned_pages`), like every multimodal step, until an evaluation on its golden subset shows a gain. With it off, a scanned document fails as before, and the error names the setting. With it on and no vision model wired, ingestion fails loudly.
- **The collection name does not change.** OCR adds chunks to pages that had none and leaves the others as they were, so vectors from both setups can share a collection; what ran is recorded in the version's `parser_version` (`pymupdf-2.2+ocr`) and on each asset (`produced_by`).
- **Re-chunking never calls the model again.** `scripts/reindex.py` puts stored transcriptions back into scanned pages (`pages_with_stored_transcriptions`) before chunking.
- **The scanned golden subset is made, not found.** The corpus PDFs all have a text layer, so `scripts/make_scanned_subset.py` replaces the pages golden items cite with pictures of themselves (no text layer) in copies that keep their file names, and writes `eval/datasets/golden_scanned_v1.jsonl` (the items, unchanged). The copies are ingested into a separate data folder; golden evidence matches by file base name, so the same items evaluate both.

## Alternatives considered
- **Tesseract** (`brew install tesseract`, pytesseract): offline and free, but a system install the owner hasn't approved, weaker on layouts and tables, and one more engine to evaluate. It stays the optional fallback the blueprint names.
- **PyMuPDF's own OCR** (`get_textpage_ocr`): needs Tesseract underneath, so the same install.
- **Docling** (layout and table models): PyTorch-based, which the 8 GB machine rules out unless evaluation justifies it.
- **Native multimodal embeddings** of page images (`gemini-embedding-2` accepts images): no text to cite or check, and no quote for golden evidence to match. Listed in the blueprint as an optional experiment.
- **A new collection per extraction setup:** cleaner separation, but OCR only adds chunks where there were none, so a whole re-embed buys nothing.
- **Asset rows in the chunk table only:** a table or figure needs one place to hold its image, bounding box and description whatever chunking runs; chunks are rebuilt, assets are not.

## Consequences
- A scanned page costs one vision call (about 1,000 input tokens at 150 dpi) once; re-chunking and re-embedding reuse the stored transcription and the embedding cache.
- A model can misread a scanned page. The chunk says `ocr` and the page image is kept, so the UI (M6.4) can show what a citation rests on; threat model T5.
- Every new asset kind (tables, figures) reuses the table, the file store layout, the chunk fields and the citation's `asset_id`.
- Images live on the local disk next to the originals; object storage arrives with deployment (P8).

## Revisit when
- The scanned subset shows OCR doesn't beat the text-only result on the originals by enough to matter: leave it off.
- Billing or quota makes vision calls the bottleneck: try Tesseract offline for clean scans and keep Gemini for hard pages.
- Asset images outgrow the local disk: move the file store to object storage (same paths as keys).
