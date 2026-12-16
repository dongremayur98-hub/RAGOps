# 0017. Tables as assets and Markdown chunks, in a collection of their own

- **Status:** Accepted
- **Date:** 2026-12-16
- **Builds on:** [ADR-0016](0016-multimodal-assets-and-vision-ocr.md) (assets and chunk kinds), [ADR-0006](0006-pdf-parser-pymupdf.md) (PyMuPDF)

## Context
M6.2: answer from tables, with page and asset references. A table's text is already in the page's text layer, but read line by line, so a cell loses its row and column ("$1,100" no longer says which car value it belongs to). The blueprint names PyMuPDF table detection, Markdown table chunks with caption and page, Docling only if quality is insufficient, and a table golden subset.

Facts checked on 2026-12-16 (Context7, and a run on the corpus pages the 4 table golden items cite):
- PyMuPDF 2.2: `Page.find_tables().tables`; a `Table` has `bbox`, `col_count`, `extract()` (cell texts, `None` for empty) and `header` (`names`, `bbox`, `external`: when false, the header is the table's first row).
- All 4 golden table pages are found. Headers are imperfect: a title row spanning the columns, or a two-line header, can land in the header or the first row, but every cell's text is kept.
- The line just above a table is often the end of the previous paragraph; the real caption ("Table 3-1. Annual Lease Value Table") is the nearest line starting with "Table".
- Detection takes 0.2 to 1 second a page: 10 to 60 seconds for a corpus document.

## Decision
- **`pdf_parser.find_tables`** returns RAGOps' own `PageTable` (page, bbox, header, body rows, caption). A table needs 2 columns and one non-empty body row. A page the finder can't read is skipped (its text was read already). The caption is the nearest line above the table (and its header) that starts like a caption (Table, Figure, Chart, Exhibit, Worksheet, Schedule), else the nearest line unless it ends like a sentence, else none.
- **Each table is a `table` asset**: its Markdown (built by our code from the cells, pipes escaped, cleaned like page text), the caption as its description, a picture of it (`page_image_dpi`), and `produced_by` = `pymupdf-2.2 find_tables`.
- **Table chunks** (`chunking.table_chunks`) come after the page's text chunks, numbered on from them (`{version}:{page}:{n}`), so chunk ids stay deterministic and chunks never cross a page. A table longer than `chunk_size_tokens` is split between rows, and every piece starts with the caption and the header, so each piece can be read alone. Their kind is `table`, with the asset's id.
- **Off by default** (`extract_tables`). With it on, the parser record gets `+tables` and **the chunker id gets `-tables`**, so table chunks live in their own collection (`chunks__…__sentence-512-64-tables`). Unlike OCR, tables add chunks to pages that already have text chunks, so the same document has a different set of chunks with and without them, and the two must not share a collection.
- **Reindexing builds the experiment**: `scripts/reindex.py --config eval/configs/tables.toml` finds each version's tables once, stores them as its table assets (only that kind is replaced, so page images stay), and embeds only what the cache lacks. Table golden subset: `eval/datasets/golden_tables_v1.jsonl` (the 4 `table` items); `tables-text-only.toml` against `tables.toml` decides whether it goes on.

## Alternatives considered
- **Docling** (layout and TableFormer models): better on borderless and merged-cell tables, but PyTorch-based, which the 8 GB machine rules out unless the PyMuPDF result is insufficient.
- **PyMuPDF's `Table.to_markdown()`:** fills empty cells from their neighbors and puts `<br>` in multi-line cells. Our own Markdown keeps cells as found and lets a long table be split between rows with the header repeated.
- **Gemini vision on table pictures:** better on complex layouts, but one paid call per table where local detection is free; kept for M6.3's figures and charts.
- **Replacing the table's lines in the page text:** removes duplication, but detection errors would then lose text; keeping both is safer, and the table chunk is the one that keeps rows and columns.
- **Same collection as text-only chunks:** no re-embedding, but a document's chunk set would depend on a setting that the collection name doesn't record.

## Consequences
- Table cells are retrievable with their row and header in one chunk, and citations point at the table's asset (thumbnail in M6.4).
- Ingestion with tables is slower (about half a second a page) and adds table chunks to embed (each table at least once, long tables in several pieces).
- A borderless table without ruling lines may not be found; its text still comes through the page's text chunks.

## Revisit when
- The table subset shows no gain over text-only: leave it off.
- Tables are missed or garbled often enough to matter: evaluate Docling or vision for table pages.
- The table subset grows past a handful of items: tune the caption rule and the split size on `dev`.
