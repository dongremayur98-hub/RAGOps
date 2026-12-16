# 0018. Figures found by PyMuPDF, described by Gemini vision, and optionally shown to the answer model

- **Status:** Accepted
- **Date:** 2026-12-16
- **Builds on:** [ADR-0016](0016-multimodal-assets-and-vision-ocr.md) (assets, vision calls), [ADR-0017](0017-tables-as-assets-and-markdown-chunks.md) (asset chunks in their own collection)

## Context
M6.3: answer from figures and charts, through a text chunk linked to the asset (page, bounding box), and optionally attach the original image at answer time. The corpus has charts as embedded pictures (the GAO financial report) and as vector graphics, plus many pictures that carry no information: covers, banners repeated on every page, backgrounds under text.

Facts checked on 2026-12-16 (Context7, and runs on corpus documents):
- PyMuPDF 2.2: `Page.get_image_info(hashes=True)` gives every picture's box and an MD5 `digest` of its content (copies of one picture can have different xrefs); `Page.cluster_drawings()` joins nearby vector paths into rectangles that wrap charts, diagrams, tables and frames.
- On the DOL guide, the same banner appears on every page under a different xref; page backgrounds cover the whole page; small pictures sit under text. The GAO charts are pictures with captions starting "Chart N".
- Separately, while testing M6.2: PyMuPDF's `find_tables` runs its ONNX layout model first, and that model segfaults on page 87 of the OPM leave handbook. A native crash can't be caught in Python and would end the worker.

## Decision
- **`pdf_parser.find_figures`** returns `PageFigure` (page, box, source `image` or `drawing`, caption) for pictures and vector clusters, leaving out:
  - anything under `min_figure_area_ratio` of its page (icons, rules), or over 80% of it (backgrounds and frames);
  - anything whose area is more than 20% covered by words (text boxes, tables, pictures under text; a chart's own labels are in its pixels or few);
  - pictures repeated on more than 3 pages (banners, logos, by content digest);
  - the smaller of two overlapping candidates;
  - pages with almost no text (scans: OCR reads them whole).
  
  Drawn charts get 24 points of padding so their axis labels are in the picture. The caption is the nearest caption-like line below, else above.
- **Each figure is described by the vision model** (`describe_figures`, `FigureDescription`: informative, description), one call each, a picture repeated in the document once, at most `max_figures_per_document` calls per document (the rest logged), under the vision daily cap and the shared budget. The instructions ask for every legible value and forbid guessing; the image and its caption are data.
- **Every figure is stored as a `figure` asset** with its picture; the description (caption first) is stored only when the model calls it informative. Decoration is kept without a description, so it is never described again, and makes no chunk.
- **Figure chunks** (`chunking.figure_chunks`) come after the page's other chunks; a long description is split by sentences. Like tables, they change the chunk set: off by default (`describe_figures`), `+figures` in the parser record and `-figures` in the chunker id.
- **Attaching pictures at answer time** (`attach_figure_images`, off; at most `max_attached_images`): the answer call sends the pictures of the first figure chunks in the context after the prompt, which names their sources and says they are data. Only an asset of the chunk's own document is loaded.
- **Reindexing** describes a version's figures once and stores them (only the figure kind is replaced); a dry run counts the calls instead of making them.
- **Table detection runs in a child process** (`python -I -m ragops.ingestion.pdf_parser tables …`, JSON lines on stdout). When the child dies, the page it was reading is read again without the layout model, and the rest after it; a page that crashes even then is skipped, and each crash is logged. The layout model stays, because without it the finder misses the Annual Lease Value table and finds 47 "tables" in the Constitution.

## Alternatives considered
- **Describing every picture:** simpler, but on the DOL guide most pictures are banners and backgrounds: about 40 calls for a 20-page booklet instead of about 13.
- **Embedding page images natively** (`gemini-embedding-2` takes images): no text to show, cite or match against golden quotes; still an optional experiment.
- **Rendering whole pages for every figure:** the model would describe the page's text too; a crop keeps the description about the figure.
- **multiprocessing for the table child:** it re-imports the calling program's main script under `spawn`, which breaks scripts and apps without a main guard; a plain subprocess of our own module doesn't depend on the caller.
- **Classic table detection only** (`use_layout=False`): no crash, but worse tables (above).

## Consequences
- Charts can be found and cited through their descriptions, and the answer model can read the chart itself when asked.
- Each document with figures costs up to `max_figures_per_document` vision calls once; reindexing and other collections reuse the stored descriptions. Counted locally on 2026-12-16: 154 figures in the 16 corpus PDFs (70 in the DOL employer guide, 0 in three), at most 104 calls with the default cap of 20.
- A described value can be wrong: the chunk says `figure`, and the picture is kept beside it (thumbnails in M6.4); threat model T5.
- Table detection costs a process start per document (about a second) and survives native crashes.

## Revisit when
- A figure golden subset (charts whose answers are only in the picture) shows no gain: leave figures off.
- The filters drop real figures or keep too much decoration on new documents: tune the thresholds on `dev`, or let the model judge more candidates.
- A PyMuPDF release fixes the layout crash: keep the child anyway while the input is untrusted; it costs little.
