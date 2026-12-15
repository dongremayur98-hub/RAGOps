"""Tests for ragops.ingestion.chunking: page-bounded chunks with stable ids and full metadata."""

from ragops.ingestion.chunking import chunk_pages, chunker_id
from ragops.models import PageText

DOCUMENT_ID = "doc-1"
FILENAME = "leave.pdf"
TITLE = "Leave Policy"


# Builds PageText objects numbered from 1, the way the parser returns them.
def make_pages(*texts):
    pages = []
    for index, text in enumerate(texts):
        pages.append(PageText(page_number=index + 1, text=text))
    return pages


# Chunks a list of pages with the test document's metadata.
def chunk(pages, chunk_size=512, chunk_overlap=64):
    return chunk_pages(
        document_id=DOCUMENT_ID,
        filename=FILENAME,
        title=TITLE,
        pages=pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


# Ids are {document_id}:{page}:{n} and identical on every run, so re-ingesting overwrites
# the same chunks instead of adding duplicates.
def test_chunk_ids_follow_the_pattern_and_are_stable():
    pages = make_pages("First page text.", "Second page text.")

    first_run_ids = [chunk.id for chunk in chunk(pages)]
    second_run_ids = [chunk.id for chunk in chunk(pages)]

    assert first_run_ids == second_run_ids
    assert first_run_ids == ["doc-1:1:0", "doc-1:2:0"]


# No chunk spans two pages: each chunk's text comes from the page it claims to be on.
def test_every_chunk_text_comes_from_its_own_page():
    pages = make_pages("Alpha text on page one.", "Beta text on page two.")

    for each_chunk in chunk(pages):
        assert each_chunk.text in pages[each_chunk.page_number - 1].text


# A page longer than the chunk size is split into several chunks, numbered 0, 1, 2, ...
def test_long_page_gives_several_numbered_chunks():
    sentences = []
    for number in range(60):
        sentences.append(f"Sentence number {number} is here.")
    pages = make_pages(" ".join(sentences))

    chunks = chunk(pages, chunk_size=40, chunk_overlap=5)

    assert len(chunks) > 1
    assert [each_chunk.chunk_index for each_chunk in chunks] == list(range(len(chunks)))


# Resolves the blueprint's open question (§1.7): document metadata reaches every chunk,
# because our own code copies it, not LlamaIndex.
def test_document_metadata_is_on_every_chunk():
    pages = make_pages("Page one.", "Page two.", "Page three.")

    for each_chunk in chunk(pages):
        assert each_chunk.document_id == DOCUMENT_ID
        assert each_chunk.filename == FILENAME
        assert each_chunk.title == TITLE


# Empty pages (blank, or scanned with no text layer) give no chunks, and the pages after
# them keep their real page numbers.
def test_empty_pages_give_no_chunks_and_keep_numbering():
    pages = make_pages("Text one.", "", "  \n ", "Text four.")

    page_numbers = [each_chunk.page_number for each_chunk in chunk(pages)]

    assert page_numbers == [1, 4]


# The chunker id names the chunking setup; it goes into the registry and the collection name.
def test_chunker_id():
    assert chunker_id(512, 64) == "sentence-512-64"


def test_chunker_id_names_the_kind():
    assert chunker_id(512, 64, "markdown") == "markdown-512-64"


def markdown_page(page_number, text):
    from ragops.models import PageText

    return PageText(page_number=page_number, text=text)


# Each heading starts its own chunk, so a chunk never mixes two sections.
def test_markdown_chunker_splits_at_headings():
    page = markdown_page(
        3,
        "# Annual Leave\n\nEmployees accrue leave monthly.\n\n## Sick Leave\n\nTen paid days.",
    )

    chunks = chunk_pages("doc", "a.pdf", "A", [page], 512, 64, "markdown")

    assert [chunk.text for chunk in chunks] == [
        "# Annual Leave\n\nEmployees accrue leave monthly.",
        "## Sick Leave\n\nTen paid days.",
    ]
    assert [chunk.id for chunk in chunks] == ["doc:3:0", "doc:3:1"]


# A section longer than the chunk size is still split, by sentences.
def test_markdown_chunker_splits_long_sections():
    sentence = "Employees accrue annual leave every month of the year. "
    page = markdown_page(1, "# Leave\n\n" + sentence * 80)

    chunks = chunk_pages("doc", "a.pdf", "A", [page], 128, 16, "markdown")

    assert len(chunks) > 1
    assert chunks[0].text.startswith("# Leave")
    assert {chunk.page_number for chunk in chunks} == {1}
