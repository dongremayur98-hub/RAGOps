"""Splits cleaned pages into chunks small enough to embed, one page at a time.

This module and retrieval/keyword.py are the only ones that import LlamaIndex (ADR-0001).
It uses SentenceSplitter.split_text, which takes a string and returns strings, and (for the
"markdown" chunker) MarkdownNodeParser, whose nodes are turned back into strings here.
We build RAGOps' own Chunk objects from those strings, so no LlamaIndex object ever leaves
this module, and the document's metadata reaches every chunk because our own loop copies
it there.
"""

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

from ragops.models import Chunk, PageText


# Names the chunking setup, for example "sentence-512-64" or "markdown-512-64". It is stored
# with each document and becomes part of the vector collection name, so chunks from
# different setups never mix.
def chunker_id(chunk_size: int, chunk_overlap: int, kind: str = "sentence") -> str:
    return f"{kind}-{chunk_size}-{chunk_overlap}"


# Splits one page of Markdown at its headings, then splits any section still longer than
# chunk_size by sentences. A section's heading stays at the start of its first chunk.
def _markdown_sections(text: str, splitter: SentenceSplitter) -> list[str]:
    pieces = []
    nodes = MarkdownNodeParser().get_nodes_from_documents([Document(text=text)])
    for node in nodes:
        section_text = node.get_content().strip()
        if section_text:
            pieces.extend(splitter.split_text(section_text))
    return pieces


# Turns a document's cleaned pages into chunks. Each page is split on its own, so a chunk
# never spans two pages and its page citation is exact. Empty pages produce no chunks.
# kind "markdown" expects Markdown pages (pdf_parser.parse_pdf_markdown) and splits at
# headings first; "sentence" splits plain text by sentences. Chunk ids start with version_id
# (default: the document id, which is also its first version's id).
def chunk_pages(
    document_id: str,
    filename: str,
    title: str,
    pages: list[PageText],
    chunk_size: int,
    chunk_overlap: int,
    kind: str = "sentence",
    version_id: str | None = None,
) -> list[Chunk]:
    # Sizes are counted with the splitter's own tokenizer (tiktoken "cl100k"), not Gemini's.
    # The two differ slightly, which is fine for deciding where to cut.
    # Cleaning (M1.1) leaves at most one blank line in a row, so a paragraph break is "\n\n";
    # the library default "\n\n\n" would never be found.
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        paragraph_separator="\n\n",
    )

    chunks = []
    for page in pages:
        if not page.text.strip():
            continue  # split_text("") would return one empty chunk
        if kind == "markdown":
            pieces = _markdown_sections(page.text, splitter)
        else:
            pieces = splitter.split_text(page.text)
        for chunk_index, text in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{version_id or document_id}:{page.page_number}:{chunk_index}",
                    document_id=document_id,
                    filename=filename,
                    title=title,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=text,
                )
            )
    return chunks
