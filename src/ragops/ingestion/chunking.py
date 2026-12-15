"""Splits cleaned pages into chunks small enough to embed, one page at a time.

This is the only module that imports LlamaIndex (ADR-0001), and it uses just one function:
SentenceSplitter.split_text, which takes a string and returns strings. We build RAGOps' own
Chunk objects from those strings, so no LlamaIndex object ever leaves this module, and the
document's metadata reaches every chunk because our own loop copies it there.
"""

from llama_index.core.node_parser import SentenceSplitter

from ragops.models import Chunk, PageText


# Names the chunking setup, for example "sentence-512-64". It is stored with each document
# and becomes part of the vector collection name, so chunks from different setups never mix.
def chunker_id(chunk_size: int, chunk_overlap: int) -> str:
    return f"sentence-{chunk_size}-{chunk_overlap}"


# Turns a document's cleaned pages into chunks. Each page is split on its own, so a chunk
# never spans two pages and its page citation is exact. Empty pages produce no chunks.
def chunk_pages(
    document_id: str,
    filename: str,
    title: str,
    pages: list[PageText],
    chunk_size: int,
    chunk_overlap: int,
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
        for chunk_index, text in enumerate(splitter.split_text(page.text)):
            chunks.append(
                Chunk(
                    id=f"{document_id}:{page.page_number}:{chunk_index}",
                    document_id=document_id,
                    filename=filename,
                    title=title,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=text,
                )
            )
    return chunks
