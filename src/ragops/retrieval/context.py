"""Context expansion (M3.4): widen each retrieved chunk with its neighbors on the same page.

A chunk cut in the middle of a list or a table can miss the line that answers the question.
With context_expansion = "neighbors", the chunk sent to the model holds the chunks just
before and after it on its page (chunk_index - 1 and + 1). Neighbors never cross the page,
so the page citation stays exact, and a neighbor that is already in the context (retrieved
itself, or added for an earlier chunk) is not repeated.
"""

from collections.abc import Callable
from dataclasses import replace

from ragops.models import Chunk, RetrievedChunk, version_id_of


# The id of a chunk on the same page of the same version, at another position. Chunk ids
# start with the version id, which differs from the document id from the second version on.
def _chunk_id(chunk: RetrievedChunk, chunk_index: int) -> str:
    return f"{version_id_of(chunk.chunk_id)}:{chunk.page_number}:{chunk_index}"


# Returns the retrieved chunks, best first as before, each with its neighbors' text added in
# page order. get_chunks fetches chunks by id (VectorIndex.get_chunks); missing ids are fine.
def expand_with_neighbors(
    retrieved: list[RetrievedChunk], get_chunks: Callable[[list[str]], list[Chunk]]
) -> list[RetrievedChunk]:
    used_ids = {chunk.chunk_id for chunk in retrieved}
    wanted = set()
    for chunk in retrieved:
        for index in (chunk.chunk_index - 1, chunk.chunk_index + 1):
            if index >= 0 and _chunk_id(chunk, index) not in used_ids:
                wanted.add(_chunk_id(chunk, index))
    found = {}
    if wanted:
        for neighbor in get_chunks(sorted(wanted)):
            found[neighbor.id] = neighbor

    expanded = []
    for chunk in retrieved:
        parts = []
        for index in (chunk.chunk_index - 1, chunk.chunk_index, chunk.chunk_index + 1):
            if index == chunk.chunk_index:
                parts.append(chunk.text)
                continue
            neighbor_id = _chunk_id(chunk, index)
            if neighbor_id in used_ids or neighbor_id not in found:
                continue
            used_ids.add(neighbor_id)
            parts.append(found[neighbor_id].text)
        expanded.append(replace(chunk, text="\n".join(parts)))
    return expanded
