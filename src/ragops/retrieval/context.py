"""Neighbor expansion: also send the chunks beside each retrieved chunk.

An answer sometimes straddles a chunk boundary, so the hit holds half of it. Chunks never
cross a page, so a neighbor is the chunk with the next or previous index on the same page.
"""

from collections.abc import Callable

from ragops.models import RetrievedChunk


# The ids of the chunks within `window` places of each hit on its page, skipping hits and
# repeats. Ids are "{document_id}:{page}:{index}", so no search is needed to name them.
def neighbor_chunk_ids(retrieved: list[RetrievedChunk], window: int) -> list[str]:
    known_ids = {chunk.chunk_id for chunk in retrieved}
    neighbor_ids = []
    for chunk in retrieved:
        for distance in range(1, window + 1):
            for index in (chunk.chunk_index - distance, chunk.chunk_index + distance):
                if index < 0:
                    continue
                neighbor_id = f"{chunk.document_id}:{chunk.page_number}:{index}"
                if neighbor_id not in known_ids:
                    known_ids.add(neighbor_id)
                    neighbor_ids.append(neighbor_id)
    return neighbor_ids


# The hits, then their neighbors. Neighbors go last so that, when the token budget runs out,
# the hits are kept and the neighbors are the ones dropped. fetch(ids) returns the chunks
# that exist among those ids (a page's last chunk has no next one).
def expand_with_neighbors(
    retrieved: list[RetrievedChunk],
    window: int,
    fetch: Callable[[list[str]], list[RetrievedChunk]],
) -> list[RetrievedChunk]:
    neighbor_ids = neighbor_chunk_ids(retrieved, window) if window > 0 else []
    if not neighbor_ids:
        return retrieved
    found_by_id = {chunk.chunk_id: chunk for chunk in fetch(neighbor_ids)}
    neighbors = [found_by_id[chunk_id] for chunk_id in neighbor_ids if chunk_id in found_by_id]
    return retrieved + neighbors
