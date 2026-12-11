"""Step 3: Semantic Chunking using SBERT sentence-embedding similarity."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List

import numpy as np

from src.step2_clean import CleanedPageRecord
from src.step4_embed import get_sbert_model


@dataclass
class TextChunk:
    chunk_id: str
    page_number: int
    chunk_index: int
    text: str
    sentence_count: int

    @property
    def char_count(self) -> int:
        return len(self.text)


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences while respecting decimal numbers and version strings."""
    # Protect common decimals/version numbers (e.g. 99.99, v3.4, 0.085, stg-mirror)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences: List[str] = []
    for para in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", para)
        for part in parts:
            s = part.strip()
            if s:
                sentences.append(s)
    return sentences


def semantic_chunk_pages(
    pages: List[CleanedPageRecord],
    model_name: str = "all-MiniLM-L6-v2",
    similarity_percentile: float = 25.0,
    min_chunk_chars: int = 220,
    max_chunk_chars: int = 750,
) -> tuple[List[TextChunk], float]:
    """Chunk each page semantically by splitting at local drops in adjacent sentence similarity.

    Chunking operates within each page boundary so every chunk retains an exact
    single `page_number` for accurate citation and retrieval evaluation.
    """
    model = get_sbert_model(model_name)

    page_sentences: List[tuple[int, List[str]]] = []
    all_adjacent_sims: List[float] = []
    page_sim_lists: List[List[float]] = []

    for page in pages:
        sents = split_into_sentences(page.cleaned_text)
        page_sentences.append((page.page_number, sents))
        if len(sents) > 1:
            embs = model.encode(sents, normalize_embeddings=True, show_progress_bar=False)
            sims = [float(np.dot(embs[i], embs[i + 1])) for i in range(len(embs) - 1)]
            all_adjacent_sims.extend(sims)
            page_sim_lists.append(sims)
        else:
            page_sim_lists.append([])

    threshold = float(np.percentile(all_adjacent_sims, similarity_percentile)) if all_adjacent_sims else 0.5

    chunks: List[TextChunk] = []
    global_idx = 0

    for (page_num, sents), sims in zip(page_sentences, page_sim_lists):
        if not sents:
            continue

        current_sents: List[str] = [sents[0]]
        current_len = len(sents[0])

        for i in range(1, len(sents)):
            sim = sims[i - 1]
            next_sent = sents[i]
            projected_len = current_len + 1 + len(next_sent)

            should_split = (
                (sim < threshold and current_len >= min_chunk_chars)
                or projected_len > max_chunk_chars
            )

            if should_split and current_sents:
                chunk_text = " ".join(current_sents).strip()
                chunks.append(
                    TextChunk(
                        chunk_id=f"p{page_num}_c{global_idx}",
                        page_number=page_num,
                        chunk_index=global_idx,
                        text=chunk_text,
                        sentence_count=len(current_sents),
                    )
                )
                global_idx += 1
                current_sents = [next_sent]
                current_len = len(next_sent)
            else:
                current_sents.append(next_sent)
                current_len = projected_len

        if current_sents:
            chunk_text = " ".join(current_sents).strip()
            # Merge trailing tiny fragment into the previous chunk on the same page if possible
            if (
                len(chunk_text) < min_chunk_chars
                and chunks
                and chunks[-1].page_number == page_num
                and len(chunks[-1].text) + 1 + len(chunk_text) <= max_chunk_chars + 150
            ):
                prev = chunks[-1]
                chunks[-1] = TextChunk(
                    chunk_id=prev.chunk_id,
                    page_number=page_num,
                    chunk_index=prev.chunk_index,
                    text=f"{prev.text} {chunk_text}".strip(),
                    sentence_count=prev.sentence_count + len(current_sents),
                )
            else:
                chunks.append(
                    TextChunk(
                        chunk_id=f"p{page_num}_c{global_idx}",
                        page_number=page_num,
                        chunk_index=global_idx,
                        text=chunk_text,
                        sentence_count=len(current_sents),
                    )
                )
                global_idx += 1

    return chunks, threshold
