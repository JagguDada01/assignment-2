"""Step 6: Hybrid Search RAG (BM25 + Dense search merged via Reciprocal Rank Fusion, Top K=3)
plus Naive RAG baseline (plain Top-3 dense search) for Step 8 comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

from src.step4_embed import DEFAULT_SBERT_MODEL, embed_query
from src.step5_vector_store import StoredChunk, VectorStore


@dataclass
class RetrievedChunk:
    chunk_id: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    dense_similarity: Optional[float] = None
    bm25_score: Optional[float] = None


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text preserving hyphenated identifiers like ERR-4291, SEV-0, eu-west-1."""
    lowered = text.lower()
    # Keep both full hyphenated tokens and split sub-tokens for high recall on codes and words
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", lowered)
    expanded: List[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "-" in tok:
            expanded.extend(part for part in tok.split("-") if part)
    return expanded


class HybridRetriever:
    """BM25 + Dense ChromaDB search merged using Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        vector_store: VectorStore,
        sbert_model_name: str = DEFAULT_SBERT_MODEL,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.sbert_model_name = sbert_model_name
        self.rrf_k = rrf_k
        self.chunks: List[StoredChunk] = self.vector_store.get_all_chunks()
        self.chunk_by_id: Dict[str, StoredChunk] = {c.chunk_id: c for c in self.chunks}
        tokenized_corpus = [tokenize_for_bm25(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def retrieve_hybrid(self, query: str, top_k: int = 3, candidate_pool: int = 12) -> List[RetrievedChunk]:
        """Step 6 Required Pipeline: BM25 + Dense search merged with RRF, returning Top K=3."""
        if not self.chunks or self.bm25 is None:
            return []

        pool_k = min(candidate_pool, len(self.chunks))
        q_emb = embed_query(query, model_name=self.sbert_model_name)
        dense_hits = self.vector_store.dense_query(q_emb, top_k=pool_k)

        dense_ranks: Dict[str, int] = {}
        dense_sims: Dict[str, float] = {}
        for rank, (chunk, sim) in enumerate(dense_hits, start=1):
            dense_ranks[chunk.chunk_id] = rank
            dense_sims[chunk.chunk_id] = sim

        q_tokens = tokenize_for_bm25(query)
        bm25_scores_arr = self.bm25.get_scores(q_tokens)
        bm25_sorted_indices = sorted(
            range(len(self.chunks)),
            key=lambda idx: float(bm25_scores_arr[idx]),
            reverse=True,
        )[:pool_k]

        bm25_ranks: Dict[str, int] = {}
        bm25_scores: Dict[str, float] = {}
        for rank, idx in enumerate(bm25_sorted_indices, start=1):
            cid = self.chunks[idx].chunk_id
            score = float(bm25_scores_arr[idx])
            if score > 0.0:
                bm25_ranks[cid] = rank
                bm25_scores[cid] = score

        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: List[RetrievedChunk] = []
        for cid in candidate_ids:
            rrf_score = 0.0
            if cid in dense_ranks:
                rrf_score += 1.0 / (self.rrf_k + dense_ranks[cid])
            if cid in bm25_ranks:
                rrf_score += 1.0 / (self.rrf_k + bm25_ranks[cid])

            chunk = self.chunk_by_id[cid]
            fused.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=rrf_score,
                    dense_rank=dense_ranks.get(cid),
                    bm25_rank=bm25_ranks.get(cid),
                    dense_similarity=dense_sims.get(cid),
                    bm25_score=bm25_scores.get(cid),
                )
            )

        fused.sort(key=lambda r: (r.score, r.dense_similarity or 0.0), reverse=True)
        return fused[:top_k]

    def retrieve_naive_dense(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """Step 8A Baseline: Plain top-3 dense search from ChromaDB."""
        if not self.chunks:
            return []
        q_emb = embed_query(query, model_name=self.sbert_model_name)
        dense_hits = self.vector_store.dense_query(q_emb, top_k=top_k)
        results: List[RetrievedChunk] = []
        for rank, (chunk, sim) in enumerate(dense_hits, start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=sim,
                    dense_rank=rank,
                    bm25_rank=None,
                    dense_similarity=sim,
                    bm25_score=None,
                )
            )
        return results
