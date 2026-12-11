"""Step 5: Persistent ChromaDB vector store for chunk embeddings and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chromadb
import numpy as np

from src.step3_chunk import TextChunk


COLLECTION_NAME = "rag_handbook_chunks"


@dataclass
class StoredChunk:
    chunk_id: str
    page_number: int
    chunk_index: int
    text: str


class VectorStore:
    """Wrapper around a persistent ChromaDB collection."""

    def __init__(self, persist_dir: Path, collection_name: str = COLLECTION_NAME) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset_collection(self) -> None:
        """Delete and recreate the collection for a clean fresh build."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray) -> int:
        """Insert chunks and their SBERT embeddings into ChromaDB."""
        if not chunks:
            return 0
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings.tolist(),
            metadatas=[
                {
                    "page_number": int(c.page_number),
                    "chunk_index": int(c.chunk_index),
                    "char_count": int(c.char_count),
                }
                for c in chunks
            ],
        )
        return self.count()

    def count(self) -> int:
        return self.collection.count()

    def dense_query(self, query_embedding: np.ndarray, top_k: int = 3) -> List[tuple[StoredChunk, float]]:
        """Query ChromaDB by cosine similarity and return (StoredChunk, similarity_score)."""
        total = self.count()
        if total == 0:
            return []
        n_results = min(top_k, total)
        res = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        results: List[tuple[StoredChunk, float]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, 1.0 - float(dist))
            results.append(
                (
                    StoredChunk(
                        chunk_id=cid,
                        page_number=int(meta["page_number"]),
                        chunk_index=int(meta["chunk_index"]),
                        text=doc,
                    ),
                    sim,
                )
            )
        return results

    def get_all_chunks(self) -> List[StoredChunk]:
        """Fetch all stored chunks from ChromaDB (used to build BM25 index over Step 5 store)."""
        total = self.count()
        if total == 0:
            return []
        res = self.collection.get(include=["documents", "metadatas"])
        chunks: List[StoredChunk] = []
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
            chunks.append(
                StoredChunk(
                    chunk_id=cid,
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=doc,
                )
            )
        chunks.sort(key=lambda c: c.chunk_index)
        return chunks
