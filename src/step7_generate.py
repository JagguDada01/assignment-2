"""Step 7: Grounded Answer Generation using local Ollama LLM with page citations & strict refusal."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import List

import requests

from src.step6_retrieve import RetrievedChunk


DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_LLM_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

REFUSAL_PREFIX = "REFUSAL:"

SYSTEM_PROMPT = """You are a strict document-grounded RAG assistant.
Follow these rules without exception:
1. Answer ONLY using facts explicitly stated in the Retrieved Context below. Do NOT use outside knowledge or assumptions.
2. Cite the exact page number inline for every factual claim using the format [Page X] (for example: [Page 4]).
3. If the Retrieved Context does not contain enough information to answer the user's question completely and accurately, you MUST refuse by starting your response with:
REFUSAL: I cannot answer this question because the provided document does not contain this information.
4. Do not guess, extrapolate, or combine external facts when information is missing."""


@dataclass
class GenerationResult:
    question: str
    answer: str
    is_refusal: bool
    cited_pages: List[int]
    model: str


def call_ollama_chat(
    messages: List[dict],
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.0,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 120,
    num_predict: int = 220,
) -> str:
    """Send a chat completion request to local Ollama."""
    resp = requests.post(
        f"{ollama_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": 2048,
            },
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"].strip()


def format_context_block(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit page labels for the LLM prompt."""
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(f"[Chunk {idx} | Page {ch.page_number}]\n{ch.text}")
    return "\n\n".join(blocks)


def is_refusal_response(answer: str) -> bool:
    """Detect whether the generated answer is a refusal."""
    lowered = answer.strip().lower()
    if lowered.startswith("refusal:"):
        return True
    refusal_markers = [
        "cannot answer this question",
        "cannot answer based on",
        "not contain this information",
        "does not contain information",
        "not mentioned in the provided",
        "not present in the retrieved",
        "not in the provided document",
        "no information in the provided",
        "unable to answer from the provided",
    ]
    return any(marker in lowered for marker in refusal_markers)


def extract_cited_pages(answer: str) -> List[int]:
    """Extract unique cited page numbers from [Page X] or Page X mentions."""
    matches = re.findall(r"\[?\bPage\s+(\d+)\b\]?", answer, flags=re.IGNORECASE)
    seen = []
    for m in matches:
        num = int(m)
        if num not in seen:
            seen.append(num)
    return seen


def generate_answer(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> GenerationResult:
    """Step 7: Generate an answer strictly from retrieved context with page citations or refusal."""
    if not retrieved_chunks:
        ans = "REFUSAL: I cannot answer this question because no relevant document chunks were retrieved."
        return GenerationResult(
            question=question,
            answer=ans,
            is_refusal=True,
            cited_pages=[],
            model=model,
        )

    context_text = format_context_block(retrieved_chunks)
    user_prompt = (
        f"Retrieved Context:\n{context_text}\n\n"
        f"User Question: {question}\n\n"
        "Provide a concise, factual answer using ONLY the Retrieved Context above, "
        "citing page numbers as [Page X], or respond with REFUSAL: if the answer is not in the context."
    )

    answer = call_ollama_chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        model=model,
        temperature=0.0,
        ollama_url=ollama_url,
    )

    refused = is_refusal_response(answer)
    cited = [] if refused else extract_cited_pages(answer)
    return GenerationResult(
        question=question,
        answer=answer,
        is_refusal=refused,
        cited_pages=cited,
        model=model,
    )
