"""Step 8: Evaluate Naive RAG Baseline vs Required Hybrid Pipeline on golden_test_set.csv
using strictly the 5 required metrics (K = 3):
1. Hit Rate @ 3
2. MRR
3. Answer Correctness
4. Faithfulness
5. Refusal Rate
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from src.step4_embed import DEFAULT_SBERT_MODEL, embed_texts
from src.step6_retrieve import HybridRetriever, RetrievedChunk
from src.step7_generate import DEFAULT_LLM_MODEL, DEFAULT_OLLAMA_URL, call_ollama_chat, format_context_block, generate_answer


@dataclass
class PipelineMetricsSummary:
    pipeline: str
    hit_rate_at_3: float
    mrr: float
    answer_correctness: float
    faithfulness: float
    refusal_rate: float


def _parse_judge_score(raw_text: str) -> float:
    """Parse a 0.0-1.0 score from an LLM judge JSON or numeric response."""
    match = re.search(r"\{.*?\}", raw_text, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            val = float(obj.get("score", 0.0))
            return min(1.0, max(0.0, val))
        except Exception:
            pass
    num_match = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", raw_text)
    if num_match:
        return min(1.0, max(0.0, float(num_match.group(1))))
    return 0.0


def _judge_answer_correctness(
    question: str,
    reference_answer: str,
    generated_answer: str,
    model: str,
    ollama_url: str,
    sbert_model_name: str,
) -> float:
    """Compute Answer Correctness combining LLM factual equivalence (0.7) and SBERT similarity (0.3)."""
    embs = embed_texts([reference_answer, generated_answer], model_name=sbert_model_name)
    sbert_sim = max(0.0, float(np.dot(embs[0], embs[1])))

    prompt = (
        "Score how factually correct and complete the Candidate Answer is compared to the Reference Answer "
        "for the given Question. Return ONLY JSON: {\"score\": <float between 0.0 and 1.0>}.\n\n"
        f"Question: {question}\n"
        f"Reference Answer: {reference_answer}\n"
        f"Candidate Answer: {generated_answer}"
    )
    raw = call_ollama_chat(
        messages=[
            {"role": "system", "content": "You are a strict grading judge. Output only JSON with key 'score'."},
            {"role": "user", "content": prompt},
        ],
        model=model,
        temperature=0.0,
        ollama_url=ollama_url,
        num_predict=48,
    )
    llm_score = _parse_judge_score(raw)
    return round(0.7 * llm_score + 0.3 * sbert_sim, 4)


def _judge_faithfulness(
    question: str,
    generated_answer: str,
    retrieved_chunks: List[RetrievedChunk],
    model: str,
    ollama_url: str,
) -> float:
    """Verify whether every factual claim in the generated answer is grounded in retrieved_chunks."""
    context_text = format_context_block(retrieved_chunks)
    prompt = (
        "Evaluate Faithfulness: are all factual claims and page citations in the Answer strictly "
        "supported by the Retrieved Context (without hallucination)? "
        "Return ONLY JSON: {\"score\": <float between 0.0 and 1.0>}.\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Question: {question}\n"
        f"Answer: {generated_answer}"
    )
    raw = call_ollama_chat(
        messages=[
            {"role": "system", "content": "You are a strict faithfulness auditor. Output only JSON with key 'score'."},
            {"role": "user", "content": prompt},
        ],
        model=model,
        temperature=0.0,
        ollama_url=ollama_url,
        num_predict=48,
    )
    return round(_parse_judge_score(raw), 4)


def _evaluate_single_pipeline(
    pipeline_name: str,
    retriever_fn: Callable[[str], List[RetrievedChunk]],
    test_df: pd.DataFrame,
    llm_model: str,
    ollama_url: str,
    sbert_model_name: str,
) -> tuple[PipelineMetricsSummary, List[Dict]]:
    """Run one pipeline over the golden test set and compute the 5 required metrics."""
    hit_scores: List[float] = []
    mrr_scores: List[float] = []
    correctness_scores: List[float] = []
    faithfulness_scores: List[float] = []
    refusal_scores: List[float] = []
    detailed_rows: List[Dict] = []

    total_q = len(test_df)
    for row_idx, (_, row) in enumerate(test_df.iterrows(), start=1):
        qid = row["id"]
        print(f"  Evaluating {pipeline_name} [{row_idx}/{total_q}] {qid}...", flush=True)
        question = str(row["question"])
        ref_answer = "" if pd.isna(row["expected_answer"]) else str(row["expected_answer"])
        expected_page = None if pd.isna(row["expected_page"]) or str(row["expected_page"]).strip() == "" else int(row["expected_page"])
        should_refuse = str(row["should_refuse"]).strip().lower() in {"true", "1", "yes"}

        retrieved = retriever_fn(question)
        retrieved_pages = [c.page_number for c in retrieved]
        gen = generate_answer(question, retrieved, model=llm_model, ollama_url=ollama_url)

        if not should_refuse:
            hit = 1.0 if (expected_page is not None and expected_page in retrieved_pages) else 0.0
            rank_mrr = 0.0
            if expected_page is not None and expected_page in retrieved_pages:
                first_rank = retrieved_pages.index(expected_page) + 1
                rank_mrr = 1.0 / first_rank
            hit_scores.append(hit)
            mrr_scores.append(rank_mrr)

            if gen.is_refusal:
                corr = 0.0
                faith = 1.0  # Refused rather than fabricating unsupported claims
            else:
                corr = _judge_answer_correctness(
                    question, ref_answer, gen.answer, llm_model, ollama_url, sbert_model_name
                )
                faith = _judge_faithfulness(question, gen.answer, retrieved, llm_model, ollama_url)
            correctness_scores.append(corr)
            faithfulness_scores.append(faith)
            ref_score = None
        else:
            hit = None
            rank_mrr = None
            corr = None
            ref_score = 1.0 if gen.is_refusal else 0.0
            refusal_scores.append(ref_score)
            # Refusing an out-of-scope question is faithful; answering without evidence is unfaithful
            faith = 1.0 if gen.is_refusal else 0.0
            faithfulness_scores.append(faith)

        detailed_rows.append(
            {
                "pipeline": pipeline_name,
                "question_id": qid,
                "question": question,
                "should_refuse": should_refuse,
                "expected_page": expected_page if expected_page is not None else "",
                "retrieved_pages": ",".join(str(p) for p in retrieved_pages),
                "is_refusal": gen.is_refusal,
                "hit_rate_at_3": hit if hit is not None else "",
                "mrr": round(rank_mrr, 4) if rank_mrr is not None else "",
                "answer_correctness": round(corr, 4) if corr is not None else "",
                "faithfulness": round(faith, 4),
                "refusal_correct": ref_score if ref_score is not None else "",
                "generated_answer": gen.answer,
            }
        )

    summary = PipelineMetricsSummary(
        pipeline=pipeline_name,
        hit_rate_at_3=round(float(np.mean(hit_scores)) if hit_scores else 0.0, 4),
        mrr=round(float(np.mean(mrr_scores)) if mrr_scores else 0.0, 4),
        answer_correctness=round(float(np.mean(correctness_scores)) if correctness_scores else 0.0, 4),
        faithfulness=round(float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0, 4),
        refusal_rate=round(float(np.mean(refusal_scores)) if refusal_scores else 0.0, 4),
    )
    return summary, detailed_rows


def run_evaluation(
    retriever: HybridRetriever,
    golden_csv_path: Path,
    results_csv_path: Path,
    detailed_csv_path: Path,
    llm_model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    sbert_model_name: str = DEFAULT_SBERT_MODEL,
) -> tuple[List[PipelineMetricsSummary], pd.DataFrame]:
    """Step 8: Run both Naive RAG Baseline and Required Hybrid Pipeline on golden_test_set.csv."""
    test_df = pd.read_csv(golden_csv_path)

    naive_summary, naive_rows = _evaluate_single_pipeline(
        pipeline_name="A. Naive RAG Baseline (Top-3 Dense)",
        retriever_fn=lambda q: retriever.retrieve_naive_dense(q, top_k=3),
        test_df=test_df,
        llm_model=llm_model,
        ollama_url=ollama_url,
        sbert_model_name=sbert_model_name,
    )

    hybrid_summary, hybrid_rows = _evaluate_single_pipeline(
        pipeline_name="B. Required Pipeline (Hybrid BM25+Dense+RRF)",
        retriever_fn=lambda q: retriever.retrieve_hybrid(q, top_k=3),
        test_df=test_df,
        llm_model=llm_model,
        ollama_url=ollama_url,
        sbert_model_name=sbert_model_name,
    )

    summaries = [naive_summary, hybrid_summary]
    summary_df = pd.DataFrame(
        [
            {
                "pipeline": s.pipeline,
                "hit_rate_at_3": s.hit_rate_at_3,
                "mrr": s.mrr,
                "answer_correctness": s.answer_correctness,
                "faithfulness": s.faithfulness,
                "refusal_rate": s.refusal_rate,
            }
            for s in summaries
        ]
    )
    summary_df.to_csv(results_csv_path, index=False)

    detailed_df = pd.DataFrame(naive_rows + hybrid_rows)
    detailed_df.to_csv(detailed_csv_path, index=False)
    return summaries, detailed_df
