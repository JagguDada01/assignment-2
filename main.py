"""Main entrypoint for the Image-to-Text Hybrid RAG Assignment Pipeline (Steps 1-8)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time
from typing import List, TextIO

import pytesseract

from src.step1_ocr import load_and_extract_ocr
from src.step2_clean import clean_pages
from src.step3_chunk import semantic_chunk_pages
from src.step4_embed import DEFAULT_SBERT_MODEL, embed_texts
from src.step5_vector_store import COLLECTION_NAME, VectorStore
from src.step6_retrieve import HybridRetriever
from src.step7_generate import DEFAULT_LLM_MODEL, DEFAULT_OLLAMA_URL, generate_answer
from src.step8_evaluate import run_evaluation


DEMO_QUESTIONS: List[str] = [
    "Our service got ERR-4291 and the client kept retrying without waiting—what penalty applies and what is the standard burst limit?",
    "If our Ledger Core PostgreSQL primary crashes, what are the maximum data loss (RPO) and recovery time (RTO) targets?",
    "Does AetherGrid reimburse employees for home internet or ergonomic chairs?",
]


class TeeStream:
    """Mirror stdout to both console and a clean plain-text log file."""

    def __init__(self, console: TextIO, log_file: TextIO) -> None:
        self.console = console
        self.log_file = log_file

    def write(self, data: str) -> int:
        self.console.write(data)
        self.log_file.write(data)
        return len(data)

    def flush(self) -> None:
        self.console.flush()
        self.log_file.flush()


def _banner(step_num: int, title: str) -> str:
    line = "=" * 78
    return f"\n{line}\n[STEP {step_num}] {title}\n{line}"


def run_pipeline(args: argparse.Namespace) -> None:
    project_root = Path(__file__).resolve().parent
    input_path = Path(args.input) if args.input else (project_root / "data" / "handbook_scanned.pdf")
    chroma_dir = Path(args.chroma_dir) if args.chroma_dir else (project_root / "chroma_db")
    golden_csv = Path(args.golden_csv) if args.golden_csv else (project_root / "golden_test_set.csv")
    results_csv = project_root / "results.csv"
    detailed_csv = project_root / "per_question_results.csv"
    terminal_log_path = project_root / "terminal_output.txt"

    if not input_path.exists():
        from scripts.generate_scanned_pdf import generate_pdf
        generate_pdf(input_path, save_page_images_dir=project_root / "data" / "page_images")

    log_handle = open(terminal_log_path, "w", encoding="utf-8") if not args.ask else None
    original_stdout = sys.stdout
    if log_handle is not None:
        sys.stdout = TeeStream(original_stdout, log_handle)

    try:
        if args.ask:
            store = VectorStore(persist_dir=chroma_dir, collection_name=COLLECTION_NAME)
            if store.count() == 0:
                raise RuntimeError("ChromaDB is empty. Run `python main.py --fresh` first to build the index.")
            retriever = HybridRetriever(store, sbert_model_name=args.sbert_model)
            _run_single_query_display(args.ask, retriever, args.llm_model, args.ollama_url)
            return

        # ------------------------------------------------------------------
        # STEP 0: Run Info
        # ------------------------------------------------------------------
        pipeline_start = time.perf_counter()
        print(_banner(0, "Run Info"))
        print(f"Timestamp (UTC)    : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"Python / Platform  : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
        print(f"OCR Engine         : Tesseract {pytesseract.get_tesseract_version()}")
        print(f"SBERT Model        : {args.sbert_model}")
        print(f"Vector Store       : ChromaDB ({chroma_dir})")
        print(f"LLM Model (Ollama) : {args.llm_model}")
        print(f"Input Document     : {input_path}")
        print(f"Golden Test Set    : {golden_csv}")
        print(f"Fresh Rebuild      : {args.fresh}")

        # ------------------------------------------------------------------
        # STEP 1: Load & Extract (OCR)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        ocr_records = load_and_extract_ocr(input_path, dpi=200, lang="eng")
        t1 = time.perf_counter()

        print(_banner(1, "Load & Extract (Image -> Text via Tesseract OCR)"))
        print(f"Input source       : {input_path}")
        print(f"Pages extracted    : {len(ocr_records)}")
        print(f"OCR elapsed time   : {t1 - t0:.2f}s")
        print("Per-page summary   :")
        for rec in ocr_records:
            print(f"  - Page {rec.page_number:02d} ({rec.width}x{rec.height}px): {rec.char_count} chars extracted")
        sample_raw = ocr_records[0].raw_text.strip().replace("\n", " | ")[:220]
        print(f"Sample raw OCR (p1): {sample_raw}...")

        # ------------------------------------------------------------------
        # STEP 2: Clean (5 required operations only)
        # ------------------------------------------------------------------
        cleaning_report = clean_pages(ocr_records)
        print(_banner(2, "Clean (Whitespace | Header & Footer | Page Number | Duplicate Text | Text Normalization)"))
        print(f"Detected H/F lines : {cleaning_report.detected_headers_footers}")
        print(f"Total raw chars    : {cleaning_report.total_raw_chars}")
        print(f"Total cleaned chars: {cleaning_report.total_cleaned_chars}")
        print("Chars changed/removed by each of the 5 cleaning steps:")
        for step_key, delta in cleaning_report.chars_removed_by_step.items():
            print(f"  - {step_key:<20}: {delta} chars")
        sample_clean = cleaning_report.pages[0].cleaned_text.replace("\n", " ")[:220]
        print(f"Sample clean (p1)  : {sample_clean}...")

        # ------------------------------------------------------------------
        # STEP 3: Chunk (Semantic Chunking)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        chunks, sim_threshold = semantic_chunk_pages(
            cleaning_report.pages,
            model_name=args.sbert_model,
        )
        t1 = time.perf_counter()
        lengths = [c.char_count for c in chunks]
        print(_banner(3, "Chunk (Semantic Chunking via Sentence Similarity)"))
        print(f"SBERT similarity model : {args.sbert_model}")
        print(f"Breakpoint threshold   : {sim_threshold:.4f} (30th percentile)")
        print(f"Total semantic chunks  : {len(chunks)} across {len(cleaning_report.pages)} pages ({t1 - t0:.2f}s)")
        print(f"Chunk length (chars)   : min={min(lengths)}, avg={sum(lengths)/len(lengths):.1f}, max={max(lengths)}")
        for ch in chunks[:3]:
            print(f"  - [{ch.chunk_id} | Page {ch.page_number:02d} | {ch.sentence_count} sents | {ch.char_count} chars]: {ch.text[:115]}...")

        # ------------------------------------------------------------------
        # STEP 4: Embed (Sentence Transformers / SBERT)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        embeddings = embed_texts([c.text for c in chunks], model_name=args.sbert_model)
        t1 = time.perf_counter()
        print(_banner(4, "Embed (Sentence Transformers / SBERT)"))
        print(f"Model              : {args.sbert_model}")
        print(f"Embeddings shape   : {embeddings.shape} (dtype={embeddings.dtype})")
        print(f"L2 norm check [0]  : {float((embeddings[0] ** 2).sum() ** 0.5):.6f}")
        print(f"Embedding time     : {t1 - t0:.2f}s")

        # ------------------------------------------------------------------
        # STEP 5: Vector Store (ChromaDB)
        # ------------------------------------------------------------------
        store = VectorStore(persist_dir=chroma_dir, collection_name=COLLECTION_NAME)
        if args.fresh:
            store.reset_collection()
        if store.count() == 0:
            stored_count = store.add_chunks(chunks, embeddings)
        else:
            stored_count = store.count()

        print(_banner(5, "Vector Store (ChromaDB Persistent Collection)"))
        print(f"Persist directory  : {chroma_dir}")
        print(f"Collection name    : {COLLECTION_NAME}")
        print(f"Reset fresh (--fresh): {args.fresh}")
        print(f"Vectors stored     : {stored_count}")
        sample_meta = store.get_all_chunks()[0]
        print(f"Sample record      : id={sample_meta.chunk_id}, page_number={sample_meta.page_number}, len={len(sample_meta.text)}")

        # ------------------------------------------------------------------
        # STEP 6 & STEP 7: Query-Time Demo (Hybrid Search + Grounded LLM)
        # ------------------------------------------------------------------
        retriever = HybridRetriever(store, sbert_model_name=args.sbert_model)

        print(_banner(6, "Retrieve: Hybrid Search RAG (BM25 + Dense + Reciprocal Rank Fusion, Top K=3)"))
        demo_results = []
        for idx, dq in enumerate(DEMO_QUESTIONS, start=1):
            hits = retriever.retrieve_hybrid(dq, top_k=3)
            demo_results.append((dq, hits))
            print(f"\nDemo Query {idx}: {dq}")
            for rank, ch in enumerate(hits, start=1):
                print(
                    f"  Top {rank} | {ch.chunk_id} | Page {ch.page_number:02d} | "
                    f"RRF={ch.score:.5f} (dense_rank={ch.dense_rank}, bm25_rank={ch.bm25_rank})"
                )
                print(f"        Snippet: {ch.text[:140]}...")

        print(_banner(7, f"Generate Answer (LLM: {args.llm_model} | Context-Only + Citations + Refusal)"))
        for idx, (dq, hits) in enumerate(demo_results, start=1):
            gen = generate_answer(dq, hits, model=args.llm_model, ollama_url=args.ollama_url)
            print(f"\nDemo Question {idx}: {dq}")
            print(f"Retrieved Pages : {[h.page_number for h in hits]}")
            print(f"Refusal Triggered: {gen.is_refusal}")
            print(f"Cited Pages     : {gen.cited_pages}")
            print(f"Answer          : {gen.answer}")

        # ------------------------------------------------------------------
        # STEP 8: Evaluation (Naive RAG Baseline vs Required Hybrid Pipeline)
        # ------------------------------------------------------------------
        if not args.skip_eval:
            print(_banner(8, "Evaluation: Pipeline A (Naive Dense) vs Pipeline B (Required Hybrid) [K=3]"))
            t0 = time.perf_counter()
            summaries, detailed_df = run_evaluation(
                retriever=retriever,
                golden_csv_path=golden_csv,
                results_csv_path=results_csv,
                detailed_csv_path=detailed_csv,
                llm_model=args.llm_model,
                ollama_url=args.ollama_url,
                sbert_model_name=args.sbert_model,
            )
            t1 = time.perf_counter()
            print(f"Golden test set    : {golden_csv} ({len(detailed_df) // 2} questions)")
            print(f"Evaluation time    : {t1 - t0:.2f}s")
            print("\nRequired Metrics Comparison (K = 3):")
            header = (
                f"{'Pipeline':<47} | {'Hit@3':>7} | {'MRR':>7} | {'Correct':>7} | {'Faithful':>8} | {'Refusal':>7}"
            )
            print("-" * len(header))
            print(header)
            print("-" * len(header))
            for s in summaries:
                print(
                    f"{s.pipeline:<47} | {s.hit_rate_at_3:>7.4f} | {s.mrr:>7.4f} | "
                    f"{s.answer_correctness:>7.4f} | {s.faithfulness:>8.4f} | {s.refusal_rate:>7.4f}"
                )
            print("-" * len(header))
            print(f"Saved summary metrics   -> {results_csv}")
            print(f"Saved detailed results  -> {detailed_csv}")
            print(f"Saved terminal log      -> {terminal_log_path}")

        total_elapsed = time.perf_counter() - pipeline_start
        print(f"\nRUN COMPLETE | total_elapsed={total_elapsed:.2f}s | status=SUCCESS")

    finally:
        sys.stdout = original_stdout
        if log_handle is not None:
            log_handle.close()

    if args.interactive:
        print("\n[INTERACTIVE DEMO] Enter a live question (or 'exit' to quit):")
        while True:
            try:
                user_q = input("\nInstructor Question> ").strip()
            except EOFError:
                break
            if not user_q or user_q.lower() in {"exit", "quit", "q"}:
                break
            _run_single_query_display(user_q, retriever, args.llm_model, args.ollama_url)


def _run_single_query_display(
    question: str,
    retriever: HybridRetriever,
    llm_model: str,
    ollama_url: str,
) -> None:
    hits = retriever.retrieve_hybrid(question, top_k=3)
    print(_banner(6, "Retrieve: Hybrid Search RAG (Top K=3)"))
    print(f"Question: {question}")
    for rank, ch in enumerate(hits, start=1):
        print(
            f"  Top {rank} | {ch.chunk_id} | Page {ch.page_number:02d} | "
            f"RRF={ch.score:.5f} (dense_rank={ch.dense_rank}, bm25_rank={ch.bm25_rank})"
        )
        print(f"        Snippet: {ch.text[:160]}...")

    gen = generate_answer(question, hits, model=llm_model, ollama_url=ollama_url)
    print(_banner(7, f"Generate Answer (LLM: {llm_model})"))
    print(f"Refusal Triggered: {gen.is_refusal}")
    print(f"Cited Pages     : {gen.cited_pages}")
    print(f"Answer          : {gen.answer}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image-to-Text Hybrid RAG Pipeline (Steps 1-8)")
    parser.add_argument("--input", type=str, default=None, help="Path to scanned PDF or page images directory")
    parser.add_argument("--chroma-dir", type=str, default=None, help="Path to ChromaDB persistence directory")
    parser.add_argument("--golden-csv", type=str, default=None, help="Path to golden_test_set.csv")
    parser.add_argument("--sbert-model", type=str, default=DEFAULT_SBERT_MODEL, help="SBERT model name")
    parser.add_argument("--llm-model", type=str, default=DEFAULT_LLM_MODEL, help="Ollama LLM model name")
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL, help="Ollama base URL")
    parser.add_argument("--fresh", action="store_true", help="Reset ChromaDB and rebuild from scratch")
    parser.add_argument("--skip-eval", action="store_true", help="Skip Step 8 evaluation")
    parser.add_argument("--interactive", action="store_true", help="Prompt for live instructor question after run")
    parser.add_argument("--ask", type=str, default=None, help="Ask a single question against existing ChromaDB")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
