# RAG Assignment: Image-to-Text Pipeline

A complete Retrieval-Augmented Generation (RAG) assistant over scanned PDF / page-image documents where text lives strictly inside images, implementing the required 8-step pipeline and evaluating a **Naive Dense RAG Baseline** against the **Required Hybrid Search RAG Pipeline**.

## Required Pipeline Architecture

### Indexing (Build Once)
1. **Load & Extract (`src/step1_ocr.py`)**: Renders each page of `data/handbook_scanned.pdf` (12-page image-only PDF with zero selectable text layer) and extracts text using **Tesseract OCR** (`pytesseract`) while preserving `page_number`.
2. **Clean (`src/step2_clean.py`)**: Applies strictly the 5 required cleaning steps:
   - **Whitespace**: collapses redundant spaces/tabs and blank lines.
   - **Header & Footer**: detects and removes repeated top/bottom headers and footers across pages.
   - **Page Number**: strips standalone and inline page number artifacts (`Page X of Y`, `- X -`).
   - **Duplicate Text**: removes consecutive duplicate lines and repeated boilerplate paragraphs.
   - **Text Normalization**: applies NFKC Unicode normalization, de-hyphenation, and punctuation standardization.
3. **Chunk (`src/step3_chunk.py`)**: **Semantic Chunking** using `all-MiniLM-L6-v2` sentence embeddings and adjacent cosine similarity breakpoints within each page boundary so every chunk keeps an exact `page_number`.
4. **Embed (`src/step4_embed.py`)**: Encodes semantic chunks with **Sentence Transformers (SBERT)** (`all-MiniLM-L6-v2`, 384-dim L2-normalized vectors).
5. **Vector Store (`src/step5_vector_store.py`)**: Persists chunk texts, embeddings, and `page_number` metadata in **ChromaDB** (`chroma_db/`).

### Query Time (Every Question)
6. **Retrieve (`src/step6_retrieve.py`)**: **Hybrid Search RAG** combining **BM25** keyword search + **Dense** ChromaDB vector search merged with **Reciprocal Rank Fusion (RRF)** (`k=60`), returning **Top K = 3** chunks.
7. **Generate Answer (`src/step7_generate.py`)**: Local LLM (**Ollama** `qwen2.5:7b`) answers strictly from the retrieved context, cites exact page numbers (`[Page X]`), and refuses (`REFUSAL:`) when the information is not present in the document.

### Evaluation
8. **Run Both Pipelines (`src/step8_evaluate.py`)**: Compares:
   - **A. Naive RAG Baseline**: plain top-3 dense search.
   - **B. Required Hybrid Pipeline**: steps 1–7 above.
   Evaluated on `golden_test_set.csv` (12 answerable questions + 4 refusal questions) using the 5 required metrics at **K = 3**:
   - `Hit Rate @ 3`
   - `MRR`
   - `Answer Correctness`
   - `Faithfulness`
   - `Refusal Rate`

## Project Structure

- `main.py` — End-to-end CLI entrypoint printing `[STEP 0]` through `[STEP 8]` output blocks + `RUN COMPLETE` and saving `terminal_output.txt`.

## Observed Evaluation Results (`K = 3`)

| Pipeline | Hit Rate @ 3 | MRR | Answer Correctness | Faithfulness | Refusal Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A. Naive RAG Baseline (Top-3 Dense) | `1.0000` | `0.9444` | `0.8289` | `1.0000` | `1.0000` |
| B. Required Pipeline (Hybrid BM25+Dense+RRF) | `1.0000` | `1.0000` | `0.8319` | `1.0000` | `1.0000` |
- `scripts/generate_scanned_pdf.py` — Generates the 12-page scanned image-only PDF (`data/handbook_scanned.pdf`) and page images (`data/page_images/`).
- `src/step1_ocr.py` .. `src/step8_evaluate.py` — Modular pipeline stages.
- `golden_test_set.csv` — Evaluation dataset (answerable + out-of-scope refusal questions).
- `results.csv` — Summary comparison of the 5 required metrics for Pipeline A vs Pipeline B.
- `per_question_results.csv` — Per-question retrieval and generation trace for both pipelines.
- `terminal_output.txt` — Captured terminal output from a fresh end-to-end run.

## Setup & Usage

### Prerequisites
- Python 3.11+
- Tesseract OCR (`brew install tesseract`)
- Ollama running locally (`ollama pull qwen2.5:7b`)

### Install Dependencies
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run From a Fresh Start (Steps 1–8 + 3 Demo Questions)
```bash
python main.py --fresh
```

### Live Demo With Instructor Question
```bash
python main.py --fresh --interactive
```

### Ask a Single Question Against the Existing Index
```bash
python main.py --ask "What happens if a client ignores Retry-After after ERR-4291?"
```
