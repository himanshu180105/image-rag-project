# RAG Image-to-Text Pipeline

End-to-end Retrieval-Augmented Generation (RAG) pipeline built over scanned / image-heavy PDFs where text resides inside embedded images.

## Pipeline Architecture (Steps 1–8)

1. **Load & Extract (`src/extract.py`)**: Loads PDF pages via `PyMuPDF` (`pymupdf`) at 300 DPI and extracts embedded image text using `Tesseract` OCR (`pytesseract`), preserving `document` and 1-indexed `page` metadata.
2. **Clean (`src/clean.py`)**: Performs Whitespace Removal, Header & Footer Removal, Page Number Removal, Duplicate Text Removal, and Text Normalization with per-method counters.
3. **Chunk (`src/chunk.py`)**: Performs Semantic Chunking using `all-MiniLM-L6-v2` sentence similarity, never crossing page boundaries, while preserving `chunk_id`, `page`, and `document` metadata.
4. **Embed (`src/vector_store.py`)**: Generates 384-dimensional normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
5. **Vector Store (`src/vector_store.py`)**: Stores chunks, embeddings, and metadata in ChromaDB with cosine distance (`hnsw:space = cosine`).
6. **Retrieve (`src/rag.py`)**: Implements Hybrid Search combining BM25 (`rank-bm25`) keyword ranking and ChromaDB dense cosine ranking via Reciprocal Rank Fusion (RRF, `k=60`), returning Top `K = 3` chunks.
7. **Generate Answer (`src/rag.py`)**: Produces strictly grounded answers with `[page N]` citations from retrieved context and refuses out-of-scope or unsupported attribute queries (`"I couldn't find this in the document."`).
8. **Evaluate (`src/evaluate.py`)**: Benchmarks **Naive RAG** (top-3 dense search) vs **Required (Hybrid)** on `golden_test_set.csv` across Hit@3, MRR, Answer Correctness, Faithfulness, and Refusal Rate, saving results to `results.csv`.

## Project Structure

- `data/rolls_royce_collection.pdf` — 11-page Rolls-Royce visual collection PDF (text embedded inside car banner images)
- `src/extract.py` — Step 1 OCR extraction
- `src/clean.py` — Step 2 text cleaning
- `src/chunk.py` — Step 3 semantic chunking
- `src/vector_store.py` — Steps 4–5 SBERT embeddings & ChromaDB storage
- `src/rag.py` — Steps 6–7 Naive & Hybrid RRF retrieval + grounded answer/refusal
- `src/evaluate.py` — Step 8 evaluation & CSV reporting
- `run_pipeline.py` — Full pipeline runner (Steps 0–8)
- `golden_test_set.csv` — Golden evaluation set (in-scope + out-of-scope refusal queries)
- `results.csv` — Per-question & summary evaluation output
- `terminal_output.txt` — Captured terminal output blocks for Steps 0–8
- `tests/test_pipeline.py` — Unit & integration tests

## Setup & Usage

```bash
# 1. Create virtual environment & install dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Run the full pipeline from a fresh start
.venv/bin/python run_pipeline.py

# 3. Optional: ask an extra custom question during Step 7
.venv/bin/python run_pipeline.py --question "Which Rolls-Royce is a classic convertible?"

# 4. Run unit tests
.venv/bin/python -m unittest discover -s tests -v
```
