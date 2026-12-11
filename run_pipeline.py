"""Main entry point for the RAG Image-to-Text Pipeline (Steps 0-8)."""

import argparse
from datetime import datetime
from importlib.metadata import version as pkg_version
from pathlib import Path
import platform
import subprocess
import time

from src.chunk import semantic_chunk_pages
from src.clean import clean_pages
from src.evaluate import evaluate_pipeline, load_golden_test_set, save_results_csv
from src.extract import load_and_extract
from src.rag import RAGRetriever
from src.vector_store import MODEL_NAME, build_vector_index, load_embedding_model


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = BASE_DIR / "data" / "rolls_royce_collection.pdf"
DEFAULT_TEST_SET = BASE_DIR / "golden_test_set.csv"
DEFAULT_RESULTS = BASE_DIR / "results.csv"
DEFAULT_TERMINAL_LOG = BASE_DIR / "terminal_output.txt"
DEFAULT_CHROMA_DIR = BASE_DIR / "chroma_db"


def _tesseract_version() -> str:
    try:
        out = subprocess.check_output(["tesseract", "--version"], text=True, stderr=subprocess.STDOUT)
        first_line = out.splitlines()[0].strip()
        return first_line.replace("tesseract ", "Tesseract ")
    except Exception:
        return "Tesseract"


def _pkg_ver(name: str) -> str:
    try:
        return pkg_version(name)
    except Exception:
        return "unknown"


def format_pipeline_output(
    pdf_path: Path,
    test_set_path: Path,
    results_path: Path,
    chroma_dir: Path,
    extra_question: str | None = None,
) -> str:
    """Execute Steps 0-8 from a fresh start and return formatted terminal output."""
    t_start = time.perf_counter()
    lines: list[str] = []

    # STEP 0: RUN INFO
    libs = (
        f"pymupdf=={_pkg_ver('PyMuPDF')}, "
        f"pytesseract=={_pkg_ver('pytesseract')}, "
        f"sentence-transformers=={_pkg_ver('sentence-transformers')}, "
        f"chromadb=={_pkg_ver('chromadb')}, "
        f"rank-bm25=={_pkg_ver('rank-bm25')}"
    )
    lines.extend([
        "========== STEP 0: RUN INFO ==========",
        "Student / team : Himanshu Mitharwal",
        f"Document       : {pdf_path.name}",
        f"Python version : {platform.python_version()}",
        f"Libraries      : {libs}",
        f"OCR engine     : {_tesseract_version()}",
        "LLM used       : none (grounded context passage returned as the answer)",
        f"Run started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ])

    # STEP 1: LOAD & EXTRACT
    extracted_pages = load_and_extract(pdf_path, dpi=300)
    total_chars = sum(p.ocr_chars for p in extracted_pages)
    lines.extend([
        "========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========",
        f"File: {pdf_path.name}",
        f"Pages loaded: {len(extracted_pages)}",
        "Page | Text layer chars | Images | OCR chars | Method",
    ])
    for p in extracted_pages:
        lines.append(
            f"{p.page:<4} | {p.text_layer_chars:<16} | {p.image_count:<6} | {p.ocr_chars:<9} | {p.method}"
        )
    lines.extend([f"Total characters: {total_chars}", ""])

    # STEP 2: CLEAN
    clean_report = clean_pages(extracted_pages)
    sample_idx = 1 if len(clean_report.pages) > 1 else 0
    sample_page = clean_report.pages[sample_idx]
    lines.extend([
        "========== STEP 2: CLEAN ==========",
        f"Characters before cleaning: {clean_report.chars_before}",
        f"Characters after cleaning : {clean_report.chars_after}",
        "Method                      | Count",
    ])
    for method_name, count in clean_report.counts.items():
        lines.append(f"{method_name:<27} | {count}")
    lines.extend([
        f"--- Sample BEFORE (page {sample_page.page}, first 300 characters) ---",
        sample_page.raw_text[:300],
        f"--- Sample AFTER (page {sample_page.page}, first 300 characters) ---",
        sample_page.cleaned_text[:300],
        "",
    ])

    # STEP 3: CHUNK (SEMANTIC)
    model = load_embedding_model(MODEL_NAME)
    sim_threshold = 0.3
    min_chars = 120
    max_chars = 700
    chunks = semantic_chunk_pages(
        clean_report.pages,
        model=model,
        similarity_threshold=sim_threshold,
        min_chars=min_chars,
        max_chars=max_chars,
    )
    lengths = [len(c.text) for c in chunks]
    lines.extend([
        "========== STEP 3: CHUNK (SEMANTIC) ==========",
        "Method: Semantic Chunking (split where similarity between neighbouring sentences drops)",
        (
            f"Parameters: model={MODEL_NAME}, similarity_threshold={sim_threshold}, "
            f"min_chars={min_chars}, max_chars={max_chars}, never across pages"
        ),
        f"Number of chunks: {len(chunks)}",
        (
            f"Chunk length (characters): min {min(lengths)} | "
            f"avg {round(sum(lengths) / len(lengths))} | max {max(lengths)}"
        ),
    ])
    for i, ch in enumerate(chunks[:2], start=1):
        lines.extend([
            f"--- Sample chunk {i} ---",
            f"id: {ch.chunk_id} | metadata: page {ch.page}, document {ch.document}",
            ch.text,
        ])
    lines.append("")

    # STEP 4: EMBED & STEP 5: VECTOR STORE
    collection_name = "rolls_royce_collection"
    index = build_vector_index(
        chunks=chunks,
        model=model,
        collection_name=collection_name,
        persist_dir=str(chroma_dir),
    )
    lines.extend([
        "========== STEP 4: EMBED ==========",
        f"Model: {index.model_name} (SBERT)",
        f"Embedding dimension: {index.embedding_dim}",
        f"Vectors created: {len(index.chunks)}",
        f"Time taken: {index.embed_time_s:.2f} s",
        "",
        "========== STEP 5: VECTOR STORE ==========",
        "Store: ChromaDB",
        f"Collection / index name: {index.collection_name}",
        f"Vectors stored: {index.collection.count()}",
        "Distance metric: cosine",
        "",
    ])

    # STEP 6: RETRIEVE (HYBRID SEARCH)
    retriever = RAGRetriever(index=index, rrf_k=60, dense_threshold=0.30)
    retrieval_query = "Which Rolls-Royce is an all-electric super coupe?"
    hybrid_hits = retriever.retrieve_hybrid(retrieval_query, top_k=3)
    lines.extend([
        "========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========",
        f"Question: {retrieval_query}",
        "Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score",
    ])
    for rank, hit in enumerate(hybrid_hits, start=1):
        d_rank = str(hit.dense_rank) if hit.dense_rank is not None else "-"
        b_rank = str(hit.bm25_rank) if hit.bm25_rank is not None else "-"
        lines.append(
            f"{rank:<4} | {hit.chunk_id:<8} | {hit.page:<4} | {d_rank:<10} | {b_rank:<9} | {hit.rrf_score:.4f}"
        )
    lines.append("")

    # STEP 7: ANSWERS (3 demo questions + 1 out-of-scope, plus optional instructor question)
    demo_questions = [
        ("Q1", "What tagline describes the Rolls-Royce Phantom?"),
        ("Q2", "Which Rolls-Royce model is the luxury SUV?"),
        ("Q3 (out of scope)", "What is the starting price of the Rolls-Royce Phantom in USD?"),
    ]
    if extra_question:
        demo_questions.append(("Q4 (custom)", extra_question))

    lines.append("========== STEP 7: ANSWERS ==========")
    for label, q_text in demo_questions:
        ans = retriever.answer(q_text, mode="hybrid", top_k=3)
        sources = ", ".join(ch.chunk_id for ch in ans.retrieved)
        refused_str = "YES" if ans.refused else "NO"
        short_id = label.split()[0]
        ans_label = f"A{short_id[1:]}" if short_id.startswith("Q") else f"A_{short_id}"
        lines.extend([
            f"{label}: {q_text}",
            f"{ans_label}: {ans.answer}",
            f"Sources: {sources}",
            f"Refused: {refused_str} (top score {ans.top_score:.2f}, threshold {ans.threshold:.1f})",
            "----------",
        ])
    lines.append("")

    # STEP 8: EVALUATION (K = 3)
    test_rows = load_golden_test_set(test_set_path)
    naive_evals, naive_summary = evaluate_pipeline(
        retriever, test_rows, mode="naive", pipeline_label="Naive RAG", top_k=3
    )
    hybrid_evals, hybrid_summary = evaluate_pipeline(
        retriever, test_rows, mode="hybrid", pipeline_label="Required (Hybrid)", top_k=3
    )
    save_results_csv(results_path, naive_evals, hybrid_evals, naive_summary, hybrid_summary)

    lines.append("========== STEP 8: EVALUATION (K = 3) ==========")
    for label, eval_list in [("Naive RAG", naive_evals), ("Required (Hybrid)", hybrid_evals)]:
        lines.extend([
            f"Pipeline: {label}",
            "ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused",
        ])
        for e in eval_list:
            hit_s = f"{int(e.hit_at_3)}" if e.hit_at_3 is not None else "-"
            rr_s = f"{e.rr:.2f}" if e.rr is not None else "-"
            corr_s = f"{e.correctness:.2f}" if e.correctness is not None else "-"
            faith_s = f"{e.faithfulness:.2f}" if e.faithfulness is not None else "-"
            ref_s = "yes" if e.refused else "no"
            lines.append(
                f"{e.qid:<3} | {hit_s:<5} | {rr_s:<4} | {corr_s:<11} | {faith_s:<12} | {ref_s}"
            )
        lines.append("")

    lines.extend([
        "---------- SUMMARY ----------",
        "Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate",
        (
            f"{naive_summary.pipeline:<18} | {naive_summary.hit_at_3:.2f}  | {naive_summary.mrr:.2f} | "
            f"{naive_summary.correctness:.2f}        | {naive_summary.faithfulness:.2f}         | "
            f"{naive_summary.refusal_rate:.2f} ({naive_summary.refused_correct} of {naive_summary.refused_total})"
        ),
        (
            f"{hybrid_summary.pipeline:<18} | {hybrid_summary.hit_at_3:.2f}  | {hybrid_summary.mrr:.2f} | "
            f"{hybrid_summary.correctness:.2f}        | {hybrid_summary.faithfulness:.2f}         | "
            f"{hybrid_summary.refusal_rate:.2f} ({hybrid_summary.refused_correct} of {hybrid_summary.refused_total})"
        ),
        (
            f"Wrongly refused in-scope questions: "
            f"Naive {naive_summary.wrongly_refused} | Required {hybrid_summary.wrongly_refused}"
        ),
        (
            f"Average time per question: "
            f"Naive {naive_summary.avg_latency_s:.2f} s | Required {hybrid_summary.avg_latency_s:.2f} s"
        ),
        f"Saved per-question results to {results_path.name}",
        "",
    ])

    elapsed = time.perf_counter() - t_start
    lines.append(f"========== RUN COMPLETE: {elapsed:.1f} s ==========")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG Image-to-Text Pipeline (Steps 0-8).")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to input PDF or image directory.")
    parser.add_argument("--test-set", type=Path, default=DEFAULT_TEST_SET, help="Path to golden_test_set.csv.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="Path to output results.csv.")
    parser.add_argument("--log", type=Path, default=DEFAULT_TERMINAL_LOG, help="Path to save terminal_output.txt.")
    parser.add_argument("--question", type=str, default=None, help="Optional extra demo question to answer.")
    args = parser.parse_args()

    output = format_pipeline_output(
        pdf_path=args.pdf,
        test_set_path=args.test_set,
        results_path=args.results,
        chroma_dir=DEFAULT_CHROMA_DIR,
        extra_question=args.question,
    )
    args.log.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
