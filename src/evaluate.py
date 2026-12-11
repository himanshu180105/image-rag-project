"""Step 8: Evaluate Naive RAG vs Required Hybrid RAG against golden_test_set.csv."""

import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from src.rag import AnswerResult, RAGRetriever, STOPWORDS, tokenize


@dataclass
class QuestionEval:
    """Evaluation metrics for a single test question on one pipeline."""

    pipeline: str
    qid: str
    in_scope: bool
    hit_at_3: float | None
    rr: float | None
    correctness: float | None
    faithfulness: float | None
    refused: bool
    wrongly_refused: bool
    latency_s: float


@dataclass
class PipelineSummary:
    """Aggregate evaluation metrics for one pipeline."""

    pipeline: str
    hit_at_3: float
    mrr: float
    correctness: float
    faithfulness: float
    refusal_rate: float
    refused_correct: int
    refused_total: int
    wrongly_refused: int
    avg_latency_s: float


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and t != "page"}


def compute_correctness(
    predicted_answer: str,
    reference_answer: str,
    retriever: RAGRetriever,
) -> float:
    """Combine content-token F1 and SBERT cosine similarity against the reference answer."""
    pred_clean = predicted_answer.split("[page")[0].strip()
    ref_clean = reference_answer.strip()
    if not pred_clean or not ref_clean:
        return 0.0

    pred_toks = _content_tokens(pred_clean)
    ref_toks = _content_tokens(ref_clean)
    if pred_toks and ref_toks:
        overlap = len(pred_toks & ref_toks)
        prec = overlap / len(pred_toks)
        rec = overlap / len(ref_toks)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        f1 = 0.0

    embs = retriever.index.model.encode(
        [pred_clean, ref_clean], normalize_embeddings=True, show_progress_bar=False
    )
    sem_sim = max(0.0, float(np.dot(embs[0], embs[1])))
    return round(0.5 * f1 + 0.5 * sem_sim, 4)


def compute_faithfulness(result: AnswerResult) -> float:
    """Measure the fraction of answer tokens grounded in the retrieved chunks."""
    if result.refused:
        return 1.0
    pred_clean = result.answer.split("[page")[0].strip()
    ans_toks = tokenize(pred_clean)
    if not ans_toks:
        return 0.0
    ctx_toks = set()
    for ch in result.retrieved:
        ctx_toks.update(tokenize(ch.text))
    grounded = sum(1 for t in ans_toks if t in ctx_toks)
    return round(grounded / len(ans_toks), 4)


def load_golden_test_set(csv_path: str | Path) -> list[dict]:
    """Load golden_test_set.csv rows."""
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_pipeline(
    retriever: RAGRetriever,
    test_rows: list[dict],
    mode: str,
    pipeline_label: str,
    top_k: int = 3,
) -> tuple[list[QuestionEval], PipelineSummary]:
    """Run all test questions through one pipeline mode and compute K=3 metrics."""
    evals: list[QuestionEval] = []

    for row in test_rows:
        qid = row["id"]
        question = row["question"]
        reference = row["reference_answer"]
        in_scope = row["in_scope"].strip().lower() in {"true", "1", "yes"}
        expected_page = int(row["expected_page"]) if row.get("expected_page", "").strip() else None

        res = retriever.answer(question, mode=mode, top_k=top_k)

        if in_scope:
            retrieved_pages = [ch.page for ch in res.retrieved]
            hit = 1.0 if expected_page in retrieved_pages else 0.0
            rr = 0.0
            if expected_page in retrieved_pages:
                rank_idx = retrieved_pages.index(expected_page) + 1
                rr = 1.0 / rank_idx
            wrongly_refused = res.refused
            correctness = 0.0 if res.refused else compute_correctness(res.answer, reference, retriever)
            faithfulness = compute_faithfulness(res)
            evals.append(
                QuestionEval(
                    pipeline=pipeline_label,
                    qid=qid,
                    in_scope=True,
                    hit_at_3=hit,
                    rr=round(rr, 4),
                    correctness=correctness,
                    faithfulness=faithfulness,
                    refused=res.refused,
                    wrongly_refused=wrongly_refused,
                    latency_s=res.latency_s,
                )
            )
        else:
            evals.append(
                QuestionEval(
                    pipeline=pipeline_label,
                    qid=qid,
                    in_scope=False,
                    hit_at_3=None,
                    rr=None,
                    correctness=None,
                    faithfulness=None,
                    refused=res.refused,
                    wrongly_refused=False,
                    latency_s=res.latency_s,
                )
            )

    in_scope_evals = [e for e in evals if e.in_scope]
    out_scope_evals = [e for e in evals if not e.in_scope]
    refused_correct = sum(1 for e in out_scope_evals if e.refused)
    refused_total = len(out_scope_evals)

    summary = PipelineSummary(
        pipeline=pipeline_label,
        hit_at_3=float(np.mean([e.hit_at_3 for e in in_scope_evals])) if in_scope_evals else 0.0,
        mrr=float(np.mean([e.rr for e in in_scope_evals])) if in_scope_evals else 0.0,
        correctness=float(np.mean([e.correctness for e in in_scope_evals])) if in_scope_evals else 0.0,
        faithfulness=float(np.mean([e.faithfulness for e in in_scope_evals])) if in_scope_evals else 0.0,
        refusal_rate=(refused_correct / refused_total) if refused_total else 0.0,
        refused_correct=refused_correct,
        refused_total=refused_total,
        wrongly_refused=sum(1 for e in in_scope_evals if e.wrongly_refused),
        avg_latency_s=float(np.mean([e.latency_s for e in evals])) if evals else 0.0,
    )
    return evals, summary


def save_results_csv(
    output_path: str | Path,
    naive_evals: list[QuestionEval],
    hybrid_evals: list[QuestionEval],
    naive_summary: PipelineSummary,
    hybrid_summary: PipelineSummary,
) -> None:
    """Write per-question comparison and summary rows to results.csv."""
    fieldnames = [
        "row_type",
        "pipeline",
        "id",
        "in_scope",
        "hit_at_3",
        "rr_or_mrr",
        "correctness",
        "faithfulness",
        "refused",
        "refusal_rate",
        "wrongly_refused",
        "latency_s",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in naive_evals + hybrid_evals:
            writer.writerow(
                {
                    "row_type": "question",
                    "pipeline": e.pipeline,
                    "id": e.qid,
                    "in_scope": e.in_scope,
                    "hit_at_3": f"{e.hit_at_3:.2f}" if e.hit_at_3 is not None else "-",
                    "rr_or_mrr": f"{e.rr:.2f}" if e.rr is not None else "-",
                    "correctness": f"{e.correctness:.2f}" if e.correctness is not None else "-",
                    "faithfulness": f"{e.faithfulness:.2f}" if e.faithfulness is not None else "-",
                    "refused": "yes" if e.refused else "no",
                    "refusal_rate": "-",
                    "wrongly_refused": int(e.wrongly_refused),
                    "latency_s": f"{e.latency_s:.4f}",
                }
            )
        for s in (naive_summary, hybrid_summary):
            writer.writerow(
                {
                    "row_type": "summary",
                    "pipeline": s.pipeline,
                    "id": "SUMMARY",
                    "in_scope": "all",
                    "hit_at_3": f"{s.hit_at_3:.2f}",
                    "rr_or_mrr": f"{s.mrr:.2f}",
                    "correctness": f"{s.correctness:.2f}",
                    "faithfulness": f"{s.faithfulness:.2f}",
                    "refused": f"{s.refused_correct}/{s.refused_total}",
                    "refusal_rate": f"{s.refusal_rate:.2f}",
                    "wrongly_refused": s.wrongly_refused,
                    "latency_s": f"{s.avg_latency_s:.4f}",
                }
            )
