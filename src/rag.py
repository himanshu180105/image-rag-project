"""Steps 6 & 7: Naive dense search, Hybrid search (BM25 + Dense + RRF), and grounded answering."""

from dataclasses import dataclass
import re
import numpy as np
from rank_bm25 import BM25Okapi

from src.vector_store import VectorIndex


STOPWORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "the", "a", "an", "and", "or", "but", "if", "of", "in", "on", "at", "to",
    "for", "with", "from", "by", "as", "into", "about", "like", "than", "that",
    "this", "these", "those", "it", "its", "they", "them", "their",
    "do", "does", "did", "can", "could", "would", "should", "will", "have", "has", "had",
    "describe", "describes", "described", "description", "call", "called", "known",
    "say", "says", "said", "mean", "means", "tagline", "slogan", "title", "subtitle",
    "text", "model", "models", "car", "cars", "automobile", "vehicle", "vehicles",
    "document", "collection", "gallery", "page", "pages", "listed", "mentioned",
    "shown", "featured", "kind", "type", "rolls", "royce",
}


@dataclass
class RetrievedChunk:
    """A retrieved chunk with dense, BM25, and RRF ranking signals."""

    chunk_id: str
    page: int
    document: str
    text: str
    dense_rank: int | None
    dense_score: float
    bm25_rank: int | None
    bm25_score: float
    rrf_score: float


@dataclass
class AnswerResult:
    """Final RAG response with citation, retrieved sources, and refusal status."""

    question: str
    answer: str
    retrieved: list[RetrievedChunk]
    top_score: float
    threshold: float
    refused: bool
    latency_s: float = 0.0


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used for BM25 and lexical grounding."""
    return re.findall(r"[a-z0-9]+", text.lower())


class RAGRetriever:
    """Supports both Naive Dense Search and Hybrid (BM25 + Dense + RRF) retrieval."""

    def __init__(self, index: VectorIndex, rrf_k: int = 60, dense_threshold: float = 0.30):
        self.index = index
        self.rrf_k = rrf_k
        self.dense_threshold = dense_threshold
        self.chunk_by_id = {c.chunk_id: c for c in index.chunks}
        self.corpus_tokens = [tokenize(c.text) for c in index.chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        self._chunk_term_cache: dict[str, set[str]] = {
            c.chunk_id: set(tokenize(c.text)) for c in index.chunks
        }

    def _dense_search_all(self, query: str) -> list[tuple[str, int, float]]:
        """Query ChromaDB for all chunks ordered by cosine similarity."""
        n_total = len(self.index.chunks)
        q_emb = self.index.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        res = self.index.collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=n_total,
            include=["distances"],
        )
        ids = res["ids"][0]
        distances = res["distances"][0]
        ranked: list[tuple[str, int, float]] = []
        for rank_idx, (cid, dist) in enumerate(zip(ids, distances), start=1):
            sim = float(1.0 - dist)
            ranked.append((cid, rank_idx, sim))
        return ranked

    def retrieve_naive(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Step 8A baseline: plain Top-K dense vector search from ChromaDB."""
        dense_ranked = self._dense_search_all(query)[:top_k]
        results: list[RetrievedChunk] = []
        for cid, d_rank, d_score in dense_ranked:
            ch = self.chunk_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    page=ch.page,
                    document=ch.document,
                    text=ch.text,
                    dense_rank=d_rank,
                    dense_score=d_score,
                    bm25_rank=None,
                    bm25_score=0.0,
                    rrf_score=d_score,
                )
            )
        return results

    def retrieve_hybrid(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Step 6: BM25 + Dense Vector Search merged with Reciprocal Rank Fusion (RRF)."""
        dense_all = self._dense_search_all(query)
        dense_rank_map = {cid: r for cid, r, _ in dense_all}
        dense_score_map = {cid: s for cid, _, s in dense_all}

        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.index.chunks))
        bm25_pairs = [
            (self.index.chunks[i].chunk_id, float(bm25_scores[i]))
            for i in range(len(self.index.chunks))
            if bm25_scores[i] > 0.0
        ]
        bm25_pairs.sort(key=lambda x: x[1], reverse=True)
        bm25_rank_map = {cid: r for r, (cid, _) in enumerate(bm25_pairs, start=1)}
        bm25_score_map = {cid: s for cid, s in bm25_pairs}

        fused: list[RetrievedChunk] = []
        for ch in self.index.chunks:
            cid = ch.chunk_id
            d_rank = dense_rank_map.get(cid)
            b_rank = bm25_rank_map.get(cid)
            rrf = 0.0
            if d_rank is not None:
                rrf += 1.0 / (self.rrf_k + d_rank)
            if b_rank is not None:
                rrf += 1.0 / (self.rrf_k + b_rank)
            fused.append(
                RetrievedChunk(
                    chunk_id=cid,
                    page=ch.page,
                    document=ch.document,
                    text=ch.text,
                    dense_rank=d_rank,
                    dense_score=dense_score_map.get(cid, 0.0),
                    bm25_rank=b_rank,
                    bm25_score=bm25_score_map.get(cid, 0.0),
                    rrf_score=rrf,
                )
            )

        fused.sort(key=lambda x: (x.rrf_score, x.dense_score), reverse=True)
        return fused[:top_k]

    def _is_answer_supported(self, query: str, top_chunk: RetrievedChunk) -> bool:
        """Verify both dense similarity and predicate grounding to prevent unsupported answers."""
        if top_chunk.dense_score < self.dense_threshold:
            return False

        # Extract meaningful content terms beyond generic question/brand words.
        q_terms = [t for t in tokenize(query) if t not in STOPWORDS and len(t) >= 2]
        if not q_terms:
            return True

        chunk_terms = self._chunk_term_cache[top_chunk.chunk_id]
        # Separate terms that match the chunk directly from unmatched predicate terms.
        unmatched = [t for t in q_terms if t not in chunk_terms and not any(t in ct or ct in t for ct in chunk_terms)]
        if not unmatched:
            return True

        # Compare unmatched predicate terms only against non-stopword content tokens of the chunk
        # (excluding terms already matched by the entity name) to avoid false matches on "the"/"royce".
        matched_terms = [t for t in q_terms if t not in unmatched]
        target_tokens = [ct for ct in chunk_terms if ct not in STOPWORDS and ct not in matched_terms]
        if not target_tokens:
            return False

        unmatched_embs = self.index.model.encode(unmatched, normalize_embeddings=True, show_progress_bar=False)
        target_embs = self.index.model.encode(target_tokens, normalize_embeddings=True, show_progress_bar=False)
        sim_matrix = np.matmul(unmatched_embs, target_embs.T)
        max_sims = np.max(sim_matrix, axis=1)

        # Require unmatched predicate terms to be semantically grounded in the chunk's content tokens.
        supported_count = sum(1 for s in max_sims if float(s) >= 0.48)
        if supported_count == 0:
            return False
        return (len(matched_terms) + supported_count) / len(q_terms) >= 0.6

    def answer(self, query: str, mode: str = "hybrid", top_k: int = 3) -> AnswerResult:
        """Step 7: Retrieve Top-K chunks and return a strictly grounded answer with page citation."""
        import time

        t0 = time.perf_counter()
        retrieved = (
            self.retrieve_hybrid(query, top_k=top_k)
            if mode == "hybrid"
            else self.retrieve_naive(query, top_k=top_k)
        )
        if not retrieved:
            return AnswerResult(
                question=query,
                answer="I couldn't find this in the document.",
                retrieved=[],
                top_score=0.0,
                threshold=self.dense_threshold,
                refused=True,
                latency_s=time.perf_counter() - t0,
            )

        best = retrieved[0]
        if not self._is_answer_supported(query, best):
            return AnswerResult(
                question=query,
                answer="I couldn't find this in the document.",
                retrieved=retrieved,
                top_score=best.dense_score,
                threshold=self.dense_threshold,
                refused=True,
                latency_s=time.perf_counter() - t0,
            )

        answer_text = f"{best.text} [page {best.page}]"
        return AnswerResult(
            question=query,
            answer=answer_text,
            retrieved=retrieved,
            top_score=best.dense_score,
            threshold=self.dense_threshold,
            refused=False,
            latency_s=time.perf_counter() - t0,
        )
