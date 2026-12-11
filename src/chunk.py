"""Step 3: Semantic chunking using sentence embedding similarity (never across pages)."""

from dataclasses import dataclass
import re
import numpy as np
from sentence_transformers import SentenceTransformer

from src.clean import CleanedPage


@dataclass
class TextChunk:
    """A semantic chunk with preserved document and page metadata."""

    chunk_id: str
    document: str
    page: int
    text: str


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on sentence-ending punctuation."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def semantic_chunk_pages(
    cleaned_pages: list[CleanedPage],
    model: SentenceTransformer,
    similarity_threshold: float = 0.3,
    min_chars: int = 120,
    max_chars: int = 700,
) -> list[TextChunk]:
    """Group sentences on each page into semantic chunks without crossing page boundaries."""
    chunks: list[TextChunk] = []

    for page_obj in cleaned_pages:
        sentences = split_sentences(page_obj.cleaned_text)
        if not sentences:
            continue

        if len(sentences) == 1:
            chunks.append(
                TextChunk(
                    chunk_id=f"p{page_obj.page}_c00",
                    document=page_obj.document,
                    page=page_obj.page,
                    text=sentences[0],
                )
            )
            continue

        sent_embs = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        grouped: list[str] = []
        current_sents: list[str] = [sentences[0]]

        for idx in range(1, len(sentences)):
            sim = float(np.dot(sent_embs[idx - 1], sent_embs[idx]))
            candidate = " ".join(current_sents + [sentences[idx]])
            current_text = " ".join(current_sents)

            should_split = len(candidate) > max_chars or (
                sim < similarity_threshold and len(current_text) >= min_chars
            )
            if should_split:
                grouped.append(current_text)
                current_sents = [sentences[idx]]
            else:
                current_sents.append(sentences[idx])

        if current_sents:
            last_text = " ".join(current_sents)
            if grouped and len(last_text) < min_chars and len(grouped[-1]) + len(last_text) + 1 <= max_chars:
                grouped[-1] = f"{grouped[-1]} {last_text}"
            else:
                grouped.append(last_text)

        for c_idx, chunk_text in enumerate(grouped):
            chunks.append(
                TextChunk(
                    chunk_id=f"p{page_obj.page}_c{c_idx:02d}",
                    document=page_obj.document,
                    page=page_obj.page,
                    text=chunk_text,
                )
            )

    return chunks
