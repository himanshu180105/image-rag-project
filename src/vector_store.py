"""Steps 4 & 5: Generate SBERT embeddings and store chunks in ChromaDB."""

from dataclasses import dataclass
import time
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunk import TextChunk


MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass
class VectorIndex:
    """Container holding the embedding model, ChromaDB collection, and stored chunks."""

    model_name: str
    model: SentenceTransformer
    embedding_dim: int
    embed_time_s: float
    collection_name: str
    collection: chromadb.Collection
    chunks: list[TextChunk]
    embeddings: np.ndarray


def load_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the SentenceTransformer model, preferring cached local files to avoid network delays."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def build_vector_index(
    chunks: list[TextChunk],
    model: SentenceTransformer | None = None,
    collection_name: str = "rolls_royce_collection",
    persist_dir: str | None = None,
) -> VectorIndex:
    """Embed chunks with all-MiniLM-L6-v2 (Step 4) and store them in ChromaDB (Step 5)."""
    if model is None:
        model = load_embedding_model(MODEL_NAME)

    texts = [c.text for c in chunks]
    t0 = time.perf_counter()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embed_time_s = time.perf_counter() - t0
    embeddings = np.asarray(embeddings, dtype=np.float32)

    client = (
        chromadb.PersistentClient(path=persist_dir)
        if persist_dir
        else chromadb.EphemeralClient()
    )
    existing = [col.name for col in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[{"page": c.page, "document": c.document, "chunk_id": c.chunk_id} for c in chunks],
    )

    dim = int(model.get_embedding_dimension())
    return VectorIndex(
        model_name=f"sentence-transformers/{MODEL_NAME}",
        model=model,
        embedding_dim=dim,
        embed_time_s=embed_time_s,
        collection_name=collection_name,
        collection=collection,
        chunks=chunks,
        embeddings=embeddings,
    )
