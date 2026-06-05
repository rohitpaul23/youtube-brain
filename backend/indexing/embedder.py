"""
Step 4b — Embedding model
==========================
Converts chunk text into dense vectors using sentence-transformers.
Runs entirely locally — no API key, no cost, no data leaves the machine.

Changes from v1:
  - ADDED: normalize_embeddings=True — L2-normalises vectors at encode time.
    Without this, stored magnitudes vary by text length. Normalising means
    cosine similarity == dot product, which is required for Qdrant's
    dot-product mode and makes switching index metrics safe.
  - FIXED: Batching conflict removed. v1 had two conflicting batch levels:
    batch_embed_chunks(batch_size=32) split chunks into groups, then
    embed_chunks() called encode() on each group as a whole. Now embed_texts()
    passes all texts to encode() at once and lets sentence-transformers handle
    its own internal batching (which is already optimised for the device).
  - ADDED: show_progress_bar is now auto-enabled for large inputs (>100 texts).
    Embedding 40k chunks takes several minutes on CPU — visibility matters.
  - DOCUMENTED: embed_chunks mutates input dicts in place (adds 'embedding' key).
    This is intentional for the pipeline — documented clearly rather than hidden.
"""

import logging
from typing import List, Optional, Dict

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Default model: strong retrieval quality, small size, fast on CPU
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    """
    Embed text using sentence-transformers. Runs locally, completely free.

    All vectors are L2-normalised (unit norm) so cosine similarity == dot product.
    This is required for correct behaviour in Qdrant's dot-product mode and makes
    the stored vectors directly comparable without any per-query normalisation.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        """
        Args:
            model_name: Hugging Face model ID.
                        If no '/' is present, 'sentence-transformers/' is prepended.

        Model options (all free, local):

        | Model                         | Dims | Size   | Speed (CPU)  | Quality |
        |-------------------------------|------|--------|--------------|---------|
        | all-MiniLM-L6-v2 (default)    | 384  | 22MB   | ~14k/sec     | Good    |
        | all-mpnet-base-v2             | 768  | 420MB  | ~2k/sec      | Better  |
        | BAAI/bge-large-en-v1.5        | 1024 | 1.3GB  | ~500/sec     | Best    |

        For this project, all-MiniLM-L6-v2 is the right default:
          - Fast enough to index 200 videos in ~10 minutes on CPU
          - 22MB (downloads once, cached)
          - Adequate quality for the retrieval stack we're building
          - Upgrade to bge-large later if recall metrics disappoint
        """
        # Normalise model name
        if "/" not in model_name:
            model_name = f"sentence-transformers/{model_name}"

        self.model_name = model_name
        logger.info("Loading embedding model: %s", model_name)

        try:
            self.model = SentenceTransformer(model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(
                "Model loaded: %s — embedding dim: %d",
                model_name, self.embedding_dim
            )
        except Exception as e:
            logger.error("Failed to load model '%s': %s", model_name, e)
            raise

    # ── Core embedding methods ─────────────────────────────────────────────

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of text strings into L2-normalised dense vectors.

        Args:
            texts: List of strings. Empty strings are embedded as zero vectors
                   after the fact — encode() handles them safely.

        Returns:
            np.ndarray of shape (len(texts), embedding_dim), dtype float32.
            Every row is a unit-norm vector (L2 norm == 1.0).

        Note:
            sentence-transformers handles its own internal batching inside encode().
            Do not split texts into smaller groups before calling this — pass all
            texts at once and let the library optimise batch size for your hardware.
        """
        if not texts:
            logger.warning("embed_texts called with empty list")
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        # show_progress_bar auto-enables for large inputs so long indexing runs
        # give visible feedback in the terminal
        show_progress = len(texts) > 100

        logger.info("Embedding %d texts (progress_bar=%s)", len(texts), show_progress)

        embeddings: np.ndarray = self.model.encode(
            texts,
            normalize_embeddings=True,   # L2 normalise — cosine == dot product
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        # Ensure consistent dtype regardless of device (GPU may return float16)
        embeddings = embeddings.astype(np.float32)

        logger.info("Embedded %d texts → shape %s", len(texts), embeddings.shape)
        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        """
        Embed a single text string. Used at query time.

        Args:
            text: Query string.

        Returns:
            1D np.ndarray of shape (embedding_dim,), L2-normalised.
        """
        return self.embed_texts([text])[0]

    def embed_chunks(
        self,
        chunks: List[Dict],
        text_key: str = "text",
    ) -> List[Dict]:
        """
        Embed a list of chunk dicts in place.

        Mutates each dict by adding an 'embedding' key. This is intentional:
        the pipeline passes chunks through multiple stages by reference, so
        adding to the dict is cheaper and simpler than building new dicts.
        The caller's list will have embeddings attached after this call.

        Args:
            chunks:   List of dicts that each contain a text_key field.
            text_key: The dict key holding the text to embed (default: 'text').

        Returns:
            The same list, with each dict now containing:
              chunk["embedding"]: np.ndarray of shape (embedding_dim,)

        Example:
            chunks = [{"text": "...", "video_id": "...", ...}, ...]
            embedder.embed_chunks(chunks)
            # Now: chunks[0]["embedding"].shape == (384,)
        """
        if not chunks:
            return chunks

        texts = [c.get(text_key, "") for c in chunks]
        embeddings = self.embed_texts(texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding

        return chunks

    # ── Query embedding ────────────────────────────────────────────────────

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a user query for retrieval.

        Functionally identical to embed_single — kept as a separate method
        because some embedding models (e5, bge) need different prefixes for
        queries vs documents. If you upgrade to bge-large, override this
        method to prepend "Represent this sentence for searching relevant
        passages: " to the query text.

        Args:
            query: The user's question string.

        Returns:
            1D np.ndarray of shape (embedding_dim,), L2-normalised.
        """
        return self.embed_single(query)

    # ── Utilities ──────────────────────────────────────────────────────────

    def get_model_info(self) -> dict:
        """Return model metadata for logging and API responses."""
        return {
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "normalised": True,
        }


# Type alias — import Dict from typing at top of any file using this
from typing import Dict  # noqa: E402 (placed here to not clutter the top imports)