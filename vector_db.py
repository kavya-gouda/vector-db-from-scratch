"""A minimal in-memory vector database built on NumPy.

Every document is encoded into a unit-length vector, so a plain dot product
between two vectors equals their cosine similarity. Searching the whole corpus
is then a single matrix-vector multiply.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Hit:
    """One search result."""

    text: str
    score: float
    meta: dict


class VectorDB:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        # Imported here so that importing this module stays cheap.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # Renamed in sentence-transformers 5.x; fall back for older versions.
        get_dim = getattr(
            self.model, "get_embedding_dimension", None
        ) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self.texts: list[str] = []
        self.meta: list[dict] = []
        self.vectors = np.empty((0, self.dim), dtype=np.float32)

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return len(self.texts)

    def __repr__(self) -> str:
        return f"VectorDB({len(self)} docs, dim={self.dim}, model='{self.model_name}')"

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into unit-length float32 vectors, shape (n, dim)."""
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,  # length 1 => dot product == cosine
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    # --------------------------------------------------------------------- add
    def add(self, texts: list[str], metadata: list[dict] | None = None) -> None:
        """Encode and store documents. Texts, metadata and vectors stay aligned."""
        if isinstance(texts, str):
            raise TypeError("add() takes a list of strings, not a single string")
        texts = list(texts)
        if not all(isinstance(t, str) for t in texts):
            raise TypeError("add() takes a list of strings")

        if metadata is None:
            metadata = [{} for _ in texts]
        else:
            metadata = list(metadata)
        if len(metadata) != len(texts):
            raise ValueError(
                f"got {len(texts)} texts but {len(metadata)} metadata entries; "
                "they must line up one-to-one"
            )
        if not all(isinstance(m, dict) for m in metadata):
            raise TypeError("each metadata entry must be a dict")
        if not texts:
            return

        # Encode first: if it fails, nothing has been modified.
        new_vectors = self._encode(texts)
        self.texts.extend(texts)
        self.meta.extend(dict(m) for m in metadata)
        self.vectors = np.vstack([self.vectors, new_vectors])

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int = 5, where: dict | None = None) -> list[Hit]:
        """Return up to k documents most similar to query, best first.

        `where` keeps only documents whose metadata matches on every given key.
        The filter is applied before ranking, so fewer than k hits may return.
        """
        if not isinstance(query, str):
            raise TypeError("search() takes a query string")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        if where is not None and not isinstance(where, dict):
            raise TypeError("where must be a dict")
        if len(self) == 0:
            return []

        if where:
            candidates = np.array(
                [
                    i
                    for i, m in enumerate(self.meta)
                    if all(key in m and m[key] == value for key, value in where.items())
                ],
                dtype=np.intp,
            )
        else:
            candidates = np.arange(len(self), dtype=np.intp)
        if candidates.size == 0:
            return []

        query_vector = self._encode([query])[0]
        scores = self.vectors[candidates] @ query_vector

        k = min(k, candidates.size)
        # argpartition finds the top k without sorting everything; then sort just those.
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]

        return [
            Hit(
                text=self.texts[candidates[i]],
                score=float(scores[i]),
                meta=self.meta[candidates[i]],
            )
            for i in top
        ]

    # ------------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> None:
        """Write vectors.npy (compact) and store.json (human-readable)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        store = {"model": self.model_name, "texts": self.texts, "meta": self.meta}
        (directory / "store.json").write_text(
            json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def load(self, directory: str | Path) -> None:
        """Replace this index with one saved by save().

        Refuses an index built by a different model: embeddings only mean
        something relative to the model that produced them.
        """
        directory = Path(directory)
        store = json.loads((directory / "store.json").read_text(encoding="utf-8"))
        vectors = np.load(directory / "vectors.npy")

        if store["model"] != self.model_name:
            raise ValueError(
                f"index was built with '{store['model']}', "
                f"but this VectorDB uses '{self.model_name}'"
            )
        if not (len(store["texts"]) == len(store["meta"]) == len(vectors)):
            raise ValueError("saved index is corrupt: texts, metadata and vectors differ in length")
        if len(vectors) and vectors.shape[1] != self.dim:
            raise ValueError(f"saved vectors have dim {vectors.shape[1]}, expected {self.dim}")

        self.texts = store["texts"]
        self.meta = store["meta"]
        self.vectors = vectors.astype(np.float32, copy=False)
