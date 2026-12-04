"""Frozen BGE embeddings and exact normalized FAISS retrieval."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from nlp_final.io import read_json, write_json
from nlp_final.models import Hit, Passage


class BGERetriever:
    def __init__(
        self, model: str = "BAAI/bge-base-en-v1.5", *, batch_size: int = 32, device: str = "auto"
    ) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self.device = device
        self.model: Any = None
        self.passages: list[Passage] = []
        self.index: Any = None

    def encoder(self) -> Any:
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {} if self.device == "auto" else {"device": self.device}
            self.model = SentenceTransformer(self.model_name, **kwargs)
        return self.model

    def tokenizer(self) -> Any:
        tokenizer = getattr(self.encoder(), "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError(f"Embedding model {self.model_name!r} does not expose a tokenizer")
        return tokenizer

    def build(self, passages: list[Passage]) -> None:
        import faiss

        if not passages or len({p.id for p in passages}) != len(passages):
            raise ValueError("Index requires nonempty passages with unique IDs")
        self.passages = passages
        vectors = (
            self.encoder()
            .encode(
                [p.visible_text() for p in passages],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
                batch_size=self.batch_size,
            )
            .astype("float32")
        )
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def save(self, directory: str | Path) -> None:
        import faiss

        if self.index is None:
            raise RuntimeError("No index has been built")
        Path(directory).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(Path(directory) / "index.faiss"))
        write_json(
            Path(directory) / "metadata.json",
            {"model": self.model_name, "passages": [asdict(p) for p in self.passages]},
        )

    @classmethod
    def load(
        cls, directory: str | Path, *, batch_size: int = 32, device: str = "auto"
    ) -> BGERetriever:
        import faiss

        data = read_json(Path(directory) / "metadata.json")
        obj = cls(data["model"], batch_size=batch_size, device=device)
        obj.passages = [Passage(**p) for p in data["passages"]]
        obj.index = faiss.read_index(str(Path(directory) / "index.faiss"))
        if obj.index.ntotal != len(obj.passages):
            raise ValueError("FAISS index and passage metadata are inconsistent")
        return obj

    def retrieve(self, question: str, top_k: int) -> list[Hit]:
        if self.index is None or not self.passages:
            raise RuntimeError("Build or load the index before retrieval")
        if top_k <= 0 or not question.strip():
            raise ValueError("Retrieval requires a nonempty query and positive top_k")
        vector = (
            self.encoder()
            .encode(
                ["Represent this sentence for searching relevant passages: " + question],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            .astype("float32")
        )
        scores, indices = self.index.search(vector, min(top_k, len(self.passages)))
        return [
            Hit(rank, self.passages[int(i)], float(s))
            for rank, (s, i) in enumerate(zip(scores[0], indices[0], strict=True), 1)
        ]
