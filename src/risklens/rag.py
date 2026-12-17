"""Hybrid retrieval over the model documentation: BM25 + dense, fused with RRF.

Dense vectors come from any OpenAI-compatible /embeddings endpoint
(EmbeddingGemma on llama.cpp by default). Without one, BM25 alone is used.
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .llm import embed

TOKEN = re.compile(r"[a-z0-9_]+")


def tok(s: str) -> list[str]:
    return TOKEN.findall(s.lower())


class Retriever:
    def __init__(self, chunks: list[dict], use_dense: bool = True):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tok(c["text"]) for c in chunks])
        self.vecs = None
        if use_dense:
            try:
                v = np.array(embed([c["text"][:2000] for c in chunks]))
                self.vecs = v / np.linalg.norm(v, axis=1, keepdims=True)
            except Exception:  # no embedding server: BM25 only
                self.vecs = None

    def search(self, query: str, k: int = 4, must: list[str] | None = None) -> list[dict]:
        ranks = []
        s = self.bm25.get_scores(tok(query))
        ranks.append(np.argsort(-s))
        if self.vecs is not None:
            q = np.array(embed([query])[0])
            q = q / np.linalg.norm(q)
            ranks.append(np.argsort(-(self.vecs @ q)))
        fused = np.zeros(len(self.chunks))
        for rk in ranks:
            for pos, i in enumerate(rk):
                fused[i] += 1.0 / (60 + pos)
        order = list(np.argsort(-fused))
        # sections that describe the applicant's own reason codes always come first
        pinned = [i for i, c in enumerate(self.chunks) if must and any(c["title"] == f"Characteristic {m}" for m in must)]
        out = pinned + [i for i in order if i not in pinned]
        return [self.chunks[i] for i in out[:k]]
