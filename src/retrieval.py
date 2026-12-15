"""Hybrid retrieval: BM25 + dense embeddings, fused with RRF, reranked by a cross-encoder.

Used by System A directly and by System B through tool_search_catalog, so both
systems share exactly the same retriever.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from corpus import NAME_TO_CODE, Corpus

CODE_TO_NAME = {"AMST": "American Studies", "ANTH": "Anthropology", "AHIS": "Art History",
                "BIOL": "Biology", "CHEM": "Chemistry", "CLCV": "Classical Studies",
                "MATH": "Mathematics", "PHYS": "Physics", "CPSC": "Computer Science",
                "ECON": "Economics", "ENGR": "Engineering", "NESC": "Neuroscience"}


def expand_query(q: str) -> str:
    """'BIOL 308' -> 'BIOL Biology 308': the catalog spells department names out."""
    for code, name in CODE_TO_NAME.items():
        q = re.sub(rf"\b{code}\b", f"{code} {name}", q)
    return q


def tokenize(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class HybridRetriever:
    def __init__(self, corpus: Corpus, dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 bm25_k1: float = 1.5, bm25_b: float = 0.75, rrf_k: int = 60, verbose: bool = True):
        self.corpus = corpus
        self.ids = [d["doc_id"] for d in corpus.docs]
        self.texts = [f"{d['title']} {d['text']}" for d in corpus.docs]
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts], k1=bm25_k1, b=bm25_b)
        self.dense_backend = "none"
        self.reranker = None
        try:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(dense_model)
            self.doc_emb = self.encoder.encode(self.texts, normalize_embeddings=True, batch_size=32,
                                               show_progress_bar=False)
            self.dense_backend = dense_model
        except Exception as e:  # offline fallback so the code still runs without model downloads
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            self.doc_tfidf = self.tfidf.fit_transform(self.texts)
            self.dense_backend = "tfidf-fallback"
            if verbose:
                print(f"[retrieval] dense model unavailable ({type(e).__name__}); using TF-IDF fallback")
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(rerank_model)
            self.rerank_backend = rerank_model
        except Exception as e:
            self.rerank_backend = "none"
            if verbose:
                print(f"[retrieval] reranker unavailable ({type(e).__name__}); hybrid results are not reranked")
        if verbose:
            print(f"[retrieval] BM25 k1={bm25_k1} b={bm25_b} | dense={self.dense_backend} | rerank={self.rerank_backend}")

    # ---- individual retrievers ------------------------------------------
    def bm25_search(self, q: str, k: int = 10) -> List[Tuple[str, float]]:
        s = self.bm25.get_scores(tokenize(expand_query(q)))
        idx = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in idx]

    def dense_search(self, q: str, k: int = 10) -> List[Tuple[str, float]]:
        q = expand_query(q)
        if self.dense_backend == "tfidf-fallback":
            s = (self.doc_tfidf @ self.tfidf.transform([q]).T).toarray().ravel()
        else:
            s = self.doc_emb @ self.encoder.encode([q], normalize_embeddings=True)[0]
        idx = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in idx]

    def rrf_search(self, q: str, k: int = 10, depth: int = 50) -> List[Tuple[str, float]]:
        fused: Dict[str, float] = {}
        for ranking in (self.bm25_search(q, depth), self.dense_search(q, depth)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def search(self, q: str, k: int = 10, candidates: int = 30) -> List[str]:
        """Hybrid (RRF) retrieval, then cross-encoder reranking of the top candidates."""
        cands = [d for d, _ in self.rrf_search(q, max(k, candidates))]
        if self.reranker is not None:
            scores = self.reranker.predict([(q, self.corpus.by_id[d]["text"][:2000]) for d in cands])
            cands = [d for _, d in sorted(zip(scores, cands), key=lambda x: -x[0])]
        return cands[:k]

    def all_rankings(self, q: str, k: int = 10) -> Dict[str, List[str]]:
        return {"bm25": [d for d, _ in self.bm25_search(q, k)],
                "dense": [d for d, _ in self.dense_search(q, k)],
                "hybrid_rrf": [d for d, _ in self.rrf_search(q, k)],
                "hybrid_rerank": self.search(q, k)}
