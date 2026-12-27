"""Hybrid retrieval helpers: BM25 (pure Python) + reciprocal-rank fusion."""
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN_RE.findall((text or "").lower())


class BM25Index:
    def __init__(self, documents, *, k1=1.5, b=0.75):
        """documents: list of (doc_id, text)."""
        self.k1 = k1
        self.b = b
        self.doc_ids = [doc_id for doc_id, _ in documents]
        self._term_freqs = []
        self._doc_lengths = []
        doc_freq = Counter()
        for _, text in documents:
            tokens = tokenize(text)
            freqs = Counter(tokens)
            self._term_freqs.append(freqs)
            self._doc_lengths.append(len(tokens))
            doc_freq.update(freqs.keys())
        self._avg_len = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0
        )
        total = len(documents)
        self._idf = {
            term: math.log(1 + (total - count + 0.5) / (count + 0.5))
            for term, count in doc_freq.items()
        }

    def search(self, query, top_k=8):
        terms = tokenize(query)
        if not terms or not self.doc_ids:
            return []
        scores = []
        for idx, freqs in enumerate(self._term_freqs):
            length = self._doc_lengths[idx] or 1
            score = 0.0
            for term in terms:
                freq = freqs.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (
                    1 - self.b + self.b * length / (self._avg_len or 1)
                )
                score += self._idf.get(term, 0.0) * freq * (self.k1 + 1) / denom
            if score > 0:
                scores.append((self.doc_ids[idx], score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


def reciprocal_rank_fusion(ranked_lists, *, k=60, top_k=4):
    """Fuse ranked id lists. Returns [(doc_id, fused_score)] best first."""
    fused = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return ordered[:top_k]


class RetrievalCache:
    """Bounded exact-query cache for retrieval results.

    Safe here because the index is immutable for the life of the process:
    documents only change on restart, which rebuilds the index and starts
    with an empty cache. Keys are normalized (lowercase, collapsed
    whitespace); values are copied in and out so callers cannot mutate
    cached results. Not a semantic cache -- near-duplicate queries miss.
    """

    def __init__(self, max_entries=128):
        self.max_entries = max(1, int(max_entries))
        self._entries = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(query):
        return " ".join((query or "").lower().split())

    def get(self, query):
        key = self._key(query)
        if key not in self._entries:
            self.misses += 1
            return None
        self.hits += 1
        value = self._entries.pop(key)
        self._entries[key] = value  # mark most-recently used
        return list(value)

    def put(self, query, results):
        key = self._key(query)
        if not key:
            return
        self._entries.pop(key, None)
        self._entries[key] = list(results)
        while len(self._entries) > self.max_entries:
            self._entries.pop(next(iter(self._entries)))  # evict LRU

    def __len__(self):
        return len(self._entries)
