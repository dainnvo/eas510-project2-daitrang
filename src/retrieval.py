"""Retrieval responder: reuse a training supporter reply, optionally restricted to a strategy.

This is a deliberately simple, offline stand-in for a generative model: it can only return
replies written by ESConv supporters for other conversations. Nearest-neighbour response
selection is a standard dialogue baseline; the code uses sklearn TF-IDF and NumPy only.
"""
from collections import Counter
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import config

TOKEN = re.compile(r"[a-z0-9']+")


def tokens(text):
    return TOKEN.findall(text.lower())


class Retriever:
    def __init__(self, train_examples, replies):
        pool = [e for e in train_examples
                if len(tokens(replies.get(e["example_id"], ""))) >= config.RETRIEVAL["min_reply_words"]]
        self.ids = [e["example_id"] for e in pool]
        self.replies = [replies[e["example_id"]] for e in pool]
        self.strategies = np.array([e["label"] for e in pool])
        self.vectorizer = TfidfVectorizer(**config.RETRIEVAL["tfidf"]).fit([e["input"] for e in pool])
        self.matrix = self.vectorizer.transform([e["input"] for e in pool])

    def similarities(self, contexts):
        return (self.vectorizer.transform(contexts) @ self.matrix.T).toarray()

    def retrieve(self, contexts, strategies=None, batch=256):
        """Index of best pool reply per context; restrict to `strategies[i]` when given.
        Ties resolve to the lowest pool index (deterministic). Batched to bound memory."""
        best, scores = [], []
        for start in range(0, len(contexts), batch):
            sims = self.similarities(contexts[start:start + batch])
            if strategies is not None:
                allowed = self.strategies[None, :] == np.asarray(strategies[start:start + batch])[:, None]
                sims = np.where(allowed, sims, -np.inf)
            idx = sims.argmax(axis=1)
            best.append(idx)
            scores.append(sims[np.arange(len(idx)), idx])
        return np.concatenate(best), np.concatenate(scores)


def token_f1(candidate, reference):
    c, r = Counter(tokens(candidate)), Counter(tokens(reference))
    overlap = sum((c & r).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / sum(c.values()), overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def rouge_l(candidate, reference):
    a, b = tokens(candidate), tokens(reference)
    if not a or not b:
        return 0.0
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    lcs = previous[-1]
    if not lcs:
        return 0.0
    precision, recall = lcs / len(a), lcs / len(b)
    return 2 * precision * recall / (precision + recall)


def distinct_n(texts, n):
    grams = [tuple(t[i:i + n]) for t in map(tokens, texts) for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0
