"""Majority baseline and sklearn text-classification pipelines built from a model spec.

A spec is a dict: family (logistic | linear_svm | complement_nb), strength (C for the linear
models, alpha for Complement NB), class_weight (None | "balanced"; NB has no class weights),
context (messages of history) and features (word | word+char | word+position | word+char+position).
Every vectorizer/encoder lives inside the Pipeline, so it is fitted only on the rows passed to fit().
Uses public sklearn APIs only; no code was copied from the ESConv model implementations.
"""
from collections import Counter
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

import config

TEXT, POSITION = 0, 1


def majority_label(y):
    counts = Counter(y)
    # Explicit alphabetical tie-breaking makes this independent of row order.
    return sorted(counts, key=lambda label: (-counts[label], label))[0]


def to_matrix(examples):
    """Two object columns: context text and past-only turn-position bin."""
    return np.array([[e["input"], e["position_bin"]] for e in examples], dtype=object)


def describe(spec):
    strength = "alpha" if spec["family"] == "complement_nb" else "C"
    weight = "" if spec["family"] == "complement_nb" else f", class_weight={spec['class_weight']}"
    return (f"{spec['family']} ({strength}={spec['strength']:g}{weight}), "
            f"context={spec['context']}, features={spec['features']}")


def build_pipeline(spec):
    parts = spec["features"].split("+")
    unknown = set(parts) - {"word", "char", "position"}
    if unknown or "word" not in parts:
        raise ValueError(f"Unsupported features: {spec['features']}")
    transformers = [("word", TfidfVectorizer(**config.WORD_TFIDF), TEXT)]
    if "char" in parts:
        transformers.append(("char", TfidfVectorizer(**config.CHAR_TFIDF), TEXT))
    if "position" in parts:
        transformers.append(("position", OneHotEncoder(handle_unknown="ignore"), [POSITION]))
    features = ColumnTransformer(transformers, sparse_threshold=1.0)
    family = spec["family"]
    if family == "logistic":
        classifier = LogisticRegression(C=spec["strength"], class_weight=spec["class_weight"],
                                        **config.LOGISTIC)
    elif family == "linear_svm":
        classifier = LinearSVC(C=spec["strength"], class_weight=spec["class_weight"],
                               **config.LINEAR_SVM)
    elif family == "complement_nb":
        classifier = ComplementNB(alpha=spec["strength"])
    else:
        raise ValueError(f"Unknown family: {family}")
    return Pipeline([("features", features), ("classifier", classifier)])


def fit_model(spec, X, y):
    """Fit and report whether the optimizer converged (warnings are recorded, not hidden)."""
    model = build_pipeline(spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged


def macro_f1_from_confusion(cm):
    """Macro F1 over all configured labels; a label with no support and no predictions scores 0,
    matching sklearn f1_score(labels=LABELS, average='macro', zero_division=0). Works on (..., K, K)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denominator = cm.sum(axis=-1) + cm.sum(axis=-2)
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return f1.mean(axis=-1)


def evaluate(y_true, y_pred):
    return {"n_examples": len(y_true), "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=config.LABELS,
                                 average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, labels=config.LABELS,
                                    average="weighted", zero_division=0),
            "per_class": classification_report(y_true, y_pred, labels=config.LABELS,
                                               output_dict=True, zero_division=0),
            "confusion_matrix_labels": config.LABELS,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=config.LABELS).tolist()}
