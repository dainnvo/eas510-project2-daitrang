"""Conversation-level (cluster) bootstrap for classification and paired per-item metrics.

Examples from one conversation share context, so resampling individual examples would
understate uncertainty. Each replicate draws conversations with replacement and recomputes
the metric from the pooled confusion matrix (or mean per-item score).
"""
import numpy as np

import config
from src.models import macro_f1_from_confusion

INDEX = {label: k for k, label in enumerate(config.LABELS)}


def conversation_weights(n_groups, resamples=config.BOOTSTRAP_RESAMPLES, seed=config.SEED):
    """Replicate x group counts; shared across models so differences are paired."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=resamples)


def group_confusions(groups, y_true, y_pred, order):
    position = {g: k for k, g in enumerate(order)}
    cms = np.zeros((len(order), len(config.LABELS), len(config.LABELS)))
    for g, t, p in zip(groups, y_true, y_pred):
        cms[position[g], INDEX[t], INDEX[p]] += 1
    return cms


def _interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return {"ci95_low": float(low), "ci95_high": float(high)}


def bootstrap_classification(groups, y_true, predictions, reference=None):
    """95% percentile intervals for macro-F1 and accuracy per model, plus paired differences
    against `reference` (fraction of replicates where the difference is <= 0 is reported)."""
    order = sorted(set(groups))
    weights = conversation_weights(len(order))
    out = {"resamples": len(weights), "unit": "conversation", "n_conversations": len(order),
           "models": {}, "paired_differences": {}}
    replicates = {}
    for name, y_pred in predictions.items():
        cms = group_confusions(groups, y_true, y_pred, order)
        boot = np.tensordot(weights, cms, axes=1)
        f1 = macro_f1_from_confusion(boot)
        acc = np.trace(boot, axis1=1, axis2=2) / boot.sum(axis=(1, 2))
        replicates[name] = {"macro_f1": f1, "accuracy": acc}
        out["models"][name] = {"macro_f1": {"point": float(macro_f1_from_confusion(cms.sum(0))), **_interval(f1)},
                               "accuracy": {"point": float(np.trace(cms.sum(0)) / cms.sum()), **_interval(acc)}}
    if reference:
        for name in predictions:
            if name == reference:
                continue
            for metric in ("macro_f1", "accuracy"):
                diff = replicates[name][metric] - replicates[reference][metric]
                point = out["models"][name][metric]["point"] - out["models"][reference][metric]["point"]
                out["paired_differences"][f"{name} - {reference} ({metric})"] = {
                    "point": point, **_interval(diff), "fraction_replicates_le_0": float(np.mean(diff <= 0))}
    return out


def bootstrap_paired_scores(groups, scores, reference=None):
    """Per-item scores (e.g. token F1 per response) -> mean with CI, paired differences."""
    order = sorted(set(groups))
    position = {g: k for k, g in enumerate(order)}
    weights = conversation_weights(len(order))
    counts = np.bincount([position[g] for g in groups], minlength=len(order)).astype(float)
    out = {"resamples": len(weights), "unit": "conversation", "n_conversations": len(order),
           "systems": {}, "paired_differences": {}}
    replicates = {}
    for name, values in scores.items():
        sums = np.bincount([position[g] for g in groups], weights=values, minlength=len(order))
        boot = (weights @ sums) / (weights @ counts)
        replicates[name] = boot
        out["systems"][name] = {"point": float(np.mean(values)), **_interval(boot)}
    if reference:
        for name in scores:
            if name != reference:
                diff = replicates[name] - replicates[reference]
                out["paired_differences"][f"{name} - {reference}"] = {
                    "point": out["systems"][name]["point"] - out["systems"][reference]["point"],
                    **_interval(diff), "fraction_replicates_le_0": float(np.mean(diff <= 0))}
    return out
