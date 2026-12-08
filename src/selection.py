"""Pre-registered, staged model selection with grouped K-fold CV on training conversations."""
import json
import random
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

import config
from src.models import describe, fit_model, to_matrix


def normalize(spec):
    spec = dict(spec)
    if spec["family"] == "complement_nb":
        spec["class_weight"] = None  # ComplementNB has no class weights; avoid duplicate runs
    return spec


def spec_key(spec):
    return json.dumps(normalize(spec), sort_keys=True)


def grouped_folds(examples):
    groups = [e["conversation_id"] for e in examples]
    splitter = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    folds = list(splitter.split(np.zeros(len(examples)), groups=groups))
    for train_idx, held_idx in folds:  # leakage guard: no conversation on both sides of a fold
        assert not {groups[i] for i in train_idx} & {groups[i] for i in held_idx}
    return folds


def cv_score(spec, train_by_context, folds):
    rows = train_by_context[spec["context"]]
    X, y = to_matrix(rows), np.array([e["label"] for e in rows])
    f1s, accs, converged, started = [], [], True, time.perf_counter()
    for train_idx, held_idx in folds:
        model, ok = fit_model(spec, X[train_idx], y[train_idx])
        converged &= ok
        pred = model.predict(X[held_idx])
        f1s.append(f1_score(y[held_idx], pred, labels=config.LABELS, average="macro", zero_division=0))
        accs.append(accuracy_score(y[held_idx], pred))
    sd = float(np.std(f1s, ddof=1))
    return {"spec": normalize(spec), "description": describe(normalize(spec)),
            "fold_macro_f1": [float(v) for v in f1s], "mean_macro_f1": float(np.mean(f1s)),
            "sd_macro_f1": sd, "se_macro_f1": sd / np.sqrt(len(f1s)),
            "mean_accuracy": float(np.mean(accs)), "converged_all_folds": bool(converged),
            "seconds": time.perf_counter() - started}


def run_sweep(train_by_context, start=config.INTERIM_MODEL, log=print):
    folds = grouped_folds(train_by_context[start["context"]])
    current, cache, stages = normalize(start), {}, []
    for stage, key, options in config.SWEEP_STAGES:
        values = options[current["family"]] if key == "strength" else options
        candidates = []
        for value in values:
            spec = dict(current)
            if key == "family":
                spec.update(family=value, strength=config.FAMILY_DEFAULT_STRENGTH[value])
            else:
                spec[key] = value
            k = spec_key(spec)
            if k not in cache:
                cache[k] = cv_score(spec, train_by_context, folds)
                log(f"  {stage}: {cache[k]['description']}: CV macro-F1 "
                    f"{cache[k]['mean_macro_f1']:.4f} ± {cache[k]['se_macro_f1']:.4f} (SE)")
            candidates.append({"value": value, **cache[k]})
        best = max(candidates, key=lambda c: c["mean_macro_f1"])
        threshold = best["mean_macro_f1"] - best["se_macro_f1"]
        chosen = next(c for c in candidates if c["mean_macro_f1"] >= threshold)
        stages.append({"stage": stage, "parameter": key, "incumbent": current,
                       "candidates": candidates, "best_mean": best["mean_macro_f1"],
                       "best_value": best["value"], "one_se_threshold": threshold,
                       "chosen_value": chosen["value"], "chosen_spec": chosen["spec"]})
        current = chosen["spec"]
    return {"protocol": {"folds": config.CV_FOLDS, "grouping": "conversation_id",
                         "metric": config.SELECTION_METRIC,
                         "rule": "staged; simplest-first; first candidate within one SE of the best mean",
                         "fold_seed": config.SEED, "start": normalize(start)},
            "stages": stages, "selected": current, "selected_description": describe(current),
            "unique_configurations": len(cache)}


def learning_curve(spec, train_rows, val_rows):
    """Fit on nested subsets of training conversations; score on the fixed validation split."""
    conversations = sorted({e["conversation_id"] for e in train_rows})
    random.Random(config.SEED).shuffle(conversations)
    X_val, y_val = to_matrix(val_rows), [e["label"] for e in val_rows]
    points = []
    for fraction in config.LEARNING_CURVE_FRACTIONS:
        keep = set(conversations[:max(2, round(fraction * len(conversations)))])
        rows = [e for e in train_rows if e["conversation_id"] in keep]
        model, converged = fit_model(spec, to_matrix(rows), [e["label"] for e in rows])
        pred = model.predict(X_val)
        points.append({"fraction": fraction, "train_conversations": len(keep), "train_examples": len(rows),
                       "validation_macro_f1": f1_score(y_val, pred, labels=config.LABELS,
                                                       average="macro", zero_division=0),
                       "validation_accuracy": accuracy_score(y_val, pred), "converged": converged})
    return points
