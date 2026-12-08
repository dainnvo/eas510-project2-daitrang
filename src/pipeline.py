"""End-to-end workflow shared by the sample and full runs."""
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import config
from src.data import audit_split, build_examples, inspect, load_conversations, save_json, split_conversations
from src.models import describe, evaluate, fit_model, majority_label, to_matrix
from src.selection import learning_curve, normalize, run_sweep, spec_key
from src.stats import bootstrap_classification

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "matplotlib")


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def load(mode):
    path = ROOT / (config.FULL_FILE if mode == "full" else config.SAMPLE_FILE)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. For the full data run: python data/download.py")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if mode == "full" and digest != config.SOURCE_SHA256["ESConv.json"]:
        raise ValueError("Full dataset checksum differs from the pinned source")
    return load_conversations(path, sample=mode == "sample"), digest


def build_all_contexts(conversations, splits, contexts):
    """examples[context][split]; every context length yields the same rows in the same order."""
    membership = {cid: name for name, ids in splits.items() for cid in ids}
    out, reference_ids, exclusions = {}, None, None
    for k in sorted(contexts):
        rows, exclusions = build_examples(conversations, context_messages=k)
        ids = [e["example_id"] for e in rows]
        if reference_ids is not None and ids != reference_ids:
            raise ValueError("Context length changed the set of examples")
        reference_ids = ids
        out[k] = {name: [e for e in rows if membership[e["conversation_id"]] == name] for name in splits}
    return out, exclusions


def predict(spec, examples, train_split, target_split):
    rows = examples[spec["context"]]
    model, converged = fit_model(spec, to_matrix(rows[train_split]), [e["label"] for e in rows[train_split]])
    return model, model.predict(to_matrix(rows[target_split])).tolist(), converged


def compare(examples, split, specs, majority):
    rows = next(iter(examples.values()))[split]
    y = [e["label"] for e in rows]
    predictions, converged, models = {"majority": [majority] * len(rows)}, {}, {}
    for name, spec in specs.items():
        models[name], predictions[name], converged[name] = predict(spec, examples, "train", split)
    metrics = {name: evaluate(y, p) for name, p in predictions.items()}
    groups = [e["conversation_id"] for e in rows]
    boot = bootstrap_classification(groups, y, predictions, reference="majority")
    if "interim" in predictions:
        boot_vs_interim = bootstrap_classification(groups, y, predictions, reference="interim")
        boot["paired_differences"].update({k: v for k, v in boot_vs_interim["paired_differences"].items()
                                           if "majority" not in k})
    return rows, predictions, metrics, boot, converged, models


def save_split(out, split, rows, predictions, metrics, boot, specs):
    save_json(out / f"{split}_metrics.json", {"split": split, "higher_is_better": True,
                                              "model_specs": {k: normalize(v) for k, v in specs.items()},
                                              "models": metrics})
    save_json(out / f"{split}_bootstrap.json", boot)
    write_csv(out / f"{split}_predictions.csv",
              ["example_id", "conversation_id", "target_index", "position_bin", "true_label", *predictions],
              [[e["example_id"], e["conversation_id"], e["target_index"], e["position_bin"], e["label"],
                *(p[i] for p in predictions.values())] for i, e in enumerate(rows)])


def run(mode, log=print):
    started = time.perf_counter()
    out = ROOT / "results" / mode
    clf_out = out / "classification"
    conversations, digest = load(mode)
    splits = split_conversations([cid for cid, _ in conversations])
    audit = audit_split(conversations, splits)
    contexts = {k for _, key, values in config.SWEEP_STAGES if key == "context" for k in values}
    contexts |= {config.INTERIM_MODEL["context"]}
    examples, exclusions = build_all_contexts(conversations, splits, contexts)
    base = examples[config.INTERIM_MODEL["context"]]
    y_train = [e["label"] for e in base["train"]]
    majority = majority_label(y_train)
    log(f"Dataset: {mode}; conversations {len(conversations)}; examples "
        + ", ".join(f"{k} {len(v)}" for k, v in base.items()))

    log("Grouped 5-fold CV sweep on training conversations:")
    sweep = run_sweep({k: v["train"] for k, v in examples.items()}, log=log)
    save_json(clf_out / "cv_sweep.json", sweep)
    write_csv(clf_out / "cv_sweep.csv",
              ["stage", "value", "description", "mean_macro_f1", "se_macro_f1", "sd_macro_f1",
               "mean_accuracy", "converged_all_folds", "chosen"],
              [[s["stage"], c["value"], c["description"], c["mean_macro_f1"], c["se_macro_f1"],
                c["sd_macro_f1"], c["mean_accuracy"], c["converged_all_folds"],
                spec_key(c["spec"]) == spec_key(s["chosen_spec"])]
               for s in sweep["stages"] for c in s["candidates"]])

    specs = {"interim": normalize(config.INTERIM_MODEL)}
    if spec_key(sweep["selected"]) != spec_key(config.INTERIM_MODEL):
        specs["selected"] = sweep["selected"]
    locked = mode == "full" and config.FINAL_MODEL is not None
    if locked and spec_key(config.FINAL_MODEL) not in {spec_key(v) for v in specs.values()}:
        specs["final"] = normalize(config.FINAL_MODEL)  # evaluate the reported model even if re-selection differs
    rows, predictions, metrics, boot, converged, _ = compare(examples, "validation", specs, majority)
    save_split(clf_out, "validation", rows, predictions, metrics, boot, specs)
    winner = "selected" if "selected" in metrics and \
        metrics["selected"]["macro_f1"] > metrics["interim"]["macro_f1"] else "interim"
    decided = specs[winner]
    final = normalize(config.FINAL_MODEL) if locked else decided
    matches = spec_key(final) == spec_key(decided)
    decision = {"validation_rule": "CV-selected replaces interim only if its validation macro-F1 is higher",
                "validation_winner": winner, "protocol_selection_on_this_run": decided,
                "final_spec": final, "final_description": describe(final), "locked_in_config": locked,
                "protocol_selection_matches_locked_model": matches,
                "note": ("Sample mode applies the same protocol to the bundled sample; its choice need not "
                         "match the locked full-data model.") if mode == "sample" else
                        ("" if matches else "Numerical differences on this platform changed a near-threshold "
                         "one-SE decision; the locked model from the reported run is still evaluated.")}
    save_json(clf_out / "selection_decision.json", decision)
    if not matches:
        log(f"WARNING: on this platform the protocol selects {describe(decided)}; "
            f"evaluating the locked model {describe(final)} as reported.")
    log(f"Validation winner: {winner} ({describe(decided)}); final model: {describe(final)}")

    curve = {name: learning_curve(spec, examples[spec["context"]]["train"],
                                  examples[spec["context"]]["validation"])
             for name, spec in {"interim": specs["interim"], "final": final}.items()}
    write_csv(clf_out / "learning_curve.csv",
              ["model", "fraction", "train_conversations", "train_examples",
               "validation_macro_f1", "validation_accuracy", "converged"],
              [[name, *p.values()] for name, points in curve.items() for p in points])

    summary_rows = [["validation", name, m["n_examples"], m["accuracy"], m["macro_f1"],
                     boot["models"][name]["macro_f1"]["ci95_low"], boot["models"][name]["macro_f1"]["ci95_high"],
                     m["weighted_f1"]] for name, m in metrics.items()]
    test_status = "not evaluated (config.EVALUATE_TEST is False)"
    test = None
    if config.EVALUATE_TEST:
        test_specs = {"interim": specs["interim"]}
        if spec_key(final) != spec_key(specs["interim"]):
            test_specs["final"] = final
        test = compare(examples, "test", test_specs, majority)
        t_rows, t_pred, t_metrics, t_boot, t_conv, _ = test
        save_split(clf_out, "test", t_rows, t_pred, t_metrics, t_boot, test_specs)
        converged.update({f"test_{k}": v for k, v in t_conv.items()})
        summary_rows += [["test", name, m["n_examples"], m["accuracy"], m["macro_f1"],
                          t_boot["models"][name]["macro_f1"]["ci95_low"],
                          t_boot["models"][name]["macro_f1"]["ci95_high"], m["weighted_f1"]]
                         for name, m in t_metrics.items()]
        test_status = "evaluated once with the locked final model"
    write_csv(clf_out / "comparison.csv",
              ["split", "model", "examples", "accuracy", "macro_f1", "macro_f1_ci95_low",
               "macro_f1_ci95_high", "weighted_f1"], summary_rows)

    summary = inspect(conversations)
    summary.update({"examples_after_cleaning": len([e for v in base.values() for e in v]),
                    "excluded_supporter_targets": exclusions,
                    "split_conversation_counts": {k: len(v) for k, v in splits.items()},
                    "split_example_counts": {k: len(v) for k, v in base.items()},
                    "split_strategy_counts": {k: dict(Counter(e["label"] for e in v)) for k, v in base.items()},
                    "split_position_bin_counts": {k: dict(Counter(e["position_bin"] for e in v))
                                                  for k, v in base.items()}})
    save_json(out / "dataset_summary.json", summary)
    save_json(out / "splits.json", splits)
    save_json(out / "config.json", {k: v for k, v in vars(config).items() if k.isupper()})

    # Context-bearing derived data stays local and ignored, like raw ESConv.
    processed = ROOT / "data/processed" / mode
    processed.mkdir(parents=True, exist_ok=True)
    for name, rows_ in examples[final["context"]].items():
        with (processed / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for e in rows_:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    context = {"mode": mode, "out": out, "conversations": conversations, "splits": splits,
               "examples": examples, "final": final, "majority": majority, "test": test}
    save_json(out / "run.json", {
        "dataset": mode, "data_sha256": digest, "source_commit": config.SOURCE_COMMIT,
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {p: version(p) for p in DEPENDENCIES}, "thread_limit": 1, "audit": audit,
        "majority_label_fitted_on_train": majority, "optimizer_converged": converged,
        "test_status": test_status, "elapsed_seconds": time.perf_counter() - started})

    log("\nModel comparison (higher is better):")
    for r in summary_rows:
        log(f"  {r[0]:<10} {r[1]:<9} n={r[2]:<5} accuracy={r[3]:.4f} macro_F1={r[4]:.4f} "
            f"[95% CI {r[5]:.4f}-{r[6]:.4f}] weighted_F1={r[7]:.4f}")
    log(f"Test split: {test_status}")
    return context
