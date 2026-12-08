"""Error analysis, a labelled post-hoc diagnostic, and report figures (all from saved evidence)."""
import csv
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import config
from src.data import save_json
from src.models import fit_model, to_matrix
from src.selection import grouped_folds

SHORT = {"Question": "Question", "Restatement or Paraphrasing": "Restatement",
         "Reflection of feelings": "Reflection", "Self-disclosure": "Self-disclosure",
         "Affirmation and Reassurance": "Affirmation", "Providing Suggestions": "Suggestions",
         "Information": "Information", "Others": "Others"}
NAMES = {"majority": "Majority baseline", "interim": "Interim LR", "selected": "CV-selected LR",
         "final": "Final LR (balanced)"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_predictions(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def position_order(bins):
    return sorted(bins, key=lambda b: int(b.split("_")[1]))


def error_analysis(context, split, final_name):
    clf = context["out"] / "classification"
    rows = read_predictions(clf / f"{split}_predictions.csv")
    models = [k for k in rows[0] if k not in {"example_id", "conversation_id", "target_index",
                                              "position_bin", "true_label"}]
    y = [r["true_label"] for r in rows]
    by_position = {}
    for b in position_order({r["position_bin"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["position_bin"] == b]
        by_position[b] = {"examples": len(idx), **{m: {
            "accuracy": accuracy_score([y[i] for i in idx], [rows[i][m] for i in idx]),
            "macro_f1": f1_score([y[i] for i in idx], [rows[i][m] for i in idx], labels=config.LABELS,
                                 average="macro", zero_division=0)} for m in models}}
    confusions = Counter((r["true_label"], r[final_name]) for r in rows if r["true_label"] != r[final_name])
    rows_final = context["examples"][context["final"]["context"]]
    model, _ = fit_model(context["final"], to_matrix(rows_final["train"]), [e["label"] for e in rows_final["train"]])
    top_features = {}
    clf_step = model.named_steps["classifier"]
    if hasattr(clf_step, "coef_"):
        names = model.named_steps["features"].get_feature_names_out()
        for k, label in enumerate(clf_step.classes_):
            order = np.argsort(clf_step.coef_[k])[::-1][:10]
            top_features[label] = [names[i].split("__", 1)[1] for i in order]
    result = {"split": split, "final_model_column": final_name,
              "true_label_counts": dict(Counter(y)),
              "predicted_label_counts": {m: dict(Counter(r[m] for r in rows)) for m in models},
              "top_confusions_final": [{"true": t, "predicted": p, "count": n}
                                       for (t, p), n in confusions.most_common(10)],
              "by_position_bin": by_position, "top_positive_features_final": top_features,
              "note": "Feature n-grams come from training contexts; speaker tags appear as 'seeker'/'supporter'."}
    save_json(clf / f"{split}_error_analysis.json", result)
    return result


def posthoc_position_interaction(context):
    """Post-hoc (NOT used for selection): does the turn-position effect depend on C?
    Run because A5 showed position features hurting at the C chosen in A3. Train-only CV."""
    rows = context["examples"][context["final"]["context"]]["train"]
    X, y = to_matrix(rows), np.array([e["label"] for e in rows])
    folds = grouped_folds(rows)
    results = []
    for features in ("word", "word+position"):
        for C in (0.1, 1.0):
            spec = dict(context["final"], features=features, strength=C)
            f1s = []
            recalls = np.zeros(len(config.LABELS))
            for a, b in folds:
                model, _ = fit_model(spec, X[a], y[a])
                pred = model.predict(X[b])
                f1s.append(f1_score(y[b], pred, labels=config.LABELS, average="macro", zero_division=0))
                recalls += [np.mean(pred[y[b] == label] == label) if np.any(y[b] == label) else 0
                            for label in config.LABELS]
            results.append({"features": features, "C": C, "cv_macro_f1": float(np.mean(f1s)),
                            "cv_macro_f1_se": float(np.std(f1s, ddof=1) / np.sqrt(len(f1s))),
                            "mean_recall": dict(zip(config.LABELS, (recalls / len(folds)).round(4).tolist()))})
    save_json(context["out"] / "classification/posthoc_position_interaction.json",
              {"status": "post-hoc diagnostic on training CV only; not used for model selection",
               "context": context["final"]["context"], "results": results})
    return results


def figures(context, split, final_name):
    out = context["out"]
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    clf = out / "classification"
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    label_note = f"{context['mode']} data"

    # 1. CV sweep
    sweep = read_json(clf / "cv_sweep.json")
    fig, axes = plt.subplots(1, len(sweep["stages"]), figsize=(13, 3.2), sharey=True)
    for ax, stage in zip(axes, sweep["stages"]):
        vals = [str(c["value"]) for c in stage["candidates"]]
        means = [c["mean_macro_f1"] for c in stage["candidates"]]
        ses = [c["se_macro_f1"] for c in stage["candidates"]]
        colors = ["tab:orange" if c["value"] == stage["chosen_value"] else "tab:gray" for c in stage["candidates"]]
        ax.bar(range(len(vals)), means, yerr=ses, color=colors, capsize=3)
        ax.axhline(stage["one_se_threshold"], ls="--", lw=0.8, color="k")
        ax.set_xticks(range(len(vals)), [v.replace("complement_nb", "CNB").replace("linear_svm", "SVM")
                                         .replace("logistic", "LR").replace("+", "+\n") for v in vals],
                      rotation=0, fontsize=7)
        ax.set_title(stage["stage"].replace("_", " ", 1).replace("_", " "), fontsize=8)
    axes[0].set_ylabel("CV macro-F1 (mean ± SE)")
    fig.suptitle(f"Staged grouped 5-fold CV on training conversations ({label_note}); orange = kept, "
                 "dashed = one-SE threshold", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "cv_sweep.png")
    plt.close(fig)

    # 2. Model comparison with CIs (validation and test)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, metric in zip(axes, ("macro_f1", "accuracy")):
        splits = [s for s in ("validation", "test") if (clf / f"{s}_bootstrap.json").exists()]
        width = 0.8 / len(splits)
        for j, s in enumerate(splits):
            boot = read_json(clf / f"{s}_bootstrap.json")["models"]
            # One bar per role: the validation "selected" model is the final model unless a locked
            # final model differs from this platform's re-selection, in which case "final" is shown.
            names = [n for n in ("majority", "interim") if n in boot]
            names += [next(n for n in ("final", "selected", "interim") if n in boot)] if len(boot) > 2 else []
            points = [boot[n][metric]["point"] for n in names]
            err = [[p - boot[n][metric]["ci95_low"] for n, p in zip(names, points)],
                   [boot[n][metric]["ci95_high"] - p for n, p in zip(names, points)]]
            ax.bar(np.arange(len(names)) + j * width, points, width, yerr=err, capsize=3, label=s)
        ax.set_xticks(np.arange(len(names)) + width * (len(splits) - 1) / 2,
                      [NAMES.get(n, n).replace(" (", "\n(") for n in names], fontsize=7)
        ax.set_ylabel(f"{metric.replace('_', '-')} (higher is better)")
        ax.legend(fontsize=7)
    fig.suptitle(f"Classifier comparison with 95% conversation-bootstrap CIs ({label_note})", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png")
    plt.close(fig)

    # 3. Per-class F1 and 4. confusion matrix
    metrics = read_json(clf / f"{split}_metrics.json")["models"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    names = list(metrics)
    for j, n in enumerate(names):
        ax.bar(np.arange(len(config.LABELS)) + j * 0.27,
               [metrics[n]["per_class"][label]["f1-score"] for label in config.LABELS], 0.27, label=NAMES.get(n, n))
    ax.set_xticks(np.arange(len(config.LABELS)) + 0.27, [SHORT[label] for label in config.LABELS], fontsize=8)
    ax.set_ylabel("F1 (higher is better)")
    ax.set_title(f"Per-strategy F1 on the {split} split ({label_note})", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_class_f1.png")
    plt.close(fig)

    cm = np.array(metrics[final_name]["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(norm)):
        for j in range(len(norm)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if norm[i, j] > 0.5 else "black")
    ticks = [SHORT[label] for label in config.LABELS]
    ax.set_xticks(range(len(ticks)), ticks, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(ticks)), ticks, fontsize=7)
    ax.set_xlabel("Predicted strategy")
    ax.set_ylabel("Annotated strategy")
    ax.set_title(f"Final model, {split} split: row-normalised recall ({label_note})", fontsize=8)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png")
    plt.close(fig)

    # 5. Learning curve and 6. performance by position
    with (clf / "learning_curve.csv").open(encoding="utf-8") as f:
        curve = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for name in ("interim", "final"):
        pts = [r for r in curve if r["model"] == name]
        axes[0].plot([int(r["train_conversations"]) for r in pts],
                     [float(r["validation_macro_f1"]) for r in pts], marker="o", label=NAMES[name])
    axes[0].set_xlabel("Training conversations")
    axes[0].set_ylabel("Validation macro-F1")
    axes[0].set_title("Learning curve", fontsize=9)
    axes[0].legend(fontsize=7)
    err = read_json(clf / f"{split}_error_analysis.json")["by_position_bin"]
    bins = list(err)
    for j, n in enumerate([m for m in names if m != "majority"]):
        axes[1].bar(np.arange(len(bins)) + j * 0.4, [err[b][n]["macro_f1"] for b in bins], 0.4, label=NAMES.get(n, n))
    axes[1].set_xticks(np.arange(len(bins)) + 0.2, [b.replace("turn_", "").replace("_", "–") for b in bins], fontsize=7)
    axes[1].set_xlabel("Target message index (turn position)")
    axes[1].set_ylabel(f"{split.capitalize()} macro-F1")
    axes[1].set_title("Performance by conversation position", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.suptitle(label_note, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "learning_curve_and_position.png")
    plt.close(fig)

    # 7. Strategy mix by position (training data)
    train = context["examples"][context["final"]["context"]]["train"]
    bins = position_order({e["position_bin"] for e in train})
    counts = Counter((e["position_bin"], e["label"]) for e in train)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bottom = np.zeros(len(bins))
    for label in config.LABELS:
        share = np.array([counts[(b, label)] / max(1, sum(counts[(b, l)] for l in config.LABELS)) for b in bins])
        ax.bar(range(len(bins)), share, bottom=bottom, label=SHORT[label])
        bottom += share
    ax.set_xticks(range(len(bins)), [b.replace("turn_", "").replace("_", "–") for b in bins])
    ax.set_xlabel("Target message index (turn position)")
    ax.set_ylabel("Share of supporter turns")
    ax.set_title(f"Strategy mix by conversation position, training split ({label_note})", fontsize=9)
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "strategy_by_position.png")
    plt.close(fig)

    # 8. Retrieval systems
    retrieval = out / "retrieval" / f"{split}_retrieval_metrics.json"
    if retrieval.exists():
        r = read_json(retrieval)
        systems = list(r["systems"])
        fig, axes = plt.subplots(1, 3, figsize=(10, 3))
        for ax, metric in zip(axes, ("strategy_match", "token_f1", "rouge_l")):
            b = r["bootstrap"][metric]["systems"]
            points = [b[s]["point"] for s in systems]
            ax.bar(systems, points, yerr=[[p - b[s]["ci95_low"] for s, p in zip(systems, points)],
                                          [b[s]["ci95_high"] - p for s, p in zip(systems, points)]],
                   capsize=3, color=["tab:gray", "tab:blue", "tab:orange", "tab:green"])
            ax.set_title(metric.replace("_", " "), fontsize=9)
        axes[0].set_ylabel("Mean over replies (higher is better)")
        fig.suptitle(f"Retrieval responders vs reference replies, {split} split, 95% CIs ({label_note})", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / "retrieval_comparison.png")
        plt.close(fig)

    human = out / "human_eval" / "analysis.json"
    if human.exists():
        h = read_json(human)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        p = h["primary_preference"]
        axes[0].bar(["guided preferred", "tie", "generic preferred"], [p["win"], p["tie"], p["loss"]],
                    color=["tab:orange", "tab:gray", "tab:blue"])
        axes[0].set_ylabel("Scenarios")
        axes[0].set_title(f"Blind preference (sign test p = {p['sign_test_p']:.3g})", fontsize=9)
        crit = list(h["secondary_criteria"])
        for j, (system, color) in enumerate((("guided", "tab:orange"), ("generic", "tab:blue"))):
            axes[1].bar(np.arange(len(crit)) + j * 0.4, [h["secondary_criteria"][c][f"mean_{system}"] for c in crit],
                        0.4, label=system, color=color)
        axes[1].set_xticks(np.arange(len(crit)) + 0.2, crit)
        axes[1].set_ylim(1, 5)
        axes[1].set_ylabel("Mean rating (1–5, higher is better)")
        axes[1].legend(fontsize=7)
        fig.suptitle(f"Blind A/B evaluation on {h['rated_scenarios']} fictional scenarios; rater: "
                     f"{h.get('rater', {}).get('rater_type', 'human')}", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / "human_eval.png")
        plt.close(fig)


def run(context, log=print):
    split = "test" if config.EVALUATE_TEST else "validation"
    clf = context["out"] / "classification"
    final_name = "final" if split == "test" else "selected"
    columns = read_predictions(clf / f"{split}_predictions.csv")[0]
    if final_name not in columns:
        final_name = "interim"
    result = error_analysis(context, split, final_name)
    posthoc = posthoc_position_interaction(context)
    log("\nPost-hoc diagnostic (train CV, not used for selection): "
        + "; ".join(f"{r['features']} C={r['C']:g}: {r['cv_macro_f1']:.4f}" for r in posthoc))
    top = result["top_confusions_final"][:3]
    log("Most frequent final-model confusions: " + "; ".join(f"{c['true']} -> {c['predicted']} ({c['count']})" for c in top))
    return split, final_name


def make_figures(context, split, final_name):
    figures(context, split, final_name)
