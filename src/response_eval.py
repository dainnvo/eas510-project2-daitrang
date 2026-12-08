"""Automatic, reference-based comparison of retrieval systems on held-out ESConv contexts.

Outputs store pool/example IDs and scores, not message text. Reference-overlap metrics are
weak proxies for response quality (Liu et al., 2016), so they are paired with the blind
human evaluation in src/human_eval.py.
"""
import numpy as np

import config
from src.data import save_json, target_texts
from src.models import fit_model, to_matrix
from src.retrieval import Retriever, distinct_n, rouge_l, token_f1, tokens
from src.stats import bootstrap_paired_scores

SYSTEMS = ("random", "generic", "guided", "oracle")


def build(context):
    """Final classifier + retriever, both fitted on training conversations only."""
    rows = context["examples"][context["final"]["context"]]
    model, _ = fit_model(context["final"], to_matrix(rows["train"]), [e["label"] for e in rows["train"]])
    retriever = Retriever(rows["train"], target_texts(context["conversations"]))
    return model, retriever


def responses(model, retriever, examples, rng_seed=config.SEED):
    contexts = [e["input"] for e in examples]
    predicted = model.predict(to_matrix(examples))
    gold = np.array([e["label"] for e in examples])
    rng = np.random.default_rng(rng_seed)
    picks = {"random": (rng.integers(0, len(retriever.ids), len(examples)), None),
             "generic": retriever.retrieve(contexts),
             "guided": retriever.retrieve(contexts, predicted),
             "oracle": retriever.retrieve(contexts, gold)}
    return picks, predicted, gold


def evaluate_split(model, retriever, examples, references, split, out):
    picks, predicted, gold = responses(model, retriever, examples)
    groups = [e["conversation_id"] for e in examples]
    refs = [references[e["example_id"]] for e in examples]
    per_item, summary = {}, {"split": split, "examples": len(examples), "pool_size": len(retriever.ids),
                             "higher_is_better": True, "systems": {}}
    rows = []
    for name in SYSTEMS:
        idx, sims = picks[name]
        texts = [retriever.replies[i] for i in idx]
        scores = {"strategy_match": (retriever.strategies[idx] == gold).astype(float),
                  "token_f1": np.array([token_f1(t, r) for t, r in zip(texts, refs)]),
                  "rouge_l": np.array([rouge_l(t, r) for t, r in zip(texts, refs)])}
        per_item[name] = scores
        summary["systems"][name] = {
            **{k: float(v.mean()) for k, v in scores.items()},
            "mean_context_similarity": None if sims is None else float(np.mean(sims)),
            "mean_reply_words": float(np.mean([len(tokens(t)) for t in texts])),
            "distinct_1": distinct_n(texts, 1), "distinct_2": distinct_n(texts, 2),
            "unique_reply_fraction": len(set(idx.tolist())) / len(idx)}
        rows += [[e["example_id"], e["conversation_id"], name, retriever.ids[i], retriever.strategies[i],
                  e["label"], predicted[k], *(scores[m][k] for m in scores)]
                 for k, (e, i) in enumerate(zip(examples, idx))]
    summary["reference_reply_words"] = float(np.mean([len(tokens(r)) for r in refs]))
    summary["classifier_accuracy_on_split"] = float(np.mean(predicted == gold))
    summary["bootstrap"] = {m: bootstrap_paired_scores(groups, {s: per_item[s][m] for s in SYSTEMS},
                                                       reference="generic")
                            for m in ("strategy_match", "token_f1", "rouge_l")}
    save_json(out / f"{split}_retrieval_metrics.json", summary)
    from src.pipeline import write_csv
    write_csv(out / f"{split}_retrieval_items.csv",
              ["example_id", "conversation_id", "system", "retrieved_pool_example_id", "retrieved_strategy",
               "true_strategy", "predicted_strategy", "strategy_match", "token_f1", "rouge_l"], rows)
    return summary


def run(context, log=print):
    out = context["out"] / "retrieval"
    model, retriever = build(context)
    references = target_texts(context["conversations"])
    rows = context["examples"][context["final"]["context"]]
    splits = ["validation"] + (["test"] if config.EVALUATE_TEST else [])
    log("\nRetrieval responder (reference overlap; higher is better):")
    for split in splits:
        s = evaluate_split(model, retriever, rows[split], references, split, out)
        for name, m in s["systems"].items():
            log(f"  {split:<10} {name:<8} strategy_match={m['strategy_match']:.4f} "
                f"token_F1={m['token_f1']:.4f} ROUGE-L={m['rouge_l']:.4f} distinct-2={m['distinct_2']:.4f}")
    return model, retriever
