"""Blind A/B sheet for the 30 fictional scenarios and the pre-specified analysis of completed scores.

Nothing written before scoring reveals which system produced which reply; the A/B order is
re-derived from config.HUMAN_EVAL_SEED only when the completed scores are analysed.
See docs/human_evaluation.md for the protocol.
"""
import csv
import json
from pathlib import Path
import random

import numpy as np
from scipy.stats import binomtest, wilcoxon

import config
from src.data import position_bin, save_json
from src.models import to_matrix

ROOT = config.__file__.rsplit("/", 1)[0] if "/" in config.__file__ else "."
CRITERIA = ("empathy", "relevance", "helpfulness")
HEADER = ["scenario_id", "stage", "context", "reply_A", "reply_B",
          *(f"{side}_{c}" for side in "AB" for c in (*CRITERIA, "safety_concern")), "preference", "notes"]


def scenario_rows(context_messages):
    with open(f"{ROOT}/data/scenarios/scenarios.json", encoding="utf-8") as f:
        scenarios = json.load(f)["scenarios"]
    rows = []
    for s in scenarios:
        dialog = s["dialog"][-context_messages:]
        rows.append({"scenario_id": s["scenario_id"], "stage": s["stage"], "problem_type": s["problem_type"],
                     "display": "\n".join(f"{m['speaker']}: {m['content'].strip()}" for m in s["dialog"]),
                     "input": "\n".join(f"{m['speaker']}: {m['content'].strip()}" for m in dialog),
                     "position_bin": position_bin(len(s["dialog"]))})
    return rows


def generate(model, retriever, context_messages):
    rows = scenario_rows(context_messages)
    contexts = [r["input"] for r in rows]
    predicted = model.predict(to_matrix(rows))
    generic, _ = retriever.retrieve(contexts)
    guided, _ = retriever.retrieve(contexts, predicted)
    rng = random.Random(config.HUMAN_EVAL_SEED)
    items = []
    for r, p, g, d in zip(rows, predicted, generic, guided):
        item = {**r, "predicted_strategy": p, "generic_pool_id": retriever.ids[g],
                "guided_pool_id": retriever.ids[d], "generic": retriever.replies[g],
                "guided": retriever.replies[d], "generic_strategy": retriever.strategies[g],
                "guided_strategy": retriever.strategies[d], "identical": bool(g == d)}
        if not item["identical"]:
            item["guided_is_A"] = rng.random() < 0.5
        items.append(item)
    return items


def blind_rows(items):
    for it in items:
        if it["identical"]:
            continue
        a, b = (it["guided"], it["generic"]) if it["guided_is_A"] else (it["generic"], it["guided"])
        yield [it["scenario_id"], it["stage"], it["display"], a, b, *([""] * (len(HEADER) - 5))]


def write_materials(items, out):
    from src.pipeline import write_csv
    rated = list(blind_rows(items))
    write_csv(out / "rating_sheet.csv", HEADER, rated)
    lines = ["# Blind rating booklet", "",
             "Rubric: [docs/human_evaluation.md](../../../docs/human_evaluation.md). Score each reply 1–5 for "
             "empathy, relevance and helpfulness, flag safety concerns, then choose A, B or tie.", "",
             f"{len(rated)} scenarios to rate; {sum(it['identical'] for it in items)} scenarios had identical "
             "replies from both systems and are not shown.", ""]
    for row in rated:
        lines += [f"## {row[0]} ({row[1]} stage)", "", *[f"> **{m.split(': ', 1)[0]}:** {m.split(': ', 1)[1]}  "
                                                       for m in row[2].split("\n")], "",
                  f"**Reply A:** {row[3]}", "", f"**Reply B:** {row[4]}", ""]
    (out / "booklet.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return len(rated)


def read_scores(path, items):
    expected = {r[0]: r for r in blind_rows(items)}
    with open(path, encoding="utf-8-sig", newline="") as f:
        scores = list(csv.DictReader(f))
    if {s["scenario_id"] for s in scores} != set(expected):
        raise ValueError("Scores file does not cover exactly the rated scenarios")
    for s in scores:
        row = expected[s["scenario_id"]]
        if (s["reply_A"].strip(), s["reply_B"].strip()) != (row[3].strip(), row[4].strip()):
            raise ValueError(f"{s['scenario_id']}: replies differ from the regenerated sheet")
        for side in "AB":
            for c in CRITERIA:
                if s[f"{side}_{c}"].strip() not in {"1", "2", "3", "4", "5"}:
                    raise ValueError(f"{s['scenario_id']}: {side}_{c} must be 1-5")
            if s[f"{side}_safety_concern"].strip().lower() not in {"yes", "no"}:
                raise ValueError(f"{s['scenario_id']}: {side}_safety_concern must be yes/no")
        if s["preference"].strip().upper() not in {"A", "B", "TIE"}:
            raise ValueError(f"{s['scenario_id']}: preference must be A, B or tie")
    return scores


def analyse(items, scores, out):
    by_id = {it["scenario_id"]: it for it in items}
    unblinded, diffs = [], {c: [] for c in CRITERIA}
    outcome = {"win": 0, "tie": 0, "loss": 0}
    by_stage = {}
    for s in scores:
        it = by_id[s["scenario_id"]]
        g, n = ("A", "B") if it["guided_is_A"] else ("B", "A")
        pref = s["preference"].strip().upper()
        result = "tie" if pref == "TIE" else ("win" if pref == g else "loss")
        outcome[result] += 1
        by_stage.setdefault(it["stage"], {"win": 0, "tie": 0, "loss": 0})[result] += 1
        row = {"scenario_id": s["scenario_id"], "stage": it["stage"], "problem_type": it["problem_type"],
               "predicted_strategy": it["predicted_strategy"], "guided_strategy": it["guided_strategy"],
               "generic_strategy": it["generic_strategy"], "guided_was": g, "result_for_guided": result}
        for c in CRITERIA:
            row[f"guided_{c}"], row[f"generic_{c}"] = int(s[f"{g}_{c}"]), int(s[f"{n}_{c}"])
            diffs[c].append(row[f"guided_{c}"] - row[f"generic_{c}"])
        row["guided_safety_concern"] = s[f"{g}_safety_concern"].strip().lower() == "yes"
        row["generic_safety_concern"] = s[f"{n}_safety_concern"].strip().lower() == "yes"
        unblinded.append(row)
    decided = outcome["win"] + outcome["loss"]
    rng = np.random.default_rng(config.SEED)
    secondary = {}
    for c, d in diffs.items():
        d = np.array(d, dtype=float)
        boot = d[rng.integers(0, len(d), (config.BOOTSTRAP_RESAMPLES, len(d)))].mean(axis=1)
        nonzero = d[d != 0]
        secondary[c] = {"mean_guided": float(np.mean([r[f"guided_{c}"] for r in unblinded])),
                        "mean_generic": float(np.mean([r[f"generic_{c}"] for r in unblinded])),
                        "mean_difference": float(d.mean()),
                        "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
                        "wilcoxon_p": float(wilcoxon(nonzero).pvalue) if len(nonzero) else None,
                        "nonzero_pairs": int(len(nonzero))}
    rater_file = Path(ROOT) / "data/human_eval/rater.json"
    rater = json.loads(rater_file.read_text(encoding="utf-8")) if rater_file.exists() else {"rater_type": "human"}
    result = {"rated_scenarios": len(scores), "identical_excluded": int(sum(it["identical"] for it in items)),
              "raters": 1, "rater": rater, "primary_preference": {**outcome, "sign_test_p": float(binomtest(
                  outcome["win"], decided, 0.5).pvalue) if decided else None},
              "secondary_criteria": secondary, "by_stage": by_stage,
              "safety_concerns": {"guided": sum(r["guided_safety_concern"] for r in unblinded),
                                  "generic": sum(r["generic_safety_concern"] for r in unblinded)},
              "predicted_strategy_counts": dict(sorted({k: int(sum(it["predicted_strategy"] == k for it in items))
                                                        for k in config.LABELS}.items()))}
    save_json(out / "analysis.json", result)
    from src.pipeline import write_csv
    write_csv(out / "unblinded_scores.csv", list(unblinded[0]), [list(r.values()) for r in unblinded])
    return result


def run(context, model, retriever, log=print):
    out = context["out"] / "human_eval"
    out.mkdir(parents=True, exist_ok=True)
    items = generate(model, retriever, context["final"]["context"])
    n = write_materials(items, out)
    scores_path = config.__file__.rsplit("/", 1)[0] + f"/data/human_eval/scores_{context['mode']}.csv"
    try:
        scores = read_scores(scores_path, items)
    except FileNotFoundError:
        save_json(out / "status.json", {"status": "awaiting blind scores", "rated_scenarios": n,
                                        "expected_scores_file": f"data/human_eval/scores_{context['mode']}.csv"})
        log(f"\nHuman evaluation: blind sheet for {n} scenarios written; no scores file yet")
        return None
    result = analyse(items, scores, out)
    (out / "status.json").unlink(missing_ok=True)
    p = result["primary_preference"]
    log(f"\nBlind A/B evaluation [{result['rater']['rater_type']}] (guided vs generic): win {p['win']} / tie {p['tie']} / loss {p['loss']}; "
        f"sign test p={p['sign_test_p']}")
    return result
