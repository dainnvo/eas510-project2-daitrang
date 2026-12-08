"""Build the bundled ESConv sample: whole conversations, minimal fields, no invented text.

Requires the pinned full dataset (python data/download.py). The sample is drawn only from
full-data training conversations so it never exposes full validation/test conversations.
"""
from collections import Counter
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
from src.data import load_conversations, save_json, split_conversations

KEPT_CONVERSATION_FIELDS = ("problem_type", "emotion_type")


def minimal(cid, record):
    dialog = []
    for m in record["dialog"]:
        row = {"speaker": m["speaker"], "content": m.get("content", "")}
        if m["speaker"] == "supporter":
            row["annotation"] = {"strategy": m["annotation"]["strategy"]}
        dialog.append(row)
    return {"conversation_id": cid, **{k: record.get(k) for k in KEPT_CONVERSATION_FIELDS},
            "dialog": dialog}


def main():
    conversations = load_conversations(ROOT / "data/raw/ESConv.json")
    full_train = sorted(split_conversations([cid for cid, _ in conversations])["train"])
    chosen = set(random.Random(config.SEED).sample(full_train, config.SAMPLE_CONVERSATIONS))
    sample = [minimal(cid, r) for cid, r in conversations if cid in chosen]
    save_json(ROOT / config.SAMPLE_FILE, sample)
    strategies = Counter(m["annotation"]["strategy"] for r in sample
                         for m in r["dialog"] if m["speaker"] == "supporter")
    save_json(ROOT / "data/sample/selection.json", {
        "source_repository": config.SOURCE_REPOSITORY, "source_commit": config.SOURCE_COMMIT,
        "license": "CC BY-NC 4.0 (data/source/LICENSE); academic research use only",
        "seed": config.SEED, "source_partition": "full-data training conversations only",
        "eligible_conversations": len(full_train), "selected_conversations": len(sample),
        "selection": "random.Random(SEED).sample(sorted full-train conversation IDs, SAMPLE_CONVERSATIONS)",
        "messages": sum(len(r["dialog"]) for r in sample),
        "supporter_strategy_counts": dict(sorted(strategies.items())),
        "modifications": ("Kept whole dialogs (speaker, content) and supporter strategy labels, plus "
                          "problem_type and emotion_type. Removed situation text, survey scores, "
                          "seeker feedback annotations and post-chat questionnaire answers. "
                          "Conversation IDs are positional indices in the pinned ESConv.json."),
        "purpose": "Offline functional check of the full workflow; too small for model-quality claims."})
    print(f"Saved {len(sample)} conversations ({sum(strategies.values())} supporter turns)")


if __name__ == "__main__":
    main()
