"""Minimal command-line demo of the strategy-guided retrieval responder (not a support service)."""
from src.data import build_examples, position_bin, split_conversations, target_texts
from src.models import describe, fit_model, to_matrix
from src.pipeline import load
from src.retrieval import Retriever
from src.selection import normalize
import config

DISCLAIMER = ("This is a course-project demo that reuses replies written by ESConv crowd workers. It is not "
              "counselling and can produce irrelevant or inappropriate replies. If you are in crisis, contact "
              "local emergency services (in the US, call or text 988).")


def run(mode):
    conversations, _ = load(mode)
    train_ids = set(split_conversations([cid for cid, _ in conversations])["train"])
    spec = normalize(config.FINAL_MODEL or config.INTERIM_MODEL)
    examples, _ = build_examples(conversations, spec["context"])
    train = [e for e in examples if e["conversation_id"] in train_ids]
    model, _ = fit_model(spec, to_matrix(train), [e["label"] for e in train])
    retriever = Retriever(train, target_texts(conversations))
    print(f"{DISCLAIMER}\nData: {mode}; classifier: {describe(spec)}; {len(retriever.ids)} candidate replies.")
    print("Type a message as the help-seeker (empty line or 'quit' to stop).\n")
    history = []
    while True:
        try:
            message = input("you> ").strip()
        except EOFError:
            break
        if not message or message.lower() in {"quit", "exit"}:
            break
        history.append(f"seeker: {message}")
        row = {"input": "\n".join(history[-spec["context"]:]), "position_bin": position_bin(len(history))}
        strategy = model.predict(to_matrix([row]))[0]
        index, _ = retriever.retrieve([row["input"]], [strategy])
        reply = retriever.replies[index[0]]
        print(f"[predicted strategy: {strategy}]\nsupporter> {reply}\n")
        history.append(f"supporter: {reply}")
