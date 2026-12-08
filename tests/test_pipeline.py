"""Meaningful leakage safeguards on invented fixtures, not ESConv disclosures."""
import random
import unittest

from sklearn.metrics import f1_score

import config
from src.data import audit_split, build_examples, position_bin, split_conversations
from src.models import confusion_matrix, fit_model, macro_f1_from_confusion, majority_label, to_matrix
from src.selection import grouped_folds


def rows(texts):
    return [{"input": t, "position_bin": "turn_0_2", "conversation_id": f"c{i}"} for i, t in enumerate(texts)]


class LeakageTests(unittest.TestCase):
    def test_target_future_metadata_and_annotations_do_not_enter_input(self):
        record = {"situation": "SECRET_METADATA", "dialog": [
            {"speaker": "seeker", "content": "PAST_ONLY", "annotation": {"feedback": "SECRET_FEEDBACK"}},
            {"speaker": "supporter", "content": "SECRET_TARGET", "annotation": {"strategy": "Question"}},
            {"speaker": "seeker", "content": "SECRET_FUTURE"}]}
        rows, _ = build_examples([("a", record)])
        self.assertEqual(rows[0]["input"], "seeker: PAST_ONLY")
        record["dialog"][1]["content"] = "CHANGED_TARGET"
        record["dialog"][2]["content"] = "CHANGED_FUTURE"
        self.assertEqual(rows, build_examples([("a", record)])[0])

    def test_context_window_and_no_context_exclusion(self):
        dialog = [{"speaker": "supporter", "content": "first", "annotation": {"strategy": "Others"}},
                  {"speaker": "seeker", "content": "old"},
                  {"speaker": "seeker", "content": "recent"},
                  {"speaker": "supporter", "content": "target", "annotation": {"strategy": "Question"}}]
        rows, exclusions = build_examples([("a", {"dialog": dialog})], context_messages=1)
        self.assertEqual(exclusions, {"no_nonempty_prior_context": 1})
        self.assertEqual(rows[0]["input"], "seeker: recent")

    def test_every_conversation_stays_in_one_split(self):
        ids = [f"c{i}" for i in range(30)]
        split = split_conversations(ids)
        self.assertEqual(split, split_conversations(list(reversed(ids))))
        self.assertEqual(set().union(*(set(s) for s in split.values())), set(ids))
        self.assertFalse(set(split["train"]) & set(split["validation"]))
        self.assertFalse(set(split["test"]) & set(split["train"]))
        self.assertFalse(set(split["test"]) & set(split["validation"]))

    def test_duplicate_transcripts_across_groups_rejected(self):
        conv = {"dialog": [{"speaker": "seeker", "content": "same"}]}
        with self.assertRaises(ValueError):
            audit_split([("a", conv), ("b", conv)], {"train": ["a"], "validation": ["b"], "test": []})

    def test_preprocessing_does_not_learn_validation_only_word(self):
        spec = dict(config.INTERIM_MODEL, features="word+char+position")
        model, _ = fit_model(spec, to_matrix(rows(["trainingword hello", "different hello"])),
                             ["Others", "Question"])
        vectorizer = model.named_steps["features"].named_transformers_["word"]
        transformed = vectorizer.transform(["validationsecret"])
        self.assertNotIn("validationsecret", vectorizer.vocabulary_)
        self.assertEqual(transformed.nnz, 0)

    def test_majority_uses_passed_training_labels_and_stable_ties(self):
        self.assertEqual(majority_label(["Others", "Question", "Question"]), "Question")
        self.assertEqual(majority_label(["Question", "Others"]), "Others")

    def test_every_context_length_keeps_the_same_rows_and_past_only_position(self):
        dialog = [{"speaker": "seeker", "content": f"m{i}"} for i in range(5)]
        dialog.append({"speaker": "supporter", "content": "target", "annotation": {"strategy": "Question"}})
        record = {"dialog": dialog}
        short, _ = build_examples([("a", record)], context_messages=1)
        long, _ = build_examples([("a", record)], context_messages=12)
        self.assertEqual([e["example_id"] for e in short], [e["example_id"] for e in long])
        self.assertEqual(short[0]["input"], "seeker: m4")
        record["dialog"] = dialog + [{"speaker": "seeker", "content": "future"}] * 40
        self.assertEqual(build_examples([("a", record)], context_messages=1)[0][0]["position_bin"],
                         short[0]["position_bin"])
        self.assertEqual(position_bin(5), "turn_3_5")

    def test_cross_validation_folds_never_split_a_conversation(self):
        examples = [{"conversation_id": f"c{i // 3}"} for i in range(60)]
        for train_idx, held_idx in grouped_folds(examples):
            self.assertFalse({examples[i]["conversation_id"] for i in train_idx}
                             & {examples[i]["conversation_id"] for i in held_idx})

    def test_fast_macro_f1_matches_sklearn_including_absent_labels(self):
        rng = random.Random(0)
        y_true = [rng.choice(config.LABELS[:5]) for _ in range(200)]
        y_pred = [rng.choice(config.LABELS[2:7]) for _ in range(200)]
        expected = f1_score(y_true, y_pred, labels=config.LABELS, average="macro", zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=config.LABELS)
        self.assertAlmostEqual(macro_f1_from_confusion(cm), expected, places=12)


if __name__ == "__main__":
    unittest.main()
