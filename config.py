"""All experiment choices live here. Selection rules were fixed before the sweep was run;
the test split is only scored when EVALUATE_TEST is True (see report.md, Methodology)."""
SEED = 510
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
SAMPLE_CONVERSATIONS = 100
SAMPLE_FILE = "data/sample/esconv_sample.json"
FULL_FILE = "data/raw/ESConv.json"
SOURCE_REPOSITORY = "https://github.com/thu-coai/Emotional-Support-Conversation"
SOURCE_COMMIT = "f262d062ad74cb39b17ea476facc81568ddcba24"
SOURCE_SHA256 = {
    "ESConv.json": "aa0556c5b330562ba009c1cd5137486bfa2a7255f33225a6524cd58f7efdd9af",
    "LICENSE": "82656a050544ab820c9aa7b61433f5181f8e80cacd042377140962a3e3eb5721",
    "README.md": "1bd60ad3126c01cd466561860c26b5e96e69c93f689ea2603421f5fcf6b43e61",
    "strategy.json": "79d335ea4d5b2e460cf2f1ffab100b2d7486624f9554de7927713e941458c73c",
}
LABELS = [
    "Question", "Restatement or Paraphrasing", "Reflection of feelings",
    "Self-disclosure", "Affirmation and Reassurance", "Providing Suggestions",
    "Information", "Others",
]

# Turn-position bins use the target's absolute index i (known before the reply is written).
# Position relative to conversation length would leak the future and is not used.
POSITION_BIN_EDGES = [3, 6, 10, 15, 20, 30]

WORD_TFIDF = {
    "lowercase": True, "ngram_range": (1, 2), "min_df": 1,
    "max_features": 20000, "sublinear_tf": True, "smooth_idf": True,
    "norm": "l2", "stop_words": None, "token_pattern": r"(?u)\b\w\w+\b",
}
CHAR_TFIDF = {
    "analyzer": "char_wb", "lowercase": True, "ngram_range": (2, 5), "min_df": 2,
    "max_features": 50000, "sublinear_tf": True, "smooth_idf": True, "norm": "l2",
}
LOGISTIC = {"l1_ratio": 0.0, "fit_intercept": True, "solver": "lbfgs",
            "max_iter": 2000, "tol": 1e-4, "random_state": SEED}
LINEAR_SVM = {"loss": "squared_hinge", "dual": "auto", "max_iter": 10000,
              "tol": 1e-4, "random_state": SEED}

# The interim (Nov 23) comparison model, kept unchanged as the reference refinement.
INTERIM_MODEL = {"family": "logistic", "strength": 1.0, "class_weight": None,
                 "context": 6, "features": "word"}

# ---- Model selection protocol (pre-registered before running) ----
# Grouped K-fold CV on TRAIN conversations only; vectorizers are refit inside each fold.
# Stages run in order; each starts from the previous stage's winner. Within a stage, the
# candidates are listed simplest-first and the first one whose mean CV macro-F1 is within
# one standard error (SD / sqrt(folds)) of the best mean is kept (one-standard-error rule).
CV_FOLDS = 5
SELECTION_METRIC = "macro_f1"
SWEEP_STAGES = [
    ("A1_class_weight", "class_weight", [None, "balanced"]),
    ("A2_model_family", "family", ["complement_nb", "logistic", "linear_svm"]),
    ("A3_regularization", "strength", {"logistic": [0.1, 0.3, 1.0, 3.0, 10.0],
                                       "linear_svm": [0.03, 0.1, 0.3, 1.0, 3.0],
                                       "complement_nb": [3.0, 1.0, 0.3, 0.1]}),
    ("A4_context_messages", "context", [1, 2, 4, 6, 8, 12]),
    ("A5_features", "features", ["word", "word+position", "word+char", "word+char+position"]),
]
FAMILY_DEFAULT_STRENGTH = {"logistic": 1.0, "linear_svm": 1.0, "complement_nb": 1.0}  # sklearn defaults
# Validation decides between the interim model and the CV-selected model; the CV-selected
# model replaces the interim model only if its validation macro-F1 is higher.
LEARNING_CURVE_FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
BOOTSTRAP_RESAMPLES = 1000

# Flipped to True only after the final model was locked in a separate commit.
# Locked from the full-data sweep + validation decision (results/full/classification/).
EVALUATE_TEST = True
FINAL_MODEL = {"family": "logistic", "strength": 0.1, "class_weight": "balanced",
               "context": 4, "features": "word"}

# ---- Strategy-guided retrieval responder (fixed before any retrieval evaluation) ----
# Candidate replies come only from TRAINING-split supporter turns. The query is the same
# past-only context window as the final classifier. "generic" returns the reply whose context
# is most TF-IDF-cosine-similar to the query; "guided" does the same within the strategy the
# final classifier predicts; "oracle" (evaluation only) uses the annotated strategy instead.
RETRIEVAL = {"min_reply_words": 3, "tfidf": WORD_TFIDF}
HUMAN_EVAL_SEED = 2026
