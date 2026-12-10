# Predicting support strategies in emotional-support conversations, and using them to choose a reply

**Dai Trang Vo (`daitrang`) · EAS 510 The Basics of AI, Fall 2026 · Project 2**

This project asks two questions about [ESConv](https://github.com/thu-coai/Emotional-Support-Conversation)
(Liu et al., 2021), a dataset of 1,300 emotional-support chats in which every supporter reply is labelled with
one of eight helping strategies:

1. Can the strategy of the supporter's *next* reply be predicted from the earlier messages alone, better than
   always guessing the most common strategy? Which changes to a TF-IDF linear classifier help, especially for
   rare strategies?
2. If a simple, offline retrieval responder is restricted to the predicted strategy, are its replies better than
   the same responder without that restriction?

**The full write-up is [report.md](report.md).**

## Results in brief (full data, held-out test split; higher is better)

| Model (test, 2,589 replies) | Accuracy | Macro-F1 [95% CI] |
|---|---:|---:|
| Majority baseline (always `Question`) | 0.185 | 0.039 [0.036, 0.042] |
| Interim model: TF-IDF + Logistic Regression | 0.306 | 0.195 [0.182, 0.208] |
| **Final model: + balanced class weights, C = 0.1, 4-message context** | 0.290 | **0.262** [0.244, 0.277] |

The final model was chosen by pre-registered, conversation-grouped cross-validation on the training split, and
then the test split was evaluated once. It raises macro-F1 by 0.067 [0.049, 0.083] over the interim model and
makes four rarely-predicted strategies usable. Accuracy stays about the same (difference CI includes 0). Using the
predicted strategy in the retrieval responder makes its replies match the annotated strategy more often
(0.205 → 0.291) but does not improve word overlap with the real reply (token-F1 0.125 vs 0.126). The blind
human comparison on 30 fictional scenarios is in [report.md](report.md#human-evaluation).
CIs are 95% conversation-level bootstrap intervals.

## Repository layout

```
main.py              single entry point (sample by default, --full, --chat)
config.py            seeds, splits, model-selection protocol, locked final model, retrieval settings
src/                 data.py (past-only examples, grouped split), models.py, selection.py (grouped CV sweep),
                     stats.py (cluster bootstrap), retrieval.py, response_eval.py, human_eval.py,
                     analysis.py (error analysis + figures), pipeline.py, chat.py
data/sample/         bundled ESConv sample (100 conversations) + selection record
data/download.py     downloads and hash-checks the pinned full ESConv release
data/scenarios/      30 fictional scenarios for the human evaluation
data/human_eval/     completed blind ratings
docs/                human-evaluation protocol and rubric
results/sample/      outputs of `python main.py`
results/full/        outputs of `python main.py --full` (the evidence used in report.md)
scripts/             fresh-clone verification in Docker
tests/               leakage and correctness tests
```

## Environment

| Platform | Python | Use |
|---|---|---|
| Linux arm64 (Docker `python:3.14-slim`, Debian, CPU only, `--network none`, 8 GB limit) | 3.14 | reference platform for all committed results |
| Linux x86-64 (same image, emulated) | 3.14 | fresh-clone check; see tolerance below |
| macOS 26.6 (Apple silicon) | 3.13.7 | development |
| Windows 11 | 3.14.7 | interim checkpoint only |

Python **3.12 or newer** is required (numpy 2.5 / scikit-learn 1.9). The pinned packages are listed in
[requirements.txt](requirements.txt): scikit-learn, numpy, scipy and matplotlib with their dependencies. No system
packages, GPU, API keys or paid services are needed.

## Run the sample (default)

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Windows (PowerShell): `python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, then the same two commands.

`python main.py` runs the whole workflow offline on the bundled sample of 100 conversations:
1. load the data and make the grouped 70/15/15 split;
2. run the grouped 5-fold cross-validation sweep;
3. compare models on validation;
4. evaluate on test (`EVALUATE_TEST = True`);
5. compute bootstrap intervals and the learning curve;
6. run the error analysis and the retrieval responder;
7. write the blind human-evaluation sheet and the figures.

On Linux it takes **about 15 s with a peak memory of about 250 MB**. Expected printed results:

| Sample split | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| validation (223) | majority / interim / CV-selected | 0.1525 / 0.2242 / 0.2197 | 0.0331 / 0.1210 / 0.1649 |
| test (170) | majority / interim / final | 0.2000 / 0.3353 / 0.3000 | 0.0417 / 0.1701 / 0.2049 |

On the sample, the selection protocol picks a different model (linear SVM, 1-message context, position
features) from the full-data one. With only 70 training conversations that is expected: **the sample run checks
that the pipeline works, not how good the model is.**

Outputs go to [results/sample/](results/sample/):
- `classification/`: CV sweep, validation and test metrics, predictions, bootstrap intervals, learning curve and error analysis;
- `retrieval/`: retrieval metrics;
- `human_eval/`: the blind rating sheet;
- `figures/`.

**Tolerance.** On the same platform and package versions, a rerun reproduces every metric exactly; only timing
fields change.
- **Linux arm64 and macOS arm64:** identical results.
- **Linux x86-64:** sample interim validation macro-F1 is 0.1206 instead of 0.1210. Full-data metrics move by at
  most 0.0015; the locked final model's test macro-F1 is 0.2622 vs 0.2620.

Treat differences below 0.005 as numerical variation. On x86-64, `--full` also prints a WARNING: there, the
selection protocol's one-SE rule narrowly prefers C = 0.3 over the locked C = 0.1. The run still evaluates the
locked model (see [report.md](report.md#reproducibility-checks)).

## Reproduce the full experiment

```bash
python data/download.py    # ~9 MB from the pinned ESConv commit; verifies SHA-256 hashes
python main.py --full      # ~3.5 min on one CPU core, peak memory ~0.6–1.2 GB
```

The download script fetches `ESConv.json` (and the license and README) from commit
`f262d062ad74cb39b17ea476facc81568ddcba24` of the official repository and stops if a hash differs. Hashes and URLs
are in [data/source/acquisition.json](data/source/acquisition.json). After the download, the run is offline. The
full run reproduces everything in [results/full/](results/full/) that the report uses. That includes the locked-model
check: if the protocol re-selects a different model on your platform, the run prints a warning, records the
alternative, and still evaluates the locked `config.FINAL_MODEL`.

**Human evaluation.** The full run writes a blind sheet, `results/full/human_eval/rating_sheet.csv`, plus a
readable `booklet.md`. The completed ratings are in `data/human_eval/scores_full.csv`. When that file exists,
`python main.py --full` checks that it matches the regenerated sheet, unblinds it and writes
`results/full/human_eval/analysis.json`. The protocol is in [docs/human_evaluation.md](docs/human_evaluation.md).

**Chat demo.** `python main.py --chat` (or `--chat --full`) starts a small command-line demo of the strategy-guided
responder. It is a course demo, **not a support service**, and it can return irrelevant or inappropriate replies.

**Tests.** `python -m unittest discover -s tests -v` runs 10 tests. They check that:
- reply and future text never enter the input;
- conversations never cross a split or a CV fold;
- vectorizers are fitted only on training rows;
- context length does not change which rows exist;
- the fast macro-F1 used in the bootstrap equals scikit-learn's.

**Fresh-clone check.** `scripts/verify_fresh_clone.sh` clones the repository and installs the requirements in Docker.
It then runs the sample, tests and full experiment with networking disabled and an 8 GB memory limit. Set
`DOCKER_PLATFORM=linux/amd64` to test x86-64.

## Data, permissions and resources

ESConv is © 2021 CoAI Group, Tsinghua University. It is released under **CC BY-NC 4.0** for academic research use
only (see [DATA_USAGE.md](DATA_USAGE.md) and [data/source/LICENSE](data/source/LICENSE)).
- The bundled sample is 100 whole conversations, chosen at random (seed 510) from the full-data training split. Situation text, surveys and feedback fields are removed.
- The full dataset and processed context files stay in `data/raw/` and `data/processed/`, which Git ignores.
- Result files store example IDs and scores, not message text. The only exceptions are the 34 retrieved replies shown in the human-evaluation sheet and the sample itself.
- The 30 evaluation scenarios are fictional and were written for this project.

No GPU or external service is used. The full run needs about 9 MB of downloads.

## Sources and AI assistance

ESConv: Liu et al. (2021), *Towards Emotional Support Dialog Systems*, ACL-IJCNLP 2021. Models, vectorizers and
metrics come from scikit-learn; no ESConv model code was copied. The full reference list and the
Contributions and AI Assistance statement are in [report.md](report.md#contributions-and-ai-assistance). In short:
OpenAI Codex helped build the interim pipeline, and GitHub Copilot CLI helped design and implement the final
experiments and draft the documentation and report. I chose the project, approved each design decision, did the
human-rating process. The participant supplied all 17 ratings; Copilot transcribed them unchanged. An earlier
AI-generated rating file is superseded and is not used. Final student review remains required.
