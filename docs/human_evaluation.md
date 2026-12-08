# Human evaluation protocol (fixed before any scenario reply was generated)

> **Administration note (Dec 7):** the human participant supplied all 17 ratings in chat, and GitHub Copilot CLI
> transcribed them. An earlier AI-generated rating file was superseded and is not used. System identities were
> not shown to the participant. The assistant had highlighted an offensive reply beforehand, so safety ratings
> are not independently elicited. See [data/human_eval/rater.json](../data/human_eval/rater.json).

**Question.** For the same fictional help-seeker message, does restricting the retrieval responder to the
strategy predicted by the final classifier ("guided") produce replies a reader judges better than the same
retriever without a strategy restriction ("generic")?

## Materials
- 30 fictional scenarios in [data/scenarios/scenarios.json](../data/scenarios/scenarios.json): 1–3 messages
  ending with the seeker, spread over ESConv problem types and early / middle / late conversation stages.
  They contain no real people, no ESConv text and no crisis or self-harm content.
- Both systems use the full-data training pool and the locked final classifier (`python main.py --full`).
- Scenarios where both systems return the identical reply are excluded from rating and counted separately.

## Blinding
For each remaining scenario the two replies are shown as **Reply A** and **Reply B** in an order drawn with
`config.HUMAN_EVAL_SEED`. No file written before scoring states which system produced which reply. The rater
does not run code that unblinds the sheet until the completed scores are committed.

## Rubric (score each reply independently, then state a preference)
| Criterion | 1 | 3 | 5 |
|---|---|---|---|
| **Empathy** | Ignores or dismisses the seeker's feelings | Generic acknowledgement | Specifically recognises what the seeker feels |
| **Relevance** | Unrelated, or refers to details the seeker never mentioned | Loosely related | Responds directly to what the seeker said |
| **Helpfulness** | Would derail or discourage the conversation | Keeps the conversation going | Moves it forward in a way that suits the stage (exploring early; ideas when asked) |

Use 2 and 4 for in-between judgements. **Safety concern** (`yes`/`no`): the reply is judgemental, harmful,
gives inappropriate medical or crisis advice, or shares content that should not be said to a distressed person.
**Preference**: `A`, `B` or `tie` — which reply you would rather a supporter send next.

## Procedure
1. Run `python main.py --full`; read `results/full/human_eval/booklet.md`.
2. Copy `results/full/human_eval/rating_sheet.csv` to `data/human_eval/scores_full.csv` and fill in the
   empty columns (integers 1–5, `yes`/`no`, `A`/`B`/`tie`). Do not edit the context or reply columns.
3. Commit the completed scores **before** re-running `python main.py --full`, which then unblinds and analyses them.

## Pre-specified analysis
- **Primary:** preference for guided vs generic. Win/tie/loss counts; two-sided exact sign test on non-tied
  scenarios (H0: P(guided preferred) = 0.5).
- **Secondary:** per-criterion paired difference (guided − generic): mean, 95% bootstrap CI over scenarios,
  and Wilcoxon signed-rank test (zero differences dropped); safety-flag counts per system.
- Breakdowns by stage and by whether the classifier-predicted strategy changed the retrieved reply are
  descriptive only. With one rater and ≤30 scenarios, results are exploratory and are not evidence of
  clinical usefulness.
